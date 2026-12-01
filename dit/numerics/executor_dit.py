"""GPU executor for the Multi-Task DiT phases under atlascc-20261128's compiled decisions.

Builds on Loren Hung's fx_executor (smolVLA-quant, branch chip/executor-server, 22555b7), unmodified, by subclassing
its Executor. Routes come from dit/numerics/ref_dump.py (reference_eval's own SelectedDecisions of the compiled
application). Two route kinds the SmolVLA executor does not have are added; everything else is Loren's dispatch:

  * host_pointwise      nodes atlascc places on the host core with route source_host_pointwise (in the DiT step:
                        layer_norm, softmax, gelu, neg). Computed by atlascc's own reference_eval host.call on the CPU,
                        under the deployment's target-rules.json (its host-math supplier library): identical by
                        construction, and these tensors are small.
  * promoted scalar     BF16 tensor x Python scalar (QuickGELU's 1.702 x): widen, F32 multiply on the host, narrow
  * staged contraction  atlas.qlinear / qconv2d with a post-cast bias (numerical_stages: device already_quantized
                        readout, host source-add-rne-at-result-dtype): Loren's MXU1 contraction for the readout, then
                        the bias added on the host at the result dtype (BF16: exact sum, one RNE) as stages.CONTRACTS.

usage: see run_verify.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402

LOREN = config.FX_EXECUTOR_ROOT          # Loren's fx_executor checkout ($FX_EXECUTOR_ROOT overrides)
ATLASCC = config.ATLASCC_PREFIX
sys.path.insert(0, str(LOREN))
# Loren's nvrtc_kernels loads libnvrtc.so.12 by default, which here resolves to the system CUDA 12.6 (no sm_120).
# The dit env ships NVRTC 13.0 with torch 2.11+cu130; use it unless NVRTC_LIBRARY is set. run_verify checks every word.
_NVRTC13 = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13"
if not os.environ.get("NVRTC_LIBRARY") and _NVRTC13.exists():
    os.environ["NVRTC_LIBRARY"] = str(_NVRTC13)
for p in (ATLASCC / "src" / "atlas-mlir" / "python", ATLASCC / "src" / "merlin" / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))
os.environ.setdefault("ATLAS_NPU_MODEL_ROOT", str(ATLASCC / "src" / "npu_model"))

from fx_executor import host_ops as H  # noqa: E402
from fx_executor.bits import DomainError, from_bits16, from_numpy_raw, to_numpy_raw  # noqa: E402
from fx_executor.executor import QCONV, QLINEAR, Executor, _args  # noqa: E402

_TDTYPE = {torch.bfloat16: "bf16", torch.float32: "f32", torch.int64: "i64", torch.int32: "i32", torch.bool: "bool"}


def loren_routes(routes: dict) -> dict:
    """ref_dump.py routes -> the fields fx_executor.Executor.call reads (execution, selected_routes, softmax)."""
    out = {}
    for node_id, r in routes.items():
        if "error" in r:
            out[node_id] = {"error": r["error"]}
            continue
        out[node_id] = {"execution": r.get("execution"), "selected_routes": r.get("selected_routes") or [],
                        "softmax": r.get("softmax"), "split": None, "adapter": None,
                        "numerical_stages": r.get("numerical_stages")}
    return out


class DiTExecutor(Executor):
    def __init__(self, capture: Path, routes: Path | dict, target_rules: Path, device="cuda", variant="b97b2f5",
                 fast_host=True, cpu_threads=1, **kw):
        self.fast_host = fast_host
        # The host ops that must run on the CPU (layer_norm: "torch eager CPU BF16") are tiny; with intra-op threads
        # each call fans out over every core of a loaded machine. Rows are independent, so the thread count does not
        # change any value (run_verify checks every word). None keeps PyTorch's default.
        if cpu_threads:
            torch.set_num_threads(int(cpu_threads))
        routes = json.loads(Path(routes).read_text()) if not isinstance(routes, dict) else routes
        # Loren's newer fx_executor (exec/numerics-edge) runs atlascc-20261128's host binary32 ops as program "cc1128"
        # (fused CUDA softmax / BF16 layer_norm on the CUDA backend) and has CUDA kernels for MXU and VPU. Use them
        # when present; the older checkout (no `program` / `backend` arguments) keeps working.
        import inspect
        params = inspect.signature(Executor.__init__).parameters
        if "program" in params:
            kw.setdefault("program", "cc1128")
        if "backend" in params:
            kw.setdefault("backend", os.environ.get("FX_KERNEL_BACKEND") or None)
        super().__init__(capture, loren_routes(routes), device=device, variant=variant, **kw)
        self.target_rules = json.loads(Path(target_rules).read_text())
        from atlas_mlir_native.reference_eval import Tensor, host
        self._RefTensor, self._ref_host = Tensor, host
        self.host_calls = {}

    # -------------------------------------------------------------- host_pointwise via atlascc's own host.call
    def _to_ref(self, v):
        if isinstance(v, torch.Tensor):
            return self._RefTensor(to_numpy_raw(v), _TDTYPE[v.dtype])
        if isinstance(v, (list, tuple)):
            return type(v)(self._to_ref(x) for x in v)
        return v

    def host_pointwise(self, t, args, kwargs):
        if self.fast_host:
            out = self._fast_host(t, args, kwargs)
            if out is not None:
                self.host_calls["fast:" + t] = self.host_calls.get("fast:" + t, 0) + 1
                return out
        rules = {k: v for k, v in self.target_rules.items()}
        value = self._ref_host.call(t, self._to_ref(list(args)), {k: self._to_ref(v) for k, v in kwargs.items()},
                                    rules)
        self.host_calls[t] = self.host_calls.get(t, 0) + 1
        return from_numpy_raw(value.raw, value.dtype, self.device)

    # -------------------------------------------------------------- fast host paths (same arithmetic, vectorized)
    # reference_eval.host evaluates transcendentals one element at a time through the host-math supplier from Python.
    # These compute the same values in bulk. They are claims about equality, so run_verify.py checks every node they
    # produce against reference_eval itself; anything they do not cover falls back to host.call.
    def _gelu_table(self, approximate):
        return self._unary_table("aten.gelu.default", {"approximate": approximate}, f"gelu_{approximate}")

    def _unary_table(self, target, kwargs, name):
        """A BF16 -> BF16 elementwise host op for all 65536 BF16 inputs, computed once by reference_eval.host.call
        itself (exact by construction), cached next to the deployment's host-math build."""
        tables = self.__dict__.setdefault("_tables", {})
        if name in tables:
            return tables[name]
        approximate = name
        build = Path(self.target_rules["host_math"]["build_dir"])
        cache = build.parent / f"{name}_bf16_table.npz"
        if cache.exists():
            z = np.load(cache)
            table, admitted = z["table"], z["admitted"]
        else:
            # reference_eval refuses some BF16 patterns (non-finite results): build in chunks and record, per input,
            # whether reference_eval admits it; refused inputs are never answered from the table.
            table, admitted = np.zeros(65536, np.uint16), np.zeros(65536, bool)

            def evaluate(bits):
                v = self._ref_host.call(target, [self._RefTensor(bits.astype(np.uint16), "bf16")],
                                        dict(kwargs), dict(self.target_rules))
                return np.asarray(v.raw, dtype=np.uint16)

            for start in range(0, 65536, 1024):
                chunk = np.arange(start, start + 1024, dtype=np.uint32)
                try:
                    table[chunk] = evaluate(chunk)
                    admitted[chunk] = True
                except ValueError:
                    for b in chunk:
                        try:
                            table[b] = evaluate(np.array([b], dtype=np.uint32))[0]
                            admitted[b] = True
                        except ValueError:
                            pass
            np.savez(cache, table=table, admitted=admitted)
        tables[approximate] = (torch.from_numpy(table.view(np.int16).astype(np.int32)).to(self.device),
                               torch.from_numpy(admitted).to(self.device))
        return tables[approximate]

    def _table_apply(self, x, table_admitted):
        table, admitted = table_admitted
        idx = (x.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF)
        require = getattr(self.dev, "require", None)
        if require is not None:
            # deferred domain check (no host sync, CUDA-graph safe): an input reference_eval refuses raises after the
            # run, as reference_eval's own host.call would refuse it
            require(admitted[idx], "host table op: input outside reference_eval's admitted BF16 domain")
        elif not bool(admitted[idx].all()):
            return None                    # reference_eval's own host.call decides (it refuses these inputs)
        return table[idx].to(torch.int16).view(torch.bfloat16)

    def _fast_host(self, t, args, kwargs):
        if t == "aten.gelu.default":
            x = args[0]
            approximate = args[1] if len(args) > 1 else kwargs.get("approximate", "none")
            if approximate not in ("none", "tanh") or x.dtype != torch.bfloat16:
                return None
            return self._table_apply(x, self._gelu_table(approximate))
        if t in ("aten.silu.default", "aten.sigmoid.default"):
            x = args[0]
            if x.dtype != torch.bfloat16 or kwargs or len(args) != 1:
                return None
            return self._table_apply(x, self._unary_table(t, {}, t.split(".")[1]))
        if t == "aten.layer_norm.default":
            x = args[0]
            if x.dtype != torch.bfloat16 or kwargs:
                return None
            shape, w, b = args[1], args[2] if len(args) > 2 else None, args[3] if len(args) > 3 else None
            eps = args[4] if len(args) > 4 else 1e-5
            # reference_eval: "torch eager CPU BF16 layer_norm as the pinned 2.11.0 wheel dispatches it"
            out = torch.nn.functional.layer_norm(x.cpu(), list(shape), None if w is None else w.cpu(),
                                                 None if b is None else b.cpu(), eps)
            return out.to(self.device)
        if t in ("aten.softmax.int", "aten._softmax.default"):
            x, dim = args[0], args[1]
            dtype = x.dtype
            if t == "aten.softmax.int" and (len(args) > 2 and args[2] is not None or kwargs.get("dtype") is not None):
                return None
            if t == "aten._softmax.default" and len(args) > 2 and args[2] is not False:
                return None
            if dtype not in (torch.float32, torch.bfloat16):
                return None
            xf = x.float().movedim(dim, -1).contiguous()
            # lexicographic-f32: running max from the first element, then running sum from +0, left to right
            m = xf[..., 0].clone()
            for i in range(1, xf.shape[-1]):
                m = torch.maximum(m, xf[..., i])
            shifted = xf - m.unsqueeze(-1)
            # CORE-MATH expf is correctly rounded: exp in binary64, one rounding to binary32
            e = torch.exp(shifted.double()).float()
            s = torch.zeros_like(m)
            for i in range(e.shape[-1]):
                s = s + e[..., i]
            out = (e / s.unsqueeze(-1)).movedim(-1, dim)
            return out.to(dtype) if dtype != torch.float32 else out
        if t == "aten.neg.default":
            x = args[0]
            if x.dtype == torch.bfloat16:
                return from_bits16(x.contiguous().view(torch.int16).to(torch.int32) ^ 0x8000)
            if x.dtype == torch.float32:
                return (x.contiguous().view(torch.int32) ^ torch.tensor(-2147483648, dtype=torch.int32,
                                                                        device=x.device)).view(torch.float32)
        return None

    # -------------------------------------------------------------- qlinear / qconv2d with a post-cast host bias
    def staged_contraction(self, t, args, kwargs, stages):
        kinds = [(s["placement"], s["implementation"], s.get("adapter")) for s in stages["stages"]]
        if (stages.get("binding", {}).get("bias_order") != "after_output_cast"
                or kinds[0][:2] != ("accelerator", "source_already_quantized") or kinds[0][2] != "readout"
                or kinds[-1] != ("host", "source_float_arithmetic", "add")
                or any(k[1] not in ("source_layout", "merlin.dense_buffer_view") for k in kinds[1:-1])):
            raise DomainError(f"unsupported contraction stages {kinds}")
        names = ("x_codes", "x_exp", "w_codes", "w_exp", "bias", "out_dtype", "weight_format")
        if t == QCONV:
            names += ("batch", "out_h", "out_w")
        vals = _args(args, kwargs, names)
        xc, xe, wc, we, bias, out_dtype, wf = vals[:7]
        if wf != "atlas_e4m3" or out_dtype not in ("bfloat16", "float32") or bias is None:
            raise DomainError("staged contraction requires atlas_e4m3, a bias and bfloat16/float32 output")
        d = self.dev
        lead = xc.shape[:-1]
        a = xc.reshape(-1, xc.shape[-1])
        ax = torch.broadcast_to(xe.to(torch.int64), xc.shape[:-1] + (1,)).reshape(-1, 1)
        readout = from_bits16(d.contraction(a, ax, wc, we, b_constant=True).reshape(*lead, wc.shape[0]))
        if t == QCONV:
            B, oh, ow = vals[7:]
            readout = readout.reshape(B, oh, ow, -1).permute(0, 3, 1, 2).contiguous()
        readout = readout if out_dtype == "bfloat16" else readout.float()
        b = bias.reshape([1] * (readout.dim() - 1) + [-1]) if t == QLINEAR else bias.reshape(1, -1, 1, 1)
        if readout.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
            return H.bf16_add(*torch.broadcast_tensors(readout, b))
        return H.binary("add", readout, b)

    # -------------------------------------------------------------- BF16 tensor x Python scalar, promoted to F32
    def promoted_scalar(self, t, args, kwargs, stages):
        """reference_eval.stages._promoted_scalar: the BF16 operand widened exactly to F32 (accelerator), times the
        scalar rounded once to F32 (host, IEEE F32 multiply, RNE), rounded once RNE to BF16 (accelerator). Computed on
        the CPU, which keeps F32 subnormals (no flush to zero)."""
        kinds = [(s["placement"], s["implementation"], s.get("adapter")) for s in stages["stages"]]
        if (t != "aten.mul.Tensor" or len(kinds) != 3 or kinds[0][:2] != ("accelerator", "source_exact_float_device")
                or kinds[0][2] != "widen" or kinds[1][:2] != ("host", "source_float_arithmetic")
                or kinds[2][:2] != ("accelerator", "source_exact_float_device") or kinds[2][2] != "narrow"
                or not isinstance(stages.get("scalar"), float) or kwargs):
            raise DomainError(f"unsupported promoted scalar stages {kinds}")
        i = int(stages.get("promoted", 0))
        x = args[i]
        if not (isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16) or not isinstance(args[1 - i], (int, float)):
            raise DomainError("promoted scalar multiply requires a BF16 tensor and a Python scalar")
        scalar = torch.tensor(stages["scalar"], dtype=torch.float32)          # already the F32 literal atlascc chose
        if float(scalar) != float(torch.tensor(float(args[1 - i]), dtype=torch.float32)):
            raise DomainError("promoted scalar literal differs from the source operand")
        # IEEE F32 multiply then RNE narrowing on the tensor's own device (CUDA's F32 multiply rounds to nearest even
        # and keeps subnormals: PyTorch's kernels are not built with flush-to-zero); run_verify checks every word
        # the F32 literal lives on the device, made once per (value, device) outside any CUDA-graph capture (the
        # PhaseRunner's warm-up runs create it), so a captured graph holds no host-to-device copy
        cache = self.__dict__.setdefault("_scalar_cache", {})
        key = (float(scalar), str(x.device))
        if key not in cache:
            cache[key] = scalar.to(x.device)
        wide = x.detach().float() * cache[key]
        return wide.to(torch.bfloat16)

    # -------------------------------------------------------------- dispatch
    def call(self, node, args, kwargs):
        route = self.routes.get(node["id"], {})
        t = node["target"]
        if t == "aten.chunk.default":            # layout only (ref_dump.py --supply): the same split as the reference
            dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
            return list(torch.chunk(args[0], int(args[1]), dim=int(dim)))
        if "error" not in route:
            if t in (QLINEAR, QCONV) and route.get("numerical_stages"):
                self.dev.node = node["id"]
                return self.staged_contraction(t, args, kwargs, route["numerical_stages"])
            ns = route.get("numerical_stages")
            if ns and "scalar" in ns and route.get("selected_routes") == ["source_exact_float_device",
                                                                       "source_float_arithmetic"]:
                self.dev.node = node["id"]
                return self.promoted_scalar(t, args, kwargs, ns)
            if route.get("execution") == "host" and route.get("selected_routes") == ["source_host_pointwise"]:
                self.dev.node = node["id"]
                if getattr(self, "program", None) == "cc1128":      # Loren's host_math_cc / fused CUDA ports first
                    hit = self.cc1128(t, args, kwargs, route.get("selected_routes"), "host", route)
                    if hit is not NotImplemented:
                        self.host_calls["cc1128:" + t] = self.host_calls.get("cc1128:" + t, 0) + 1
                        return hit
                return self.host_pointwise(t, args, kwargs)
        return super().call(node, args, kwargs)
