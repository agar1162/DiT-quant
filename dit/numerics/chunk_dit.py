"""One Multi-Task DiT action chunk with every phase computed as the Atlas chip computes it (GPU executor).

  host:  preprocessing (capture_phases.host_encode_inputs: image Resize + CenterCrop, causal text mask, EOS index)
         and the timestep embedding table (host_time_embedding.npy of the modulate_v2 bundle)
  chip:  encode_v2 once, modulate_v2 once, step_v2 100 times, each by DiTExecutor under its atlascc deployment's
         compiled decisions (verified node by node against atlascc's reference with run_verify.py)
  host:  the DDPM loop between steps, atlas-torchao's own hoisted_host_loop + ddpm_host_step (compose_phases.py),
         whose eager composition is byte-identical to lerobot's conditional_sample; initial noise and the 99 variance
         draws come from torch's global RNG under `seed`, exactly as conditional_sample draws them

Phases without a deployment can be computed by the quantized PyTorch policy instead (eager_phases), and are then
reported as such: only the phases in chip_phases are chip-exact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
from dit.numerics.executor_dit import DiTExecutor  # noqa: E402


def _users(ex):
    return [n["id"] for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]


class ChipPhase:
    """One phase deployment as a function: tensors in (graph input order) -> output tensor, on the chip executor."""

    def __init__(self, deploy: Path, ref: Path, device="cuda", variant="b97b2f5", cuda_graph=False):
        self.ex = DiTExecutor(deploy / "capture", ref / "routes.json", deploy / "target-rules.json", device=device,
                              variant=variant)
        self.users = _users(self.ex)
        self.calls = 0
        # Loren's PhaseRunner (newer fx_executor): one CUDA graph captured on the first call, replayed after; every
        # domain check deferred and resolved after the replay (graph_check.py: replay == eager == reference words)
        self.runner = None
        if cuda_graph:
            from fx_executor.phase_runner import PhaseRunner
            self.runner = PhaseRunner(self.ex, cuda_graph=True)

    def __call__(self, *args):
        if len(args) != len(self.users):
            raise ValueError(f"phase takes {len(self.users)} inputs, got {len(args)}")
        dev = self.ex.device
        if self.runner is not None:
            outputs, _ = self.runner([a.to(dev) for a in args])
        else:
            inputs = {nid: a.to(dev) for nid, a in zip(self.users, args)}
            with torch.no_grad():
                outputs, _ = self.ex.run(inputs=inputs, keep_env=False)
        out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if self.record_calls is not None and self.calls in self.record_calls:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            save_inputs_npz(self.record_dir / f"call{self.calls:03d}_inputs.npz", args)
            save_inputs_npz(self.record_dir / f"call{self.calls:03d}_output.npz", [out])
        self.calls += 1
        return out

    record_calls = None
    record_dir = None

    def record(self, calls, directory):
        """Save the inputs (input_NNN, reference_eval's supplied-inputs format) and output of the given call indices."""
        self.record_calls, self.record_dir = set(calls), Path(directory)


def save_inputs_npz(path, tensors):
    """input_000, ... in reference_eval.source_io.capture_inputs's supplied format (BF16 as uint16 words)."""
    arrays = {}
    for i, t in enumerate(tensors):
        t = t.detach().cpu().contiguous()
        arrays[f"input_{i:03d}"] = (t.view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16
                                    else t.numpy())
    np.savez(path, **arrays)


class ChipDiT:
    """encode -> modulate -> 100 x step with the manifest's host loop. `phases`: {name: (deploy_dir, ref_dir)} for the
    chip phases; any of encode / modulate missing from it is computed by `policy` (the quantized eager model)."""

    def __init__(self, loop_manifest: Path, phases: dict, time_emb: Path, policy=None, device="cuda",
                 variant="b97b2f5", cuda_graph=False):
        self.manifest = json.loads(Path(loop_manifest).read_text())
        self.chip = {name: ChipPhase(Path(d), Path(r), device, variant, cuda_graph=cuda_graph)
                     for name, (d, r) in phases.items()}
        if "step" not in self.chip:
            raise ValueError("the step phase must be a chip phase")
        self.policy = policy
        self.time_emb = torch.from_numpy(np.load(time_emb))
        self.device = device
        import policy_fx_capture_phases as cap
        from dit.compile import capture_phases as v2
        self._cap, self._v2 = cap, v2

    @property
    def chip_phases(self):
        return sorted(self.chip)

    def encode(self, state, images, input_ids, attention_mask):
        if "encode_vision" in self.chip or "encode_text" in self.chip:
            # split encode (capture_phases.split_encode, bit-identical to DiTEncode): host preprocessing + patch
            # conv, encode_vision once per image, encode_text once, host_combine; a split phase not on the chip runs
            # its eager boundary module
            vis = self.chip.get("encode_vision")
            txt = self.chip.get("encode_text")
            return self._v2.split_encode(self.policy, state, images, input_ids, attention_mask,
                                         vision=(lambda *a: vis(*a).cpu()) if vis is not None else None,
                                         text=(lambda *a: txt(*a).cpu()) if txt is not None else None)
        if "encode" in self.chip:
            return self.chip["encode"](*self._v2.host_encode_inputs(self.policy, state, images, input_ids,
                                                                    attention_mask))
        with torch.no_grad():
            return self._cap.DiTEncode(self.policy).eval()(state, images, input_ids, attention_mask)

    def modulate(self, cond):
        dtype = next(self.policy.noise_predictor.parameters()).dtype if self.policy is not None else torch.bfloat16
        te = self.time_emb.to(dtype)
        if "modulate" in self.chip:
            return self.chip["modulate"](cond, te)
        k = int(self.manifest["graphs"]["modulate"]["steps_per_call"])
        with torch.no_grad():
            return self._v2.DiTModulateV2(self.policy, k).eval()(cond.to("cpu"), te)

    def action_chunk(self, state, images, input_ids, attention_mask, seed: int):
        """The denoised action trajectory [1, horizon, action_dim] (unnormalized output of conditional_sample, before
        the policy's chunk slice and postprocessor), sampled under `seed`."""
        from compose_phases import ddpm_host_step
        sched = self.manifest["scheduler"]
        info, clip = sched["initial_noise"], sched["config"]["clip_sample_range"]
        cond = self.encode(state, images, input_ids, attention_mask)
        mod = self.modulate(cond).to("cpu")
        dtype = getattr(torch, {"BF16": "bfloat16", "F32": "float32"}[info["dtype"]])
        step = self.chip["step"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            x = torch.randn(info["shape"], dtype=dtype)
            x, calls = self._cap.hoisted_host_loop(
                lambda xx, m: step(xx, m).to("cpu"), mod, x, sched["per_step"],
                lambda row, eps: torch.randn(eps.shape, dtype=eps.dtype) if row["variance_noise_draw"] else None,
                lambda row, xx, eps, z: ddpm_host_step(row, xx, eps, z, clip))
        return x, {"step_calls": calls, "chip_phases": self.chip_phases}
