"""CUDA-graph replay of one chip-exact DiT phase (Loren's fx_executor.phase_runner.PhaseRunner) vs eager and vs
atlascc's reference output, plus timing.

    FX_EXECUTOR_ROOT=.../smolVLA-quant-latest python dit/numerics/graph_check.py DEPLOY REF [--calls 30]

Checks, all bit-exact: graph replay on the capture inputs == eager on the same inputs == the reference dump's output
words (REF/values.npz, from ref_dump.py on the same inputs); a replay on perturbed inputs == eager on those inputs
(the graph is not frozen to the captured values). Then times eager and graph calls (median of --calls).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
from dit.numerics.executor_dit import DiTExecutor  # noqa: E402
from fx_executor.executor import load_inputs  # noqa: E402
from fx_executor.phase_runner import PhaseRunner  # noqa: E402


def words(t):
    t = t.detach().contiguous().cpu()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deploy", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mk = lambda: DiTExecutor(a.deploy / "capture", a.ref / "routes.json", a.deploy / "target-rules.json", device="cuda")
    ex_e, ex_g = mk(), mk()
    eager, graph = PhaseRunner(ex_e, cuda_graph=False), PhaseRunner(ex_g, cuda_graph=True)
    inputs = load_inputs(ex_e.capture, ex_e.nodes, ex_e.device, None)
    tensors = [inputs[n["id"]] for n in eager.users]
    res = {}
    out_e, _ = eager(tensors)
    out_g, _ = graph(tensors)
    res["graph_equals_eager"] = all(np.array_equal(words(x), words(y)) for x, y in zip(out_e, out_g))
    # reference output: the output node's words in the ref dump
    idx = json.loads((a.ref / "index.json").read_text())
    vals = np.load(a.ref / "values.npz")
    out_node = next(n for n in reversed(ex_e.nodes) if n["op"] == "output")
    out_ids = [x["node_id"] for x in out_node["args"][0]] if isinstance(out_node["args"][0], list) else \
        [out_node["args"][0]["node_id"]]
    ref_ok = []
    for oid, t in zip(out_ids, out_g):
        key = idx.get(oid, {}).get("key") if isinstance(idx.get(oid), dict) else idx.get(oid)
        if key is None or key not in vals:
            ref_ok.append(None)
            continue
        ref_ok.append(bool(np.array_equal(vals[key].reshape(-1).view(words(t).dtype), words(t).reshape(-1))))
    res["graph_equals_reference_output"] = ref_ok
    # replay on different inputs (perturb float inputs by swapping in a permutation of their own values)
    g = torch.Generator(device="cpu").manual_seed(1)
    t2 = [x[..., torch.randperm(x.shape[-1], generator=g).to(x.device)].contiguous() if x.is_floating_point() and x.dim()
          else x for x in tensors]
    o2e, _ = eager(t2)
    o2g, _ = graph(t2)
    res["graph_equals_eager_new_inputs"] = all(np.array_equal(words(x), words(y)) for x, y in zip(o2e, o2g))

    def bench(fn):
        ts = []
        for _ in range(a.calls):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(tensors)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)
    res["eager_s"], res["graph_s"] = bench(eager), bench(graph)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
