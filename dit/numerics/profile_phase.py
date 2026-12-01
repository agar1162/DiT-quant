"""Where one chip-exact phase call spends its time: per (target, route) node class, CUDA-synchronized.

    python dit/numerics/profile_phase.py DEPLOY REF [--repeat 2] [--defer] [--out J]

Runs the phase on its capture inputs (ChipPhase path: keep_env=False) with DiTExecutor.call wrapped by a timer.
The first call includes table builds / kernel compilation; the last repeat is the steady state reported.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
from dit.numerics.executor_dit import DiTExecutor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deploy", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--defer", action="store_true", help="queue domain checks, resolve once at the end")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ex = DiTExecutor(a.deploy / "capture", a.ref / "routes.json", a.deploy / "target-rules.json", device="cuda")
    orig = ex.call
    stats = defaultdict(lambda: [0, 0.0])

    def timed(node, args, kwargs):
        r = ex.routes.get(node["id"], {})
        key = f'{node.get("target")} [{"+".join(r.get("selected_routes") or ["-"])}]'
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        v = orig(node, args, kwargs)
        torch.cuda.synchronize()
        s = stats[key]
        s[0] += 1
        s[1] += time.perf_counter() - t0
        return v

    ex.call = timed
    runs = []
    for i in range(a.repeat):
        stats.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            ex.run(inputs=None, keep_env=False, defer=a.defer)
        torch.cuda.synchronize()
        runs.append(time.perf_counter() - t0)
    rows = sorted(((k, n, t) for k, (n, t) in stats.items()), key=lambda r: -r[2])
    total = sum(t for _, _, t in rows)
    print(f"runs (s): {[round(r, 2) for r in runs]}   steady-state node time {total:.2f} s")
    for k, n, t in rows[:25]:
        print(f"{t:9.3f} s {100 * t / total:5.1f}%  x{n:<5d} {k}")
    if a.out:
        json.dump({"runs_s": runs, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
