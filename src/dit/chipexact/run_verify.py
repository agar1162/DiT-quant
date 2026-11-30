"""Byte-for-byte check of the DiT GPU executor against atlascc's per-node reference (ref_dump.py), zero tolerance.

Uses fx_executor.verify's own isolated / free_run / summarize (Loren Hung's, unmodified) with DiTExecutor.
  isolated  every node computed from the reference's values of its inputs (names a bad node without cascade)
  run       the whole phase free-running from its inputs; every node compared as it is produced

usage (dit env): python run_verify.py {isolated,run} DEPLOY_DIR REF_DIR OUT.json [--variant b97b2f5] [--device cuda]
  DEPLOY_DIR  an atlascc deploy directory (capture/, target-rules.json); REF_DIR  ref_dump.py's output
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from executor_dit import DiTExecutor  # noqa: E402

from fx_executor.verify import Reference, free_run, isolated, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["isolated", "run"])
    ap.add_argument("deploy", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variant", default="b97b2f5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--slow-host", action="store_true", help="host ops through reference_eval.host.call only")
    ap.add_argument("--inputs", type=Path, help="run mode: supplied inputs (input_NNN npz), as given to ref_dump.py")
    a = ap.parse_args()
    t0 = time.time()
    ref = Reference(a.ref)
    ex = DiTExecutor(a.deploy / "capture", a.ref / "routes.json", a.deploy / "target-rules.json", device=a.device,
                     variant=a.variant, fast_host=not a.slow_host)
    extra = {"mode": a.mode, "deploy": str(a.deploy), "variant": a.variant, "fast_host": not a.slow_host}
    if a.mode == "isolated":
        rows = isolated(ex, ref)
        res = summarize(rows, ref, ex, t0, extra)
    else:
        rows, error, secs = free_run(ex, ref, supplied=a.inputs)
        res = summarize(rows, ref, ex, t0, {**extra, "executor_error": error, "run_seconds": secs,
                                            "inputs": str(a.inputs) if a.inputs else "capture"})
    res["host_calls"] = ex.host_calls
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_kind",)}, indent=1)[:3000])
    for k, v in res["per_kind"].items():
        print(f"{v['nodes']:5d} {v['words']:11d} {v['mismatches']:8d}  {k}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
