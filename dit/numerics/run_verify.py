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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
from dit.numerics.executor_dit import DiTExecutor  # noqa: E402

from fx_executor.verify import Reference, free_run, isolated, summarize  # noqa: E402


def split_rows(rows, ex, raw_routes):
    """Loren's verify.split_rows (strict_verified vs diagnostic_only), extended to this harness: the seeds are the
    executor's relaxed guards plus every node whose reference was not stock reference_eval (dictated placements,
    harness-supplied ops); every node depending on a seed is diagnostic_only too."""
    seeds = {nid for nid, r in raw_routes.items() if r.get("dictated") or r.get("supplied")}
    seeds |= set(getattr(ex.dev, "relaxed", {}) or {})
    diag = ex.downstream(seeds) if seeds else set()
    out = {}
    for name, sel in (("strict_verified", lambda r: r["id"] not in diag), ("diagnostic_only", lambda r: r["id"] in diag)):
        rs = [r for r in rows if sel(r)]
        out[name] = {"nodes": len(rs), "words": int(sum(r["words"] for r in rs)),
                     "mismatched_words": int(sum(r["bad"] for r in rs))}
    out["seeds"] = {nid: (raw_routes.get(nid, {}).get("dictated") or raw_routes.get(nid, {}).get("supplied")
                          or "relaxed guard") for nid in sorted(seeds)}
    return out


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
    res["split"] = split_rows(rows, ex, json.loads((a.ref / "routes.json").read_text()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_kind", "split")}, indent=1)[:3000])
    sp = res["split"]
    print(f"strict_verified: {sp['strict_verified']}\ndiagnostic_only: {sp['diagnostic_only']}  "
          f"(seeds: {len(sp['seeds'])})")
    for k, v in res["per_kind"].items():
        print(f"{v['nodes']:5d} {v['words']:11d} {v['mismatches']:8d}  {k}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
