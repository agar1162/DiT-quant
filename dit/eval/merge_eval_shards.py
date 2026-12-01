"""Merge the shard summaries of launch_dit_eval_sharded.sh into OUT/summary.json and print the overall line."""
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
parts = [json.loads(p.read_text()) for p in sorted(out.glob("shard*/summary.json"))]
per = {}
for p in parts:                      # a task may be split over several shards (a resumed shard): add them up
    for t, r in p["per_task"].items():
        a = per.setdefault(t, {"task": r["task"], "successes": 0, "trials": 0, "refused": []})
        a["successes"] += r["successes"]; a["trials"] += r["trials"]; a["refused"] += r.get("refused", [])
for r in per.values():
    r["success_rate"] = r["successes"] / r["trials"] if r["trials"] else None
per = dict(sorted(per.items(), key=lambda kv: int(kv[0])))
s, n = sum(r["successes"] for r in per.values()), sum(r["trials"] for r in per.values())
chip = [p["chip"] for p in parts if p.get("chip")]
chip = ({"chunks": sum(c["chunks"] for c in chip), "seconds": round(sum(c["seconds"] for c in chip), 1),
         "chip_phases": chip[0]["chip_phases"], "ptq_dir": chip[0].get("ptq_dir")} if chip else None)
summary = {**{k: parts[0][k] for k in ("ckpt", "export", "suite")}, "chip": chip,
           "overall_success_rate": s / n, "successes": s,
           "episodes": n, "refused": sum(len(r.get("refused", [])) for r in per.values()), "per_task": per, "shards": len(parts), "args": parts[0]["args"]}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"OVERALL {summary['suite']}: {100 * s / n:.1f}% ({s}/{n}) from {len(parts)} shards -> {out / 'summary.json'}")
