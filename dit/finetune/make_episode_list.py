"""Episode indices of a LeRobot v3 dataset whose task_index is in a range, as a JSON list (for --dataset.episodes).

    python dit/finetune/make_episode_list.py --root DATASET_ROOT [--task-indices 30-39] [--out FILE]

lerobot/libero holds all four LIBERO suites; task_index 30-39 are the 10 LIBERO-Spatial tasks (432 episodes at
revision a1aaacb7). Same selection as atlas-ft's finetune/make_episode_list.py.
"""
import argparse
import glob
import json

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task-indices", default="30-39", help="inclusive range A-B")
    ap.add_argument("--out")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.task_indices.split("-"))
    files = sorted(glob.glob(f"{a.root}/data/*/*.parquet"))
    if not files:
        raise SystemExit(f"no data/*/*.parquet under {a.root}")
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in files])
    eps = sorted(int(e) for e in d[(d.task_index >= lo) & (d.task_index <= hi)].episode_index.unique())
    text = json.dumps(eps, separators=(",", ":"))
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(text if not a.out else f"{len(eps)} episodes -> {a.out}")


if __name__ == "__main__":
    main()
