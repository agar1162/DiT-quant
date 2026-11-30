"""Copy a LIBERO LeRobot (v3.0) dataset with observation.state zero-padded to the width TRI's Multi-Task DiT expects.

TRI-ML/multitask-dit-robosuite-wrist-diffusion-064000 takes a 32-wide state; LIBERO records 8 values
(eef xyz, eef axis-angle, 2 gripper joints). The state width sets the conditioning vector that every
DiT block's adaLN reads, so padding (instead of re-initialising the state input) keeps every pretrained weight.

  - data/*.parquet: observation.state padded with zeros to --width (the 8 real values first)
  - meta/info.json: observation.state shape [width], names extended with pad_8..pad_31
  - meta/stats.json and the per-episode stats in meta/episodes: the real dims keep their stats; padded dims get
    min -1, max 1, mean 0, std 1, so a padded 0 normalises to 0 under MIN_MAX and MEAN_STD alike, and every
    dim has a positive range (atlas-torchao's normalization guard refuses a zero range)
  - videos/ and meta/tasks.parquet: hard links (no extra disk); everything else copied

The source dataset is never modified.

usage: python make_padded_dataset.py SRC_DIR DST_DIR [--width 32]
  DST_DIR under $HF_HOME/lerobot/<org>/<name> lets lerobot-train and atlas-torchao's eval_policy.py load it by
  repo id <org>/<name> (eval_policy.py takes a repo id, not a path).
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

KEY = "observation.state"
PAD_STATS = {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 1.0}


def pad_vec(v, width, fill):
    v = list(v)
    if len(v) > width:
        raise ValueError(f"state already wider ({len(v)}) than --width {width}")
    return v + [fill] * (width - len(v))


def pad_data_table(table, width):
    col = table.column(KEY).to_pylist()
    padded = pa.array([pad_vec(v, width, 0.0) for v in col], type=pa.list_(pa.float32()))
    return table.set_column(table.schema.get_field_index(KEY), KEY, padded)


def pad_episode_stats(table, width):
    for stat, fill in PAD_STATS.items():
        name = f"stats/{KEY}/{stat}"
        if name not in table.column_names:
            continue
        i = table.schema.get_field_index(name)
        rows = table.column(name).to_pylist()
        table = table.set_column(i, pa.field(name, table.schema.field(i).type),
                                 pa.array([pad_vec(r, width, fill) for r in rows], type=table.schema.field(i).type))
    return table


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--width", type=int, default=32)
    a = ap.parse_args()
    src, dst = Path(a.src).resolve(), Path(a.dst).resolve()
    if not (src / "meta" / "info.json").is_file():
        raise SystemExit(f"not a LeRobot dataset: {src}")
    if dst.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {dst}")

    info = json.loads((src / "meta" / "info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise SystemExit(f"expected a v3.0 dataset, got {info.get('codebase_version')}")
    n_real = info["features"][KEY]["shape"][0]

    for p in sorted(src.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if rel.parts[0] == "data" and p.suffix == ".parquet":
            pq.write_table(pad_data_table(pq.read_table(p), a.width), out)
        elif rel.parts[:2] == ("meta", "episodes") and p.suffix == ".parquet":
            pq.write_table(pad_episode_stats(pq.read_table(p), a.width), out)
        elif rel.parts[0] == "videos" or rel == Path("meta/tasks.parquet"):
            link_or_copy(p, out)
        elif rel in (Path("meta/info.json"), Path("meta/stats.json")):
            continue  # rewritten below
        else:
            shutil.copy2(p, out)

    feat = info["features"][KEY]
    feat["shape"] = [a.width]
    names = feat.get("names")
    pad_names = [f"pad_{i}" for i in range(n_real, a.width)]
    if isinstance(names, dict) and names:
        k = next(iter(names))
        names[k] = list(names[k]) + pad_names
    elif isinstance(names, list):
        feat["names"] = names + pad_names
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    stats = json.loads((src / "meta" / "stats.json").read_text())
    for stat, fill in PAD_STATS.items():
        if stat in stats[KEY]:
            stats[KEY][stat] = pad_vec(stats[KEY][stat], a.width, fill)
    (dst / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))

    (dst / "meta" / "padding.json").write_text(json.dumps(
        {"source": str(src), "key": KEY, "real_dims": n_real, "width": a.width,
         "pad_value": 0.0, "pad_stats": PAD_STATS}, indent=2))
    print(f"wrote {dst}: {KEY} {n_real} -> {a.width}")


if __name__ == "__main__":
    main()
