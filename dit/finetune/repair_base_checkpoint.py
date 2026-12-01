"""Save TRI's Multi-Task DiT with atlas-torchao's checkpoint-key repair applied, as the fine-tuning start point.

With newer transformers, 395 CLIP keys of TRI-ML/multitask-dit-robosuite-wrist-diffusion-064000 load one module
level too shallow; lerobot's non-strict load then silently keeps stock CLIP weights for them
(atlas-torchao docs/algos/atlas_v1.md "DiT after checkpoint repair", src/loaders/ckpt_keys.py).
atlas-torchao's eval_policy.load_policy repairs the nesting (or refuses); this saves that policy with
save_pretrained, copies the checkpoint's processor files unchanged, and records the repair.

usage (dit env): python repair_base_checkpoint.py OUT_DIR [--policy TRI-ML/multitask-dit-robosuite-wrist-diffusion-064000]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
ATLAS_TORCHAO_SRC = config.ATLAS_TORCHAO / "src"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--policy", default="TRI-ML/multitask-dit-robosuite-wrist-diffusion-064000")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {out}")

    sys.path.insert(0, str(ATLAS_TORCHAO_SRC))
    import eval_policy
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(a.policy)) if not Path(a.policy).is_dir() else Path(a.policy)
    policy, _ = eval_policy.load_policy(str(src), "cpu", torch.float32)
    repair = policy.checkpoint_key_repair
    print(f"key repair: {repair.get('n_remapped')} keys remapped, rules {repair.get('rules')}")

    out.mkdir(parents=True)
    policy.save_pretrained(out)
    for p in src.iterdir():  # processors (normalizer stats), README, train_config: copied as shipped
        if p.is_file() and not (out / p.name).exists():
            shutil.copy2(p, out / p.name)
    (out / "checkpoint_key_repair.json").write_text(json.dumps(
        {"source": a.policy, "snapshot": str(src), "repair": repair}, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
