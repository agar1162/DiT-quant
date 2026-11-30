"""Write a BF16 copy of a LeRobot policy checkpoint (a `pretrained_model` directory).

Training keeps FP32 master weights (src/dit/train_bf16.py); this rounds every floating-point parameter and buffer
to bfloat16 (round-to-nearest-even, torch's cast) and saves it with save_pretrained. Every other file and folder
of the checkpoint (pre/post-processor configs, normalization stats, the processor's tokenizer/ folder,
train_config.json) is copied unchanged. The source directory is never modified.
A record of the cast (source, dtypes before/after, parameter count) goes to bf16_cast.json.

usage (dit env): python to_bf16_checkpoint.py SRC_PRETRAINED_MODEL_DIR DST_DIR
"""
import argparse
import json
import shutil
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    src, dst = Path(a.src).resolve(), Path(a.dst).resolve()
    if not (src / "config.json").is_file():
        raise SystemExit(f"not a pretrained_model directory: {src}")
    if dst.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {dst}")

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class

    cfg = PreTrainedConfig.from_pretrained(str(src))
    cfg.device = "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(str(src), config=cfg)
    before = sorted({str(p.dtype) for p in policy.parameters()})
    policy = policy.to(torch.bfloat16)
    after = {str(t.dtype) for t in list(policy.parameters()) + [b for b in policy.buffers() if b.is_floating_point()]}
    if after != {"torch.bfloat16"}:
        raise RuntimeError(f"not all floating tensors are bfloat16 after the cast: {after}")

    dst.mkdir(parents=True)
    policy.save_pretrained(dst)
    for p in src.iterdir():  # processors (normalization stats, tokenizer/), train_config: copied as written
        if (dst / p.name).exists():
            continue
        if p.is_dir():
            shutil.copytree(p, dst / p.name)
        elif p.is_file():
            shutil.copy2(p, dst / p.name)
    n = sum(p.numel() for p in policy.parameters())
    (dst / "bf16_cast.json").write_text(json.dumps(
        {"source": str(src), "dtypes_before": before, "dtypes_after": sorted(after), "parameters": n,
         "rounding": "torch .to(bfloat16), round to nearest even"}, indent=2))
    print(f"wrote {dst}: {n / 1e6:.1f}M parameters, {before} -> bfloat16")


if __name__ == "__main__":
    main()
