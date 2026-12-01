"""AWQ fold exactness on the Multi-Task DiT (atlas-torchao gptq_awq folds=dit), before any quantization.

    python dit/check_awq_folds.py --policy CKPT [--dtype float32|bfloat16] [--n-frames 4]

Calibrates gptq_awq:method=awq,folds=dit on the same calibration frames eval_policy uses, applies its folds
(prepare) to the float model WITHOUT quantizing, and compares action chunks (same frames, same seeds) against
the unfolded model. Folding is exact in real arithmetic, so in float32 the difference must be at rounding level;
in BF16 it is the rounding of the folded parameters. Also prints the fold report (groups folded / refused).
"""
import argparse
import json
import sys

import torch

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
import algos  # noqa: E402
import eval_policy as ep  # noqa: E402

RENAME = '{"observation.images.image": "observation.images.agentview", "observation.images.wrist_image": "observation.images.wrist"}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n-frames", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    args = ep.build_parser().parse_args(
        ["--policy", a.policy, "--dataset", "local/libero_spatial_pad32", "--rename-map", RENAME, "--seed", "0",
         "--n-frames", str(a.n_frames), "--modes", "ref_conv", "--algo", "gptq_awq:method=awq,folds=dit",
         "--device", "cuda", "--dtype", a.dtype, "--out", "/dev/null"])
    dtype = ep.torch_dtype(args.dtype)
    cfg0 = ep.load_config(args.policy, args.device)
    rename = ep.camera_rename_map(cfg0, args.dataset, args.rename_map)
    ds, meta, test_eps, idx = ep.make_data(cfg0, args.dataset, args.n_test_episodes, args.n_frames, args.seed)
    norm, norm_stats = ep.setup_normalization(args, cfg0, rename, ds, idx)
    policy, cfg = ep.load_policy(args.policy, args.device, dtype, args.no_compile)
    pre, post = ep.build_processors(cfg, args, rename, norm_stats)
    batches_fn = ep._calib_loader([], args, cfg, pre, norm)
    frames = [ep.to_batch(ds[i], pre) for i in idx]

    def actions():
        out = []
        with torch.no_grad():
            for j, b in enumerate(frames):
                policy.reset()
                out.append(ep.predict_chunk(policy, dict(b), 1000 + j, args.device).float().cpu())
        return torch.stack(out)

    before = actions()
    algo = algos.make("gptq_awq:method=awq,folds=dit")
    awq = algo.members[0] if hasattr(algo, "members") else algo
    batches, run, rec = batches_fn()
    summary = awq.calibrate(policy, batches, run)
    prep = awq.prepare(policy, "ref_conv")
    after = actions()
    d = (after - before)
    res = {"dtype": args.dtype, "frames": len(frames),
           "rel_l2": float(d.norm() / before.norm()), "max_abs": float(d.abs().max()),
           "foldable_groups": len(summary["foldable_groups"]), "refused_groups": summary["refused_groups"],
           "folded": len(prep["awq_folded"]),
           "alpha_picks": {k: v["weight"] for k, v in list(prep["alpha_picks"].items())[:60]},
           "groups": summary["foldable_groups"]}
    print(json.dumps({k: v for k, v in res.items() if k not in ("alpha_picks", "groups")}, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
