"""Write a single-step Multi-Task DiT capture-case bundle for atlas-torchao's per-phase FX tools.

atlas-torchao's src/scripts/tile_flow/make_loop_manifest.py (dit) and policy_fx_capture_phases.py (dit encode|modulate|step)
read their capture cases from an existing single-step bundle (--single-step-bundle); the driver that made TRI's bundle
is outside that repository. This writes the same inputs for a quantized export of our fine-tuned checkpoint:

  OUT/bundle_manifest.json   model.checkpoint.snapshot (the export's checkpoint dir) and its config.json sha256
  OUT/fx/fixtures.safetensors  case_i.input_0..5 = (state, images, input_ids, attention_mask, noisy_actions, timestep),
                               case_i.output_0 = the predicted noise, i.e. one full denoising-step boundary
                               noise_predictor(noisy_actions, timestep, conditioning_vec=observation_encoder.encode(obs))
  OUT/fx/parity.json         {"cases": [{"inputs": [...], "outputs": [...]}]}

The policy is the quantized export rebuilt exactly as policy_fx_capture_phases.load_dit builds it (ref_conv replay,
no recalibration). Observations are frames of eval_policy.make_data (the export's dataset and seed: its held-out test
episodes), run through the checkpoint's own processors with the export's rename map, then the policy's _prepare_batch
(the observation history comes from the dataset's delta timestamps, as eval_policy.predict_chunk does offline).
Each case gets its own frame, a seeded Gaussian noisy-action tensor (the dtype conditional_sample uses: the model's) and
a different scheduler timestep, so the cases are distinct. Nothing here quantizes or changes weights.

usage (dit env): python make_single_step_bundle.py --export-dir EXPORT --out OUT [--n-cases 4] [--device cpu]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
ATLAS_TORCHAO_SRC = config.ATLAS_TORCHAO / "src"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-cases", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--noise-seed", type=int, default=0)
    a = ap.parse_args()
    export_dir, out = Path(a.export_dir).resolve(), Path(a.out)
    if out.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {out}")
    if a.n_cases < 2:
        raise SystemExit("--n-cases must be >= 2 (fx parity needs two distinct input cases)")

    sys.path.insert(0, str(ATLAS_TORCHAO_SRC))
    sys.path.insert(0, str(ATLAS_TORCHAO_SRC / "scripts" / "tile_flow"))
    import eval_policy
    import policy_fx_capture_phases as cap
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.constants import OBS_IMAGES, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
    from safetensors.torch import save_file

    manifest = json.loads((export_dir / "manifest.json").read_text())
    prov = manifest["provenance"]
    ckpt = Path(manifest["model"]["id"])
    policy, cfg = cap.load_dit(export_dir, a.device)
    policy.eval()

    argv = list(prov.get("argv") or [])   # the export's eval_policy command line (--rename-map is recorded only there)
    rename = json.loads(argv[argv.index("--rename-map") + 1]) if "--rename-map" in argv else {}
    overrides = {"device_processor": {"device": a.device}}
    if rename:
        overrides["rename_observations_processor"] = {"rename_map": rename}
    preprocess, _ = make_pre_post_processors(cfg, pretrained_path=str(ckpt), preprocessor_overrides=overrides)

    ds, _, test_eps, idx = eval_policy.make_data(cfg, prov["lerobot_dataset"], 5, a.n_cases, int(prov["eval_seed"]))
    n_steps = int(policy.objective.num_inference_steps)
    timesteps = [round((n_steps - 1) * (1 - i / (a.n_cases - 1))) for i in range(a.n_cases)]   # e.g. 99, 66, 33, 0
    gen = torch.Generator().manual_seed(a.noise_seed)
    model_dtype = next(policy.noise_predictor.parameters()).dtype

    fixtures, cases, record = {}, [], []
    with torch.no_grad():
        for i, (frame, t) in enumerate(zip(idx, timesteps)):
            batch = eval_policy.to_batch(ds[frame], preprocess)
            b = policy._prepare_batch({k: v for k, v in batch.items() if k != "action"})
            state, images = b[OBS_STATE], b[OBS_IMAGES]
            ids, mask = b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK]
            noisy = torch.randn((state.shape[0], cfg.horizon, cfg.action_feature.shape[0]), generator=gen
                                ).to(device=a.device, dtype=model_dtype)
            timestep = torch.full((state.shape[0],), t, dtype=torch.long, device=a.device)
            cond = cap.DiTEncode(policy).eval()(state, images, ids, mask)
            pred = cap.DiTStep(policy).eval()(cond, noisy, timestep)
            args = (state, images, ids, mask, noisy, timestep)
            ins = [f"case_{i}.input_{j}" for j in range(len(args))]
            outs = [f"case_{i}.output_0"]
            fixtures.update({k: v.detach().cpu().contiguous() for k, v in zip(ins, args)})
            fixtures[outs[0]] = pred.detach().cpu().contiguous()
            cases.append({"inputs": ins, "outputs": outs})
            record.append({"frame_index": int(frame), "timestep": int(t),
                           "shapes": {k: list(v.shape) for k, v in zip(ins + outs, list(args) + [pred])},
                           "dtypes": {k: str(v.dtype) for k, v in zip(ins + outs, list(args) + [pred])}})
            print(f"case {i}: frame {frame}, t={t}, cond {tuple(cond.shape)}, noise pred {tuple(pred.shape)} {pred.dtype}",
                  flush=True)

    (out / "fx").mkdir(parents=True)
    save_file(fixtures, str(out / "fx" / "fixtures.safetensors"))
    (out / "fx" / "parity.json").write_text(json.dumps({"cases": cases}, indent=2))
    here = Path(__file__).resolve()
    (out / "bundle_manifest.json").write_text(json.dumps({
        "schema": "DiT-quant single-step DiT capture cases (input to atlas-torchao tile_flow dit tools; not an FX graph)",
        "model": {"id": str(ckpt), "checkpoint": {"snapshot": str(ckpt), "config_json_sha256": sha256(ckpt / "config.json")}},
        "export": {"dir": str(export_dir), "manifest_sha256": sha256(export_dir / "manifest.json"),
                   "recipe": manifest.get("recipe", {}).get("algo")},
        "cases": {"source": "eval_policy.make_data held-out test episodes", "dataset": prov["lerobot_dataset"],
                  "seed": prov["eval_seed"], "test_episodes": test_eps, "noise_seed": a.noise_seed,
                  "rename_map": rename, "cases": record},
        "boundary": "noise_predictor(noisy_actions, timestep, conditioning_vec=observation_encoder.encode(obs)); "
                    "quantized export, ref_conv replay",
        "driver": str(here), "driver_sha256": sha256(here)}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
