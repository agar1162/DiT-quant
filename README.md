# DiT-quant

LeRobot's **Multi-Task DiT** on LIBERO-Spatial, from fine-tuning to FP8 to **chip-exact** numerics: the same model run
on a GPU model of the Atlas chip's arithmetic (every op as atlascc's compiled plan places it, bit-identical to atlascc's
`reference_eval`), driving the simulator.

    fine-tune (BF16)  →  FP8 export (PTQ: RTN / GPTQ / AWQ+GPTQ, or QAFT)  →  compile (atlascc)  →  chip-exact LIBERO eval

Results: [`docs/results.md`](docs/results.md).

## Setup

```bash
git clone --recurse-submodules https://github.com/agar1162/DiT-quant.git DiT-quant && cd DiT-quant
cp .env.local.example .env.local      # DIT_ENV (conda env), HF_HOME, ATLASCC_ACTIVATE; optional data paths
./setup.sh BASE_CONDA_ENV             # submodules + patches/, the env, LIBERO config, fpEX model, base checkpoint
```

## Layout

| Where | What |
|---|---|
| `dit/config.sh`, `dit/config.py` | every path, constant and quantization recipe (machine values from `.env.local`) |
| `dit/finetune/` | `prepare_data.sh` + `make_episode_list.py` + `make_padded_dataset.py` (training data, state 8 → 32), `repair_base_checkpoint.py`, `train_bf16.py` (FP32 masters + BF16 autocast), `to_bf16_checkpoint.py` |
| `dit/quantize/` | `check_awq_folds.py`, `fp8_embeddings.py` (all-FP8), `offline_metric.sh` (action error vs BF16 / ground truth), `qaft_init_checkpoint.py` + `qaft_check_parity.py` (QAFT on an AWQ+GPTQ export) |
| `dit/compile/` | the chip phases: `make_single_step_bundle.py`, `capture_phases.py` (bit-identical rewrites atlascc accepts), `capture_deploy.sh` (capture → verify → `atlascc deploy`), `reuse_plan.sh` + `plan_reuse_gate.py` (new weights, same compiled plan) |
| `dit/numerics/` | the GPU numerics model: `executor_dit.py` (DiT routes on smolVLA-quant's `fx_executor`), `chunk_dit.py` (`ChipDiT`: one action chunk), `ref_dump.py` (atlascc decisions + reference values), `run_verify.py` / `verify_chunk.sh` / `graph_check.py` (0-mismatch checks), `profile_phase.py` |
| `dit/eval/` | `eval_libero.py` + `libero_io.py` + `policy.py` (BF16 / FP8 / chip-exact), `merge_eval_shards.py`, `check_init_overlap.py`, `plot_progress.py`, `plot_2k_compare.py` |
| `scripts/` | tmux launchers: `train.sh`, `eval.sh`, `eval_sharded.sh`, `qaft.sh` |
| `patches/` | our DiT support inside upstream code, applied by `setup.sh`: `atlas-torchao-dit.patch` (AWQ `folds=dit`: CLIP + AdaLN), `qaft-dit.patch` (DiT hooks, QAFT on an export) |
| `third_party/` | submodules: `atlas-torchao` (FP8 export), `qaft` (QAFT trainer), `smolVLA-quant` (`fx_executor` + the MXU / VPU functional models), `LIBERO` |
| `runs/`, `evals/` | data (untracked) |

## Flow (matched to atlas-ft)

The default recipe (`DIT_RECIPE=loren` in `dit/config.sh`) is Loren Hung's atlas-ft flow for SmolVLA
(`finetune/train_spatial30k_fp32m.sh` + `finetune/spatial30k_eval.sh`) with the DiT plugged in, so the two models are
compared on the same data, schedule and evaluation:

| | atlas-ft (SmolVLA) | DiT-quant (`DIT_RECIPE=loren`) |
|---|---|---|
| data | `lerobot/libero` @ a1aaacb7, task_index 30–39 (432 LIBERO-Spatial demos) | same (`dit/finetune/prepare_data.sh`); state 8 → 32 for the DiT |
| schedule | LR 1e-4, 1,000 warmup steps, cosine over 30,000 steps to 2.5e-6 | same (`cosine_decay_with_warmup`) |
| precision, batch, steps, seed | FP32 masters + BF16 autocast, 64, 30k (checkpoints every 2k), 1000 | same |
| optimizer | SmolVLA's AdamW | the DiT's Adam, 0.1x vision-encoder LR (model-specific) |
| eval | 50 eps/task, LIBERO initial states, 400 steps, 30 settle steps, env seed 42, binarized gripper | same |
| actions per policy call | 24 | 16 (the DiT checkpoint's `n_action_steps`; `DIT_EVAL_ACTIONS`) |

`DIT_RECIPE=original` reproduces the first DiT run in `docs/results.md` (an earlier LIBERO-Spatial copy at 512²,
429 demos, no warmup); new runs use `lerobot/libero`. The gripper convention of a checkpoint (0/1 or -1/+1) is detected from its saved action
statistics. All from the repo root; long runs open a tmux session; `. dit/config.sh` gives every path and recipe.

**1. Data** (once)
```bash
dit/finetune/prepare_data.sh          # download lerobot/libero @ a1aaacb7, pad the state to 32, select the 432 episodes
```

**2. Fine-tune** (30k steps from TRI's checkpoint; the 2k and 30k checkpoints are also cast to BF16)
```bash
scripts/train.sh                      # -> $DIT_TRAIN_DIR/{checkpoints, ckpt002000_bf16, ckpt030000_bf16, final_bf16}
```

**3. Quantize to FP8** (atlas-torchao export; recipes `RECIPE_RTN | RECIPE_AWQ_GPTQ | RECIPE_GPTQ | RECIPE_ALL_FP8`)
```bash
(cd $ATLAS_TORCHAO && PYTHONPATH=src $DIT_PY src/eval_policy.py --policy $DIT_TRAIN_DIR/ckpt030000_bf16 \
   --dataset $DIT_DATASET --rename-map "$DIT_RENAME" --seed 0 --n-frames 2 --modes ref_conv --export-only \
   --algo "$RECIPE_RTN" --device cuda --export-dir OUT/export --out OUT/export.json)
dit/quantize/offline_metric.sh NAME $DIT_TRAIN_DIR/ckpt030000_bf16 OUT/export     # offline action error vs BF16
```

**4. Evaluate in LIBERO** (500 episodes, 10 shards; per-episode seeds, so rows are paired episode by episode)
```bash
EPISODE_SEED=0 scripts/eval_sharded.sh NAME $DIT_TRAIN_DIR/ckpt030000_bf16 evals/NAME 0 50 10      # BF16
FP8_MODE=ref_conv EPISODE_SEED=0 scripts/eval_sharded.sh NAME OUT/export evals/NAME 0 50 10      # FP8 (emulated)
EXTRA_ARGS="--chip OUT" FP8_MODE=ref_conv EPISODE_SEED=0 \
  scripts/eval_sharded.sh NAME OUT/export evals/NAME 1 50 10                                      # chip-exact
```
An episode whose frame the compiled chip program refuses (a domain guard, as atlascc's `reference_eval` would) is
recorded as refused, not as a success or failure. `--first-trial` resumes a shard (from episode 0 the run is exactly
reproducible; a resumed shard does not replay the simulator's history).

**5. Chip phases** (atlascc-20261128; the compiled plan in `$DIT_PHASES` is reused for new weights of the same model)
```bash
CAPTURE_EXTRA='--rowwise-check' dit/compile/reuse_plan.sh OUT     # capture -> graph gate -> reference -> 0-mismatch verify
CAPTURE_ARGS='--distinct-mlp-chunks --vision-mlp-chunks 2 --text-gelu-promoted' \
  dit/compile/capture_deploy.sh OUT encode_vision encode_text modulate step      # full compile (hours), new graphs only
```

## How chip-exact runs
```
eval_libero.py --chip P ─> eval/policy.py DiTPolicy ─> ChipActions (replaces LeRobot's _generate_actions)
   └─ numerics/chunk_dit.py ChipDiT: host glue + encode_vision×4 + encode_text + modulate + 100×(step + host DDPM)
        └─ numerics/executor_dit.py DiTExecutor, per phase
             ├─ graph + weights:  P/atlascc_v2/<phase>/capture/
             ├─ what runs where:  P/chipexact/<phase>_ref/routes.json   (atlascc's compiled decisions)
             └─ unit arithmetic:  smolVLA-quant fx_executor (MXU: ipt_cuda, VPU: vec_cuda, host: cc1128), CUDA graphs
```
Host glue in PyTorch: image resize + CLIP's patch conv (no convolution in atlascc), token lookup, the concat of the
encoder outputs, and the DDPM update + noise between steps.
