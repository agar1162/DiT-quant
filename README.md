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
| `dit/finetune/` | `make_padded_dataset.py` (state 8 → 32), `repair_base_checkpoint.py`, `train_bf16.py` (FP32 masters + BF16 autocast), `to_bf16_checkpoint.py` |
| `dit/quantize/` | `check_awq_folds.py`, `fp8_embeddings.py` (all-FP8), `offline_metric.sh` (action error vs BF16 / ground truth), `qaft_init_checkpoint.py` + `qaft_check_parity.py` (QAFT on an AWQ+GPTQ export) |
| `dit/compile/` | the chip phases: `make_single_step_bundle.py`, `capture_phases.py` (bit-identical rewrites atlascc accepts), `capture_deploy.sh` (capture → verify → `atlascc deploy`), `reuse_plan.sh` + `plan_reuse_gate.py` (new weights, same compiled plan) |
| `dit/numerics/` | the GPU numerics model: `executor_dit.py` (DiT routes on smolVLA-quant's `fx_executor`), `chunk_dit.py` (`ChipDiT`: one action chunk), `ref_dump.py` (atlascc decisions + reference values), `run_verify.py` / `verify_chunk.sh` / `graph_check.py` (0-mismatch checks), `profile_phase.py` |
| `dit/eval/` | `eval_libero.py` + `libero_io.py` + `policy.py` (BF16 / FP8 / chip-exact), `merge_eval_shards.py`, `check_init_overlap.py` |
| `scripts/` | tmux launchers: `train.sh`, `eval.sh`, `eval_sharded.sh`, `qaft.sh` |
| `patches/` | our DiT support inside upstream code, applied by `setup.sh`: `atlas-torchao-dit.patch` (AWQ `folds=dit`: CLIP + AdaLN), `qaft-dit.patch` (DiT hooks, QAFT on an export) |
| `third_party/` | submodules: `atlas-torchao` (FP8 export), `qaft` (QAFT trainer), `smolVLA-quant` (`fx_executor` + the MXU / VPU functional models), `LIBERO` |
| `runs/`, `evals/` | data (untracked) |

## Flow

All from the repo root; long runs open a tmux session. `. dit/config.sh` gives `$DIT_FINAL`, `$RECIPE_*`, ...

**1. Fine-tune** (30k steps from TRI's checkpoint)
```bash
scripts/train.sh                     # -> $DIT_RUNS/dit_spatial/train/{checkpoints, final_bf16}
```

**2. Quantize to FP8** (atlas-torchao export; recipes `RECIPE_RTN | RECIPE_GPTQ | RECIPE_AWQ_GPTQ | RECIPE_ALL_FP8`)
```bash
(cd $ATLAS_TORCHAO && PYTHONPATH=src $DIT_PY src/eval_policy.py --policy $DIT_FINAL --dataset $DIT_DATASET \
   --rename-map "$DIT_RENAME" --seed 0 --n-frames 2 --modes ref_conv --export-only --algo "$RECIPE_AWQ_GPTQ" \
   --device cuda --export-dir OUT/export --out OUT/export.json)
dit/quantize/offline_metric.sh NAME $DIT_FINAL OUT/export          # offline action error
MODE=qaft scripts/qaft.sh 0 0                                       # or QAFT (1k steps) -> export -> eval
```

**3. Compile the chip phases** (atlascc-20261128; CPU, hours for a new model)
```bash
CAPTURE_ARGS='--distinct-mlp-chunks --vision-mlp-chunks 2 --text-gelu-promoted' \
  dit/compile/capture_deploy.sh OUT encode_vision encode_text modulate step
CAPTURE_EXTRA='--rowwise-check' dit/compile/reuse_plan.sh OUT     # new weights of a compiled model: minutes
```
Then per phase: `ref_dump.py` (atlascc's decisions + reference), `run_verify.py` (executor vs reference: 0 mismatched
words, split into strict-verified and diagnostic nodes). `reuse_plan.sh` does both.

**4. Evaluate in LIBERO** (50 episodes per task, 5 shards, per-episode seeds so rows are paired)
```bash
EPISODE_SEED=0 scripts/eval_sharded.sh SESSION $DIT_FINAL evals/NAME 0 50 5            # BF16
EPISODE_SEED=0 scripts/eval_sharded.sh SESSION OUT/export evals/NAME 0 50 5            # FP8 (native)
EXTRA_ARGS="--chip OUT" FP8_MODE=ref_conv EPISODE_SEED=0 \
  scripts/eval_sharded.sh SESSION OUT/export evals/NAME 1 50 5                         # chip-exact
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
