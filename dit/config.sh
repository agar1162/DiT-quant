# Paths and constants of the DiT flow, sourced by every shell script. Machine-specific values go in the untracked
# .env.local at the repo root (template: .env.local.example), read first; every value keeps one already set there or
# in the caller. dit/config.py reads the same .env.local for Python.
_DIT_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd "$_DIT_SRC/.." && pwd)}"
export DIT_SRC="$_DIT_SRC"                                                    # dit/
if [ -f "$REPO_ROOT/.env.local" ]; then set -a; . "$REPO_ROOT/.env.local"; set +a; fi

# machine (required: .env.local)
: "${DIT_ENV:?is not set: the conda env from setup.sh (set it in $REPO_ROOT/.env.local)}"
export DIT_PY="${DIT_PY:-$DIT_ENV/bin/python}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.cache/hf}"
export ATLASCC_ACTIVATE="${ATLASCC_ACTIVATE:-}"            # atlascc-20261128 install's `activate` (compile/ only)
export VPU_LUT_CACHE="${VPU_LUT_CACHE:-$REPO_ROOT/.cache/vpu_luts}"   # fx_executor's VPU lookup tables
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# third-party code: git submodules (setup.sh checks them out and applies patches/)
export ATLAS_TORCHAO="${ATLAS_TORCHAO:-$REPO_ROOT/third_party/atlas-torchao}"
export QAFT_REPO="${QAFT_REPO:-$REPO_ROOT/third_party/qaft}"
export FX_EXECUTOR_ROOT="${FX_EXECUTOR_ROOT:-$REPO_ROOT/third_party/smolVLA-quant}"
export LIBERO_ROOT="${LIBERO_ROOT:-$REPO_ROOT/third_party/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$REPO_ROOT/.libero}"       # written by setup.sh

# data (outside git: runs/ and evals/ are ignored)
export DIT_RUNS="${DIT_RUNS:-$REPO_ROOT/runs}"
export DIT_EVALS="${DIT_EVALS:-$REPO_ROOT/evals}"
export DIT_BASE_CKPT="${DIT_BASE_CKPT:-$DIT_RUNS/multitask-dit-tri-repaired}"
export DIT_PHASES="${DIT_PHASES:-$DIT_RUNS/dit_spatial/ptq/atlas_v1_awq_tile_static_keepconv}"  # compiled chip plan (reusable for any weights)

# Fine-tuning + eval recipe. DIT_RECIPE=loren (default): matched to atlas-ft (Loren Hung's SmolVLA flow,
# finetune/train_spatial30k_fp32m.sh + finetune/spatial30k_eval.sh), adapted to the DiT. DIT_RECIPE=original: the
# first DiT run (an earlier LIBERO-Spatial copy at 512x512, no warmup), kept only to reproduce docs/results.md.
export DIT_RECIPE="${DIT_RECIPE:-loren}"
case "$DIT_RECIPE" in
  loren)
    export DIT_LIBERO_REVISION="${DIT_LIBERO_REVISION:-a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4}"   # atlas-ft's pin
    export DIT_LIBERO_SRC="${DIT_LIBERO_SRC:-$DIT_RUNS/data/lerobot_libero_${DIT_LIBERO_REVISION:0:8}}"
    export DIT_DATASET="${DIT_DATASET:-local/libero_lerobot_pad32}"        # lerobot/libero, state 8 -> 32 (prepare_data.sh)
    export DIT_EPISODES_FILE="${DIT_EPISODES_FILE:-$DIT_RUNS/data/libero_spatial_episodes.json}"  # task_index 30-39, 432
    export DIT_RENAME='{"observation.images.image": "observation.images.agentview", "observation.images.image2": "observation.images.wrist"}'
    # LR 1e-4, 1,000 warmup steps, cosine over 30,000 steps to 2.5e-6 (atlas-ft's schedule); the DiT's own Adam
    # (betas 0.95 / 0.999, eps 1e-8, no weight decay) and its 0.1x vision-encoder LR are kept
    export DIT_TRAIN_SCHEDULE="--use_policy_training_preset=false --optimizer.type=adam --optimizer.lr=1e-4 \
--optimizer.betas='[0.95,0.999]' --optimizer.eps=1e-8 --optimizer.weight_decay=0.0 \
--scheduler.type=cosine_decay_with_warmup --scheduler.num_warmup_steps=1000 --scheduler.num_decay_steps=30000 \
--scheduler.peak_lr=1e-4 --scheduler.decay_lr=2.5e-6"
    export DIT_TRAIN_DIR="${DIT_TRAIN_DIR:-$DIT_RUNS/dit_spatial_lerobot/train}"
    export DIT_EVAL_ACTIONS="${DIT_EVAL_ACTIONS:-16}"      # actions per policy call: the checkpoint's n_action_steps (atlas-ft uses 24; the DiT can use at most 23)
    ;;
  original)
    export DIT_DATASET="${DIT_DATASET:-local/libero_spatial_pad32}"        # make_padded_dataset.py of the no-noops copy
    export DIT_SPLIT="${DIT_SPLIT:-$DIT_RUNS/dit_spatial/episode_split.json}"   # 5 test episodes held out
    export DIT_RENAME='{"observation.images.image": "observation.images.agentview", "observation.images.wrist_image": "observation.images.wrist"}'
    export DIT_TRAIN_SCHEDULE=""                            # the checkpoint's preset: cosine to 0, no warmup
    export DIT_TRAIN_DIR="${DIT_TRAIN_DIR:-$DIT_RUNS/dit_spatial/train}"
    export DIT_EVAL_ACTIONS="${DIT_EVAL_ACTIONS:-16}"      # the checkpoint's n_action_steps
    ;;
  *) echo "DIT_RECIPE must be loren or original" >&2; return 1 2>/dev/null || exit 1 ;;
esac
export DIT_FINAL="${DIT_FINAL:-$DIT_TRAIN_DIR/final_bf16}"                                  # 30k BF16 model
export DIT_FINAL_FP32="${DIT_FINAL_FP32:-$DIT_TRAIN_DIR/checkpoints/030000/pretrained_model}"

# recipes (atlas-torchao --algo specs)
export RECIPE_RTN='granularity:w=panel,a=defer,attn=defer,rows=32,rule=nc+static_calib+keep_bf16:rule=input_conv'
export RECIPE_GPTQ='atlas_v1_awq_tile_static+keep_bf16:rule=input_conv'        # GPTQ (AWQ finds nothing without folds=dit)
export RECIPE_AWQ_GPTQ="gptq_awq:method=awq_gptq,actorder=true,folds=dit+${RECIPE_RTN}"
export RECIPE_ALL_FP8='granularity:w=panel,a=defer,attn=defer,rows=32,rule=nc+static_calib'  # + dit/quantize/fp8_embeddings.py

# train episode list (comma-separated JSON list, no spaces) for --dataset.episodes
dit_train_episodes() {
  if [ "$DIT_RECIPE" = loren ]; then tr -d ' \n' < "$DIT_EPISODES_FILE"
  else "$DIT_PY" -c "import json;print(json.load(open('$DIT_SPLIT'))['train_episodes'])" | tr -d ' '; fi
}
