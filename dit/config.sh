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
export DIT_DATASET="${DIT_DATASET:-local/libero_spatial_pad32}"
export DIT_BASE_CKPT="${DIT_BASE_CKPT:-$DIT_RUNS/multitask-dit-tri-repaired}"
export DIT_SPLIT="${DIT_SPLIT:-$DIT_RUNS/dit_spatial/episode_split.json}"
export DIT_FINAL="${DIT_FINAL:-$DIT_RUNS/dit_spatial/train/final_bf16}"                         # 30k BF16 model
export DIT_FINAL_FP32="${DIT_FINAL_FP32:-$DIT_RUNS/dit_spatial/train/checkpoints/030000/pretrained_model}"
export DIT_PHASES="${DIT_PHASES:-$DIT_RUNS/dit_spatial/ptq/atlas_v1_awq_tile_static_keepconv}"  # compiled chip phases (GPTQ)
export DIT_RENAME='{"observation.images.image": "observation.images.agentview", "observation.images.wrist_image": "observation.images.wrist"}'

# recipes (atlas-torchao --algo specs)
export RECIPE_RTN='granularity:w=panel,a=defer,attn=defer,rows=32,rule=nc+static_calib+keep_bf16:rule=input_conv'
export RECIPE_GPTQ='atlas_v1_awq_tile_static+keep_bf16:rule=input_conv'        # GPTQ (AWQ finds nothing without folds=dit)
export RECIPE_AWQ_GPTQ="gptq_awq:method=awq_gptq,actorder=true,folds=dit+${RECIPE_RTN}"
export RECIPE_ALL_FP8='granularity:w=panel,a=defer,attn=defer,rows=32,rule=nc+static_calib'  # + dit/quantize/fp8_embeddings.py

# train episode list (comma-separated, no spaces) for --dataset.episodes
dit_train_episodes() { "$DIT_PY" -c "import json;print(json.load(open('$DIT_SPLIT'))['train_episodes'])" | tr -d ' '; }
