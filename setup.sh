#!/bin/bash
# One-time setup of DiT-quant on a machine:
#   1. git submodules (atlas-torchao, qaft, smolVLA-quant, LIBERO) at their pinned commits
#   2. patches/: our DiT support applied inside atlas-torchao (AWQ folds=dit) and qaft (QAFT on an AWQ+GPTQ export)
#   3. the conda env DIT_ENV (from .env.local): atlas-torchao[reference,policy] (lerobot 0.7), LIBERO runtime deps,
#      third_party/LIBERO on sys.path, and the repo's own LIBERO config (.libero/config.yaml)
#   4. smolVLA-quant's untracked fpEX exp model (its scripts/fetch_fpex_model.sh)
#   5. the repaired TRI base checkpoint -> DIT_BASE_CKPT
#   setup.sh [BASE_CONDA_ENV]    BASE_CONDA_ENV: an env with torch 2.11 to clone when DIT_ENV does not exist yet
# Re-running is safe: patches already applied and finished steps are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$ROOT/.env.local" ] || { echo "copy .env.local.example to .env.local and set DIT_ENV first"; exit 1; }
. "$ROOT/dit/config.sh"
cd "$ROOT"

echo "== submodules"
git submodule update --init third_party/atlas-torchao third_party/qaft third_party/smolVLA-quant third_party/LIBERO

echo "== patches"
for p in atlas-torchao-dit:third_party/atlas-torchao qaft-dit:third_party/qaft; do
  patch=$ROOT/patches/${p%%:*}.patch; dir=$ROOT/${p#*:}
  if git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then echo "already applied: ${p%%:*}"
  else git -C "$dir" apply "$patch" && echo "applied: ${p%%:*}"; fi
done

echo "== env $DIT_ENV"
E=$DIT_ENV/bin
if [ ! -x "$E/python" ]; then
  [ -n "${1:-}" ] || { echo "$DIT_ENV does not exist: pass a conda env with torch 2.11 to clone"; exit 1; }
  conda create -y -p "$DIT_ENV" --clone "$1"
fi
"$E/python" -c "import torch; print('torch', torch.__version__)"
"$E/pip" install -e "$ATLAS_TORCHAO[reference,policy]"
"$E/pip" install robosuite==1.4.0 mujoco==3.3.2 bddl==1.0.1 easydict gym==0.25.2 future cloudpickle \
  imageio imageio-ffmpeg opencv-python-headless PyOpenGL
echo "$LIBERO_ROOT" > "$("$E/python" -c 'import site;print(site.getsitepackages()[0])')/libero_repo.pth"
L="$LIBERO_ROOT/libero/libero"; mkdir -p "$LIBERO_CONFIG_PATH"
printf "benchmark_root: $L\nbddl_files: $L/bddl_files\ninit_states: $L/init_files\ndatasets: $L/../datasets\nassets: $L/assets\n" \
  > "$LIBERO_CONFIG_PATH/config.yaml"
MUJOCO_GL=egl "$E/python" -c "from libero.libero import benchmark; print('LIBERO ok:', benchmark.get_benchmark_dict()['libero_spatial']().n_tasks, 'spatial tasks')"
"$E/python" -c "from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy; print('lerobot DiT ok')"

echo "== fpEX exp model (smolVLA-quant)"
[ -e "$FX_EXECUTOR_ROOT/dependencies/fpex/model/bf16_exp_model.py" ] || (cd "$FX_EXECUTOR_ROOT" && scripts/fetch_fpex_model.sh)

echo "== base checkpoint"
[ -e "$DIT_BASE_CKPT" ] || "$DIT_PY" "$DIT_SRC/finetune/repair_base_checkpoint.py" "$DIT_BASE_CKPT"
echo SETUP_DONE
