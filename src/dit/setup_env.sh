#!/bin/bash
# Finish the `dit` conda env and the repaired base checkpoint (run in tmux: dit_setup).
#   1. wait for a running `conda create --clone` of the env (pid $1, optional), or clone atlas if the env is missing
#   2. atlas-torchao[reference,policy] (lerobot 0.7.0 with dataset + diffusers extras), LIBERO runtime deps,
#      the local LIBERO checkout on sys.path
#   3. repair_base_checkpoint.py -> /scratch/agarcia05/checkpoints/multitask-dit-tri-repaired
# Log: /scratch/agarcia05/conda_envs/dit-setup2.log. Last line SETUP_DONE on success.
set -euo pipefail
ENVD=/scratch/agarcia05/conda_envs/dit
E=$ENVD/bin
ROOT=/scratch/agarcia05/projects/robot-learning
BASE=/scratch/agarcia05/checkpoints/multitask-dit-tri-repaired
export HF_HOME=/scratch/agarcia05/cache/hf
CLONE_PID=${1:-}

echo "[$(date)] setup start"
if [ -n "$CLONE_PID" ] && kill -0 "$CLONE_PID" 2>/dev/null; then
  echo "waiting for conda clone (pid $CLONE_PID)"
  while kill -0 "$CLONE_PID" 2>/dev/null; do sleep 15; done
  echo "[$(date)] clone process exited"
fi
if [ ! -x "$E/python" ]; then
  echo "env missing or incomplete; cloning atlas again"
  rm -rf "$ENVD"
  /users/agarcia05/miniforge3/bin/conda create -y -p "$ENVD" --clone /users/agarcia05/miniforge3/envs/atlas
fi
"$E/python" -c "import torch; print('torch', torch.__version__)"

echo "[$(date)] installing atlas-torchao[reference,policy] (lerobot 0.7.0)"
"$E/pip" install -e "/scratch/agarcia05/projects/atlas-torchao[reference,policy]"
echo "[$(date)] installing LIBERO runtime deps"
"$E/pip" install robosuite==1.4.0 mujoco==3.3.2 bddl==1.0.1 easydict gym==0.25.2 future cloudpickle \
  imageio imageio-ffmpeg opencv-python-headless PyOpenGL
echo /scratch/agarcia05/projects/LIBERO > "$("$E/python" -c 'import site;print(site.getsitepackages()[0])')/libero_repo.pth"
"$E/pip" list 2>/dev/null | grep -i -E '^(torch|torchvision|torchcodec|transformers|lerobot|numpy|av|robosuite|mujoco|torchao|diffusers) ' || true
MUJOCO_GL=egl "$E/python" -c "from libero.libero import benchmark; print('libero ok:', benchmark.get_benchmark_dict()['libero_spatial']().n_tasks, 'spatial tasks')"
"$E/python" -c "import lerobot.scripts.lerobot_train as lt; assert hasattr(lt, 'make_policy') and hasattr(lt, 'main'); from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy; print('lerobot ok')"

if [ ! -e "$BASE" ]; then
  echo "[$(date)] repairing base checkpoint"
  "$E/python" "$ROOT/src/dit/repair_base_checkpoint.py" "$BASE"
fi
cat "$BASE/checkpoint_key_repair.json" | head -30
echo "[$(date)] SETUP_DONE"
