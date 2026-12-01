#!/bin/bash
# Training data for DIT_RECIPE=loren (the default): lerobot/libero at atlas-ft's pinned revision, its 10 LIBERO-Spatial
# tasks (task_index 30-39, 432 episodes), the 8-D state zero-padded to the DiT's 32 (make_padded_dataset.py).
#   dit/finetune/prepare_data.sh          -> $DIT_LIBERO_SRC (download), $HF_HOME/lerobot/$DIT_DATASET, $DIT_EPISODES_FILE
# Re-running skips finished steps.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../config.sh"
[ "$DIT_RECIPE" = loren ] || { echo "prepare_data.sh is for DIT_RECIPE=loren"; exit 1; }
cd "$REPO_ROOT"
DST=$HF_HOME/lerobot/$DIT_DATASET

if [ ! -e "$DIT_LIBERO_SRC/meta/info.json" ]; then
  echo "== download lerobot/libero @ $DIT_LIBERO_REVISION -> $DIT_LIBERO_SRC (~1.9 GB)"
  HF_HUB_OFFLINE=0 "$DIT_PY" -c "from huggingface_hub import snapshot_download as s; s('lerobot/libero', repo_type='dataset', revision='$DIT_LIBERO_REVISION', local_dir='$DIT_LIBERO_SRC', max_workers=8)"
fi
# snapshot_download leaves .cache/huggingface in local_dir; lerobot then takes the copy for a partial Hub download and
# tries the Hub (404 for a local repo_id), so it must not be copied along
rm -rf "$DIT_LIBERO_SRC/.cache"

if [ ! -e "$DST/meta/info.json" ]; then
  echo "== pad observation.state 8 -> 32 -> $DST"
  "$DIT_PY" dit/finetune/make_padded_dataset.py "$DIT_LIBERO_SRC" "$DST"
fi
rm -rf "$DST/.cache"

mkdir -p "$(dirname "$DIT_EPISODES_FILE")"
[ -e "$DIT_EPISODES_FILE" ] || "$DIT_PY" dit/finetune/make_episode_list.py --root "$DIT_LIBERO_SRC" --task-indices 30-39 --out "$DIT_EPISODES_FILE"
echo "episodes: $(python3 -c "import json;print(len(json.load(open('$DIT_EPISODES_FILE'))))") ($DIT_EPISODES_FILE)"
echo DATA_READY
