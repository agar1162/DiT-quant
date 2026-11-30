#!/bin/bash
# Fine-tune TRI's Multi-Task DiT on LIBERO-Spatial with lerobot-train in BF16 mixed precision, inside tmux so it
# survives disconnects; the final model is saved in BF16 ($OUT/final_bf16).
#   ./launch_dit_spatial.sh            full run  -> tmux session dit_spatial,       runs/dit_spatial/train
#   SMOKE=1 ./launch_dit_spatial.sh    200 steps -> tmux session dit_spatial_smoke, runs/dit_spatial/smoke
#   attach:  tmux attach -t dit_spatial      (detach: Ctrl-b then d)
#   log:     tail -f runs/dit_spatial/train.out
#
# Inputs (see src/dit/):
#   base checkpoint  /scratch/agarcia05/checkpoints/multitask-dit-tri-repaired  (repair_base_checkpoint.py)
#   dataset          local/libero_spatial_pad32 under $HF_HOME/lerobot           (make_padded_dataset.py; state 8 -> 32)
#   episodes         runs/dit_spatial/episode_split.json train_episodes (atlas-torchao eval_policy's 5 test episodes held out)
set -e
ROOT=/scratch/agarcia05/projects/robot-learning
cd "$ROOT"
ENV=/scratch/agarcia05/conda_envs/dit
GPU=${GPU:-1}
export HF_HOME=/scratch/agarcia05/cache/hf

BASE=/scratch/agarcia05/checkpoints/multitask-dit-tri-repaired
SPLIT=runs/dit_spatial/episode_split.json
EPISODES=$($ENV/bin/python -c "import json;print(json.load(open('$SPLIT'))['train_episodes'])" | tr -d ' ')
RENAME='{"observation.images.image": "observation.images.agentview", "observation.images.wrist_image": "observation.images.wrist"}'

if [ -n "$SMOKE" ]; then
  SESSION=dit_spatial_smoke; OUT=runs/dit_spatial/smoke; STEPS=${STEPS:-200}; SAVE=100; LOGF=10
else
  SESSION=dit_spatial; OUT=runs/dit_spatial/train; STEPS=${STEPS:-30000}; SAVE=2000; LOGF=100
fi
BATCH=${BATCH:-64}
LR=${LR:-1e-4}

if tmux has-session -t "=$SESSION" 2>/dev/null; then echo "tmux session $SESSION already exists"; exit 1; fi
if [ -e "$OUT" ]; then echo "$OUT exists; move it aside first (lerobot-train will not overwrite)"; exit 1; fi
mkdir -p "$(dirname "$OUT")"
LOG=$OUT.out

# BF16 mixed precision (FP32 master weights, BF16 math): src/dit/train_bf16.py. When training ends, the last
# checkpoint is also written as a BF16 model to $OUT/final_bf16 (src/dit/to_bf16_checkpoint.py).
CMD="CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$HF_HOME $ENV/bin/python src/dit/train_bf16.py \
  --policy.path=$BASE \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.use_amp=true \
  --accelerator.mixed_precision=bf16 \
  --policy.optimizer_lr=$LR \
  --dataset.repo_id=local/libero_spatial_pad32 \
  --dataset.episodes='$EPISODES' \
  --rename_map='$RENAME' \
  --batch_size=$BATCH \
  --steps=$STEPS \
  --save_freq=$SAVE \
  --log_freq=$LOGF \
  --num_workers=8 \
  --env_eval_freq=0 \
  --trackio.enable=false \
  --job_name=$SESSION \
  --output_dir=$OUT"

TO_BF16="HF_HOME=$HF_HOME $ENV/bin/python src/dit/to_bf16_checkpoint.py $OUT/checkpoints/last/pretrained_model $OUT/final_bf16"

echo "$CMD" > "$OUT.cmd"
tmux new-session -d -s "$SESSION" "cd $ROOT && set -o pipefail && $CMD 2>&1 | tee $LOG && $TO_BF16 2>&1 | tee -a $LOG; echo; echo '[training exited]'; exec bash"
echo "started tmux session $SESSION (GPU $GPU, bf16 mixed precision, $STEPS steps, batch $BATCH, lr $LR) -> $OUT, log $LOG; BF16 model -> $OUT/final_bf16"
