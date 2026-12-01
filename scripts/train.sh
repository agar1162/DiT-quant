#!/bin/bash
# Fine-tune TRI's Multi-Task DiT on LIBERO-Spatial with lerobot-train, FP32 master weights + BF16 autocast
# (dit/finetune/train_bf16.py), inside tmux. The recipe (data, LR schedule) comes from DIT_RECIPE in dit/config.sh:
#   loren (default)  atlas-ft's spatial30k_fp32m recipe adapted to the DiT: lerobot/libero @ a1aaacb7 task_index 30-39
#                    (432 episodes; dit/finetune/prepare_data.sh first), LR 1e-4, 1,000 warmup steps, cosine over
#                    30,000 steps to 2.5e-6
#   original         the first DiT run: the no-noops LIBERO-Spatial copy (429 episodes), the checkpoint's preset
#                    (LR 1e-4, no warmup, cosine to 0)
# Both: batch 64, 30,000 steps, checkpoints every 2,000, seed 1000; the DiT's Adam with its 0.1x vision-encoder LR.
#   scripts/train.sh                         -> $DIT_TRAIN_DIR/{checkpoints, final_bf16}, log $DIT_TRAIN_DIR.out
#   SMOKE=1 scripts/train.sh                 200 steps -> $DIT_TRAIN_DIR.smoke
#   GPU=1 STEPS=2000 OUT=DIR scripts/train.sh
# The 2k and 30k checkpoints are cast to BF16 (dit/finetune/to_bf16_checkpoint.py) for evaluation.
set -e
. "$(dirname "${BASH_SOURCE[0]}")/../dit/config.sh"
cd "$REPO_ROOT"
GPU=${GPU:-0}
if [ -n "${SMOKE:-}" ]; then OUT=${OUT:-$DIT_TRAIN_DIR.smoke}; STEPS=${STEPS:-200}; SAVE=100
else OUT=${OUT:-$DIT_TRAIN_DIR}; STEPS=${STEPS:-30000}; SAVE=2000; fi
SESSION=dit_train_$(basename "$(dirname "$OUT")")_$(basename "$OUT")
EPISODES=$(dit_train_episodes)
[ -n "$EPISODES" ] || { echo "no training episodes (DIT_RECIPE=$DIT_RECIPE): run dit/finetune/prepare_data.sh first"; exit 1; }
if tmux has-session -t "=$SESSION" 2>/dev/null; then echo "tmux session $SESSION already exists"; exit 1; fi
if [ -e "$OUT" ]; then echo "$OUT exists; move it aside first (lerobot-train will not overwrite)"; exit 1; fi
mkdir -p "$(dirname "$OUT")"
LOG=$OUT.out

CMD="CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$HF_HOME $DIT_PY dit/finetune/train_bf16.py \
  --policy.path=$DIT_BASE_CKPT --policy.push_to_hub=false --policy.device=cuda \
  --policy.use_amp=true --accelerator.mixed_precision=bf16 --policy.optimizer_lr=1e-4 \
  $DIT_TRAIN_SCHEDULE \
  --dataset.repo_id=$DIT_DATASET --dataset.episodes='$EPISODES' --dataset.video_backend=pyav \
  --rename_map='$DIT_RENAME' \
  --batch_size=64 --steps=$STEPS --save_freq=$SAVE --log_freq=100 --num_workers=8 --seed=1000 \
  --env_eval_freq=0 --trackio.enable=false --job_name=$(basename "$OUT") --output_dir=$OUT"
TO_BF16=""
for c in 002000 030000; do
  TO_BF16="$TO_BF16 [ -e $OUT/checkpoints/$c ] && $DIT_PY dit/finetune/to_bf16_checkpoint.py $OUT/checkpoints/$c/pretrained_model $OUT/ckpt${c}_bf16;"
done
TO_BF16="$TO_BF16 $DIT_PY dit/finetune/to_bf16_checkpoint.py $OUT/checkpoints/last/pretrained_model $OUT/final_bf16"

echo "DIT_RECIPE=$DIT_RECIPE $CMD" > "$OUT.cmd"
tmux new-session -d -s "$SESSION" "cd $REPO_ROOT && set -o pipefail && $CMD 2>&1 | tee $LOG && ($TO_BF16) 2>&1 | tee -a $LOG; echo; echo '[training exited]'; exec bash"
echo "started tmux session $SESSION (GPU $GPU, recipe $DIT_RECIPE, $STEPS steps) -> $OUT, log $LOG"
