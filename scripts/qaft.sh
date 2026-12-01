#!/bin/bash
# QAFT on the 30k DiT with Loren's flow (qaft repo, branch dit): start from the 30k fine-tune (float32 masters),
# round-to-nearest FP8 casts with the activation exponents pinned from the QAFT-recipe calibration export
# (runs/dit30k/qaft/calib_export; step-0 parity byte-exact: runs/dit30k/qaft/parity_step0.json), then export with the same
# pinned recipe and evaluate in LIBERO (FP8 native, 50/task, 5 shards, per-episode seeds).
#   MODE=qaft|control scripts/qaft.sh [GPU] [EVAL_GPU]
#   control: the same steps without FP8 (the 30k model's own BF16-autocast recipe), evaluated in BF16
#   env: STEPS (1000) LR (1e-5) WARMUP (50) BATCH (64) EPISODE_SEED (0)
#        TAG (dit30k) INIT (FP32 start checkpoint) CAL (QAFT-recipe calibration export of INIT) RUN_SUFFIX ('')
#        QAFT_REPO: a qaft checkout (scripts/train_qaft.py) or atlas-ft (quantize/train_qaft.py, PR #15 + qaft-dit)
set -e
. "$(dirname "${BASH_SOURCE[0]}")/../dit/config.sh"
ROOT=$REPO_ROOT; QAFT=$QAFT_REPO
cd "$ROOT"
MODE=${MODE:-qaft}; GPU=${1:-0}; EVAL_GPU=${2:-$GPU}
STEPS=${STEPS:-1000}; LR=${LR:-1e-5}; WARMUP=${WARMUP:-50}; BATCH=${BATCH:-64}
ENV=$DIT_ENV
TAG=${TAG:-dit30k}
CAL=${CAL:-$DIT_RUNS/dit30k/qaft/calib_export}
INIT=${INIT:-$DIT_RUNS/dit_spatial/train/checkpoints/030000/pretrained_model}
RUN=${MODE}_lr${LR}_s${STEPS}${RUN_SUFFIX:-}
OUT=$DIT_RUNS/$TAG/qaft/$RUN
SESSION=${TAG}_${MODE}${RUN_SUFFIX:-}
EVAL=$DIT_EVALS/${TAG}_${MODE}${RUN_SUFFIX:-}_seed${EPISODE_SEED:-0}_50trials
TRAIN_QAFT=scripts/train_qaft.py; [ -e "$QAFT/quantize/train_qaft.py" ] && TRAIN_QAFT=quantize/train_qaft.py
tmux has-session -t "=$SESSION" 2>/dev/null && { echo "tmux session $SESSION exists"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
EPISODES=$(dit_train_episodes)                    # the recipe's training episodes (DIT_RECIPE in dit/config.sh)
COMMON="HF_HOME=$HF_HOME ARMSIM_ATLAS_TORCHAO_SRC=$ATLAS_TORCHAO/src"
# control: the 30k model's own training recipe continued (dit/finetune/train_bf16.py: float32 masters + BF16 autocast,
# exactly how the BF16 baseline was trained), same steps / LR / warmup / data / seed, no FP8. qaft's --qaft.no_quant
# view casts parameters to BF16 without autocast, which a plain Linear cannot mix with the DiT's float32 conditioning.
if [ "$MODE" = control ]; then
  ENTRY="cd $ROOT && CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$HF_HOME $ENV/bin/python dit/finetune/train_bf16.py --policy.use_amp=true --accelerator.mixed_precision=bf16"
else
  ENTRY="cd $QAFT && CUDA_VISIBLE_DEVICES=$GPU $COMMON $ENV/bin/python $TRAIN_QAFT --qaft.calib_export=$CAL"
fi
TRAIN="$ENTRY \
  --policy.path=$INIT --policy.push_to_hub=false --policy.device=cuda \
  --policy.optimizer_lr=$LR --policy.scheduler_warmup_steps=$WARMUP \
  --dataset.repo_id=$DIT_DATASET --dataset.episodes='$EPISODES' --dataset.video_backend=pyav \
  --rename_map='$(echo "$DIT_RENAME" | sed 's/"/\\"/g')' \
  --batch_size=$BATCH --steps=$STEPS --save_freq=${SAVE:-250} --log_freq=25 --num_workers=8 --seed=1000 \
  --env_eval_freq=0 --trackio.enable=false --job_name=$RUN --output_dir=$OUT"
if [ "$MODE" = qaft ]; then
  POST="cd $QAFT && CUDA_VISIBLE_DEVICES=$GPU $COMMON $ENV/bin/python -m qaft.export \
    --checkpoint $OUT/checkpoints/last/pretrained_model --calib-export $CAL --export-dir $OUT/export --device cuda"
  MODEL=$OUT/export; READY=$OUT/export/manifest.json
else
  POST="true"; MODEL=$OUT/checkpoints/last/pretrained_model; READY=$OUT/checkpoints/last/pretrained_model/model.safetensors
fi
EVALCMD="cd $ROOT && EPISODE_SEED=${EPISODE_SEED:-0} scripts/eval_sharded.sh ${SESSION}_eval $MODEL $EVAL $EVAL_GPU 50 5"
mkdir -p "$(dirname "$OUT")"
printf '%s\n\n%s\n\n%s\n' "$TRAIN" "$POST" "$EVALCMD" > "$OUT.cmd"
F='grep --line-buffered -v -i -E "warn|UNEXPECTED|Loading weights|LOAD REPORT"'
# each step runs only if the previous one produced its output (a crashed training does not reach export or eval)
tmux new-session -d -s "$SESSION" "set -o pipefail; ($TRAIN) 2>&1 | $F | tee $OUT.train.log; [ -e $OUT/checkpoints/last/pretrained_model/model.safetensors ] || { echo 'TRAIN FAILED'; exec bash; }; echo '=== post'; ($POST) 2>&1 | $F | tee $OUT.post.log; [ -e $READY ] || { echo 'POST FAILED'; exec bash; }; echo '=== eval'; ($EVALCMD) 2>&1 | tee $OUT.eval_launch.log; echo '[$SESSION pipeline exited]'; exec bash"
echo "started $SESSION (GPU $GPU): train $RUN -> ${MODE} post -> eval $EVAL (GPU $EVAL_GPU)"
