#!/bin/bash
# LIBERO-Spatial eval of a DiT, FP8 export or BF16 checkpoint, in parallel task shards (one tmux session), then one
# merged summary.
#   scripts/eval_sharded.sh SESSION MODEL OUT_DIR [GPU] [TRIALS] [SHARDS]
#   MODEL: an FP8 export dir (has manifest.json) or a lerobot pretrained_model dir (BF16 autocast, as scripts/eval.sh)
#   env: FP8_MODE (native) EPISODE_SEED (0) WAIT_FOR (a path that must exist first) EXTRA_ARGS (more eval_libero args, e.g. --chip PTQ_DIR)
# Every episode seeds the policy noise with EPISODE_SEED + 1000 * task + trial, so the result does not depend on
# the sharding and two models evaluated this way see the same noise in every episode.
set -e
. "$(dirname "${BASH_SOURCE[0]}")/../dit/config.sh"
ROOT=$REPO_ROOT; cd "$ROOT"
SESSION=$1; EXPORT=$2; OUT=$3; GPU=${4:-0}; TRIALS=${5:-50}; SHARDS=${6:-5}
[ -n "$SESSION" ] && [ -n "$EXPORT" ] && [ -n "$OUT" ] || { echo "usage: $0 SESSION EXPORT_DIR OUT_DIR [GPU] [TRIALS] [SHARDS]"; exit 1; }
tmux has-session -t "=$SESSION" 2>/dev/null && { echo "tmux session $SESSION exists"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
if [ -e "$EXPORT/manifest.json" ]; then MODEL_ARGS="--export $EXPORT --fp8-mode ${FP8_MODE:-native}"
else MODEL_ARGS="--ckpt $EXPORT"; fi
mkdir -p "$OUT"
S=$OUT/run_shards.sh
{
  echo "set -u; cd $ROOT"
  [ -n "${WAIT_FOR:-}" ] && echo "until [ -e '$WAIT_FOR' ]; do sleep 60; done"
  for ((i=0; i<SHARDS; i++)); do
    T=$(python3 -c "print(' '.join(str(t) for t in range(10) if t % $SHARDS == $i))")
    echo "OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$HF_HOME MUJOCO_GL=egl FX_EXECUTOR_ROOT=$FX_EXECUTOR_ROOT $DIT_PY dit/eval/eval_libero.py $MODEL_ARGS $( echo "${EXTRA_ARGS:-}" | grep -q -- --n-action-steps || echo "--n-action-steps $DIT_EVAL_ACTIONS" ) ${EXTRA_ARGS:-} --episode-seed ${EPISODE_SEED:-0} --suite libero_spatial --tasks $T --trials $TRIALS --videos-per-task 2 --out $OUT/shard$i 2>&1 | grep --line-buffered -v -i -E 'warn|UNEXPECTED' > $OUT/shard$i.out &"
  done
  echo "wait"
  echo "python3 $ROOT/dit/eval/merge_eval_shards.py $OUT"
} > "$S"
tmux new-session -d -s "$SESSION" "bash $S; echo '[sharded eval exited]'; exec bash"
echo "started $SESSION: $SHARDS shards on GPU $GPU -> $OUT (progress: tail $OUT/shard*.out)"
