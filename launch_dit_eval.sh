#!/bin/bash
# Evaluate a Multi-Task DiT checkpoint in the LIBERO simulator (src/eval_libero.py --policy dit), inside tmux.
#   ./launch_dit_eval.sh SESSION CKPT_DIR OUT_DIR [GPU] [TRIALS]
#   WAIT_FOR=path ./launch_dit_eval.sh ...   waits until `path` exists before starting (e.g. a final_bf16 folder)
# Defaults: GPU 0 (training uses GPU 1), 50 trials per task, libero_spatial, 2 videos per task.
#   attach:  tmux attach -t SESSION      log: OUT_DIR.out      result: OUT_DIR/summary.json
set -e
ROOT=/scratch/agarcia05/projects/robot-learning
cd "$ROOT"
SESSION=$1; CKPT=$2; OUT=$3; GPU=${4:-0}; TRIALS=${5:-50}
[ -n "$SESSION" ] && [ -n "$CKPT" ] && [ -n "$OUT" ] || { echo "usage: $0 SESSION CKPT_DIR OUT_DIR [GPU] [TRIALS]"; exit 1; }
if tmux has-session -t "=$SESSION" 2>/dev/null; then echo "tmux session $SESSION already exists"; exit 1; fi
if [ -e "$OUT" ]; then echo "$OUT exists; move it aside first"; exit 1; fi
ENV=/scratch/agarcia05/conda_envs/dit

WAIT=""
if [ -n "$WAIT_FOR" ]; then
  WAIT="echo 'waiting for $WAIT_FOR'; until [ -e '$WAIT_FOR' ]; do sleep 60; done; sleep 30; "
fi
CMD="CUDA_VISIBLE_DEVICES=$GPU HF_HOME=/scratch/agarcia05/cache/hf MUJOCO_GL=egl $ENV/bin/python src/eval_libero.py ${EVAL_ARGS:-} \
  --policy dit --ckpt $CKPT --suite libero_spatial --trials $TRIALS --videos-per-task 2 --out $OUT"
mkdir -p "$(dirname "$OUT")"
echo "$CMD" > "$OUT.cmd"
tmux new-session -d -s "$SESSION" "cd $ROOT && $WAIT$CMD 2>&1 | grep --line-buffered -v -i -E 'warn|UNEXPECTED' | tee $OUT.out; echo; echo '[eval exited]'; exec bash"
echo "started tmux session $SESSION (GPU $GPU, $TRIALS trials/task) -> $OUT${WAIT_FOR:+ (after $WAIT_FOR appears)}"
