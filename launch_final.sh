#!/bin/bash
# Full LIBERO-Spatial run, sized to finish overnight (~7 s/step on the shared GPU -> ~11 h).
# Runs inside tmux so it survives SSH disconnects / the laptop sleeping.
#   attach:  tmux attach -t final_spatial      (detach again with Ctrl-b then d)
#   log:     tail -f runs/final_spatial/train.out
#   plot:    runs/final_spatial/loss_plot.svg  (redrawn every 30 s)
set -e
ROOT=/scratch/agarcia05/projects/fast-wam
cd "$ROOT"
OUT=runs/final_spatial
PY=/scratch/agarcia05/conda_envs/wam/bin/python
mkdir -p "$OUT"

# keep a pane open on failure so errors stay visible
tmux new-session -d -s final_spatial \
  "cd $ROOT && CUDA_VISIBLE_DEVICES=1 $PY src/train.py --suites libero_spatial --steps 5500 --batch-size 8 \
     --warmup 300 --log-every 10 --eval-every 500 --save-every 1000 --out $OUT 2>&1 \
   | grep --line-buffered -v -i warn | tee $OUT/train.out; echo; echo '[training exited]'; exec bash"

tmux new-session -d -s final_spatial_plot "cd $ROOT && $PY src/plot_log.py $OUT/log.csv --watch 30"
tmux ls
