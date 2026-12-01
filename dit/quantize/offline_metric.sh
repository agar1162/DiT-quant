#!/bin/bash
# Offline action error of an FP8 export vs its BF16 checkpoint on N held-out frames (atlas-torchao eval_policy, native_fp8):
# rel_l2 / cosine vs BF16 and MSE vs the dataset's ground-truth actions.
#   offline_metric.sh NAME CKPT EXPORT [GPU] [N]   -> runs/dit30k/offline/NAME.json, one summary line
set -uo pipefail
NAME=$1; CK=$2; E=$3; GPU=${4:-1}; N=${5:-200}
. "$(dirname "${BASH_SOURCE[0]}")/../config.sh"
RL=$REPO_ROOT; OUT=${OFFLINE_OUT:-$DIT_RUNS/dit30k/offline}; mkdir -p $OUT
ALGO=$(python3 -c "import json;print(json.load(open('$E/manifest.json'))['recipe']['algo'])")
RENAME=$DIT_RENAME
cd $ATLAS_TORCHAO && CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$HF_HOME PYTHONPATH=src \
  $DIT_PY -u src/eval_policy.py --policy $CK --dataset $DIT_DATASET \
  --rename-map "$RENAME" --seed 0 --n-frames $N --modes bf16 native_fp8 --from-export $E --algo "$ALGO" --device cuda \
  --out $OUT/$NAME.json > $OUT/$NAME.log 2>&1
python3 - $OUT/$NAME.json $NAME <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["modes"]; b = d["bf16"]["vs_ground_truth"]; q = d["native_fp8"]
print(f"{sys.argv[2]}: rel_l2 vs BF16 {q['vs_bf16']['rel_l2']:.4f} cosine {q['vs_bf16']['cosine']:.5f} | "
      f"MSE vs GT: BF16 {b['mse']:.5f} FP8 {q['vs_ground_truth']['mse']:.5f}")
PY
