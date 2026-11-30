#!/bin/bash
# Capture the fine-tuned DiT's per-phase FX graphs with atlas-torchao (tile_flow), verify and describe each bundle.
#   capture_phases.sh PTQ_DIR      (PTQ_DIR holds export/, single_step/, phases/loop_manifest.json)
# For each phase in encode modulate step -> PTQ_DIR/phases/PHASE/{fx,export,loop_manifest.json}, then
# verify_bundle.py (verify_bundle.json) and make_bundle_manifest.py (bundle_manifest.json). CPU, strict capture.
set -uo pipefail
P=$(cd "$1" && pwd)
AT=/scratch/agarcia05/projects/atlas-torchao
PY=/scratch/agarcia05/conda_envs/dit/bin/python
export HF_HOME=/scratch/agarcia05/cache/hf CUDA_VISIBLE_DEVICES="" PYTHONPATH=$AT/src
cd "$AT"
status=0
for phase in encode modulate step; do
  OUT=$P/phases/$phase
  echo "[$(date)] === capture $phase"
  if [ -e "$OUT/fx/model.pt2" ]; then echo "already captured: $OUT"; else
    $PY src/scripts/tile_flow/policy_fx_capture_phases.py dit $phase --export-dir "$P/export" \
      --single-step-bundle "$P/single_step" --loop-manifest "$P/phases/loop_manifest.json" --out "$OUT" \
      || { echo "CAPTURE FAILED: $phase"; status=1; continue; }
  fi
  echo "[$(date)] === verify $phase"
  $PY src/scripts/tile_flow/verify_bundle.py "$OUT/export" "$OUT/fx" "$OUT/verify_bundle.json" \
    && echo "VERIFY OK: $phase" || { echo "VERIFY FAILED: $phase"; status=1; }
  $PY src/scripts/tile_flow/make_bundle_manifest.py "$OUT" && echo "MANIFEST OK: $phase" \
    || { echo "MANIFEST FAILED: $phase"; status=1; }
done
echo "[$(date)] PHASES_DONE status=$status"
