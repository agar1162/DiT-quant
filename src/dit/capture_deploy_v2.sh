#!/bin/bash
# Capture the v2 DiT phases (src/dit/capture_phases_v2.py), verify them with atlas-torchao's verify_bundle.py,
# write bundle_manifest.json, then atlascc deploy each one.
#   capture_deploy_v2.sh PTQ_DIR [phase ...]   (default: step modulate encode)  -> PTQ_DIR/phases_v2/PHASE, PTQ_DIR/atlascc_v2/PHASE
#   CAPTURE_ARGS="--host-patch-embed"          extra capture_phases_v2.py flags (encode: patch embedding on the host)
set -uo pipefail
P=$(cd "$1" && pwd); shift
PHASES=${*:-step modulate encode}
AT=/scratch/agarcia05/projects/atlas-torchao
RL=/scratch/agarcia05/projects/robot-learning
PY=/scratch/agarcia05/conda_envs/dit/bin/python
for phase in $PHASES; do
  OUT=$P/phases_v2/$phase
  echo "[$(date)] === capture $phase (v2)"
  if [ ! -e "$OUT/fx/model.pt2" ]; then
    HF_HOME=/scratch/agarcia05/cache/hf CUDA_VISIBLE_DEVICES="" PYTHONPATH=$AT/src $PY $RL/src/dit/capture_phases_v2.py $phase \
      --export-dir "$P/export" --single-step-bundle "$P/single_step" --loop-manifest "$P/phases/loop_manifest.json" \
      --out "$OUT" ${CAPTURE_ARGS:-} || { echo "CAPTURE FAILED: $phase"; continue; }
  fi
  (cd $AT && HF_HOME=/scratch/agarcia05/cache/hf CUDA_VISIBLE_DEVICES="" PYTHONPATH=$AT/src \
    $PY src/scripts/tile_flow/verify_bundle.py "$OUT/export" "$OUT/fx" "$OUT/verify_bundle.json" >/dev/null) \
    && echo "VERIFY OK: $phase" || { echo "VERIFY FAILED: $phase"; continue; }
  (cd $AT && PYTHONPATH=$AT/src $PY src/scripts/tile_flow/make_bundle_manifest.py "$OUT" >/dev/null) \
    && echo "MANIFEST OK: $phase" || echo "MANIFEST FAILED: $phase"
  echo "[$(date)] === atlascc deploy $phase (v2)"
  D=$P/atlascc_v2/$phase
  mkdir -p "$(dirname "$D")"
  if [ -e "$D" ]; then echo "exists, skipping deploy: $D"; continue; fi
  ( source /bwrcq/scratch/reednicolas/atlascc-20261128/activate
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
    atlascc deploy "$OUT" -o "$D" ) 2>&1 | tail -25
  echo "[$(date)] $phase deploy status: $(python3 -c "import json;d=json.load(open('$D/deploy-status.json'));print(d.get('status'), d.get('completed'), str(d.get('error'))[:300])" 2>/dev/null || echo NO_STATUS)"
done
echo "[$(date)] V2_DONE"
