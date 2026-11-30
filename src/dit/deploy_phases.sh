#!/bin/bash
# Compile each captured DiT phase bundle with atlascc (Nicolas Reed's shared install), one at a time.
#   deploy_phases.sh PTQ_DIR [phase ...]     (default phases: step modulate encode)
# For each phase: atlascc deploy PTQ_DIR/phases/PHASE -o PTQ_DIR/atlascc/PHASE (board-DDR deployment), which compiles
# it, runs the compiled program in npu_model and requires every output byte to equal atlascc's independent reference,
# then packages chip.elf. deploy-status.json reads PACKAGED only when every check passed.
set -uo pipefail
P=$(cd "$1" && pwd); shift
PHASES=${*:-step modulate encode}
source /bwrcq/scratch/reednicolas/atlascc-20261128/activate
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'   # the install is owned by its author
mkdir -p "$P/atlascc"
for phase in $PHASES; do
  OUT=$P/atlascc/$phase
  echo "[$(date)] === atlascc deploy $phase"
  if [ -e "$OUT" ]; then echo "exists, skipping: $OUT"; continue; fi
  ( time atlascc deploy "$P/phases/$phase" -o "$OUT" ) 2>&1 | tail -40
  echo "[$(date)] $phase status: $(python3 -c "import json;print(json.load(open('$OUT/deploy-status.json')).get('status'))" 2>/dev/null || echo NO_STATUS)"
done
echo "[$(date)] DEPLOY_DONE"
