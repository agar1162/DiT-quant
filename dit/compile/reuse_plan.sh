#!/bin/bash
# Put a NEW FP8 export of the same DiT on the chip path WITHOUT recompiling (Loren-style: plan + stock checker):
# the compiled plan of an already-deployed PTQ dir is reused, because atlascc's decisions depend on the graph,
# not on the weight values. Per phase:
#   1. capture_phases.py on the new export (same rewrites as the compiled phases)           -> NEW/phases_v2/PHASE
#   2. atlascc's own capture of that bundle (atlas_mlir.export_intake.prepare), no build      -> NEW/atlascc_v2/PHASE/capture
#   3. gate: the new capture's graph (model.mlir) must equal the compiled one; else a full compile is needed
#   4. atlascc's stock checker under the OLD compiled plan (ref_dump.py --selection-only: Loren's
#      SelectionOnlyDecisions; keeps the stage detail DiTExecutor needs)          -> NEW/chipexact/PHASE_ref
#   5. our executor vs that reference (run_verify.py): 0 mismatches
#   reuse_plan.sh NEW_PTQ_DIR [OLD_PTQ_DIR] [PHASES...]     (NEW holds export/; OLD defaults to $DIT_PHASES)
#   CAPTURE_EXTRA='--rowwise-check'  equivalence check with row-at-a-time matmuls (see capture_phases.py)
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../config.sh"
NEW=$(cd "$1" && pwd); OLD=${2:-$DIT_PHASES}; shift; [ $# -gt 0 ] && shift
PHASES=${*:-step modulate encode_vision encode_text}
REFEVAL=$FX_EXECUTOR_ROOT/fx_executor/refeval
ATL() { env -i HOME=$HOME PATH=/usr/bin:/bin GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' \
          bash -c "source $ATLASCC_ACTIVATE >/dev/null 2>&1 && $*"; }
cd "$REPO_ROOT"

# capture inputs + loop description for the new export (as the compiled phases had)
if [ ! -e "$NEW/single_step/bundle_manifest.json" ]; then
  echo "[$(date)] single-step capture cases"
  PYTHONPATH=$ATLAS_TORCHAO/src CUDA_VISIBLE_DEVICES="" $DIT_PY dit/compile/make_single_step_bundle.py \
    --export-dir "$NEW/export" --out "$NEW/single_step" || exit 1
fi
if [ ! -e "$NEW/phases/loop_manifest.json" ]; then
  mkdir -p "$NEW/phases"
  (cd $ATLAS_TORCHAO && PYTHONPATH=src CUDA_VISIBLE_DEVICES="" $DIT_PY src/scripts/tile_flow/make_loop_manifest.py dit \
     --single-step-bundle "$NEW/single_step" --out "$NEW/phases/loop_manifest.json") || exit 1
fi
mkdir -p "$NEW/chipexact"
for ph in $PHASES; do
  B=$NEW/phases_v2/$ph; D=$NEW/atlascc_v2/$ph; R=$NEW/chipexact/${ph}_ref; OD=$OLD/atlascc_v2/$ph
  echo "[$(date)] === $ph"
  if [ ! -e "$B/fx/model.pt2" ]; then
    CUDA_VISIBLE_DEVICES="" $DIT_PY dit/compile/capture_phases.py $ph --export-dir "$NEW/export" \
      --single-step-bundle "$NEW/single_step" --loop-manifest "$NEW/phases/loop_manifest.json" --out "$B" \
      --distinct-mlp-chunks --vision-mlp-chunks 2 --text-gelu-promoted ${CAPTURE_EXTRA:-} 2>&1 | grep -E 'equivalence|differs|wrote|Error' | tail -3
    (cd $ATLAS_TORCHAO && PYTHONPATH=src CUDA_VISIBLE_DEVICES="" $DIT_PY src/scripts/tile_flow/verify_bundle.py \
       "$B/export" "$B/fx" "$B/verify_bundle.json" >/dev/null && PYTHONPATH=src $DIT_PY src/scripts/tile_flow/make_bundle_manifest.py "$B" >/dev/null) \
      || { echo "BUNDLE FAILED $ph"; continue; }
  fi
  if [ ! -e "$D/capture/model.mlir" ]; then
    mkdir -p "$D"
    ATL "python3 -B -c 'import sys; from pathlib import Path; from atlas_mlir.export_intake import prepare; prepare(Path(\"$B\"), Path(\"$D\"))'" \
      > "$D/capture.log" 2>&1 || { echo "CAPTURE FAILED $ph (see $D/capture.log)"; continue; }
  fi
  # gate: identical graph, except the static activation exponents (calibration constants: AWQ / QAFT shift them)
  # and provenance attributes (prov.*: the weights path and the quantization manifest's hash).
  # atlascc's checker below re-validates every node, admitted exponent ranges included, under the reused plan.
  GATE=$(python3 "$DIT_SRC/compile/plan_reuse_gate.py" "$D/capture/model.mlir" "$OD/capture/model.mlir")
  case "$GATE" in
    DIFFERS) echo "GRAPH DIFFERS $ph: the compiled plan cannot be reused (full atlascc deploy needed)"; continue ;;
    *) echo "graph matches the compiled $ph ($GATE): reusing its plan" ;;
  esac
  echo "$GATE" > "$D/plan_reuse_gate.txt"
  # the compiled plan's target rules name its host-math build by absolute path; atlascc refuses any path through a
  # symlink, so give the checker a copy with that path resolved (realpath) in case the plan's folder was moved / linked
  OD_REAL=$(realpath "$OD"); OD_WRITTEN=$(python3 -c "import json,sys,re;t=open(sys.argv[1]).read();m=re.search(r'\"(/[^\"]*)/host-math/',t);print(m.group(1) if m else '')" "$OD/target-rules.json")
  if [ -n "$OD_WRITTEN" ] && [ "$OD_WRITTEN" != "$OD_REAL" ]; then sed "s#$OD_WRITTEN/#$OD_REAL/#g" "$OD/target-rules.json" > "$D/target-rules.reuse.json"
  else cp "$OD/target-rules.json" "$D/target-rules.reuse.json"; fi
  if [ ! -e "$R/values.npz" ]; then
    DICT=""; [ "$ph" = encode_text ] && DICT="--dictate aten.mul.Tensor"
    ATL "FX_EXECUTOR_ROOT=$FX_EXECUTOR_ROOT python3 -B $REPO_ROOT/dit/numerics/ref_dump.py $D $R --selection-only $D/target-rules.reuse.json --app $OD_REAL/compiled/application $DICT" \
      > "$NEW/chipexact_${ph}_ref.log" 2>&1
    grep -E '"status"|"completed"|reason' "$NEW/chipexact_${ph}_ref.log" | head -3
  fi
  cp "$OD/target-rules.json" "$D/target-rules.json"
  CUDA_VISIBLE_DEVICES=${GPU:-1} $DIT_PY dit/numerics/run_verify.py run "$D" "$R" "$NEW/chipexact/${ph}_verify.json" > "$NEW/chipexact/${ph}_verify.log" 2>&1
  python3 -c "import json;d=json.load(open('$NEW/chipexact/${ph}_verify.json'));print('$ph verify', {k:d.get(k) for k in ('nodes_compared','mismatched_words','problems','ok')})"
done
echo "[$(date)] REUSE_DONE"
