#!/bin/bash
# Prove the chained chip loop: run one 100-step DiT action chunk (chunk_dit.ChipDiT) on capture case CASE of the
# single-step bundle with the phases in CHIP_PHASES on the chip executor, recording each chip phase's inputs and output
# at sampled calls (step: 0 1 50 98 99; modulate / encode: 0); then, for every recorded call, atlascc's reference_eval
# on exactly those inputs (ref_dump.py --inputs) and the executor's node-by-node comparison (run_verify.py run
# --inputs). Every recorded call must have 0 mismatched words.
#   CHIP_PHASES="step modulate" verify_chunk.sh PTQ_DIR [CASE] [SEED]
#   CUDA_GRAPH=1: every chip phase through Loren's PhaseRunner (CUDA graph replay); FX_EXECUTOR_ROOT picks the executor
#   encode_vision is called 4 times per chunk (2 cameras x 2 frames): calls 0 and 3 are recorded
set -uo pipefail
P=$(cd "$1" && pwd); CASE=${2:-0}; SEED=${3:-1234}
. "$(dirname "${BASH_SOURCE[0]}")/../config.sh"
RL=$REPO_ROOT
CHIP_PHASES=${CHIP_PHASES:-step}
TAG=$(echo $CHIP_PHASES | tr ' ' '+')${CUDA_GRAPH:+_graph}
OUT=$P/chipexact/chunk_${TAG}_case${CASE}_seed${SEED}
PY=$DIT_PY

mkdir -p "$OUT"
echo "[$(date)] chunk: case $CASE seed $SEED chip phases: $CHIP_PHASES"
CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=$REPO_ROOT $PY - "$P" "$CASE" "$SEED" "$OUT" "$CHIP_PHASES" "${CUDA_GRAPH:-}" <<'EOF'
import json, sys, time, pathlib, torch
P, case, seed, out, chip = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4]), sys.argv[5].split()
graph = bool(sys.argv[6])
from dit import config
config.setup_paths(atlas=True)
from dit.numerics.chunk_dit import ChipDiT
import policy_fx_capture_phases as cap
policy, _ = cap.load_dit(P / "export", "cpu"); policy.eval()
phases = {name: (P / "atlascc_v2" / name, P / "chipexact" / f"{name}_ref") for name in chip}
dit = ChipDiT(P / "phases_v2" / "modulate" / "loop_manifest.json", phases,
              P / "phases_v2" / "modulate" / "host_time_embedding.npy", policy=policy, cuda_graph=graph)
for name, ph in dit.chip.items():
    ph.record({"step": [0, 1, 50, 98, 99], "encode_vision": [0, 3]}.get(name, [0]), out / name)
cases, _ = cap.fixture_cases(P / "single_step", "cpu")
c = cases[case]
t = time.time()
x, info = dit.action_chunk(c[0], c[1], c[2], c[3], seed=seed)
torch.save(x, out / "trajectory.pt")
info.update(seconds=round(time.time() - t, 1), case=case, seed=seed, cuda_graph=graph)
# a second chunk on the same observation with another seed: steady-state time (graphs already captured)
t = time.time()
dit.action_chunk(c[0], c[1], c[2], c[3], seed=seed + 1)
info["seconds_second_chunk"] = round(time.time() - t, 2)
(out / "chunk.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
EOF
for name in $CHIP_PHASES; do
  for f in "$OUT/$name"/call*_inputs.npz; do
    n=$(basename "$f" _inputs.npz)
    echo "[$(date)] === $name $n: atlascc reference on the chip loop's inputs"
    ( source $ATLASCC_ACTIVATE
      export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
      python $RL/dit/numerics/ref_dump.py "$P/atlascc_v2/$name" "$OUT/$name/${n}_ref" --inputs "$f" \
        $( [ "$name" = encode_text ] && echo --dictate aten.mul.Tensor ) ) \
      | grep -E '"status"|"completed"' | tr '\n' ' '; echo
    CUDA_VISIBLE_DEVICES=${GPU:-0} $PY $RL/dit/numerics/run_verify.py run "$P/atlascc_v2/$name" "$OUT/$name/${n}_ref" \
      "$OUT/$name/${n}_verify.json" --inputs "$f" > /dev/null 2>&1
    python3 -c "import json;d=json.load(open('$OUT/$name/${n}_verify.json'));print('$name $n verify:', {k:d.get(k) for k in ('nodes_compared','words_compared','mismatched_words','problems','ok')})"
  done
done
echo "[$(date)] CHUNK_VERIFY_DONE"
