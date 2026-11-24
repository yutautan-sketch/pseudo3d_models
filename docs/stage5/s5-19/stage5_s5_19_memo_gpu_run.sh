#!/usr/bin/env bash
# S5-19 geometry memo, GPU verification VB-G1 and VB-G2 (memo plan v6 3.2-3.4, reports 326/327). Synthetic inputs only. Run ONCE, after the
# approval, from the repository root on the real machine, never while another GPU job runs:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh
# One process per target, in the fixed order: g1 for the nine presets (ARM order), then g2 (training entry, S4-6
# restore and next F/G, pre-update G-P) for the nine, then capacity for the nine. Each
# runs under `timeout` (TERM to its process group at PER_TARGET_SECONDS, KILL GRACE_SECONDS later); the whole run
# stops at TOTAL_SECONDS of launcher time (the VB-G1/G2 share of the approved 8 GPU hours). The first target that
# does not exit 0 stops the run (no retry, no skip). Then the aggregate judgement (no GPU) runs over the records.
# Output: a NEW directory .tmp/s5_19_speed/vbg1/<UTC>/ (refused if it exists); only relative paths are printed.
set -euo pipefail

PER_TARGET_SECONDS=900
GRACE_SECONDS=60
TOTAL_SECONDS=6600        # 110 min: VB-G1 and VB-G2 within their 2 h (memo plan 3.2)
PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
REL="${HERE#"$ROOT"/}"
: "${PY:?set PY to the environment python}"
VERIFIER="Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py"
SELF="$REL/stage5_s5_19_memo_gpu_run.sh"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DIR=".tmp/s5_19_speed/vbg1/$STAMP"

echo "== memo VB-G1/G2 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "HEAD $(git rev-parse HEAD)"
LIBRARY="$REL/stage5_s5_19_rb_lib.sh"
sha256sum "$VERIFIER" "$SELF" "$LIBRARY" Stage5/stage5/s519/geometry_memo.py Stage5/stage5/s519/model.py \
  Stage5/stage5/s519/trainer.py
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "refused: the work tree is not clean"; git status --short; exit 3
fi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || echo query_failed)" ]; then
  echo "refused: a GPU compute process is present or nvidia-smi failed"; exit 3
fi
mkdir -p "$(dirname "$DIR")"
mkdir "$DIR" 2>/dev/null || { echo "refused: $DIR exists"; exit 3; }    # atomic: a run never reuses a directory
# shellcheck source=/dev/null
source "$LIBRARY" || { echo "refused: cannot read $LIBRARY"; exit 3; }
rb_env_gate "$DIR/env.txt" || { echo "refused: the environment differs from J-1 (report 330.2)"; exit 3; }

START="$(date -u +%s)"
STATUS=0
run_target() {  # part preset
  local part="$1" preset="$2" now left rc=0 out
  now="$(date -u +%s)"; left=$((TOTAL_SECONDS - (now - START)))
  if [ "$left" -lt $((PER_TARGET_SECONDS + GRACE_SECONDS)) ]; then
    echo "stop: ${part} ${preset} would exceed the total of ${TOTAL_SECONDS}s"; STATUS=5; return 1
  fi
  out="$DIR/${part}_${preset}.jsonl"
  local extra=()
  if [ "$part" = g2 ]; then extra=(--work "../$DIR/g2_work_${preset}"); fi
  (cd Stage5 && timeout --kill-after="${GRACE_SECONDS}s" "${PER_TARGET_SECONDS}s" \
     env CUDA_VISIBLE_DEVICES=0 "$PY" "checks/dummy/check_dummy_s5_19_memo_gpu.py" --part "$part" --preset "$preset" \
     --out "../$out" "${extra[@]}") || rc=$?
  echo "${part} ${preset}: exit=${rc} seconds=$(( $(date -u +%s) - now ))"
  if [ "$rc" -ne 0 ]; then STATUS=4; return 1; fi
}

for part in g1 g2 capacity; do
  [ "$STATUS" -eq 0 ] || break
  for preset in "${PRESETS[@]}"; do run_target "$part" "$preset" || break; done
done
echo "launcher seconds $(( $(date -u +%s) - START )) of ${TOTAL_SECONDS}"
sha256sum "$DIR"/*.jsonl || true
if [ "$STATUS" -eq 0 ]; then
  args=(); caps=(); seconds=()
  for preset in "${PRESETS[@]}"; do
    args+=("$preset=../$DIR/g1_${preset}.jsonl"); caps+=("$preset=../$DIR/capacity_${preset}.jsonl")
    seconds+=("$preset=../$DIR/g2_${preset}.jsonl")
  done
  rc=0
  (cd Stage5 && "$PY" checks/dummy/check_dummy_s5_19_memo_gpu.py --aggregate "${args[@]}" --capacity "${caps[@]}" \
     --g2 "${seconds[@]}") > "$DIR/aggregate.json" || rc=$?
  cat "$DIR/aggregate.json"
  echo "aggregate: exit=${rc}"
  STATUS=$rc
fi
chmod a-w "$DIR"/*.jsonl "$DIR"/aggregate.json 2>/dev/null || true
echo "run directory: $DIR"
echo "exit=$STATUS"
exit "$STATUS"
