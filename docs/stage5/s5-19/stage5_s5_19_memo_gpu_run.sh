#!/usr/bin/env bash
# S5-19 geometry memo, GPU verification VB-G1 and VB-G2 (memo plan v9 3.2-3.4, reports 326/327/339). Synthetic inputs only. Run ONCE, after the
# approval, from the repository root on the real machine, never while another GPU job runs:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh
# Steps, in this order, each bounded: the R_B gates (rb_source_gate: diff/status made now, rb_tree, rb_candidates,
# rb_acmp_accepted; report 339 MB-P3-1), the J-1 environment gate, one process per target in the fixed order (g1 for
# the nine presets (ARM order), then g2 (training entry, S4-6 restore and next F/G, pre-update G-P) for the nine, then
# capacity for the nine), then the aggregate judgement (no GPU). Report 339 MB-P3-2: TOTAL_SECONDS is the WHOLE
# launcher time from its first line, KILL grace included: each step runs under `timeout` (TERM to its process group at
# its budget, KILL GRACE_SECONDS later) and starts only when its budget + grace + what must follow (the aggregate and
# the end record) fit before the deadline; otherwise the run stops there and keeps what it has. A gate or target that
# does not exit 0 stops the run (no retry, no skip). The end record (seconds, stop reason, exit) is end.txt.
# Output: a NEW directory .tmp/s5_19_speed/vbg1/<UTC>/ (refused if it exists); only relative paths are printed.
set -euo pipefail

PER_TARGET_SECONDS=900
GRACE_SECONDS=60
TOTAL_SECONDS=6600        # 110 min: VB-G1 and VB-G2 within their 2 h (memo plan 3.2), the whole launcher
GATE_SECONDS=300          # the three R_B gates together
ENV_SECONDS=600           # the J-1 environment gate
AGGREGATE_SECONDS=300     # the aggregate judgement
FINAL_SECONDS=30          # hashes, end record and read-only marks after the last bounded step
PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)

LAUNCH_START="$(date -u +%s)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
REL="${HERE#"$ROOT"/}"
: "${PY:?set PY to the environment python}"
export PY
VERIFIER="Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py"
SELF="$REL/stage5_s5_19_memo_gpu_run.sh"
LIBRARY="$REL/stage5_s5_19_rb_lib.sh"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DIR=".tmp/s5_19_speed/vbg1/$STAMP"

echo "== memo VB-G1/G2 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "HEAD $(git rev-parse HEAD)"
sha256sum "$VERIFIER" "$SELF" "$LIBRARY" "$REL/stage5_s5_19_rb_check.py" Stage5/stage5/s519/geometry_memo.py \
  Stage5/stage5/s519/model.py Stage5/stage5/s519/trainer.py
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "refused: the work tree is not clean"; git status --short; exit 3
fi
if [ -n "$(timeout --kill-after=5s 30s nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
           || echo query_failed)" ]; then
  echo "refused: a GPU compute process is present or nvidia-smi failed"; exit 3
fi
mkdir -p "$(dirname "$DIR")"
mkdir "$DIR" 2>/dev/null || { echo "refused: $DIR exists"; exit 3; }    # atomic: a run never reuses a directory

STOP=""; STATUS=3; PHASE="library"
finish() {  # the end record of this run, whatever ended it; the records are kept and made read-only
  local rc=$?
  if [ -z "$STOP" ]; then STOP="unexpected_during:${PHASE}"; STATUS=$(( rc == 0 ? 3 : rc )); fi
  local seconds=$(( $(date -u +%s) - LAUNCH_START ))
  printf 'run=%s\nseconds=%s\ntotal_seconds=%s\nstop_reason=%s\nexit=%s\n' "$STAMP" "$seconds" "$TOTAL_SECONDS" \
    "$STOP" "$STATUS" > "$DIR/end.txt"
  sha256sum "$DIR"/*.jsonl 2>/dev/null || true
  find "$DIR" -maxdepth 1 -type f -exec chmod a-w {} +
  echo "launcher seconds ${seconds} of ${TOTAL_SECONDS} (grace included); stop: ${STOP}"
  echo "run directory: $DIR"
  echo "exit=$STATUS"
  exit "$STATUS"
}
trap finish EXIT
stop() { STOP="$1"; STATUS="$2"; exit "$2"; }

# shellcheck source=/dev/null
source "$LIBRARY" || stop "refused:library" 3
RB_DEADLINE=$(( LAUNCH_START + TOTAL_SECONDS )); RB_GRACE=$GRACE_SECONDS; RB_STEPS="$ROOT/$DIR/steps.txt"
AFTER=$(( AGGREGATE_SECONDS + GRACE_SECONDS + FINAL_SECONDS ))     # kept for the aggregate and the end record

PHASE="rb_gates"
rb_fits rb_gates "$GATE_SECONDS" "$AFTER" || stop "time_short:rb_gates" 5
rc=0; rb_timed rb_gates "$GATE_SECONDS" bash -uo pipefail -c 'source "$1" && rb_source_gate "$2"' _ "$LIBRARY" "$DIR" || rc=$?
[ "$rc" -eq 0 ] || { echo "refused: the current tree is not the accepted R_B (report 339 MB-P3-1)"; stop "refused:rb_gates:exit_${rc}" 3; }

PHASE="env_gate"
rb_fits env_gate "$ENV_SECONDS" "$AFTER" || stop "time_short:env_gate" 5
rc=0; rb_timed env_gate "$ENV_SECONDS" bash -uo pipefail -c 'source "$1" && rb_env_gate "$2"' _ "$LIBRARY" "$DIR/env.txt" || rc=$?
[ "$rc" -eq 0 ] || { echo "refused: the environment differs from J-1 (report 330.2)"; stop "refused:env_gate:exit_${rc}" 3; }

for part in g1 g2 capacity; do
  for preset in "${PRESETS[@]}"; do
    PHASE="$part $preset"
    rb_fits "$PHASE" "$PER_TARGET_SECONDS" "$AFTER" || stop "time_short:${part}_${preset}" 5
    extra=()
    if [ "$part" = g2 ]; then extra=(--work "../$DIR/g2_work_${preset}"); fi
    rc=0
    (cd Stage5 && rb_timed "$PHASE" "$PER_TARGET_SECONDS" env CUDA_VISIBLE_DEVICES=0 "$PY" \
       "checks/dummy/check_dummy_s5_19_memo_gpu.py" --part "$part" --preset "$preset" \
       --out "../$DIR/${part}_${preset}.jsonl" "${extra[@]}") || rc=$?
    [ "$rc" -eq 0 ] || stop "target:${part}_${preset}:exit_${rc}" 4
  done
done

PHASE="aggregate"
rb_fits aggregate "$AGGREGATE_SECONDS" "$FINAL_SECONDS" || stop "time_short:aggregate" 5
args=(); caps=(); seconds=()
for preset in "${PRESETS[@]}"; do
  args+=("$preset=../$DIR/g1_${preset}.jsonl"); caps+=("$preset=../$DIR/capacity_${preset}.jsonl")
  seconds+=("$preset=../$DIR/g2_${preset}.jsonl")
done
rc=0
(cd Stage5 && rb_timed aggregate "$AGGREGATE_SECONDS" "$PY" checks/dummy/check_dummy_s5_19_memo_gpu.py \
   --aggregate "${args[@]}" --capacity "${caps[@]}" --g2 "${seconds[@]}") > "$DIR/aggregate.json" || rc=$?
cat "$DIR/aggregate.json"
if [ "$rc" -eq 0 ]; then stop "completed" 0; else stop "aggregate:exit_${rc}" "$rc"; fi
