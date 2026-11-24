#!/usr/bin/env bash
# S5-19 geometry memo, VB-G3: the limited real-data check (memo plan v7 3.2; reports 329-331). Run ONCE, after the
# approval (P4), from the repository root on the real machine, never while another GPU job runs:
#   PY=<env python> VBG12_AGGREGATE=.tmp/s5_19_speed/vbg1/<UTC>/aggregate.json VBG12_AGGREGATE_SHA256=<approved> \
#     bash docs/stage5/s5-19/stage5_s5_19_memo_v3_run.sh
# Gates here: clean tree, no GPU compute process, the R_B source gates (rb_source_gate: diff/status made now, rb_tree,
# rb_candidates, rb_acmp_accepted; report 339 MB-P3-1, P4) and the current environment equal to J-1 (rb_env_gate),
# each under timeout and started only when it and the parent's minimum still fit in the total. The parent
# (check_stage5_s5_19_memo_v3.py) then checks the approved pins with the formal V1 / V2 runs, V3's frozen selection
# and the passed VB-G1/G2 aggregate (its approved SHA-256, recomputed from its records against the current sources),
# and runs one supervised child per preset. Report 335 MB-V3-3: TOTAL_SECONDS (3 h, inside the approved 8 GPU hours)
# is the whole launcher time INCLUDING the KILL grace: the parent's TERM limit is TOTAL - (time spent so far) - GRACE,
# and the parent gets a deadline below that. Report 341.3: after the parent, the hashes of the shared records are a
# bounded step inside the same total (FINAL_SECONDS kept for it); if it does not finish, the run is not a success (7);
# the seconds of end.txt (in the gate directory) are measured after its result is known. The run id is fixed here, before the parent starts, and only that run's
# shared directory is shown. A stop of the parent reaps its running child group (MB-V3-2, in the parent).
set -euo pipefail

TOTAL_SECONDS=10800
GRACE_SECONDS=60
PARENT_MARGIN_SECONDS=120   # the parent's deadline is this far before its TERM limit (room for the summary)
MIN_DEADLINE_SECONDS=1200   # refuse when not even one condition's time is left
GATE_SECONDS=300            # the three R_B gates together
ENV_SECONDS=600             # the J-1 environment gate
FINAL_SECONDS=30            # the finalization: hashes of the shared records (bounded, report 341.3)
APPROVED_PINS_SHA256="7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690"   # report 242.5
V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261108T153247Z/summary.json"
V2_SUMMARY="../.tmp/s5_19_verify/v2_runs/20261109T015726Z/summary.json"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
REL="${HERE#"$ROOT"/}"
: "${PY:?set PY to the environment python}"
export PY
: "${VBG12_AGGREGATE:?set VBG12_AGGREGATE to the aggregate.json of the passed VB-G1/G2 run}"
: "${VBG12_AGGREGATE_SHA256:?set VBG12_AGGREGATE_SHA256 to the approved SHA-256 of that aggregate.json}"
VERIFIER="Stage5/checks/real_h5/check_stage5_s5_19_memo_v3.py"
LIBRARY="$REL/stage5_s5_19_rb_lib.sh"
LAUNCH_START="$(date -u +%s)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"          # the run id of this run (MB-V3-3)
GATE_DIR=".tmp/s5_19_speed/vbg3_env/$STAMP"    # this run's gate records (R_B gates, environment, steps)
SHARED=".tmp/s5_19_speed/vbg3/$STAMP"

echo "== memo VB-G3 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "HEAD $(git rev-parse HEAD)"
sha256sum "$VERIFIER" "$REL/stage5_s5_19_memo_v3_run.sh" "$LIBRARY" "$REL/stage5_s5_19_rb_check.py" \
  Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py \
  Stage5/stage5/s519/geometry_memo.py "$VBG12_AGGREGATE"
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "refused: the work tree is not clean"; git status --short; exit 3
fi
if [ -n "$(timeout --kill-after=5s 30s nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
           || echo query_failed)" ]; then
  echo "refused: a GPU compute process is present or nvidia-smi failed"; exit 3
fi
mkdir -p "$(dirname "$GATE_DIR")"
[ ! -e "$SHARED" ] && mkdir "$GATE_DIR" 2>/dev/null || { echo "refused: run $STAMP exists"; exit 3; }
# shellcheck source=/dev/null
source "$LIBRARY" || { echo "refused: cannot read $LIBRARY"; exit 3; }
RB_DEADLINE=$(( LAUNCH_START + TOTAL_SECONDS )); RB_GRACE=$GRACE_SECONDS; RB_STEPS="$ROOT/$GATE_DIR/steps.txt"
FINAL_AFTER=$(( FINAL_SECONDS + GRACE_SECONDS ))                    # kept for the finalization
AFTER=$(( PARENT_MARGIN_SECONDS + MIN_DEADLINE_SECONDS + GRACE_SECONDS + FINAL_AFTER ))   # the parent's minimum must fit
SHORT="refused: less than one condition's time is left"
rb_fits rb_gates "$GATE_SECONDS" "$AFTER" || { echo "$SHORT"; exit 3; }
rb_timed rb_gates "$GATE_SECONDS" bash -uo pipefail -c 'source "$1" && rb_source_gate "$2"' _ "$LIBRARY" "$GATE_DIR" \
  || { echo "refused: the current tree is not the accepted R_B (report 339 MB-P3-1)"; exit 3; }
rb_fits env_gate "$ENV_SECONDS" "$AFTER" || { echo "$SHORT"; exit 3; }
rb_timed env_gate "$ENV_SECONDS" bash -uo pipefail -c 'source "$1" && rb_env_gate "$2"' _ "$LIBRARY" "$GATE_DIR/env.txt" \
  || { echo "refused: the environment differs from J-1 (report 330.2)"; exit 3; }

SPENT=$(( $(date -u +%s) - LAUNCH_START ))
LIMIT=$(( TOTAL_SECONDS - SPENT - GRACE_SECONDS - FINAL_AFTER ))   # TERM here, KILL GRACE later, then the finalization
DEADLINE=$(( LIMIT - PARENT_MARGIN_SECONDS ))
[ "$DEADLINE" -gt "$MIN_DEADLINE_SECONDS" ] || { echo "$SHORT"; exit 3; }
echo "run $STAMP: spent ${SPENT}s, parent TERM limit ${LIMIT}s (+${GRACE_SECONDS}s), parent deadline ${DEADLINE}s"
RC=0
(cd Stage5 && timeout --kill-after="${GRACE_SECONDS}s" "${LIMIT}s" env CUDA_VISIBLE_DEVICES=0 "$PY" \
   checks/real_h5/check_stage5_s5_19_memo_v3.py --approved_pins_sha256 "$APPROVED_PINS_SHA256" \
   --v1_summary "$V1_SUMMARY" --v2_summary "$V2_SUMMARY" --vbg12_aggregate "../$VBG12_AGGREGATE" \
   --vbg12_aggregate_sha256 "$VBG12_AGGREGATE_SHA256" --run_id "$STAMP" --deadline_seconds "$DEADLINE") || RC=$?
STARTED=$(( $(date -u +%s) - LAUNCH_START ))
FIN="not_run"; FRC=0; BUDGET="$(rb_final_budget "$FINAL_SECONDS")"
if [ "$BUDGET" -ge 1 ]; then   # the finalization, bounded: hashes of this run's shared records
  rb_timed finalize "$BUDGET" bash -uo pipefail -c 'shopt -s nullglob; f=("$1"/*); [ "${#f[@]}" -eq 0 ] && exit 0
    sha256sum "${f[@]}" > "$2" && cat "$2"' _ "$SHARED" "$GATE_DIR/shared.sha256" || FRC=$?
  if [ "$FRC" -eq 0 ]; then FIN="ok"; else FIN="exit_${FRC}"; fi
fi
if [ "$FIN" != ok ] && [ "$RC" -eq 0 ]; then RC=7; fi          # not finished -> not a success
SECONDS_ALL=$(( $(date -u +%s) - LAUNCH_START ))                 # after the finalization's result is known
printf 'run=%s\nfinalization_started=%s\nfinalization=%s\nseconds=%s\ntotal_seconds=%s\nexit=%s\n' \
  "$STAMP" "$STARTED" "$FIN" "$SECONDS_ALL" "$TOTAL_SECONDS" "$RC" > "$GATE_DIR/end.txt"
echo "launcher seconds ${SECONDS_ALL} of ${TOTAL_SECONDS} (grace and finalization included); finalization: ${FIN}"
echo "gate records: $GATE_DIR"
echo "shared directory: $SHARED"
echo "exit=$RC"
exit "$RC"
