#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-8: synthetic checks of stage5_s5_19_s19_8_lib.sh (report 232.3-4). CPU, dummy processes only
# (sleep, bash, true); no GPU, no Stage5 code, no real data, no file outside a temporary directory.
#
#   order       every stage passes: both started in order, nothing stopped
#   P1 -> P2    P1 exit 4 / P1 check fails / P1 reaches its limit / P1 interrupted (TERM, HUP to a driver of the
#               runner's form): P2 is never started (its marker is never written) and P1's group is gone
#   groups      on the limit a grandchild is stopped with the group; a process that outlives a passing launcher
#               is stopped and the stage does not pass
#   run ids     s8_after_newest: no root, a taken second, a later run id (refused after 5 s), and two stages whose
#               launchers take no time and name their run by the UTC second get two run ids (report 237)
#
# The cleanup stops only the process groups this test started (their PGIDs are recorded); it uses no name pattern.
#
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_8_lib_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${HERE}/stage5_s5_19_s19_8_lib.sh" || { echo "cannot read the lib"; exit 1; }

TMP="$(mktemp -d)" || exit 1
PGIDS=()
PASSED=0
FAILED=0

cleanup() {
  local g
  for g in "${PGIDS[@]}"; do kill -KILL -- "-${g}" 2>/dev/null; done
  rm -rf "${TMP}"
}
trap cleanup EXIT

result() {  # NAME CONDITION...
  local name="$1"
  shift
  if "$@"; then echo "pass ${name}"; PASSED=$((PASSED + 1)); else echo "FAIL ${name}"; FAILED=$((FAILED + 1)); fi
}

ok_check() { return 0; }
bad_check() { return 1; }

# the stage function of a case: P1 runs ${P1_CMD[@]} with ${P1_CHECK}, P2 only writes its marker
P1_CMD=()
P1_CHECK=ok_check
P1_LIMIT=20
case_stage() {
  local rc
  if [[ "$1" == "P1" ]]; then
    s8_stage P1 "${TMP}/P1.log" "${P1_LIMIT}" 1 "${P1_CHECK}" "${P1_CMD[@]}"
    rc=$?
  else
    s8_stage P2 "${TMP}/P2.log" 20 1 ok_check bash -c "touch '${TMP}/P2.started'"
    rc=$?
  fi
  [[ -n "${S7_PID:-}" ]] && PGIDS+=("${S7_PID}")
  return "${rc}"
}
# s7_wait clears S7_PID: the group id is taken from the stage's own line instead
last_pgid() { sed -n 's/^P1: process group \([0-9]*\)$/\1/p' "$1" | tail -n 1; }

fresh() {
  rm -f "${TMP}"/P1.log* "${TMP}"/P2.log* "${TMP}/P2.started" "${TMP}/out.txt"
  S7_RC=999; S7_LEFT=999; S7_TIMED_OUT=0; S7_INTERRUPTED=0; S8_WHY="unset"; S8_STOPPED_AT="unset"; S8_STARTED=()
}

run_case() {  # runs s8_in_order with its output in out.txt; records P1's group
  s8_in_order case_stage P1 P2 > "${TMP}/out.txt" 2>&1
  CASE_RC=$?
  G="$(last_pgid "${TMP}/out.txt")"
  [[ -n "${G}" ]] && PGIDS+=("${G}")
}
gone() { [[ -n "${G}" && "$(s7_alive "${G}")" == "0" ]]; }
no_p2() { [[ ! -e "${TMP}/P2.started" && "${S8_STARTED[*]}" == "P1" && "${S8_STOPPED_AT}" == "P1" ]]; }

# order
fresh; P1_CMD=(true); P1_CHECK=ok_check; P1_LIMIT=20; run_case
result order:both_started_in_order_and_passed \
  test "${CASE_RC}" == 0 -a "${S8_STARTED[*]}" == "P1 P2" -a -z "${S8_STOPPED_AT}" -a -e "${TMP}/P2.started"

# P1 exit 4
fresh; P1_CMD=(bash -c 'exit 4'); run_case
result p1_exit_4:p2_not_started bash -c "[[ ${CASE_RC} == 1 && '${S8_WHY}' == exit_4 && ${S7_RC} == 4 ]]"
result p1_exit_4:no_p2_marker no_p2

# P1 check fails
fresh; P1_CMD=(true); P1_CHECK=bad_check; run_case
result p1_check_fails:p2_not_started bash -c "[[ ${CASE_RC} == 1 && '${S8_WHY}' == check_of_this_run ]]"
result p1_check_fails:no_p2_marker no_p2
P1_CHECK=ok_check

# P1 reaches its limit, with a grandchild
fresh; P1_CMD=(bash -c 'sleep 6031 & sleep 6031'); P1_LIMIT=1; run_case
result p1_time_limit:p2_not_started bash -c "[[ ${CASE_RC} == 1 && '${S8_WHY}' == time_limit && ${S7_RC} == 124 ]]"
result p1_time_limit:group_with_grandchild_gone gone
result p1_time_limit:no_p2_marker no_p2
P1_LIMIT=20

# a process outlives a launcher that exits 0
fresh; P1_CMD=(bash -c 'sleep 6032 & exit 0'); run_case
result outlived:stage_not_passed bash -c "[[ ${CASE_RC} == 1 && '${S8_WHY}' == processes_outlived_the_launcher ]]"
result outlived:group_gone gone
result outlived:no_p2_marker no_p2

# interrupted: a driver of the runner's form (trap -> S7_INTERRUPTED; exit unless waiting), TERM and HUP
cat > "${TMP}/driver.sh" <<'EOF'
source "$1" || exit 9
TMP="$2"
on_signal() { echo "interrupted by $1"; S7_INTERRUPTED=1; [[ "${S8_IN_WAIT}" == "1" ]] || exit 1; }
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
ok_check() { return 0; }
stage() {
  if [[ "$1" == "P1" ]]; then s8_stage P1 "${TMP}/P1.log" 60 1 ok_check bash -c "echo started > '${TMP}/P1.started'; sleep 6033"
  else s8_stage P2 "${TMP}/P2.log" 20 1 ok_check bash -c "touch '${TMP}/P2.started'"; fi
}
s8_in_order stage P1 P2
echo "driver rc=$? why=${S8_WHY} stopped=${S8_STOPPED_AT} started=${S8_STARTED[*]} left=${S7_LEFT}"
EOF
for sig in TERM HUP; do
  fresh; rm -f "${TMP}/P1.started"
  bash "${TMP}/driver.sh" "${HERE}/stage5_s5_19_s19_8_lib.sh" "${TMP}" > "${TMP}/out.txt" 2>&1 &
  D=$!
  G=""
  for (( i = 0; i < 100; i++ )); do   # the child has started and the driver has printed its group
    G="$(last_pgid "${TMP}/out.txt")"
    [[ -e "${TMP}/P1.started" && -n "${G}" ]] && break
    sleep 0.1
  done
  [[ -n "${G}" ]] && PGIDS+=("${G}")
  kill -"${sig}" "${D}"
  wait "${D}"
  result "interrupted_${sig}:p2_not_started" grep -q "driver rc=1 why=interrupted stopped=P1 started=P1 left=0" "${TMP}/out.txt"
  result "interrupted_${sig}:group_gone" gone
  result "interrupted_${sig}:no_p2_marker" test ! -e "${TMP}/P2.started"
done

# run ids by the UTC second (report 237): s8_after_newest
R="${TMP}/runs"
result after_newest:no_root_returns_at_once s8_after_newest "${TMP}/no_such_root"
mkdir -p "${R}/$(date -u +%Y%m%dT%H%M%SZ)"
s8_after_newest "${R}"; rc=$?
newest="$(ls "${R}" | sort | tail -n 1)"
result after_newest:waits_past_the_taken_second bash -c "[[ ${rc} == 0 && \"\$(date -u +%Y%m%dT%H%M%SZ)\" > '${newest}' ]]"
mkdir -p "${TMP}/future/20991231T235959Z"
result after_newest:refuses_a_later_run_id_after_5_s bash -c "! ( source '${HERE}/stage5_s5_19_s19_8_lib.sh'; s8_after_newest '${TMP}/future' )"
# two stages whose launchers take no time and name their run by the second, as P1 and P2 did
rm -rf "${R}"; mkdir -p "${R}"
fast_stage() {
  s8_after_newest "${R}" || return 1
  s8_stage "$1" "${TMP}/$1.fast.log" 20 1 ok_check bash -c "mkdir '${R}'/\$(date -u +%Y%m%dT%H%M%SZ) || exit 2"
}
fresh; s8_in_order fast_stage P1 P2 > "${TMP}/out.txt" 2>&1; rc=$?
result after_newest:immediate_stages_get_two_run_ids bash -c "[[ ${rc} == 0 && \$(ls '${R}' | wc -l) == 2 ]]"

# what this test started is gone (by the recorded process groups, not by a name)
left=0
for g in "${PGIDS[@]}"; do left=$((left + $(s7_alive "${g}"))); done
result cleanup:no_process_of_this_test_left test "${left}" == 0

echo "lib_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
