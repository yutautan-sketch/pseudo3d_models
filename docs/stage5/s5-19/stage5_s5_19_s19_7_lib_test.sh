#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-7: CPU check of stage5_s5_19_s19_7_lib.sh with dummy commands only (report 223 R1/R2).
# No GPU, no torch, no Stage5 code, no data. Writes only into a new temporary directory, removed at the end.
#
#   bash docs/stage5/s5-19/stage5_s5_19_s19_7_lib_test.sh; echo "exit=$?"
#
# One line per case ("pass" / "FAIL"), then a summary. Exit 0 = every case passed.
# ------------------------------------------------------------
set -uo pipefail

LIB="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/stage5_s5_19_s19_7_lib.sh"
# shellcheck source=stage5_s5_19_s19_7_lib.sh
source "${LIB}" || exit 2
T="$(mktemp -d)" || exit 2
trap 'pkill -f "s7test_" 2> /dev/null; pkill -f "sleep 6017" 2> /dev/null; rm -rf "${T}"' EXIT   # no dummy may outlive the test
n=0
failed=0
fresh() { S7_PID=""; S7_RC=999; S7_LEFT=999; S7_TIMED_OUT=999; }   # no value of an earlier case can pass a case
start() {  # start <out> <cmd...>: s7_start, with its failure as a result of its own
  fresh
  s7_start "$@"; local r=$?
  [[ "${r}" == "0" ]] || { n=$((n + 1)); failed=$((failed + 1)); echo "FAIL start:${2} s7_start=${r}"; }
  return "${r}"
}
result() {  # result <case> <0 = pass> [detail]
  n=$((n + 1))
  if [[ "$2" == "0" ]]; then echo "pass ${1}"; else failed=$((failed + 1)); echo "FAIL ${1} ${3:-}"; fi
}
pgid_left() {  # live processes whose command line carries the marker
  pgrep -f -- "$1" > /dev/null && echo yes || echo no
}

# ---- R1: the child environment ----------------------------------------------------------------------------
FAKE_PY="${T}/env/bin/python"
mkdir -p "${T}/env/bin"
( export PYTHON=/wrong/python STAGE5_DIR=/wrong/dir PYTHONPATH=/wrong CUDA_VISIBLE_DEVICES=1 LD_PRELOAD= \
    CUBLAS_WORKSPACE_CONFIG=:4096:8
  unset CONDA_PREFIX
  s7_child_env "${FAKE_PY}" /fixed/Stage5 || exit 1
  env -i "${S7_ENV[@]}" env | sort ) > "${T}/child_env.txt"
ok=1
grep -qx "PYTHON=${FAKE_PY}" "${T}/child_env.txt" && grep -qx "STAGE5_DIR=/fixed/Stage5" "${T}/child_env.txt" \
  && grep -qx "CONDA_PREFIX=${T}/env" "${T}/child_env.txt" \
  && ! grep -qE '^(PYTHONPATH|CUDA_VISIBLE_DEVICES|LD_PRELOAD|CUBLAS_WORKSPACE_CONFIG)=' "${T}/child_env.txt" && ok=0
result "r1:inherited_values_do_not_reach_the_child" "${ok}" "$(tr '\n' ' ' < "${T}/child_env.txt")"

( export CONDA_PREFIX=/other/env; s7_child_env "${FAKE_PY}" /fixed/Stage5 ) > /dev/null
[[ $? != 0 ]]; result "r1:other_conda_prefix_refused" $?

( export CONDA_PREFIX="${T}/env"; s7_child_env "${FAKE_PY}" /fixed/Stage5 ) > /dev/null
result "r1:same_conda_prefix_accepted" $?

( export PYTHON=/wrong/python; s7_inherited ) | grep -qx "PYTHON=/wrong/python"
result "r1:inherited_values_recorded" $?

# ---- R2: process groups ------------------------------------------------------------------------------------
for want in 0 4; do
  start "${T}/out_${want}.txt" bash -c "exit ${want}" && s7_wait "${S7_PID}" 30 2
  [[ "${S7_RC}" == "${want}" && "${S7_TIMED_OUT}" == "0" ]]; result "r2:exit_code_${want}_passed_through" $? "rc=${S7_RC}"
done

M="s7test_timeout_$$"
start "${T}/out_to.txt" bash -c "sleep 6017 & sleep 6017 & exec -a ${M} sleep 6017" && s7_wait "${S7_PID}" 2 2
[[ "${S7_RC}" == "124" && "${S7_TIMED_OUT}" == "1" && "${S7_LEFT}" == "0" && "$(pgid_left "${M}")" == "no" ]] \
  && ! pgrep -f "sleep 6017" > /dev/null
result "r2:time_limit_stops_the_whole_group" $? "rc=${S7_RC} left=${S7_LEFT}"
pgrep -f s7_watchdog > /dev/null; [[ $? != 0 ]]; result "r2:watchdog_gone" $?

M="s7test_ignore_$$"
start "${T}/out_ig.txt" bash -c "trap '' TERM; exec -a ${M} bash -c 'trap \"\" TERM; while true; do sleep 1; done'" \
  && s7_wait "${S7_PID}" 1 1
[[ "${S7_RC}" == "124" && "${S7_LEFT}" == "0" && "$(pgid_left "${M}")" == "no" ]]
result "r2:term_ignored_then_kill" $? "rc=${S7_RC} left=${S7_LEFT}"

# a driver like stage5_s5_19_s19_7_run.sh: trap -> flag while waiting; nothing after the wait may run
cat > "${T}/driver.sh" << EOF
source "${LIB}"
on_signal() { echo "signal \$1"; S7_INTERRUPTED=1; }
trap 'on_signal TERM' TERM; trap 'on_signal HUP' HUP; trap 'on_signal INT' INT
s7_start "${T}/out_drv.txt" bash -c 'sleep 6017 & exec -a s7test_driver_child_\$\$ sleep 6017' || exit 3
s7_wait "\${S7_PID}" 600 2
echo "rc \${S7_RC} left \${S7_LEFT}"
[[ "\${S7_INTERRUPTED}" == "1" ]] && exit 1
echo AFTER
EOF
for sig in TERM HUP; do
  bash "${T}/driver.sh" > "${T}/drv_${sig}.txt" 2>&1 &
  d=$!
  sleep 1.5
  kill "-${sig}" "${d}"
  wait "${d}"
  drc=$?
  ok=1
  [[ "${drc}" == "1" ]] && grep -qx "rc 130 left 0" "${T}/drv_${sig}.txt" && ! grep -qx AFTER "${T}/drv_${sig}.txt" \
    && ! pgrep -f "s7test_driver_child" > /dev/null && ! pgrep -f "sleep 6017" > /dev/null && ok=0
  result "r2:${sig,,}_to_the_driver_stops_the_group_and_nothing_follows" "${ok}" "rc=${drc} $(tr '\n' ' ' < "${T}/drv_${sig}.txt")"
done

M="s7test_orphan_$$"
start "${T}/out_or.txt" bash -c "( exec -a ${M} sleep 6017 ) & exit 0" && s7_wait "${S7_PID}" 30 2 > "${T}/or.txt"
[[ "${S7_RC}" == "0" && "${S7_LEFT}" == "0" && "$(pgid_left "${M}")" == "no" ]] && grep -q "outlived the leader" "${T}/or.txt"
result "r2:leftover_after_a_normal_exit_is_stopped_and_reported" $? "rc=${S7_RC} left=${S7_LEFT}"

echo "{\"summary\": \"s5_19_s19_7_lib_test\", \"cases\": ${n}, \"failed\": ${failed}}"
[[ "${failed}" == "0" ]]
