#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19.1 synthetic checks (Policy v3 6.2; report 7.2). No real data, no GPU; everything is written to a
# temporary directory that is removed. Run on the real machine (the workspace only does syntax checks).
#
#   core  stage5/s519p1: aggregation parameters, sampling rule, nearest-neighbour kernel and its memory rule,
#         one-video states / distances / coverage, FP-subset consistency with metrics.fp_spatial_classes
#   cli   analyze_stage5_s5_19_p1.py end to end on the S5-17 synthetic world (6 runs, 24 evaluations, 24
#         geometry records), refusals, privacy of the shared JSONs and of stderr, shared schema refusals (R4),
#         0600 private files and traceback under umask 022 (R6)
#   R6    the launcher sets umask 077 before its first mkdir / redirect; with that umask the launcher's stderr
#         redirects are 0600 while the child runs and after it is cut off by timeout (an abnormal end)
#
#   bash checks/dummy/check_dummy_s5_19_p1.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}" || { echo "cannot enter ${SCRIPT_DIR}"; exit 1; }

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-19.1 synthetic checks"
echo "  python : ${PYTHON}"
"${PYTHON}" -c 'import numpy; print("  numpy  :", numpy.__version__)'

RC=0
for name in core cli view; do
  echo "== ${name}"
  "${PYTHON}" "checks/dummy/check_dummy_s5_19_p1_${name}.py"
  rc=$?
  echo "${name}: exit=${rc}"
  (( rc == 0 )) || RC=1
done
bash -n analyze_stage5_s5_19_p1.sh && echo "launcher syntax: ok" || { echo "launcher syntax: FAILED"; RC=1; }

echo "== R6 launcher file modes"
UMASK_LINE="$(grep -n -m1 -E '^umask 077$' analyze_stage5_s5_19_p1.sh | cut -d: -f1)"
CREATE_LINE="$(grep -n -m1 -E '^[^#]*(mkdir |exec 2>>|2>> |> ")' analyze_stage5_s5_19_p1.sh | cut -d: -f1)"
if [[ -n "${UMASK_LINE}" && -n "${CREATE_LINE}" && "${UMASK_LINE}" -lt "${CREATE_LINE}" ]]; then
  echo "umask 077 before the first file creation: ok (line ${UMASK_LINE} < ${CREATE_LINE})"
else
  echo "umask 077 before the first file creation: FAILED"; RC=1
fi
R6_TMP="$(mktemp -d)"
(
  umask 077
  exec 2>> "${R6_TMP}/outer_stderr.txt"
  timeout 3 sleep 30 2>> "${R6_TMP}/child_stderr.txt"
  echo "$?" > "${R6_TMP}/child_exit.txt"
) &
R6_PID=$!
sleep 1
RUNNING="$(stat -c %a "${R6_TMP}/outer_stderr.txt" "${R6_TMP}/child_stderr.txt" | tr '\n' ' ')"
wait "${R6_PID}"
AFTER="$(stat -c %a "${R6_TMP}/outer_stderr.txt" "${R6_TMP}/child_stderr.txt" | tr '\n' ' ')"
CHILD_EXIT="$(cat "${R6_TMP}/child_exit.txt" 2>/dev/null)"
rm -rf "${R6_TMP}"
if [[ "${RUNNING}" == "600 600 " && "${AFTER}" == "600 600 " && "${CHILD_EXIT}" == "124" ]]; then
  echo "stderr files 0600 while running and after a timeout (exit ${CHILD_EXIT}): ok"
else
  echo "stderr files 0600 while running and after a timeout: FAILED (running ${RUNNING}; after ${AFTER}; exit ${CHILD_EXIT})"
  RC=1
fi
echo "overall exit=${RC}"
exit "${RC}"
