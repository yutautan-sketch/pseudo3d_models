#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19.1 synthetic checks (Policy v3 6.2; report 7.2). No real data, no GPU; everything is written to a
# temporary directory that is removed. Run on the real machine (the workspace only does syntax checks).
#
#   core  stage5/s519p1: aggregation parameters, sampling rule, nearest-neighbour kernel and its memory rule,
#         one-video states / distances / coverage, FP-subset consistency with metrics.fp_spatial_classes
#   cli   analyze_stage5_s5_19_p1.py end to end on the S5-17 synthetic world (6 runs, 24 evaluations, 24
#         geometry records), refusals, privacy of the shared JSONs and of stderr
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
for name in core cli; do
  echo "== ${name}"
  "${PYTHON}" "checks/dummy/check_dummy_s5_19_p1_${name}.py"
  rc=$?
  echo "${name}: exit=${rc}"
  (( rc == 0 )) || RC=1
done
bash -n analyze_stage5_s5_19_p1.sh && echo "launcher syntax: ok" || { echo "launcher syntax: FAILED"; RC=1; }
echo "overall exit=${RC}"
exit "${RC}"
