#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-3: the decision rules on hand-made inputs, an end-to-end
# comparison on the S5-17 synthetic world (evaluations, geometry diagnose,
# comparison) with an aggregate-only shared JSON, and refusals. numpy/h5py and
# git. No torch, no real data.
#
#   bash checks/dummy/check_dummy_s5_18_compare.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 arm comparison synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_compare.py" "$@"

echo "Done."
