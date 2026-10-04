#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-1: the threshold-free copies equal the frozen S5-13 checker's
# functions (imported, never run as a CLI), the S5-18 comparison-side rules
# (AP without negatives, the all-negative operating point, undefined never 0)
# and the ECE bin rules. numpy only. No torch, no real data.
#
#   bash checks/dummy/check_dummy_s5_18_threshold_free.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 threshold-free metrics synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_threshold_free.py" "$@"

echo "Done."
