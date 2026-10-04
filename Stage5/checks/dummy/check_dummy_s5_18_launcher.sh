#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-3: fixed conditions of the arm launcher, launch tokens honoured by
# train_stage5.sh and classified by the parity checker, argument checks before
# any file access (the launchers are not run against data), and the launch
# manifest writer against a synthetic contract. No real data.
#
#   bash checks/dummy/check_dummy_s5_18_launcher.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 launcher synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_launcher.py" "$@"

echo "Done."
