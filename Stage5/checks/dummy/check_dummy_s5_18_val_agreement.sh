#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18: the T-plan agreement check of one run (report 14.23.2 / 14.25) on
# hand-made values and on the S5-17 synthetic world: agreement, the 1e-4
# boundary, TP0 sets over GT-positive videos, validation-only reads, the
# ordered val_files.txt binding and every stop. numpy/h5py and git. No torch,
# no real data.
#
#   bash checks/dummy/check_dummy_s5_18_val_agreement.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 T-plan agreement synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_val_agreement.py" "$@"

echo "Done."
