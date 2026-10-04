#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-2: soft Dice and the CE + Dice composite -- finite values,
# analytic boundaries (L = 0 at a perfect match), FP growth and the window
# unit, gradient signs and finite differences, D1 saturation vs D0 exclusion,
# the CE part and N_pre identical to the CE loss, constructor refusals.
# torch on CPU. No real data, no CUDA.
#
#   bash checks/dummy/check_dummy_s5_18_composite_loss.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 composite loss synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_composite_loss.py" "$@"

echo "Done."
