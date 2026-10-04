#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-3: the A/B parity checker -- category tables cover every config
# key, a normal pair passes, and each forbidden difference is refused one at a
# time. Synthetic run directories only. No torch, no real data.
#
#   bash checks/dummy/check_dummy_s5_18_parity.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 parity checker synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_parity.py" "$@"

echo "Done."
