#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-1: the shared-JSON item table -- synthesised payloads conform,
# removing any specified item is caught, value checks (defined + undefined,
# null when undefined, finite numbers, denominators, pair counts). If the
# S5-17 shared copies are reachable with their recorded SHA-256, also checks
# that run.json + supplement.json conform and run.json alone is refused for
# exactly the four supplement items; otherwise that section reports NOT RUN.
# stdlib only.
#
#   bash checks/dummy/check_dummy_s5_18_shared_schema.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 shared-schema synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_shared_schema.py" "$@"

echo "Done."
