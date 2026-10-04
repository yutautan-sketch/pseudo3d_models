#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-1: evaluate_stage5_geometry.py verify-constants and diagnose --
# constants reported not substituted, provenance/coverage from generation,
# fixed constants and representations, the shared-JSON item gate, refusals
# with nothing shared. Reuses the S5-17 synthetic world. numpy/h5py and git.
# No torch, no real data.
#
#   bash checks/dummy/check_dummy_s5_18_geometry_producer.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 geometry producer-profile synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_geometry_producer.py" "$@"

echo "Done."
