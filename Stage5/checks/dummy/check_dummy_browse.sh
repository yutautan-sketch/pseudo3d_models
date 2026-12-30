#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19.2 web viewer: synthetic checks (web viewer plan 9.1). CPU only, no real data; the temporary files are removed
# and the real attempt record is not used. Stops after 180 s.
#   bash checks/dummy/check_dummy_browse.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}" || { echo "cannot enter ${SCRIPT_DIR}"; exit 1; }
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"
export CUDA_VISIBLE_DEVICES=""

echo "Stage5 S5-19.2 web viewer synthetic checks; HEAD $(git --no-optional-locks rev-parse --short HEAD)"
sha256sum browse_stage5_results.py browse_stage5_results.html prepare_stage5_browse_data.py checks/dummy/check_dummy_browse.py
"${PYTHON}" -c 'import sys, numpy, h5py, scipy, torch; print("python", sys.version.split()[0], "numpy", numpy.__version__, "h5py", h5py.__version__, "scipy", scipy.__version__, "torch", torch.__version__)'
T0="$(date +%s)"
timeout --signal=INT --kill-after=15 180 "${PYTHON}" checks/dummy/check_dummy_browse.py
RC=$?
echo "exit=${RC} wall_seconds=$(( $(date +%s) - T0 ))"
exit "${RC}"
