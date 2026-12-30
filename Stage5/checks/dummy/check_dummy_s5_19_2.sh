#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19.2 synthetic checks (display plan 6.1). CPU only, no real data; the temporary files are removed.
#   bash checks/dummy/check_dummy_s5_19_2.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}" || { echo "cannot enter ${SCRIPT_DIR}"; exit 1; }
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"
export CUDA_VISIBLE_DEVICES=""

echo "Stage5 S5-19.2 synthetic checks; HEAD $(git --no-optional-locks rev-parse --short HEAD)"
sha256sum prepare_stage5_s5_19_2_view.py view_stage5_s5_19_2.py checks/dummy/check_dummy_s5_19_2.py
"${PYTHON}" -c 'import numpy, pyvista, vtk; print("numpy", numpy.__version__, "pyvista", pyvista.__version__, "vtk", vtk.vtkVersion.GetVTKVersion())'
T0="$(date +%s)"
"${PYTHON}" checks/dummy/check_dummy_s5_19_2.py
RC=$?
echo "exit=${RC} wall_seconds=$(( $(date +%s) - T0 ))"
exit "${RC}"
