#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19.1 S19.1-3 synthetic checks (diagnostic plan v5 §10, §15.3). No real data; temporary files are removed.
#   numpy  checks/dummy/check_dummy_s5_19_p1_diag.py      (CPU)
#   gpu    checks/dummy/check_dummy_s5_19_p1_diag_gpu.py  (GPU, the real OpenPoints ops; no other GPU job)
#   bash -n of the launcher
#
#   bash checks/dummy/check_dummy_s5_19_p1_diag.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}" || { echo "cannot enter ${SCRIPT_DIR}"; exit 1; }
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-19.1 S19.1-3 synthetic checks; HEAD $(git --no-optional-locks rev-parse --short HEAD)"
"${PYTHON}" -c 'import numpy, scipy, sklearn, torch; print("  numpy", numpy.__version__, "scipy", scipy.__version__, "sklearn", sklearn.__version__, "torch", torch.__version__)'
RC=0
for name in diag diag_gpu; do
  echo "== ${name}"
  T0="$(date +%s)"
  "${PYTHON}" "checks/dummy/check_dummy_s5_19_p1_${name}.py"
  rc=$?
  echo "${name}: exit=${rc} seconds=$(( $(date +%s) - T0 ))"
  (( rc == 0 )) || RC=1
done
bash -n diagnose_stage5_s5_19_p1.sh && echo "launcher syntax: ok" || { echo "launcher syntax: FAILED"; RC=1; }
UMASK_LINE="$(grep -n -m1 -E '^umask 077$' diagnose_stage5_s5_19_p1.sh | cut -d: -f1)"
CREATE_LINE="$(grep -n -m1 -E '^[^#]*(mkdir |exec 2>>|2>> |> ")' diagnose_stage5_s5_19_p1.sh | cut -d: -f1)"
if [[ -n "${UMASK_LINE}" && -n "${CREATE_LINE}" && "${UMASK_LINE}" -lt "${CREATE_LINE}" ]]; then
  echo "umask 077 before the first file creation: ok"
else
  echo "umask 077 before the first file creation: FAILED"; RC=1
fi
echo "overall: exit=${RC}"
exit "${RC}"
