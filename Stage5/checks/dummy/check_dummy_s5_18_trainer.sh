#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-2: CE-only parity with the frozen pre-S5-18 trainer (legacy and
# s5_18 profiles), lambda = 0 composite parity, composite gradient = group
# objective gradient, N_pre/N_obs tolerance and stop before the step, stop
# conditions, history keys and nulls, profile rules and config Dice keys, and
# an end-to-end CLI run of both arms on synthetic H5s (run_provenance.json,
# checkpoint hashes, no best.pt, role refusal). torch on CPU, tiny
# mlp_baseline. No real data, no CUDA.
#
#   bash checks/dummy/check_dummy_s5_18_trainer.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 trainer synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_trainer.py" "$@"

echo "Done."
