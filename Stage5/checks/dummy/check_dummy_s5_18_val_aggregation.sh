#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-3: the in-training validation mean aggregation (T plan) equals
# evaluate_stage5.predict_h5 point by point (probabilities, votes, labels) and
# its metrics equal the threshold-free functions; refusals; the TP0 stop and
# auxiliary-best rules. torch on CPU, synthetic H5s. No real data, no CUDA.
#
#   bash checks/dummy/check_dummy_s5_18_val_aggregation.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 validation aggregation synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_val_aggregation.py" "$@"

echo "Done."
