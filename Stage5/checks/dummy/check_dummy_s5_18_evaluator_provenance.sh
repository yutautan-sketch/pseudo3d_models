#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18 S18-1: evaluate_stage5.py --evaluation_profile s5_18 -- role
# allow-lists, the Step 0 sanity3, checkpoint tied to run_provenance.json,
# generation-time coverage and evaluation_provenance.json, refusals before
# evaluation, sealed video refusal, legacy profile unchanged. Synthetic
# contract and H5s, a tiny mlp_baseline checkpoint on CPU (torch, no CUDA).
#
#   bash checks/dummy/check_dummy_s5_18_evaluator_provenance.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-18 evaluator provenance synthetic test"
echo "  python : ${PYTHON}"

"${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_18_evaluator_provenance.py" "$@"

echo "Done."
