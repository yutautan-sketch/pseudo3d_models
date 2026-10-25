#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e: self-check of the verification comparators and the result
# bookkeeping (CPU, synthetic tensors only; no data, no checkpoint, no GPU).
# A precondition of V1. Exit 0 = every case passed.
#
#   bash checks/dummy/check_dummy_s5_19_selftest.sh; echo "exit=$?"
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

echo "Stage5 S5-19 verification comparator self-check"
echo "  python : ${PYTHON}"

CUDA_VISIBLE_DEVICES="" "${PYTHON}" "${SCRIPT_DIR}/checks/dummy/check_dummy_s5_19_selftest.py" "$@"
