#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-19-0 R-2: runtime record (no data read, no model build, no GPU kernel).
# Uses the same launch environment as train_stage5.sh (CUDA_HOME,
# TORCH_CUDA_ARCH_LIST, LD_LIBRARY_PATH). Prints one JSON on stdout; writes
# no files. Exit 0 = ok, 2 = error, 3 = needs_review. Share stdout only.
#
# Write to a NEW dedicated file (noclobber: refuses to overwrite an existing result).
# Never tee into ../.tmp/log.txt; keep each run's JSON as its own preserved original.
#   OUT=../.tmp/s5_19_0_codex_static_handoff_20261013/stage5_s5_19_0_r2_runtime_record_result_<UTC>.json
#   bash -o pipefail -C -c 'bash checks/real_h5/check_stage5_s5_19_runtime_record.sh > "$1"' _ "$OUT"; echo "exit=$?"; sha256sum "$OUT"
# ------------------------------------------------------------

STAGE5_DIR="${STAGE5_DIR:-/mnt/data/3d_projects/models/Stage5}"
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

if ! cd "${STAGE5_DIR}" 2>/dev/null; then
  echo '{"check": "s5_19_0_r2_runtime_record", "status": "error", "error_code": "stage5_dir_unavailable"}'
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo '{"check": "s5_19_0_r2_runtime_record", "status": "error", "error_code": "python_unavailable"}'
  exit 2
fi

# Same environment as train_stage5.sh.
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  CONDA_PREFIX="$(dirname "$(dirname "${PYTHON}")")"
fi
export CUDA_HOME="${CONDA_PREFIX}"
export TORCH_CUDA_ARCH_LIST="12.0"
if ! TORCH_LIB="$("${PYTHON}" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent / "lib")' 2>/dev/null)"; then
  echo '{"check": "s5_19_0_r2_runtime_record", "status": "error", "error_code": "torch_unavailable"}'
  exit 2
fi
export LD_LIBRARY_PATH="${TORCH_LIB}:${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib64:${LD_LIBRARY_PATH:-}"

"${PYTHON}" checks/real_h5/check_stage5_s5_19_runtime_record.py
