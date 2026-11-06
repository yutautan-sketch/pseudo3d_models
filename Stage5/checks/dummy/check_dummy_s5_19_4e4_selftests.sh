#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-4: the CPU self-checks of plan 8 (report 165.3). Synthetic data and
# FX-STUB only: no real H5, artifact, checkpoint, expectation file or private
# data, no GPU. Not part of the 43 IDs, and no evidence for V-INF-2's numbers or V3.
#
# Output: a NEW directory ../.tmp/s5_19_verify/cpu_4e4/<UTC>/ with sources.txt,
# input_check.jsonl, v3_selftest.jsonl and their stderr logs, made read-only.
#
#   bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh; echo "exit=$?"
#
# Exit 0 = both self-checks passed every case; 4 = a case did not pass or a
# self-check did not finish.
# ------------------------------------------------------------

STAGE5_DIR="/mnt/data/3d_projects/models/Stage5"
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"
if ! cd "${STAGE5_DIR}" 2>/dev/null; then
  echo "stage5_dir_unavailable" >&2
  exit 4
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "python_unavailable" >&2
  exit 4
fi

# Same library setup as V2 / V3; env -i so that a variable of this shell cannot change a case.
CONDA_DIR="${CONDA_PREFIX:-$(dirname "$(dirname "${PYTHON}")")}"
if ! TORCH_LIB="$("${PYTHON}" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent / "lib")' 2>/dev/null)"; then
  echo "torch_unavailable" >&2
  exit 4
fi
child_env=(CUDA_VISIBLE_DEVICES= "CONDA_PREFIX=${CONDA_DIR}"
  "LD_LIBRARY_PATH=${TORCH_LIB}:${CONDA_DIR}/lib:${CONDA_DIR}/lib64:${LD_LIBRARY_PATH:-}")
for name in PATH HOME USER LOGNAME LANG LC_ALL LC_CTYPE TERM TMPDIR; do
  if [[ -n "${!name+x}" ]]; then child_env+=("${name}=${!name}"); fi
done

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUNS_ROOT="../.tmp/s5_19_verify/cpu_4e4"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUNS_ROOT}" || exit 4
if ! mkdir "${RUN_DIR}"; then
  echo "run directory already exists; refusing to reuse it" >&2
  exit 4
fi

sha256sum train_stage5.sh train_stage5_s5_19.py train_stage5_s5_19.sh stage5/s519/input_check.py stage5/s519/errors.py \
  checks/real_h5/s5_19_real_common.py checks/real_h5/s5_19_real_pins.json \
  checks/real_h5/check_stage5_s5_19_inputs.py checks/real_h5/check_stage5_s5_19_inputs.sh \
  checks/real_h5/check_stage5_s5_19_v3.py checks/real_h5/check_stage5_s5_19_v3.sh \
  checks/dummy/check_dummy_s5_19_input_check.py checks/dummy/check_dummy_s5_19_v3_selftest.py \
  checks/dummy/check_dummy_s5_19_4e4_selftests.sh checks/dummy/s5_19_v1_fixtures.py \
  checks/dummy/s5_19_real_read_guard.py > "${RUN_DIR}/sources.txt"

status=0
for pair in "input_check:checks/dummy/check_dummy_s5_19_input_check.py" "v3_selftest:checks/dummy/check_dummy_s5_19_v3_selftest.py"; do
  label="${pair%%:*}"
  rc=0
  env -i "${child_env[@]}" "${PYTHON}" "${pair#*:}" > "${RUN_DIR}/${label}.jsonl" 2> "${RUN_DIR}/${label}.stderr.txt" || rc=$?
  echo "[4e4] ${label}: exit=${rc}"
  tail -n 1 "${RUN_DIR}/${label}.jsonl"
  if [[ "${rc}" != "0" ]]; then status=4; fi
done

chmod a-w "${RUN_DIR}"/* 2>/dev/null || true
echo "[4e4] run directory: ${RUN_DIR}"
sha256sum "${RUN_DIR}"/*
exit "${status}"
