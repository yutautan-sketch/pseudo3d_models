#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19: diagnosis of the 15 inconclusive V2 cases (report sections 53-56).
# DIAGNOSTIC ONLY: writes nothing into the V2 run, judges nothing, changes no
# criterion. GPU use needs its own approval: refuses to start without
# CONFIRM_S5_19_V2_DIAG=1. S5_19_V2_RUN_DIR names the V2 run whose inputs and
# states the diagnosis must reproduce (identity check per target).
#
# One process per target (15 V2 conditions + 3 supplementary D5 scales).
# Output: a NEW directory ../.tmp/s5_19_verify/v2_noise_diag/<UTC>/ with
# records.jsonl, invocations.jsonl and summary.json, made read-only.
#
#   CONFIRM_S5_19_V2_DIAG=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \
#     bash checks/dummy/check_dummy_s5_19_v2_noise_diag.sh; echo "exit=$?"
#
# Exit 0 = every target recorded once and consistent with its invocation (whatever the diagnosis
# says; validity is reported apart in summary.json); 2 otherwise.
# ------------------------------------------------------------

if [[ "${CONFIRM_S5_19_V2_DIAG:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_V2_DIAG=1 to run the V2 noise diagnosis on the GPU." >&2
  exit 2
fi
if [[ -z "${S5_19_V2_RUN_DIR:-}" ]]; then
  echo "Refusing to start: set S5_19_V2_RUN_DIR to the V2 run directory being diagnosed." >&2
  exit 2
fi

STAGE5_DIR="${STAGE5_DIR:-/mnt/data/3d_projects/models/Stage5}"
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"
if ! cd "${STAGE5_DIR}" 2>/dev/null; then
  echo "stage5_dir_unavailable" >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "python_unavailable" >&2
  exit 2
fi
if [[ ! -f "${S5_19_V2_RUN_DIR}/results.jsonl" ]]; then
  echo "the V2 run directory has no results.jsonl" >&2
  exit 2
fi
export S5_19_V2_RUN_DIR

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  CONDA_PREFIX="$(dirname "$(dirname "${PYTHON}")")"
fi
export CUDA_HOME="${CONDA_PREFIX}"
export TORCH_CUDA_ARCH_LIST="12.0"
if ! TORCH_LIB="$("${PYTHON}" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent / "lib")' 2>/dev/null)"; then
  echo "torch_unavailable" >&2
  exit 2
fi
export LD_LIBRARY_PATH="${TORCH_LIB}:${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib64:${LD_LIBRARY_PATH:-}"

SCRIPT="checks/dummy/check_dummy_s5_19_v2_noise_diag.py"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export S5_19_DIAG_RUN_ID="${RUN_ID}"
RUNS_ROOT="../.tmp/s5_19_verify/v2_noise_diag"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUNS_ROOT}" || exit 2
if ! mkdir "${RUN_DIR}"; then
  echo "run directory already exists; refusing to reuse it" >&2
  exit 2
fi
export S5_19_VERIFY_WORK="${RUN_DIR}/work"
RECORDS="${RUN_DIR}/records.jsonl"
INVOCATIONS="${RUN_DIR}/invocations.jsonl"
( set -o noclobber; : > "${RECORDS}"; : > "${INVOCATIONS}" ) || exit 2
echo "Stage5 S5-19 V2 noise diagnosis (record only)" >&2
echo "  run    : ${RUN_DIR}" >&2
echo "  V2 run : ${S5_19_V2_RUN_DIR}" >&2

if ! TARGETS="$("${PYTHON}" "${SCRIPT}" targets)"; then
  echo "cannot list the diagnosis targets" >&2
  exit 2
fi
for TARGET in ${TARGETS}; do
  before="$(wc -l < "${RECORDS}")"
  rc=0
  "${PYTHON}" "${SCRIPT}" run --target "${TARGET}" >> "${RECORDS}" || rc=$?
  after="$(wc -l < "${RECORDS}")"
  printf '{"target": "%s", "line_start": %d, "line_end": %d, "exit_code": %d}\n' \
    "${TARGET}" "${before}" "${after}" "${rc}" >> "${INVOCATIONS}"
  echo "[diag] ${TARGET}: exit=${rc}" >&2
done

SUMMARY_RC=0
( set -o noclobber
  "${PYTHON}" "${SCRIPT}" summarize --records "${RECORDS}" --invocations "${INVOCATIONS}" \
    > "${RUN_DIR}/summary.json" ) || SUMMARY_RC=$?
rm -rf "${S5_19_VERIFY_WORK}"
chmod a-w "${RECORDS}" "${INVOCATIONS}" "${RUN_DIR}/summary.json" 2>/dev/null || true
echo "[diag] run directory: ${RUN_DIR}" >&2
sha256sum "${RECORDS}" "${INVOCATIONS}" "${RUN_DIR}/summary.json" >&2
exit "${SUMMARY_RC}"
