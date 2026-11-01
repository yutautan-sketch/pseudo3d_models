#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 D plan, stage A (report sections 90-95): the W stage of the
# reference check under requested determinism. RECORD ONLY: writes nothing
# into the V2 run, the diagnosis, the design measurement or the reference-check
# runs, judges no V2 case, adopts no threshold. GPU use needs its own approval:
# refuses to start without CONFIRM_S5_19_V2_DETERMINISM=1.
#
# S5_19_DETERMINISM_VARIANT=D1 or D2 (one run each). D2 also needs
# S5_19_D1_RUN_DIR (the D1 run that routes the settings) and gets
# CUBLAS_WORKSPACE_CONFIG=:4096:8 here, before Python starts; D1 runs with it
# unset. S5_19_V2_RUN_DIR names the V2 run each setting must reproduce;
# S5_19_PREVIOUS_REFERENCE_RUN_DIR the reference-check run compared against.
#
# One process per target, U0 first, then S1 S2 S3 S8 S9 S6. Output: a NEW
# directory ../.tmp/s5_19_verify/v2_determinism_check/<UTC>_<variant>/ with
# records.jsonl, invocations.jsonl and summary.json, made read-only.
#
#   CONFIRM_S5_19_V2_DETERMINISM=1 S5_19_DETERMINISM_VARIANT=D1 \
#     S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \
#     S5_19_PREVIOUS_REFERENCE_RUN_DIR=../.tmp/s5_19_verify/v2_reference_check/20261027T010530Z \
#     bash checks/dummy/check_dummy_s5_19_v2_determinism_check.sh; echo "exit=$?"
#
# Exit 0 = every target recorded once and consistent with its invocation;
# 2 otherwise (the states, the D2 routing and the settings due for stage B are
# in summary.json).
# ------------------------------------------------------------

if [[ "${CONFIRM_S5_19_V2_DETERMINISM:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_V2_DETERMINISM=1 to run the stage A determinism check on the GPU." >&2
  exit 2
fi
VARIANT="${S5_19_DETERMINISM_VARIANT:-}"
if [[ "${VARIANT}" != "D1" && "${VARIANT}" != "D2" ]]; then
  echo "Refusing to start: set S5_19_DETERMINISM_VARIANT to D1 or D2." >&2
  exit 2
fi
if [[ -z "${S5_19_V2_RUN_DIR:-}" ]]; then
  echo "Refusing to start: set S5_19_V2_RUN_DIR to the V2 run directory whose fixtures are reproduced." >&2
  exit 2
fi
if [[ -z "${S5_19_PREVIOUS_REFERENCE_RUN_DIR:-}" ]]; then
  echo "Refusing to start: set S5_19_PREVIOUS_REFERENCE_RUN_DIR to the reference-check run compared against." >&2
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
if [[ ! -f "${S5_19_PREVIOUS_REFERENCE_RUN_DIR}/records.jsonl" ]]; then
  echo "the previous reference-check run directory has no records.jsonl" >&2
  exit 2
fi
if [[ "${VARIANT}" == "D2" ]]; then
  if [[ -z "${S5_19_D1_RUN_DIR:-}" || ! -f "${S5_19_D1_RUN_DIR}/records.jsonl" ]]; then
    echo "Refusing to start: D2 needs S5_19_D1_RUN_DIR with the records.jsonl of the D1 run." >&2
    exit 2
  fi
  export S5_19_D1_RUN_DIR
  export CUBLAS_WORKSPACE_CONFIG=":4096:8"
else
  unset S5_19_D1_RUN_DIR
  unset CUBLAS_WORKSPACE_CONFIG
fi
export S5_19_V2_RUN_DIR S5_19_PREVIOUS_REFERENCE_RUN_DIR S5_19_DETERMINISM_VARIANT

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

SCRIPT="checks/dummy/check_dummy_s5_19_v2_determinism_check.py"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_${VARIANT}"
export S5_19_DETERMINISM_RUN_ID="${RUN_ID}"
RUNS_ROOT="../.tmp/s5_19_verify/v2_determinism_check"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUNS_ROOT}" || exit 2
if ! mkdir "${RUN_DIR}"; then
  echo "run directory already exists; refusing to reuse it" >&2
  exit 2
fi
export S5_19_VERIFY_WORK="${RUN_DIR}/work"
RECORDS="${RUN_DIR}/records.jsonl"
INVOCATIONS="${RUN_DIR}/invocations.jsonl"
export S5_19_REFERENCE_RECORDS="${RECORDS}"
( set -o noclobber; : > "${RECORDS}"; : > "${INVOCATIONS}" ) || exit 2
echo "Stage5 S5-19 stage A determinism check (record only)" >&2
echo "  run     : ${RUN_DIR}" >&2
echo "  variant : ${VARIANT} (CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-<unset>})" >&2
echo "  V2 run  : ${S5_19_V2_RUN_DIR}" >&2
[[ "${VARIANT}" == "D2" ]] && echo "  D1 run  : ${S5_19_D1_RUN_DIR}" >&2

if ! TARGETS="$("${PYTHON}" "${SCRIPT}" targets)"; then
  echo "cannot list the determinism-check targets" >&2
  exit 2
fi
for TARGET in ${TARGETS}; do
  before="$(wc -l < "${RECORDS}")"
  rc=0
  "${PYTHON}" "${SCRIPT}" run --target "${TARGET}" >> "${RECORDS}" || rc=$?
  after="$(wc -l < "${RECORDS}")"
  printf '{"target": "%s", "line_start": %d, "line_end": %d, "exit_code": %d}\n' \
    "${TARGET}" "${before}" "${after}" "${rc}" >> "${INVOCATIONS}"
  echo "[determinism ${VARIANT}] ${TARGET}: exit=${rc}" >&2
done

SUMMARY_RC=0
( set -o noclobber
  "${PYTHON}" "${SCRIPT}" summarize --records "${RECORDS}" --invocations "${INVOCATIONS}" \
    > "${RUN_DIR}/summary.json" ) || SUMMARY_RC=$?
rm -rf "${S5_19_VERIFY_WORK}"
chmod a-w "${RECORDS}" "${INVOCATIONS}" "${RUN_DIR}/summary.json" 2>/dev/null || true
echo "[determinism ${VARIANT}] run directory: ${RUN_DIR}" >&2
sha256sum "${RECORDS}" "${INVOCATIONS}" "${RUN_DIR}/summary.json" >&2
exit "${SUMMARY_RC}"
