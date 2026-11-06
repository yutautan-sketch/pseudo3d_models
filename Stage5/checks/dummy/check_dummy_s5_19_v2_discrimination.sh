#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-3: discrimination check of the candidate G comparison rules
# (version 9 draft, report sections 118-126). RECORD ONLY: changes no
# verification spec, no shared comparator, no V2 case or verdict; adopts no
# rule or threshold. GPU use needs its own approval: refuses to start without
# CONFIRM_S5_19_V2_DISCRIMINATION=1. The self test of the candidate functions
# (CPU) runs first; any failure stops before the first GPU process.
#
# 93 processes, in this order: U0-R (D1), U0-P (nothing requested), the 9
# V-SR-2 fixtures, then R:<case> and P:<case> for the 41 conditions. Each
# process applies / checks its own setting and reads it back;
# CUBLAS_WORKSPACE_CONFIG stays unset. Output: a NEW directory
# ../.tmp/s5_19_verify/v2_discrimination/<UTC>/ with selftest.json,
# records.jsonl, invocations.jsonl and summary.json, made read-only.
#
#   CONFIRM_S5_19_V2_DISCRIMINATION=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \
#     bash checks/dummy/check_dummy_s5_19_v2_discrimination.sh; echo "exit=$?"
#
# S5_19_DISCRIMINATION_SCOPE selects what is run: unset or full = the above;
# grad2 = the limited revalidation of V-GRAD-2 (18 processes: U0-R, U0-P,
# R:<case> and P:<case> for its 8 conditions; no fixtures), written to
# ../.tmp/s5_19_verify/v2_discrimination_grad2/<UTC>/. Anything else, including
# an empty value, is refused here, before anything else is done. A grad2 summary
# has the judgement table of the plan (S19-4e-3 limited revalidation plan 5.1).
#
# Exit 0 = every target recorded once and consistent with its invocation;
# 2 otherwise (per-condition states and per-type discrimination are in
# summary.json); 2 also when the self test fails (no GPU process started).
# ------------------------------------------------------------

SCOPE="${S5_19_DISCRIMINATION_SCOPE-full}"
case "${SCOPE}" in
  full) RUNS_ROOT="../.tmp/s5_19_verify/v2_discrimination" ;;
  grad2) RUNS_ROOT="../.tmp/s5_19_verify/v2_discrimination_grad2" ;;
  *)
    echo "Refusing to start: S5_19_DISCRIMINATION_SCOPE must be full or grad2." >&2
    exit 2
    ;;
esac
export S5_19_DISCRIMINATION_SCOPE="${SCOPE}"

if [[ "${CONFIRM_S5_19_V2_DISCRIMINATION:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_V2_DISCRIMINATION=1 to run the discrimination check on the GPU." >&2
  exit 2
fi
if [[ -z "${S5_19_V2_RUN_DIR:-}" ]]; then
  echo "Refusing to start: set S5_19_V2_RUN_DIR to the V2 run directory whose fixtures are reproduced." >&2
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
unset CUBLAS_WORKSPACE_CONFIG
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

SCRIPT="checks/dummy/check_dummy_s5_19_v2_discrimination.py"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export S5_19_DISCRIMINATION_RUN_ID="${RUN_ID}"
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
echo "Stage5 S5-19 discrimination check of the candidate G rules (record only)" >&2
echo "  scope  : ${SCOPE}" >&2
echo "  run    : ${RUN_DIR}" >&2
echo "  V2 run : ${S5_19_V2_RUN_DIR}" >&2

if ! ( set -o noclobber; "${PYTHON}" "${SCRIPT}" selftest > "${RUN_DIR}/selftest.json" ); then
  echo "the self test of the candidate functions failed; no GPU process was started" >&2
  chmod a-w "${RUN_DIR}/selftest.json" 2>/dev/null || true
  exit 2
fi
echo "[discrimination] self test passed" >&2
if ! TARGETS="$("${PYTHON}" "${SCRIPT}" targets)"; then
  echo "cannot list the discrimination targets" >&2
  exit 2
fi
for TARGET in ${TARGETS}; do
  before="$(wc -l < "${RECORDS}")"
  rc=0
  "${PYTHON}" "${SCRIPT}" run --target "${TARGET}" >> "${RECORDS}" || rc=$?
  after="$(wc -l < "${RECORDS}")"
  printf '{"target": "%s", "line_start": %d, "line_end": %d, "exit_code": %d}\n' \
    "${TARGET}" "${before}" "${after}" "${rc}" >> "${INVOCATIONS}"
  echo "[discrimination] ${TARGET}: exit=${rc}" >&2
done

SUMMARY_RC=0
( set -o noclobber
  "${PYTHON}" "${SCRIPT}" summarize --records "${RECORDS}" --invocations "${INVOCATIONS}" \
    > "${RUN_DIR}/summary.json" ) || SUMMARY_RC=$?
rm -rf "${S5_19_VERIFY_WORK}"
chmod a-w "${RUN_DIR}/selftest.json" "${RECORDS}" "${INVOCATIONS}" "${RUN_DIR}/summary.json" 2>/dev/null || true
echo "[discrimination] run directory: ${RUN_DIR}" >&2
sha256sum "${RUN_DIR}/selftest.json" "${RECORDS}" "${INVOCATIONS}" "${RUN_DIR}/summary.json" >&2
exit "${SUMMARY_RC}"
