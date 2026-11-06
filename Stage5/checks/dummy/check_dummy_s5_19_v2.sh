#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-3: stage V2 of the S6-4 verification matrix (GPU, the real
# PointNeXt-S, synthetic point clouds and synthetic runs only; no private
# data, no real checkpoint, no real initial artifact).
#
# GPU use is a separate approval: refuses to start without CONFIRM_S5_19_V2=1.
# Needs the summary.json of a V1 run with every required case passed
# (S5_19_V1_SUMMARY); V0 -> V1 -> V2 (matrix 4).
#
# Order: GPU preflight record -> comparator and G-record self-checks -> V1 gate
# -> the 93 G targets (U0-R, U0-P, 9 FIX, R and P for the 41 G conditions; matrix
# 7.1a) -> one child process per verification ID (19 IDs, 122 cases; the six G
# types are fixed from the G records, without the GPU) -> summary, which checks
# the G records again. A failed gate starts no G target and writes every V2 case
# as not_run. V-CAP-1 / V-CAP-2 run the maximum L (K = 2, 30 windows) for all nine
# presets and take the longest (on the order of an hour together); run with the
# GPU to itself.
#
# Output: a NEW directory ../.tmp/s5_19_verify/v2_runs/<UTC>/ with
# gpu_preflight.txt, selftest.jsonl, g_selftest.jsonl, v1_gate.json,
# g_records.jsonl, g_invocations.jsonl, results.jsonl, invocations.jsonl and
# summary.json, made read-only; work files are removed.
#
#   CONFIRM_S5_19_V2=1 S5_19_V1_SUMMARY=../.tmp/s5_19_verify/v1_runs/<UTC>/summary.json \
#     bash checks/dummy/check_dummy_s5_19_v2.sh; echo "exit=$?"
#
# Exit 0 = every expected case written once, the G records consistent, every
#          required case passed (still not the acceptance: review_required);
#      4 = collected but not all passed; 2 = collection incomplete, G records
#          not consistent, or setup error.
# ------------------------------------------------------------

if [[ "${CONFIRM_S5_19_V2:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_V2=1 to run the V2 GPU verification." >&2
  exit 2
fi
V1_SUMMARY="${S5_19_V1_SUMMARY:-}"
if [[ -z "${V1_SUMMARY}" ]]; then
  echo "Refusing to start: set S5_19_V1_SUMMARY to the summary.json of a passed V1 run." >&2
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
if [[ ! -f "${V1_SUMMARY}" ]]; then
  echo "the V1 summary file does not exist" >&2
  exit 2
fi

# Same environment as train_stage5.sh (and R-3).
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
unset CUBLAS_WORKSPACE_CONFIG      # the settings the G targets read back (matrix 7.1a)

SCRIPT="checks/dummy/check_dummy_s5_19_v2.py"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export S5_19_VERIFY_RUN_ID="${RUN_ID}"
RUNS_ROOT="../.tmp/s5_19_verify/v2_runs"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUNS_ROOT}" || exit 2
if ! mkdir "${RUN_DIR}"; then
  echo "run directory already exists; refusing to reuse it" >&2
  exit 2
fi
export S5_19_VERIFY_WORK="${RUN_DIR}/work"
RESULTS="${RUN_DIR}/results.jsonl"
INVOCATIONS="${RUN_DIR}/invocations.jsonl"
G_RECORDS="${RUN_DIR}/g_records.jsonl"
G_INVOCATIONS="${RUN_DIR}/g_invocations.jsonl"
export S5_19_G_RECORDS="${G_RECORDS}" S5_19_G_INVOCATIONS="${G_INVOCATIONS}"
( set -o noclobber; : > "${RESULTS}"; : > "${INVOCATIONS}"; : > "${G_RECORDS}"; : > "${G_INVOCATIONS}" ) || exit 2

echo "Stage5 S5-19 V2 (GPU synthetic, real PointNeXt-S)" >&2
echo "  python : ${PYTHON}" >&2
echo "  run    : ${RUN_DIR}" >&2

# GPU state before the run (other processes change the memory outside the allocator; recorded, not judged here).
{ nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv 2>&1
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>&1; } > "${RUN_DIR}/gpu_preflight.txt" || true

run_child() {
  local label="$1" ids="$2"
  shift 2
  local before after rc=0 id json_ids=""
  before="$(wc -l < "${RESULTS}")"
  "${PYTHON}" "${SCRIPT}" "$@" >> "${RESULTS}" || rc=$?
  after="$(wc -l < "${RESULTS}")"
  for id in ${ids}; do
    json_ids+="\"${id}\","
  done
  printf '{"label": "%s", "expected_ids": [%s], "line_start": %d, "line_end": %d, "exit_code": %d}\n' \
    "${label}" "${json_ids%,}" "${before}" "${after}" "${rc}" >> "${INVOCATIONS}"
  echo "[v2] ${label}: exit=${rc}" >&2
  return 0
}

finish() {
  local rc=0
  local summary="${RUN_DIR}/summary.json"
  ( set -o noclobber
    "${PYTHON}" "${SCRIPT}" summarize --results "${RESULTS}" --invocations "${INVOCATIONS}" > "${summary}" ) || rc=$?
  rm -rf "${S5_19_VERIFY_WORK}"
  chmod a-w "${RUN_DIR}"/*.json "${RUN_DIR}"/*.jsonl "${RUN_DIR}/gpu_preflight.txt" 2>/dev/null || true
  echo "[v2] run directory: ${RUN_DIR}" >&2
  sha256sum "${RUN_DIR}/gpu_preflight.txt" "${RUN_DIR}/selftest.jsonl" "${RUN_DIR}/g_selftest.jsonl" \
    "${RUN_DIR}/v1_gate.json" "${G_RECORDS}" "${G_INVOCATIONS}" "${RESULTS}" "${INVOCATIONS}" "${summary}" >&2
  exit "${rc}"
}

not_run_all() {
  for VID in ${IDS}; do
    run_child "not_run_${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" not-run --id "${VID}" --reason "$1"
  done
  finish
}

if ! IDS="$("${PYTHON}" "${SCRIPT}" ids)"; then
  echo "cannot list the V2 verification IDs" >&2
  exit 2
fi

# 0. the self-checks and the V1 gate
SELFTEST_RC=0
"${PYTHON}" checks/dummy/check_dummy_s5_19_selftest.py > "${RUN_DIR}/selftest.jsonl" || SELFTEST_RC=$?
echo "[v2] comparator self-check: exit=${SELFTEST_RC}" >&2
G_SELFTEST_RC=0
CUDA_VISIBLE_DEVICES="" "${PYTHON}" checks/dummy/check_dummy_s5_19_v2_g_selftest.py > "${RUN_DIR}/g_selftest.jsonl" \
  || G_SELFTEST_RC=$?
echo "[v2] G-record self-check: exit=${G_SELFTEST_RC}" >&2
GATE_RC=0
"${PYTHON}" "${SCRIPT}" gate-v1 --summary "${V1_SUMMARY}" > "${RUN_DIR}/v1_gate.json" || GATE_RC=$?
echo "[v2] V1 gate: exit=${GATE_RC}" >&2
if [[ "${SELFTEST_RC}" != "0" ]]; then
  not_run_all comparator_selftest_failed
fi
if [[ "${G_SELFTEST_RC}" != "0" ]]; then
  not_run_all g_selftest_failed
fi
if [[ "${GATE_RC}" != "0" ]]; then
  not_run_all v1_gate_failed
fi

# 1. the G targets: one process and one line each, in the fixed order
if ! G_TARGETS="$("${PYTHON}" "${SCRIPT}" targets-g)"; then
  not_run_all g_targets_not_listed
fi
for TARGET in ${G_TARGETS}; do
  before="$(wc -l < "${G_RECORDS}")"
  rc=0
  "${PYTHON}" "${SCRIPT}" run-g --target "${TARGET}" >> "${G_RECORDS}" || rc=$?
  after="$(wc -l < "${G_RECORDS}")"
  printf '{"target": "%s", "line_start": %d, "line_end": %d, "exit_code": %d}\n' \
    "${TARGET}" "${before}" "${after}" "${rc}" >> "${G_INVOCATIONS}"
  echo "[v2] ${TARGET}: exit=${rc}" >&2
done

# 2. one process per verification ID
for VID in ${IDS}; do
  run_child "${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" run --id "${VID}"
done
finish
