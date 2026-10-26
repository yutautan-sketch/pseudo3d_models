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
# Order: GPU preflight record -> comparator self-check gate -> V1 gate -> one
# child process per verification ID (19 IDs, 122 cases) -> summary. A failed
# gate writes every V2 case as not_run. V-CAP-1 / V-CAP-2 run the maximum L
# (K = 2, 30 windows) for all nine presets and take the longest (on the order
# of an hour together); run with the GPU to itself.
#
# Output: a NEW directory ../.tmp/s5_19_verify/v2_runs/<UTC>/ with
# gpu_preflight.txt, selftest.jsonl, v1_gate.json, results.jsonl,
# invocations.jsonl and summary.json, made read-only; work files are removed.
#
#   CONFIRM_S5_19_V2=1 S5_19_V1_SUMMARY=../.tmp/s5_19_verify/v1_runs/<UTC>/summary.json \
#     bash checks/dummy/check_dummy_s5_19_v2.sh; echo "exit=$?"
#
# Exit 0 = every expected case written once and every required case passed;
#      4 = collected but not all passed; 2 = collection incomplete or setup error.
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
( set -o noclobber; : > "${RESULTS}"; : > "${INVOCATIONS}" ) || exit 2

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
  sha256sum "${RUN_DIR}/gpu_preflight.txt" "${RUN_DIR}/selftest.jsonl" "${RUN_DIR}/v1_gate.json" "${RESULTS}" \
    "${INVOCATIONS}" "${summary}" >&2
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

# 0. comparator self-check and the V1 gate
SELFTEST_RC=0
"${PYTHON}" checks/dummy/check_dummy_s5_19_selftest.py > "${RUN_DIR}/selftest.jsonl" || SELFTEST_RC=$?
echo "[v2] comparator self-check: exit=${SELFTEST_RC}" >&2
GATE_RC=0
"${PYTHON}" "${SCRIPT}" gate-v1 --summary "${V1_SUMMARY}" > "${RUN_DIR}/v1_gate.json" || GATE_RC=$?
echo "[v2] V1 gate: exit=${GATE_RC}" >&2
if [[ "${SELFTEST_RC}" != "0" ]]; then
  not_run_all comparator_selftest_failed
fi
if [[ "${GATE_RC}" != "0" ]]; then
  not_run_all v1_gate_failed
fi

# 1. one process per verification ID
for VID in ${IDS}; do
  run_child "${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" run --id "${VID}"
done
finish
