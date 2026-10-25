#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-2: stage V1 of the S6-4 verification matrix (CPU, synthetic
# videos / artifacts / runs only; no private data, no real checkpoint, no GPU).
#
# Order: comparator self-check (a precondition of V1; on failure every V1
# case is written as not_run) -> one child process per verification ID (30
# IDs, 229 cases) -> summary. Each child appends its result lines to results.jsonl
# and one record (expected case ids, line range, exit code) to
# invocations.jsonl; the summary checks both and reports COLLECTION apart from
# PASS (fail / error / inconclusive / needs_review / not_run are never pass).
#
# Output: a NEW directory ../.tmp/s5_19_verify/v1_runs/<UTC>/ (refuses to
# reuse one) with selftest.jsonl, results.jsonl, invocations.jsonl and
# summary.json, made read-only; the synthetic work files are removed at the
# end. Share these four files and their printed SHA-256.
#
#   bash checks/dummy/check_dummy_s5_19_v1.sh; echo "exit=$?"
#
# Exit 0 = every expected case written once and every required case passed;
#      4 = collected but not all passed; 2 = collection incomplete or setup error.
# ------------------------------------------------------------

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
export CUDA_VISIBLE_DEVICES=""

SCRIPT="checks/dummy/check_dummy_s5_19_v1.py"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export S5_19_VERIFY_RUN_ID="${RUN_ID}"
RUNS_ROOT="../.tmp/s5_19_verify/v1_runs"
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

echo "Stage5 S5-19 V1 (CPU synthetic)" >&2
echo "  python : ${PYTHON}" >&2
echo "  run    : ${RUN_DIR}" >&2

# run_child <label> "<expected ids, space separated>" <python args...>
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
  echo "[v1] ${label}: exit=${rc}" >&2
  return 0
}

finish() {
  local rc=0
  local summary="${RUN_DIR}/summary.json"
  ( set -o noclobber
    "${PYTHON}" "${SCRIPT}" summarize --results "${RESULTS}" --invocations "${INVOCATIONS}" > "${summary}" ) || rc=$?
  rm -rf "${S5_19_VERIFY_WORK}"
  chmod a-w "${RUN_DIR}/selftest.jsonl" "${RESULTS}" "${INVOCATIONS}" "${summary}" 2>/dev/null || true
  echo "[v1] run directory: ${RUN_DIR}" >&2
  sha256sum "${RUN_DIR}/selftest.jsonl" "${RESULTS}" "${INVOCATIONS}" "${summary}" >&2
  exit "${rc}"
}

if ! IDS="$("${PYTHON}" "${SCRIPT}" ids)"; then
  echo "cannot list the V1 verification IDs" >&2
  exit 2
fi

# 0. comparator / bookkeeping self-check (matrix 7.1): V1 runs only after it passed
SELFTEST_RC=0
"${PYTHON}" checks/dummy/check_dummy_s5_19_selftest.py > "${RUN_DIR}/selftest.jsonl" || SELFTEST_RC=$?
echo "[v1] comparator self-check: exit=${SELFTEST_RC}" >&2
if [[ "${SELFTEST_RC}" != "0" ]]; then
  for VID in ${IDS}; do
    run_child "not_run_${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" \
      not-run --id "${VID}" --reason comparator_selftest_failed
  done
  finish
fi

# 1. one process per verification ID
for VID in ${IDS}; do
  run_child "${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" run --id "${VID}"
done
finish
