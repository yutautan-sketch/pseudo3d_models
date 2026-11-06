#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-5: the additional comparison / adoption checks A-CMP-1..12 (CPU,
# synthetic tables and one synthetic run only; no private data, no real
# checkpoint, no GPU). Apart from the 43 IDs: 12 IDs, 67 cases, its own summary.
#
# Order: comparator self-check (on failure every case is not_run) -> one child
# process per ID -> summary. In S19-6 this runs before V1 and the regression list.
#
# Output: a NEW directory ../.tmp/s5_19_verify/acmp_runs/<UTC>/ with selftest.jsonl,
# results.jsonl, invocations.jsonl and summary.json, made read-only; the work
# files are removed at the end.
#
#   bash checks/dummy/check_dummy_s5_19_acmp.sh; echo "exit=$?"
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

SCRIPT="checks/dummy/check_dummy_s5_19_acmp.py"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export S5_19_VERIFY_RUN_ID="${RUN_ID}"
RUNS_ROOT="../.tmp/s5_19_verify/acmp_runs"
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

echo "Stage5 S5-19 A-CMP (CPU synthetic)" >&2
echo "  python : ${PYTHON}" >&2
echo "  run    : ${RUN_DIR}" >&2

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
  echo "[acmp] ${label}: exit=${rc}" >&2
  return 0
}

finish() {
  local rc=0
  local summary="${RUN_DIR}/summary.json"
  ( set -o noclobber
    "${PYTHON}" "${SCRIPT}" summarize --results "${RESULTS}" --invocations "${INVOCATIONS}" > "${summary}" ) || rc=$?
  rm -rf "${S5_19_VERIFY_WORK}"
  chmod a-w "${RUN_DIR}/selftest.jsonl" "${RESULTS}" "${INVOCATIONS}" "${summary}" 2>/dev/null || true
  echo "[acmp] run directory: ${RUN_DIR}" >&2
  sha256sum "${RUN_DIR}/selftest.jsonl" "${RESULTS}" "${INVOCATIONS}" "${summary}" >&2
  exit "${rc}"
}

if ! IDS="$("${PYTHON}" "${SCRIPT}" ids)"; then
  echo "cannot list the A-CMP IDs" >&2
  exit 2
fi

# 0. comparator / bookkeeping self-check: A-CMP runs only after it passed
SELFTEST_RC=0
"${PYTHON}" checks/dummy/check_dummy_s5_19_selftest.py > "${RUN_DIR}/selftest.jsonl" || SELFTEST_RC=$?
echo "[acmp] comparator self-check: exit=${SELFTEST_RC}" >&2
if [[ "${SELFTEST_RC}" != "0" ]]; then
  for VID in ${IDS}; do
    run_child "not_run_${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" \
      not-run --id "${VID}" --reason comparator_selftest_failed
  done
  finish
fi

# 1. one process per ID
for VID in ${IDS}; do
  run_child "${VID}" "$("${PYTHON}" "${SCRIPT}" list-ids --id "${VID}")" run --id "${VID}"
done
finish
