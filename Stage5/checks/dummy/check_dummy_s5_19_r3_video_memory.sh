#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19-0 R-3: video-level full-gradient GPU memory / time / checkpoint
# measurement on SYNTHETIC point clouds (plan v7:
# .tmp/s5_19_0_codex_static_handoff_20261013/stage5_s5_19_0_r3_gpu_measurement_plan.md).
#
# Manual GPU measurement (about 1-1.5 h with the GPU to itself). NOT part of the
# dummy test suite and refuses to start without CONFIRM_R3=1. Reads no H5,
# checkpoint or list. Every condition runs in its own Python process.
#
# Order: preflight -> K0 -> grad C0/P1/P2 -> [gate] G-neg -> [gate] 24 main
# conditions (MED, P90, L) -> summary. A failed gate writes not_run lines.
# G-neg keeps the id "neg:P2:AB" for compatibility, but its fixture checkpoints
# REGION B ONLY (plan 7.3); the A+B match itself is the normal G-ckpt line
# grad:P2:ckpt:AB. G-noise runs 3 times per arch and sets that arch's G-ckpt
# threshold T (plan v7 L-1); G-neg's correct control inherits P2's T from this
# run's results.jsonl and stops if it cannot be verified (report 30 J1).
#
# Output: a NEW directory .tmp/s5_19_0_codex_static_handoff_20261013/r3_runs/<UTC>/
# (refuses to reuse one; never .tmp/log.txt) with three read-only files:
#   results.jsonl      one JSON line per expected id (re-verifiable at any time)
#   invocations.jsonl  per child: expected ids, line range, exit code (report 22 G1)
#   summary.json       the final summary (kept OUT of results.jsonl, report 24.4)
# Share these three files and their printed SHA-256, not the terminal stderr.
#
#   CONFIRM_R3=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
#
# CPU-only self-test of the bookkeeping / stop / OOM-schema / non-finite paths (no GPU,
# no CONFIRM_R3, writes only to a temporary directory; report 22.4 / 24.5):
#
#   R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
#
# Exit 0 = ok (measurement completed as planned; NOT "every condition fits"),
#      3 = needs_review, 2 = error.
# ------------------------------------------------------------

SELFTEST="${R3_SELFTEST:-0}"
if [[ "${SELFTEST}" != "1" && "${CONFIRM_R3:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_R3=1 to run the R-3 GPU measurement." >&2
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

# Same environment as train_stage5.sh (and R-2).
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

SCRIPT="checks/dummy/check_dummy_s5_19_r3_video_memory.py"
if [[ "${SELFTEST}" == "1" ]]; then
  "${PYTHON}" "${SCRIPT}" selftest
  exit $?
fi
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export S5_19_R3_RUN_ID="${RUN_ID}"
RUNS_ROOT="../.tmp/s5_19_0_codex_static_handoff_20261013/r3_runs"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUNS_ROOT}" || exit 2
if ! mkdir "${RUN_DIR}"; then
  echo "run directory already exists; refusing to reuse it" >&2
  exit 2
fi
RESULTS="${RUN_DIR}/results.jsonl"
INVOCATIONS="${RUN_DIR}/invocations.jsonl"
( set -o noclobber; : > "${RESULTS}"; : > "${INVOCATIONS}" ) || exit 2

# run_child <label> "<expected ids, space separated>" <python args...>
# Appends the child's JSON lines to results.jsonl and one record to invocations.jsonl with the
# expected ids, the line range written and the exit code. Gates and the summary verify that the
# ids, the count and the exit code agree with the lines (report 22 G1); nothing is patched here.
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
  echo "[r3] ${label}: exit=${rc}" >&2
  return 0
}

gate() {  # gate <stage>; prints failed gate ids, returns 0 when passed
  "${PYTHON}" "${SCRIPT}" gate --stage "$1" --results "${RESULTS}" --invocations "${INVOCATIONS}"
}

MAIN_IDS=()
for c in MED P90 L; do
  for ak in "C0 none" "C0 full" "P1 none" "P1 A" "P1 AB" "P2 none" "P2 A" "P2 AB"; do
    set -- ${ak}
    MAIN_IDS+=("main:${c}:$1:$2")
  done
done
ALL_LATER_IDS=("k0"
  "grad:C0:parity" "grad:C0:noise" "grad:C0:ckpt:full" "grad:C0:sens"
  "grad:P1:parity" "grad:P1:noise" "grad:P1:ckpt:A" "grad:P1:ckpt:AB" "grad:P1:sens"
  "grad:P2:parity" "grad:P2:noise" "grad:P2:ckpt:A" "grad:P2:ckpt:AB" "grad:P2:sens"
  "neg:P2:AB" "${MAIN_IDS[@]}")

finish() {
  local rc=0
  local summary="${RUN_DIR}/summary.json"
  # The summary goes to its own file so results.jsonl can be re-verified unchanged.
  ( set -o noclobber
    "${PYTHON}" "${SCRIPT}" summarize --results "${RESULTS}" --invocations "${INVOCATIONS}" > "${summary}" ) || rc=$?
  chmod a-w "${RESULTS}" "${INVOCATIONS}" "${summary}" 2>/dev/null || true
  echo "[r3] run directory: ${RUN_DIR}" >&2
  sha256sum "${RESULTS}" "${INVOCATIONS}" "${summary}" >&2
  exit "${rc}"
}

# 1. preflight (git / environment / device)
run_child preflight "preflight" preflight
if ! failed="$(gate preflight)"; then
  run_child not_run_after_preflight "${ALL_LATER_IDS[*]}" not-run --ids "${ALL_LATER_IDS[@]}" \
    --reason gate_failed --failed-gates ${failed}
  finish
fi

# 2. K0 and 3. gradient checks
run_child k0 "k0" k0
run_child grad_C0 "grad:C0:parity grad:C0:noise grad:C0:ckpt:full grad:C0:sens" grad --arch C0
run_child grad_P1 "grad:P1:parity grad:P1:noise grad:P1:ckpt:A grad:P1:ckpt:AB grad:P1:sens" grad --arch P1
run_child grad_P2 "grad:P2:parity grad:P2:noise grad:P2:ckpt:A grad:P2:ckpt:AB grad:P2:sens" grad --arch P2

# G-neg only after the normal P2 A+B control matched
if failed="$(gate pre-neg)"; then
  run_child negative "neg:P2:AB" negative --negative-control --results "${RESULTS}"
else
  run_child not_run_negative "neg:P2:AB" not-run --ids "neg:P2:AB" --reason normal_control_not_passed --failed-gates ${failed}
fi

# 4. gate before the large measurement
if ! failed="$(gate pre-main)"; then
  run_child not_run_main "${MAIN_IDS[*]}" not-run --ids "${MAIN_IDS[@]}" --reason gate_failed --failed-gates ${failed}
  finish
fi

# 5. main matrix: MED -> P90 -> L
for c in MED P90 L; do
  for ak in "C0 none" "C0 full" "P1 none" "P1 A" "P1 AB" "P2 none" "P2 A" "P2 AB"; do
    set -- ${ak}
    run_child "main_${c}_$1_$2" "main:${c}:$1:$2" main --case "${c}" --arch "$1" --ckpt "$2"
  done
done

finish
