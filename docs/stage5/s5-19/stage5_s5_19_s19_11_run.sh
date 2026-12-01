#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-11 (report 363): the aggregation of the 27 runs (Policy 6.2-6.6, the required reports of management
# document "S19-11"). CPU only, no training, no re-inference, no internal_test. Run once, after the approval.
#
#   s19_11
#
# The steps (each in order; the first that does not pass stops the rest):
#   gate        HEAD unchanged, clean, Stage5 = R_B (rb_source_gate: rb_tree, rb_candidates, rb_acmp_accepted)
#   view        the 27 runs from the EXPLICIT run correspondence (stage5_s5_19_s19_11.py view_plan: seed 42 of the
#               accepted phase-2 session, seeds 100 / 200 of the accepted run maps by hash; memo plan 4.3), as links
#               in a NEW private directory -- no directory is listed to find a run
#   geometry    evaluate_stage5_geometry.py diagnose-s519 (the existing S5-17 P0 region diagnosis, from the
#               predictions the trainer kept) for every fixed epoch 5 / 10 / 20 of every run and for every aux best
#               that is not a fixed epoch (Policy 6.2); GT root, suffix and coordinate mode as S5-18 fixed them
#   comparison  compare_stage5_s5_19_runs.py (Policy 6.3-6.6, verified by A-CMP), its private result, the verified
#               run record and the shared aggregate JSON
#   window      checks/real_h5/summarize_stage5_s5_19_window_disagreement.py (the required window-disagreement
#               report), reading only what the comparison verified, by the SHA-256 the comparison printed
#   tables      stage5_s5_19_s19_11.py tables: degradation onset and aux best per condition and seed (D-05, D-06, J-12)
#   gate        again at the end
#
# Shared: a NEW session directory ../.tmp/s5_19_s19_11/<UTC>/ (aggregates only; read-only and hashed on every exit).
# Private: the run links, the geometry records, the comparison's private result and every child's output under
# PRIVATE_BASE/s5_19_s19_11/<session name>/. Report 363.3: no video, image, decodable data, weights, video
# identity, file name or path in anything shared. The finalization (protection, hashes) failing makes the exit
# non-zero (as the formal launcher, report 357.2 FORMAL-R2). Once the private directory exists, the script's own
# error output (mkdir, ln, redirections: OS messages name private paths) goes to its private error file only
# (report 365.2 AGG-R1); the shared output carries fixed reasons and shared run names only. STEP_LIMIT_SECONDS is
# the limit of ONE step (one diagnosis, the comparison, the window report or the tables), not of the whole run.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_11_run.sh s19_11 > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# The constants below are fixed; nothing (environment, option) replaces them. The synthetic check of this script
# (stage5_s5_19_s19_11_run_test.sh) runs a COPY in which only named lines differ.
#
# Exit 0 = every step and both gates passed (not the acceptance); 1 = stopped ("STOP: ..."); 2 = arguments refused.
# ------------------------------------------------------------
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "${SELF}")"
LIB="${HERE}/stage5_s5_19_s19_8_lib.sh"
STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
PRIVATE_BASE="/mnt/data/3d_projects/stage5_private_work"
STEP_LIMIT_SECONDS=7200    # one diagnosis, the comparison, the window report or the tables
GRACE_SECONDS=60
SPLIT_DIR="/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime"
SPLIT_MANIFEST_PIN="s5_16_bprime"
TRAIN_LIST="${SPLIT_DIR}/train_core_144.txt"
VAL_LIST="${SPLIT_DIR}/validation_18.txt"
SANITY_LIST="/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt"
INTERMEDIATE_ROOT="/mnt/data/3d_projects/pseudo3d_dataset/pseudo3d_outputs/260711"   # as S5-18 (report 363: inherited)
INTERMEDIATE_SUFFIX="_ts448_oym96_corr.h5"
COORDINATE_MODE="pixel"    # as S5-18; mm stops until its source is fixed
HELPER="../docs/stage5/s5-19/stage5_s5_19_s19_11.py"
RB_LIB="docs/stage5/s5-19/stage5_s5_19_rb_lib.sh"   # relative to the repository root
PHASE2_SESSION="../.tmp/s5_19_s19_9/20261110T224836Z_phase2"
FORMAL_SESSIONS="../.tmp/s5_19_formal"

MODE="${1:-}"
if [[ "${MODE}" != "s19_11" || "$#" != "1" ]]; then echo "Refusing to start: s19_11 (no other argument)"; exit 2; fi

SESSION=""
PRIV=""
RUN_HEAD=""
# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
git_() { git --no-optional-locks "$@"; }

finish() {
  local rc=$? failed=()
  trap - EXIT INT TERM HUP
  if [[ -n "${S7_PID}" ]]; then echo "stopping the step group ${S7_PID}: left $(s7_stop "${S7_PID}" "${GRACE_SECONDS}")"; fi
  if [[ -n "${PRIV}" && -d "${PRIV}" ]]; then
    chmod -R a-w "${PRIV}/logs" "${PRIV}/geometry" "${PRIV}/compare" "${PRIV}/window" "${PRIV}/outer_stderr_DO_NOT_SHARE.txt" \
      2>/dev/null || failed+=("private_read_only")
  fi
  if [[ -n "${SESSION}" && -d "${SESSION}" ]]; then
    chmod -R a-w "${SESSION}" || failed+=("session_read_only")
    echo "== session files ($(date -u +%Y-%m-%dT%H:%M:%SZ), exit ${rc})"
    find "${SESSION}" -type f | sort | xargs -r sha256sum || failed+=("session_hashed")
  fi
  if (( ${#failed[@]} > 0 )); then
    echo "STOP: finalization failed: ${failed[*]}; the exit before it was ${rc}"
    (( rc == 0 )) && rc=1
  else
    echo "finalization: ok (exit ${rc})"
  fi
  exit "${rc}"
}
on_signal() { echo "STOP: interrupted by ${1}"; S7_INTERRUPTED=1; [[ "${S8_IN_WAIT}" == "1" ]] || exit 1; }
trap finish EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

cd "${STAGE5_DIR_FIXED}" || fail "stage5_dir_unavailable"
[[ -x "${P}" ]] || fail "python_unavailable"
for tool in setsid ps awk comm ln readlink; do command -v "${tool}" > /dev/null || fail "${tool}_unavailable"; done

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SESSION="../.tmp/s5_19_s19_11/${STAMP}"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }
mkdir -p -m 700 "${PRIVATE_BASE}/s5_19_s19_11" 2>/dev/null || fail "cannot create the private root"
PRIV="${PRIVATE_BASE}/s5_19_s19_11/${STAMP}"
mkdir -m 700 "${PRIV}" 2>/dev/null || { PRIV=""; fail "cannot create the private directory, or it exists"; }
# report 365.2 AGG-R1: from here on, every error output of this script (an OS message names private paths) goes to a
# private file only; the shared output gets fixed reasons. If that file cannot be opened, nothing is shown either.
exec 2>/dev/null
exec 2>> "${PRIV}/outer_stderr_DO_NOT_SHARE.txt"
[[ -f "${PRIV}/outer_stderr_DO_NOT_SHARE.txt" ]] || fail "cannot open the private error file"
mkdir -m 700 "${PRIV}/runs" "${PRIV}/geometry" "${PRIV}/compare" "${PRIV}/window" "${PRIV}/logs" "${PRIV}/targets" \
  || fail "cannot create the private subdirectories"
mkdir "${SESSION}/geometry" || fail "cannot create the shared geometry directory"

echo "== S5-19 S19-11 session ${SESSION}"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ); limit ${STEP_LIMIT_SECONDS} s per step, then TERM and KILL after ${GRACE_SECONDS} s"
sha256sum "${SELF}" "${LIB}" "${HELPER}" "../${RB_LIB}" evaluate_stage5_geometry.py compare_stage5_s5_19_runs.py \
  stage5/s519/comparison.py checks/real_h5/summarize_stage5_s5_19_window_disagreement.py \
  || fail "cannot hash the tools"
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "run revision (HEAD) ${RUN_HEAD}; GT ${INTERMEDIATE_ROOT##*/}/*${INTERMEDIATE_SUFFIX}; coordinate mode ${COORDINATE_MODE}"
s7_child_env "${P}" "${STAGE5_DIR_FIXED}" > "${SESSION}/child_env_refused.txt" || { cat "${SESSION}/child_env_refused.txt"; fail "child environment"; }
env -i "${S7_ENV[@]}" env | cut -d= -f1 | sort > "${SESSION}/child_env_names.txt" || fail "child environment record"

gate() {
  local tag="$1" d="${SESSION}/gate_$1" head
  mkdir -p "${d}/rb" || fail "gate ${tag}: cannot create ${d}"
  echo "== gate ${tag}: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  head="$(git_ rev-parse HEAD)" || fail "gate ${tag}: rev-parse HEAD"
  [[ "${head}" == "${RUN_HEAD}" ]] || fail "gate ${tag}: HEAD changed"
  git_ status --porcelain --untracked-files=all > "${d}/status.txt" || fail "gate ${tag}: git status"
  if [[ -s "${d}/status.txt" ]]; then cat "${d}/status.txt"; fail "gate ${tag}: not clean"; fi
  (cd .. && PY="${P}" bash -uo pipefail -c 'source "$1" && rb_source_gate "$2"' _ "${RB_LIB}" "${d#../}/rb") \
    || fail "gate ${tag}: Stage5 is not the accepted R_B"
  echo "gate ${tag}: HEAD ${head}, clean, Stage5 = R_B"
}

step() {  # name, private log, command...: in its own process group under the limit; 0 only for exit 0
  local name="$1" log="$2" t0
  shift 2
  t0="$(date +%s)"
  s8_stage "${name}" "${log}" "${STEP_LIMIT_SECONDS}" "${GRACE_SECONDS}" step_ok env -i "${S7_ENV[@]}" "$@" \
    > "${PRIV}/logs/stage_${name}.txt" 2>&1
  local rc=$?
  echo "${name}: exit=${S7_RC:-?} seconds=$(( $(date +%s) - t0 ))${S8_WHY:+ (${S8_WHY})}"
  return "${rc}"
}
step_ok() { return 0; }
COMMON=(--split_manifest "${SPLIT_MANIFEST_PIN}" --train_core_list "${TRAIN_LIST}" --validation_list "${VAL_LIST}"
        --train_sanity_list "${SANITY_LIST}")

gate start

# ---- view: the 27 runs from the explicit correspondence -----------------------------------------------------------
"${P}" -I "${HELPER}" view_plan --sessions-root "${FORMAL_SESSIONS}" --phase2-session "${PHASE2_SESSION}" \
  > "${SESSION}/view_plan.tsv" || fail "the run correspondence (view_plan)"
[[ "$(wc -l < "${SESSION}/view_plan.tsv")" == "27" ]] || fail "the run correspondence does not name 27 runs"
while IFS=$'\t' read -r name root _seed _preset; do
  [[ -d "${PRIVATE_BASE}/${root}/${name}" ]] || fail "a run of the correspondence is not there: ${name}"
  ln -s "${PRIVATE_BASE}/${root}/${name}" "${PRIV}/runs/${name}" || fail "cannot link ${name}"
done < "${SESSION}/view_plan.tsv"
echo "view: 27 runs linked from the run correspondence"

# ---- geometry: every fixed epoch and every aux best that is not a fixed epoch -------------------------------------
n=0
while IFS=$'\t' read -r name _root seed preset; do
  "${P}" -I "${HELPER}" targets --run-dir "${PRIV}/runs/${name}" --preset "${preset}" --seed "${seed}" \
    > "${PRIV}/targets/${name}.tsv" 2>> "${PRIV}/logs/targets_stderr.txt" || fail "the targets of ${name}"
  while IFS=$'\t' read -r label epoch checkpoint relative kind; do
    n=$((n + 1))
    step "geometry_${label}" "${PRIV}/logs/geometry_${label}.log" "${P}" evaluate_stage5_geometry.py diagnose-s519 \
      "${COMMON[@]}" --intermediate_root "${INTERMEDIATE_ROOT}" --intermediate_suffix "${INTERMEDIATE_SUFFIX}" \
      --evaluation_dir "${PRIV}/runs/${name}/${relative}" --checkpoint_label "${label}" --expected_epoch "${epoch}" \
      --expected_checkpoint_sha256 "${checkpoint}" --coordinate_mode "${COORDINATE_MODE}" \
      --private_out_dir "${PRIV}/geometry" --shared_json "${SESSION}/geometry/${label}.json" \
      || fail "geometry ${label} (${kind}): see the private log"
  done < "${PRIV}/targets/${name}.tsv"
done < "${SESSION}/view_plan.tsv"
echo "geometry: ${n} diagnoses"

# ---- comparison ----------------------------------------------------------------------------------------------------
step comparison "${PRIV}/logs/comparison.log" "${P}" compare_stage5_s5_19_runs.py "${COMMON[@]}" \
  --run_root "${PRIV}/runs" --geometry_private_dir "${PRIV}/geometry" --private_out_dir "${PRIV}/compare" \
  --shared_json "${SESSION}/comparison.json" || fail "comparison: see the private log"
VSHA="$(sed -n 's/^verified_runs_sha256 \([0-9a-f]\{64\}\)$/\1/p' "${PRIV}/logs/comparison.log" | tail -n 1)"
[[ -n "${VSHA}" ]] || fail "comparison: no verified_runs_sha256 printed"
grep -E '^(comparison: final |verified_runs_sha256 )' "${PRIV}/logs/comparison.log" > "${SESSION}/comparison_stdout.txt"
cat "${SESSION}/comparison_stdout.txt"

# ---- window disagreement (required report) -------------------------------------------------------------------------
step window "${PRIV}/logs/window.log" "${P}" checks/real_h5/summarize_stage5_s5_19_window_disagreement.py \
  --run_root "${PRIV}/runs" --verified_runs "${PRIV}/compare/s5_19_verified_runs_DO_NOT_SHARE.json" \
  --verified_runs_sha256 "${VSHA}" --shared_dir "${SESSION}/window_disagreement" --private_dir "${PRIV}/window/rows" \
  || fail "window disagreement: see the private log (exit 4 = tabulated with something missing)"

# ---- tables: degradation onset and aux best ------------------------------------------------------------------------
step tables "${PRIV}/logs/tables.log" "${P}" -I "${HELPER}" tables \
  --comparison "${PRIV}/compare/s5_19_comparison_DO_NOT_SHARE.json" --out "${SESSION}/tables.json" \
  || fail "tables: see the private log"

gate end
echo "== S5-19 S19-11: every step and both gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
