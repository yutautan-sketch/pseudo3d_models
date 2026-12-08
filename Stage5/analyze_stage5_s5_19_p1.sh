#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19.1 S19.1-1 / S19.1-2: C0 vs C1-1 from the predictions the S5-19 trainer kept (CPU only; no training, no
# GPU, no re-inference, no image). Policy: docs/stage5/s5-19.1/stage5_s5_19_1_investigation_policy.md (v3).
#
# APPROVAL: real-machine private processing starts only after the management has checked the implementation and
# the synthetic checks (Policy 10). Do not run a MODE before that.
#
#   MODE=check-inputs|decompose|distances  RUN_ROOT_M1=... RUN_ROOT_MEMO=... GEOMETRY_PRIVATE_DIR=... \
#     bash analyze_stage5_s5_19_p1.sh
#   MODE=sample DECOMPOSE_SESSION=<the decompose session name> DECOMPOSE_RECORD_SHA256=<printed by decompose> \
#     [SUPERSEDES_SESSION=<earlier sample session> SUPERSEDES_SAMPLE_RECORD_SHA256=<its sample_record_sha256>] \
#     bash analyze_stage5_s5_19_p1.sh
#   (report 13.2: a plan made under an earlier assignment rule is replaced only before any viewing, with the same
#    selected pairs; the earlier record stays in its own session directory)
#
#   Visual review (viewer spec v2; report 19). Only after the management has checked the viewer implementation:
#   MODE=prepare-view RUN_ROOT_M1=... RUN_ROOT_MEMO=... GEOMETRY_PRIVATE_DIR=... SAMPLE_SESSION=<the new sample
#     session> SAMPLE_RECORD_SHA256=<its sample_record_sha256> bash analyze_stage5_s5_19_p1.sh
#       -> <session>/view/ (the only directory that moves to the viewing machine) and the private prepare record
#   MODE=findings PREPARE_SESSION=... VIEW_MANIFEST_SHA256=... SAMPLE_SESSION=... SAMPLE_RECORD_SHA256=... \
#     FINDINGS_LOG=<the returned log, a file under PRIVATE_WORK> FINDINGS_LOG_SHA256=<hash taken on the Mac> bash ...
#   MODE=unblind FINDINGS_SESSION=... FINDINGS_CSV_SHA256=... FINDINGS_META_SHA256=... FINDINGS_LOG_SHA256=... \
#     PREPARE_SESSION=... VIEW_MANIFEST_SHA256=... SAMPLE_SESSION=... SAMPLE_RECORD_SHA256=... bash ...
#       (the three findings hashes are the ones recorded in the report when the findings were fixed)
#
#   RUN_ROOT_M1           the directory holding s519_C0_seed42 and s519_C1-1_seed42 (private; named by the user)
#   RUN_ROOT_MEMO         the directory holding the seed-100 / 200 runs (private; named by the user)
#   GEOMETRY_PRIVATE_DIR  the S19-11 diagnose-s519 private directory (private; named by the user)
#
# Private: PRIVATE_WORK/<UTC>_<mode>/ (0700; records 0600; never reused) with the record, the alias map, the
# child's stderr and any traceback. umask 077 is set before the first file is made (report 9.3 S191-R6), so the
# stderr files and the traceback are 0600 from creation, while running and after an abnormal end, not only after
# a successful chmod. The shared directory is made with umask 022 (a normal repository directory); the shared JSON
# is created 0600 under umask 077 and set to 0444 (read-only, readable for git) once written.
# Shared: ../research/stage5/s5-19.1/shared/<UTC>_<mode>.json (aggregates only; privacy and schema checked before
# it is written). The private paths above are never printed. stdout: counts, hashes and exit codes.
# Time (report 9.4): wall_seconds is elapsed time; cpu_children is the user / sys CPU of the launcher's child
# processes from the bash `times` builtin (the analysis plus small helpers such as git and sha256sum). The 2 h of
# real-machine CPU (Policy 10) is booked as the wall_seconds sum of all sessions, retries included (the stricter
# of the two for a single-threaded run); cpu_children is recorded beside it. LIMIT_SECONDS bounds one command
# only (TERM, then KILL after GRACE_SECONDS); check the remaining budget before each command.
#
# Exit: the child's exit (0 done; 2 stopped by a check; 3 unexpected; 4 sample with a shortfall; 124 / 137
# time limit); 1 refused before the child started.
# ------------------------------------------------------------
set -uo pipefail
umask 077

STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
PYTHON="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
PRIVATE_WORK="/mnt/data/3d_projects/stage5_private_work/s5_19_p1"
SPLIT_DIR="/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime"
SPLIT_MANIFEST_PIN="s5_16_bprime"
TRAIN_LIST="${SPLIT_DIR}/train_core_144.txt"
VAL_LIST="${SPLIT_DIR}/validation_18.txt"
SANITY_LIST="/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt"
INTERMEDIATE_ROOT="/mnt/data/3d_projects/pseudo3d_dataset/pseudo3d_outputs/260711"   # as S5-18 / S19-11
INTERMEDIATE_SUFFIX="_ts448_oym96_corr.h5"
COORDINATE_MODE="pixel"
PINS="checks/real_h5/s5_19_p1_pins.json"
PINS_SHA256="6440ca53cad429198088ee4eaf3d296ea21a67e770a38edbaa864d1d29d61577"
PLAN_SHA256="3c16a3220e09feb4ee658e8a298fe4823b153fd0f25f2c73bc8750c4222f41b8"   # report 14.6 (balanced plan)
SHARED_DIR="../research/stage5/s5-19.1/shared"
LIMIT_SECONDS=2400
GRACE_SECONDS=60

refuse() { echo "REFUSED: $*"; exit 1; }

MODE="${MODE:-}"
case "${MODE}" in
  check-inputs|decompose|distances|sample|prepare-view|findings|unblind) ;;
  *) refuse "set MODE to check-inputs, decompose, sample, distances, prepare-view, findings or unblind" ;;
esac

cd "${STAGE5_DIR_FIXED}" || refuse "stage5_dir_unavailable"
[[ -x "${PYTHON}" ]] || refuse "python_unavailable"
command -v timeout > /dev/null || refuse "timeout_unavailable"
[[ "$(sha256sum "${PINS}" | cut -d' ' -f1)" == "${PINS_SHA256}" ]] || refuse "the pins file differs from the reviewed one"
HEAD_SHA="$(git --no-optional-locks rev-parse HEAD)" || refuse "rev-parse HEAD"
# Clean apart from the shared JSONs of earlier S5-19.1 sessions (not yet committed).
DIRTY="$(git --no-optional-locks status --porcelain --untracked-files=all \
  | grep -v -E '^\?\? research/stage5/s5-19\.1/shared/[0-9]{8}T[0-9]{6}Z_(check-inputs|decompose|sample|distances|unblind)\.json$')"
[[ -z "${DIRTY}" ]] || refuse "the repository is not clean"

COMMON=(--split_manifest "${SPLIT_MANIFEST_PIN}" --train_core_list "${TRAIN_LIST}" --validation_list "${VAL_LIST}"
        --train_sanity_list "${SANITY_LIST}")
if [[ "${MODE}" == "sample" ]]; then
  [[ "${DECOMPOSE_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_decompose$ ]] || refuse "set DECOMPOSE_SESSION to a decompose session name"
  [[ "${DECOMPOSE_RECORD_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set DECOMPOSE_RECORD_SHA256 (printed by decompose)"
  if [[ -n "${SUPERSEDES_SESSION:-}${SUPERSEDES_SAMPLE_RECORD_SHA256:-}" ]]; then
    [[ "${SUPERSEDES_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_sample$ ]] || refuse "set SUPERSEDES_SESSION to a sample session name"
    [[ "${SUPERSEDES_SAMPLE_RECORD_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set SUPERSEDES_SAMPLE_RECORD_SHA256"
  fi
elif [[ "${MODE}" == "findings" || "${MODE}" == "unblind" ]]; then
  [[ "${SAMPLE_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_sample$ ]] || refuse "set SAMPLE_SESSION to the sample session name"
  [[ "${PREPARE_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_prepare-view$ ]] || refuse "set PREPARE_SESSION"
  for name in SAMPLE_RECORD_SHA256 VIEW_MANIFEST_SHA256; do
    [[ "${!name:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set ${name}"
  done
  if [[ "${MODE}" == "findings" ]]; then
    [[ "${FINDINGS_LOG:-}" == "${PRIVATE_WORK}/"* && -f "${FINDINGS_LOG:-}" ]] || refuse "set FINDINGS_LOG to the returned log (a file under the private work directory)"
    [[ "${FINDINGS_LOG_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set FINDINGS_LOG_SHA256 (taken on the viewing machine)"
  else
    [[ "${FINDINGS_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_findings$ ]] || refuse "set FINDINGS_SESSION"
    for name in FINDINGS_CSV_SHA256 FINDINGS_META_SHA256 FINDINGS_LOG_SHA256; do
      [[ "${!name:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set ${name} (recorded when the findings were fixed)"
    done
  fi
else
  if [[ "${MODE}" == "prepare-view" ]]; then
    [[ "${SAMPLE_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_sample$ ]] || refuse "set SAMPLE_SESSION to the sample session name"
    [[ "${SAMPLE_RECORD_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set SAMPLE_RECORD_SHA256"
  fi
  for name in RUN_ROOT_M1 RUN_ROOT_MEMO GEOMETRY_PRIVATE_DIR; do
    value="${!name:-}"
    [[ "${value}" == /* && -d "${value}" ]] || refuse "set ${name} to an existing absolute directory"
  done
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SESSION="${STAMP}_${MODE}"
mkdir -p -m 700 "${PRIVATE_WORK}" 2>/dev/null || refuse "cannot create the private work directory"
PRIV="${PRIVATE_WORK}/${SESSION}"
mkdir -m 700 "${PRIV}" 2>/dev/null || refuse "the private session directory exists or cannot be created"
( umask 022 && mkdir -p "${SHARED_DIR}" ) || refuse "cannot create the shared directory"
SHARED_JSON="${SHARED_DIR}/${SESSION}.json"
[[ ! -e "${SHARED_JSON}" ]] || refuse "the shared JSON exists"
exec 2>> "${PRIV}/outer_stderr_DO_NOT_SHARE.txt"

echo "== S5-19.1 ${MODE}: session ${SESSION}"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ); HEAD ${HEAD_SHA}; limit ${LIMIT_SECONDS} s (+${GRACE_SECONDS} s)"
sha256sum analyze_stage5_s5_19_p1.py analyze_stage5_s5_19_p1.sh view_stage5_s5_19_p1.py stage5/s519p1/*.py \
  evaluate_stage5_geometry.py \
  stage5/s519/evaluation_records.py "${PINS}"

SAMPLE_RECORD="${PRIVATE_WORK}/${SAMPLE_SESSION:-none}/s5_19_p1_sample_DO_NOT_SHARE.json"
REVIEW=(--sample_record "${SAMPLE_RECORD}" --sample_record_sha256 "${SAMPLE_RECORD_SHA256:-}" --require_full_plan
        --view_manifest "${PRIVATE_WORK}/${PREPARE_SESSION:-none}/view/view_manifest.json"
        --view_manifest_sha256 "${VIEW_MANIFEST_SHA256:-}")
case "${MODE}" in
  findings)
    ARGS=(findings "${REVIEW[@]}" --findings_log "${FINDINGS_LOG}" --findings_log_sha256 "${FINDINGS_LOG_SHA256}") ;;
  unblind)
    ARGS=(unblind "${REVIEW[@]}" --findings_dir "${PRIVATE_WORK}/${FINDINGS_SESSION}"
          --findings_csv_sha256 "${FINDINGS_CSV_SHA256}" --findings_meta_sha256 "${FINDINGS_META_SHA256}"
          --findings_log_sha256 "${FINDINGS_LOG_SHA256}") ;;
  sample)
    ARGS=(sample --decompose_record "${PRIVATE_WORK}/${DECOMPOSE_SESSION}/s5_19_p1_decompose_DO_NOT_SHARE.json"
          --decompose_record_sha256 "${DECOMPOSE_RECORD_SHA256}")
    if [[ -n "${SUPERSEDES_SESSION:-}" ]]; then
      ARGS+=(--supersedes_sample_record "${PRIVATE_WORK}/${SUPERSEDES_SESSION}/s5_19_p1_sample_DO_NOT_SHARE.json"
             --supersedes_sample_record_sha256 "${SUPERSEDES_SAMPLE_RECORD_SHA256}")
    fi ;;
  *)
    ARGS=("${MODE}" "${COMMON[@]}" --pins "${PINS}" --run_root_m1 "${RUN_ROOT_M1}" --run_root_memo "${RUN_ROOT_MEMO}"
          --geometry_private_dir "${GEOMETRY_PRIVATE_DIR}" --intermediate_root "${INTERMEDIATE_ROOT}"
          --intermediate_suffix "${INTERMEDIATE_SUFFIX}")
    [[ "${MODE}" == "distances" ]] && ARGS+=(--coordinate_mode "${COORDINATE_MODE}")
    [[ "${MODE}" == "prepare-view" ]] && ARGS+=(--sample_record "${SAMPLE_RECORD}"
      --sample_record_sha256 "${SAMPLE_RECORD_SHA256}" --expected_plan_sha256 "${PLAN_SHA256}" --require_full_plan) ;;
esac
ARGS+=(--private_out_dir "${PRIV}")
case "${MODE}" in
  prepare-view|findings) ;;                         # private only: nothing is shared
  *) ARGS+=(--shared_json "${SHARED_JSON}") ;;
esac

T0="$(date +%s)"
timeout --kill-after="${GRACE_SECONDS}" "${LIMIT_SECONDS}" "${PYTHON}" analyze_stage5_s5_19_p1.py "${ARGS[@]}" \
  2>> "${PRIV}/child_stderr_DO_NOT_SHARE.txt"
RC=$?
SECONDS_USED=$(( $(date +%s) - T0 ))
times > "${PRIV}/times.txt"      # in this shell: inside $(...) the subshell would report its own (zero) children
CPU_CHILDREN="$(tail -n 1 "${PRIV}/times.txt")"
chmod 600 "${PRIV}"/*.txt 2>/dev/null
echo "${MODE}: exit=${RC} wall_seconds=${SECONDS_USED} cpu_children=(${CPU_CHILDREN})"
if [[ -s "${PRIV}/child_stderr_DO_NOT_SHARE.txt" ]]; then
  echo "the child wrote to stderr: $(wc -l < "${PRIV}/child_stderr_DO_NOT_SHARE.txt") line(s), kept private"
  grep -E '^STOP \(' "${PRIV}/child_stderr_DO_NOT_SHARE.txt" | tail -n 1 | sed -E 's/^(STOP \([A-Za-z]+\)).*/\1 (message kept private)/'
fi
if [[ -f "${SHARED_JSON}" ]]; then
  chmod 0444 "${SHARED_JSON}"
  echo "shared: ${SESSION}.json $(sha256sum "${SHARED_JSON}" | cut -d' ' -f1)"
fi
exit "${RC}"
