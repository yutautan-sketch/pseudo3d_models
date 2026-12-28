#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19.1 S19.1-3: the limited diagnosis D1-D3 (diagnostic plan v5; Policy v10, the S19.1-3 row).
#
# APPROVAL: real-data runs start only after the management has checked the implementation and the synthetic
# checks (Policy v10). Do not run a MODE before that. Each command at most twice (input / environment fixes only;
# plan §10). Never while another GPU job runs (d2-extract, d3).
#
#   MODE=d1 bash diagnose_stage5_s5_19_p1.sh                                  (CPU, no model)
#   MODE=d2-extract RUN_ROOT_M1=... bash diagnose_stage5_s5_19_p1.sh          (GPU)
#   MODE=d2-probe D2_SESSION=<the d2-extract session name> FEATURES_NPZ_SHA256=<printed by d2-extract> \
#     bash diagnose_stage5_s5_19_p1.sh                                         (CPU)
#   MODE=d3 RUN_ROOT_M1=... bash diagnose_stage5_s5_19_p1.sh                  (GPU)
#
#   RUN_ROOT_M1  the directory holding s519_C0_seed42 and s519_C1-1_seed42 (private; named by the user)
#
# Private: PRIVATE_WORK/<UTC>_<mode>/ (0700; records 0600; never reused). PRIVATE_WORK is the new S19.1-3 area:
# its total size is held under 1 GB by the command's own check before each write. umask 077 before the first file.
# Shared: ../research/stage5/s5-19.1/shared/<UTC>_<mode>.json (aggregates only), 0444 once written.
# stdout: counts, hashes, pass / fail flags and exit codes; the private paths are never printed.
# Time: wall_seconds per session; the S19.1-3 budget (CPU 1.5 h for d1 + d2-probe, GPU 2 h for d2-extract + d3,
# retries included) is booked as the sum of wall_seconds. LIMIT_SECONDS bounds one command.
#
# Exit: the child's exit (0 done; 2 stopped by a check; 3 unexpected; 124 / 137 time limit); 1 refused before
# the child started.
# ------------------------------------------------------------
set -uo pipefail
umask 077

STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
PYTHON="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
PRIVATE_WORK="/mnt/data/3d_projects/stage5_private_work/s5_19_p1_diag"
SPLIT_DIR="/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime"
SPLIT_MANIFEST_PIN="s5_16_bprime"
TRAIN_LIST="${SPLIT_DIR}/train_core_144.txt"
VAL_LIST="${SPLIT_DIR}/validation_18.txt"
SANITY_LIST="/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt"
INTERMEDIATE_ROOT="/mnt/data/3d_projects/pseudo3d_dataset/pseudo3d_outputs/260711"   # as S5-18 / S19-11 / S19.1
INTERMEDIATE_SUFFIX="_ts448_oym96_corr.h5"
PINS="checks/real_h5/s5_19_p1_pins.json"
PINS_SHA256="6440ca53cad429198088ee4eaf3d296ea21a67e770a38edbaa864d1d29d61577"
SHARED_DIR="../research/stage5/s5-19.1/shared"
GRACE_SECONDS=60

refuse() { echo "REFUSED: $*"; exit 1; }

MODE="${MODE:-}"
case "${MODE}" in
  d1) LIMIT_SECONDS=1800 ;;
  d2-extract) LIMIT_SECONDS=3600 ;;
  d2-probe) LIMIT_SECONDS=3000 ;;
  d3) LIMIT_SECONDS=3600 ;;
  *) refuse "set MODE to d1, d2-extract, d2-probe or d3" ;;
esac

cd "${STAGE5_DIR_FIXED}" || refuse "stage5_dir_unavailable"
[[ -x "${PYTHON}" ]] || refuse "python_unavailable"
command -v timeout > /dev/null || refuse "timeout_unavailable"
[[ "$(sha256sum "${PINS}" | cut -d' ' -f1)" == "${PINS_SHA256}" ]] || refuse "the pins file differs from the reviewed one"
HEAD_SHA="$(git --no-optional-locks rev-parse HEAD)" || refuse "rev-parse HEAD"
# Clean apart from the shared JSONs of earlier S5-19.1 sessions (not yet committed).
DIRTY="$(git --no-optional-locks status --porcelain --untracked-files=all \
  | grep -v -E '^\?\? research/stage5/s5-19\.1/shared/[0-9]{8}T[0-9]{6}Z_(check-inputs|decompose|sample|distances|unblind|d1|d2-extract|d2-probe|d3)\.json$')"
[[ -z "${DIRTY}" ]] || refuse "the repository is not clean"

case "${MODE}" in
  d2-extract|d3)
    [[ "${RUN_ROOT_M1:-}" == /* && -d "${RUN_ROOT_M1:-}" ]] || refuse "set RUN_ROOT_M1 to an existing absolute directory"
    command -v nvidia-smi > /dev/null || refuse "nvidia-smi_unavailable"
    BUSY="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)"
    [[ "${BUSY}" == "0" ]] || refuse "another GPU job is running" ;;
  d2-probe)
    [[ "${D2_SESSION:-}" =~ ^[0-9]{8}T[0-9]{6}Z_d2-extract$ ]] || refuse "set D2_SESSION to the d2-extract session name"
    [[ "${FEATURES_NPZ_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || refuse "set FEATURES_NPZ_SHA256 (printed by d2-extract)" ;;
esac

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SESSION="${STAMP}_${MODE}"
mkdir -p -m 700 "${PRIVATE_WORK}" 2>/dev/null || refuse "cannot create the private work directory"
PRIV="${PRIVATE_WORK}/${SESSION}"
mkdir -m 700 "${PRIV}" 2>/dev/null || refuse "the private session directory exists or cannot be created"
( umask 022 && mkdir -p "${SHARED_DIR}" ) || refuse "cannot create the shared directory"
SHARED_JSON="${SHARED_DIR}/${SESSION}.json"
[[ ! -e "${SHARED_JSON}" ]] || refuse "the shared JSON exists"
exec 2>> "${PRIV}/outer_stderr_DO_NOT_SHARE.txt"

echo "== S5-19.1 S19.1-3 ${MODE}: session ${SESSION}"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ); HEAD ${HEAD_SHA}; limit ${LIMIT_SECONDS} s (+${GRACE_SECONDS} s)"
sha256sum diagnose_stage5_s5_19_p1.py diagnose_stage5_s5_19_p1.sh analyze_stage5_s5_19_p1.py \
  stage5/s519p1/diag.py stage5/s519p1/diag_model.py stage5/s519p1/diag_schema.py evaluate_stage5_geometry.py "${PINS}"

COMMON=(--split_manifest "${SPLIT_MANIFEST_PIN}" --train_core_list "${TRAIN_LIST}" --validation_list "${VAL_LIST}"
        --train_sanity_list "${SANITY_LIST}")
case "${MODE}" in
  d1) ARGS=(d1 "${COMMON[@]}") ;;
  d2-extract|d3)
    ARGS=("${MODE}" "${COMMON[@]}" --pins "${PINS}" --run_root_m1 "${RUN_ROOT_M1}"
          --intermediate_root "${INTERMEDIATE_ROOT}" --intermediate_suffix "${INTERMEDIATE_SUFFIX}") ;;
  d2-probe)
    ARGS=(d2-probe --features_npz "${PRIVATE_WORK}/${D2_SESSION}/s5_19_p1_d2_features_DO_NOT_SHARE.npz"
          --features_npz_sha256 "${FEATURES_NPZ_SHA256}") ;;
esac
ARGS+=(--diag_private_root "${PRIVATE_WORK}" --private_out_dir "${PRIV}" --shared_json "${SHARED_JSON}")

T0="$(date +%s)"
timeout --kill-after="${GRACE_SECONDS}" "${LIMIT_SECONDS}" "${PYTHON}" diagnose_stage5_s5_19_p1.py "${ARGS[@]}" \
  2>> "${PRIV}/child_stderr_DO_NOT_SHARE.txt"
RC=$?
SECONDS_USED=$(( $(date +%s) - T0 ))
times > "${PRIV}/times.txt"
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
du -sb "${PRIVATE_WORK}" | awk '{print "s19_1_3_private_bytes_total " $1}'
exit "${RC}"
