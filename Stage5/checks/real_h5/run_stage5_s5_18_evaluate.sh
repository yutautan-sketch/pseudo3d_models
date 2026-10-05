#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18: evaluate one checkpoint of one arm (management document 6 / 8).
#
#   ROLE=fixed     EPOCH in {5, 10, 20}                          (main comparison)
#   ROLE=aux_best  EPOCH = the run's aux_best_selection.json      (auxiliary best)
#                  An auxiliary best at a fixed epoch is the same checkpoint: nothing
#                  runs, the fixed epoch's evaluation and geometry are reused
#                  (report 14.28-3 (a); compare_stage5_s5_18_arms.resolve_targets).
#
# MODE (default dry_run):
#   dry_run           validate and print the commands; nothing runs
#   evaluate          evaluate_stage5.py --evaluation_profile s5_18: validation18 +
#                     the Step 0 sanity3 in one launch, NPZ kept, no PLY    [GPU, S18-5]
#   geometry          evaluate_stage5_geometry.py diagnose on that evaluation  [CPU]
#   verify_constants  evaluate_stage5_geometry.py verify-constants, once      [CPU, S18-4]
#   agreement         check_stage5_s5_18_val_agreement.py for the arm (every
#                     fixed epoch and the auxiliary best; no EPOCH / ROLE); its
#                     exit status (1 failure or stop, 2 auxiliary best not
#                     checked, 3 unexpected) is passed on unchanged     [CPU, S18-5]
# Every mode other than dry_run needs CONFIRM=1 and its own approval.
#
# The expected checkpoint SHA-256 is taken from the run's own
# run_provenance.json (written by training as each checkpoint was saved), never
# typed in; the evaluation directory is new for each checkpoint.
#
#   ARM=a EX_DATE=YYMMDD EPOCH=5 bash checks/real_h5/run_stage5_s5_18_evaluate.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

# Every child starts with env -i and only the listed system variables (report 14.11-1);
# a controlled variable set in this shell (e.g. STAGE5_SPLIT_CONTRACT_PINS) stops the launcher.
# shellcheck source=checks/real_h5/s5_18_launch_env.sh
source "${SCRIPT_DIR}/checks/real_h5/s5_18_launch_env.sh"
s5_18_refuse_controlled_env || exit 1
s5_18_build_child_env

# Fixed conditions.
SPLIT_DIR="/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime"
SPLIT_MANIFEST_PIN="s5_16_bprime"
S5_18_TRAIN_LIST="${SPLIT_DIR}/train_core_144.txt"
S5_18_VAL_LIST="${SPLIT_DIR}/validation_18.txt"
# The Step 0 sanity3: the file whose SHA-256 is in the pinned manifest's input record (S5-17 used it too).
S5_18_SANITY_LIST="/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt"
S5_18_INTERMEDIATE_ROOT="/mnt/data/3d_projects/pseudo3d_dataset/pseudo3d_outputs/260711"
S5_18_INTERMEDIATE_SUFFIX="_ts448_oym96_corr.h5"
S5_18_DEVICE="cuda"
S5_18_EPOCHS_FIXED="5 10 20"
PRIVATE_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_18_geometry"

ARM="${ARM:?Set ARM to a or b}"
case "${ARM}" in
  a) LOSS_TAG="ce" ;;
  b) LOSS_TAG="cedice_l1_e1_d0" ;;
  *) echo "ARM must be a or b; got ${ARM}" >&2; exit 1 ;;
esac
MODE="${MODE:-dry_run}"
case "${MODE}" in
  dry_run|evaluate|geometry|verify_constants|agreement) ;;
  *) echo "MODE must be dry_run, evaluate, geometry, verify_constants or agreement; got ${MODE}" >&2; exit 1 ;;
esac
CONFIRM="${CONFIRM:-0}"
if [[ "${MODE}" != "dry_run" && "${CONFIRM}" != "1" ]]; then
  echo "MODE=${MODE} starts real work and needs CONFIRM=1 (and its own approval)." >&2
  exit 1
fi
EX_DATE="${EX_DATE:?Set EX_DATE (YYMMDD) of the training run}"
EXPERIMENT_NAME="pointnext_s_EX${EX_DATE}_s5_18_${ARM}_${LOSS_TAG}_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad"
RUN_DIR="/mnt/data/3d_projects/stage5_runs/${EX_DATE}/${EXPERIMENT_NAME}"
EVAL_ROOT="/mnt/data/3d_projects/stage5_evaluations/${EX_DATE}/${EXPERIMENT_NAME}"

if [[ "${MODE}" == "verify_constants" ]]; then
  for path in "${S5_18_TRAIN_LIST}" "${S5_18_VAL_LIST}" "${S5_18_SANITY_LIST}"; do
    [[ -f "${path}" ]] || { echo "Required input not found: ${path}" >&2; exit 1; }
  done
  mkdir -p "${PRIVATE_ROOT}/shared"
  env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}" "${SCRIPT_DIR}/evaluate_stage5_geometry.py" verify-constants \
    --split_manifest "${SPLIT_MANIFEST_PIN}" --train_core_list "${S5_18_TRAIN_LIST}" \
    --validation_list "${S5_18_VAL_LIST}" --train_sanity_list "${S5_18_SANITY_LIST}" \
    --intermediate_root "${S5_18_INTERMEDIATE_ROOT}" --intermediate_suffix "${S5_18_INTERMEDIATE_SUFFIX}" \
    --private_out_dir "${PRIVATE_ROOT}/verify_constants" \
    --shared_json "${PRIVATE_ROOT}/shared/verify_constants.json"
  exit 0
fi

if [[ "${MODE}" == "agreement" ]]; then
  AGREEMENT_SHARED="${PRIVATE_ROOT}/shared/agreement_EX${EX_DATE}_${ARM}.json"
  AGREEMENT_PRIVATE="${PRIVATE_ROOT}/${EXPERIMENT_NAME}/agreement"
  for path in "${RUN_DIR}/run_provenance.json" "${S5_18_TRAIN_LIST}" "${S5_18_VAL_LIST}" "${S5_18_SANITY_LIST}"; do
    [[ -f "${path}" ]] || { echo "Required input not found: ${path}" >&2; exit 1; }
  done
  [[ -d "${EVAL_ROOT}" ]] || { echo "Evaluation root not found: ${EVAL_ROOT}" >&2; exit 1; }
  # Never overwrite an earlier result: a re-run needs its own approval and the old record moved aside.
  for path in "${AGREEMENT_SHARED}" "${AGREEMENT_PRIVATE}"; do
    [[ ! -e "${path}" ]] || { echo "Refusing to overwrite an existing agreement record: ${path}" >&2; exit 1; }
  done
  mkdir -p "${PRIVATE_ROOT}/shared"
  agreement_cmd=(env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}" "${SCRIPT_DIR}/checks/real_h5/check_stage5_s5_18_val_agreement.py"
    --split_manifest "${SPLIT_MANIFEST_PIN}" --train_core_list "${S5_18_TRAIN_LIST}"
    --validation_list "${S5_18_VAL_LIST}" --train_sanity_list "${S5_18_SANITY_LIST}"
    --arm "${ARM}" --run_dir "${RUN_DIR}" --evaluation_root "${EVAL_ROOT}"
    --private_out_dir "${AGREEMENT_PRIVATE}" --shared_json "${AGREEMENT_SHARED}")
  status=0
  s5_18_run_reporting_status "T-plan agreement, arm ${ARM}" "${agreement_cmd[@]}" || status=$?
  exit "${status}"
fi

ROLE="${ROLE:-fixed}"
EPOCH="${EPOCH:?Set EPOCH}"
if ! [[ "${EPOCH}" =~ ^[0-9]+$ ]]; then
  echo "EPOCH must be an integer; got ${EPOCH}" >&2
  exit 1
fi
case "${ROLE}" in
  fixed)
    if ! [[ " ${S5_18_EPOCHS_FIXED} " == *" ${EPOCH} "* ]]; then
      echo "ROLE=fixed takes EPOCH in {${S5_18_EPOCHS_FIXED}}; got ${EPOCH}" >&2
      exit 1
    fi
    LABEL="${ARM}_e$(printf '%02d' "${EPOCH}")"
    ;;
  aux_best)
    if [[ " ${S5_18_EPOCHS_FIXED} " == *" ${EPOCH} "* ]]; then
      echo "ROLE=aux_best at fixed epoch ${EPOCH}: the auxiliary best reuses the evaluation and geometry of" \
           "${ARM}_e$(printf '%02d' "${EPOCH}"); nothing to run (report 14.28-3). The comparison and the agreement" \
           "check verify the selection against aux_best_selection.json."
      exit 0
    fi
    LABEL="${ARM}_e$(printf '%02d' "${EPOCH}")_best"
    ;;
  *) echo "ROLE must be fixed or aux_best; got ${ROLE}" >&2; exit 1 ;;
esac

RUN_PROVENANCE="${RUN_DIR}/run_provenance.json"
CHECKPOINT="${RUN_DIR}/checkpoint_epoch_$(printf '%04d' "${EPOCH}").pt"
EVAL_DIR="${EVAL_ROOT}/${LABEL}"
for path in "${RUN_PROVENANCE}" "${CHECKPOINT}" "${S5_18_TRAIN_LIST}" "${S5_18_VAL_LIST}" "${S5_18_SANITY_LIST}"; do
  [[ -f "${path}" ]] || { echo "Required input not found: ${path}" >&2; exit 1; }
done

# The expected SHA-256 comes from the run's record; for aux_best the epoch must be the recorded selection.
EXPECTED_SHA256="$(env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}" - "${RUN_DIR}" "${EPOCH}" "${ROLE}" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/data/3d_projects/models/Stage5")
from stage5.evaluation import provenance as prov

run_dir, epoch, role = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
record = prov.load_run_provenance(run_dir / prov.RUN_PROVENANCE_NAME)
if role == "aux_best":
    selection = json.loads((run_dir / "aux_best_selection.json").read_text(encoding="utf-8"))
    if selection.get("status") != "selected" or int(selection.get("epoch", -1)) != epoch:
        raise SystemExit("EPOCH is not the run's recorded auxiliary best")
print(prov.checkpoint_entry(record, epoch)["sha256"])
PY
)"

echo "Stage5 S5-18 evaluation: arm ${ARM}, ${ROLE} epoch ${EPOCH} (label ${LABEL}), mode ${MODE}"
echo "  checkpoint sha256 (from run_provenance.json): ${EXPECTED_SHA256}"

evaluate_cmd=(env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}" "${SCRIPT_DIR}/evaluate_stage5.py"
  --checkpoint "${CHECKPOINT}" --evaluation_profile s5_18 --run_provenance "${RUN_PROVENANCE}"
  --split_manifest "${SPLIT_MANIFEST_PIN}"
  --train_list "${S5_18_TRAIN_LIST}" --val_list "${S5_18_VAL_LIST}" --selected_train_list "${S5_18_SANITY_LIST}"
  --output_dir "${EVAL_DIR}" --device "${S5_18_DEVICE}" --strict_checkpoint --no_write_ply)
geometry_cmd=(env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}" "${SCRIPT_DIR}/evaluate_stage5_geometry.py" diagnose
  --split_manifest "${SPLIT_MANIFEST_PIN}" --train_core_list "${S5_18_TRAIN_LIST}"
  --validation_list "${S5_18_VAL_LIST}" --train_sanity_list "${S5_18_SANITY_LIST}"
  --intermediate_root "${S5_18_INTERMEDIATE_ROOT}" --intermediate_suffix "${S5_18_INTERMEDIATE_SUFFIX}"
  --evaluation_dir "${EVAL_DIR}" --checkpoint_label "${LABEL}" --expected_epoch "${EPOCH}"
  --expected_checkpoint_sha256 "${EXPECTED_SHA256}" --coordinate_mode pixel
  --private_out_dir "${PRIVATE_ROOT}/${EXPERIMENT_NAME}" --shared_json "${PRIVATE_ROOT}/shared/${LABEL}.json")

case "${MODE}" in
  dry_run)
    printf '  evaluate: %q' "${evaluate_cmd[@]}"; echo
    printf '  geometry: %q' "${geometry_cmd[@]}"; echo
    echo "Dry run: nothing was started."
    ;;
  evaluate)
    "${evaluate_cmd[@]}"
    ;;
  geometry)
    mkdir -p "${PRIVATE_ROOT}/shared"
    "${geometry_cmd[@]}"
    ;;
esac
