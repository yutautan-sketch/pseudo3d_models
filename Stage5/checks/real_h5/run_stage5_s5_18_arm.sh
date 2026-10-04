#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-18: launch one arm of the loss comparison (management document 3.1 / 6 / 8).
#
#   ARM=a  weighted CE                              (baseline)
#   ARM=b  weighted CE + 1.0 x positive soft Dice   (eps 1.0, D0 exclude)
#
# Every experiment condition is an internal constant here, so the two arms
# can differ only by ARM (the loss) and the run-management names. The Dice
# settings are not taken from the environment: D0 / eps / lambda cannot be
# changed from outside (D-042; no search on the GPU).
#
# MODE (default dry_run) selects what happens:
#   dry_run        validate, write a dry-run manifest, print the command; nothing runs
#   input_check    the teacher input preflight only (PREFLIGHT_ONLY=1): reads the
#                  162 listed H5s, no model, no GPU                      [S18-4]
#   gpu_preflight  a few optimizer updates on the largest training windows,
#                  a private report, no checkpoint (GPU_PREFLIGHT_UPDATES) [S18-4]
#   training       the 20-epoch run                                       [S18-5]
# Every mode other than dry_run needs CONFIRM=1 and its own approval.
#
#   ARM=a EX_DATE=YYMMDD bash checks/real_h5/run_stage5_s5_18_arm.sh
#   ARM=a EX_DATE=YYMMDD MODE=gpu_preflight CONFIRM=1 bash checks/real_h5/run_stage5_s5_18_arm.sh
# ------------------------------------------------------------

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

# Every child starts with env -i (report 14.11-1): nothing is inherited but the
# listed system variables and the explicit tokens below. A controlled variable
# set in this shell would be dropped silently, so the launcher refuses instead.
# shellcheck source=checks/real_h5/s5_18_launch_env.sh
source "${SCRIPT_DIR}/checks/real_h5/s5_18_launch_env.sh"
s5_18_refuse_controlled_env || exit 1

# ------------------------------------------------------------
# Fixed conditions (management document 3.1). Not overridable.
# ------------------------------------------------------------
SPLIT_DIR="/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime"
SPLIT_MANIFEST_PIN="s5_16_bprime"
S5_18_TRAIN_LIST="${SPLIT_DIR}/train_core_144.txt"
S5_18_VAL_LIST="${SPLIT_DIR}/validation_18.txt"
S5_18_TEACHER_EXPECTED_JSON="${SPLIT_DIR}/teacher_preflight_expected_162.json"
S5_18_INPUT_FILES="162"
S5_18_INIT_CHECKPOINT="/mnt/data/3d_projects/models/Stage5/work_dirs/_s3dis_to_stage5_pointnext_s_transfer/stage5_pointnext_s_s3dis_partial_init_groupnorm.pt"
EXPECTED_INIT_SHA256="55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
S5_18_NORM="groupnorm"
S5_18_NORM_GROUPS="8"
S5_18_CLASS_WEIGHT="0.06023312732577324,1.9397668838500977"
S5_18_LABEL_POLICY="bbox_noncontour_ignore"
S5_18_AUGMENTATION="none"
S5_18_EPOCHS="20"
S5_18_SAVE_EVERY="1"
S5_18_SEED="42"
S5_18_GRAD_CLIP_NORM="10"
S5_18_BATCH_SIZE="1"
S5_18_ACCUMULATION="8"
S5_18_NUM_WORKERS="4"
S5_18_DEVICE="cuda"
S5_18_RUN_PROFILE="s5_18"
S5_18_GPU_PREFLIGHT_UPDATES="2"
PRIVATE_WORK_DIR="/mnt/data/3d_projects/stage5_private_work"
MANIFEST_DIR="${PRIVATE_WORK_DIR}/s5_18_launch_manifests"

ARM="${ARM:?Set ARM to a (CE) or b (CE + Dice)}"
case "${ARM}" in
  a) LOSS_VALUE="cross_entropy"; LOSS_TAG="ce" ;;
  b) LOSS_VALUE="ce_dice"; LOSS_TAG="cedice_l1_e1_d0" ;;
  *) echo "ARM must be a or b; got ${ARM}" >&2; exit 1 ;;
esac

MODE="${MODE:-dry_run}"
case "${MODE}" in
  dry_run|input_check|gpu_preflight|training) ;;
  *) echo "MODE must be dry_run, input_check, gpu_preflight or training; got ${MODE}" >&2; exit 1 ;;
esac
CONFIRM="${CONFIRM:-0}"
if [[ "${CONFIRM}" != "0" && "${CONFIRM}" != "1" ]]; then
  echo "CONFIRM must be 0 or 1; got ${CONFIRM}" >&2
  exit 1
fi
if [[ "${MODE}" != "dry_run" && "${CONFIRM}" != "1" ]]; then
  echo "MODE=${MODE} starts real work and needs CONFIRM=1 (and its own approval)." >&2
  exit 1
fi

EX_DATE="${EX_DATE:?Set EX_DATE (YYMMDD) for the run name}"
OUTPUT_ROOT="/mnt/data/3d_projects/stage5_runs/${EX_DATE}"
EXPERIMENT_NAME="pointnext_s_EX${EX_DATE}_s5_18_${ARM}_${LOSS_TAG}_gn8_cwtraincore_lr1e3_ep${S5_18_EPOCHS}_bs1_acc8_nopad"
if [[ "${MODE}" == "gpu_preflight" ]]; then
  EXPERIMENT_NAME="${EXPERIMENT_NAME}_gpupreflight"
fi
OUTPUT_DIR="${OUTPUT_ROOT}/${EXPERIMENT_NAME}"

GPU_PREFLIGHT_VALUE="0"
PREFLIGHT_ONLY_VALUE="0"
case "${MODE}" in
  gpu_preflight) GPU_PREFLIGHT_VALUE="${S5_18_GPU_PREFLIGHT_UPDATES}" ;;
  input_check) PREFLIGHT_ONLY_VALUE="1" ;;
esac

# ------------------------------------------------------------
# Pre-launch verification (read-only).
# ------------------------------------------------------------
for path in "${S5_18_TRAIN_LIST}" "${S5_18_VAL_LIST}" "${S5_18_TEACHER_EXPECTED_JSON}" "${S5_18_INIT_CHECKPOINT}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Required input not found: ${path}" >&2
    exit 1
  fi
done
if [[ "${MODE}" != "input_check" && -d "${OUTPUT_DIR}" ]] \
    && [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Output directory already exists and is not empty: ${OUTPUT_DIR}" >&2
  echo "Refusing to mix runs. Pick a different EX_DATE, or move the existing run aside." >&2
  exit 1
fi

launch_env=(
  "TRAIN_LIST=${S5_18_TRAIN_LIST}"
  "VAL_LIST=${S5_18_VAL_LIST}"
  "SPLIT_MANIFEST=${SPLIT_MANIFEST_PIN}"
  "TEACHER_EXPECTED_JSON=${S5_18_TEACHER_EXPECTED_JSON}"
  "EXPECTED_INPUT_FILES=${S5_18_INPUT_FILES}"
  "INIT_CHECKPOINT=${S5_18_INIT_CHECKPOINT}"
  "POINTNEXT_NORM=${S5_18_NORM}"
  "POINTNEXT_NORM_GROUPS=${S5_18_NORM_GROUPS}"
  "CLASS_WEIGHT=${S5_18_CLASS_WEIGHT}"
  "LABEL_POLICY=${S5_18_LABEL_POLICY}"
  "AUGMENTATION=${S5_18_AUGMENTATION}"
  "EPOCHS=${S5_18_EPOCHS}"
  "SAVE_EVERY=${S5_18_SAVE_EVERY}"
  "SEED=${S5_18_SEED}"
  "GRAD_CLIP_NORM=${S5_18_GRAD_CLIP_NORM}"
  "BATCH_SIZE=${S5_18_BATCH_SIZE}"
  "GRADIENT_ACCUMULATION_STEPS=${S5_18_ACCUMULATION}"
  "NUM_WORKERS=${S5_18_NUM_WORKERS}"
  "DEVICE=${S5_18_DEVICE}"
  "RUN_PROFILE=${S5_18_RUN_PROFILE}"
  "LOSS=${LOSS_VALUE}"
  "GPU_PREFLIGHT_UPDATES=${GPU_PREFLIGHT_VALUE}"
  "PREFLIGHT_ONLY=${PREFLIGHT_ONLY_VALUE}"
  "PRIVATE_WORK_DIR=${PRIVATE_WORK_DIR}"
  "EX_DATE=${EX_DATE}"
  "OUTPUT_DIR=${OUTPUT_DIR}"
  "EXPERIMENT_NAME=${EXPERIMENT_NAME}"
  "PYTHON=${PYTHON}"
)
if [[ "${ARM}" == "b" ]]; then
  launch_env+=("DICE_LAMBDA=1.0" "DICE_EPSILON=1.0" "DICE_NEGATIVE_ONLY=exclude")
fi

launch_command="bash ${SCRIPT_DIR}/train_stage5.sh"
# The exact environment of the child: the set system variables, then the tokens.
s5_18_build_child_env "${launch_env[@]}"

echo "Stage5 S5-18 arm ${ARM} (${LOSS_VALUE}), mode ${MODE}"
printf '  %s\n' "${launch_env[@]}"
echo "  command        : ${launch_command}"

manifest_args=(--arm "${ARM}" --mode "${MODE}" --manifest_dir "${MANIFEST_DIR}"
  --output_dir "${OUTPUT_DIR}" --experiment_name "${EXPERIMENT_NAME}"
  --split_manifest "${SPLIT_MANIFEST_PIN}"
  --train_list "${S5_18_TRAIN_LIST}" --val_list "${S5_18_VAL_LIST}"
  --init_checkpoint "${S5_18_INIT_CHECKPOINT}" --expected_init_sha256 "${EXPECTED_INIT_SHA256}"
  --command "${launch_command}" --repo_dir "${SCRIPT_DIR}")
for token in "${S5_18_CHILD_ENV[@]}"; do
  manifest_args+=(--env "${token}")
done
# Gate: roles (full identity SHA-256) and the initial weights. The writer runs in the
# same env -i environment as the child and checks that it equals the recorded tokens,
# so the manifest records the environment the child actually gets.
env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}" "${SCRIPT_DIR}/checks/real_h5/write_stage5_s5_18_run_manifest.py" \
  "${manifest_args[@]}"

if [[ "${MODE}" == "dry_run" ]]; then
  echo
  echo "Dry run: nothing was started. MODE=input_check / gpu_preflight / training need CONFIRM=1 and approval."
  exit 0
fi

echo
echo "CONFIRM=1: starting ${MODE} for arm ${ARM}."
env -i "${S5_18_CHILD_ENV[@]}" bash "${SCRIPT_DIR}/train_stage5.sh"
echo "Done."
echo "  output dir: ${OUTPUT_DIR}"
