# shellcheck shell=bash
# ------------------------------------------------------------
# S5-18: the environment of every process an S5-18 launcher starts
# (management report 14.11, item 1). Sourced by run_stage5_s5_18_arm.sh and
# run_stage5_s5_18_evaluate.sh; never run on its own.
#
# A child is started with `env -i` and receives exactly:
#   * the system variables named in S5_18_SYSTEM_ENV_NAMES, when they are set
#     (paths, locale, terminal, the GPU selection), and
#   * the launcher's explicit KEY=VALUE tokens.
# Nothing else is inherited. In particular no experiment, contract or
# expectation variable of train_stage5.sh (EMIT_TEACHER_EXPECTED,
# SPLIT_CONTRACT_PINS, ...), no STAGE5_* contract override, no PYTHONPATH /
# CONDA_PREFIX / LD_LIBRARY_PATH (train_stage5.sh derives the library path
# from the fixed PYTHON), and not the launcher's own MODE -- which
# train_stage5.sh would otherwise read as its H5 file-name pattern.
#
# A launcher additionally refuses to start when its own environment holds any
# name in S5_18_REFUSED_ENV_NAMES: such a value would be dropped silently, and
# whoever set it should learn that it has no effect rather than assume it did.
# ------------------------------------------------------------

S5_18_SYSTEM_ENV_NAMES=(PATH HOME USER LOGNAME LANG LC_ALL LC_CTYPE TERM CUDA_VISIBLE_DEVICES)

# Every variable train_stage5.sh reads that is an experiment, input, contract or
# expectation setting, plus the Python-side contract overrides. The launcher
# inputs (ARM, MODE, CONFIRM, EX_DATE, PYTHON, EPOCH, ROLE) are not listed.
S5_18_REFUSED_ENV_NAMES=(
  ALLOW_EXISTING_OUTPUT_DIR ARTIFACT_COVERAGE AUGMENTATION AUGMENTATION_ROTATION_DEGREES AUGMENTATION_SEED
  BATCH_SIZE CLASS_WEIGHT DATASET_ROOT DATE DEVICE DICE_EPSILON DICE_LAMBDA DICE_NEGATIVE_ONLY
  EMIT_TEACHER_EXPECTED EPOCHS EXPECTED_CROP_INVALIDATED_FRAMES EXPECTED_CROP_INVALIDATED_VIDEOS
  EXPECTED_CROP_REMOVED_BBOX_ROWS EXPECTED_CROP_REMOVED_IGNORE_POINTS EXPECTED_CROP_REMOVED_POSITIVE_POINTS
  EXPECTED_CVAT_FRAMES EXPECTED_CVAT_VIDEOS EXPECTED_EXCLUDED_VIDEOS EXPECTED_INPUT_FILES
  EXPECTED_XML_INVALIDATED_FRAMES EXPECTED_XML_INVALIDATED_VIDEOS EXPECTED_XML_REMOVED_BBOX_ROWS
  EXPECTED_XML_REMOVED_POSITIVE_POINTS EXPERIMENT_NAME GPU_PREFLIGHT_UPDATES GRADIENT_ACCUMULATION_STEPS
  GRAD_CLIP_NORM H5_PATTERN INIT_CHECKPOINT INPUT_DIR LABEL_POLICY LOSS NUM_WORKERS OUTPUT_DIR
  POINTNEXT_NORM POINTNEXT_NORM_GROUPS PREFIX PREFLIGHT_ONLY PREFLIGHT_PRIVATE_LOG PRIVATE_WORK_DIR
  RUN_PROFILE SAVE_EVERY SEED SPLIT_CONTRACT_PINS SPLIT_MANIFEST STAGE4_RUN_NAME STAGE4_SAMPLING_RUN
  STAGE4_TEACHER STAGE5_SPLIT_CONTRACT_PINS STAGE5_SPLIT_MANIFEST TEACHER_EXPECTED_JSON TRAIN_LIST VAL_LIST
)

# Stops (returns 1, with the names on stderr) when any refused name is set in this process.
s5_18_refuse_controlled_env() {
  local name
  local found=()
  for name in "${S5_18_REFUSED_ENV_NAMES[@]}"; do
    if [[ -n "${!name+x}" ]]; then
      found+=("${name}")
    fi
  done
  if (( ${#found[@]} > 0 )); then
    echo "Refusing to start: these variables are set in the environment but an S5-18 launcher never" >&2
    echo "passes them on (its child starts with env -i). Unset them and run again: ${found[*]}" >&2
    return 1
  fi
  return 0
}

# Fills the global array S5_18_CHILD_ENV with the system variables that are set,
# followed by the given KEY=VALUE tokens, in that order.
s5_18_build_child_env() {
  local name
  S5_18_CHILD_ENV=()
  for name in "${S5_18_SYSTEM_ENV_NAMES[@]}"; do
    if [[ -n "${!name+x}" ]]; then
      S5_18_CHILD_ENV+=("${name}=${!name}")
    fi
  done
  S5_18_CHILD_ENV+=("$@")
}

# Runs the given command and returns its exit status unchanged, after saying on
# stdout (0) or stderr (anything else) what it was. A non-zero status of a check
# (e.g. the T-plan agreement: 1 failure or stop, 2 auxiliary best not checked,
# 3 unexpected) is never turned into a success (report 14.28-3).
s5_18_run_reporting_status() {
  local name="$1"
  shift
  local status=0
  "$@" || status=$?
  if (( status == 0 )); then
    echo "${name}: exit 0"
  else
    echo "${name}: exit ${status} (not a success; see the message above)" >&2
  fi
  return "${status}"
}
