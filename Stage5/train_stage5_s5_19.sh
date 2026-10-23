#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-4c launcher: one logical run (preset x seed) of the formal
# comparison (Policy 7.5.2, stage5_s5_19_execution_schedule.csv).
#
#   PRESET=C0 SEED=42 RUN_ROOT=/path bash train_stage5_s5_19.sh                    (dry_run: print only)
#   PRESET=C0 SEED=42 RUN_ROOT=/path MODE=new    STOP_AFTER_EPOCH=1  CONFIRM=1 bash train_stage5_s5_19.sh
#   PRESET=C0 SEED=42 RUN_ROOT=/path MODE=resume STOP_AFTER_EPOCH=20 CONFIRM=1 bash train_stage5_s5_19.sh
#
# Every input below is fixed; the only choices are the preset, the seed, new /
# resume, the epoch to stop after, the run root and the log verbosity. Any
# mode other than dry_run needs CONFIRM=1 and its own approval (formal runs
# start only after V0-V3 and the start approval). The child starts with env -i.
# ------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="/mnt/data/3d_projects/models/Stage5"
cd "${SCRIPT_DIR}"
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

SPLIT_DIR="/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime"
SPLIT_MANIFEST_PIN="s5_16_bprime"
TRAIN_LIST="${SPLIT_DIR}/train_core_144.txt"
VAL_LIST="${SPLIT_DIR}/validation_18.txt"
SANITY_LIST="/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt"
INIT_ARTIFACT="/mnt/data/3d_projects/models/Stage5/work_dirs/_s3dis_to_stage5_pointnext_s_transfer/stage5_pointnext_s_s3dis_partial_init_groupnorm.pt"

PRESET="${PRESET:?Set PRESET to C0, C1-1..C1-4 or C2-1..C2-4}"
SEED="${SEED:?Set SEED to 42, 100 or 200}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT (the directory that holds the logical run directories)}"
MODE="${MODE:-dry_run}"
STOP_AFTER_EPOCH="${STOP_AFTER_EPOCH:-}"
VERBOSITY="${VERBOSITY:-normal}"
CONFIRM="${CONFIRM:-0}"

case "${MODE}" in dry_run|new|resume) ;; *) echo "MODE must be dry_run, new or resume" >&2; exit 1 ;; esac
case "${SEED}" in 42|100|200) ;; *) echo "SEED must be 42, 100 or 200" >&2; exit 1 ;; esac
for path in "${TRAIN_LIST}" "${VAL_LIST}" "${SANITY_LIST}" "${INIT_ARTIFACT}"; do
  [[ -f "${path}" ]] || { echo "Required input not found: ${path}" >&2; exit 1; }
done

cmd=("${PYTHON}" "${SCRIPT_DIR}/train_stage5_s5_19.py"
  --preset "${PRESET}" --seed "${SEED}" --mode "${MODE}" --stop_after_epoch "${STOP_AFTER_EPOCH}"
  --output_root "${RUN_ROOT}" --train_list "${TRAIN_LIST}" --val_list "${VAL_LIST}"
  --sanity_list "${SANITY_LIST}" --split_manifest "${SPLIT_MANIFEST_PIN}"
  --init_artifact "${INIT_ARTIFACT}" --device cuda --verbosity "${VERBOSITY}")

echo "S5-19 run s519_${PRESET}_seed${SEED}, mode ${MODE}, stop after epoch ${STOP_AFTER_EPOCH:-<unset>}"
printf '  %q' "${cmd[@]}"; echo
if [[ "${MODE}" == "dry_run" ]]; then
  echo "dry_run: nothing started."
  exit 0
fi
[[ -n "${STOP_AFTER_EPOCH}" ]] || { echo "Set STOP_AFTER_EPOCH (1 for the first segment, 20 otherwise)" >&2; exit 1; }
if [[ "${CONFIRM}" != "1" ]]; then
  echo "MODE=${MODE} starts real work and needs CONFIRM=1 (and its own approval)." >&2
  exit 1
fi
child_env=()
for name in PATH HOME USER LOGNAME LANG LC_ALL LC_CTYPE TERM CUDA_VISIBLE_DEVICES; do
  if [[ -n "${!name+x}" ]]; then child_env+=("${name}=${!name}"); fi
done
exec env -i "${child_env[@]}" "${cmd[@]}"
