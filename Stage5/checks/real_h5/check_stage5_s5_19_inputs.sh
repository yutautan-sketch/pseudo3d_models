#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-4 input_check (E4): the teacher rules of train_stage5.sh over the
# 162 train_core + validation H5, bound to their content by whole-file SHA-256
# before and after the rules. CPU only. Reads real data: a separate approval,
# refuses to start without CONFIRM_S5_19_E4=1, the approved time limit and the pins
# digest fixed by the approval record (never computed here).
# Do not update the inputs while this runs.
#
#   CONFIRM_S5_19_E4=1 S5_19_E4_WALLTIME_MINUTES=<approved> S5_19_APPROVED_PINS_SHA256=<from the approval> \
#     bash checks/real_h5/check_stage5_s5_19_inputs.sh; echo "exit=$?"
#
# Shared    : ../.tmp/s5_19_verify/input_check/<UTC>/summary.json (enumerated fields only)
# Private   : /mnt/data/3d_projects/stage5_private_work/s5_19_v3/<UTC>/e4/
# The record for INPUT_CHECK_RECORD of train_stage5_s5_19.sh is, in the private
# directory, input_check_record_DO_NOT_SHARE.json (written by the parent, only when
# everything held; a provisional record left next to it is refused by the training entry).
#
# Exit 0 = passed, 4 = stopped with a fixed code (not repeated automatically),
#      2 or any other code = could not run. Never relax a rule or regenerate the expectation.
# A run stopped with record_retract_failed can leave a file the training entry
# would accept, and the entry cannot refuse it by itself: use no record of such a run.
# ------------------------------------------------------------

if [[ "${CONFIRM_S5_19_E4:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_E4=1 (reads real data; needs its own approval)." >&2
  exit 2
fi
WALLTIME_MINUTES="${S5_19_E4_WALLTIME_MINUTES:-}"
if [[ -z "${WALLTIME_MINUTES}" ]]; then
  echo "Refusing to start: set S5_19_E4_WALLTIME_MINUTES to the limit fixed by the approval." >&2
  exit 2
fi

APPROVED_PINS="${S5_19_APPROVED_PINS_SHA256:-}"
if [[ -z "${APPROVED_PINS}" ]]; then
  echo "Refusing to start: set S5_19_APPROVED_PINS_SHA256 to the digest fixed by the approval." >&2
  exit 2
fi

STAGE5_DIR="/mnt/data/3d_projects/models/Stage5"
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"
if ! cd "${STAGE5_DIR}" 2>/dev/null; then
  echo "stage5_dir_unavailable" >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "python_unavailable" >&2
  exit 2
fi

CONDA_DIR="${CONDA_PREFIX:-$(dirname "$(dirname "${PYTHON}")")}"
child_env=(CUDA_VISIBLE_DEVICES= "CONDA_PREFIX=${CONDA_DIR}"
  "LD_LIBRARY_PATH=${CONDA_DIR}/lib:${CONDA_DIR}/lib64:${LD_LIBRARY_PATH:-}")
for name in PATH HOME USER LOGNAME LANG LC_ALL LC_CTYPE TERM; do
  if [[ -n "${!name+x}" ]]; then child_env+=("${name}=${!name}"); fi
done
# env -i: nothing can redirect an input, the rules or the expectation by environment.
exec env -i "${child_env[@]}" "${PYTHON}" checks/real_h5/check_stage5_s5_19_inputs.py \
  --walltime_minutes "${WALLTIME_MINUTES}" --approved_pins_sha256 "${APPROVED_PINS}" 2>/dev/null
