#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 preparation reads P1 / P2 (plan 4e-4 10.1, 6.7). DRAFT: not reviewed, not
# approved, never run. CPU only. Each stage reads real files and needs its own
# approval; refuses to start unless CONFIRM_S5_19_PREPARE names the same stage.
#
#   P1 (the past hash is stated, never searched for: none, or the 64 hex digits fixed by the approval)
#   CONFIRM_S5_19_PREPARE=P1 S5_19_P1_INDEPENDENT_PAST_SHA256=none \
#     bash checks/real_h5/check_stage5_s5_19_prepare.sh P1; echo "exit=$?"
#
#   P2
#   CONFIRM_S5_19_PREPARE=P2 bash checks/real_h5/check_stage5_s5_19_prepare.sh P2; echo "exit=$?"
#
# Shared  : ../.tmp/s5_19_verify/prepare/<UTC>/summary.json (enumerated fields only)
# Private : /mnt/data/3d_projects/stage5_private_work/s5_19_v3/<UTC>/p1 or p2/
# Limits (plan 6.7, no option): 10 minutes, private 100 KB, shared 100 KB, no GPU.
#
# Exit 0 = passed, 4 = stopped with a fixed code (not repeated automatically),
#      2 or any other code = could not run. Writes nothing to s5_19_real_pins.json:
# the values go there by the procedure of plan 10.2, after the management acceptance.
# ------------------------------------------------------------

STAGE="${1:-}"
if [[ "${STAGE}" != "P1" && "${STAGE}" != "P2" ]]; then
  echo "Refusing to start: give the stage, P1 or P2." >&2
  exit 2
fi
if [[ "${CONFIRM_S5_19_PREPARE:-}" != "${STAGE}" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_PREPARE=${STAGE} (reads real files; needs its own approval)." >&2
  exit 2
fi
stage_args=(--stage "${STAGE}")
if [[ "${STAGE}" == "P1" ]]; then
  PAST="${S5_19_P1_INDEPENDENT_PAST_SHA256:-}"
  if [[ -z "${PAST}" ]]; then
    echo "Refusing to start: set S5_19_P1_INDEPENDENT_PAST_SHA256 to none or to the digest fixed by the approval." >&2
    exit 2
  fi
  stage_args+=(--independent_past_sha256 "${PAST}")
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
# env -i: nothing can redirect a target by environment. stderr stays out of the terminal: a message can hold a path.
exec env -i "${child_env[@]}" "${PYTHON}" checks/real_h5/check_stage5_s5_19_prepare.py "${stage_args[@]}" 2>/dev/null
