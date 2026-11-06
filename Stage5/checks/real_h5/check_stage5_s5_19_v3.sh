#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-4: stage V3 of the S6-4 verification matrix. Reads real data: the
# real initial artifact (E1), frame_order of the 18 validation videos (E2), the
# three selected H5 and the fixed S5-18 checkpoint (E3). A separate approval;
# refuses to start without CONFIRM_S5_19_V3=1. Needs the summaries of the V1 and
# V2 runs the management chat accepted, whose ids and hashes are in
# checks/real_h5/s5_19_real_pins.json, and the digest of that file fixed by the
# approval record (never computed here). Run with the GPU to itself.
#
#   CONFIRM_S5_19_V3=1 S5_19_V1_SUMMARY=<summary.json> S5_19_V2_SUMMARY=<summary.json> \
#     S5_19_APPROVED_PINS_SHA256=<from the approval> \
#     bash checks/real_h5/check_stage5_s5_19_v3.sh; echo "exit=$?"
#
# Shared  : ../.tmp/s5_19_verify/v3_runs/<UTC>/ (enumerated values only)
# Private : /mnt/data/3d_projects/stage5_private_work/s5_19_v3/<UTC>/
#
# Exit 0 = every required case passed (still not the acceptance), 4 = collected,
#      not all passed, 2 = collection incomplete or could not run. A failure is
#      reported, not repeated: no threshold or expectation changes.
# ------------------------------------------------------------

if [[ "${CONFIRM_S5_19_V3:-}" != "1" ]]; then
  echo "Refusing to start: set CONFIRM_S5_19_V3=1 (reads real data; needs its own approval)." >&2
  exit 2
fi
V1_SUMMARY="${S5_19_V1_SUMMARY:-}"
V2_SUMMARY="${S5_19_V2_SUMMARY:-}"
if [[ -z "${V1_SUMMARY}" || -z "${V2_SUMMARY}" ]]; then
  echo "Refusing to start: set S5_19_V1_SUMMARY and S5_19_V2_SUMMARY." >&2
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

# Same library setup as V2.
CONDA_DIR="${CONDA_PREFIX:-$(dirname "$(dirname "${PYTHON}")")}"
if ! TORCH_LIB="$("${PYTHON}" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent / "lib")' 2>/dev/null)"; then
  echo "torch_unavailable" >&2
  exit 2
fi

child_env=("CONDA_PREFIX=${CONDA_DIR}" "CUDA_HOME=${CONDA_DIR}" "TORCH_CUDA_ARCH_LIST=12.0"
  "LD_LIBRARY_PATH=${TORCH_LIB}:${CONDA_DIR}/lib:${CONDA_DIR}/lib64:${LD_LIBRARY_PATH:-}")
for name in PATH HOME USER LOGNAME LANG LC_ALL LC_CTYPE TERM CUDA_VISIBLE_DEVICES; do
  if [[ -n "${!name+x}" ]]; then child_env+=("${name}=${!name}"); fi
done
# env -i: no input, rule or limit can be redirected by environment. The process prints fixed lines only.
exec env -i "${child_env[@]}" "${PYTHON}" checks/real_h5/check_stage5_s5_19_v3.py \
  --v1_summary "${V1_SUMMARY}" --v2_summary "${V2_SUMMARY}" --approved_pins_sha256 "${APPROVED_PINS}" 2>/dev/null
