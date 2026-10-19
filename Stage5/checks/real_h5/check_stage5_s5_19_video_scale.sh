#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# S5-19-0 R-1: video-level window scale statistics (aggregate only, CPU).
# Verifies the pinned split contract and role lists before opening any H5,
# then reads only point_cloud/frame_order of train_core_144 / validation_18.
# Prints one aggregate JSON on stdout; writes no files. Exit 0 = ok,
# 2 = error, 3 = needs_review. Share stdout only, never raw stderr.
#
# Write to a NEW dedicated file (noclobber: refuses to overwrite an existing result).
# Never tee into ../.tmp/log.txt; keep each run's JSON as its own preserved original.
#   OUT=../.tmp/s5_19_0_codex_static_handoff_20261013/stage5_s5_19_0_r1_video_scale_result_<UTC>.json
#   bash -o pipefail -C -c 'bash checks/real_h5/check_stage5_s5_19_video_scale.sh > "$1"' _ "$OUT"; echo "exit=$?"; sha256sum "$OUT"
# ------------------------------------------------------------

STAGE5_DIR="${STAGE5_DIR:-/mnt/data/3d_projects/models/Stage5}"
PYTHON="${PYTHON:-/home/kodaira/anaconda3/envs/dualtrack311/bin/python}"

# Startup failures are reported by fixed code only, without environment paths.
if ! cd "${STAGE5_DIR}" 2>/dev/null; then
  echo '{"check": "s5_19_0_r1_video_scale", "status": "error", "error_code": "stage5_dir_unavailable"}'
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo '{"check": "s5_19_0_r1_video_scale", "status": "error", "error_code": "python_unavailable"}'
  exit 2
fi

"${PYTHON}" checks/real_h5/check_stage5_s5_19_video_scale.py
