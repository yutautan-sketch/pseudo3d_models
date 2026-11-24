#!/usr/bin/env bash
# S5-19 geometry memo, VB-G3: the limited real-data check (memo plan v7 3.2; reports 329-331). Run ONCE, after the
# approval (P4), from the repository root on the real machine, never while another GPU job runs:
#   PY=<env python> VBG12_AGGREGATE=.tmp/s5_19_speed/vbg1/<UTC>/aggregate.json \
#     bash docs/stage5/s5-19/stage5_s5_19_memo_v3_run.sh
# Gates here: clean tree, no GPU compute process, the current environment equal to J-1 (rb_env_gate). The parent
# (check_stage5_s5_19_memo_v3.py) then checks the approved pins with the formal V1 / V2 runs, V3's frozen selection
# and the passed VB-G1/G2 aggregate, and runs one supervised child per preset. The whole parent runs under `timeout`
# (TERM at TOTAL_SECONDS, KILL GRACE_SECONDS later): the 3 h of VB-G3, inside the approved 8 GPU hours.
set -euo pipefail

TOTAL_SECONDS=10800
GRACE_SECONDS=60
APPROVED_PINS_SHA256="7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690"   # report 242.5
V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261108T153247Z/summary.json"
V2_SUMMARY="../.tmp/s5_19_verify/v2_runs/20261109T015726Z/summary.json"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
REL="${HERE#"$ROOT"/}"
: "${PY:?set PY to the environment python}"
: "${VBG12_AGGREGATE:?set VBG12_AGGREGATE to the aggregate.json of the passed VB-G1/G2 run}"
VERIFIER="Stage5/checks/real_h5/check_stage5_s5_19_memo_v3.py"
LIBRARY="$REL/stage5_s5_19_rb_lib.sh"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ENV_DIR=".tmp/s5_19_speed/vbg3_env"

echo "== memo VB-G3 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "HEAD $(git rev-parse HEAD)"
sha256sum "$VERIFIER" "$REL/stage5_s5_19_memo_v3_run.sh" "$LIBRARY" Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py \
  Stage5/stage5/s519/geometry_memo.py "$VBG12_AGGREGATE"
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "refused: the work tree is not clean"; git status --short; exit 3
fi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || echo query_failed)" ]; then
  echo "refused: a GPU compute process is present or nvidia-smi failed"; exit 3
fi
mkdir -p "$ENV_DIR"
[ ! -e "$ENV_DIR/$STAMP.txt" ] || { echo "refused: $ENV_DIR/$STAMP.txt exists"; exit 3; }
# shellcheck source=/dev/null
source "$LIBRARY" || { echo "refused: cannot read $LIBRARY"; exit 3; }
rb_env_gate "$ENV_DIR/$STAMP.txt" || { echo "refused: the environment differs from J-1 (report 330.2)"; exit 3; }

START="$(date -u +%s)"
RC=0
(cd Stage5 && timeout --kill-after="${GRACE_SECONDS}s" "${TOTAL_SECONDS}s" env CUDA_VISIBLE_DEVICES=0 "$PY" \
   checks/real_h5/check_stage5_s5_19_memo_v3.py --approved_pins_sha256 "$APPROVED_PINS_SHA256" \
   --v1_summary "$V1_SUMMARY" --v2_summary "$V2_SUMMARY" --vbg12_aggregate "../$VBG12_AGGREGATE") || RC=$?
echo "launcher seconds $(( $(date -u +%s) - START )) of ${TOTAL_SECONDS}"
LAST="$(ls -d .tmp/s5_19_speed/vbg3/*/ 2>/dev/null | tail -n 1)"
[ -n "$LAST" ] && sha256sum "$LAST"* 2>/dev/null || true
echo "shared directory: ${LAST:-none}"
echo "exit=$RC"
exit "$RC"
