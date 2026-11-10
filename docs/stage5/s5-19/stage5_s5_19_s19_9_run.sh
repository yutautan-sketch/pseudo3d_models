#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-9 phase 1 (report 274, 275): the formal runs of seed 42, the nine conditions in the fixed order, each to
# the end of its epoch 1 (Policy 7.5.2-1). Runs the unchanged training launcher of the fixed source revision; needs
# its own approval and is run once.
#
#   phase1 --approved <64 hex>     the approved digest of the filled pins (no default, never derived here)
#
# The steps:
#   gate     as the e4 mode of S19-8 (HEAD unchanged, clean, Stage5 = the fixed revision but the pins, the 97 other
#            listed hashes, the pins = the digest, J-1, the formal V1 / V2 / V3), and the accepted E4 run, its final
#            record by hash (stage5_s5_19_s19_8_e4_record.py), the formal A-CMP run (report 273.3, 275.3)
#   root     the run root does not exist or is empty (report 275.1 K10-1); nothing is removed when it is not
#   each run in the order C0, C1-1, C2-1, C1-2, C2-2, C1-3, C2-3, C1-4, C2-4; the first that does not pass stops the
#            sequence and no later one is started (S19-8 s8_in_order):
#              before  its logical run directory does not exist; disk >= 20,000,000,000 bytes free on the run root
#                      and RAM available / total >= 0.20; the GPU to itself (report 275.2 P4)
#              run     the launcher (MODE=new, STOP_AFTER_EPOCH=1) in its own process group, limit 5400 s, then TERM
#                      and KILL after 60 s (report 275.5); its output goes to the PRIVATE log directory (P2)
#              check   the private records read by stage5_s5_19_s19_9_extract.py (enumerated fields only, no metric)
#                      and checked by stage5_s5_19_s19_9_check.py phase1_run: epoch 1 complete, bound to its files,
#                      the E4 record, the pins, no resource_stops (P1, P3)
#              after   disk and RAM again (P4)
#   gate     again at the end
#
# Shared: a NEW session directory ../.tmp/s5_19_s19_9/<UTC>_phase1/ (read-only and hashed on every exit). Private:
# the training output under RUN_ROOT and the launcher logs under LOG_ROOT/<session name>/. No automatic rerun, no
# deletion, no change of a limit, a threshold or the training contract.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_9_run.sh phase1 --approved <digest> > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# The constants below are fixed; nothing (environment, option) replaces them. The synthetic check of this script
# (stage5_s5_19_s19_9_run_test.sh) runs a COPY in which only named lines differ, and checks that.
#
# Exit 0 = every run, its check and both gates passed (still not the acceptance); 1 = stopped ("STOP: ..." says
# where); 2 = the arguments were refused, nothing was started.
# ------------------------------------------------------------
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "${SELF}")"
LIB="${HERE}/stage5_s5_19_s19_8_lib.sh"
STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
RUN_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_formal"
LOG_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_formal_logs"
RUN_LIMIT_SECONDS=5400  # 90 minutes per run (report 275.5)
GRACE_SECONDS=60
DISK_MIN_BYTES=20000000000   # decimal, report 275.2 P4
RAM_MIN_PERCENT=20
PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)
SEED=42
E4_RUN_ID="20261109T200158Z"
LIST="../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256"
CHECK8="../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
CHECK9="../docs/stage5/s5-19/stage5_s5_19_s19_9_check.py"
EXTRACT="../docs/stage5/s5-19/stage5_s5_19_s19_9_extract.py"
E4_RECORD="../docs/stage5/s5-19/stage5_s5_19_s19_8_e4_record.py"
CHECK6="../docs/stage5/s5-19/stage5_s5_19_s19_6_check.py"
CHECK7="../docs/stage5/s5-19/stage5_s5_19_s19_7_check.py"
LIB7="../docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh"
BASELINE="../.tmp/log_261108_s216_j1.log"
V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261108T153247Z/summary.json"
V2_SUMMARY="../.tmp/s5_19_verify/v2_runs/20261109T015726Z/summary.json"
V3_SUMMARY="../.tmp/s5_19_verify/v3_runs/20261109T173211Z/summary.json"
E4_SUMMARY="../.tmp/s5_19_verify/input_check/20261109T200158Z/summary.json"
ACMP_SUMMARY="../.tmp/s5_19_verify/acmp_runs/20261108T153030Z/summary.json"
PINS="checks/real_h5/s5_19_real_pins.json"
INPUT_CHECK_RECORD="/mnt/data/3d_projects/stage5_private_work/s5_19_v3/20261109T200158Z/e4/input_check_record_DO_NOT_SHARE.json"

MODE="${1:-}"
APPROVED=""
[[ "${MODE}" == "phase1" && "$#" == "3" && "${2:-}" == "--approved" ]] && APPROVED="$3"
if [[ "${MODE}" != "phase1" ]] || ! [[ "${APPROVED}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Refusing to start: phase1 --approved <64 hex digits of the approved pins> (no default)"; exit 2
fi

SESSION=""
SAMPLER=""
RUN_HEAD=""
PRIVATE_LOGS=""
PRIVATE_ERR="/dev/null"

# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
git_() { git --no-optional-locks "$@"; }
check8() { "${P}" -I "${CHECK8}" "$@"; }
check9() { "${P}" -I "${CHECK9}" "$@"; }

finish() {
  local rc=$?
  trap - EXIT INT TERM HUP
  if [[ -n "${S7_PID}" ]]; then echo "stopping the launcher group ${S7_PID}: left $(s7_stop "${S7_PID}" "${GRACE_SECONDS}")"; fi
  if [[ -n "${SAMPLER}" ]]; then s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; fi
  if [[ -n "${PRIVATE_LOGS}" && -d "${PRIVATE_LOGS}" ]]; then chmod -R a-w "${PRIVATE_LOGS}" 2>/dev/null; fi
  if [[ -n "${SESSION}" && -d "${SESSION}" ]]; then
    chmod -R a-w "${SESSION}" || echo "WARNING: the session could not be made read-only"
    echo "== session files ($(date -u +%Y-%m-%dT%H:%M:%SZ), exit ${rc})"
    find "${SESSION}" -type f | sort | xargs -r sha256sum || echo "WARNING: hashing the session failed"
  fi
  exit "${rc}"
}
on_signal() {
  echo "STOP: interrupted by ${1} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  S7_INTERRUPTED=1
  [[ "${S8_IN_WAIT}" == "1" ]] || exit 1
}
trap finish EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

cd "${STAGE5_DIR_FIXED}" || fail "stage5_dir_unavailable"
[[ -x "${P}" ]] || fail "python_unavailable"
for tool in setsid ps awk comm df nvidia-smi; do command -v "${tool}" > /dev/null || fail "${tool}_unavailable"; done

SESSION="../.tmp/s5_19_s19_9/$(date -u +%Y%m%dT%H%M%SZ)_phase1"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }
PRIVATE_LOGS="${LOG_ROOT}/$(basename "${SESSION}")"
# an error message of these names a private path: it is not printed (report 278.2 P1-B)
mkdir -p -m 700 "${LOG_ROOT}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log root"; }
mkdir -m 700 "${PRIVATE_LOGS}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log directory, or it exists"; }
PRIVATE_ERR="${PRIVATE_LOGS}/stderr_DO_NOT_SHARE.txt"   # the error output of every step that reads a private path

echo "== S19-9 session ${SESSION} (phase1)"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "approved pins digest (as given): ${APPROVED}"
echo "limits: ${RUN_LIMIT_SECONDS} s per run, then TERM and KILL after ${GRACE_SECONDS} s; disk >= ${DISK_MIN_BYTES} bytes free; RAM available >= ${RAM_MIN_PERCENT} %"
sha256sum "${SELF}" "${LIB}" "${LIB7}" "${CHECK8}" "${CHECK9}" "${EXTRACT}" "${E4_RECORD}" "${CHECK6}" "${CHECK7}" \
  "${BASELINE}" "${V1_SUMMARY}" "${V2_SUMMARY}" "${V3_SUMMARY}" "${E4_SUMMARY}" "${ACMP_SUMMARY}" "${PINS}" \
  train_stage5_s5_19.sh train_stage5_s5_19.py || fail "cannot hash the tools, records or pins"
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "fixed source revision ${FIXED}"
echo "run revision (HEAD)   ${RUN_HEAD}"

s7_inherited > "${SESSION}/inherited_env.txt" || fail "inherited environment record"
s7_child_env "${P}" "${STAGE5_DIR_FIXED}" > "${SESSION}/child_env_refused.txt" || { cat "${SESSION}/child_env_refused.txt"; fail "child environment"; }
env -i "${S7_ENV[@]}" env | sort > "${SESSION}/child_env.txt" || fail "child environment record"
echo "child environment: $(cut -d= -f1 "${SESSION}/child_env.txt" | tr '\n' ' ')"

env_record() {
  echo "== PointNeXt"
  git_ -C external/PointNeXt rev-parse HEAD || return 1
  git_ -C external/PointNeXt ls-tree HEAD openpoints || return 1
  git_ -C external/PointNeXt status --short || return 1
  echo "(end)"
  echo "== OpenPoints"
  git_ -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}" || return 1
  git_ -C external/PointNeXt/openpoints status --short || return 1
  echo "(end)"
  echo "== python, torch, openpoints, native"
  env -i "${S7_ENV[@]}" CUDA_VISIBLE_DEVICES="" "${P}" - <<"EOF" || return 1
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import torch
import openpoints
import pointnet2_batch_cuda as native
print("python", sys.executable, sys.version.split()[0])
print("torch", torch.__version__, torch.__file__, "cuda_build", torch.version.cuda)
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
  echo "== done"
}
gpu_record() {
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv || return 1
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv || return 1
}
resources_record() {  # $1 = the directory whose file system is checked; numbers only, no path
  local avail
  avail="$(df -B1 --output=avail "$1" | tail -n 1 | tr -d ' ')" || return 1
  echo "disk_available_bytes=${avail}"
  awk '$1 == "MemTotal:" { print "ram_total_kib=" $2 } $1 == "MemAvailable:" { print "ram_available_kib=" $2 }' /proc/meminfo
}

gate() {
  local tag="$1" d="${SESSION}/gate_$1" head
  mkdir "${d}" || fail "gate ${tag}: cannot create ${d}"
  echo "== gate ${tag}: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  head="$(git_ rev-parse HEAD)" || fail "gate ${tag}: rev-parse HEAD"
  [[ "${head}" == "${RUN_HEAD}" ]] || fail "gate ${tag}: HEAD changed to ${head}"
  git_ merge-base --is-ancestor "${FIXED}" HEAD || fail "gate ${tag}: fixed revision is not an ancestor"
  git_ diff --relative --name-only "${FIXED}" HEAD -- . > "${d}/stage5_diff.txt" || fail "gate ${tag}: git diff"
  check8 stage5_diff --record "${d}/stage5_diff.txt" --mode e4 || fail "gate ${tag}: Stage5 differs from the fixed revision beyond the pins"
  git_ status --porcelain --untracked-files=all > "${d}/status.txt" || fail "gate ${tag}: git status"
  if [[ -s "${d}/status.txt" ]]; then cat "${d}/status.txt"; fail "gate ${tag}: not clean"; fi
  check8 candidates_pins --approved "${APPROVED}" || fail "gate ${tag}: candidates other than the pins, or the pins digest"
  check8 pins --file "${PINS}" --approved "${APPROVED}" || fail "gate ${tag}: the filled pins"
  env_record > "${d}/env.txt" 2>&1 || { cat "${d}/env.txt"; fail "gate ${tag}: environment record"; }
  check8 env --record "${d}/env.txt" --baseline "${BASELINE}" || fail "gate ${tag}: environment differs"
  check8 v1 --summary "${V1_SUMMARY}" || fail "gate ${tag}: formal V1 summary"
  check8 v2 --summary "${V2_SUMMARY}" || fail "gate ${tag}: formal V2 summary"
  check8 v3_accepted --summary "${V3_SUMMARY}" || fail "gate ${tag}: the formal V3 run"
  check9 e4_accepted --summary "${E4_SUMMARY}" || fail "gate ${tag}: the accepted E4 run"
  "${P}" -I "${E4_RECORD}" --run "${E4_RUN_ID}" > "${d}/e4_record.json" 2>> "${PRIVATE_ERR}"
  check9 e4_record --output "${d}/e4_record.json" || fail "gate ${tag}: the final input_check record"
  check9 acmp_accepted --summary "${ACMP_SUMMARY}" || fail "gate ${tag}: the formal A-CMP run"
  echo "gate ${tag}: HEAD ${head}, clean, sources as allowed, environment as J-1, V1 V2 V3 E4 A-CMP as accepted"
}

resources_ok() {  # $1 = label; on the run root (report 275.2 P4)
  resources_record "${RUN_ROOT}" > "${SESSION}/resources_$1.txt" 2>> "${PRIVATE_ERR}" || return 1
  check9 resources --record "${SESSION}/resources_$1.txt" --disk-min "${DISK_MIN_BYTES}" --ram-min-percent "${RAM_MIN_PERCENT}"
}

check_phase1() {  # CHECK_FN of s8_stage: the private records, read by the extract, then the shared check
  local name="$1"
  "${P}" -I "${EXTRACT}" --run-root "${RUN_ROOT}" --preset "${name}" --seed "${SEED}" > "${SESSION}/run_${name}.json" \
    2>> "${PRIVATE_ERR}"
  check9 phase1_run --extract "${SESSION}/run_${name}.json" --preset "${name}" --approved "${APPROVED}" \
    --head "${RUN_HEAD}" --limit-seconds "${RUN_LIMIT_SECONDS}"
}

phase1_stage() {  # STAGE_FN of s8_in_order
  local name="$1" rc
  if [[ -e "${RUN_ROOT}/s519_${name}_seed${SEED}" ]]; then S8_WHY="run_directory_exists"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  if ! resources_ok "before_${name}"; then S8_WHY="resources_before"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  gpu_record > "${SESSION}/gpu_before_${name}.txt" 2>&1
  if ! check8 gpu --record "${SESSION}/gpu_before_${name}.txt"; then S8_WHY="gpu_not_to_itself"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  s8_stage "${name}" "${PRIVATE_LOGS}/${name}.log" "${RUN_LIMIT_SECONDS}" "${GRACE_SECONDS}" check_phase1 \
    env -i "${S7_ENV[@]}" "PRESET=${name}" "SEED=${SEED}" "RUN_ROOT=${RUN_ROOT}" MODE=new STOP_AFTER_EPOCH=1 \
    "INPUT_CHECK_RECORD=${INPUT_CHECK_RECORD}" "APPROVED_PINS_SHA256=${APPROVED}" CONFIRM=1 bash train_stage5_s5_19.sh
  rc=$?
  if [[ "${rc}" != "0" ]]; then echo "${name}: not passed (${S8_WHY})"; return 1; fi
  if ! resources_ok "after_${name}"; then S8_WHY="resources_after"; echo "${name}: stopped after its run (${S8_WHY})"; return 1; fi
  return 0
}

gate start
# the run root: absent or empty before the first run; nothing is removed or replaced (report 275.1 K10-1)
if [[ -e "${RUN_ROOT}" ]]; then
  [[ -d "${RUN_ROOT}" && -z "$(ls -A "${RUN_ROOT}" 2>> "${PRIVATE_ERR}")" ]] \
    || fail "the run root is not empty; nothing was started or removed"
else
  resources_record "$(dirname "${RUN_ROOT}")" > "${SESSION}/resources_parent.txt" 2>> "${PRIVATE_ERR}" \
    || fail "disk record of the parent of the run root"
  check9 resources --record "${SESSION}/resources_parent.txt" --disk-min "${DISK_MIN_BYTES}" \
    --ram-min-percent "${RAM_MIN_PERCENT}" || fail "resources of the parent of the run root"
  mkdir -m 700 "${RUN_ROOT}" 2>> "${PRIVATE_ERR}" || fail "cannot create the run root"
fi
setsid bash -c 'while true; do
    echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
    sleep 60
  done' > "${SESSION}/gpu_samples.txt" 2>&1 < /dev/null &
SAMPLER=$!
if ! s8_in_order phase1_stage "${PRESETS[@]}"; then
  fail "${S8_STOPPED_AT}: ${S8_WHY}; started: ${S8_STARTED[*]} (no later run was started); the records are kept as they are"
fi
s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; SAMPLER=""
gate end
echo "== S19-9 phase1: every run, its check and both gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
