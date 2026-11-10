#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-9 phase 2 (report 283, 284): the nine formal runs of seed 42 that phase 1 left at the end of epoch 1, each
# resumed to epoch 20 in the fixed order, one run after the other (Policy 7.5.2-2). Runs the unchanged training launcher
# of the fixed source revision; needs its own approval and is run once.
#
#   phase2 --approved <64 hex>     the approved digest of the filled pins (no default, never derived here)
#
# The steps:
#   gate     as phase 1 (the fixed source but the pins, J-1, V1 / V2 / V3 / E4 / A-CMP as accepted, the E4 record), and the
#            accepted phase-1 session with its nine extracts by hash (report 284.1, 284.4)
#   root     the run root holds exactly the nine run directories of phase 1, nothing else
#   each run in the order C0, C1-1, C2-1, C1-2, C2-2, C1-3, C2-3, C1-4, C2-4; the first that does not pass stops the
#            sequence and no later one is started:
#              before  the run is still exactly what phase 1 accepted: the phase-1 extract read again equals its extract
#                      in the accepted session, byte for byte (no other run, no epoch 1 made again); the time already
#                      used plus the remaining runs at the largest time seen so far (19 x 1575 s before the first) fits
#                      the approved 94.5 hours, else the sequence is held (report 284.4); disk, RAM, the GPU (P4).
#                      The time counted is the launcher's only (start to end and collection); the extract and the checks
#                      after it are measured and printed apart (report 288.3 P2-R2)
#              run     the launcher (MODE=resume, STOP_AFTER_EPOCH=20) in its own process group, limit 37800 s, then TERM
#                      and KILL after 60 s (report 284.6); its output goes to the PRIVATE log directory
#              check   the private records read by stage5_s5_19_s19_9_phase2_extract.py (enumerated fields only, no AP,
#                      no loss, no best epoch) and checked by stage5_s5_19_s19_9_phase2_check.py phase2_run: a002 resumed
#                      epoch 2 to 20 after a001, epoch 1 unchanged from phase 1, the chain, the fixed-epoch evaluations,
#                      run_complete and aux best, no resource_stops in any epoch
#              after   disk and RAM again
#   gate     again at the end; no automatic move to phase 3
#
# Shared: a NEW session directory ../.tmp/s5_19_s19_9/<UTC>_phase2/ (read-only and hashed on every exit). Private:
# the training output under RUN_ROOT and the launcher logs under LOG_ROOT/<session name>/. No automatic rerun, no
# restart, no resume within an epoch, no deletion, no change of a limit, a threshold or the training contract.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_run.sh phase2 --approved <digest> > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# The constants below are fixed; nothing (environment, option) replaces them. The synthetic check of this script
# (stage5_s5_19_s19_9_phase2_run_test.sh) runs a COPY in which only named lines differ, and checks that.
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
RUN_LIMIT_SECONDS=37800  # 10.5 hours per run (report 284.6)
GRACE_SECONDS=60
BUDGET_SECONDS=340200   # 94.5 hours, the phase-2 budget the user consented to (report 284.6)
FIRST_ESTIMATE_SECONDS=29925   # 19 epochs x 1575 s, the largest epoch of phase 1 (report 283.2)
DISK_MIN_BYTES=20000000000   # decimal, report 275.2 P4
RAM_MIN_PERCENT=20
PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)
SEED=42
E4_RUN_ID="20261109T200158Z"
LIST="../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256"
CHECK8="../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
CHECK9="../docs/stage5/s5-19/stage5_s5_19_s19_9_check.py"
EXTRACT="../docs/stage5/s5-19/stage5_s5_19_s19_9_extract.py"
CHECK10="../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_check.py"
EXTRACT2="../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_extract.py"
PHASE1_SESSION="../.tmp/s5_19_s19_9/20261110T050843Z_phase1"   # accepted (report 284.1)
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
[[ "${MODE}" == "phase2" && "$#" == "3" && "${2:-}" == "--approved" ]] && APPROVED="$3"
if [[ "${MODE}" != "phase2" ]] || ! [[ "${APPROVED}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Refusing to start: phase2 --approved <64 hex digits of the approved pins> (no default)"; exit 2
fi

SESSION=""
SAMPLER=""
RUN_HEAD=""
USED_SECONDS=0
ESTIMATE_SECONDS="${FIRST_ESTIMATE_SECONDS}"
LAUNCHER_END=""
PRIVATE_LOGS=""
PRIVATE_ERR="/dev/null"

# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
git_() { git --no-optional-locks "$@"; }
check8() { "${P}" -I "${CHECK8}" "$@"; }
check9() { "${P}" -I "${CHECK9}" "$@"; }
check10() { "${P}" -I "${CHECK10}" "$@"; }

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

SESSION="../.tmp/s5_19_s19_9/$(date -u +%Y%m%dT%H%M%SZ)_phase2"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }
PRIVATE_LOGS="${LOG_ROOT}/$(basename "${SESSION}")"
# an error message of these names a private path: it is not printed (report 278.2 P1-B)
mkdir -p -m 700 "${LOG_ROOT}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log root"; }
mkdir -m 700 "${PRIVATE_LOGS}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log directory, or it exists"; }
PRIVATE_ERR="${PRIVATE_LOGS}/stderr_DO_NOT_SHARE.txt"   # the error output of every step that reads a private path

echo "== S19-9 session ${SESSION} (phase2)"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "approved pins digest (as given): ${APPROVED}"
echo "limits: ${RUN_LIMIT_SECONDS} s per run, then TERM and KILL after ${GRACE_SECONDS} s; budget ${BUDGET_SECONDS} s; disk >= ${DISK_MIN_BYTES} bytes free; RAM available >= ${RAM_MIN_PERCENT} %"
sha256sum "${SELF}" "${LIB}" "${LIB7}" "${CHECK8}" "${CHECK9}" "${EXTRACT}" "${CHECK10}" "${EXTRACT2}" "${E4_RECORD}" \
  "${CHECK6}" "${CHECK7}" \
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
  check10 phase1_baseline --session "${PHASE1_SESSION}" || fail "gate ${tag}: the accepted phase-1 session"
  echo "gate ${tag}: HEAD ${head}, clean, sources as allowed, environment as J-1, V1 V2 V3 E4 A-CMP phase-1 as accepted"
}

resources_ok() {  # $1 = label; on the run root (report 275.2 P4)
  resources_record "${RUN_ROOT}" > "${SESSION}/resources_$1.txt" 2>> "${PRIVATE_ERR}" || return 1
  check9 resources --record "${SESSION}/resources_$1.txt" --disk-min "${DISK_MIN_BYTES}" --ram-min-percent "${RAM_MIN_PERCENT}"
}

check_phase2() {  # CHECK_FN of s8_stage: the private records, read by the phase-2 extract, then the shared check
  local name="$1"
  LAUNCHER_END="$(date +%s)"   # s8_stage calls this right after the launcher ended (report 288.3 P2-R2)
  "${P}" -I "${EXTRACT2}" --run-root "${RUN_ROOT}" --preset "${name}" --seed "${SEED}" > "${SESSION}/run_${name}.json" \
    2>> "${PRIVATE_ERR}"
  check10 phase2_run --extract "${SESSION}/run_${name}.json" --preset "${name}" --approved "${APPROVED}" \
    --head "${RUN_HEAD}" --limit-seconds "${RUN_LIMIT_SECONDS}" --session "${PHASE1_SESSION}"
}

phase2_stage() {  # STAGE_FN of s8_in_order
  local name="$1" rc t0 t1 remaining launcher
  if [[ ! -d "${RUN_ROOT}/s519_${name}_seed${SEED}" ]]; then S8_WHY="run_directory_missing"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  # still exactly what phase 1 accepted (report 284.4)
  "${P}" -I "${EXTRACT}" --run-root "${RUN_ROOT}" --preset "${name}" --seed "${SEED}" > "${SESSION}/before_${name}.json" \
    2>> "${PRIVATE_ERR}"
  if ! check10 untouched --extract "${SESSION}/before_${name}.json" --preset "${name}" --session "${PHASE1_SESSION}"; then
    S8_WHY="not_the_accepted_phase1_run"; echo "${name}: not started (${S8_WHY})"; return 1
  fi
  remaining=$(( ${#PRESETS[@]} - ${#S8_STARTED[@]} + 1 ))
  if ! check10 budget --used "${USED_SECONDS}" --remaining-runs "${remaining}" --estimate "${ESTIMATE_SECONDS}" \
      --budget "${BUDGET_SECONDS}"; then
    S8_WHY="budget_projection_exceeded"; echo "${name}: not started (${S8_WHY}); held for a decision"; return 1
  fi
  if ! resources_ok "before_${name}"; then S8_WHY="resources_before"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  gpu_record > "${SESSION}/gpu_before_${name}.txt" 2>&1
  if ! check8 gpu --record "${SESSION}/gpu_before_${name}.txt"; then S8_WHY="gpu_not_to_itself"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  LAUNCHER_END=""
  t0="$(date +%s)"
  s8_stage "${name}" "${PRIVATE_LOGS}/${name}.log" "${RUN_LIMIT_SECONDS}" "${GRACE_SECONDS}" check_phase2 \
    env -i "${S7_ENV[@]}" "PRESET=${name}" "SEED=${SEED}" "RUN_ROOT=${RUN_ROOT}" MODE=resume STOP_AFTER_EPOCH=20 \
    "INPUT_CHECK_RECORD=${INPUT_CHECK_RECORD}" "APPROVED_PINS_SHA256=${APPROVED}" CONFIRM=1 bash train_stage5_s5_19.sh
  rc=$?
  t1="$(date +%s)"
  # the budget counts the launcher only (start to its end and collection); the extract and checks after it are apart
  # (report 284.6, 288.3). Without a check (time limit, interruption) the stage is the launcher.
  launcher=$(( ${LAUNCHER_END:-${t1}} - t0 ))
  USED_SECONDS=$(( USED_SECONDS + launcher ))
  (( launcher > ESTIMATE_SECONDS )) && ESTIMATE_SECONDS="${launcher}"
  echo "${name}: launcher ${launcher} s, extract and checks $(( t1 - ${LAUNCHER_END:-${t1}} )) s; launcher time used ${USED_SECONDS} s of ${BUDGET_SECONDS} s"
  if [[ "${rc}" != "0" ]]; then echo "${name}: not passed (${S8_WHY})"; return 1; fi
  if ! resources_ok "after_${name}"; then S8_WHY="resources_after"; echo "${name}: stopped after its run (${S8_WHY})"; return 1; fi
  return 0
}

gate start
# the run root holds exactly the nine runs of phase 1 (report 284.4); nothing is removed or replaced
want_dirs="$(for p in "${PRESETS[@]}"; do echo "s519_${p}_seed${SEED}"; done | sort | tr '\n' ' ')"
[[ -d "${RUN_ROOT}" && "$(ls -A "${RUN_ROOT}" 2>> "${PRIVATE_ERR}" | sort | tr '\n' ' ')" == "${want_dirs}" ]] \
  || fail "the run root does not hold exactly the nine phase-1 runs; nothing was started"
setsid bash -c 'while true; do
    echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
    sleep 60
  done' > "${SESSION}/gpu_samples.txt" 2>&1 < /dev/null &
SAMPLER=$!
if ! s8_in_order phase2_stage "${PRESETS[@]}"; then
  fail "${S8_STOPPED_AT}: ${S8_WHY}; started: ${S8_STARTED[*]} (no later run was started); the records are kept as they are"
fi
s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; SAMPLER=""
gate end
echo "== S19-9 phase2: every run, its check and both gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
