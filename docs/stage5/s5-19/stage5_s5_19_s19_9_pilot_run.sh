#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-9 parallel pilot P1 (pilot plan v3; report 289, 292, 294): C0 and C2-3, seed 42, each new to the end of
# epoch 1, first one after the other (the sequential baseline), then both at once on the same GPU (two independent
# processes). Runs the unchanged training launcher of the fixed source revision into a PRIVATE pilot root apart from
# the formal runs; needs its own approval.
#
#   pilot --approved <64 hex>                              sequential baseline, then the two in parallel
#   retry_parallel --approved <64 hex> --baseline <session>
#                                  the one limited retry of the parallel part only (plan §6): allowed only when the
#                                  baseline's verdict is invalid by an external GPU process or a monitor failure during
#                                  its parallel part, its sequential part valid, the same HEAD, within 6 hours, and no
#                                  retry of that baseline exists (stage5_s5_19_s19_9_pilot_check.py retry_allowed)
#
# The steps:
#   gate      as phase 1 of S19-9 (the fixed source but the pins, J-1, V1 / V2 / V3 / E4 / A-CMP as accepted, the E4
#             record), at the start and at the end
#   roots     a NEW private pilot root <PILOT_ROOT>/<session>/{sequential,parallel}; the formal run root is not touched
#   monitor   every 5 s while launchers run (report 294.3 PP2-C, plan §4, §7): the GPU device (used, total, use) and
#             its compute processes, each of which must belong to a process group this script started (else an
#             external GPU process; a process that cannot be matched, or a failing nvidia-smi, is a monitor failure);
#             RAM, CPU, the I/O of the pilot root's device and of the owned processes, and each GPU process (PID, group,
#             MiB). The owned groups are read after the GPU list, and a launcher reaches the GPU only after its group was
#             registered (a start handshake); a group that ended is no longer allowed (report 298.2). A failing query is
#             a monitor failure, a process that left the list between two queries is not. The owned process groups are
#             stopped when the device is over 90 % or RAM available under 20 %, on an external process, or on a monitor
#             failure: TERM to all at once, KILL after one common 60 s deadline to those left (report 298.3); nothing
#             else is touched. Detection, TERM, KILL and collection are recorded in stops.txt
#   launch    each launcher in its own process group, limit 5400 s, TERM and KILL after 60 s; the launcher interval is
#             start to end and collection, recorded apart from the extract and checks after it (report 288.3, PP-R3).
#             Sequential: C0, then C2-3 (not started if C0 did not pass). Parallel: both at once; when one fails, is
#             stopped or reaches the limit, the other is stopped too. The launchers' output goes to the PRIVATE log
#   checks    each run read by the phase-1 extract and checked by phase1_run; the private comparison
#             (stage5_s5_19_s19_9_pilot_compare.py: premises, numeric differences, estimated overlaps, independence);
#             the verdict (stage5_s5_19_s19_9_pilot_check.py)
#
# Shared: a NEW session ../.tmp/s5_19_s19_9_pilot/<UTC>_<mode>/ (read-only and hashed on every exit). No automatic
# rerun, no change of the number of processes, no deletion, no change of a limit or the training contract.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_9_pilot_run.sh pilot --approved <digest> > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# The constants below are fixed; nothing (environment, option) replaces them. The synthetic check of this script
# (stage5_s5_19_s19_9_pilot_run_test.sh) runs a COPY in which only named lines differ, and checks that.
#
# Exit 0 = every launcher, check and both gates passed and the verdict is written (whatever it says); 1 = stopped
# ("STOP: ..." says where; the verdict, if written, says invalid); 2 = the arguments were refused, nothing started.
# ------------------------------------------------------------
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "${SELF}")"
LIB="${HERE}/stage5_s5_19_s19_8_lib.sh"
STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
PILOT_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_pilot_parallel"
LOG_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_pilot_parallel_logs"
MEMINFO="/proc/meminfo"
RUN_LIMIT_SECONDS=5400  # 90 minutes per launcher (report 292.5)
GRACE_SECONDS=60
SAMPLE_SECONDS=5
GPU_MAX_PERCENT=90      # report 294.3 PP2-C: the criterion is the stop line
RAM_MIN_PERCENT=20
DISK_MIN_BYTES=20000000000
PILOT_PRESETS=(C0 C2-3)
SEED=42
E4_RUN_ID="20261109T200158Z"
SESSIONS_ROOT="../.tmp/s5_19_s19_9_pilot"
CHECK8="../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
CHECK9="../docs/stage5/s5-19/stage5_s5_19_s19_9_check.py"
CHECKP="../docs/stage5/s5-19/stage5_s5_19_s19_9_pilot_check.py"
EXTRACT="../docs/stage5/s5-19/stage5_s5_19_s19_9_extract.py"
COMPARE="../docs/stage5/s5-19/stage5_s5_19_s19_9_pilot_compare.py"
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
BASE_NAME=""
if [[ "${MODE}" == "pilot" && "$#" == "3" && "${2:-}" == "--approved" ]]; then
  APPROVED="$3"
elif [[ "${MODE}" == "retry_parallel" && "$#" == "5" && "${2:-}" == "--approved" && "${4:-}" == "--baseline" ]]; then
  APPROVED="$3"; BASE_NAME="$5"
fi
if ! [[ "${APPROVED}" =~ ^[0-9a-f]{64}$ ]] || { [[ "${MODE}" == "retry_parallel" ]] && ! [[ "${BASE_NAME}" =~ ^[0-9]{8}T[0-9]{6}Z_pilot$ ]]; }; then
  echo "Refusing to start: pilot --approved <64 hex> | retry_parallel --approved <64 hex> --baseline <UTC>_pilot (no default)"; exit 2
fi

SESSION=""
PRIVATE_LOGS=""
PRIVATE_ERR="/dev/null"
RUN_HEAD=""
MONITOR=""
PHASE="between"
STOP_FILE=""
OWNED_FILE=""
RUNNING_NAMES=()
RUNNING_PIDS=()
RUNNING_STARTS=()
LEFTOVER_PGIDS=()
STOP_COLLECTED=""
WHY=""

# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
git_() { git --no-optional-locks "$@"; }
check8() { "${P}" -I "${CHECK8}" "$@"; }
check9() { "${P}" -I "${CHECK9}" "$@"; }
checkp() { "${P}" -I "${CHECKP}" "$@"; }

name_of() { awk -v g="$1" '$1 == g { print $3; exit }' "${OWNED_FILE}" 2>/dev/null; }
owned_add() {  # PGID NAME -> "pgid phase name registered ended|-", replaced as a whole (the monitor never reads a part)
  { cat "${OWNED_FILE}"; echo "$1 ${PHASE} $2 $(date +%s) -"; } > "${OWNED_FILE}.tmp" && mv "${OWNED_FILE}.tmp" "${OWNED_FILE}"
}
owned_end() {  # the group ended at this second: from then on its processes are not allowed on the GPU
  awk -v g="$1" -v t="$(date +%s)" '$1 == g && $5 == "-" { $5 = t } { print }' "${OWNED_FILE}" > "${OWNED_FILE}.tmp" \
    && mv "${OWNED_FILE}.tmp" "${OWNED_FILE}"
}
stop_groups() {  # WHY PGID...: TERM to every given owned group at once, then KILL after ONE common deadline to the
                 # groups still alive, then their collection (report 298.3). Only groups this script started.
  local why="$1" g left="" kill_at="-" detected term collected still
  shift
  [[ "$#" -gt 0 ]] || return 0
  detected="$(date +%s)"
  for g in "$@"; do kill -TERM -- "-${g}" 2>/dev/null; done
  term="$(date +%s)"
  while (( $(date +%s) < term + GRACE_SECONDS )); do   # one deadline for all groups
    still=0
    for g in "$@"; do still=$(( still + $(s7_alive "${g}") )); done
    (( still == 0 )) && break
    sleep 0.2
  done
  for g in "$@"; do [[ "$(s7_alive "${g}")" != "0" ]] && left="${left} ${g}"; done
  if [[ -n "${left}" ]]; then
    kill_at="$(date +%s)"
    for g in ${left}; do kill -KILL -- "-${g}" 2>/dev/null; done
    while (( $(date +%s) < kill_at + 10 )); do
      still=0
      for g in ${left}; do still=$(( still + $(s7_alive "${g}") )); done
      (( still == 0 )) && break
      sleep 0.2
    done
  fi
  collected="$(date +%s)"
  for g in "$@"; do
    echo "${PHASE} $(name_of "${g}") ${why} detected=${detected} term=${term} kill=$([[ " ${left} " == *" ${g} "* ]] && echo "${kill_at}" || echo -) collected=${collected} left=$(s7_alive "${g}")" >> "${SESSION}/stops.txt"
    echo "stopped $(name_of "${g}") (group ${g}): TERM at ${term}, KILL at $([[ " ${left} " == *" ${g} "* ]] && echo "${kill_at}" || echo -), collected at ${collected}"
  done
  STOP_COLLECTED="${collected}"
}
stop_owned() {  # WHY: every running launcher group this script started (and only those), and the groups left behind
  local why="${1:-exit}" i groups=()
  for i in "${!RUNNING_PIDS[@]}"; do [[ -n "${RUNNING_PIDS[$i]}" ]] && groups+=("${RUNNING_PIDS[$i]}"); done
  groups+=("${LEFTOVER_PGIDS[@]}")
  [[ "${#groups[@]}" -gt 0 ]] || return 0
  stop_groups "${why}" "${groups[@]}"
  for i in "${!RUNNING_PIDS[@]}"; do
    [[ -n "${RUNNING_PIDS[$i]}" ]] || continue
    wait "${RUNNING_PIDS[$i]}" 2>/dev/null
    # launcher interval of a stopped launcher: start to its collection (the stop details are in stops.txt)
    echo "${PHASE} ${RUNNING_NAMES[$i]} ${RUNNING_STARTS[$i]} ${STOP_COLLECTED} 255" >> "${SESSION}/launchers.txt"
    owned_end "${RUNNING_PIDS[$i]}"
    RUNNING_PIDS[$i]=""
  done
  for i in "${LEFTOVER_PGIDS[@]}"; do owned_end "${i}"; done
  LEFTOVER_PGIDS=()
}
monitor_stop() {
  if [[ -n "${MONITOR}" ]]; then kill "${MONITOR}" 2>/dev/null; wait "${MONITOR}" 2>/dev/null; MONITOR=""; fi
}
finish() {
  local rc=$?
  trap - EXIT INT TERM HUP
  stop_owned exit
  monitor_stop
  if [[ -n "${PRIVATE_LOGS}" && -d "${PRIVATE_LOGS}" ]]; then chmod -R a-w "${PRIVATE_LOGS}" 2>/dev/null; fi
  if [[ -n "${SESSION}" && -d "${SESSION}" ]]; then
    chmod -R a-w "${SESSION}" || echo "WARNING: the session could not be made read-only"
    echo "== session files ($(date -u +%Y-%m-%dT%H:%M:%SZ), exit ${rc})"
    find "${SESSION}" -type f | sort | xargs -r sha256sum || echo "WARNING: hashing the session failed"
  fi
  exit "${rc}"
}
on_signal() { echo "STOP: interrupted by ${1} $(date -u +%Y-%m-%dT%H:%M:%SZ)"; S7_INTERRUPTED=1; }
trap finish EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

cd "${STAGE5_DIR_FIXED}" || fail "stage5_dir_unavailable"
[[ -x "${P}" ]] || fail "python_unavailable"
for tool in setsid ps awk comm df pgrep nvidia-smi; do command -v "${tool}" > /dev/null || fail "${tool}_unavailable"; done

SESSION="${SESSIONS_ROOT}/$(date -u +%Y%m%dT%H%M%SZ)_${MODE}"
mkdir -p "${SESSIONS_ROOT}" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }
PRIVATE_LOGS="${LOG_ROOT}/$(basename "${SESSION}")"
mkdir -p -m 700 "${LOG_ROOT}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log root"; }
mkdir -m 700 "${PRIVATE_LOGS}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log directory, or it exists"; }
PRIVATE_ERR="${PRIVATE_LOGS}/stderr_DO_NOT_SHARE.txt"
STOP_FILE="${SESSION}/stop_reason.txt"
OWNED_FILE="${SESSION}/owned_pgids.txt"
: > "${OWNED_FILE}"

echo "== S19-9 pilot session ${SESSION} (${MODE})"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "approved pins digest (as given): ${APPROVED}"
[[ -n "${BASE_NAME}" ]] && echo "baseline session (as given): ${BASE_NAME}"
echo "limits: ${RUN_LIMIT_SECONDS} s per launcher, then TERM and KILL after ${GRACE_SECONDS} s; stop at GPU > ${GPU_MAX_PERCENT} % or RAM < ${RAM_MIN_PERCENT} % (every ${SAMPLE_SECONDS} s)"
sha256sum "${SELF}" "${LIB}" "${LIB7}" "${CHECK8}" "${CHECK9}" "${CHECKP}" "${EXTRACT}" "${COMPARE}" "${E4_RECORD}" \
  "${CHECK6}" "${CHECK7}" "${BASELINE}" "${V1_SUMMARY}" "${V2_SUMMARY}" "${V3_SUMMARY}" "${E4_SUMMARY}" "${ACMP_SUMMARY}" \
  "${PINS}" train_stage5_s5_19.sh train_stage5_s5_19.py || fail "cannot hash the tools, records or pins"
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "${RUN_HEAD}" > "${SESSION}/head.txt"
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

record_stop() {  # the first reason only; the phase it happened in
  [[ -s "${STOP_FILE}" ]] || echo "${PHASE} $1" > "${STOP_FILE}"
}

pgid_of() { ps -o pgid= -p "$1" 2>/dev/null | tr -d ' '; }

monitor_loop() {  # every SAMPLE_SECONDS while launchers run (report 294.3 PP2-C, 298.2, plan §4, §7); a subshell
  local dev used total util rt ra busy all rd wr io found rss rb wb n ext pid mib pgid owned t1 line apps again procs
  local fails allowed g p v
  dev="$(df --output=source "${PILOT_ROOT}" 2>> "${PRIVATE_ERR}" | tail -n 1)" || { record_stop monitor_failure; return; }
  dev="$(basename "${dev}")"
  while true; do
    line="$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>> "${PRIVATE_ERR}")" \
      || { record_stop monitor_failure; return; }
    IFS=', ' read -r used total util <<< "${line}"
    [[ "${used}" =~ ^[0-9]+$ && "${total}" =~ ^[0-9]+$ && "${total}" -gt 0 && "${util}" =~ ^[0-9]+$ ]] \
      || { record_stop monitor_failure; return; }
    t1="$(date +%s)"
    apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>> "${PRIVATE_ERR}")" \
      || { record_stop monitor_failure; return; }
    # the owned groups are read AFTER the GPU list: a launcher reaches the GPU only after its group was registered
    # (launch), so every process in the list belongs to a group registered before this read (report 298.2)
    owned="$(cat "${OWNED_FILE}")"
    n=0; ext=0; procs=""
    while IFS=', ' read -r pid mib; do
      [[ -n "${pid}" ]] || continue
      [[ "${pid}" =~ ^[0-9]+$ && "${mib}" =~ ^[0-9]+$ ]] || { record_stop monitor_failure; return; }
      pgid="$(pgid_of "${pid}")"
      if [[ -z "${pgid}" ]]; then   # no such process now: ask the GPU once more after 0.5 s
        sleep 0.5
        again="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>> "${PRIVATE_ERR}")" \
          || { record_stop monitor_failure; return; }   # a failing query is not a vanished process
        if tr -d ' ' <<< "${again}" | grep -qx "${pid}"; then
          pgid="$(pgid_of "${pid}")"
          [[ -n "${pgid}" ]] || { record_stop monitor_failure; return; }   # listed and not matchable
        else
          continue   # it left the GPU list between the two queries (a process that ended)
        fi
      fi
      n=$((n + 1))
      procs="${procs:+${procs},}${pid}:${pgid}:${mib}"
      # allowed: an owned group still running, or one that ended at or after the second of this GPU list
      allowed="$(awk -v g="${pgid}" -v t="${t1}" '$1 == g && ($5 == "-" || $5 >= t) { print "yes"; exit }' <<< "${owned}")"
      [[ "${allowed}" == "yes" ]] || ext=$((ext + 1))
    done <<< "${apps}"
    read -r rt ra < <(awk '$1 == "MemTotal:" { t = $2 } $1 == "MemAvailable:" { a = $2 } END { print t + 0, a + 0 }' "${MEMINFO}")
    read -r busy all < <(awk '$1 == "cpu" { b = $2 + $3 + $4 + $7 + $8; print b, b + $5 + $6; exit }' /proc/stat)
    read -r rd wr io found < <(awk -v d="${dev}" '$3 == d { print $6, $10, $13, 1; f = 1; exit } END { if (!f) print 0, 0, 0, 0 }' /proc/diskstats)
    rss=0; rb=0; wb=0; fails=0
    for g in $(awk '$5 == "-" { print $1 }' <<< "${owned}"); do
      for p in $(pgrep -g "${g}" 2>/dev/null); do   # a value that cannot be read is counted, not taken as 0
        v="$(awk '$1 == "VmRSS:" { print $2 }' "/proc/${p}/status" 2>/dev/null)"
        if [[ "${v}" =~ ^[0-9]+$ ]]; then rss=$((rss + v)); else fails=$((fails + 1)); fi
        v="$(awk '$1 == "read_bytes:" { print $2 }' "/proc/${p}/io" 2>/dev/null)"
        if [[ "${v}" =~ ^[0-9]+$ ]]; then rb=$((rb + v)); else fails=$((fails + 1)); fi
        v="$(awk '$1 == "write_bytes:" { print $2 }' "/proc/${p}/io" 2>/dev/null)"
        if [[ "${v}" =~ ^[0-9]+$ ]]; then wb=$((wb + v)); else fails=$((fails + 1)); fi
      done
    done
    echo "t=$(date +%s) gpu_used_mib=${used} gpu_total_mib=${total} gpu_util=${util} ram_total_kib=${rt} ram_avail_kib=${ra} cpu_busy=${busy} cpu_total=${all} disk_read_sectors=${rd} disk_write_sectors=${wr} disk_io_ms=${io} disk_found=${found} owned_rss_kib=${rss} owned_read_bytes=${rb} owned_write_bytes=${wb} owned_read_failures=${fails} apps=${n} external=${ext} procs=${procs:--}" >> "${SESSION}/monitor.txt"
    if (( ext > 0 )); then record_stop external_gpu_process; return; fi
    if (( used * 100 > GPU_MAX_PERCENT * total )); then record_stop gpu_over_90; return; fi
    if (( rt <= 0 || ra * 100 < RAM_MIN_PERCENT * rt )); then record_stop ram_under_20; return; fi
    sleep "${SAMPLE_SECONDS}"
  done
}
monitor_start() { monitor_loop & MONITOR=$!; }
owned_ok() { [[ -f "${OWNED_FILE}" && -w "${SESSION}" ]] || { WHY="owned_record_unwritable"; return 1; }; }

launch() {  # NAME ROOT: one launcher in its own process group; it waits until its group is registered as owned
            # (report 298.2), so it cannot reach the GPU before the monitor can recognise it
  local name="$1" root="$2" go="${PRIVATE_LOGS}/go_${PHASE}_$1"
  if ! owned_ok || ! s7_start "${PRIVATE_LOGS}/${PHASE}_${name}.log" bash -c 'while [ ! -e "$1" ]; do sleep 0.05; done; shift; exec "$@"' \
      handshake "${go}" env -i "${S7_ENV[@]}" "PRESET=${name}" "SEED=${SEED}" "RUN_ROOT=${root}" MODE=new STOP_AFTER_EPOCH=1 \
      "INPUT_CHECK_RECORD=${INPUT_CHECK_RECORD}" "APPROVED_PINS_SHA256=${APPROVED}" CONFIRM=1 bash train_stage5_s5_19.sh; then
    kill -TERM "${S7_PID}" 2>/dev/null; WHY="not_in_its_own_process_group"; return 1
  fi
  owned_add "${S7_PID}" "${name}" || { kill -KILL -- "-${S7_PID}" 2>/dev/null; WHY="owned_record_failed"; return 1; }
  RUNNING_NAMES+=("${name}"); RUNNING_PIDS+=("${S7_PID}"); RUNNING_STARTS+=("$(date +%s)")
  : > "${go}"   # only now may the launcher start
  echo "${PHASE} ${name}: process group ${S7_PID}"
}

wait_all() {  # until every running launcher ended; a failure, the limit, a monitor stop or an interruption stops all
  local i rc end
  while true; do
    local any=0
    for i in "${!RUNNING_PIDS[@]}"; do
      [[ -n "${RUNNING_PIDS[$i]}" ]] || continue
      if kill -0 "${RUNNING_PIDS[$i]}" 2>/dev/null; then
        any=1
        (( $(date +%s) - RUNNING_STARTS[i] > RUN_LIMIT_SECONDS )) && WHY="${WHY:-time_limit_${RUNNING_NAMES[$i]}}"
      else
        wait "${RUNNING_PIDS[$i]}"; rc=$?
        end="$(date +%s)"
        echo "${PHASE} ${RUNNING_NAMES[$i]} ${RUNNING_STARTS[$i]} ${end} ${rc}" >> "${SESSION}/launchers.txt"
        echo "${PHASE} ${RUNNING_NAMES[$i]}: exit=${rc} after $(( end - RUNNING_STARTS[i] )) s"
        if [[ "$(s7_alive "${RUNNING_PIDS[$i]}")" != "0" ]]; then   # left behind: stopped with the others, together
          LEFTOVER_PGIDS+=("${RUNNING_PIDS[$i]}")
          WHY="${WHY:-processes_left_${RUNNING_NAMES[$i]}}"
        else
          owned_end "${RUNNING_PIDS[$i]}"
        fi
        [[ "${rc}" == "0" ]] || WHY="${WHY:-exit_${rc}_${RUNNING_NAMES[$i]}}"
        RUNNING_PIDS[$i]=""
      fi
    done
    [[ -s "${STOP_FILE}" ]] && WHY="${WHY:-monitor_$(cut -d' ' -f2 "${STOP_FILE}")}"
    if [[ -n "${MONITOR}" ]] && ! kill -0 "${MONITOR}" 2>/dev/null && (( any )); then
      record_stop monitor_failure; WHY="${WHY:-monitor_$(cut -d' ' -f2 "${STOP_FILE}")}"
    fi
    [[ "${S7_INTERRUPTED}" == "1" ]] && WHY="${WHY:-interrupted}"
    if [[ -n "${WHY}" ]]; then
      stop_owned "${WHY}"
      return 1
    fi
    (( any )) || return 0
    sleep 1
  done
}

extract_and_check() {  # NAME ROOT: after the launcher interval (not counted in it)
  "${P}" -I "${EXTRACT}" --run-root "$2" --preset "$1" --seed "${SEED}" > "${SESSION}/${PHASE}_$1.json" 2>> "${PRIVATE_ERR}"
  check9 phase1_run --extract "${SESSION}/${PHASE}_$1.json" --preset "$1" --approved "${APPROVED}" --head "${RUN_HEAD}" \
    --limit-seconds "${RUN_LIMIT_SECONDS}"
}

write_verdict() {
  local base=()
  [[ -n "${BASE_NAME}" ]] && base=(--baseline-session "${SESSIONS_ROOT}/${BASE_NAME}")
  checkp verdict --session "${SESSION}" --approved "${APPROVED}" --head "${RUN_HEAD}" --limit-seconds "${RUN_LIMIT_SECONDS}" \
    "${base[@]}" > "${SESSION}/verdict.json" 2>> "${PRIVATE_ERR}"
  cat "${SESSION}/verdict.json"
}

stop_phase() {  # $1 = what stopped; the verdict is written (invalid) before the stop
  monitor_stop
  write_verdict
  fail "$1"
}

gate start
resources_record "$(dirname "${PILOT_ROOT}")" > "${SESSION}/resources_parent.txt" 2>> "${PRIVATE_ERR}" \
  || fail "disk record of the parent of the pilot root"
check9 resources --record "${SESSION}/resources_parent.txt" --disk-min "${DISK_MIN_BYTES}" \
  --ram-min-percent "${RAM_MIN_PERCENT}" || fail "resources before the pilot"
mkdir -p -m 700 "${PILOT_ROOT}" 2>> "${PRIVATE_ERR}" || fail "cannot create the pilot root"
if [[ "${MODE}" == "pilot" ]]; then
  SEQ_ROOT="${PILOT_ROOT}/$(basename "${SESSION}")/sequential"
  mkdir -m 700 "${PILOT_ROOT}/$(basename "${SESSION}")" 2>> "${PRIVATE_ERR}" || fail "the pilot session root exists"
  mkdir -m 700 "${SEQ_ROOT}" 2>> "${PRIVATE_ERR}" || fail "cannot create the sequential root"
else
  checkp retry_allowed --baseline-session "${SESSIONS_ROOT}/${BASE_NAME}" --sessions-root "${SESSIONS_ROOT}" \
    --head "${RUN_HEAD}" --now "$(date +%s)" || fail "the retry of ${BASE_NAME} is not allowed"
  echo "${BASE_NAME}" > "${SESSION}/baseline.txt"
  SEQ_ROOT="${PILOT_ROOT}/${BASE_NAME}/sequential"
  [[ -d "${SEQ_ROOT}" ]] || fail "the sequential baseline is missing"
  mkdir -m 700 "${PILOT_ROOT}/$(basename "${SESSION}")" 2>> "${PRIVATE_ERR}" || fail "the pilot session root exists"
fi
PAR_ROOT="${PILOT_ROOT}/$(basename "${SESSION}")/parallel"
mkdir -m 700 "${PAR_ROOT}" 2>> "${PRIVATE_ERR}" || fail "cannot create the parallel root"

if [[ "${MODE}" == "pilot" ]]; then
  PHASE="sequential"
  for name in "${PILOT_PRESETS[@]}"; do
    gpu_record > "${SESSION}/gpu_before_sequential_${name}.txt" 2>&1
    check8 gpu --record "${SESSION}/gpu_before_sequential_${name}.txt" || stop_phase "sequential ${name}: GPU not to itself"
    monitor_start
    launch "${name}" "${SEQ_ROOT}" || { stop_owned "${WHY}"; stop_phase "sequential ${name}: ${WHY}"; }
    wait_all || stop_phase "sequential ${name}: ${WHY}"
    monitor_stop
    RUNNING_NAMES=(); RUNNING_PIDS=(); RUNNING_STARTS=()
    extract_and_check "${name}" "${SEQ_ROOT}" || stop_phase "sequential ${name}: the check of the run"
  done
fi

PHASE="parallel"
gpu_record > "${SESSION}/gpu_before_parallel.txt" 2>&1
check8 gpu --record "${SESSION}/gpu_before_parallel.txt" || stop_phase "parallel: GPU not to itself"
monitor_start
for name in "${PILOT_PRESETS[@]}"; do launch "${name}" "${PAR_ROOT}" || { stop_owned "${WHY}"; stop_phase "parallel ${name}: ${WHY}"; }; done
wait_all || stop_phase "parallel: ${WHY}"
monitor_stop
for name in "${PILOT_PRESETS[@]}"; do extract_and_check "${name}" "${PAR_ROOT}" || stop_phase "parallel ${name}: the check of the run"; done
PHASE="between"

"${P}" -I "${COMPARE}" --sequential-root "${SEQ_ROOT}" --parallel-root "${PAR_ROOT}" > "${SESSION}/compare.json" \
  2>> "${PRIVATE_ERR}" || stop_phase "the private comparison"
write_verdict || fail "the verdict could not be written"
gate end
echo "== S19-9 pilot ${MODE}: every launcher, check and both gates passed; verdict written $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
