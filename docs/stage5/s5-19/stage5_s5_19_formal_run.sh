#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 seeds 100 and 200 (memo plan 4.1-4.4, 5.1-5.3; report 355.3 2c, report 356): the nine formal runs of ONE seed,
# in the fixed order, one after the other, each to epoch 20, in ONE of two branches. Runs the unchanged training
# launcher of the branch's source; needs its own approval (P6) and is run once per seed.
#
#   formal --branch memo|m1_legacy --seed 100|200 --approved <64 hex>
#
#   memo        Stage5 = R_B (rb_source_gate: the diff against RB_REVISION and the status made now, rb_tree,
#               rb_candidates, rb_acmp_accepted); the R_B records as accepted (V1 at R_B, P3 aggregate, P4 summary);
#               RECOMPUTE=m1_geometry_memo to the launcher; the run root s5_19_formal_memo
#   m1_legacy   the return to M-1 (memo plan 5.3): Stage5 = 75b794d but the pins (the seed-42 gate: stage5_diff e4,
#               candidates_pins, V1 / V2 as accepted, A-CMP 20261108T153030Z); no RECOMPUTE (the launcher of 75b794d
#               has none); the run root s5_19_formal (seed 42's root, other run names)
#   both        HEAD unchanged, clean, the filled pins = the approved digest, J-1, V3 / E4 and its record as accepted;
#               seed 200 only after seed 100 of the same branch is accepted (stage5_s5_19_formal_check.py
#               seed100_accepted, written there after the acceptance; until then seed 200 is refused)
#
# The steps:
#   gate     start; the run root: none of this seed's runs exists, nothing else than the allowed runs
#   each run in the order C0, C1-1, C2-1, C1-2, C2-2, C1-3, C2-3, C1-4, C2-4; the first that does not pass stops the
#            sequence and no later one is started (s8_in_order). As seed 42's runs were made (phase 1, phase 2):
#              before    its run directory does not exist; the launcher time used plus the remaining runs at the largest
#                        run time seen so far fits the budget; disk, RAM, the GPU to itself
#              segment 1 MODE=new STOP_AFTER_EPOCH=1, limit SEG1_LIMIT_SECONDS, then TERM and KILL after 60 s; checked
#                        by the seed-42 phase-1 reading rules and check (formal_check extract1, phase1_run) and the
#                        recorded recompute of the branch (formal_check recompute, recompute_ok)
#              segment 2 the run read again equals its segment-1 extract (untouched); MODE=resume STOP_AFTER_EPOCH=20,
#                        limit SEG2_LIMIT_SECONDS; checked by the seed-42 phase-2 reading rules and check with the
#                        segment-1 extract of THIS session as the baseline (formal_check extract2, phase2_run) and the
#                        recompute again
#              after     disk and RAM again
#   gate     end; the run correspondence rows (run_map.json, memo plan 4.3) of the runs that passed; no automatic move
#            to the next seed
# BUDGET_SECONDS is the budget of the START rule (the launcher time used plus the remaining runs at the largest run time
# seen fits it, else a run is held): not a deadline of the whole session (the extracts, checks and the finalization are
# measured apart; each segment has its own limit and grace). Report 357.3.
# The finalization (report 357.2 FORMAL-R2): the run map is made and checked, the session made read-only and hashed,
# the private logs made read-only; any of these failing turns the exit into non-zero (1 when it was 0) and is printed
# with the original exit.
#
# Shared: a NEW session directory ../.tmp/s5_19_formal/<UTC>_<branch>_seed<seed>/ (read-only and hashed on every exit).
# Private: the training output under the branch's run root and the launcher logs under its log root. No automatic
# rerun, no restart, no resume within an epoch, no deletion, no change of a limit, a threshold or the training contract.
# A memo run is never resumed by the m1_legacy branch (other root, other source; memo plan 5.3).
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_formal_run.sh formal --branch memo --seed 100 --approved <digest> > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# The constants below are fixed; nothing (environment, option) replaces them. The synthetic check of this script
# (stage5_s5_19_formal_run_test.sh, VB-C4) runs a COPY in which only named lines differ, and checks that.
#
# Exit 0 = every run, its checks and both gates passed (still not the acceptance); 1 = stopped ("STOP: ..." says
# where); 2 = the arguments were refused, nothing was started.
# ------------------------------------------------------------
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "${SELF}")"
LIB="${HERE}/stage5_s5_19_s19_8_lib.sh"
STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
PRIVATE_BASE="/mnt/data/3d_projects/stage5_private_work"
SEG1_LIMIT_SECONDS=5400    # epoch 1, as seed 42's phase 1 (report 275.5)
SEG2_LIMIT_SECONDS=37800   # epochs 2..20, as seed 42's phase 2 (report 284.6)
GRACE_SECONDS=60
BUDGET_SECONDS=388800      # 108 hours per seed (seed 100 memo approved, report 357.5): launcher time, a start rule
FIRST_ESTIMATE_SECONDS=31500   # 20 epochs x 1575 s, the largest M-1 epoch of seed 42 (report 283.2)
DISK_MIN_BYTES=20000000000   # decimal, report 275.2 P4
RAM_MIN_PERCENT=20
PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)
E4_RUN_ID="20261109T200158Z"
CHECK8="../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
CHECK9="../docs/stage5/s5-19/stage5_s5_19_s19_9_check.py"
FORMAL="../docs/stage5/s5-19/stage5_s5_19_formal_check.py"
RB_LIB="docs/stage5/s5-19/stage5_s5_19_rb_lib.sh"          # relative to the repository root
E4_RECORD="../docs/stage5/s5-19/stage5_s5_19_s19_8_e4_record.py"
LIB7="../docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh"
BASELINE="../.tmp/log_261108_s216_j1.log"
V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261108T153247Z/summary.json"
V2_SUMMARY="../.tmp/s5_19_verify/v2_runs/20261109T015726Z/summary.json"
V3_SUMMARY="../.tmp/s5_19_verify/v3_runs/20261109T173211Z/summary.json"
E4_SUMMARY="../.tmp/s5_19_verify/input_check/20261109T200158Z/summary.json"
ACMP_SUMMARY="../.tmp/s5_19_verify/acmp_runs/20261108T153030Z/summary.json"
RB_V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261124T050845Z/summary.json"
P3_AGGREGATE="../.tmp/s5_19_speed/vbg1/20261125T151300Z/aggregate.json"
P4_SUMMARY="../.tmp/s5_19_speed/vbg3/20261125T160308Z/summary.json"
PINS="checks/real_h5/s5_19_real_pins.json"
INPUT_CHECK_RECORD="/mnt/data/3d_projects/stage5_private_work/s5_19_v3/20261109T200158Z/e4/input_check_record_DO_NOT_SHARE.json"

MODE="${1:-}"
BRANCH=""
SEED=""
APPROVED=""
if [[ "${MODE}" == "formal" && "$#" == "7" && "$2" == "--branch" && "$4" == "--seed" && "$6" == "--approved" ]]; then
  BRANCH="$3"; SEED="$5"; APPROVED="$7"
fi
if [[ "${BRANCH}" != "memo" && "${BRANCH}" != "m1_legacy" ]] || [[ "${SEED}" != "100" && "${SEED}" != "200" ]] \
    || ! [[ "${APPROVED}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Refusing to start: formal --branch memo|m1_legacy --seed 100|200 --approved <64 hex digits of the approved pins> (no default)"
  exit 2
fi
if [[ "${BRANCH}" == "memo" ]]; then
  RUN_ROOT="${PRIVATE_BASE}/s5_19_formal_memo"
  LOG_ROOT="${PRIVATE_BASE}/s5_19_formal_memo_logs"
  RECOMPUTE_ENV=("RECOMPUTE=m1_geometry_memo")
else
  RUN_ROOT="${PRIVATE_BASE}/s5_19_formal"
  LOG_ROOT="${PRIVATE_BASE}/s5_19_formal_logs"
  RECOMPUTE_ENV=()
fi

SESSION=""
SAMPLER=""
RUN_HEAD=""
USED_SECONDS=0
ESTIMATE_SECONDS="${FIRST_ESTIMATE_SECONDS}"
LAUNCHER_END=""
PRIVATE_LOGS=""
PRIVATE_ERR="/dev/null"
DONE=()

# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
git_() { git --no-optional-locks "$@"; }
check8() { "${P}" -I "${CHECK8}" "$@"; }
check9() { "${P}" -I "${CHECK9}" "$@"; }
formal() { "${P}" -I "${FORMAL}" "$@"; }

finish() {
  local rc=$? failed=()
  trap - EXIT INT TERM HUP
  if [[ -n "${S7_PID}" ]]; then echo "stopping the launcher group ${S7_PID}: left $(s7_stop "${S7_PID}" "${GRACE_SECONDS}")"; fi
  if [[ -n "${SAMPLER}" ]]; then s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; fi
  if [[ -n "${PRIVATE_LOGS}" && -d "${PRIVATE_LOGS}" ]]; then
    chmod -R a-w "${PRIVATE_LOGS}" 2>/dev/null || failed+=("private_logs_read_only")
  fi
  if [[ -n "${SESSION}" && -d "${SESSION}" ]]; then
    # the run correspondence rows of the runs that passed both segments (memo plan 4.3), also on a stop; checked
    if ! formal run_map --branch "${BRANCH}" --seed "${SEED}" --revision "${RUN_HEAD:-unknown}" --done "${DONE[@]}" \
        > "${SESSION}/run_map.json"; then
      failed+=("run_map_written")
    elif ! [[ -s "${SESSION}/run_map.json" ]] || ! formal run_map_ok --record "${SESSION}/run_map.json" \
        --branch "${BRANCH}" --seed "${SEED}" --revision "${RUN_HEAD:-unknown}" --done "${DONE[@]}"; then
      failed+=("run_map_checked")
    fi
    chmod -R a-w "${SESSION}" || failed+=("session_read_only")
    echo "== session files ($(date -u +%Y-%m-%dT%H:%M:%SZ), exit ${rc})"
    find "${SESSION}" -type f | sort | xargs -r sha256sum || failed+=("session_hashed")
  fi
  if (( ${#failed[@]} > 0 )); then
    echo "STOP: finalization failed: ${failed[*]}; the exit before it was ${rc}; the records are kept as they are"
    (( rc == 0 )) && rc=1
  else
    echo "finalization: ok (exit ${rc})"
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

SESSION="../.tmp/s5_19_formal/$(date -u +%Y%m%dT%H%M%SZ)_${BRANCH}_seed${SEED}"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }
PRIVATE_LOGS="${LOG_ROOT}/$(basename "${SESSION}")"
# an error message of these names a private path: it is not printed (report 278.2 P1-B)
mkdir -p -m 700 "${LOG_ROOT}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log root"; }
mkdir -m 700 "${PRIVATE_LOGS}" 2>/dev/null || { PRIVATE_LOGS=""; fail "cannot create the private log directory, or it exists"; }
PRIVATE_ERR="${PRIVATE_LOGS}/stderr_DO_NOT_SHARE.txt"   # the error output of every step that reads a private path

echo "== S5-19 formal session ${SESSION} (${BRANCH}, seed ${SEED})"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "approved pins digest (as given): ${APPROVED}"
echo "limits: segment 1 ${SEG1_LIMIT_SECONDS} s, segment 2 ${SEG2_LIMIT_SECONDS} s per run, then TERM and KILL after ${GRACE_SECONDS} s; budget ${BUDGET_SECONDS} s; disk >= ${DISK_MIN_BYTES} bytes free; RAM available >= ${RAM_MIN_PERCENT} %"
sha256sum "${SELF}" "${LIB}" "${LIB7}" "${CHECK8}" "${CHECK9}" "${FORMAL}" "../${RB_LIB}" "${E4_RECORD}" \
  ../docs/stage5/s5-19/stage5_s5_19_s19_9_extract.py ../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_extract.py \
  ../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_check.py ../docs/stage5/s5-19/stage5_s5_19_rb_check.py \
  "${BASELINE}" "${V3_SUMMARY}" "${E4_SUMMARY}" "${PINS}" train_stage5_s5_19.sh train_stage5_s5_19.py \
  || fail "cannot hash the tools, records or pins"
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "branch ${BRANCH}; run revision (HEAD) ${RUN_HEAD}"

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

gate_sources() {  # $1 = tag, $2 = the gate directory
  local tag="$1" d="$2"
  if [[ "${BRANCH}" == "memo" ]]; then
    mkdir "${d}/rb" || fail "gate ${tag}: cannot create ${d}/rb"
    (cd .. && PY="${P}" bash -uo pipefail -c 'source "$1" && rb_source_gate "$2"' _ "${RB_LIB}" "${d#../}/rb") \
      || fail "gate ${tag}: Stage5 is not the accepted R_B (rb_tree, rb_candidates, rb_acmp_accepted)"
    formal memo_records --v1 "${RB_V1_SUMMARY}" --p3 "${P3_AGGREGATE}" --p4 "${P4_SUMMARY}" \
      || fail "gate ${tag}: the R_B records (V1 at R_B, P3, P4)"
  else
    git_ merge-base --is-ancestor "${FIXED}" HEAD || fail "gate ${tag}: fixed revision is not an ancestor"
    git_ diff --relative --name-only "${FIXED}" HEAD -- . > "${d}/stage5_diff.txt" || fail "gate ${tag}: git diff"
    check8 stage5_diff --record "${d}/stage5_diff.txt" --mode e4 || fail "gate ${tag}: Stage5 differs from the fixed revision beyond the pins"
    check8 candidates_pins --approved "${APPROVED}" || fail "gate ${tag}: candidates other than the pins, or the pins digest"
    check8 v1 --summary "${V1_SUMMARY}" || fail "gate ${tag}: formal V1 summary"
    check8 v2 --summary "${V2_SUMMARY}" || fail "gate ${tag}: formal V2 summary"
    check9 acmp_accepted --summary "${ACMP_SUMMARY}" || fail "gate ${tag}: the formal A-CMP run"
  fi
}

gate() {
  local tag="$1" d="${SESSION}/gate_$1" head
  mkdir "${d}" || fail "gate ${tag}: cannot create ${d}"
  echo "== gate ${tag}: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  head="$(git_ rev-parse HEAD)" || fail "gate ${tag}: rev-parse HEAD"
  [[ "${head}" == "${RUN_HEAD}" ]] || fail "gate ${tag}: HEAD changed to ${head}"
  git_ status --porcelain --untracked-files=all > "${d}/status.txt" || fail "gate ${tag}: git status"
  if [[ -s "${d}/status.txt" ]]; then cat "${d}/status.txt"; fail "gate ${tag}: not clean"; fi
  gate_sources "${tag}" "${d}"
  check8 pins --file "${PINS}" --approved "${APPROVED}" || fail "gate ${tag}: the filled pins"
  env_record > "${d}/env.txt" 2>&1 || { cat "${d}/env.txt"; fail "gate ${tag}: environment record"; }
  check8 env --record "${d}/env.txt" --baseline "${BASELINE}" || fail "gate ${tag}: environment differs"
  check8 v3_accepted --summary "${V3_SUMMARY}" || fail "gate ${tag}: the formal V3 run"
  check9 e4_accepted --summary "${E4_SUMMARY}" || fail "gate ${tag}: the accepted E4 run"
  "${P}" -I "${E4_RECORD}" --run "${E4_RUN_ID}" > "${d}/e4_record.json" 2>> "${PRIVATE_ERR}"
  check9 e4_record --output "${d}/e4_record.json" || fail "gate ${tag}: the final input_check record"
  if [[ "${SEED}" == "200" ]]; then
    formal seed100_accepted --branch "${BRANCH}" --sessions-root ../.tmp/s5_19_formal \
      || fail "gate ${tag}: seed 100 of the ${BRANCH} branch is not accepted"
  fi
  echo "gate ${tag}: HEAD ${head}, clean, ${BRANCH} sources as allowed, pins, environment as J-1, records as accepted"
}

resources_ok() {  # $1 = label; on the run root (report 275.2 P4)
  resources_record "${RUN_ROOT}" > "${SESSION}/resources_$1.txt" 2>> "${PRIVATE_ERR}" || return 1
  check9 resources --record "${SESSION}/resources_$1.txt" --disk-min "${DISK_MIN_BYTES}" --ram-min-percent "${RAM_MIN_PERCENT}"
}

recompute_of() {  # $1 = preset, $2 = label: the recorded requested.recompute of the run, as the branch requires
  formal recompute --run-root "${RUN_ROOT}" --preset "$1" --seed "${SEED}" > "${SESSION}/recompute_$2_$1.json" \
    2>> "${PRIVATE_ERR}"
  formal recompute_ok --record "${SESSION}/recompute_$2_$1.json" --branch "${BRANCH}"
}

check_segment1() {  # CHECK_FN of s8_stage (name = <preset>.1)
  local preset="${1%.1}"
  LAUNCHER_END="$(date +%s)"
  formal extract1 --run-root "${RUN_ROOT}" --preset "${preset}" --seed "${SEED}" > "${SESSION}/run1_${preset}.json" \
    2>> "${PRIVATE_ERR}"
  formal phase1_run --extract "${SESSION}/run1_${preset}.json" --preset "${preset}" --seed "${SEED}" \
    --approved "${APPROVED}" --head "${RUN_HEAD}" --limit-seconds "${SEG1_LIMIT_SECONDS}" || return 1
  recompute_of "${preset}" seg1
}

check_segment2() {  # CHECK_FN of s8_stage (name = <preset>.2)
  local preset="${1%.2}"
  LAUNCHER_END="$(date +%s)"
  formal extract2 --run-root "${RUN_ROOT}" --preset "${preset}" --seed "${SEED}" > "${SESSION}/run_${preset}.json" \
    2>> "${PRIVATE_ERR}"
  formal phase2_run --extract "${SESSION}/run_${preset}.json" --preset "${preset}" --seed "${SEED}" \
    --approved "${APPROVED}" --head "${RUN_HEAD}" --limit-seconds "${SEG2_LIMIT_SECONDS}" \
    --baseline "${SESSION}/run1_${preset}.json" || return 1
  recompute_of "${preset}" seg2
}

launch() {  # segment (1 | 2), preset, limit, check fn: the launcher in its own group; prints and adds its time
  local seg="$1" name="$2" limit="$3" fn="$4" rc t0 t1 launcher mode stop
  if [[ "${seg}" == "1" ]]; then mode=new; stop=1; else mode=resume; stop=20; fi
  LAUNCHER_END=""
  t0="$(date +%s)"
  s8_stage "${name}.${seg}" "${PRIVATE_LOGS}/${name}.${seg}.log" "${limit}" "${GRACE_SECONDS}" "${fn}" \
    env -i "${S7_ENV[@]}" "PRESET=${name}" "SEED=${SEED}" "RUN_ROOT=${RUN_ROOT}" "MODE=${mode}" "STOP_AFTER_EPOCH=${stop}" \
    "${RECOMPUTE_ENV[@]}" "INPUT_CHECK_RECORD=${INPUT_CHECK_RECORD}" "APPROVED_PINS_SHA256=${APPROVED}" CONFIRM=1 \
    bash train_stage5_s5_19.sh
  rc=$?
  t1="$(date +%s)"
  launcher=$(( ${LAUNCHER_END:-${t1}} - t0 ))   # the launcher only; the extract and checks after it are apart
  USED_SECONDS=$(( USED_SECONDS + launcher ))
  RUN_SECONDS=$(( RUN_SECONDS + launcher ))
  echo "${name} segment ${seg}: launcher ${launcher} s, extract and checks $(( t1 - ${LAUNCHER_END:-${t1}} )) s; launcher time used ${USED_SECONDS} s of ${BUDGET_SECONDS} s"
  return "${rc}"
}

run_stage() {  # STAGE_FN of s8_in_order
  local name="$1" remaining
  RUN_SECONDS=0
  if [[ -e "${RUN_ROOT}/s519_${name}_seed${SEED}" ]]; then S8_WHY="run_directory_exists"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  remaining=$(( ${#PRESETS[@]} - ${#S8_STARTED[@]} + 1 ))
  if ! formal budget --used "${USED_SECONDS}" --remaining-runs "${remaining}" --estimate "${ESTIMATE_SECONDS}" \
      --budget "${BUDGET_SECONDS}"; then
    S8_WHY="budget_projection_exceeded"; echo "${name}: not started (${S8_WHY}); held for a decision"; return 1
  fi
  if ! resources_ok "before_${name}"; then S8_WHY="resources_before"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  gpu_record > "${SESSION}/gpu_before_${name}.txt" 2>&1
  if ! check8 gpu --record "${SESSION}/gpu_before_${name}.txt"; then S8_WHY="gpu_not_to_itself"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  if ! launch 1 "${name}" "${SEG1_LIMIT_SECONDS}" check_segment1; then echo "${name}: segment 1 not passed (${S8_WHY})"; return 1; fi
  formal extract1 --run-root "${RUN_ROOT}" --preset "${name}" --seed "${SEED}" > "${SESSION}/before2_${name}.json" \
    2>> "${PRIVATE_ERR}"
  if ! formal untouched --extract "${SESSION}/before2_${name}.json" --baseline "${SESSION}/run1_${name}.json"; then
    S8_WHY="not_its_segment1_run"; echo "${name}: segment 2 not started (${S8_WHY})"; return 1
  fi
  if ! launch 2 "${name}" "${SEG2_LIMIT_SECONDS}" check_segment2; then echo "${name}: segment 2 not passed (${S8_WHY})"; return 1; fi
  (( RUN_SECONDS > ESTIMATE_SECONDS )) && ESTIMATE_SECONDS="${RUN_SECONDS}"
  if ! resources_ok "after_${name}"; then S8_WHY="resources_after"; echo "${name}: stopped after its run (${S8_WHY})"; return 1; fi
  DONE+=("${name}")
  return 0
}

gate start
# report 357.2 FORMAL-R1: only an absent root is empty; an existing one must be a directory and be listed
if [[ -e "${RUN_ROOT}" || -L "${RUN_ROOT}" ]]; then
  [[ -d "${RUN_ROOT}" ]] || fail "the run root is not a directory; nothing was started"
  ls -A "${RUN_ROOT}" > "${SESSION}/root_listing.txt" 2>> "${PRIVATE_ERR}" \
    || fail "the run root could not be listed; nothing was started"
else
  : > "${SESSION}/root_listing.txt"
fi
formal root --listing "${SESSION}/root_listing.txt" --seed "${SEED}" --branch "${BRANCH}" \
  || fail "the run root holds a run of this seed or something not allowed; nothing was started"
if [[ ! -e "${RUN_ROOT}" ]]; then   # as seed 42's phase 1: an absent root is made after the parent's resources
  resources_record "$(dirname "${RUN_ROOT}")" > "${SESSION}/resources_parent.txt" 2>> "${PRIVATE_ERR}" \
    || fail "disk record of the parent of the run root"
  check9 resources --record "${SESSION}/resources_parent.txt" --disk-min "${DISK_MIN_BYTES}" \
    --ram-min-percent "${RAM_MIN_PERCENT}" || fail "resources of the parent of the run root"
  mkdir -m 700 "${RUN_ROOT}" 2>> "${PRIVATE_ERR}" || fail "cannot create the run root"
fi
[[ -d "${RUN_ROOT}" ]] || fail "the run root is not a directory"
setsid bash -c 'while true; do
    echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
    sleep 60
  done' > "${SESSION}/gpu_samples.txt" 2>&1 < /dev/null &
SAMPLER=$!
if ! s8_in_order run_stage "${PRESETS[@]}"; then
  fail "${S8_STOPPED_AT}: ${S8_WHY}; started: ${S8_STARTED[*]} (no later run was started); the records are kept as they are"
fi
s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; SAMPLER=""
gate end
echo "== S5-19 formal ${BRANCH} seed ${SEED}: every run, its checks and both gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ); no automatic move to the next seed"
exit 0
