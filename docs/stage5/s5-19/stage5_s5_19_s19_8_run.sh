#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-8 (V3, limited real data), report 231/232. Runs the unchanged launchers of the fixed source revision;
# each mode needs its own approval and is run once.
#
#   prepare --past none|<64 hex>   S8-1: P1 then P2 (CPU). A P1 that does not pass leaves P2 not started (232.2 J8-1).
#   v3 --approved <64 hex>         S8-3: V3, E1 to E3 (GPU to itself). The approved digest of the filled pins.
#   e4 --approved <64 hex> --walltime <minutes>
#                                  E4: input_check (CPU only, report 258.3). The walltime the approval fixed (1 to 1440),
#                                  given to the launcher, which enforces it; the outer limit is that plus 10 minutes.
#
# No value has a default, none is derived here: --past is the user's statement (J8-2), --approved the digest recorded
# by the approval (232.3-3), --walltime the time budget the user consented to (report 263.2). The steps:
#
#   gate  HEAD unchanged, clean, the formal V1 and V2 runs unchanged, the environment as J-1 (R1 of S19-7), and
#         prepare: Stage5 equal to the fixed revision, the 98 listed hashes, the 34 sources of the accepted P1/P2 check
#         v3:      Stage5 differs from the fixed revision in the pins file ONLY, the 97 other listed hashes, the pins
#                  are the approved digest and filled for the formal runs (232.2 J8-3), then the GPU to itself
#         e4:      as v3, and the formal V3 run (report 256) unchanged; no GPU check, no GPU record
#   stage the launcher in its own process group (R2 of S19-7), limit 900 s per P stage / 9000 s for V3 (J8-4) /
#         (walltime + 10) min for E4 (report 263.2)
#   check the new SHARED record of this stage only; the private area is never opened, listed or printed
#   gate  again at the end
#
# Records go into a NEW session directory ../.tmp/s5_19_s19_8/<UTC>_<mode>/ (never reused), made read-only with its
# hashes on every exit. No automatic rerun, no deletion, no change of thresholds or expectations.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_8_run.sh prepare --past none > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# The constants below are fixed; nothing (environment, option) replaces them. The synthetic check of this script
# (stage5_s5_19_s19_8_run_test.sh) runs a COPY in which only four named lines differ, and checks that.
#
# Exit 0 = every stage of the mode passed its launcher, its check and both gates (still not the acceptance);
# 1 = stopped ("STOP: ..." says where); 2 = the arguments were refused, nothing was started.
# ------------------------------------------------------------
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
LIB="$(dirname "${SELF}")/stage5_s5_19_s19_8_lib.sh"
STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
LIST="../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256"
CHECK="../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
CHECK6="../docs/stage5/s5-19/stage5_s5_19_s19_6_check.py"
CHECK7="../docs/stage5/s5-19/stage5_s5_19_s19_7_check.py"
LIB7="../docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh"
BASELINE="../.tmp/log_261108_s216_j1.log"
DRAFTS_LOG="../.tmp/log_261107_s196_drafts.log"
V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261108T153247Z/summary.json"
V2_SUMMARY="../.tmp/s5_19_verify/v2_runs/20261109T015726Z/summary.json"
PINS="checks/real_h5/s5_19_real_pins.json"
PREPARE_ROOT="../.tmp/s5_19_verify/prepare"
V3_ROOT="../.tmp/s5_19_verify/v3_runs"
V3_SUMMARY="../.tmp/s5_19_verify/v3_runs/20261109T173211Z/summary.json"   # the formal V3 run (report 256)
E4_ROOT="../.tmp/s5_19_verify/input_check"
E4_EXTRA_MINUTES=10     # the outer limit of E4 is the approved walltime plus this (report 258.4, 263.2)
P_LIMIT_SECONDS=900     # each P stage: the launcher's own limit is 10 minutes
V3_LIMIT_SECONDS=9000   # 150 minutes for the V3 launcher (232.2 J8-4; the user's consent is part of the approval)
GRACE_SECONDS=60

MODE="${1:-}"
PAST=""
APPROVED=""
WALLTIME=""
case "${MODE}" in
  prepare) [[ "$#" == "3" && "$2" == "--past" ]] && PAST="$3" ;;
  v3)      [[ "$#" == "3" && "$2" == "--approved" ]] && APPROVED="$3" ;;
  e4)      [[ "$#" == "5" && "$2" == "--approved" && "$4" == "--walltime" ]] && APPROVED="$3" && WALLTIME="$5" ;;
esac
if [[ "${MODE}" == "prepare" ]] && ! [[ "${PAST}" == "none" || "${PAST}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Refusing to start: prepare --past none|<64 hex digits> (no default)"; exit 2
fi
if [[ "${MODE}" == "v3" ]] && ! [[ "${APPROVED}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Refusing to start: v3 --approved <64 hex digits of the approved pins> (no default)"; exit 2
fi
if [[ "${MODE}" == "e4" ]] && ! [[ "${APPROVED}" =~ ^[0-9a-f]{64}$ && "${WALLTIME}" =~ ^[1-9][0-9]{0,3}$ \
    && "${WALLTIME}" -le 1440 ]]; then
  echo "Refusing to start: e4 --approved <64 hex digits of the approved pins> --walltime <1 to 1440> (no default)"; exit 2
fi
if [[ "${MODE}" != "prepare" && "${MODE}" != "v3" && "${MODE}" != "e4" ]]; then
  echo "Refusing to start: give the mode, prepare, v3 or e4"; exit 2
fi

SESSION=""
SAMPLER=""
ROOT=""
BEFORE=""
RUN_HEAD=""

# shellcheck source=stage5_s5_19_s19_8_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
e4_limit_seconds() { echo $(( (WALLTIME + E4_EXTRA_MINUTES) * 60 )); }
git_() { git --no-optional-locks "$@"; }
check() { "${P}" -I "${CHECK}" "$@"; }

new_runs() {  # shared run directories that were not there before the current stage
  [[ -n "${BEFORE}" && -f "${BEFORE}" && -d "${ROOT}" ]] || return 0
  find "${ROOT}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort | comm -13 "${BEFORE}" -
}

finish() {
  local rc=$? r
  trap - EXIT INT TERM HUP
  if [[ -n "${S7_PID}" ]]; then echo "stopping the launcher group ${S7_PID}: left $(s7_stop "${S7_PID}" "${GRACE_SECONDS}")"; fi
  if [[ -n "${SAMPLER}" ]]; then s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; fi
  for r in $(new_runs); do   # the shared record only; the private area is not opened
    echo "== shared run ${ROOT}/${r}: $(du -sk "${ROOT}/${r}" | cut -f1) KiB"
    ls -l "${ROOT}/${r}"
  done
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
  [[ "${S8_IN_WAIT}" == "1" ]] || exit 1   # while waiting, s7_wait stops the group first; the caller then stops
}
trap finish EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

cd "${STAGE5_DIR_FIXED}" || fail "stage5_dir_unavailable"
[[ -x "${P}" ]] || fail "python_unavailable"
for tool in setsid ps awk comm; do command -v "${tool}" > /dev/null || fail "${tool}_unavailable"; done
[[ "${MODE}" != "v3" ]] || command -v nvidia-smi > /dev/null || fail "nvidia-smi_unavailable"

SESSION="../.tmp/s5_19_s19_8/$(date -u +%Y%m%dT%H%M%SZ)_${MODE}"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }

echo "== S19-8 session ${SESSION} (mode ${MODE})"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
[[ "${MODE}" == "prepare" ]] && echo "independent past hash (J8-2, as given): ${PAST}"
[[ "${MODE}" != "prepare" ]] && echo "approved pins digest (as given): ${APPROVED}"
[[ "${MODE}" == "e4" ]] && echo "E4 walltime (as given): ${WALLTIME} min; outer limit $(e4_limit_seconds) s, then TERM and KILL after ${GRACE_SECONDS} s"
sha256sum "${SELF}" "${LIB}" "${LIB7}" "${CHECK}" "${CHECK6}" "${CHECK7}" "${BASELINE}" "${DRAFTS_LOG}" \
  "${V1_SUMMARY}" "${V2_SUMMARY}" "${PINS}" || fail "cannot hash the tools, records or pins"
if [[ "${MODE}" == "e4" ]]; then sha256sum "${V3_SUMMARY}" || fail "cannot hash the formal V3 summary"; fi
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "fixed source revision ${FIXED}"
echo "run revision (HEAD)   ${RUN_HEAD}"

# R1 of S19-7: the inherited values (a record), then the one environment of the J-1 python and of the launchers
s7_inherited > "${SESSION}/inherited_env.txt" || fail "inherited environment record"
s7_child_env "${P}" "${STAGE5_DIR_FIXED}" > "${SESSION}/child_env_refused.txt" || { cat "${SESSION}/child_env_refused.txt"; fail "child environment"; }
env -i "${S7_ENV[@]}" env | sort > "${SESSION}/child_env.txt" || fail "child environment record"
echo "inherited (record): $(grep -v '(unset)' "${SESSION}/inherited_env.txt" | cut -d= -f1 | tr '\n' ' ')"
echo "child environment: $(cut -d= -f1 "${SESSION}/child_env.txt" | tr '\n' ' ')"

# The environment part of J-1 (report 215.3 / 216.2), as in S19-6 and S19-7.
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

gate() {
  local tag="$1" d="${SESSION}/gate_$1" head
  mkdir "${d}" || fail "gate ${tag}: cannot create ${d}"
  echo "== gate ${tag}: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  head="$(git_ rev-parse HEAD)" || fail "gate ${tag}: rev-parse HEAD"
  [[ "${head}" == "${RUN_HEAD}" ]] || fail "gate ${tag}: HEAD changed to ${head}"
  git_ merge-base --is-ancestor "${FIXED}" HEAD || fail "gate ${tag}: fixed revision is not an ancestor"
  # --relative: paths as the checker names them (checks/...), not from the repository root (Stage5/checks/...)
  git_ diff --relative --name-only "${FIXED}" HEAD -- . > "${d}/stage5_diff.txt" || fail "gate ${tag}: git diff"
  check stage5_diff --record "${d}/stage5_diff.txt" --mode "${MODE}" || fail "gate ${tag}: Stage5 differs from the fixed revision beyond what the mode allows"
  git_ status --porcelain --untracked-files=all > "${d}/status.txt" || fail "gate ${tag}: git status"
  if [[ -s "${d}/status.txt" ]]; then cat "${d}/status.txt"; fail "gate ${tag}: not clean"; fi
  if [[ "${MODE}" == "prepare" ]]; then
    sha256sum -c "${LIST}" > "${d}/candidates.txt" 2>&1 || { grep -v ': OK$' "${d}/candidates.txt"; fail "gate ${tag}: sha256sum -c"; }
    check candidates --output "${d}/candidates.txt" || fail "gate ${tag}: candidate output"
    check prepare_sources --log "${DRAFTS_LOG}" || fail "gate ${tag}: the sources of the accepted P1/P2 check"
  else
    check candidates_pins --approved "${APPROVED}" || fail "gate ${tag}: candidates other than the pins, or the pins digest"
    check pins --file "${PINS}" --approved "${APPROVED}" || fail "gate ${tag}: the filled pins"
  fi
  if [[ "${MODE}" == "e4" ]]; then
    check v3_accepted --summary "${V3_SUMMARY}" || fail "gate ${tag}: the formal V3 run"
  fi
  env_record > "${d}/env.txt" 2>&1 || { cat "${d}/env.txt"; fail "gate ${tag}: environment record"; }
  check env --record "${d}/env.txt" --baseline "${BASELINE}" || fail "gate ${tag}: environment differs"
  check v1 --summary "${V1_SUMMARY}" || fail "gate ${tag}: formal V1 summary"
  check v2 --summary "${V2_SUMMARY}" || fail "gate ${tag}: formal V2 summary"
  echo "gate ${tag}: HEAD ${head}, clean, sources as allowed for ${MODE}, environment as J-1, formal V1 and V2 unchanged"
}

list_before() {  # $1 = the shared root of the next stage
  ROOT="$1"
  BEFORE="${SESSION}/before_$2.txt"
  : > "${BEFORE}" || fail "cannot write ${BEFORE}"
  if [[ -d "${ROOT}" ]]; then
    find "${ROOT}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort > "${BEFORE}" || fail "list ${ROOT}"
  fi
}

check_prepare() {  # CHECK_FN of s8_stage
  local name="$1" log="$2"
  tail -n 5 "${log}"
  check prepare --stage "${name}" --log "${log}" --root "${PREPARE_ROOT}" --before "${BEFORE}" --past "${PAST}" --head "${RUN_HEAD}"
}

prepare_stage() {  # STAGE_FN of s8_in_order
  local name="$1" extra=()
  # a run id is the UTC second: never start in the second of an earlier run (report 237)
  if ! s8_after_newest "${PREPARE_ROOT}"; then S8_WHY="run_id_second_not_free"; echo "${name}: not started (${S8_WHY})"; return 1; fi
  list_before "${PREPARE_ROOT}" "${name}"
  [[ "${name}" == "P1" ]] && extra=("S5_19_P1_INDEPENDENT_PAST_SHA256=${PAST}")
  s8_stage "${name}" "${SESSION}/${name}.log" "${P_LIMIT_SECONDS}" "${GRACE_SECONDS}" check_prepare \
    env -i "${S7_ENV[@]}" "CONFIRM_S5_19_PREPARE=${name}" "${extra[@]}" bash checks/real_h5/check_stage5_s5_19_prepare.sh "${name}"
  local rc=$?
  [[ "${rc}" == "0" ]] || echo "${name}: not passed (${S8_WHY})"
  return "${rc}"
}

check_v3() {  # CHECK_FN of s8_stage
  local log="$2"
  grep -E '^\[v3\] ' "${log}"
  check v3 --log "${log}" --root "${V3_ROOT}" --before "${BEFORE}" --approved "${APPROVED}" --pins "${PINS}"
}

check_e4() {  # CHECK_FN of s8_stage
  local log="$2"
  grep -E '^\[input_check\] ' "${log}"
  check e4 --log "${log}" --root "${E4_ROOT}" --before "${BEFORE}" --approved "${APPROVED}" --pins "${PINS}" \
    --walltime "${WALLTIME}" --head "${RUN_HEAD}"
}

gate "${MODE}"
if [[ "${MODE}" == "prepare" ]]; then
  if ! s8_in_order prepare_stage P1 P2; then
    fail "${S8_STOPPED_AT}: ${S8_WHY}; started: ${S8_STARTED[*]} (no later stage was started); the records are kept as they are"
  fi
elif [[ "${MODE}" == "e4" ]]; then
  # the private run directory (s5_19_v3/<UTC>) is shared with V3: wait past the newest run id of both shared roots
  s8_after_newest "${V3_ROOT}" || fail "e4: not started (run_id_second_not_free)"
  s8_after_newest "${E4_ROOT}" || fail "e4: not started (run_id_second_not_free)"
  list_before "${E4_ROOT}" e4
  s8_stage e4 "${SESSION}/e4.log" "$(e4_limit_seconds)" "${GRACE_SECONDS}" check_e4 \
    env -i "${S7_ENV[@]}" CONFIRM_S5_19_E4=1 "S5_19_E4_WALLTIME_MINUTES=${WALLTIME}" \
    "S5_19_APPROVED_PINS_SHA256=${APPROVED}" bash checks/real_h5/check_stage5_s5_19_inputs.sh
  erc=$?
  [[ "${erc}" == "0" ]] || fail "e4: ${S8_WHY}; the run is kept as it is"
else
  gpu_record > "${SESSION}/gpu_before.txt" 2>&1 || { cat "${SESSION}/gpu_before.txt"; fail "GPU record before the run"; }
  cat "${SESSION}/gpu_before.txt"
  check gpu --record "${SESSION}/gpu_before.txt" || fail "GPU before the run: not the expected device, or not to itself"
  # record only: what else uses the GPU during the run (the V3 processes themselves are listed too)
  setsid bash -c 'while true; do
      echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
      sleep 60
    done' > "${SESSION}/gpu_samples.txt" 2>&1 < /dev/null &
  SAMPLER=$!
  s8_after_newest "${V3_ROOT}" || fail "v3: not started (run_id_second_not_free)"
  list_before "${V3_ROOT}" v3
  s8_stage v3 "${SESSION}/v3.log" "${V3_LIMIT_SECONDS}" "${GRACE_SECONDS}" check_v3 \
    env -i "${S7_ENV[@]}" CONFIRM_S5_19_V3=1 "S5_19_V1_SUMMARY=${V1_SUMMARY}" "S5_19_V2_SUMMARY=${V2_SUMMARY}" \
    "S5_19_APPROVED_PINS_SHA256=${APPROVED}" bash checks/real_h5/check_stage5_s5_19_v3.sh
  vrc=$?
  s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; SAMPLER=""
  [[ "${vrc}" == "0" ]] || fail "v3: ${S8_WHY}; the run is kept as it is"
fi

gate end
if [[ "${MODE}" == "v3" ]]; then gpu_record > "${SESSION}/gpu_after.txt" 2>&1 || echo "WARNING: GPU record after the run failed"; fi
echo "== S19-8 ${MODE}: every stage, its check and both gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
