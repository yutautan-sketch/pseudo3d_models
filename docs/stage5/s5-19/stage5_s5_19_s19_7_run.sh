#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-7 (formal V2: GPU, the real PointNeXt-S, synthetic point clouds and synthetic runs only),
# report 222/224. Runs the unchanged V2 launcher of the fixed source revision ONCE, gated on the formal V1 run.
#
#   gate (as S19-6, every command's exit code checked; the J-1 check runs in the launcher's environment)
#   -> formal V1 summary unchanged -> GPU before the run: the expected device, no compute process
#   -> GPU sampling every 60 s (record only) -> V2 launcher in its own process group, limit 3 h
#   -> check of this run -> gate -> GPU after the run
#
# R1 (report 223): one environment, S7_ENV of stage5_s5_19_s19_7_lib.sh, for the J-1 python and the launcher:
#   env -i, PYTHON / STAGE5_DIR / CONDA_PREFIX bound to the checked values, a short allowlist; an inherited
#   CONDA_PREFIX of another environment is refused. CUDA_VISIBLE_DEVICES is not set, so the launcher sees the
#   one GPU that the GPU check found (cuda:0). The inherited values are recorded.
# R2: the launcher and the sampler run in their own process groups. On the time limit or a TERM / HUP / INT to
#   this script the whole launcher group gets TERM, KILL after 60 s, and is reaped before the session is saved;
#   nothing after it runs. Unrelated GPU processes are never touched.
#
# Every record goes into a NEW session directory ../.tmp/s5_19_s19_7/<UTC>/ (never reused). On every exit the
# session is made read-only and its hashes are printed; the state of a new V2 run directory (size, a left
# work/ directory) is printed too. No automatic rerun, no deletion, no change of thresholds or expectations.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_7_run.sh > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# Exit 0 = the launcher exited 0, the check of this run is ok and both gates passed (still not the acceptance:
# review_required, e.g. H4, is for the management chat); 1 = stopped ("STOP: ..." says where).
# ------------------------------------------------------------
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
LIB="$(dirname "${SELF}")/stage5_s5_19_s19_7_lib.sh"
STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"
FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
LIST="../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256"
CHECK="../docs/stage5/s5-19/stage5_s5_19_s19_7_check.py"
CHECK6="../docs/stage5/s5-19/stage5_s5_19_s19_6_check.py"
BASELINE="../.tmp/log_261108_s216_j1.log"
V1_SUMMARY="../.tmp/s5_19_verify/v1_runs/20261108T153247Z/summary.json"
V2_ROOT="../.tmp/s5_19_verify/v2_runs"
LIMIT_SECONDS=10800   # 3 h for the launcher (report 223.1-2)
GRACE_SECONDS=60
SESSION=""
SAMPLER=""
BEFORE=""
IN_WAIT=0

# shellcheck source=stage5_s5_19_s19_7_lib.sh
source "${LIB}" || { echo "STOP: cannot read ${LIB}"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
git_() { git --no-optional-locks "$@"; }
check() { "${P}" -I "${CHECK}" "$@"; }

new_runs() {  # V2 run directories that were not there before this session
  [[ -n "${BEFORE}" && -f "${BEFORE}" && -d "${V2_ROOT}" ]] || return 0
  find "${V2_ROOT}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort | comm -13 "${BEFORE}" -
}

finish() {
  local rc=$? r
  trap - EXIT INT TERM HUP
  if [[ -n "${S7_PID}" ]]; then echo "stopping the launcher group ${S7_PID}: left $(s7_stop "${S7_PID}" "${GRACE_SECONDS}")"; fi
  if [[ -n "${SAMPLER}" ]]; then s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; fi
  for r in $(new_runs); do
    echo "== V2 run ${V2_ROOT}/${r}: $(du -sk "${V2_ROOT}/${r}" | cut -f1) KiB, work/ $([[ -d "${V2_ROOT}/${r}/work" ]] && echo left || echo removed)"
    ls -l "${V2_ROOT}/${r}"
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
  [[ "${IN_WAIT}" == "1" ]] || exit 1   # while waiting, s7_wait stops the group first; the caller then stops
}
trap finish EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

cd "${STAGE5_DIR_FIXED}" || fail "stage5_dir_unavailable"
[[ -x "${P}" ]] || fail "python_unavailable"
for tool in nvidia-smi setsid ps awk comm; do command -v "${tool}" > /dev/null || fail "${tool}_unavailable"; done

SESSION="../.tmp/s5_19_s19_7/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || { SESSION=""; fail "session directory exists; refusing to reuse it"; }

echo "== S19-7 session ${SESSION}"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
sha256sum "${SELF}" "${LIB}" "${CHECK}" "${CHECK6}" "${BASELINE}" "${V1_SUMMARY}" || fail "cannot hash the tools, baseline or V1 summary"
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "fixed source revision ${FIXED}"
echo "run revision (HEAD)   ${RUN_HEAD}"

# R1: the inherited values (a record), then the one environment of the J-1 python and of the launcher
s7_inherited > "${SESSION}/inherited_env.txt" || fail "inherited environment record"
s7_child_env "${P}" "${STAGE5_DIR_FIXED}" > "${SESSION}/child_env_refused.txt" || { cat "${SESSION}/child_env_refused.txt"; fail "child environment"; }
env -i "${S7_ENV[@]}" env | sort > "${SESSION}/child_env.txt" || fail "child environment record"
echo "inherited (record): $(grep -v '(unset)' "${SESSION}/inherited_env.txt" | cut -d= -f1 | tr '\n' ' ')"
echo "child environment: $(cut -d= -f1 "${SESSION}/child_env.txt" | tr '\n' ' ')"

# The environment part of J-1 (report 215.3 / 216.2): the same commands and output; every command is checked.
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
  git_ diff --name-only "${FIXED}" HEAD -- . > "${d}/stage5_diff.txt" || fail "gate ${tag}: git diff"
  [[ ! -s "${d}/stage5_diff.txt" ]] || fail "gate ${tag}: Stage5 differs from the fixed revision"
  git_ status --porcelain --untracked-files=all > "${d}/status.txt" || fail "gate ${tag}: git status"
  if [[ -s "${d}/status.txt" ]]; then cat "${d}/status.txt"; fail "gate ${tag}: not clean"; fi
  sha256sum -c "${LIST}" > "${d}/candidates.txt" 2>&1 || { grep -v ': OK$' "${d}/candidates.txt"; fail "gate ${tag}: sha256sum -c"; }
  check candidates --output "${d}/candidates.txt" || fail "gate ${tag}: candidate output"
  env_record > "${d}/env.txt" 2>&1 || { cat "${d}/env.txt"; fail "gate ${tag}: environment record"; }
  check env --record "${d}/env.txt" --baseline "${BASELINE}" || fail "gate ${tag}: environment differs"
  check v1 --summary "${V1_SUMMARY}" || fail "gate ${tag}: formal V1 summary"
  echo "gate ${tag}: HEAD ${head}, clean, 98 OK, environment as J-1, formal V1 unchanged"
}

gate v2
gpu_record > "${SESSION}/gpu_before.txt" 2>&1 || { cat "${SESSION}/gpu_before.txt"; fail "GPU record before the run"; }
cat "${SESSION}/gpu_before.txt"
check gpu --record "${SESSION}/gpu_before.txt" || fail "GPU before the run: not the expected device, or not to itself"

# record only: what else uses the GPU during the run (the V2 processes themselves are listed too)
setsid bash -c 'while true; do
    echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
    sleep 60
  done' > "${SESSION}/gpu_samples.txt" 2>&1 < /dev/null &
SAMPLER=$!

BEFORE="${SESSION}/v2.before.txt"
: > "${BEFORE}" || fail "cannot write ${BEFORE}"
if [[ -d "${V2_ROOT}" ]]; then
  find "${V2_ROOT}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort > "${BEFORE}" || fail "list ${V2_ROOT}"
fi
LOG="${SESSION}/v2.log"
echo "== stage v2: start $(date -u +%Y-%m-%dT%H:%M:%SZ) (limit ${LIMIT_SECONDS} s, then TERM and KILL after ${GRACE_SECONDS} s)"
s7_start "${LOG}" env -i "${S7_ENV[@]}" CONFIRM_S5_19_V2=1 S5_19_V1_SUMMARY="${V1_SUMMARY}" \
  bash checks/dummy/check_dummy_s5_19_v2.sh || { kill -TERM "${S7_PID}" 2>/dev/null; S7_PID=""; fail "v2: the launcher is not in its own process group; TERM sent to it"; }
echo "launcher process group ${S7_PID}"
IN_WAIT=1
s7_wait "${S7_PID}" "${LIMIT_SECONDS}" "${GRACE_SECONDS}"
IN_WAIT=0
rc="${S7_RC}"
echo "== stage v2: exit=${rc} $(date -u +%Y-%m-%dT%H:%M:%SZ), processes left in its group: ${S7_LEFT}"
s7_stop "${SAMPLER}" 2 > /dev/null; wait "${SAMPLER}" 2> /dev/null; SAMPLER=""
[[ "${S7_INTERRUPTED}" == "1" ]] && fail "v2: interrupted; the launcher group was stopped (left ${S7_LEFT}); the run is kept as it is"
[[ "${S7_TIMED_OUT}" == "1" ]] && fail "v2: time limit reached; the launcher group was stopped (left ${S7_LEFT}); the run is kept as it is"
grep -E '^\[v2\] (comparator self-check|G-record self-check|V1 gate|run directory)' "${LOG}"
tail -n 10 "${LOG}"
crc=0
check stage --log "${LOG}" --root "${V2_ROOT}" --before "${BEFORE}" || crc=$?   # also on a launcher failure, as a record
[[ "${rc}" == "0" ]] || fail "v2: launcher exit=${rc}"
[[ "${crc}" == "0" ]] || fail "v2: check of this run"
[[ "${S7_LEFT}" == "0" ]] || fail "v2: processes of the launcher group were left"

gate end
gpu_record > "${SESSION}/gpu_after.txt" 2>&1 || echo "WARNING: GPU record after the run failed"
echo "== V2 run, its check and both gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
