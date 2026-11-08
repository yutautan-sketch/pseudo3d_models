#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-6 (formal CPU synthetic verification), report 219. Runs the five stages
#   selftest -> A-CMP -> 4e-4 self-checks -> V1 -> regression
# with the unchanged launchers of the fixed source revision, and stops at the first problem.
#
# Before every stage (gate, report 218 R1/R3):
#   HEAD equals the HEAD at the start; the fixed revision is its ancestor; no Stage5/ difference
#   between them; empty `git status`; `sha256sum -c` of the 98 candidates exits 0 and its full output
#   is saved and checked path by path; the environment (externals, python, torch, openpoints, native
#   extension) equals the J-1 record of report 217.2.
# After every stage (R2): the launcher exits 0, and stage5_s5_19_s19_6_check.py finds exactly one new
#   run directory, the one the launcher printed, and checks counts, collection, required pass,
#   printed hashes and recorded sources against the candidate list.
#
# Every record goes into a NEW session directory ../.tmp/s5_19_s19_6/<UTC>/ (an existing one is never
# reused). No automatic rerun: on a problem the session and the run directories are kept and it stops.
#
#   cd /mnt/data/3d_projects/models/Stage5
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_6_run.sh > ../.tmp/<log> 2>&1; echo "exit=$?" >> ../.tmp/<log>
#
# Exit 0 = all five stages and all gates passed; 1 = stopped (the line "STOP: ..." says where).
# ------------------------------------------------------------
set -uo pipefail

STAGE5_DIR="/mnt/data/3d_projects/models/Stage5"
FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"
P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"
LIST="../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256"
CHECK="../docs/stage5/s5-19/stage5_s5_19_s19_6_check.py"
BASELINE="../.tmp/log_261108_s216_j1.log"
V="../.tmp/s5_19_verify"

fail() { echo "STOP: $*"; exit 1; }
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
git_() { git --no-optional-locks "$@"; }

cd "${STAGE5_DIR}" || fail "stage5_dir_unavailable"
[[ -x "${P}" ]] || fail "python_unavailable"

SESSION="../.tmp/s5_19_s19_6/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$(dirname "${SESSION}")" || fail "cannot create the session root"
mkdir "${SESSION}" || fail "session directory exists; refusing to reuse it"

echo "== S19-6 session ${SESSION}"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
sha256sum "${SELF}" "${CHECK}" "${BASELINE}" || fail "cannot hash the driver, checker or baseline"
RUN_HEAD="$(git_ rev-parse HEAD)" || fail "rev-parse HEAD"
echo "fixed source revision ${FIXED}"
echo "run revision (HEAD)   ${RUN_HEAD}"

# The same commands, in the same order, as the environment part of J-1 (report 215.3 / 216.2).
env_record() {
  echo "== PointNeXt"; git_ -C external/PointNeXt rev-parse HEAD
  git_ -C external/PointNeXt ls-tree HEAD openpoints
  git_ -C external/PointNeXt status --short; echo "(end)"
  echo "== OpenPoints"; git_ -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}"
  git_ -C external/PointNeXt/openpoints status --short; echo "(end)"
  echo "== python, torch, openpoints, native"
  CUDA_VISIBLE_DEVICES="" "${P}" - <<"EOF"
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

check() { "${P}" -I "${CHECK}" "$@"; }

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
  echo "gate ${tag}: HEAD ${head}, clean, 98 OK, environment as J-1"
}

# stage <name> <run root or ""> <launcher ...>
stage() {
  local name="$1" root="$2" rc=0 log="${SESSION}/$1.log" before="${SESSION}/$1.before.txt"
  shift 2
  gate "${name}"
  : > "${before}" || fail "${name}: cannot write ${before}"
  if [[ -n "${root}" && -d "${root}" ]]; then
    find "${root}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort > "${before}" || fail "${name}: list ${root}"
  fi
  echo "== stage ${name}: start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$@" > "${log}" 2>&1 || rc=$?
  echo "== stage ${name}: exit=${rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  tail -n 6 "${log}"
  [[ "${rc}" == "0" ]] || fail "${name}: launcher exit=${rc}; later stages not run"
  check stage --name "${name}" --log "${log}" --root "${root}" --before "${before}" --stdout "${log}" \
    || fail "${name}: stage check; later stages not run"
}

stage selftest "" bash checks/dummy/check_dummy_s5_19_selftest.sh
stage acmp "${V}/acmp_runs" bash checks/dummy/check_dummy_s5_19_acmp.sh
stage 4e4 "${V}/cpu_4e4" bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh
stage v1 "${V}/v1_runs" bash checks/dummy/check_dummy_s5_19_v1.sh
stage regression "${V}/regression_runs" bash checks/dummy/check_dummy_s5_19_regression.sh
gate end

chmod -R a-w "${SESSION}" 2>/dev/null || true
echo "== session files"
find "${SESSION}" -type f | sort | xargs sha256sum
echo "== all five stages and all gates passed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
