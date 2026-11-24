# S5-19 shared functions of the R_B launchers (geometry memo verification VB-G1..G3, and later the seed 100/200
# launcher). Sourced, never run. Report 330.2: before any GPU work, the CURRENT environment is recorded and compared
# with the J-1 baseline (a past match is not taken for a present one).
#
#   rb_env_gate RECORD   writes the environment record (the same sections as the phase 2 gate) to RECORD (a path
#                        relative to the repository root) and compares it with the J-1 log by
#                        stage5_s5_19_s19_8_check.py env; returns non-zero on any difference or failure.
# Needs PY (the environment python) and the repository root as the current directory.

RB_BASELINE=".tmp/log_261108_s216_j1.log"
RB_CHECK8="docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
RB_S7_LIB="docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh"

rb_env_record() {  # from Stage5/, as the phase 2 gate's env_record
  echo "== PointNeXt"
  git --no-optional-locks -C external/PointNeXt rev-parse HEAD || return 1
  git --no-optional-locks -C external/PointNeXt ls-tree HEAD openpoints || return 1
  git --no-optional-locks -C external/PointNeXt status --short || return 1
  echo "(end)"
  echo "== OpenPoints"
  git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}" || return 1
  git --no-optional-locks -C external/PointNeXt/openpoints status --short || return 1
  echo "(end)"
  echo "== python, torch, openpoints, native"
  env -i "${S7_ENV[@]}" CUDA_VISIBLE_DEVICES="" "${PY}" - <<"EOF" || return 1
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

rb_env_gate() {
  local record="$1" stage5
  # shellcheck source=/dev/null
  source "${RB_S7_LIB}" || { echo "rb_env_gate: cannot read ${RB_S7_LIB}"; return 1; }
  stage5="$(pwd)/Stage5"
  s7_child_env "${PY}" "${stage5}" || return 1
  (cd Stage5 && rb_env_record) > "${record}" 2>&1 || { echo "rb_env_gate: environment record failed"; return 1; }
  (cd Stage5 && "${PY}" -I "../${RB_CHECK8}" env --record "../${record}" --baseline "../${RB_BASELINE}")
}

# Report 339 MB-P3-1: the R_B source gates at launch, before any GPU target or parent.
RB_REVISION="c5333b9"     # report 337: R_B is the Stage5 content of this commit (rb_check.py refuses another)
RB_ACMP_SUMMARY=".tmp/s5_19_verify/acmp_runs/20261124T050828Z/summary.json"   # the accepted A-CMP run at R_B (339.1)
RB_CHECK="docs/stage5/s5-19/stage5_s5_19_rb_check.py"

#   rb_source_gate OUT   OUT is this run's new directory (relative to the repository root). The diff against
#                        RB_REVISION and the status of the whole work tree are made NOW into OUT (never an earlier
#                        file), then rb_tree, rb_candidates and rb_acmp_accepted each write their JSON line to OUT;
#                        all three run (complete record) and any failure returns non-zero.
rb_source_gate() {
  local out="$1" rc=0
  (cd Stage5 && git --no-optional-locks diff --relative --name-only "${RB_REVISION}" HEAD -- .) \
    > "${out}/rb_tree_diff.txt" || { echo "rb_source_gate: git diff against ${RB_REVISION} failed"; return 1; }
  git --no-optional-locks status --porcelain --untracked-files=all > "${out}/rb_tree_status.txt" \
    || { echo "rb_source_gate: git status failed"; return 1; }
  (cd Stage5 && "${PY}" "../${RB_CHECK}" rb_tree --diff "../${out}/rb_tree_diff.txt" \
     --status "../${out}/rb_tree_status.txt" --revision "${RB_REVISION}") > "${out}/rb_tree.json" || rc=1
  (cd Stage5 && "${PY}" "../${RB_CHECK}" rb_candidates) > "${out}/rb_candidates.json" || rc=1
  (cd Stage5 && "${PY}" "../${RB_CHECK}" rb_acmp_accepted --summary "../${RB_ACMP_SUMMARY}") \
    > "${out}/rb_acmp_accepted.json" || rc=1
  cat "${out}/rb_tree.json" "${out}/rb_candidates.json" "${out}/rb_acmp_accepted.json"
  return "${rc}"
}

# Report 339 MB-P3-2: one deadline for the whole launcher. The launcher sets RB_DEADLINE (epoch seconds: its start +
# its total), RB_GRACE (the KILL grace) and, once its run directory exists, RB_STEPS (an absolute path: one line per
# step is appended there too).
#   rb_fits STEP BUDGET AFTER   0 when BUDGET + RB_GRACE + AFTER seconds are left before RB_DEADLINE (AFTER: what the
#                               launcher keeps for the steps that must follow); else prints why and returns 1
#   rb_timed STEP BUDGET CMD... runs CMD under timeout (TERM to its process group at BUDGET, KILL RB_GRACE later) and
#                               returns its exit code (124 / 137 on time); a step started after rb_fits ends in time
rb_note() { echo "$*" >&2; if [ -n "${RB_STEPS:-}" ]; then echo "$*" >> "${RB_STEPS}"; fi; }
rb_fits() {
  local left need=$(( $2 + RB_GRACE + $3 ))
  left=$(( RB_DEADLINE - $(date -u +%s) ))
  [ "${left}" -ge "${need}" ] && return 0
  rb_note "stop: $1 needs ${need}s, ${left}s left before the deadline"; return 1
}
rb_timed() {
  local step="$1" budget="$2" t0 rc=0; shift 2
  t0="$(date -u +%s)"
  timeout --kill-after="${RB_GRACE}s" "${budget}s" "$@" || rc=$?
  rb_note "${step}: exit=${rc} seconds=$(( $(date -u +%s) - t0 ))"
  return "${rc}"
}
