#!/usr/bin/env bash
# CPU synthetic checks of stage5_s5_19_memo_v3_run.sh (VB-G3 launcher; report 335 MB-V3-3, report 339 P4 R_B gates).
# No GPU: a fake parent (in place of check_stage5_s5_19_memo_v3.py), the real library with only rb_env_gate replaced,
# a fake rb_check.py (rb_tree is the REAL check_tree; the other two pass or fail on request) and a fake nvidia-smi run
# in a throw-away git repository under the system temp dir, its commit tagged with RB_REVISION of the real library (R_B), with the limits
# substituted (TOTAL 10800->16, GRACE 60->2, PARENT_MARGIN 120->1, MIN_DEADLINE 1200->2, GATE 300->2, ENV 600->2,
# FINAL 30->1; one
# copy with TOTAL->5). The reaping of the parent's children is the parent's own and is
# checked by check_dummy_s5_19_memo_v3_test.py (MB-V3-2). Run from the repository root on the real machine:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_memo_v3_run_test.sh
# Prints one line per case and "<n> cases, <f> failed"; exit 0 only when every case passes.
set -uo pipefail

: "${PY:?set PY to the environment python}"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$SRC_DIR/stage5_s5_19_memo_v3_run.sh"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/s519_memo_v3_run_test.XXXXXX")"
EXTERNAL_PID=""
cleanup() { [ -n "$EXTERNAL_PID" ] && kill "$EXTERNAL_PID" 2>/dev/null; rm -rf "$WORK"; }
trap cleanup EXIT

PASS=0; FAIL=0
check() {
  local name="$1"; shift
  if "$@"; then PASS=$((PASS + 1)); echo "PASS $name"
  else FAIL=$((FAIL + 1)); echo "FAIL $name"; tail -n 4 "$WORK/out.txt" 2>/dev/null | sed "s#$WORK#<work>#g; s#^#    | #"; fi
}

mkdir -p "$WORK/bin"
cat > "$WORK/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
case "${FAKE_SMI:-free}" in free) exit 0 ;; busy) echo "12345"; exit 0 ;; fail) exit 9 ;; esac
EOF
chmod +x "$WORK/bin/nvidia-smi"
REAL_SHA="$(command -v sha256sum)"
cat > "$WORK/bin/sha256sum" <<EOF
#!/usr/bin/env bash
# fake for report 341.3: slow / TERM-ignoring only when hashing this run's shared records (vbg3/<run id>/)
case " \$* " in *"/vbg3/"*) case "\${FAKE_SHA:-}" in
  slow) sleep 60 ;;
  ignore) trap '' TERM; sleep 60 & echo \$! > "\$FAKE_PIDFILE"; wait ;;
esac ;; esac
exec "$REAL_SHA" "\$@"
EOF
chmod +x "$WORK/bin/sha256sum"
export PATH="$WORK/bin:$PATH"

cat > "$WORK/fake_parent.py" <<'PYEOF'
import os, signal, subprocess, sys, time
argv = sys.argv[1:]
value = lambda k: argv[argv.index(k) + 1]
open(os.environ["FAKE_ARGS"], "w").write(" ".join(argv))
run_id = value("--run_id")
shared = os.path.join("..", ".tmp", "s5_19_speed", "vbg3", run_id)
os.makedirs(shared)
open(os.path.join(shared, "summary.json"), "w").write('{"status": "fake"}\n')
mode = os.environ.get("FAKE_PARENT", "ok")
if mode == "ok":
    sys.exit(0)
if mode == "fail":
    sys.exit(4)
if mode == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen(["sleep", "60"])
open(os.environ["FAKE_PIDFILE"], "w").write(str(child.pid))
while True:
    time.sleep(0.1)
PYEOF

cat > "$WORK/fake_rb_check.py" <<'PYEOF'
import importlib.util, json, os, sys
argv = sys.argv[1:]
cmd = argv[0]
open(os.environ["FAKE_GATES"], "a").write(" ".join(argv) + "\n")
if cmd == "rb_tree":   # the real check on the files the real rb_source_gate made
    spec = importlib.util.spec_from_file_location("rb", os.environ["REAL_RB"])
    rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
    value = lambda k: argv[argv.index(k) + 1]
    out = rb.check_tree(value("--diff"), value("--status"), value("--revision"))
else:
    out = {"check": cmd, "problems": ["fake_mismatch"] if os.environ.get("FAKE_RB_FAIL") == cmd else []}
out["ok"] = not out["problems"]
print(json.dumps(out))
sys.exit(0 if out["ok"] else 1)
PYEOF
export REAL_RB="$SRC_DIR/stage5_s5_19_rb_check.py"
RB_REV="$(sed -n 's/^RB_REVISION="\([0-9a-f]*\)".*/\1/p' "$SRC_DIR/stage5_s5_19_rb_lib.sh")"   # report 346: the current R_B
[ -n "$RB_REV" ] || { echo "no RB_REVISION in the library"; exit 1; }

make_repo() {  # name, TOTAL substitute
  local repo="$WORK/$1" d
  d="$repo/docs/stage5/s5-19"
  mkdir -p "$d" "$repo/Stage5/checks/real_h5" "$repo/Stage5/checks/dummy" "$repo/Stage5/stage5/s519"
  sed -e "s/^TOTAL_SECONDS=10800$/TOTAL_SECONDS=$2/" -e 's/^GRACE_SECONDS=60$/GRACE_SECONDS=2/' \
      -e 's/^PARENT_MARGIN_SECONDS=120 /PARENT_MARGIN_SECONDS=1 /' -e 's/^MIN_DEADLINE_SECONDS=1200 /MIN_DEADLINE_SECONDS=2 /' \
      -e 's/^GATE_SECONDS=300 /GATE_SECONDS=2 /' -e 's/^ENV_SECONDS=600 /ENV_SECONDS=2 /' -e 's/^FINAL_SECONDS=30 /FINAL_SECONDS=1 /' \
      "$LAUNCHER" > "$d/stage5_s5_19_memo_v3_run.sh"
  cp "$WORK/fake_rb_check.py" "$d/stage5_s5_19_rb_check.py"
  cp "$WORK/fake_parent.py" "$repo/Stage5/checks/real_h5/check_stage5_s5_19_memo_v3.py"
  echo x > "$repo/Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py"
  echo x > "$repo/Stage5/stage5/s519/geometry_memo.py"
  { cat "$SRC_DIR/stage5_s5_19_rb_lib.sh"; cat <<'LIBEOF'
rb_env_gate() {  # fake: replaces the real one only
  echo "fake environment" > "$1"
  case "${FAKE_ENV:-same}" in
    same) return 0 ;;
    slow) trap '' TERM; sleep 60 & echo $! > "$FAKE_PIDFILE"; wait ;;
    *) return 1 ;;
  esac
}
LIBEOF
  } > "$d/stage5_s5_19_rb_lib.sh"
  mkdir -p "$repo/.tmp/s5_19_speed/vbg1/old"; echo '{"status": "pass"}' > "$repo/.tmp/s5_19_speed/vbg1/old/aggregate.json"
  mkdir -p "$repo/.tmp/s5_19_speed/vbg3/20000101T000000Z"; echo old > "$repo/.tmp/s5_19_speed/vbg3/20000101T000000Z/old.json"
  echo ".tmp/" > "$repo/.gitignore"
  git -C "$repo" init -q && git -C "$repo" add -A
  git -C "$repo" -c user.name=t -c user.email=t@example.invalid commit -q -m init
  git -C "$repo" tag "$RB_REV"
  echo "$repo"
}
substituted() { [ "$(diff "$LAUNCHER" "$1/docs/stage5/s5-19/stage5_s5_19_memo_v3_run.sh" | grep -c '^>')" = 7 ]; }

run() {  # repo, env...
  local repo="$1"; shift
  sleep 1.1
  RC=0; rm -f "$WORK/args.txt" "$WORK/child.pid"; : > "$WORK/gates.log"
  local start; start="$(date +%s)"
  (cd "$repo" && env VBG12_AGGREGATE=.tmp/s5_19_speed/vbg1/old/aggregate.json VBG12_AGGREGATE_SHA256="$(printf 'a%.0s' {1..64})" \
     "$@" PY="$PY" FAKE_ARGS="$WORK/args.txt" FAKE_PIDFILE="$WORK/child.pid" FAKE_GATES="$WORK/gates.log" \
     bash docs/stage5/s5-19/stage5_s5_19_memo_v3_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
  SECONDS_USED=$(( $(date +%s) - start ))
}
started() { [ -s "$WORK/args.txt" ]; }
arg() { tr ' ' '\n' < "$WORK/args.txt" | grep -A1 -x -- "$1" | tail -n 1; }
export WORK; export -f arg started
child_gone() {
  [ -s "$WORK/child.pid" ] || return 1
  local p; p="$(cat "$WORK/child.pid")"
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null || return 0; sleep 0.3; done; return 1
}

A="$(make_repo a 16)"
check "launcher copy differs only in the seven limit lines" substituted "$A"
run "$A"
RUN_ID="$(arg --run_id)"
check "ok: exit 0; the parent got a run id, the approved aggregate SHA-256 and a deadline" bash -c "[ $RC = 0 ] && [ -n '$RUN_ID' ] && [ \"\$(arg --vbg12_aggregate_sha256)\" = \"$(printf 'a%.0s' {1..64})\" ] && [ -n \"\$(arg --deadline_seconds)\" ]"
check "the run id is the one the launcher printed, and only that run's directory is shown (not an older one)" bash -c "grep -q 'run $RUN_ID:' '$WORK/out.txt' && grep -q 'shared directory: .tmp/s5_19_speed/vbg3/$RUN_ID' '$WORK/out.txt' && ! grep -q '20000101T000000Z' '$WORK/out.txt'"
check "deadline = TERM limit - margin, and TERM limit + grace + finalization (1 + 2) stays within the total" bash -c "L=\$(sed -n 's/.*parent TERM limit \([0-9]*\)s.*/\1/p' '$WORK/out.txt'); D=\$(arg --deadline_seconds); [ \"\$D\" = \$((L - 1)) ] && [ \$((L + 2 + 3)) -le 16 ]"
G="$A/.tmp/s5_19_speed/vbg3_env/$RUN_ID"
check "P4 R_B gates: the three ran before the parent, their records (diff/status made now, env) in this run's gate directory" bash -c "for f in rb_tree_diff.txt rb_tree_status.txt rb_tree.json rb_candidates.json rb_acmp_accepted.json env.txt; do [ -f '$G/'\$f ] || exit 1; done; [ \$(wc -l < '$WORK/gates.log') = 3 ] && grep -q -- '--revision $RB_REV$' '$WORK/gates.log' && grep -qx 'rb_acmp_accepted --summary ../.tmp/s5_19_verify/acmp_runs/20261124T050828Z/summary.json' '$WORK/gates.log'"
check "report 341.3: the finalization ran (shared hashes recorded); end.txt measured after it, close to the wall clock" bash -c "grep -qx finalization=ok '$G/end.txt' && grep -qx exit=0 '$G/end.txt' && grep -q summary.json '$G/shared.sha256' && S=\$(sed -n 's/^seconds=//p' '$G/end.txt') && F=\$(sed -n 's/^finalization_started=//p' '$G/end.txt') && [ \$S -ge \$F ] && [ \$S -le 16 ] && [ \$((S - $SECONDS_USED)) -le 1 ] && [ \$(($SECONDS_USED - S)) -le 1 ]"
check "only relative paths printed" bash -c "! grep -q -- '$WORK' '$WORK/out.txt'"
check "the work tree stays clean (.tmp ignored)" bash -c "[ -z \"\$(git -C '$A' status --porcelain --untracked-files=all)\" ]"

run "$A" FAKE_PARENT=fail
check "a parent that does not pass -> its exit code (4)" bash -c "[ $RC = 4 ]"

run "$A" FAKE_PARENT=hang
check "a parent over its limit ends on TERM (rc 124) within the total (grace included)" bash -c "[ $RC = 124 ] && [ $SECONDS_USED -le 16 ]"
check "TERM: the parent's child in its group is gone" child_gone

setsid sleep 60 & EXTERNAL_PID=$!
run "$A" FAKE_PARENT=ignore
check "a parent ignoring TERM is KILLed after the grace (rc 137), within the total" bash -c "[ $RC = 137 ] && [ $SECONDS_USED -le 16 ]"
check "KILL: the parent's child in its group is gone" child_gone
check "KILL: a process outside the parent's group is not signalled" kill -0 "$EXTERNAL_PID"

run "$A" FAKE_SHA=ignore
G="$A/.tmp/s5_19_speed/vbg3_env/$(arg --run_id)"
check "report 341.3: a TERM-ignoring process under the finalization's wrapper is reaped with its group: not a success (exit 7), recorded, within the total" bash -c "[ $RC = 7 ] && grep -q 'finalize: the rest of its process group reaped' '$WORK/out.txt' && grep -qx finalization=exit_124 '$G/end.txt' && grep -qx exit=7 '$G/end.txt' && [ $SECONDS_USED -le 16 ]"
check "finalization KILL: its child is gone" child_gone
run "$A" FAKE_SHA=slow FAKE_PARENT=fail
check "a slow finalization after a failing parent: TERM (rc 124), the parent's exit code (4) kept" bash -c "[ $RC = 4 ] && grep -q 'finalize: exit=124' '$WORK/out.txt'"

B="$(make_repo b 5)"
run "$B"
check "less than one condition's time left -> refused before the parent (exit 3)" bash -c "[ $RC = 3 ] && grep -q 'less than one' '$WORK/out.txt' && ! started"

run "$A" FAKE_RB_FAIL=rb_candidates
check "P4: candidate list / pins not matching -> refused before the parent (exit 3)" bash -c "[ $RC = 3 ] && grep -q 'not the accepted R_B' '$WORK/out.txt' && ! started"
run "$A" FAKE_RB_FAIL=rb_acmp_accepted
check "P4: the accepted A-CMP record not matching -> refused before the parent (exit 3)" bash -c "[ $RC = 3 ] && ! started"
run "$A" FAKE_ENV=slow
check "an environment gate ignoring TERM is KILLed (rc 137) and refuses before the parent, within the total" bash -c "[ $RC = 3 ] && grep -q 'env_gate: exit=137' '$WORK/out.txt' && ! started && [ $SECONDS_USED -le 16 ]"
check "env gate KILL: its child is gone" child_gone
C="$(make_repo c 16)"
echo y >> "$C/Stage5/stage5/s519/geometry_memo.py"
git -C "$C" -c user.name=t -c user.email=t@example.invalid commit -q -am "another Stage5, committed: the tree is clean"
run "$C"
check "P4: a clean tree whose Stage5 differs from R_B -> refused before the parent (exit 3)" bash -c "[ $RC = 3 ] && ! started && grep -q differs_from_rb:1 \$(ls -d '$C'/.tmp/s5_19_speed/vbg3_env/*/ | tail -1)rb_tree.json"

run "$A" FAKE_ENV=differs
check "an environment different from J-1 refuses before the parent (exit 3)" bash -c "[ $RC = 3 ] && grep -q 'differs from J-1' '$WORK/out.txt' && ! started"
run "$A" FAKE_SMI=busy
check "a GPU compute process refuses before the parent (exit 3)" bash -c "[ $RC = 3 ] && ! started"
run "$A" FAKE_SMI=fail
check "an nvidia-smi failure refuses before the parent (exit 3)" bash -c "[ $RC = 3 ] && ! started"
echo dirty > "$A/untracked.txt"
run "$A"
check "a dirty work tree refuses before the parent (exit 3)" bash -c "[ $RC = 3 ] && ! started"
rm -f "$A/untracked.txt"
run "$A" VBG12_AGGREGATE_SHA256=
check "no approved aggregate SHA-256 -> refused (non-zero), parent not started" bash -c "[ $RC != 0 ] && ! started"
RC=0; (cd "$A" && env -u PY VBG12_AGGREGATE=x VBG12_AGGREGATE_SHA256=y bash docs/stage5/s5-19/stage5_s5_19_memo_v3_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
check "PY unset refused (non-zero)" bash -c "[ $RC != 0 ]"

echo "$((PASS + FAIL)) cases, $FAIL failed"
[ "$FAIL" = 0 ]
