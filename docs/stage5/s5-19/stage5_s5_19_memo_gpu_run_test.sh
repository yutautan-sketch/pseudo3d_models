#!/usr/bin/env bash
# CPU synthetic checks of stage5_s5_19_memo_gpu_run.sh (report 326.3 (b); report 339 MB-P3-1 / MB-P3-2). No GPU: a
# fake verifier, a fake nvidia-smi and a fake rb_check.py (rb_tree is the REAL check_tree on the diff/status the real
# rb_source_gate makes; rb_candidates / rb_acmp_accepted pass or fail on request) run in a throw-away git repository
# under the system temp dir, whose commit is tagged with RB_REVISION of the real library (R_B). The library is the real one with only rb_env_gate
# replaced. The launcher's limits are substituted (PER_TARGET 900->3, GRACE 60->1, TOTAL 6600->600, GATE 300->2,
# ENV 600->2, AGGREGATE 300->2, FINAL 30->1; copies with TOTAL->20 and ->4). Report 341.3: a fake sha256sum makes the
# finalization slow or TERM-ignoring on request (only when it hashes the records). Run from the repository root on the real
# machine:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run_test.sh
# Prints one line per case and "<n> cases, <f> failed"; exit 0 only when every case passes.
set -uo pipefail

: "${PY:?set PY to the environment python}"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$SRC_DIR/stage5_s5_19_memo_gpu_run.sh"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/s519_memo_gpu_run_test.XXXXXX")"
EXTERNAL_PID=""
cleanup() { [ -n "$EXTERNAL_PID" ] && kill "$EXTERNAL_PID" 2>/dev/null; chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"; }
trap cleanup EXIT

PASS=0; FAIL=0
check() {  # on a failure the end of the launcher output is shown (relative paths only)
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
# fake for report 341.3: slow / TERM-ignoring only when hashing the run's records (*.jsonl, the finalization)
case " \$* " in *".jsonl "*) case "\${FAKE_SHA:-}" in
  slow) sleep 60 ;;
  ignore) trap '' TERM; sleep 60 & echo \$! > "\$FAKE_PIDFILE"; wait ;;
esac ;; esac
exec "$REAL_SHA" "\$@"
EOF
chmod +x "$WORK/bin/sha256sum"
export PATH="$WORK/bin:$PATH"

cat > "$WORK/fake_verifier.py" <<'PYEOF'
import os, signal, subprocess, sys, time
argv = sys.argv[1:]
log = os.environ["FAKE_CALLS"]

def hang(mode):
    if mode == "ignore":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(["sleep", "60"])
    open(os.environ["FAKE_PIDFILE"], "w").write(str(child.pid))
    if mode == "term":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(6))
    while True:
        time.sleep(0.1)

if "--aggregate" in argv:
    open(log, "a").write("aggregate " + " ".join(a.split("=")[0] for a in argv if "=" in a) + "\n")
    print('{"status": "fake"}'); sys.stdout.flush()
    mode = os.environ.get("FAKE_AGG", "0")
    if mode.isdigit():
        sys.exit(int(mode))
    hang(mode)
part, preset, out = (argv[argv.index(k) + 1] for k in ("--part", "--preset", "--out"))
work = argv[argv.index("--work") + 1] if "--work" in argv else "-"
open(log, "a").write(f"{part} {preset} work={'yes' if work != '-' else 'no'}\n")
with open(out, "x") as handle:
    handle.write('{"kind": "header"}\n')
time.sleep(float(os.environ.get("FAKE_TARGET_SLEEP", "0")))
mode = os.environ.get(f"FAKE_{part}_{preset}".replace("-", "_"), "ok")
if mode == "ok":
    sys.exit(0)
if mode == "fail":
    sys.exit(4)
hang(mode)
PYEOF

cat > "$WORK/fake_rb_check.py" <<'PYEOF'
import importlib.util, json, os, sys, time
argv = sys.argv[1:]
cmd = argv[0]
open(os.environ["FAKE_GATES"], "a").write(" ".join(argv) + "\n")
if os.environ.get("FAKE_RB_SLOW") == cmd:
    time.sleep(60)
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
  mkdir -p "$d" "$repo/Stage5/checks/dummy" "$repo/Stage5/stage5/s519"
  sed -e 's/^PER_TARGET_SECONDS=900$/PER_TARGET_SECONDS=3/' -e 's/^GRACE_SECONDS=60$/GRACE_SECONDS=1/' \
      -e "s/^TOTAL_SECONDS=6600 /TOTAL_SECONDS=$2 /" -e 's/^GATE_SECONDS=300 /GATE_SECONDS=2 /' \
      -e 's/^ENV_SECONDS=600 /ENV_SECONDS=2 /' -e 's/^AGGREGATE_SECONDS=300 /AGGREGATE_SECONDS=2 /' \
      -e 's/^FINAL_SECONDS=30 /FINAL_SECONDS=1 /' "$LAUNCHER" > "$d/stage5_s5_19_memo_gpu_run.sh"
  cp "$WORK/fake_verifier.py" "$repo/Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py"
  cp "$WORK/fake_rb_check.py" "$d/stage5_s5_19_rb_check.py"
  for f in geometry_memo model trainer; do echo x > "$repo/Stage5/stage5/s519/$f.py"; done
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
  echo ".tmp/" > "$repo/.gitignore"
  git -C "$repo" init -q && git -C "$repo" add -A
  git -C "$repo" -c user.name=t -c user.email=t@example.invalid commit -q -m init
  git -C "$repo" tag "$RB_REV"
  echo "$repo"
}
substituted() { [ "$(diff "$LAUNCHER" "$1/docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh" | grep -c '^>')" = 7 ]; }

run() {  # repo, env... (the run directory is named by the UTC second: wait so that every run gets a new one)
  local repo="$1"; shift
  sleep 1.1
  RC=0; : > "$WORK/calls.log"; : > "$WORK/gates.log"; rm -f "$WORK/child.pid"
  local start; start="$(date +%s)"
  (cd "$repo" && env "$@" PY="$PY" FAKE_CALLS="$WORK/calls.log" FAKE_GATES="$WORK/gates.log" \
     FAKE_PIDFILE="$WORK/child.pid" bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
  SECONDS_USED=$(( $(date +%s) - start ))
  D="$(ls -d "$repo"/.tmp/s5_19_speed/vbg1/*/ 2>/dev/null | tail -1)"; D="${D%/}"
}
calls() { grep -c "^$1 " "$WORK/calls.log"; }
end_is() { grep -qx "$1" "$D/end.txt"; }                   # a line of this run's end record
end_matches_wall() {  # the end record's seconds (taken after the finalization) against the wall clock of the run
  local s f; s="$(sed -n 's/^seconds=//p' "$D/end.txt")"; f="$(sed -n 's/^finalization_started=//p' "$D/end.txt")"
  [ -n "$s" ] && [ "$s" -ge "$f" ] && [ $((s - SECONDS_USED)) -le 1 ] && [ $((SECONDS_USED - s)) -le 1 ]
}
end_seconds_within() { local s; s="$(sed -n 's/^seconds=//p' "$D/end.txt")"; [ -n "$s" ] && [ "$s" -le "$1" ]; }
nothing_started() { [ ! -s "$WORK/calls.log" ]; }
export WORK D; export -f calls end_is end_seconds_within end_matches_wall nothing_started
order_ok() {  # g1 x9, then g2 x9 (each with --work), then capacity x9, then the aggregate over all three
  local want="" p
  for part in g1 g2 capacity; do for p in C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4; do
    if [ "$part" = g2 ]; then want+="$part $p work=yes"$'\n'; else want+="$part $p work=no"$'\n'; fi
  done; done
  [ "$(grep -v '^aggregate' "$WORK/calls.log")"$'\n' = "$want" ]
}
child_gone() {  # the pid file must exist (a step that never started proves nothing)
  [ -s "$WORK/child.pid" ] || return 1
  local p; p="$(cat "$WORK/child.pid")"
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null || return 0; sleep 0.3; done; return 1
}
gate_records() { local f; for f in rb_tree_diff.txt rb_tree_status.txt rb_tree.json rb_candidates.json rb_acmp_accepted.json; do [ -f "$D/$f" ] || return 1; done; }
export -f gate_records

A="$(make_repo a 600)"
check "launcher copy differs only in the seven limit lines" substituted "$A"
run "$A"; export D
check "all ok: exit 0, end record completed / exit=0 within the total" bash -c "[ $RC = 0 ] && grep -q '^exit=0$' '$WORK/out.txt' && end_is stop_reason=completed && end_is exit=0 && end_seconds_within 600"
check "order: 27 targets in the fixed order" order_ok
check "aggregate called once with nine of each part (27 names)" bash -c "[ \$(grep -c '^aggregate' '$WORK/calls.log') = 1 ] && [ \$(grep '^aggregate' '$WORK/calls.log' | wc -w) = 28 ]"
check "report 341.3: the finalization ran inside the run (records.sha256: 27 records + aggregate), end.txt after it and close to the wall clock" bash -c "end_is finalization=ok && [ \$(wc -l < '$D/records.sha256') = 28 ] && [ ! -w '$D/records.sha256' ] && SECONDS_USED=$SECONDS_USED end_matches_wall"
check "27 records and the aggregate in a new run directory, made read-only" bash -c "[ \$(ls '$D'/*.jsonl | wc -l) = 27 ] && [ -f '$D/aggregate.json' ] && [ ! -w '$D/g1_C0.jsonl' ] && [ ! -w '$D/end.txt' ]"
check "MB-P3-1: the three R_B gates ran before the environment gate and any target, their records in this run" bash -c "gate_records && [ -f '$D/env.txt' ] && [ \$(wc -l < '$WORK/gates.log') = 3 ] && grep -q 'rb_gates: exit=0' '$D/steps.txt' && [ \"\$(head -n 2 '$D/steps.txt' | cut -d: -f1 | tr '\n' ' ')\" = 'rb_gates env_gate ' ]"
check "rb_tree got the diff/status made in this run and the library's revision; rb_acmp_accepted the accepted summary" bash -c "grep -q \"^rb_tree --diff ../${D#"$A"/}/rb_tree_diff.txt --status ../${D#"$A"/}/rb_tree_status.txt --revision $RB_REV$\" '$WORK/gates.log' && grep -qx 'rb_acmp_accepted --summary ../.tmp/s5_19_verify/acmp_runs/20261124T050828Z/summary.json' '$WORK/gates.log'"
check "only relative paths printed" bash -c "! grep -q -- '$WORK' '$WORK/out.txt'"
check "the work tree stays clean (.tmp ignored)" bash -c "[ -z \"\$(git -C '$A' status --porcelain --untracked-files=all)\" ]"

run "$A" FAKE_AGG=4; export D
check "aggregate not pass -> exit 4, recorded" bash -c "[ $RC = 4 ] && grep -q '^aggregate: exit=4 ' '$WORK/out.txt' && end_is stop_reason=aggregate:exit_4"

run "$A" FAKE_g2_C1_2=fail; export D
check "a failing target (g2 C1-2) stops everything after it: no capacity, no aggregate, exit 4" bash -c "[ $RC = 4 ] && [ \$(calls g2) = 4 ] && [ \$(calls capacity) = 0 ] && [ \$(grep -c '^aggregate' '$WORK/calls.log') = 0 ] && end_is stop_reason=target:g2_C1-2:exit_4"
check "the records made before the stop are kept, read-only" bash -c "[ \$(ls '$D'/*.jsonl | wc -l) = 13 ] && [ ! -w '$D/g2_C1-2.jsonl' ]"

run "$A" FAKE_g1_C0=term; export D
check "a target over its limit ends on TERM (rc 124), the run stops" bash -c "[ $RC = 4 ] && grep -q 'g1 C0: exit=124' '$WORK/out.txt' && [ \$(calls g1) = 1 ]"
check "TERM: the target's child is gone" child_gone

setsid sleep 60 & EXTERNAL_PID=$!
run "$A" FAKE_capacity_C0=ignore; export D
check "TERM ignored -> KILL after the grace (rc 137), the run stops" bash -c "[ $RC = 4 ] && grep -q 'capacity C0: exit=137' '$WORK/out.txt' && [ \$(calls capacity) = 1 ]"
check "KILL: the target's child is gone" child_gone
check "KILL: a process outside the target's group is not signalled" kill -0 "$EXTERNAL_PID"

run "$A" FAKE_AGG=ignore; export D
check "MB-P3-2: an aggregate ignoring TERM is KILLed within its budget + grace (rc 137), recorded" bash -c "[ $RC = 137 ] && grep -q 'aggregate: exit=137 seconds=[0-4]$' '$WORK/out.txt' && end_is stop_reason=aggregate:exit_137"
check "aggregate KILL: its child is gone" child_gone

run "$A" FAKE_RB_FAIL=rb_candidates; export D
check "MB-P3-1: candidate list / pins not matching -> refused (exit 3), no environment gate, no target; all three gate records kept" bash -c "[ $RC = 3 ] && grep -q 'not the accepted R_B' '$WORK/out.txt' && nothing_started && [ ! -e '$D/env.txt' ] && gate_records && end_is stop_reason=refused:rb_gates:exit_1"
run "$A" FAKE_RB_FAIL=rb_acmp_accepted; export D
check "MB-P3-1: the accepted A-CMP record not matching -> refused (exit 3), no target" bash -c "[ $RC = 3 ] && nothing_started && grep -q fake_mismatch '$D/rb_acmp_accepted.json'"
run "$A" FAKE_RB_SLOW=rb_candidates; export D
check "MB-P3-2: a gate over its budget ends on TERM (rc 124), refused, no target" bash -c "[ $RC = 3 ] && grep -q 'rb_gates: exit=124' '$WORK/out.txt' && nothing_started"
run "$A" FAKE_ENV=slow; export D
check "MB-P3-2: an environment gate ignoring TERM is KILLed (rc 137), refused, no target" bash -c "[ $RC = 3 ] && grep -q 'env_gate: exit=137' '$WORK/out.txt' && nothing_started && end_is stop_reason=refused:env_gate:exit_137"
check "env gate KILL: its child is gone" child_gone

run "$A" FAKE_SHA=slow; export D
check "report 341.3: a finalization over its budget ends on TERM (rc 124): not a success (exit 7), the records kept, recorded" bash -c "[ $RC = 7 ] && grep -q 'finalize: exit=124' '$WORK/out.txt' && end_is finalization=exit_124 && end_is stop_reason=completed && end_is exit=7 && [ \$(ls '$D'/*.jsonl | wc -l) = 27 ] && [ -f '$D/aggregate.json' ] && [ ! -w '$D/end.txt' ] && SECONDS_USED=$SECONDS_USED end_matches_wall"
run "$A" FAKE_SHA=ignore; export D
check "report 341.3: a TERM-ignoring process under the finalization's wrapper is reaped with its group (within budget + grace), exit 7" bash -c "[ $RC = 7 ] && grep -q 'finalize: the rest of its process group reaped' '$WORK/out.txt' && grep -q 'finalize: exit=124 seconds=[0-3]$' '$WORK/out.txt' && end_is finalization=exit_124"
check "finalization KILL: its child is gone" child_gone

C="$(make_repo c 600)"
echo y >> "$C/Stage5/stage5/s519/model.py"
git -C "$C" -c user.name=t -c user.email=t@example.invalid commit -q -am "another Stage5, committed: the tree is clean"
run "$C"; export D
check "MB-P3-1: a clean tree whose Stage5 differs from R_B -> refused (exit 3), no target; the diff made now names the file" bash -c "[ $RC = 3 ] && nothing_started && grep -q 'differs_from_rb:1' '$D/rb_tree.json' && grep -qx 'stage5/s519/model.py' '$D/rb_tree_diff.txt'"

E="$(make_repo e 20)"
run "$E" FAKE_TARGET_SLEEP=2 FAKE_SHA=ignore; export D
check "MB-P3-2: slow targets: the run stops before a target that would pass the deadline (exit 5), no aggregate" bash -c "[ $RC = 5 ] && grep -q '^stop_reason=time_short:g1_' '$D/end.txt' && [ \$(calls g1) -ge 1 ] && [ \$(calls g1) -lt 9 ] && [ \$(grep -c '^aggregate' '$WORK/calls.log') = 0 ]"
check "MB-P3-2 / 341.3: with a TERM-ignoring finalization too, the whole run (end record and wall clock) within the total of 20 s; the stop reason kept (exit 5)" bash -c "end_is finalization=exit_124 && end_is exit=5 && end_seconds_within 20 && [ $SECONDS_USED -le 20 ] && SECONDS_USED=$SECONDS_USED end_matches_wall"

B="$(make_repo b 4)"
run "$B"; export D
check "less than the gates' time left -> stops before the gates (exit 5), nothing gated, started or aggregated" bash -c "[ $RC = 5 ] && end_is stop_reason=time_short:rb_gates && [ ! -s '$WORK/gates.log' ] && nothing_started"

run "$A" FAKE_ENV=differs; export D
check "an environment different from J-1 refuses the run (exit 3), nothing started (report 330.2)" bash -c "[ $RC = 3 ] && grep -q 'differs from J-1' '$WORK/out.txt' && nothing_started"
run "$A" FAKE_SMI=busy
check "a GPU compute process refuses the run (exit 3), nothing gated or started" bash -c "[ $RC = 3 ] && [ ! -s '$WORK/gates.log' ] && nothing_started"
run "$A" FAKE_SMI=fail
check "an nvidia-smi failure refuses the run (exit 3)" bash -c "[ $RC = 3 ] && nothing_started"
echo dirty > "$A/untracked.txt"
run "$A"
check "a dirty work tree refuses the run (exit 3)" bash -c "[ $RC = 3 ] && [ ! -s '$WORK/gates.log' ] && nothing_started"
rm -f "$A/untracked.txt"
RC=0; (cd "$A" && env -u PY bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
check "PY unset refused (non-zero)" bash -c "[ $RC != 0 ]"
mkdir -p "$A/.tmp/s5_19_speed/vbg1"
for k in 1 2 3; do mkdir -p "$A/.tmp/s5_19_speed/vbg1/$(date -u -d "+$k seconds" +%Y%m%dT%H%M%SZ)"; done
sleep 1.5; RC=0; : > "$WORK/calls.log"; : > "$WORK/gates.log"     # the launcher's second is one of the three made above
(cd "$A" && env PY="$PY" FAKE_CALLS="$WORK/calls.log" FAKE_GATES="$WORK/gates.log" FAKE_PIDFILE="$WORK/child.pid" \
   bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
check "an existing run directory of the same second is refused (exit 3), nothing started" bash -c "[ $RC = 3 ] && grep -q 'exists' '$WORK/out.txt' && [ ! -s '$WORK/gates.log' ] && nothing_started"

echo "$((PASS + FAIL)) cases, $FAIL failed"
[ "$FAIL" = 0 ]
