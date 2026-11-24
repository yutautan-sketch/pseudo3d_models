#!/usr/bin/env bash
# CPU synthetic checks of stage5_s5_19_memo_gpu_run.sh (report 326.3 (b): the mechanism of the probe launcher test is
# reused; the cases are this launcher's own). No GPU: a fake verifier and a fake nvidia-smi run in a throw-away git
# repository under the system temp dir, with the launcher's limits substituted (PER_TARGET 900->3, GRACE 60->2,
# TOTAL 6600->600; one copy with TOTAL->4, less than one target). Run from the repository root on the real machine:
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
export PATH="$WORK/bin:$PATH"

cat > "$WORK/fake_verifier.py" <<'PYEOF'
import os, signal, subprocess, sys, time
argv = sys.argv[1:]
log = os.environ["FAKE_CALLS"]
if "--aggregate" in argv:
    open(log, "a").write("aggregate " + " ".join(a.split("=")[0] for a in argv if "=" in a) + "\n")
    print('{"status": "fake"}'); sys.exit(int(os.environ.get("FAKE_AGG", "0")))
part, preset, out = (argv[argv.index(k) + 1] for k in ("--part", "--preset", "--out"))
work = argv[argv.index("--work") + 1] if "--work" in argv else "-"
open(log, "a").write(f"{part} {preset} work={'yes' if work != '-' else 'no'}\n")
with open(out, "x") as handle:
    handle.write('{"kind": "header"}\n')
mode = os.environ.get(f"FAKE_{part}_{preset}".replace("-", "_"), "ok")
if mode == "ok":
    sys.exit(0)
if mode == "fail":
    sys.exit(4)
if mode == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen(["sleep", "60"])
open(os.environ["FAKE_PIDFILE"], "w").write(str(child.pid))
if mode == "term":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(6))
while True:
    time.sleep(0.1)
PYEOF

make_repo() {  # name, TOTAL substitute
  local repo="$WORK/$1" d
  d="$repo/docs/stage5/s5-19"
  mkdir -p "$d" "$repo/Stage5/checks/dummy" "$repo/Stage5/stage5/s519"
  sed -e 's/^PER_TARGET_SECONDS=900$/PER_TARGET_SECONDS=3/' -e 's/^GRACE_SECONDS=60$/GRACE_SECONDS=2/' \
      -e "s/^TOTAL_SECONDS=6600 /TOTAL_SECONDS=$2 /" "$LAUNCHER" > "$d/stage5_s5_19_memo_gpu_run.sh"
  cp "$WORK/fake_verifier.py" "$repo/Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py"
  for f in geometry_memo model trainer; do echo x > "$repo/Stage5/stage5/s519/$f.py"; done
  cat > "$d/stage5_s5_19_rb_lib.sh" <<'LIBEOF'
rb_env_gate() { echo "fake environment" > "$1"; [ "${FAKE_ENV:-same}" = same ]; }
LIBEOF
  echo ".tmp/" > "$repo/.gitignore"
  git -C "$repo" init -q && git -C "$repo" add -A
  git -C "$repo" -c user.name=t -c user.email=t@example.invalid commit -q -m init
  echo "$repo"
}
substituted() { [ "$(diff "$LAUNCHER" "$1/docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh" | grep -c '^>')" = 3 ]; }

run() {  # repo, env... (the run directory is named by the UTC second: wait so that every run gets a new one)
  local repo="$1"; shift
  sleep 1.1
  RC=0; : > "$WORK/calls.log"; rm -f "$WORK/child.pid"
  (cd "$repo" && env "$@" PY="$PY" FAKE_CALLS="$WORK/calls.log" FAKE_PIDFILE="$WORK/child.pid" \
     bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
}
calls() { grep -c "^$1 " "$WORK/calls.log"; }
export WORK; export -f calls    # the checks run in `bash -c`: the function and its variable must reach that shell
order_ok() {  # g1 x9, then g2 x9 (each with --work), then capacity x9, then the aggregate over all three
  local want="" p
  for part in g1 g2 capacity; do for p in C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4; do
    if [ "$part" = g2 ]; then want+="$part $p work=yes"$'\n'; else want+="$part $p work=no"$'\n'; fi
  done; done
  [ "$(grep -v '^aggregate' "$WORK/calls.log")"$'\n' = "$want" ]
}
child_gone() {  # the pid file must exist (a target that never started proves nothing)
  [ -s "$WORK/child.pid" ] || return 1
  local p; p="$(cat "$WORK/child.pid")"
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null || return 0; sleep 0.3; done; return 1
}
run_dir() { ls -d "$1"/.tmp/s5_19_speed/vbg1/*/ 2>/dev/null | tail -1; }

A="$(make_repo a 600)"
check "launcher copy differs only in the three limit lines" substituted "$A"
run "$A"
check "all targets ok: exit 0, the fixed order g1 -> g2 (with --work) -> capacity" bash -c "[ $RC = 0 ] && grep -q '^exit=0$' '$WORK/out.txt'"
check "order: 27 targets in the fixed order" order_ok
check "aggregate called once with nine of each part (27 names)" bash -c "[ \$(grep -c '^aggregate' '$WORK/calls.log') = 1 ] && [ \$(grep '^aggregate' '$WORK/calls.log' | wc -w) = 28 ]"
D="$(run_dir "$A")"
check "27 records and the aggregate in a new run directory, made read-only" bash -c "[ \$(ls '$D'/*.jsonl | wc -l) = 27 ] && [ -f '$D/aggregate.json' ] && [ ! -w '$D/g1_C0.jsonl' ]"
check "only relative paths printed" bash -c "! grep -q -- '$WORK' '$WORK/out.txt'"
check "the work tree stays clean (.tmp ignored)" bash -c "[ -z \"\$(git -C '$A' status --porcelain --untracked-files=all)\" ]"

run "$A" FAKE_AGG=4
check "aggregate not pass -> exit 4" bash -c "[ $RC = 4 ] && grep -q '^aggregate: exit=4$' '$WORK/out.txt'"

run "$A" FAKE_g2_C1_2=fail
check "a failing target (g2 C1-2) stops everything after it: no capacity, no aggregate, exit 4" bash -c "[ $RC = 4 ] && [ \$(calls g2) = 4 ] && [ \$(calls capacity) = 0 ] && [ \$(grep -c '^aggregate' '$WORK/calls.log') = 0 ]"

run "$A" FAKE_g1_C0=term
check "a target over its limit ends on TERM (rc 124), the run stops" bash -c "[ $RC = 4 ] && grep -q 'g1 C0: exit=124' '$WORK/out.txt' && [ \$(calls g1) = 1 ]"
check "TERM: the target's child is gone" child_gone

setsid sleep 60 & EXTERNAL_PID=$!
run "$A" FAKE_capacity_C0=ignore
check "TERM ignored -> KILL after the grace (rc 137), the run stops" bash -c "[ $RC = 4 ] && grep -q 'capacity C0: exit=137' '$WORK/out.txt' && [ \$(calls capacity) = 1 ]"
check "KILL: the target's child is gone" child_gone
check "KILL: a process outside the target's group is not signalled" kill -0 "$EXTERNAL_PID"

B="$(make_repo b 4)"
run "$B"
check "the total limit stops before a target would exceed it (exit 5), nothing started or aggregated" bash -c "[ $RC = 5 ] && grep -q 'would exceed the total' '$WORK/out.txt' && [ ! -s '$WORK/calls.log' ]"

run "$A" FAKE_ENV=differs
check "an environment different from J-1 refuses the run (exit 3), nothing started (report 330.2)" bash -c "[ $RC = 3 ] && grep -q 'differs from J-1' '$WORK/out.txt' && [ ! -s '$WORK/calls.log' ]"
run "$A" FAKE_SMI=busy
check "a GPU compute process refuses the run (exit 3), nothing started" bash -c "[ $RC = 3 ] && [ ! -s '$WORK/calls.log' ]"
run "$A" FAKE_SMI=fail
check "an nvidia-smi failure refuses the run (exit 3)" bash -c "[ $RC = 3 ] && [ ! -s '$WORK/calls.log' ]"
echo dirty > "$A/untracked.txt"
run "$A"
check "a dirty work tree refuses the run (exit 3)" bash -c "[ $RC = 3 ] && [ ! -s '$WORK/calls.log' ]"
rm -f "$A/untracked.txt"
RC=0; (cd "$A" && env -u PY bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
check "PY unset refused (non-zero)" bash -c "[ $RC != 0 ]"
mkdir -p "$A/.tmp/s5_19_speed/vbg1"
for k in 1 2 3; do mkdir -p "$A/.tmp/s5_19_speed/vbg1/$(date -u -d "+$k seconds" +%Y%m%dT%H%M%SZ)"; done
sleep 1.5; RC=0; : > "$WORK/calls.log"     # the launcher's second is one of the three directories made above
(cd "$A" && env PY="$PY" FAKE_CALLS="$WORK/calls.log" FAKE_PIDFILE="$WORK/child.pid" \
   bash docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh) > "$WORK/out.txt" 2>&1 || RC=$?
check "an existing run directory of the same second is refused (exit 3), nothing started" bash -c "[ $RC = 3 ] && grep -q 'exists' '$WORK/out.txt' && [ ! -s '$WORK/calls.log' ]"

echo "$((PASS + FAIL)) cases, $FAIL failed"
[ "$FAIL" = 0 ]
