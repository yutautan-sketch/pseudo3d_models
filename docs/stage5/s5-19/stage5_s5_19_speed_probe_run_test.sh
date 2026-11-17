#!/usr/bin/env bash
# CPU synthetic checks of stage5_s5_19_speed_probe_run.sh (report 308, SP2-R3). No GPU: a fake probe and a fake
# nvidia-smi run in a throw-away git repository under the system temp dir, with the launcher's four limits
# substituted (TRIAL 900->3, GRACE 60->2, BUDGET 7200->600, MAIN_MIN 1800->10; one copy with MAIN_MIN->1000).
# The real probe's --main-limit check is used through the fake. Run from the repository root on the real machine:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run_test.sh
# Prints one line per case and "<n> cases, <f> failed"; exit 0 only when every case passes.
set -uo pipefail

: "${PY:?set PY to the environment python}"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAL_PROBE="$SRC_DIR/stage5_s5_19_speed_probe.py"
LAUNCHER="$SRC_DIR/stage5_s5_19_speed_probe_run.sh"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/s519_run_test.XXXXXX")"
EXTERNAL_PID=""
cleanup() { [ -n "$EXTERNAL_PID" ] && kill "$EXTERNAL_PID" 2>/dev/null; rm -rf "$WORK"; }
trap cleanup EXIT

PASS=0; FAIL=0
check() {  # name, then a command that must succeed
  local name="$1"; shift
  if "$@"; then PASS=$((PASS + 1)); echo "PASS $name"; else FAIL=$((FAIL + 1)); echo "FAIL $name"; fi
}

mkdir -p "$WORK/bin"
printf '#!/usr/bin/env bash\necho "FAKE GPU, 32607 MiB, 0 MiB, 0 %%"\n' > "$WORK/bin/nvidia-smi"
chmod +x "$WORK/bin/nvidia-smi"
export PATH="$WORK/bin:$PATH"

cat > "$WORK/fake_probe.py" <<'PYEOF'
import importlib.util, os, signal, subprocess, sys, time
argv = sys.argv[1:]
if argv[:1] == ["--main-limit"]:
    spec = importlib.util.spec_from_file_location("real_probe", os.environ["REAL_PROBE"])
    real = importlib.util.module_from_spec(spec); spec.loader.exec_module(real)
    sys.exit(real.main(argv))
if argv[:1] == ["--check-trial"]:
    ok = os.path.exists(argv[1]) and open(argv[1]).read().startswith("OK_TRIAL")
    print("trial_ok" if ok else "trial_not_ok: fake"); sys.exit(0 if ok else 3)
stage, out = argv[argv.index("--stage") + 1], argv[argv.index("--out") + 1]
mode = os.environ.get("FAKE_" + stage.upper(), "ok")
with open(out, "x") as handle:
    handle.write("OK_TRIAL\n" if mode == "ok" else "PARTIAL\n")
if mode == "ok":
    sys.exit(0)
if mode == "fail":
    sys.exit(5)
if mode == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # inherited by the child: only KILL ends both
child = subprocess.Popen(["sleep", "60"])
open(os.environ["FAKE_PIDFILE"], "w").write(str(child.pid))
if mode == "term":
    def on_term(*_):
        sys.exit(6)
    signal.signal(signal.SIGTERM, on_term)
while True:
    time.sleep(0.1)
PYEOF

make_repo() {  # $1 = name, $2 = MAIN_MIN substitute
  local repo="$WORK/$1" d
  d="$repo/docs/stage5/s5-19"
  mkdir -p "$d"
  sed -e 's/^BUDGET_SECONDS=7200 /BUDGET_SECONDS=600 /' -e 's/^TRIAL_LIMIT_SECONDS=900 /TRIAL_LIMIT_SECONDS=3 /' \
      -e 's/^GRACE_SECONDS=60 /GRACE_SECONDS=2 /' -e "s/^MAIN_MIN_SECONDS=1800 /MAIN_MIN_SECONDS=$2 /" \
      "$LAUNCHER" > "$d/stage5_s5_19_speed_probe_run.sh"
  cp "$WORK/fake_probe.py" "$d/stage5_s5_19_speed_probe.py"
  echo test > "$d/stage5_s5_19_speed_probe_test.py"
  echo test > "$d/stage5_s5_19_speed_probe_run_test.sh"
  echo ".tmp/" > "$repo/.gitignore"
  git -C "$repo" init -q
  git -C "$repo" add -A
  git -C "$repo" -c user.name=t -c user.email=t@example.invalid commit -q -m init
  echo "$repo"
}

substituted() {  # exactly the four limit lines differ from the launcher
  local n
  n="$(diff "$LAUNCHER" "$1/docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh" | grep -c '^>')"
  [ "$n" = 4 ]
}

S9=".tmp/s5_19_speed/s9"
run() {  # repo, stage, then env assignments; output -> $WORK/out.txt, rc -> RC
  local repo="$1" stage="$2"; shift 2
  RC=0
  (cd "$repo" && env "$@" PY="$PY" REAL_PROBE="$REAL_PROBE" FAKE_PIDFILE="$WORK/child.pid" \
      bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh "$stage") > "$WORK/out.txt" 2>&1 || RC=$?
}
out_has() { grep -q -- "$1" "$WORK/out.txt"; }
val() { awk -v k="$2" '$1==k{print $2}' "$1"; }
time_ok() {  # file, expected rc: six keys, used = end - start, rc, record hash
  local f="$1" rc="$2" rec="${1%_time.txt}.jsonl"
  [ "$(wc -l < "$f")" = 6 ] && [ "$(val "$f" used)" = "$(( $(val "$f" end) - $(val "$f" start) ))" ] \
    && [ "$(val "$f" rc)" = "$rc" ] && [ "$(val "$f" record_sha256)" = "$(sha256sum "$rec" | cut -d' ' -f1)" ]
}
child_gone() { local p; p="$(cat "$WORK/child.pid")"; for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null || return 0; sleep 0.3; done; return 1; }
no_abs_path() { ! grep -q -- "$WORK" "$WORK/out.txt"; }

# ---------------------------------------------------------------------------------------------- normal flow
A="$(make_repo a 10)"
check "launcher copy differs only in the four limit lines" substituted "$A"
run "$A" trial
check "trial ok: exit 0, exit=0 printed, trial_ok printed" bash -c "[ $RC = 0 ] && grep -q '^exit=0$' '$WORK/out.txt' && grep -q trial_ok '$WORK/out.txt'"
check "trial ok: time record complete and consistent (rc 0, record hash)" time_ok "$A/$S9/trial_time.txt" 0
check "trial ok: printed paths are relative only" no_abs_path
check "trial ok: the work tree stays clean (.tmp ignored)" bash -c "[ -z \"\$(git -C '$A' status --porcelain --untracked-files=all)\" ]"
H1="$(sha256sum "$A/$S9/trial.jsonl" "$A/$S9/trial_time.txt")"
run "$A" trial
check "second trial refused (exit 3), existing records unchanged" bash -c "[ $RC = 3 ] && [ \"\$(sha256sum '$A/$S9/trial.jsonl' '$A/$S9/trial_time.txt')\" = \"$H1\" ]"
run "$A" main
USED="$(val "$A/$S9/trial_time.txt" used)"
check "main after an ok trial: exit 0, limit = 600 - used - 2" bash -c "[ $RC = 0 ] && grep -q 'main limit $((600 - USED - 2))s' '$WORK/out.txt'"
check "main: time record complete and consistent" time_ok "$A/$S9/main_time.txt" 0
H2="$(sha256sum "$A/$S9/main.jsonl" "$A/$S9/main_time.txt")"
run "$A" main
check "second main refused (exit 3), existing records unchanged" bash -c "[ $RC = 3 ] && [ \"\$(sha256sum '$A/$S9/main.jsonl' '$A/$S9/main_time.txt')\" = \"$H2\" ]"

# ---------------------------------------------------------------------------------------------- failures
B="$(make_repo b 10)"
run "$B" trial FAKE_TRIAL=fail
check "trial non-zero (5): the launcher still records it and prints exit=5" bash -c "[ $RC = 5 ] && grep -q '^exit=5$' '$WORK/out.txt'"
check "trial non-zero: time record with rc 5" time_ok "$B/$S9/trial_time.txt" 5
run "$B" main
check "main after a failed trial refused (exit 3, trial_rc_not_zero), no main record" bash -c "[ $RC = 3 ] && grep -q trial_rc_not_zero '$WORK/out.txt' && [ ! -e '$B/$S9/main.jsonl' ]"

C="$(make_repo c 10)"
run "$C" trial FAKE_TRIAL=term
check "trial over its limit, ends on TERM: rc 124, recorded" bash -c "[ $RC = 124 ] && grep -q '^exit=124$' '$WORK/out.txt'"
check "TERM: time record complete with rc 124" time_ok "$C/$S9/trial_time.txt" 124
check "TERM: used within limit + grace (<= 6 s)" bash -c "[ \$(awk '\$1==\"used\"{print \$2}' '$C/$S9/trial_time.txt') -le 6 ]"
check "TERM: the probe's child in its group is gone" child_gone

D="$(make_repo d 10)"
setsid sleep 60 & EXTERNAL_PID=$!
run "$D" trial FAKE_TRIAL=ignore
check "TERM ignored -> KILL after the grace: rc 137, recorded" bash -c "[ $RC = 137 ] && grep -q '^exit=137$' '$WORK/out.txt'"
check "KILL: time record rc 137, used about limit + grace (<= 8 s)" bash -c "u=\$(awk '\$1==\"used\"{print \$2}' '$D/$S9/trial_time.txt'); [ \$u -ge 4 ] && [ \$u -le 8 ]"
check "KILL: the probe's child (TERM ignored) is gone" child_gone
check "KILL: a process outside the probe's group is not signalled" kill -0 "$EXTERNAL_PID"
run "$D" main
check "main after a killed trial refused (exit 3)" bash -c "[ $RC = 3 ] && [ ! -e '$D/$S9/main.jsonl' ]"

E="$(make_repo e 1000)"
run "$E" trial
run "$E" main
check "remaining under the minimum refused (exit 3, remaining_under_minimum)" bash -c "[ $RC = 3 ] && grep -q remaining_under_minimum '$WORK/out.txt' && [ ! -e '$E/$S9/main.jsonl' ]"

for tamper in "duplicate:rc 0" "negative:used -1" "hash:record"; do
  F="$(make_repo "f_${tamper%%:*}" 10)"
  run "$F" trial
  case "$tamper" in
    duplicate:*) echo "rc 0" >> "$F/$S9/trial_time.txt" ;;
    negative:*) sed -i 's/^used .*/used -1/' "$F/$S9/trial_time.txt" ;;
    hash:*) echo "OK_TRIAL changed" > "$F/$S9/trial.jsonl" ;;
  esac
  run "$F" main
  check "tampered trial record (${tamper%%:*}) refuses main (exit 3), no main record" bash -c "[ $RC = 3 ] && [ ! -e '$F/$S9/main.jsonl' ] && grep -q '^refused' '$WORK/out.txt'"
done

G="$(make_repo g 10)"
echo dirty > "$G/untracked.txt"
run "$G" trial
check "dirty work tree refused (exit 3), no record" bash -c "[ $RC = 3 ] && [ ! -e '$G/$S9/trial.jsonl' ]"
run "$A" bogus
check "unknown stage refused (exit 2)" bash -c "[ $RC = 2 ]"
RC=0; (cd "$A" && env -u PY bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial) > "$WORK/out.txt" 2>&1 || RC=$?
check "PY unset refused (non-zero)" bash -c "[ $RC != 0 ]"

echo "$((PASS + FAIL)) cases, $FAIL failed"
[ "$FAIL" = 0 ]
