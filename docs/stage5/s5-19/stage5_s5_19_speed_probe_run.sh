#!/usr/bin/env bash
# S5-19 section 9 synthetic speed measurement (report 305, SP-R4): one trial, then one main run, together at most
# BUDGET_SECONDS of launcher time including the KILL grace. Run from the repository root on the real machine:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial
#   (share the trial log; the main run starts only after the trial is confirmed)
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh main
# Each stage runs once: an existing record refuses the stage (no retry, no automatic re-run, no budget extension).
# The probe runs under `timeout` (TERM to its process group at the limit, KILL GRACE_SECONDS later).
# Never run it while another GPU job runs; the probe itself also refuses when nvidia-smi fails or lists a process.
set -euo pipefail

STAGE="${1:-}"
BUDGET_SECONDS=7200     # trial + main, user-approved total (report 305.6)
TRIAL_LIMIT_SECONDS=900 # the trial's TERM limit
GRACE_SECONDS=60        # TERM -> KILL
MAIN_MIN_SECONDS=1800   # refuse main when less than this remains

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PROBE="$HERE/stage5_s5_19_speed_probe.py"
DIR="$ROOT/.tmp/s5_19_speed/s9"
: "${PY:?set PY to the environment python}"
cd "$ROOT"

case "$STAGE" in
  trial|main) ;;
  *) echo "usage: PY=... $0 trial|main" >&2; exit 2 ;;
esac

now() { date -u +%s; }
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$DIR"
echo "== speed probe $STAGE $(stamp)"
echo "HEAD $(git rev-parse HEAD)"
sha256sum "$PROBE" "$HERE/stage5_s5_19_speed_probe_test.py" "$0"
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "refused: the work tree is not clean"; git status --short; exit 3
fi
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true

run_probe() {  # $1 = limit seconds, rest = probe arguments; writes <stage>_time.txt
  local limit="$1"; shift
  local start end rc
  start="$(now)"
  set +e
  timeout --kill-after="${GRACE_SECONDS}s" "${limit}s" "$PY" "$PROBE" "$@"
  rc=$?
  set -e
  end="$(now)"
  printf 'start %s\nend %s\nused %s\nlimit %s\nrc %s\n' "$start" "$end" "$((end - start))" "$limit" "$rc" \
    > "$DIR/${STAGE}_time.txt"
  cat "$DIR/${STAGE}_time.txt"
  return "$rc"
}

if [ "$STAGE" = trial ]; then
  for f in trial.jsonl trial_time.txt main.jsonl main_time.txt; do
    [ ! -e "$DIR/$f" ] || { echo "refused: $DIR/$f exists (one trial only)"; exit 3; }
  done
  echo "limit ${TRIAL_LIMIT_SECONDS}s (+${GRACE_SECONDS}s grace) of ${BUDGET_SECONDS}s"
  set +e
  run_probe "$TRIAL_LIMIT_SECONDS" --stage trial --out "$DIR/trial.jsonl" \
    --presets C0,C1-1 --window-sizes 52266 --video 52266,52266,52266 \
    --modes m1,memo,none --repeats 1 --no-ckpt-budget-gib 12 --profile --profile-video 0
  rc=$?
  set -e
  "$PY" "$PROBE" --check-trial "$DIR/trial.jsonl" || true
  echo "exit=$rc"; exit "$rc"
fi

# main
for f in main.jsonl main_time.txt; do
  [ ! -e "$DIR/$f" ] || { echo "refused: $DIR/$f exists (one main run only)"; exit 3; }
done
[ -f "$DIR/trial_time.txt" ] || { echo "refused: no trial record"; exit 3; }
trial_rc="$(awk '$1=="rc"{print $2}' "$DIR/trial_time.txt")"
trial_used="$(awk '$1=="used"{print $2}' "$DIR/trial_time.txt")"
[ "$trial_rc" = 0 ] || { echo "refused: trial rc $trial_rc"; exit 3; }
"$PY" "$PROBE" --check-trial "$DIR/trial.jsonl" || { echo "refused: trial record not ok"; exit 3; }
limit=$((BUDGET_SECONDS - trial_used - GRACE_SECONDS))
echo "trial used ${trial_used}s; main limit ${limit}s (+${GRACE_SECONDS}s grace); total cap ${BUDGET_SECONDS}s"
[ "$limit" -ge "$MAIN_MIN_SECONDS" ] || { echo "refused: less than ${MAIN_MIN_SECONDS}s left"; exit 3; }
set +e
run_probe "$limit" --stage main --out "$DIR/main.jsonl" \
  --presets C0,C1-1,C2-1,C1-4 \
  --window-sizes 52266,120000,165000,189970 \
  --video 165000,165000,165000 \
  --video 165000,165000,165000,165000,165000,165000,165000,165000 \
  --video 189970,180000,170000,165000,165000,165000,165000,165000,165000,165000,160000,160000,150000,150000,120000 \
  --modes m1,memo,none --repeats 3 --no-ckpt-budget-gib 12 --profile --profile-video 0
rc=$?
set -e
echo "exit=$rc"; exit "$rc"
