#!/usr/bin/env bash
# S5-19 section 9 synthetic speed measurement (reports 305, 308): one trial, then one main run, together at most
# BUDGET_SECONDS of launcher time including the KILL grace. Run from the repository root on the real machine:
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial
#   (share the trial log; the main run starts only after the trial is confirmed)
#   PY=<env python> bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh main
# Each stage runs once: an existing record refuses the stage (no retry, no automatic re-run, no budget extension).
# The probe runs under `timeout` (TERM to its process group at the limit, KILL GRACE_SECONDS later). The probe's
# settings are fixed inside the probe (TRIAL_CONFIG, MAIN_CONFIG). Only relative paths are printed.
# Never run it while another GPU job runs; the probe itself also refuses when nvidia-smi fails or lists a process.
set -euo pipefail

STAGE="${1:-}"
BUDGET_SECONDS=7200     # trial + main, user-approved total (report 305.6)
TRIAL_LIMIT_SECONDS=900 # the trial's TERM limit
GRACE_SECONDS=60        # TERM -> KILL
MAIN_MIN_SECONDS=1800   # refuse main when less than this remains

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
REL="${HERE#"$ROOT"/}"
PROBE="$REL/stage5_s5_19_speed_probe.py"
SELF="$REL/stage5_s5_19_speed_probe_run.sh"
DIR=".tmp/s5_19_speed/s9"
: "${PY:?set PY to the environment python}"

case "$STAGE" in
  trial|main) ;;
  *) echo "usage: PY=... $0 trial|main" >&2; exit 2 ;;
esac

now() { date -u +%s; }
mkdir -p "$DIR"
echo "== speed probe $STAGE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "HEAD $(git rev-parse HEAD)"
sha256sum "$PROBE" "$SELF" "$REL/stage5_s5_19_speed_probe_test.py" "$REL/stage5_s5_19_speed_probe_run_test.sh"
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "refused: the work tree is not clean"; git status --short; exit 3
fi
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true

PROBE_RC=0
run_probe() {  # $1 = limit seconds, $2 = record name; rest = probe arguments. Sets PROBE_RC; always returns 0.
  local limit="$1" name="$2" start end sha
  shift 2
  start="$(now)"
  PROBE_RC=0
  timeout --kill-after="${GRACE_SECONDS}s" "${limit}s" "$PY" "$PROBE" "$@" || PROBE_RC=$?
  end="$(now)"
  if [ -f "$DIR/$name.jsonl" ]; then sha="$(sha256sum "$DIR/$name.jsonl" | cut -d' ' -f1)"; else sha=none; fi
  printf 'start %s\nend %s\nused %s\nlimit %s\nrc %s\nrecord_sha256 %s\n' \
    "$start" "$end" "$((end - start))" "$limit" "$PROBE_RC" "$sha" > "$DIR/${name}_time.txt"
  cat "$DIR/${name}_time.txt"
}

if [ "$STAGE" = trial ]; then
  for f in trial.jsonl trial_time.txt main.jsonl main_time.txt; do
    [ ! -e "$DIR/$f" ] || { echo "refused: $DIR/$f exists (one trial only)"; exit 3; }
  done
  echo "trial limit ${TRIAL_LIMIT_SECONDS}s (+${GRACE_SECONDS}s grace) of ${BUDGET_SECONDS}s"
  run_probe "$TRIAL_LIMIT_SECONDS" trial --stage trial --out "$DIR/trial.jsonl"
  "$PY" "$PROBE" --check-trial "$DIR/trial.jsonl" || true
  echo "exit=$PROBE_RC"
  exit "$PROBE_RC"
fi

for f in main.jsonl main_time.txt; do
  [ ! -e "$DIR/$f" ] || { echo "refused: $DIR/$f exists (one main run only)"; exit 3; }
done
for f in trial.jsonl trial_time.txt; do
  [ -f "$DIR/$f" ] || { echo "refused: no $DIR/$f"; exit 3; }
done
LIMIT_RC=0
LIMIT="$("$PY" "$PROBE" --main-limit "$DIR/trial_time.txt" --trial "$DIR/trial.jsonl" \
  --budget "$BUDGET_SECONDS" --grace "$GRACE_SECONDS" --trial-limit "$TRIAL_LIMIT_SECONDS" \
  --main-min "$MAIN_MIN_SECONDS")" || LIMIT_RC=$?
if [ "$LIMIT_RC" -ne 0 ] || ! [[ "$LIMIT" =~ ^[0-9]+$ ]]; then
  echo "refused: $LIMIT"; exit 3
fi
"$PY" "$PROBE" --check-trial "$DIR/trial.jsonl" || { echo "refused: the trial record is not ok"; exit 3; }
echo "main limit ${LIMIT}s (+${GRACE_SECONDS}s grace); total cap ${BUDGET_SECONDS}s"
run_probe "$LIMIT" main --stage main --out "$DIR/main.jsonl" --trial "$DIR/trial.jsonl"
echo "exit=$PROBE_RC"
exit "$PROBE_RC"
