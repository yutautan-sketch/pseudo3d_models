#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-9 parallel pilot: synthetic checks of stage5_s5_19_s19_9_pilot_run.sh itself (pilot plan v3; report 294.4,
# 298: the start handshake and the order of the GPU list and the owned groups, the shared stop deadline).
# CPU, no real data, no GPU, no Stage5 code: everything lives in a temporary directory.
#
# The script under test is a COPY in which exactly nine named lines differ (checked below): the Stage5 directory, the
# fixed revision, the python, the pilot root and the private log root (temporary), the meminfo file (a fake one, so RAM
# can be made low), the launcher limit (4 s), the sample interval (1 s) and the stop grace (2 s). The fake interpreter answers the checkers,
# the extract, the comparison and the record helper ("ok" unless the case says which call fails); a fake launcher
# registers its own PID as a GPU process while it runs and writes a metric and a path (private log only); a fake
# nvidia-smi reports those PIDs (and, when the case says, an external one, high memory, or a failure). The monitor then
# matches the PIDs to the process groups of the copy with the real ps. Cleanup stops only what this test started.
#
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_9_pilot_run_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
RUN="${HERE}/stage5_s5_19_s19_9_pilot_run.sh"
T="$(mktemp -d)" || exit 1
W="${T}/w"
M="${T}/models"
S="${M}/Stage5"
D="${M}/docs/stage5/s5-19"
PRIV="${T}/PRIVATEMARK"
ROOT_T="${PRIV}/s5_19_pilot_parallel"
LOGS_T="${PRIV}/s5_19_pilot_parallel_logs"
PASSED=0
FAILED=0
PGIDS=()
EXTERNAL=""
APPROVED="$(printf 'approved' | sha256sum | cut -d' ' -f1)"
LEAK="validation AP 0.98765 /mnt/data/3d_projects/pseudo3d_dataset/leak_video.h5"

cleanup() {
  local g
  for g in "${PGIDS[@]}"; do kill -KILL -- "-${g}" 2>/dev/null; done
  [[ -n "${EXTERNAL}" ]] && kill -KILL -- "-${EXTERNAL}" 2>/dev/null
  chmod -R u+w "${T}" 2>/dev/null
  rm -rf "${T}"
}
trap cleanup EXIT

result() {
  local name="$1"
  shift
  if "$@"; then echo "pass ${name}"; PASSED=$((PASSED + 1)); else echo "FAIL ${name}"; FAILED=$((FAILED + 1)); fi
}

# ---- the world ------------------------------------------------------------------------------------------------
mkdir -p "${W}/gpu" "${T}/bin" "${PRIV}" "${S}/checks/real_h5" "${D}" "${S}/external/PointNeXt/openpoints" \
  "${M}/.tmp/s5_19_verify/v1_runs/20261108T153247Z" "${M}/.tmp/s5_19_verify/v2_runs/20261109T015726Z" \
  "${M}/.tmp/s5_19_verify/v3_runs/20261109T173211Z" "${M}/.tmp/s5_19_verify/input_check/20261109T200158Z" \
  "${M}/.tmp/s5_19_verify/acmp_runs/20261108T153030Z" || exit 1
printf 'MemTotal:       64000000 kB\nMemAvailable:   40000000 kB\n' > "${W}/meminfo_ok"
printf 'MemTotal:       64000000 kB\nMemAvailable:   10000000 kB\n' > "${W}/meminfo_low"
cp "${W}/meminfo_ok" "${W}/meminfo"

cat > "${T}/bin/python" <<EOF
#!/usr/bin/env bash
if [[ "\$1" == "-" ]]; then cat > /dev/null; echo "python (fake)"; exit 0; fi
[[ "\$1" == "-I" ]] || { echo "\$*" >> "${W}/unexpected_python.txt"; exit 3; }
script="\$(basename "\$2")"; shift 2
case "\${script}" in
  stage5_s5_19_s19_8_check.py|stage5_s5_19_s19_9_check.py|stage5_s5_19_s19_9_pilot_check.py) sub="\$1"; shift ;;
  stage5_s5_19_s19_9_extract.py) sub=extract; echo "extract: error at ${PRIV}" >&2
    [[ -e "${W}/slow_extract.txt" ]] && sleep 3 ;;
  stage5_s5_19_s19_9_pilot_compare.py) sub=compare; echo "compare: error at ${PRIV}" >&2 ;;
  stage5_s5_19_s19_8_e4_record.py) sub=e4_record_helper ;;
  *) echo "\${script} \$*" >> "${W}/unexpected_python.txt"; exit 3 ;;
esac
echo "\${sub} \$*" >> "${W}/calls.txt"
n="\$(grep -c "^\${sub} " "${W}/calls.txt")"
if grep -qx -e "\${sub}" -e "\${sub}@\${n}" "${W}/fail.txt" 2>/dev/null; then echo '{"ok": false}'; exit 1; fi
echo '{"ok": true}'; exit 0
EOF
cat > "${T}/bin/nvidia-smi" <<EOF
#!/usr/bin/env bash
# fake: the device line, or the compute processes (the running fake launchers, and an external one when the case says)
[[ -e "${W}/nvsmi_fail.txt" ]] && exit 9
case "\$*" in
  *--query-gpu=memory.used,memory.total,utilization.gpu*)
    if [[ -e "${W}/gpu_high.txt" ]]; then echo "30000, 32607, 100"; else echo "9000, 32607, 99"; fi ;;
  *--query-compute-apps=pid,used_memory*)
    [[ -e "${W}/slow_apps.txt" ]] && sleep 1.5   # a launcher registers and starts while the list is being made
    for f in "${W}"/gpu/*; do [[ -e "\${f}" ]] && echo "\$(cat "\${f}"), 4000"; done
    [[ -e "${W}/ghost_pid.txt" ]] && echo "\$(cat "${W}/ghost_pid.txt"), 300"   # a process that no longer exists
    [[ -e "${W}/external_pid.txt" ]] && echo "\$(cat "${W}/external_pid.txt"), 500" ;;
  *--query-compute-apps=pid*)
    [[ -e "${W}/requery_fail.txt" ]] && exit 9
    for f in "${W}"/gpu/*; do [[ -e "\${f}" ]] && cat "\${f}"; done
    [[ -e "${W}/ghost_both.txt" ]] && cat "${W}/ghost_pid.txt"   # still listed and without a process
    [[ -e "${W}/external_pid.txt" ]] && cat "${W}/external_pid.txt" ;;
  *--query-gpu=name*) echo "name, memory.total [MiB], memory.used [MiB], utilization.gpu [%]"; echo "NVIDIA GeForce RTX 5090, 32607 MiB, 1 MiB, 0 %" ;;
  *--query-compute-apps=pid,used_memory\ --format=csv) echo "pid, used_gpu_memory [MiB]" ;;
  *) echo "pid, used_gpu_memory [MiB]" ;;
esac
exit 0   # as the real one: no compute process is not a failure (the last test above may be false)
EOF
cat > "${S}/train_stage5_s5_19.sh" <<EOF
# fake training launcher: registers its PID as a GPU process while it runs, records what it receives, then the case
key="\$(basename "\$(dirname "\${RUN_ROOT}")")_\$(basename "\${RUN_ROOT}")_\${PRESET}"
echo "\$(basename "\${RUN_ROOT}") \${PRESET} \$(date +%s)" >> "${W}/launched.txt"   # at once: the order of the starts
env | sort > "${W}/env_\$(basename "\${RUN_ROOT}")_\${PRESET}.txt"
g="\$(ps -o pgid= -p \$\$ | tr -d ' ')"   # the handshake: its group is registered as owned before it starts
if awk -v g="\${g}" '\$1 == g && \$5 == "-" { f = 1 } END { exit !f }' "${M}"/.tmp/s5_19_s19_9_pilot/*/owned_pgids.txt 2>/dev/null; then
  echo "\${key} registered" >> "${W}/handshake.txt"; else echo "\${key} NOT_registered" >> "${W}/handshake.txt"; fi
[[ -e "${W}/immediate_gpu.txt" ]] || sleep 0.5   # else on the GPU at once (report 298.2)
echo \$\$ > "${W}/gpu/\${key}"
trap 'rm -f "${W}/gpu/\${key}"' EXIT
echo "${LEAK}"
mkdir -p "\${RUN_ROOT}/s519_\${PRESET}_seed42"
case "\$(grep -E -x "(fail|hang|stubborn|quick):\$(basename "\${RUN_ROOT}"):\${PRESET}" "${W}/launcher.txt" 2>/dev/null)" in
  fail:*) sleep 1; exit 1 ;;
  hang:*) sleep 6071 & wait \$! ;;
  stubborn:*) trap '' TERM; while true; do sleep 0.2; done ;;   # ignores TERM (its children too): only KILL ends it
  quick:*) exit 0 ;;
esac
sleep 2
exit 0
EOF
chmod +x "${T}/bin/python" "${T}/bin/nvidia-smi"
echo '{"pins": "unfilled"}' > "${S}/checks/real_h5/s5_19_real_pins.json"
echo "synthetic" > "${S}/train_stage5_s5_19.py"
for f in log_261108_s216_j1.log s5_19_verify/v1_runs/20261108T153247Z/summary.json \
    s5_19_verify/v2_runs/20261109T015726Z/summary.json s5_19_verify/v3_runs/20261109T173211Z/summary.json \
    s5_19_verify/input_check/20261109T200158Z/summary.json s5_19_verify/acmp_runs/20261108T153030Z/summary.json; do
  echo "synthetic ${f}" > "${M}/.tmp/${f}"
done
for f in stage5_s5_19_s19_8_lib.sh stage5_s5_19_s19_7_lib.sh stage5_s5_19_s19_8_check.py stage5_s5_19_s19_9_check.py \
    stage5_s5_19_s19_9_pilot_check.py stage5_s5_19_s19_9_extract.py stage5_s5_19_s19_9_pilot_compare.py \
    stage5_s5_19_s19_8_e4_record.py stage5_s5_19_s19_6_check.py stage5_s5_19_s19_7_check.py; do
  cp "${HERE}/${f}" "${D}/${f}" || exit 1
done
(cd "${S}/external/PointNeXt" && git init -q && echo x > openpoints/x && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm pointnext) || exit 1
(cd "${M}" && printf '.tmp/\nStage5/external/\ndocs/\n' > .gitignore && git init -q && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm fixed) || exit 1
FIXED_T="$(git -C "${M}" rev-parse HEAD)"
(cd "${M}" && echo '{"pins": "filled"}' > Stage5/checks/real_h5/s5_19_real_pins.json && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm pins) || exit 1
HEAD_T="$(git -C "${M}" rev-parse HEAD)"

ORIG=(
  'STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"'
  'FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"'
  'P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"'
  'PILOT_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_pilot_parallel"'
  'LOG_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_pilot_parallel_logs"'
  'MEMINFO="/proc/meminfo"'
  'RUN_LIMIT_SECONDS=5400  # 90 minutes per launcher (report 292.5)'
  'SAMPLE_SECONDS=5'
  'GRACE_SECONDS=60'
)
NEW=("STAGE5_DIR_FIXED=\"${S}\"" "FIXED=\"${FIXED_T}\"" "P=\"${T}/bin/python\"" "PILOT_ROOT=\"${ROOT_T}\""
     "LOG_ROOT=\"${LOGS_T}\"" "MEMINFO=\"${W}/meminfo\"" 'RUN_LIMIT_SECONDS=4' 'SAMPLE_SECONDS=1' 'GRACE_SECONDS=2')
COPY="${D}/stage5_s5_19_s19_9_pilot_run.sh"
cp "${RUN}" "${COPY}"
for i in 0 1 2 3 4 5 6 7 8; do
  result "copy:line_present_once:${ORIG[$i]%%=*}" test "$(grep -cxF -- "${ORIG[$i]}" "${RUN}")" == 1
  awk -v o="${ORIG[$i]}" -v n="${NEW[$i]}" '{ if ($0 == o) print n; else print }' "${COPY}" > "${COPY}.tmp" && mv "${COPY}.tmp" "${COPY}"
done
result copy:exactly_the_nine_lines_differ \
  test "$(diff "${RUN}" "${COPY}" | grep -c '^<')" == 9 -a "$(diff "${RUN}" "${COPY}" | grep -c '^>')" == 9

# ---- running the copy -----------------------------------------------------------------------------------------
fresh() {  # $1 = launcher cases ("fail:parallel:C2-3" ...), $2... = calls that fail
  rm -f "${W}"/*.txt "${W}"/gpu/*
  cp "${W}/meminfo_ok" "${W}/meminfo"
  printf '%s\n' ${1:-} > "${W}/launcher.txt"
  shift
  printf '%s\n' "$@" > "${W}/fail.txt"
}
next_second() {
  local newest now i
  newest="$(find "${M}/.tmp/s5_19_s19_9_pilot" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | cut -c1-16 \
    | sort | tail -n 1)"
  for (( i = 0; i < 50; i++ )); do
    now="$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -z "${newest}" || "${now}" > "${newest}" ]] && return 0
    sleep 0.1
  done
  return 1
}
go() {
  next_second || { echo "the next second did not come"; exit 1; }
  (cd "${S}" && env -u CONDA_PREFIX PATH="${T}/bin:${PATH}" LEAK_CHECK=1 CUDA_VISIBLE_DEVICES=0 \
    bash "${COPY}" "$@" > "${W}/out.txt" 2>&1)
  RC=$?
  local g
  for g in $(sed -n 's/^[a-z]* [A-Za-z0-9-]*: process group \([0-9]*\)$/\1/p' "${W}/out.txt"); do PGIDS+=("${g}"); done
  SESSION_DIR="$(sed -n 's#^== S19-9 pilot session \(.*\) ([a-z_]*)$#\1#p' "${W}/out.txt")"
  SESSION_NAME="$(basename "${SESSION_DIR}")"
  return 0
}
calls() { grep -c "^$1 " "${W}/calls.txt" 2>/dev/null; }
launched() { cut -d' ' -f1,2 "${W}/launched.txt" 2>/dev/null | tr '\n' ',' | sed 's/,$//'; }
stopfile() { cat "${S}/${SESSION_DIR}/stop_reason.txt" 2>/dev/null; }
groups_gone() {
  local g
  for g in $(awk '{ print $1 }' "${S}/${SESSION_DIR}/owned_pgids.txt" 2>/dev/null); do
    [[ "$(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l)" == 0 ]] || return 1
  done
}
shared_clean() {
  ! grep -qF PRIVATEMARK "${W}/out.txt" && { [[ -z "${SESSION_DIR}" ]] || ! grep -rqF PRIVATEMARK "${S}/${SESSION_DIR}"; } \
    && ! grep -qF leak_video "${W}/out.txt" && { [[ -z "${SESSION_DIR}" ]] || ! grep -rqF leak_video "${S}/${SESSION_DIR}"; }
}

# 1 arguments
n=0
for args in "" "pilot" "pilot --approved short" "pilot --approved ${APPROVED} extra" "retry_parallel --approved ${APPROVED}" \
    "retry_parallel --approved ${APPROVED} --baseline nope" "parallel --approved ${APPROVED}"; do
  n=$((n + 1))
  fresh ""
  # shellcheck disable=SC2086
  go ${args}
  result "arguments:${n}:refused_exit_2_nothing_started" test "${RC}" == 2 -a ! -e "${W}/calls.txt" -a ! -e "${W}/launched.txt"
done

# 2 the pilot passes
fresh ""
go pilot --approved "${APPROVED}"
PASS_SESSION="${SESSION_NAME}"
result pass:exit_0 test "${RC}" == 0
result pass:sequential_then_parallel test "$(launched)" == "sequential C0,sequential C2-3,parallel C0,parallel C2-3"
seq_end_c0="$(awk '$1 == "sequential" && $2 == "C0" { print $4 }' "${S}/${SESSION_DIR}/launchers.txt")"
seq_start_c2="$(awk '$1 == "sequential" && $2 == "C2-3" { print $3 }' "${S}/${SESSION_DIR}/launchers.txt")"
par_starts="$(awk '$1 == "parallel" { print $3 }' "${S}/${SESSION_DIR}/launchers.txt" | sort -n | tr '\n' ' ')"
result pass:sequential_not_overlapping test "${seq_start_c2}" -ge "${seq_end_c0}"
result pass:parallel_started_together bash -c "set -- ${par_starts}; (( \$2 - \$1 <= 1 ))"
result pass:four_launcher_lines_exit_0 test "$(awk '$5 == 0' "${S}/${SESSION_DIR}/launchers.txt" | wc -l)" == 4
result pass:launcher_values bash -c "grep -qx 'MODE=new' '${W}/env_parallel_C2-3.txt' && grep -qx 'STOP_AFTER_EPOCH=1' '${W}/env_parallel_C2-3.txt' \
  && grep -qx 'SEED=42' '${W}/env_sequential_C0.txt' && grep -qx 'RUN_ROOT=${ROOT_T}/${PASS_SESSION}/sequential' '${W}/env_sequential_C0.txt' \
  && grep -qx 'RUN_ROOT=${ROOT_T}/${PASS_SESSION}/parallel' '${W}/env_parallel_C0.txt' && ! grep -q LEAK_CHECK '${W}/env_parallel_C0.txt'"
result pass:monitor_samples_with_the_owned_processes bash -c "[[ \$(grep -c '^t=' '${S}/${SESSION_DIR}/monitor.txt') -ge 3 ]] \
  && grep -Eq ' owned_read_failures=[0-9]+ apps=2 external=0 procs=[0-9]+:[0-9]+:4000,[0-9]+:[0-9]+:4000$' '${S}/${SESSION_DIR}/monitor.txt' \
  && ! grep -q 'external=[1-9]' '${S}/${SESSION_DIR}/monitor.txt'"
result pass:handshake_registered_before_start bash -c "[[ \$(grep -c ' registered$' '${W}/handshake.txt') == 4 ]] && ! grep -q NOT_registered '${W}/handshake.txt'"
result pass:owned_records_ended bash -c "[[ \$(awk 'NF == 5 && \$2 ~ /^(sequential|parallel)\$/ && \$5 ~ /^[0-9]+\$/ && \$5 >= \$4' '${S}/${SESSION_DIR}/owned_pgids.txt' | wc -l) == 4 ]]"
result pass:four_owned_groups test "$(wc -l < "${S}/${SESSION_DIR}/owned_pgids.txt")" == 4
result pass:checks_and_verdict test "$(calls extract)" == 4 -a "$(calls phase1_run)" == 4 -a "$(calls compare)" == 1 \
  -a "$(calls verdict)" == 1 -a "$(calls gpu)" == 3 -a -s "${S}/${SESSION_DIR}/verdict.json"
result pass:compare_both_roots bash -c "grep -qx -- 'compare --sequential-root ${ROOT_T}/${PASS_SESSION}/sequential --parallel-root ${ROOT_T}/${PASS_SESSION}/parallel' '${W}/calls.txt'"
result pass:gates_twice test "$(calls acmp_accepted)" == 2 -a "$(calls e4_accepted)" == 2 -a "$(calls v3_accepted)" == 2
result pass:no_stop test ! -s "${S}/${SESSION_DIR}/stop_reason.txt"
result pass:nothing_private_shared shared_clean
result pass:launcher_output_private bash -c "grep -qF leak_video '${LOGS_T}/${PASS_SESSION}/parallel_C0.log'"
result pass:read_only bash -c "[[ -z \"\$(find '${S}/${SESSION_DIR}' '${LOGS_T}/${PASS_SESSION}' -perm -u+w -type f)\" ]]"
result pass:groups_gone groups_gone

# 3 the launcher interval leaves the extract and checks out (report 288.3)
fresh ""
touch "${W}/slow_extract.txt"
go pilot --approved "${APPROVED}"
iv="$(awk '$1 == "sequential" && $2 == "C0" { print $4 - $3 }' "${S}/${SESSION_DIR}/launchers.txt")"
gap="$(awk '$1 == "sequential" && $2 == "C0" { e = $4 } $1 == "sequential" && $2 == "C2-3" { s = $3 } END { print s - e }' "${S}/${SESSION_DIR}/launchers.txt")"
# the launcher takes 2.5 s and the wait looks every second (up to 4 s); the 3 s extract is after it, not in it
result interval:extract_not_in_the_launcher_interval bash -c "[[ ${RC} == 0 && ${iv} -le 4 && ${gap} -ge 3 ]]"
rm -f "${W}/slow_extract.txt"

# 4 the first sequential launcher fails: nothing more, the verdict is written
fresh "fail:sequential:C0"
go pilot --approved "${APPROVED}"
result seq_fail:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'sequential C0' ]] && grep -q '^STOP: sequential C0: exit_1_C0' '${W}/out.txt' \
  && [[ -s '${S}/${SESSION_DIR}/verdict.json' ]]"

# 5 one parallel launcher fails: the other is stopped
fresh "fail:parallel:C2-3 hang:parallel:C0"
go pilot --approved "${APPROVED}"
result par_fail:both_stopped bash -c "[[ ${RC} == 1 ]] && grep -q '^STOP: parallel: exit_1_C2-3' '${W}/out.txt' \
  && grep -q '^parallel C0 [0-9]* [0-9]* 255$' '${S}/${SESSION_DIR}/launchers.txt'"
result par_fail:groups_gone groups_gone

# 6 an external GPU process during the parallel part: the owned groups are stopped, the external one is not touched
fresh "hang:parallel:C0 hang:parallel:C2-3"
setsid sleep 6081 > /dev/null 2>&1 < /dev/null &
EXTERNAL=$!
( while [[ ! -e "${W}/launched.txt" ]] || ! grep -q '^parallel' "${W}/launched.txt"; do sleep 0.2; done
  echo "${EXTERNAL}" > "${W}/external_pid.txt" ) &
go pilot --approved "${APPROVED}"
result external:stopped bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'parallel external_gpu_process' ]] \
  && grep -q '^STOP: parallel: monitor_external_gpu_process' '${W}/out.txt'"
result external:owned_groups_gone groups_gone
result external:external_untouched bash -c "kill -0 ${EXTERNAL}"
kill -KILL -- "-${EXTERNAL}" 2>/dev/null; EXTERNAL=""
result external:verdict_written test -s "${S}/${SESSION_DIR}/verdict.json"
result external:one_term_for_both bash -c "[[ \$(grep -c '^parallel ' '${S}/${SESSION_DIR}/stops.txt') == 2 \
  && \$(grep -o ' term=[0-9]*' '${S}/${SESSION_DIR}/stops.txt' | sort -u | wc -l) == 1 && \$(grep -c ' kill=- ' '${S}/${SESSION_DIR}/stops.txt') == 2 ]]"
EXTERNAL_SESSION="${SESSION_NAME}"

# 6b TERM ignored by the first group only: TERM to both at once, KILL only to the first after the one deadline (298.3)
fresh "stubborn:parallel:C0 hang:parallel:C2-3"
go pilot --approved "${APPROVED}"
st="${S}/${SESSION_DIR}/stops.txt"
result term_ignored_one:stopped bash -c "[[ ${RC} == 1 ]] && grep -q '^STOP: parallel: time_limit_' '${W}/out.txt'"
result term_ignored_one:one_term_kill_only_the_first bash -c "[[ \$(grep -o ' term=[0-9]*' '${st}' | sort -u | wc -l) == 1 \
  && \$(grep -o ' collected=[0-9]*' '${st}' | sort -u | wc -l) == 1 ]] && grep -Eq '^parallel C0 time_limit_[A-Za-z0-9-]+ .* kill=[0-9]+ ' '${st}' \
  && grep -Eq '^parallel C2-3 time_limit_[A-Za-z0-9-]+ .* kill=- ' '${st}' \
  && awk '\$2 == \"C0\" { split(\$5, a, \"=\"); split(\$6, b, \"=\"); exit !(b[2] - a[2] >= 2) }' '${st}'"
result term_ignored_one:interval_ends_at_collection bash -c "c=\$(grep -o ' collected=[0-9]*' '${st}' | head -n 1 | cut -d= -f2); \
  [[ \$(awk -v c=\"\$c\" '\$1 == \"parallel\" && \$4 == c && \$5 == 255' '${S}/${SESSION_DIR}/launchers.txt' | wc -l) == 2 ]]"
result term_ignored_one:groups_gone groups_gone

# 6c TERM ignored by both groups, with an external GPU process: both KILLed after the one deadline, the external untouched
fresh "stubborn:parallel:C0 stubborn:parallel:C2-3"
setsid sleep 6082 > /dev/null 2>&1 < /dev/null &
EXTERNAL=$!
( while [[ ! -e "${W}/launched.txt" ]] || [[ "$(grep -c '^parallel' "${W}/launched.txt")" != 2 ]]; do sleep 0.2; done
  sleep 1; echo "${EXTERNAL}" > "${W}/external_pid.txt" ) &
go pilot --approved "${APPROVED}"
st="${S}/${SESSION_DIR}/stops.txt"
result term_ignored_both:stopped_external bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'parallel external_gpu_process' ]]"
result term_ignored_both:one_term_one_kill bash -c "[[ \$(grep -c '^parallel ' '${st}') == 2 && \$(grep -o ' term=[0-9]*' '${st}' | sort -u | wc -l) == 1 \
  && \$(grep -o ' kill=[0-9]*' '${st}' | sort -u | wc -l) == 1 && \$(grep -c ' left=0$' '${st}') == 2 ]]"
result term_ignored_both:groups_gone groups_gone
result term_ignored_both:external_untouched bash -c "kill -0 ${EXTERNAL}"
kill -KILL -- "-${EXTERNAL}" 2>/dev/null; EXTERNAL=""

# 7 a monitor failure during the parallel part
fresh "hang:parallel:C0 hang:parallel:C2-3"
( while [[ ! -e "${W}/launched.txt" ]] || [[ "$(grep -c '^parallel' "${W}/launched.txt")" != 2 ]]; do sleep 0.2; done
  sleep 1.5; touch "${W}/nvsmi_fail.txt" ) &
go pilot --approved "${APPROVED}"
result monitor_failure:stopped bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'parallel monitor_failure' ]]"
result monitor_failure:groups_gone groups_gone

# 8 the GPU device over 90 %, 9 RAM under 20 %: stopped at the criterion (report 294.3 PP2-C)
fresh "hang:parallel:C0 hang:parallel:C2-3"
( while [[ ! -e "${W}/launched.txt" ]] || ! grep -q '^parallel' "${W}/launched.txt"; do sleep 0.2; done
  touch "${W}/gpu_high.txt" ) &
go pilot --approved "${APPROVED}"
result gpu_over_90:stopped bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'parallel gpu_over_90' ]]"
result gpu_over_90:groups_gone groups_gone
fresh ""
cp "${W}/meminfo_low" "${W}/meminfo"
go pilot --approved "${APPROVED}"
result ram_under_20:stopped_in_sequential bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'sequential ram_under_20' ]] \
  && ! grep -q -e C2-3 -e parallel '${W}/launched.txt' 2>/dev/null"
result ram_under_20:groups_gone groups_gone

# 10 the launcher limit in the parallel part
fresh "hang:parallel:C2-3"
go pilot --approved "${APPROVED}"
result time_limit:stopped bash -c "[[ ${RC} == 1 ]] && grep -q '^STOP: parallel: time_limit_C2-3' '${W}/out.txt'"
result time_limit:groups_gone groups_gone

# 11 the limited retry of the parallel part
fresh ""
go retry_parallel --approved "${APPROVED}" --baseline "${EXTERNAL_SESSION}"
result retry:parallel_only bash -c "[[ ${RC} == 0 && '$(launched)' == 'parallel C0,parallel C2-3' ]] \
  && [[ \"\$(cat '${S}/${SESSION_DIR}/baseline.txt')\" == '${EXTERNAL_SESSION}' ]]"
result retry:checked_and_compared_with_the_baseline bash -c "grep -q -- '^retry_allowed --baseline-session ../.tmp/s5_19_s19_9_pilot/${EXTERNAL_SESSION} ' '${W}/calls.txt' \
  && grep -qx -- 'compare --sequential-root ${ROOT_T}/${EXTERNAL_SESSION}/sequential --parallel-root ${ROOT_T}/${SESSION_NAME}/parallel' '${W}/calls.txt' \
  && grep -q -- '--baseline-session ../.tmp/s5_19_s19_9_pilot/${EXTERNAL_SESSION}$' '${W}/calls.txt'"
fresh "" "retry_allowed"
go retry_parallel --approved "${APPROVED}" --baseline "${EXTERNAL_SESSION}"
result retry:refused_nothing_launched bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: the retry of ${EXTERNAL_SESSION} is not allowed' '${W}/out.txt'"

# 12 the owned groups are read after the GPU list (report 298.2)
fresh ""
touch "${W}/immediate_gpu.txt"
go pilot --approved "${APPROVED}"
result immediate_gpu:passes bash -c "[[ ${RC} == 0 ]] && [[ ! -s '${S}/${SESSION_DIR}/stop_reason.txt' ]] && ! grep -q NOT_registered '${W}/handshake.txt'"
fresh ""
touch "${W}/immediate_gpu.txt" "${W}/slow_apps.txt"
go pilot --approved "${APPROVED}"
result race:launch_during_the_list_not_external bash -c "[[ ${RC} == 0 ]] && [[ ! -s '${S}/${SESSION_DIR}/stop_reason.txt' ]] \
  && grep -q ' apps=2 external=0 ' '${S}/${SESSION_DIR}/monitor.txt'"
fresh "quick:parallel:C2-3"
touch "${W}/immediate_gpu.txt"
go pilot --approved "${APPROVED}"
result one_side_ended:the_other_goes_on bash -c "[[ ${RC} == 0 ]] && [[ ! -s '${S}/${SESSION_DIR}/stop_reason.txt' ]] \
  && grep -q ' apps=1 external=0 ' '${S}/${SESSION_DIR}/monitor.txt'"
# 13 a PID that has no process: gone from the second query = skipped; still listed = monitor failure; failing query = failure
sleep 0 & wait $!
GHOST=$!
fresh ""
echo "${GHOST}" > "${W}/ghost_pid.txt"
go pilot --approved "${APPROVED}"
result ghost_gone:skipped bash -c "[[ ${RC} == 0 ]] && [[ ! -s '${S}/${SESSION_DIR}/stop_reason.txt' ]] && ! grep -q ':300' '${S}/${SESSION_DIR}/monitor.txt'"
fresh ""
echo "${GHOST}" > "${W}/ghost_pid.txt"; touch "${W}/ghost_both.txt"
go pilot --approved "${APPROVED}"
result ghost_listed:monitor_failure bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'sequential monitor_failure' ]]"
result ghost_listed:groups_gone groups_gone
fresh ""
echo "${GHOST}" > "${W}/ghost_pid.txt"; touch "${W}/requery_fail.txt"
go pilot --approved "${APPROVED}"
result requery_failed:monitor_failure bash -c "[[ ${RC} == 1 && '$(stopfile)' == 'sequential monitor_failure' ]]"
result requery_failed:groups_gone groups_gone

# 14 the production values
result production:limits_presets_thresholds bash -c "grep -qx 'RUN_LIMIT_SECONDS=5400  # 90 minutes per launcher (report 292.5)' '${RUN}' \
  && grep -qx 'SAMPLE_SECONDS=5' '${RUN}' && grep -qx 'GPU_MAX_PERCENT=90      # report 294.3 PP2-C: the criterion is the stop line' '${RUN}' \
  && grep -qx 'RAM_MIN_PERCENT=20' '${RUN}' && grep -qx 'PILOT_PRESETS=(C0 C2-3)' '${RUN}' && grep -qx 'SEED=42' '${RUN}' \
  && grep -qx 'GRACE_SECONDS=60' '${RUN}' && grep -qx 'MEMINFO=\"/proc/meminfo\"' '${RUN}'"

left=0
for g in "${PGIDS[@]}"; do left=$((left + $(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l))); done
result cleanup:no_process_of_this_test_left test "${left}" == 0

echo "run_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
