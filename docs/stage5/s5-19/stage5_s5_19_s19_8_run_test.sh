#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-8: synthetic checks of stage5_s5_19_s19_8_run.sh itself (report 258.3-4, 260.3). CPU, no real data, no
# GPU, no Stage5 code: everything lives in a temporary directory.
#
# The script under test is a COPY in which exactly four named lines differ (checked below): the Stage5 directory, the
# fixed revision and the python (pointed at a synthetic git repository and a fake interpreter), and the E4 outer limit
# (3 s, so that the time limit is reached). The production script has no other way to change them. The fake
# interpreter answers every call of the checker with "ok" unless the case says which call fails; the checker itself is
# tested by stage5_s5_19_s19_8_check_test.py. Fake launchers record what they receive; a fake nvidia-smi records that
# it was called. Cleanup stops only the process groups this test started (by the recorded group ids).
#
#   order  mode and arguments refused before any file or call (exit 2), e4 passing (what reaches the launcher, no GPU,
#          the gates and the e4 check with their values), a start gate failing (the launcher never runs), the launcher
#          exiting 4, the outer time limit, the end gate failing, the e4 check failing, v3 and prepare as before,
#          the outer limit of the production script for 120 and 1 minute, and the four differing lines
#
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_8_run_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
RUN="${HERE}/stage5_s5_19_s19_8_run.sh"
T="$(mktemp -d)" || exit 1
W="${T}/w"            # the records of the fakes (outside the synthetic repository)
M="${T}/models"       # the synthetic repository: Stage5/, docs/, .tmp/
S="${M}/Stage5"
D="${M}/docs/stage5/s5-19"
PASSED=0
FAILED=0
PGIDS=()
APPROVED="$(printf 'approved' | sha256sum | cut -d' ' -f1)"

cleanup() {
  local g
  for g in "${PGIDS[@]}"; do kill -KILL -- "-${g}" 2>/dev/null; done
  chmod -R u+w "${T}" 2>/dev/null
  rm -rf "${T}"
}
trap cleanup EXIT

result() {  # NAME CONDITION...
  local name="$1"
  shift
  if "$@"; then echo "pass ${name}"; PASSED=$((PASSED + 1)); else echo "FAIL ${name}"; FAILED=$((FAILED + 1)); fi
}

# ---- the world ------------------------------------------------------------------------------------------------
mkdir -p "${W}" "${T}/bin" "${S}/checks/real_h5" "${D}" "${M}/.tmp/s5_19_verify/v1_runs/20261108T153247Z" \
  "${M}/.tmp/s5_19_verify/v2_runs/20261109T015726Z" "${M}/.tmp/s5_19_verify/v3_runs/20261109T173211Z" \
  "${S}/external/PointNeXt/openpoints" || exit 1

cat > "${T}/bin/python" <<EOF
#!/usr/bin/env bash
# fake interpreter: the J-1 record (python -) and the checker; anything else is recorded as unexpected
if [[ "\$1" == "-" ]]; then cat > /dev/null; echo "python (fake)"; exit 0; fi
if [[ "\$1" == "-I" && "\$2" == *stage5_s5_19_s19_8_check.py ]]; then
  sub="\$3"; shift 3
  echo "\${sub} \$*" >> "${W}/check_calls.txt"
  n="\$(grep -c "^\${sub} " "${W}/check_calls.txt")"
  if grep -qx -e "\${sub}" -e "\${sub}@\${n}" "${W}/fail.txt" 2>/dev/null; then echo '{"ok": false}'; exit 1; fi
  echo '{"ok": true}'; exit 0
fi
echo "\$*" >> "${W}/unexpected_python.txt"; exit 3
EOF
cat > "${T}/bin/nvidia-smi" <<EOF
#!/usr/bin/env bash
echo "\$*" >> "${W}/nvidia_calls.txt"
echo "name, memory.total [MiB], memory.used [MiB], utilization.gpu [%]"
echo "NVIDIA GeForce RTX 5090, 32607 MiB, 1 MiB, 0 %"
EOF
cat > "${S}/checks/real_h5/check_stage5_s5_19_inputs.sh" <<EOF
# fake E4 launcher: records what it receives, then does what the case says
env | sort > "${W}/e4_env.txt"
echo "\$#" > "${W}/e4_args.txt"
case "\$(cat "${W}/e4_mode.txt" 2>/dev/null)" in
  exit4) echo "[input_check] stopped teacher_rules_failed"; exit 4 ;;
  hang)  echo "[input_check] started"; sleep 6041; exit 0 ;;
  *)     mkdir -p "../.tmp/s5_19_verify/input_check/\$(date -u +%Y%m%dT%H%M%SZ)"; echo "[input_check] passed"; exit 0 ;;
esac
EOF
cat > "${S}/checks/real_h5/check_stage5_s5_19_v3.sh" <<EOF
env | sort > "${W}/v3_env.txt"
echo "[v3] gate passed"; echo "[v3] collected"; exit 0
EOF
cat > "${S}/checks/real_h5/check_stage5_s5_19_prepare.sh" <<EOF
echo "\$1" >> "${W}/prepare_calls.txt"; echo "[\$1] passed"; exit 0
EOF
chmod +x "${T}/bin/python" "${T}/bin/nvidia-smi"
echo '{"pins": "unfilled"}' > "${S}/checks/real_h5/s5_19_real_pins.json"
echo "synthetic" > "${S}/train_stage5.sh"
for f in log_261108_s216_j1.log log_261107_s196_drafts.log s5_19_verify/v1_runs/20261108T153247Z/summary.json \
    s5_19_verify/v2_runs/20261109T015726Z/summary.json s5_19_verify/v3_runs/20261109T173211Z/summary.json; do
  echo "synthetic ${f}" > "${M}/.tmp/${f}"
done
(cd "${S}" && sha256sum train_stage5.sh) > "${D}/stage5_s5_19_v0_source_candidate.sha256"
for f in stage5_s5_19_s19_8_lib.sh stage5_s5_19_s19_7_lib.sh stage5_s5_19_s19_8_check.py stage5_s5_19_s19_6_check.py \
    stage5_s5_19_s19_7_check.py; do
  cp "${HERE}/${f}" "${D}/${f}" || exit 1
done
(cd "${S}/external/PointNeXt" && git init -q && echo x > openpoints/x && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm pointnext) || exit 1

# the copy under test: these four lines differ, nothing else
ORIG=(
  'STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"'
  'FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"'
  'P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"'
  'e4_limit_seconds() { echo $(( (WALLTIME + E4_EXTRA_MINUTES) * 60 )); }'
)
COPY="${D}/stage5_s5_19_s19_8_run.sh"
for line in "${ORIG[@]}"; do
  result "copy:line_present_once:${line%%=*}" test "$(grep -cxF -- "${line}" "${RUN}")" == 1
done

# docs/ (the copies, written after this commit) is not tracked in the synthetic repository, so the tree stays clean
(cd "${M}" && printf '.tmp/\nStage5/external/\ndocs/\n' > .gitignore && git init -q && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm fixed) || exit 1
FIXED_T="$(git -C "${M}" rev-parse HEAD)"
NEW=(
  "STAGE5_DIR_FIXED=\"${S}\""
  "FIXED=\"${FIXED_T}\""
  "P=\"${T}/bin/python\""
  'e4_limit_seconds() { echo 3; }'
)
awk -v o1="${ORIG[0]}" -v o2="${ORIG[1]}" -v o3="${ORIG[2]}" -v o4="${ORIG[3]}" \
    -v n1="${NEW[0]}" -v n2="${NEW[1]}" -v n3="${NEW[2]}" -v n4="${NEW[3]}" \
    '{ if ($0 == o1) print n1; else if ($0 == o2) print n2; else if ($0 == o3) print n3; else if ($0 == o4) print n4;
       else print }' "${RUN}" > "${COPY}"
result copy:exactly_the_four_lines_differ \
  test "$(diff "${RUN}" "${COPY}" | grep -c '^<')" == 4 -a "$(diff "${RUN}" "${COPY}" | grep -c '^>')" == 4
# the filled pins at HEAD: Stage5 differs from the fixed revision in the pins only
(cd "${M}" && echo '{"pins": "filled"}' > Stage5/checks/real_h5/s5_19_real_pins.json && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm pins) || exit 1
HEAD_T="$(git -C "${M}" rev-parse HEAD)"

# ---- running the copy -----------------------------------------------------------------------------------------
fresh() {  # reset the records of the fakes; $1 = what the e4 launcher does, $2... = checker calls that fail
  rm -f "${W}"/*.txt
  echo "${1:-pass}" > "${W}/e4_mode.txt"
  shift
  printf '%s\n' "$@" > "${W}/fail.txt"
}
sessions() { find "${M}/.tmp/s5_19_s19_8" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l; }
next_second() {  # a session is named by the UTC second and never reused: start no two runs of the copy in one second
  local newest now i
  newest="$(find "${M}/.tmp/s5_19_s19_8" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | cut -c1-16 | sort \
    | tail -n 1)"
  for (( i = 0; i < 50; i++ )); do
    now="$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -z "${newest}" || "${now}" > "${newest}" ]] && return 0
    sleep 0.1
  done
  return 1
}
go() {  # runs the copy from Stage5 with the given arguments; output in out.txt, exit code in RC
  next_second || { echo "the next second did not come"; exit 1; }
  (cd "${S}" && env -u CONDA_PREFIX PATH="${T}/bin:${PATH}" LEAK_CHECK=1 CUDA_VISIBLE_DEVICES=0 \
    bash "${COPY}" "$@" > "${W}/out.txt" 2>&1)
  RC=$?
  local g
  g="$(sed -n 's/^[a-zA-Z0-9]*: process group \([0-9]*\)$/\1/p' "${W}/out.txt" | tail -n 1)"
  [[ -n "${g}" ]] && PGIDS+=("${g}")
  return 0
}
calls() { grep -c "^$1 " "${W}/check_calls.txt" 2>/dev/null; }
has() { grep -q -- "$1" "${W}/out.txt"; }

# 1 arguments: refused before any file, call or session (exit 2)
before="$(sessions)"
n=0
for args in "e4" "e4 --approved ${APPROVED}" "e4 --approved ${APPROVED} --walltime" "e4 --approved ${APPROVED} --walltime 0" \
    "e4 --approved ${APPROVED} --walltime 1441" "e4 --approved ${APPROVED} --walltime 12a" \
    "e4 --approved ${APPROVED} --walltime 0120" "e4 --approved short --walltime 120" \
    "e4 --walltime 120 --approved ${APPROVED}" "e4 --approved ${APPROVED} --walltime 120 extra" "e5" ""; do
  n=$((n + 1))
  fresh
  # shellcheck disable=SC2086
  go ${args}
  result "arguments:${n}:refused_exit_2_nothing_called" \
    test "${RC}" == 2 -a ! -e "${W}/check_calls.txt" -a ! -e "${W}/e4_env.txt" -a "$(sessions)" == "${before}"
done

# 2 e4 passing
fresh pass
go e4 --approved "${APPROVED}" --walltime 120
result e4_pass:exit_0 test "${RC}" == 0
result e4_pass:launcher_received_the_three_values \
  bash -c "grep -qx CONFIRM_S5_19_E4=1 '${W}/e4_env.txt' && grep -qx S5_19_E4_WALLTIME_MINUTES=120 '${W}/e4_env.txt' \
    && grep -qx S5_19_APPROVED_PINS_SHA256=${APPROVED} '${W}/e4_env.txt'"
# what s7_child_env passes (the names set in this environment) and the three E4 values; nothing else of this
# environment (LEAK_CHECK, CUDA_VISIBLE_DEVICES) and nothing but what bash itself adds (PWD, SHLVL, _, OLDPWD)
want_env() {
  local name
  { printf '%s\n' PYTHON STAGE5_DIR CONDA_PREFIX CONFIRM_S5_19_E4 S5_19_E4_WALLTIME_MINUTES S5_19_APPROVED_PINS_SHA256 PATH
    for name in HOME USER LOGNAME LANG LC_ALL TERM TMPDIR; do [[ -n "${!name+x}" ]] && echo "${name}"; done; } | sort
}
result e4_pass:launcher_environment_is_j1_and_the_three_only \
  test "$(cut -d= -f1 "${W}/e4_env.txt" | grep -v -x -e PWD -e SHLVL -e _ -e OLDPWD | sort)" == "$(want_env)"
result e4_pass:launcher_no_arguments test "$(cat "${W}/e4_args.txt")" == 0
result e4_pass:no_gpu_command test ! -e "${W}/nvidia_calls.txt" -a "$(calls gpu)" == 0
result e4_pass:both_gates_e4_with_v3_accepted \
  test "$(grep -c -- '^stage5_diff .*--mode e4$' "${W}/check_calls.txt")" == 2 -a "$(calls v3_accepted)" == 2 \
  -a "$(calls candidates_pins)" == 2 -a "$(calls pins)" == 2 -a "$(calls env)" == 2 -a "$(calls v1)" == 2 \
  -a "$(calls v2)" == 2 -a "$(calls candidates)" == 0 -a "$(calls prepare_sources)" == 0
result e4_pass:the_e4_check_with_its_values bash -c "grep -q -- '^e4 .*--approved ${APPROVED} .*--walltime 120 --head ${HEAD_T}$' \
  '${W}/check_calls.txt' && grep -q -- '^e4 .*--root ../.tmp/s5_19_verify/input_check ' '${W}/check_calls.txt'"
result e4_pass:no_v3_or_prepare test "$(calls v3)" == 0 -a "$(calls prepare)" == 0 -a ! -e "${W}/v3_env.txt" \
  -a ! -e "${W}/prepare_calls.txt" -a ! -e "${W}/unexpected_python.txt"
result e4_pass:limits_printed bash -c "grep -q 'E4 walltime (as given): 120 min; outer limit 3 s, then TERM and KILL after 60 s' \
  '${W}/out.txt' && grep -q '== stage e4: start .* (limit 3 s' '${W}/out.txt'"
session="$(sed -n 's/^== S19-8 session \(.*\) (mode e4)$/\1/p' "${W}/out.txt")"
result e4_pass:session_read_only bash -c "[[ -n '${session}' && ! -w '${S}/${session}' && -z \"\$(find '${S}/${session}' -perm -u+w)\" ]]"

# 3 a start gate fails: the launcher is never reached
for fail in "stage5_diff@1" "v3_accepted@1" "pins@1"; do
  fresh pass "${fail}"
  go e4 --approved "${APPROVED}" --walltime 120
  result "e4_start_gate_${fail%@*}:stopped_before_the_launcher" \
    bash -c "[[ ${RC} == 1 && ! -e '${W}/e4_env.txt' ]] && grep -q '^STOP: gate e4:' '${W}/out.txt' \
      && ! grep -q '^e4 ' '${W}/check_calls.txt'"
done

# 4 the launcher exits 4: stopped, no end gate
fresh exit4
go e4 --approved "${APPROVED}" --walltime 120
result e4_launcher_exit_4:stopped bash -c "[[ ${RC} == 1 ]] && grep -q '^STOP: e4: exit_4; the run is kept as it is' '${W}/out.txt'"
result e4_launcher_exit_4:no_end_gate test "$(grep -c -- '--mode e4$' "${W}/check_calls.txt")" == 1

# 5 the outer time limit: the group is stopped
fresh hang
go e4 --approved "${APPROVED}" --walltime 120
g="$(sed -n 's/^e4: process group \([0-9]*\)$/\1/p' "${W}/out.txt" | tail -n 1)"
result e4_time_limit:stopped bash -c "[[ ${RC} == 1 ]] && grep -q '^STOP: e4: time_limit; the run is kept as it is' '${W}/out.txt'"
result e4_time_limit:group_gone bash -c "[[ -n '${g}' && \$(ps -eo pgid= | awk -v g='${g}' '\$1 == g' | wc -l) == 0 ]]"

# 6 the end gate fails
fresh pass "candidates_pins@2"
go e4 --approved "${APPROVED}" --walltime 120
result e4_end_gate:stopped bash -c "[[ ${RC} == 1 && -e '${W}/e4_env.txt' ]] && grep -q '^STOP: gate end:' '${W}/out.txt'"

# 7 the e4 check fails
fresh pass "e4"
go e4 --approved "${APPROVED}" --walltime 120
result e4_check:stopped bash -c "[[ ${RC} == 1 ]] && grep -q '^STOP: e4: check_of_this_run' '${W}/out.txt'"

# 8 v3 as before: the GPU is checked and recorded, the V3 launcher runs, no e4 part
fresh pass
go v3 --approved "${APPROVED}"
result v3:passes_with_the_gpu bash -c "[[ ${RC} == 0 && -s '${W}/nvidia_calls.txt' ]] && grep -qx CONFIRM_S5_19_V3=1 '${W}/v3_env.txt'"
result v3:no_e4_part test "$(calls v3_accepted)" == 0 -a "$(calls e4)" == 0 -a "$(calls gpu)" == 1 \
  -a "$(grep -c -- '--mode v3$' "${W}/check_calls.txt")" == 2 -a ! -e "${W}/e4_env.txt"

# 9 prepare as before: P1 then P2, no GPU
fresh pass
go prepare --past none
result prepare:passes_p1_then_p2 bash -c "[[ ${RC} == 0 && \"\$(tr '\n' ' ' < '${W}/prepare_calls.txt')\" == 'P1 P2 ' ]]"
result prepare:no_gpu_no_e4 test ! -e "${W}/nvidia_calls.txt" -a "$(calls v3_accepted)" == 0 -a "$(calls e4)" == 0 \
  -a "$(grep -c -- '--mode prepare$' "${W}/check_calls.txt")" == 2

# 10 the outer limit of the production script (its own function, the approved 120 min and the lowest 1 min)
limit_of() { bash -c "WALLTIME=$1; $(grep -x 'E4_EXTRA_MINUTES=10 .*' "${RUN}" | cut -d' ' -f1); ${ORIG[3]}; e4_limit_seconds"; }
result production:outer_limit_120_is_7800_s test "$(limit_of 120)" == 7800
result production:outer_limit_1_is_660_s test "$(limit_of 1)" == 660

# what this test started is gone
left=0
for g in "${PGIDS[@]}"; do left=$((left + $(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l))); done
result cleanup:no_process_of_this_test_left test "${left}" == 0

echo "run_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
