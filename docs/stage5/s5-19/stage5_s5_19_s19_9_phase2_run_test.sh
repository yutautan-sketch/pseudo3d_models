#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-9 phase 2: synthetic checks of stage5_s5_19_s19_9_phase2_run.sh itself (report 284.4). CPU, no real
# data, no GPU, no Stage5 code: everything lives in a temporary directory.
#
# The script under test is a COPY in which exactly six named lines differ (checked below): the Stage5 directory, the
# fixed revision, the python (a synthetic git repository and a fake interpreter), the run root and the private log root
# (in the temporary directory) and the per-run limit (3 s). The fake interpreter answers the checkers, the two extracts
# and the record helper with "ok" unless the case says which call fails (the checks themselves are tested by
# stage5_s5_19_s19_9_phase2_check_test.py); a fake training launcher records what it receives and writes a metric
# and a path, which must stay private; a fake nvidia-smi answers; a fake df fails when the case says so.
#
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_run_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
RUN="${HERE}/stage5_s5_19_s19_9_phase2_run.sh"
T="$(mktemp -d)" || exit 1
W="${T}/w"
M="${T}/models"
S="${M}/Stage5"
D="${M}/docs/stage5/s5-19"
PRIV="${T}/PRIVATEMARK"
ROOT_T="${PRIV}/s5_19_formal"
LOGS_T="${PRIV}/s5_19_formal_logs"
REAL_DF="$(command -v df)"
PASSED=0
FAILED=0
PGIDS=()
APPROVED="$(printf 'approved' | sha256sum | cut -d' ' -f1)"
ORDER="C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4"
LEAK="validation AP 0.98765 /mnt/data/3d_projects/pseudo3d_dataset/leak_video.h5"

cleanup() {
  local g
  for g in "${PGIDS[@]}"; do kill -KILL -- "-${g}" 2>/dev/null; done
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
mkdir -p "${W}" "${T}/bin" "${PRIV}" "${S}/checks/real_h5" "${D}" "${S}/external/PointNeXt/openpoints" \
  "${M}/.tmp/s5_19_verify/v1_runs/20261108T153247Z" "${M}/.tmp/s5_19_verify/v2_runs/20261109T015726Z" \
  "${M}/.tmp/s5_19_verify/v3_runs/20261109T173211Z" "${M}/.tmp/s5_19_verify/input_check/20261109T200158Z" \
  "${M}/.tmp/s5_19_verify/acmp_runs/20261108T153030Z" "${M}/.tmp/s5_19_s19_9/20261110T050843Z_phase1" || exit 1

cat > "${T}/bin/python" <<EOF
#!/usr/bin/env bash
# fake interpreter: J-1 (python -), the checkers, the two extracts and the record helper
if [[ "\$1" == "-" ]]; then cat > /dev/null; echo "python (fake)"; exit 0; fi
[[ "\$1" == "-I" ]] || { echo "\$*" >> "${W}/unexpected_python.txt"; exit 3; }
script="\$(basename "\$2")"; shift 2
case "\${script}" in
  stage5_s5_19_s19_8_check.py|stage5_s5_19_s19_9_check.py|stage5_s5_19_s19_9_phase2_check.py) sub="\$1"; shift ;;
  stage5_s5_19_s19_9_extract.py) sub=extract; echo "extract: error at ${PRIV}" >&2 ;;
  stage5_s5_19_s19_9_phase2_extract.py) sub=extract2; echo "extract2: error at ${PRIV}" >&2
    [[ -e "${W}/slow_extract2.txt" ]] && sleep 3 ;;
  stage5_s5_19_s19_8_e4_record.py) sub=e4_record_helper; echo "e4_record: error at ${PRIV}" >&2 ;;
  *) echo "\${script} \$*" >> "${W}/unexpected_python.txt"; exit 3 ;;
esac
echo "\${sub} \$*" >> "${W}/calls.txt"
n="\$(grep -c "^\${sub} " "${W}/calls.txt")"
if grep -qx -e "\${sub}" -e "\${sub}@\${n}" "${W}/fail.txt" 2>/dev/null; then echo '{"ok": false}'; exit 1; fi
echo '{"ok": true}'; exit 0
EOF
cat > "${T}/bin/df" <<EOF
#!/usr/bin/env bash
if [[ -e "${W}/df_fail.txt" ]]; then echo "df: \${@: -1}: cannot read (${PRIV})" >&2; exit 1; fi
exec "${REAL_DF}" "\$@"
EOF
cat > "${T}/bin/nvidia-smi" <<EOF
#!/usr/bin/env bash
echo "\$*" >> "${W}/nvidia_calls.txt"
echo "NVIDIA GeForce RTX 5090, 32607 MiB, 1 MiB, 0 %"
EOF
cat > "${S}/train_stage5_s5_19.sh" <<EOF
# fake training launcher: records what it receives, writes a metric and a path (private log only), then the case
env | sort > "${W}/env_\${PRESET}.txt"
echo "\${PRESET}" >> "${W}/launched.txt"
echo "${LEAK}"
case "\$(grep -x -e "fail:\${PRESET}" -e "hang:\${PRESET}" -e "sleep2:\${PRESET}" "${W}/launcher.txt" 2>/dev/null)" in
  fail:*) exit 1 ;;
  hang:*) sleep 6061; exit 0 ;;
  sleep2:*) sleep 2 ;;
esac
exit 0
EOF
chmod +x "${T}/bin/python" "${T}/bin/nvidia-smi" "${T}/bin/df"
echo '{"pins": "unfilled"}' > "${S}/checks/real_h5/s5_19_real_pins.json"
echo "synthetic" > "${S}/train_stage5_s5_19.py"
for f in log_261108_s216_j1.log s5_19_verify/v1_runs/20261108T153247Z/summary.json \
    s5_19_verify/v2_runs/20261109T015726Z/summary.json s5_19_verify/v3_runs/20261109T173211Z/summary.json \
    s5_19_verify/input_check/20261109T200158Z/summary.json s5_19_verify/acmp_runs/20261108T153030Z/summary.json; do
  echo "synthetic ${f}" > "${M}/.tmp/${f}"
done
for f in stage5_s5_19_s19_8_lib.sh stage5_s5_19_s19_7_lib.sh stage5_s5_19_s19_8_check.py stage5_s5_19_s19_9_check.py \
    stage5_s5_19_s19_9_extract.py stage5_s5_19_s19_9_phase2_check.py stage5_s5_19_s19_9_phase2_extract.py \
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
  'RUN_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_formal"'
  'LOG_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_formal_logs"'
  'RUN_LIMIT_SECONDS=37800  # 10.5 hours per run (report 284.6)'
)
NEW=("STAGE5_DIR_FIXED=\"${S}\"" "FIXED=\"${FIXED_T}\"" "P=\"${T}/bin/python\"" "RUN_ROOT=\"${ROOT_T}\""
     "LOG_ROOT=\"${LOGS_T}\"" 'RUN_LIMIT_SECONDS=3')
COPY="${D}/stage5_s5_19_s19_9_phase2_run.sh"
for i in 0 1 2 3 4 5; do
  result "copy:line_present_once:${ORIG[$i]%%=*}" test "$(grep -cxF -- "${ORIG[$i]}" "${RUN}")" == 1
done
awk -v o0="${ORIG[0]}" -v o1="${ORIG[1]}" -v o2="${ORIG[2]}" -v o3="${ORIG[3]}" -v o4="${ORIG[4]}" -v o5="${ORIG[5]}" \
    -v n0="${NEW[0]}" -v n1="${NEW[1]}" -v n2="${NEW[2]}" -v n3="${NEW[3]}" -v n4="${NEW[4]}" -v n5="${NEW[5]}" \
    '{ if ($0 == o0) print n0; else if ($0 == o1) print n1; else if ($0 == o2) print n2; else if ($0 == o3) print n3;
       else if ($0 == o4) print n4; else if ($0 == o5) print n5; else print }' "${RUN}" > "${COPY}"
result copy:exactly_the_six_lines_differ \
  test "$(diff "${RUN}" "${COPY}" | grep -c '^<')" == 6 -a "$(diff "${RUN}" "${COPY}" | grep -c '^>')" == 6
# a second copy for report 288.3 (P2-R2) only: the same six lines and the first estimate set to 1 s, so that a launcher
# of 2 s is the largest time seen and the estimate follows the launcher (and not the extract and checks after it)
EST_LINE='FIRST_ESTIMATE_SECONDS=29925   # 19 epochs x 1575 s, the largest epoch of phase 1 (report 283.2)'
COPY2="${D}/stage5_s5_19_s19_9_phase2_run_estimate1.sh"
result copy2:estimate_line_present_once test "$(grep -cxF -- "${EST_LINE}" "${RUN}")" == 1
awk -v o="${EST_LINE}" '{ if ($0 == o) print "FIRST_ESTIMATE_SECONDS=1"; else print }' "${COPY}" > "${COPY2}"
result copy2:exactly_seven_lines_differ \
  test "$(diff "${RUN}" "${COPY2}" | grep -c '^<')" == 7 -a "$(diff "${RUN}" "${COPY2}" | grep -c '^>')" == 7

# ---- running the copy -----------------------------------------------------------------------------------------
fresh() {  # the nine phase-1 run directories; $1 = launcher cases; $2... = calls that fail ("sub" or "sub@n")
  chmod -R u+w "${PRIV}" 2>/dev/null
  rm -rf "${ROOT_T}" "${W}"/*.txt
  local p
  for p in ${ORDER}; do mkdir -p "${ROOT_T}/s519_${p}_seed42/epochs/epoch_0001"; done
  printf '%s\n' ${1:-} > "${W}/launcher.txt"
  shift
  printf '%s\n' "$@" > "${W}/fail.txt"
}
next_second() {
  local newest now i
  newest="$(find "${M}/.tmp/s5_19_s19_9" -mindepth 1 -maxdepth 1 -type d -name '*_phase2' -printf '%f\n' 2>/dev/null \
    | cut -c1-16 | sort | tail -n 1)"
  for (( i = 0; i < 50; i++ )); do
    now="$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -z "${newest}" || "${now}" > "${newest}" ]] && return 0
    sleep 0.1
  done
  return 1
}
sessions() { find "${M}/.tmp/s5_19_s19_9" -mindepth 1 -maxdepth 1 -type d -name '*_phase2' 2>/dev/null | wc -l; }
go() {  # SCRIPT (default the copy) runs with the given arguments
  next_second || { echo "the next second did not come"; exit 1; }
  (cd "${S}" && env -u CONDA_PREFIX PATH="${T}/bin:${PATH}" LEAK_CHECK=1 CUDA_VISIBLE_DEVICES=0 \
    bash "${SCRIPT:-${COPY}}" "$@" > "${W}/out.txt" 2>&1)
  RC=$?
  local g
  for g in $(sed -n 's/^[A-Za-z0-9-]*: process group \([0-9]*\)$/\1/p' "${W}/out.txt"); do PGIDS+=("${g}"); done
  SESSION_DIR="$(sed -n 's#^== S19-9 session \(.*\) (phase2)$#\1#p' "${W}/out.txt")"
  return 0
}
calls() { grep -c "^$1 " "${W}/calls.txt" 2>/dev/null; }
launched() { tr '\n' ' ' < "${W}/launched.txt" 2>/dev/null | sed 's/ $//'; }
shared_clean() {
  ! grep -qF PRIVATEMARK "${W}/out.txt" && { [[ -z "${SESSION_DIR}" ]] || ! grep -rqF PRIVATEMARK "${S}/${SESSION_DIR}"; }
}

# 1 arguments
before="$(sessions)"
n=0
for args in "" "phase2" "phase2 --approved" "phase2 --approved short" "phase2 --approved ${APPROVED} extra" \
    "phase1 --approved ${APPROVED}" "--approved ${APPROVED} phase2"; do
  n=$((n + 1))
  fresh ""
  # shellcheck disable=SC2086
  go ${args}
  result "arguments:${n}:refused_exit_2_nothing_started" \
    test "${RC}" == 2 -a ! -e "${W}/calls.txt" -a ! -e "${W}/launched.txt" -a "$(sessions)" == "${before}"
done

# 2 all nine pass
fresh ""
go phase2 --approved "${APPROVED}"
result pass:exit_0 test "${RC}" == 0
result pass:nine_in_the_fixed_order test "$(launched)" == "${ORDER}"
want_env() {
  local name
  { printf '%s\n' PYTHON STAGE5_DIR CONDA_PREFIX PATH PRESET SEED RUN_ROOT MODE STOP_AFTER_EPOCH INPUT_CHECK_RECORD \
      APPROVED_PINS_SHA256 CONFIRM
    for name in HOME USER LOGNAME LANG LC_ALL TERM TMPDIR; do [[ -n "${!name+x}" ]] && echo "${name}"; done; } | sort
}
result pass:launcher_environment_only_j1_and_the_run_values \
  test "$(cut -d= -f1 "${W}/env_C1-4.txt" | grep -v -x -e PWD -e SHLVL -e _ -e OLDPWD | sort)" == "$(want_env)"
result pass:resume_to_20 bash -c "grep -qx 'MODE=resume' '${W}/env_C2-2.txt' && grep -qx 'STOP_AFTER_EPOCH=20' '${W}/env_C2-2.txt' \
  && grep -qx 'SEED=42' '${W}/env_C2-2.txt' && grep -qx 'PRESET=C2-2' '${W}/env_C2-2.txt' && grep -qx 'RUN_ROOT=${ROOT_T}' '${W}/env_C2-2.txt'"
result pass:both_gates_with_the_phase1_session test "$(calls phase1_baseline)" == 2 -a "$(calls acmp_accepted)" == 2 \
  -a "$(calls e4_accepted)" == 2 -a "$(calls e4_record)" == 2 -a "$(calls v3_accepted)" == 2 \
  -a "$(grep -c -- '^stage5_diff .*--mode e4$' "${W}/calls.txt")" == 2
result pass:per_run_checks test "$(calls extract)" == 9 -a "$(calls untouched)" == 9 -a "$(calls budget)" == 9 \
  -a "$(calls extract2)" == 9 -a "$(calls phase2_run)" == 9 -a "$(calls gpu)" == 9 -a "$(calls resources)" == 18
result pass:untouched_before_each bash -c "grep -q -- '^untouched .*--preset C1-3 --session ../.tmp/s5_19_s19_9/20261110T050843Z_phase1$' '${W}/calls.txt'"
result pass:budget_first_and_last bash -c "grep -qx -- 'budget --used 0 --remaining-runs 9 --estimate 29925 --budget 340200' '${W}/calls.txt' \
  && grep -q -- '^budget --used [0-9]* --remaining-runs 1 --estimate 29925 --budget 340200$' '${W}/calls.txt' \
  && [[ \$(grep -c '^budget ' '${W}/calls.txt') == 9 ]]"
result pass:phase2_run_values bash -c "grep -q -- '^phase2_run .*--preset C2-1 --approved ${APPROVED} --head ${HEAD_T} --limit-seconds 3 --session ../.tmp/s5_19_s19_9/20261110T050843Z_phase1$' '${W}/calls.txt' \
  && grep -q -- '^extract2 --run-root ${ROOT_T} --preset C2-1 --seed 42$' '${W}/calls.txt'"
result pass:no_private_path_in_shared shared_clean
result pass:launcher_output_private_only bash -c "grep -qF 'leak_video' '${LOGS_T}/$(basename "${SESSION_DIR}")/C0.log'"
result pass:session_and_private_logs_read_only bash -c "[[ -n '${SESSION_DIR}' && -z \"\$(find '${S}/${SESSION_DIR}' '${LOGS_T}' -perm -u+w -type f)\" ]]"
result pass:no_unexpected_call test ! -e "${W}/unexpected_python.txt"

# 3 the run root does not hold exactly the nine runs: nothing is started or removed
fresh ""
mkdir "${ROOT_T}/s519_C0_seed100"
go phase2 --approved "${APPROVED}"
result root_extra_run:not_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' && -d '${ROOT_T}/s519_C0_seed100' ]] \
  && grep -q '^STOP: the run root does not hold exactly the nine phase-1 runs' '${W}/out.txt'"
fresh ""
rmdir "${ROOT_T}/s519_C2-4_seed42/epochs/epoch_0001" "${ROOT_T}/s519_C2-4_seed42/epochs" "${ROOT_T}/s519_C2-4_seed42"
go phase2 --approved "${APPROVED}"
result root_missing_run:not_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] \
  && grep -q '^STOP: the run root does not hold exactly the nine phase-1 runs' '${W}/out.txt'"

# 4 the start gate (the phase-1 session) and the end gate
fresh "" "phase1_baseline@1"
go phase2 --approved "${APPROVED}"
result start_gate_phase1_session:no_launcher bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: gate start: the accepted phase-1 session' '${W}/out.txt'"
fresh "" "phase1_baseline@2"
go phase2 --approved "${APPROVED}"
result end_gate:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == '${ORDER}' ]] && grep -q '^STOP: gate end:' '${W}/out.txt'"

# 5 the second run is not the accepted phase-1 run
fresh "" "untouched@2"
go phase2 --approved "${APPROVED}"
result untouched_second:not_started bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C1-1: not_the_accepted_phase1_run' '${W}/out.txt'"

# 6 the budget projection before the third run
fresh "" "budget@3"
go phase2 --approved "${APPROVED}"
result budget_third:held bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 C1-1' ]] && grep -q '^STOP: C2-1: budget_projection_exceeded' '${W}/out.txt'"

# 7 the first launcher fails; 8 the fourth check fails
fresh "fail:C0"
go phase2 --approved "${APPROVED}"
result first_run_exit_1:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C0: exit_1' '${W}/out.txt'"
fresh "" "phase2_run@4"
go phase2 --approved "${APPROVED}"
result fourth_check:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 C1-1 C2-1 C1-2' ]] && grep -q '^STOP: C1-2: check_of_this_run' '${W}/out.txt'"

# 9 the per-run limit
fresh "hang:C0"
go phase2 --approved "${APPROVED}"
g="$(sed -n 's/^C0: process group \([0-9]*\)$/\1/p' "${W}/out.txt" | tail -n 1)"
result time_limit:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C0: time_limit' '${W}/out.txt'"
result time_limit:group_gone bash -c "[[ -n '${g}' && \$(ps -eo pgid= | awk -v g='${g}' '\$1 == g' | wc -l) == 0 ]]"

# 10 df fails before the first run: a fixed message, nothing private shared
fresh ""
touch "${W}/df_fail.txt"
go phase2 --approved "${APPROVED}"
result df_fails:resources_before bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: C0: resources_before' '${W}/out.txt'"
result df_fails:no_private_path_in_shared shared_clean
rm -f "${W}/df_fail.txt"

# 10b report 288.3 P2-R2: the extract and checks after a launcher are not launcher time
fresh ""
touch "${W}/slow_extract2.txt"
go phase2 --approved "${APPROVED}"
used2="$(sed -n 's/^budget --used \([0-9]*\) --remaining-runs 8 .*/\1/p' "${W}/calls.txt")"
result launcher_time:slow_checks_not_counted bash -c "[[ ${RC} == 0 && -n '${used2}' && '${used2}' -le 1 ]] \
  && grep -q '^C0: launcher [01] s, extract and checks [3-9] s; launcher time used [01] s of 340200 s$' '${W}/out.txt'"
rm -f "${W}/slow_extract2.txt"
fresh "sleep2:C0"
touch "${W}/slow_extract2.txt"
SCRIPT="${COPY2}" go phase2 --approved "${APPROVED}"
line2="$(grep '^budget .* --remaining-runs 8 ' "${W}/calls.txt")"
result launcher_time:estimate_follows_the_launcher bash -c "[[ ${RC} == 0 ]] \
  && [[ '${line2}' =~ ^budget\ --used\ [23]\ --remaining-runs\ 8\ --estimate\ [23]\ --budget\ 340200$ ]]"
rm -f "${W}/slow_extract2.txt"

# 11 the production values
result production:limit_budget_estimate_order bash -c "grep -qx 'RUN_LIMIT_SECONDS=37800  # 10.5 hours per run (report 284.6)' '${RUN}' \
  && grep -qx 'BUDGET_SECONDS=340200   # 94.5 hours, the phase-2 budget the user consented to (report 284.6)' '${RUN}' \
  && grep -qx 'FIRST_ESTIMATE_SECONDS=29925   # 19 epochs x 1575 s, the largest epoch of phase 1 (report 283.2)' '${RUN}' \
  && grep -qx 'PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)' '${RUN}' && grep -qx 'GRACE_SECONDS=60' '${RUN}' \
  && grep -qx 'SEED=42' '${RUN}' && grep -q '^PHASE1_SESSION=\"../.tmp/s5_19_s19_9/20261110T050843Z_phase1\"' '${RUN}'"

left=0
for g in "${PGIDS[@]}"; do left=$((left + $(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l))); done
result cleanup:no_process_of_this_test_left test "${left}" == 0

echo "run_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
