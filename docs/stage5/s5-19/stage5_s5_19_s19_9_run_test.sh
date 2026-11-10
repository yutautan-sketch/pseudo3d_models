#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-9: synthetic checks of stage5_s5_19_s19_9_run.sh itself (report 275.1 K10-5, 275.2). CPU, no real
# data, no GPU, no Stage5 code: everything lives in a temporary directory.
#
# The script under test is a COPY in which exactly six named lines differ (checked below): the Stage5 directory, the
# fixed revision, the python (a synthetic git repository and a fake interpreter), the run root and the private log root
# (in the temporary directory) and the per-run limit (3 s, so that it is reached). The fake interpreter answers the
# two checkers, the extract and the record helper with "ok" unless the case says which call fails (the checks
# themselves are tested by stage5_s5_19_s19_9_check_test.py); a fake training launcher records what it receives and
# writes a line holding a metric and a path, which must stay in the private log (P2); a fake nvidia-smi answers.
# Cleanup stops only the process groups this test started.
#
#   bash ../docs/stage5/s5-19/stage5_s5_19_s19_9_run_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
RUN="${HERE}/stage5_s5_19_s19_9_run.sh"
T="$(mktemp -d)" || exit 1
W="${T}/w"
M="${T}/models"
S="${M}/Stage5"
D="${M}/docs/stage5/s5-19"
PRIV="${T}/PRIVATEMARK"   # every private path holds this word; it must never reach the shared log or session (P1-B)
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
  "${M}/.tmp/s5_19_verify/acmp_runs/20261108T153030Z" || exit 1

cat > "${T}/bin/python" <<EOF
#!/usr/bin/env bash
# fake interpreter: J-1 (python -), the two checkers, the extract and the record helper
if [[ "\$1" == "-" ]]; then cat > /dev/null; echo "python (fake)"; exit 0; fi
[[ "\$1" == "-I" ]] || { echo "\$*" >> "${W}/unexpected_python.txt"; exit 3; }
script="\$(basename "\$2")"; shift 2
case "\${script}" in
  stage5_s5_19_s19_8_check.py|stage5_s5_19_s19_9_check.py) sub="\$1"; shift ;;
  stage5_s5_19_s19_9_extract.py) sub=extract; echo "extract: error at ${PRIV}" >&2 ;;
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
# fake df: fails with a message naming the private path when the case says so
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
case "\$(grep -x -e "fail:\${PRESET}" -e "hang:\${PRESET}" -e "squat:\${PRESET}" "${W}/launcher.txt" 2>/dev/null)" in
  fail:*) exit 1 ;;
  hang:*) sleep 6051; exit 0 ;;
  squat:*) mkdir -p "\${RUN_ROOT}/s519_C1-1_seed42" ;;
esac
mkdir -p "\${RUN_ROOT}/s519_\${PRESET}_seed42/epochs/epoch_0001"; exit 0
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
    stage5_s5_19_s19_9_extract.py stage5_s5_19_s19_8_e4_record.py stage5_s5_19_s19_6_check.py stage5_s5_19_s19_7_check.py; do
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

# the copy under test: these six lines differ, nothing else
ORIG=(
  'STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"'
  'FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"'
  'P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"'
  'RUN_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_formal"'
  'LOG_ROOT="/mnt/data/3d_projects/stage5_private_work/s5_19_formal_logs"'
  'RUN_LIMIT_SECONDS=5400  # 90 minutes per run (report 275.5)'
)
NEW=("STAGE5_DIR_FIXED=\"${S}\"" "FIXED=\"${FIXED_T}\"" "P=\"${T}/bin/python\"" "RUN_ROOT=\"${ROOT_T}\""
     "LOG_ROOT=\"${LOGS_T}\"" 'RUN_LIMIT_SECONDS=3')
COPY="${D}/stage5_s5_19_s19_9_run.sh"
for i in 0 1 2 3 4 5; do
  result "copy:line_present_once:${ORIG[$i]%%=*}" test "$(grep -cxF -- "${ORIG[$i]}" "${RUN}")" == 1
done
awk -v o0="${ORIG[0]}" -v o1="${ORIG[1]}" -v o2="${ORIG[2]}" -v o3="${ORIG[3]}" -v o4="${ORIG[4]}" -v o5="${ORIG[5]}" \
    -v n0="${NEW[0]}" -v n1="${NEW[1]}" -v n2="${NEW[2]}" -v n3="${NEW[3]}" -v n4="${NEW[4]}" -v n5="${NEW[5]}" \
    '{ if ($0 == o0) print n0; else if ($0 == o1) print n1; else if ($0 == o2) print n2; else if ($0 == o3) print n3;
       else if ($0 == o4) print n4; else if ($0 == o5) print n5; else print }' "${RUN}" > "${COPY}"
result copy:exactly_the_six_lines_differ \
  test "$(diff "${RUN}" "${COPY}" | grep -c '^<')" == 6 -a "$(diff "${RUN}" "${COPY}" | grep -c '^>')" == 6

# ---- running the copy -----------------------------------------------------------------------------------------
fresh() {  # $1 = launcher cases ("fail:C1-1" ...; "" for none), $2... = calls that fail ("sub" or "sub@n")
  chmod -R u+w "${PRIV}" 2>/dev/null
  rm -rf "${ROOT_T}" "${W}"/*.txt
  printf '%s\n' ${1:-} > "${W}/launcher.txt"
  shift
  printf '%s\n' "$@" > "${W}/fail.txt"
}
next_second() {
  local newest now i
  newest="$(find "${M}/.tmp/s5_19_s19_9" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | cut -c1-16 \
    | sort | tail -n 1)"
  for (( i = 0; i < 50; i++ )); do
    now="$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -z "${newest}" || "${now}" > "${newest}" ]] && return 0
    sleep 0.1
  done
  return 1
}
sessions() { find "${M}/.tmp/s5_19_s19_9" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l; }
go() {
  next_second || { echo "the next second did not come"; exit 1; }
  (cd "${S}" && env -u CONDA_PREFIX PATH="${T}/bin:${PATH}" LEAK_CHECK=1 CUDA_VISIBLE_DEVICES=0 \
    bash "${COPY}" "$@" > "${W}/out.txt" 2>&1)
  RC=$?
  local g
  for g in $(sed -n 's/^[A-Za-z0-9-]*: process group \([0-9]*\)$/\1/p' "${W}/out.txt"); do PGIDS+=("${g}"); done
  SESSION_DIR="$(sed -n 's#^== S19-9 session \(.*\) (phase1)$#\1#p' "${W}/out.txt")"
  return 0
}
calls() { grep -c "^$1 " "${W}/calls.txt" 2>/dev/null; }
launched() { tr '\n' ' ' < "${W}/launched.txt" 2>/dev/null | sed 's/ $//'; }
shared_clean() {  # nothing of a private path in the shared log or the shared session (report 278.2 P1-B)
  ! grep -qF PRIVATEMARK "${W}/out.txt" && { [[ -z "${SESSION_DIR}" ]] || ! grep -rqF PRIVATEMARK "${S}/${SESSION_DIR}"; }
}

# 1 arguments
before="$(sessions)"
n=0
for args in "" "phase1" "phase1 --approved" "phase1 --approved short" "phase1 --approved ${APPROVED} extra" \
    "phase2 --approved ${APPROVED}" "--approved ${APPROVED} phase1"; do
  n=$((n + 1))
  fresh ""
  # shellcheck disable=SC2086
  go ${args}
  result "arguments:${n}:refused_exit_2_nothing_started" \
    test "${RC}" == 2 -a ! -e "${W}/calls.txt" -a ! -e "${W}/launched.txt" -a "$(sessions)" == "${before}" \
    -a ! -e "${ROOT_T}"
done

# 2 all nine pass
fresh ""
go phase1 --approved "${APPROVED}"
result pass:exit_0 test "${RC}" == 0
result pass:nine_in_the_fixed_order test "$(launched)" == "${ORDER}"
want_env() {
  local name
  { printf '%s\n' PYTHON STAGE5_DIR CONDA_PREFIX PATH PRESET SEED RUN_ROOT MODE STOP_AFTER_EPOCH INPUT_CHECK_RECORD \
      APPROVED_PINS_SHA256 CONFIRM
    for name in HOME USER LOGNAME LANG LC_ALL TERM TMPDIR; do [[ -n "${!name+x}" ]] && echo "${name}"; done; } | sort
}
result pass:launcher_environment_only_j1_and_the_run_values \
  test "$(cut -d= -f1 "${W}/env_C2-4.txt" | grep -v -x -e PWD -e SHLVL -e _ -e OLDPWD | sort)" == "$(want_env)"
result pass:launcher_values bash -c "grep -qx 'MODE=new' '${W}/env_C1-3.txt' && grep -qx 'STOP_AFTER_EPOCH=1' '${W}/env_C1-3.txt' \
  && grep -qx 'SEED=42' '${W}/env_C1-3.txt' && grep -qx 'CONFIRM=1' '${W}/env_C1-3.txt' \
  && grep -qx 'RUN_ROOT=${ROOT_T}' '${W}/env_C1-3.txt' && grep -qx 'PRESET=C1-3' '${W}/env_C1-3.txt' \
  && grep -qx 'APPROVED_PINS_SHA256=${APPROVED}' '${W}/env_C1-3.txt' \
  && grep -qx 'INPUT_CHECK_RECORD=/mnt/data/3d_projects/stage5_private_work/s5_19_v3/20261109T200158Z/e4/input_check_record_DO_NOT_SHARE.json' '${W}/env_C1-3.txt'"
result pass:both_gates_complete test "$(grep -c -- '^stage5_diff .*--mode e4$' "${W}/calls.txt")" == 2 \
  -a "$(calls v3_accepted)" == 2 -a "$(calls e4_accepted)" == 2 -a "$(calls e4_record_helper)" == 2 \
  -a "$(calls e4_record)" == 2 -a "$(calls acmp_accepted)" == 2 -a "$(calls candidates_pins)" == 2 \
  -a "$(calls pins)" == 2 -a "$(calls env)" == 2 -a "$(calls v1)" == 2 -a "$(calls v2)" == 2
result pass:per_run_checks test "$(calls extract)" == 9 -a "$(calls phase1_run)" == 9 -a "$(calls gpu)" == 9 \
  -a "$(calls resources)" == 19
result pass:phase1_run_values bash -c "grep -q -- '^phase1_run .*--preset C2-1 --approved ${APPROVED} --head ${HEAD_T} --limit-seconds 3$' '${W}/calls.txt' \
  && grep -q -- '^extract --run-root ${ROOT_T} --preset C2-1 --seed 42$' '${W}/calls.txt'"
result pass:resources_on_the_run_root bash -c "grep -q -- '^resources .*--disk-min 20000000000 --ram-min-percent 20$' '${W}/calls.txt'"
result pass:launcher_output_private_only bash -c "! grep -rqF 'leak_video' '${W}/out.txt' '${S}/${SESSION_DIR}' \
  && ! grep -rqF '0.98765' '${W}/out.txt' '${S}/${SESSION_DIR}' && grep -qF 'leak_video' '${LOGS_T}/$(basename "${SESSION_DIR}")/C0.log'"
result pass:session_and_private_logs_read_only bash -c "[[ -n '${SESSION_DIR}' && -z \"\$(find '${S}/${SESSION_DIR}' '${LOGS_T}' -perm -u+w -type f)\" ]]"
result pass:no_unexpected_call test ! -e "${W}/unexpected_python.txt"
result pass:no_private_path_in_shared shared_clean
result pass:private_errors_kept_private bash -c "grep -qF 'extract: error at' '${LOGS_T}/$(basename "${SESSION_DIR}")/stderr_DO_NOT_SHARE.txt'"

# 3 the run root is not empty: nothing is started or removed
fresh ""
mkdir -p "${ROOT_T}" && echo kept > "${ROOT_T}/earlier.txt"
go phase1 --approved "${APPROVED}"
result root_not_empty:stopped_nothing_removed bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' && -e '${ROOT_T}/earlier.txt' ]] \
  && grep -q '^STOP: the run root is not empty' '${W}/out.txt'"

# 3b report 278.2 P1-B: a failing df names the private path; only a fixed message reaches the shared log
fresh ""
touch "${W}/df_fail.txt"
go phase1 --approved "${APPROVED}"
result df_fails:fixed_message_only bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] \
  && grep -q '^STOP: disk record of the parent of the run root' '${W}/out.txt'"
result df_fails:no_private_path_in_shared shared_clean
rm -f "${W}/df_fail.txt"

# 3c the private log root cannot be created (a file is in its place): a fixed message only
fresh ""
rm -rf "${LOGS_T}" && echo "in the way" > "${LOGS_T}"
go phase1 --approved "${APPROVED}"
result log_root_fails:fixed_message_no_private_path bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] \
  && grep -q '^STOP: cannot create the private log root' '${W}/out.txt' && ! grep -qF PRIVATEMARK '${W}/out.txt'"
rm -f "${LOGS_T}"

# 4 a start gate fails: no launcher, no run root
for f in "acmp_accepted@1" "e4_record@1" "e4_accepted@1" "stage5_diff@1"; do
  fresh "" "${f}"
  go phase1 --approved "${APPROVED}"
  result "start_gate_${f%@*}:no_launcher_no_root" bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' && ! -e '${ROOT_T}' ]] \
    && grep -q '^STOP: gate start:' '${W}/out.txt'"
done

# 5 the second run fails: no later run, no end gate
fresh "fail:C1-1"
go phase1 --approved "${APPROVED}"
result second_run_exit_1:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 C1-1' ]] && grep -q '^STOP: C1-1: exit_1' '${W}/out.txt'"
result second_run_exit_1:no_end_gate test "$(grep -c -- '--mode e4$' "${W}/calls.txt")" == 1

# 6 the check of the third run fails
fresh "" "phase1_run@3"
go phase1 --approved "${APPROVED}"
result third_check:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 C1-1 C2-1' ]] && grep -q '^STOP: C2-1: check_of_this_run' '${W}/out.txt'"

# 7 resources before the first run (the first resources call is the parent of the run root)
fresh "" "resources@2"
go phase1 --approved "${APPROVED}"
result resources_before:not_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: C0: resources_before' '${W}/out.txt'"

# 8 resources after the first run
fresh "" "resources@3"
go phase1 --approved "${APPROVED}"
result resources_after:next_not_started bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C0: resources_after' '${W}/out.txt'"

# 9 the GPU is not free before the second run
fresh "" "gpu@2"
go phase1 --approved "${APPROVED}"
result gpu_before_second:not_started bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C1-1: gpu_not_to_itself' '${W}/out.txt'"

# 10 the per-run limit
fresh "hang:C0"
go phase1 --approved "${APPROVED}"
g="$(sed -n 's/^C0: process group \([0-9]*\)$/\1/p' "${W}/out.txt" | tail -n 1)"
result time_limit:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C0: time_limit' '${W}/out.txt'"
result time_limit:group_gone bash -c "[[ -n '${g}' && \$(ps -eo pgid= | awk -v g='${g}' '\$1 == g' | wc -l) == 0 ]]"

# 11 the next run's directory already exists
fresh "squat:C0"
go phase1 --approved "${APPROVED}"
result run_directory_exists:not_started bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0' ]] && grep -q '^STOP: C1-1: run_directory_exists' '${W}/out.txt'"

# 12 the end gate fails
fresh "" "v3_accepted@2"
go phase1 --approved "${APPROVED}"
result end_gate:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == '${ORDER}' ]] && grep -q '^STOP: gate end:' '${W}/out.txt'"

# 13 the production values
result production:order_limit_disk_ram bash -c "grep -qx 'PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)' '${RUN}' \
  && grep -qx 'RUN_LIMIT_SECONDS=5400  # 90 minutes per run (report 275.5)' '${RUN}' \
  && grep -qx 'DISK_MIN_BYTES=20000000000   # decimal, report 275.2 P4' '${RUN}' && grep -qx 'RAM_MIN_PERCENT=20' '${RUN}' \
  && grep -qx 'GRACE_SECONDS=60' '${RUN}' && grep -qx 'SEED=42' '${RUN}'"

left=0
for g in "${PGIDS[@]}"; do left=$((left + $(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l))); done
result cleanup:no_process_of_this_test_left test "${left}" == 0

echo "run_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
