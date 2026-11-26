#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 seeds 100 / 200 (report 356, VB-C4 part 2): synthetic checks of stage5_s5_19_formal_run.sh itself, in both
# branches. CPU, no real data, no GPU, no Stage5 code: everything lives in a temporary directory.
#
# The script under test is a COPY in which exactly six named lines differ (checked below): the Stage5 directory, the
# fixed revision, the python (a synthetic git repository and a fake interpreter), the private base (in the temporary
# directory) and the two segment limits (3 s). The fake interpreter answers the checkers, formal_check, rb_check and
# the record helper with "ok" unless the case says which call fails (the checks themselves are tested by
# stage5_s5_19_formal_check_test.py and the seed-42 suites); the R_B library is the real one (its rb_source_gate makes
# the real diff and status against the RB_REVISION tag of the synthetic repository). A fake training launcher records
# what it receives, makes the run directory and writes a metric and a path, which must stay private.
#
#   bash ../docs/stage5/s5-19/stage5_s5_19_formal_run_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
RUN="${HERE}/stage5_s5_19_formal_run.sh"
T="$(mktemp -d)" || exit 1
W="${T}/w"
M="${T}/models"
S="${M}/Stage5"
D="${M}/docs/stage5/s5-19"
PRIV="${T}/PRIVATEMARK"
MEMO_ROOT="${PRIV}/s5_19_formal_memo"
LEGACY_ROOT="${PRIV}/s5_19_formal"
PASSED=0
FAILED=0
PGIDS=()
APPROVED="$(printf 'approved' | sha256sum | cut -d' ' -f1)"
ORDER="C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4"
LEAK="validation AP 0.98765 /mnt/data/3d_projects/pseudo3d_dataset/leak_video.h5"
RB_REV="$(sed -n 's/^RB_REVISION="\([0-9a-f]*\)".*/\1/p' "${HERE}/stage5_s5_19_rb_lib.sh")"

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
  if "$@"; then echo "pass ${name}"; PASSED=$((PASSED + 1)); return; fi
  echo "FAIL ${name}"; FAILED=$((FAILED + 1))
  tail -n 3 "${W}/out.txt" 2>/dev/null | sed "s#${T}#<tmp>#g; s#^#    | #"
}

# ---- the world ------------------------------------------------------------------------------------------------
mkdir -p "${W}" "${T}/bin" "${PRIV}" "${S}/checks/real_h5" "${D}" "${S}/external/PointNeXt/openpoints" || exit 1
for f in v1_runs/20261108T153247Z v2_runs/20261109T015726Z v3_runs/20261109T173211Z input_check/20261109T200158Z \
    acmp_runs/20261108T153030Z v1_runs/20261124T050845Z; do
  mkdir -p "${M}/.tmp/s5_19_verify/${f}" && echo "synthetic" > "${M}/.tmp/s5_19_verify/${f}/summary.json"
done
mkdir -p "${M}/.tmp/s5_19_speed/vbg1/20261125T151300Z" "${M}/.tmp/s5_19_speed/vbg3/20261125T160308Z"
echo synthetic > "${M}/.tmp/s5_19_speed/vbg1/20261125T151300Z/aggregate.json"
echo synthetic > "${M}/.tmp/s5_19_speed/vbg3/20261125T160308Z/summary.json"
echo synthetic > "${M}/.tmp/log_261108_s216_j1.log"

cat > "${T}/bin/python" <<EOF
#!/usr/bin/env bash
# fake interpreter: J-1 (python -), the checkers, formal_check, rb_check (called by rb_source_gate) and the record helper
if [[ "\$1" == "-" ]]; then cat > /dev/null; echo "python (fake)"; exit 0; fi
if [[ "\$1" == "-I" ]]; then shift; fi
script="\$(basename "\$1")"; shift
case "\${script}" in
  stage5_s5_19_s19_8_check.py|stage5_s5_19_s19_9_check.py|stage5_s5_19_formal_check.py|stage5_s5_19_rb_check.py) sub="\$1"; shift ;;
  stage5_s5_19_s19_8_e4_record.py) sub=e4_record_helper; echo "e4_record: error at ${PRIV}" >&2 ;;
  *) echo "\${script} \$*" >> "${W}/unexpected_python.txt"; exit 3 ;;
esac
case "\${sub}" in extract1|extract2|recompute) echo "\${sub}: error at ${PRIV}" >&2 ;; esac
if [[ "\${sub}" == "run_map" ]] && grep -qx run_map_empty "${W}/fail.txt" 2>/dev/null; then exit 0; fi   # writes nothing
echo "\${sub} \$*" >> "${W}/calls.txt"
n="\$(grep -c "^\${sub} " "${W}/calls.txt")"
if grep -qx -e "\${sub}" -e "\${sub}@\${n}" "${W}/fail.txt" 2>/dev/null; then echo '{"ok": false}'; exit 1; fi
echo '{"ok": true}'; exit 0
EOF
REAL_LS="$(command -v ls)"
REAL_CHMOD="$(command -v chmod)"
cat > "${T}/bin/ls" <<EOF
#!/usr/bin/env bash
# fake ls: fails on a run root when the case says so (report 357.2 FORMAL-R1)
if [[ -e "${W}/ls_fail.txt" && "\${@: -1}" == *PRIVATEMARK* ]]; then echo "ls: cannot open (${PRIV})" >&2; exit 2; fi
exec "${REAL_LS}" "\$@"
EOF
cat > "${T}/bin/chmod" <<EOF
#!/usr/bin/env bash
# fake chmod: fails on the session when the case says so (report 357.2 FORMAL-R2)
if [[ -e "${W}/chmod_fail.txt" && "\${@: -1}" == *s5_19_formal/* ]]; then exit 1; fi
exec "${REAL_CHMOD}" "\$@"
EOF
chmod +x "${T}/bin/ls" "${T}/bin/chmod"
cat > "${T}/bin/nvidia-smi" <<EOF
#!/usr/bin/env bash
echo "NVIDIA GeForce RTX 5090, 32607 MiB, 1 MiB, 0 %"
EOF
cat > "${S}/train_stage5_s5_19.sh" <<EOF
# fake training launcher: records what it receives, makes the run directory, writes a metric and a path (private log)
env | sort > "${W}/env_\${PRESET}_\${MODE}.txt"
echo "\${PRESET} \${MODE}" >> "${W}/launched.txt"
mkdir -p "\${RUN_ROOT}/s519_\${PRESET}_seed\${SEED}"
echo "${LEAK}"
case "\$(grep -x -e "fail:\${PRESET}:\${MODE}" -e "hang:\${PRESET}:\${MODE}" "${W}/launcher.txt" 2>/dev/null)" in
  fail:*) exit 1 ;;
  hang:*) sleep 6061; exit 0 ;;
esac
exit 0
EOF
chmod +x "${T}/bin/python" "${T}/bin/nvidia-smi"
echo '{"pins": "unfilled"}' > "${S}/checks/real_h5/s5_19_real_pins.json"
echo "synthetic" > "${S}/train_stage5_s5_19.py"
for f in stage5_s5_19_s19_8_lib.sh stage5_s5_19_s19_7_lib.sh stage5_s5_19_s19_8_check.py stage5_s5_19_s19_9_check.py \
    stage5_s5_19_s19_9_extract.py stage5_s5_19_s19_9_phase2_check.py stage5_s5_19_s19_9_phase2_extract.py \
    stage5_s5_19_s19_8_e4_record.py stage5_s5_19_formal_check.py stage5_s5_19_rb_lib.sh stage5_s5_19_rb_check.py; do
  cp "${HERE}/${f}" "${D}/${f}" || exit 1
done
(cd "${S}/external/PointNeXt" && git init -q && echo x > openpoints/x && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm pointnext) || exit 1
(cd "${M}" && printf '.tmp/\nStage5/external/\ndocs/\n' > .gitignore && git init -q && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm fixed) || exit 1
FIXED_T="$(git -C "${M}" rev-parse HEAD)"
(cd "${M}" && echo '{"pins": "filled"}' > Stage5/checks/real_h5/s5_19_real_pins.json && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm pins && git tag "${RB_REV}") || exit 1
HEAD_T="$(git -C "${M}" rev-parse HEAD)"

ORIG=(
  'STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"'
  'FIXED="75b794d0a261695127c13ce1cefe1253e400d1bf"'
  'P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"'
  'PRIVATE_BASE="/mnt/data/3d_projects/stage5_private_work"'
  'SEG1_LIMIT_SECONDS=5400    # epoch 1, as seed 42'"'"'s phase 1 (report 275.5)'
  'SEG2_LIMIT_SECONDS=37800   # epochs 2..20, as seed 42'"'"'s phase 2 (report 284.6)'
)
NEW=("STAGE5_DIR_FIXED=\"${S}\"" "FIXED=\"${FIXED_T}\"" "P=\"${T}/bin/python\"" "PRIVATE_BASE=\"${PRIV}\""
     'SEG1_LIMIT_SECONDS=3' 'SEG2_LIMIT_SECONDS=3')
COPY="${D}/stage5_s5_19_formal_run.sh"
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
fresh() {  # $1 = launcher cases; $2... = calls that fail ("sub" or "sub@n"); the run roots empty
  chmod -R u+w "${PRIV}" 2>/dev/null
  rm -rf "${MEMO_ROOT}" "${LEGACY_ROOT}" "${W}"/*.txt
  printf '%s\n' ${1:-} > "${W}/launcher.txt"
  shift
  printf '%s\n' "$@" > "${W}/fail.txt"
}
next_second() {
  local newest now i
  newest="$(find "${M}/.tmp/s5_19_formal" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | cut -c1-16 \
    | sort | tail -n 1)"
  for (( i = 0; i < 50; i++ )); do
    now="$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -z "${newest}" || "${now}" > "${newest}" ]] && return 0
    sleep 0.1
  done
  return 1
}
sessions() { find "${M}/.tmp/s5_19_formal" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l; }
go() {
  next_second || { echo "the next second did not come"; exit 1; }
  (cd "${S}" && env -u CONDA_PREFIX PATH="${T}/bin:${PATH}" CUDA_VISIBLE_DEVICES=0 bash "${COPY}" "$@" \
    > "${W}/out.txt" 2>&1)
  RC=$?
  local g
  for g in $(sed -n 's/^[A-Za-z0-9.-]*: process group \([0-9]*\)$/\1/p' "${W}/out.txt"); do PGIDS+=("${g}"); done
  SESSION_DIR="$(sed -n 's#^== S5-19 formal session \(.*\) (.*)$#\1#p' "${W}/out.txt")"
  return 0
}
calls() { local n; n="$(grep -c "^$1 " "${W}/calls.txt" 2>/dev/null)"; echo "${n:-0}"; }
launched() { tr '\n' ',' < "${W}/launched.txt" 2>/dev/null | sed 's/,$//'; }
all18() { local p out=""; for p in ${ORDER}; do out+="${p} new,${p} resume,"; done; echo "${out%,}"; }
shared_clean() {
  ! grep -qF PRIVATEMARK "${W}/out.txt" && { [[ -z "${SESSION_DIR}" ]] || ! grep -rqF PRIVATEMARK "${S}/${SESSION_DIR}"; }
}

# 1 arguments
before="$(sessions)"
n=0
for args in "" "formal" "formal --branch memo --seed 100" "formal --branch memo --seed 100 --approved short" \
    "formal --branch fast --seed 100 --approved ${APPROVED}" "formal --branch memo --seed 42 --approved ${APPROVED}" \
    "formal --branch m1_legacy --seed 300 --approved ${APPROVED}" "formal --seed 100 --branch memo --approved ${APPROVED}" \
    "formal --branch memo --seed 100 --approved ${APPROVED} extra" "phase2 --approved ${APPROVED}"; do
  n=$((n + 1))
  fresh ""
  # shellcheck disable=SC2086
  go ${args}
  result "arguments:${n}:refused_exit_2_nothing_started" \
    test "${RC}" == 2 -a ! -e "${W}/calls.txt" -a ! -e "${W}/launched.txt" -a "$(sessions)" == "${before}"
done

# 2 memo, seed 100: every run passes
fresh ""
go formal --branch memo --seed 100 --approved "${APPROVED}"
result memo:exit_0 test "${RC}" == 0
result memo:eighteen_segments_in_the_fixed_order test "$(launched)" == "$(all18)"
result memo:recompute_m1_geometry_memo_to_both_segments bash -c "grep -qx 'RECOMPUTE=m1_geometry_memo' '${W}/env_C1-3_new.txt' \
  && grep -qx 'RECOMPUTE=m1_geometry_memo' '${W}/env_C1-3_resume.txt'"
result memo:segment_values bash -c "grep -qx 'STOP_AFTER_EPOCH=1' '${W}/env_C2-2_new.txt' && grep -qx 'STOP_AFTER_EPOCH=20' '${W}/env_C2-2_resume.txt' \
  && grep -qx 'SEED=100' '${W}/env_C2-2_resume.txt' && grep -qx 'RUN_ROOT=${MEMO_ROOT}' '${W}/env_C2-2_resume.txt' \
  && grep -qx 'APPROVED_PINS_SHA256=${APPROVED}' '${W}/env_C2-2_new.txt' && grep -qx 'CONFIRM=1' '${W}/env_C2-2_new.txt'"
result memo:launcher_environment_only_j1_and_the_run_values \
  test "$(cut -d= -f1 "${W}/env_C1-4_new.txt" | grep -v -x -e PWD -e SHLVL -e _ -e OLDPWD | sort | tr '\n' ' ')" == \
  "$( { printf '%s\n' PYTHON STAGE5_DIR CONDA_PREFIX PATH PRESET SEED RUN_ROOT MODE STOP_AFTER_EPOCH RECOMPUTE \
        INPUT_CHECK_RECORD APPROVED_PINS_SHA256 CONFIRM
      for v in HOME USER LOGNAME LANG LC_ALL TERM TMPDIR; do [[ -n "${!v+x}" ]] && echo "${v}"; done; } | sort | tr '\n' ' ')"
result memo:gates_rb_and_records_not_the_legacy_ones test "$(calls rb_tree)" == 2 -a "$(calls rb_candidates)" == 2 \
  -a "$(calls rb_acmp_accepted)" == 2 -a "$(calls memo_records)" == 2 -a "$(calls stage5_diff)" == 0 \
  -a "$(calls candidates_pins)" == 0 -a "$(calls acmp_accepted)" == 0 -a "$(calls v1)" == 0 -a "$(calls v2)" == 0 \
  -a "$(calls pins)" == 2 -a "$(calls env)" == 2 -a "$(calls v3_accepted)" == 2 -a "$(calls e4_accepted)" == 2 \
  -a "$(calls e4_record)" == 2 -a "$(calls seed100_accepted)" == 0 -a "$(calls root)" == 1
result memo:rb_tree_on_the_diff_and_status_made_now bash -c "[[ -n '${SESSION_DIR}' && -f '${S}/${SESSION_DIR}/gate_start/rb/rb_tree_diff.txt' \
  && -f '${S}/${SESSION_DIR}/gate_end/rb/rb_tree_status.txt' && ! -s '${S}/${SESSION_DIR}/gate_start/rb/rb_tree_diff.txt' ]] \
  && grep -q -- '--revision ${RB_REV}\$' '${W}/calls.txt'"
result memo:per_run_checks test "$(calls extract1)" == 18 -a "$(calls phase1_run)" == 9 -a "$(calls untouched)" == 9 \
  -a "$(calls extract2)" == 9 -a "$(calls phase2_run)" == 9 -a "$(calls recompute)" == 18 -a "$(calls recompute_ok)" == 18 \
  -a "$(calls budget)" == 9 -a "$(calls gpu)" == 9 -a "$(calls resources)" == 19
result memo:recompute_ok_of_the_branch bash -c "[[ \$(grep -c -- '^recompute_ok .*--branch memo\$' '${W}/calls.txt') == 18 ]]"
result memo:phase2_baseline_this_session bash -c "grep -q -- '^phase2_run .*--preset C2-1 --seed 100 --approved ${APPROVED} --head ${HEAD_T} --limit-seconds 3 --baseline ${SESSION_DIR}/run1_C2-1.json\$' '${W}/calls.txt' \
  && grep -q -- '^untouched --extract ${SESSION_DIR}/before2_C2-1.json --baseline ${SESSION_DIR}/run1_C2-1.json\$' '${W}/calls.txt'"
result memo:budget_first_and_last bash -c "grep -qx -- 'budget --used 0 --remaining-runs 9 --estimate 31500 --budget 388800' '${W}/calls.txt' \
  && grep -q -- '^budget --used [0-9]* --remaining-runs 1 --estimate 31500 --budget 388800\$' '${W}/calls.txt'"
result memo:run_map_of_all_nine bash -c "grep -qx -- 'run_map --branch memo --seed 100 --revision ${HEAD_T} --done ${ORDER}' '${W}/calls.txt'"
result memo:no_private_path_in_shared shared_clean
result memo:launcher_output_private_only bash -c "grep -qF 'leak_video' '${PRIV}/s5_19_formal_memo_logs/$(basename "${SESSION_DIR}")/C0.1.log'"
result memo:session_and_private_logs_read_only bash -c "[[ -n '${SESSION_DIR}' && -z \"\$(find '${S}/${SESSION_DIR}' '${PRIV}/s5_19_formal_memo_logs' -perm -u+w -type f)\" ]]"
result memo:no_unexpected_call test ! -e "${W}/unexpected_python.txt"
result memo:finalization_ok_and_the_run_map_checked bash -c "grep -qx 'finalization: ok (exit 0)' '${W}/out.txt' \
  && grep -qx -- 'run_map_ok --record ${SESSION_DIR}/run_map.json --branch memo --seed 100 --revision ${HEAD_T} --done ${ORDER}' '${W}/calls.txt'"
result memo:absent_root_made_700_after_the_parent_resources bash -c "[[ \$(stat -c %a '${MEMO_ROOT}') == 700 ]] \
  && [[ -f '${S}/${SESSION_DIR}/resources_parent.txt' ]]"

# 3 m1_legacy, seed 100
fresh ""
go formal --branch m1_legacy --seed 100 --approved "${APPROVED}"
result legacy:exit_0_eighteen_segments test "${RC}" == 0 -a "$(launched)" == "$(all18)"
result legacy:no_recompute_to_the_launcher bash -c "! grep -q '^RECOMPUTE=' '${W}/env_C0_new.txt' && ! grep -q '^RECOMPUTE=' '${W}/env_C2-4_resume.txt' \
  && grep -qx 'RUN_ROOT=${LEGACY_ROOT}' '${W}/env_C0_new.txt'"
result legacy:gates_the_seed42_sources_not_rb test "$(calls stage5_diff)" == 2 -a "$(calls candidates_pins)" == 2 \
  -a "$(calls acmp_accepted)" == 2 -a "$(calls v1)" == 2 -a "$(calls v2)" == 2 -a "$(calls rb_tree)" == 0 \
  -a "$(calls rb_acmp_accepted)" == 0 -a "$(calls memo_records)" == 0 \
  -a "$(grep -c -- '^stage5_diff .*--mode e4$' "${W}/calls.txt")" == 2
result legacy:recompute_ok_of_the_branch bash -c "[[ \$(grep -c -- '^recompute_ok .*--branch m1_legacy\$' '${W}/calls.txt') == 18 ]]"
result legacy:private_logs_of_the_branch bash -c "[[ -d '${PRIV}/s5_19_formal_logs/$(basename "${SESSION_DIR}")' ]]"
result legacy:no_private_path_in_shared shared_clean

# 4 seed 200: only after seed 100 of the branch is accepted
fresh "" "seed100_accepted"
go formal --branch memo --seed 200 --approved "${APPROVED}"
result seed200:not_accepted_nothing_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] \
  && grep -q '^STOP: gate start: seed 100 of the memo branch is not accepted' '${W}/out.txt' \
  && grep -q -- '^seed100_accepted --branch memo --sessions-root ../.tmp/s5_19_formal\$' '${W}/calls.txt'"
fresh ""
go formal --branch m1_legacy --seed 200 --approved "${APPROVED}"
result seed200:accepted_runs bash -c "[[ ${RC} == 0 && '$(launched)' == '$(all18)' ]] && grep -q 'SEED=200' '${W}/env_C0_new.txt' \
  && [[ \$(grep -c '^seed100_accepted --branch m1_legacy ' '${W}/calls.txt') == 2 ]]"

# 5 the run root and an existing run directory
fresh "" "root"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result root_refused:nothing_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: the run root holds' '${W}/out.txt'"
fresh ""
mkdir -p "${MEMO_ROOT}/s519_C1-1_seed100"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result run_dir_exists:stops_before_it bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new,C0 resume' && -d '${MEMO_ROOT}/s519_C1-1_seed100' ]] \
  && grep -q '^STOP: C1-1: run_directory_exists' '${W}/out.txt' && grep -qx -- 'run_map --branch memo --seed 100 --revision ${HEAD_T} --done C0' '${W}/calls.txt'"

# 6 segment checks, untouched, recompute, phase 2
fresh "" "phase1_run@1"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result segment1_check:no_segment2 bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new' ]] && grep -q '^STOP: C0: check_of_this_run' '${W}/out.txt'"
fresh "" "recompute_ok@1"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result recompute_not_of_the_branch:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new' ]] && grep -q '^STOP: C0: check_of_this_run' '${W}/out.txt'"
fresh "" "untouched@1"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result untouched:segment2_not_started bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new' ]] && grep -q '^STOP: C0: not_its_segment1_run' '${W}/out.txt'"
fresh "" "phase2_run@2"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result second_phase2_check:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new,C0 resume,C1-1 new,C1-1 resume' ]] \
  && grep -q '^STOP: C1-1: check_of_this_run' '${W}/out.txt' && grep -qx -- 'run_map --branch memo --seed 100 --revision ${HEAD_T} --done C0' '${W}/calls.txt'"
fresh "" "recompute_ok@4"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result recompute_after_segment2:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new,C0 resume,C1-1 new,C1-1 resume' ]]"

# 7 budget, launcher failure, time limit, end gate
fresh "" "budget@3"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result budget_third:held bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new,C0 resume,C1-1 new,C1-1 resume' ]] && grep -q '^STOP: C2-1: budget_projection_exceeded' '${W}/out.txt'"
fresh "fail:C0:new"
go formal --branch m1_legacy --seed 100 --approved "${APPROVED}"
result first_launcher_exit_1:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new' ]] && grep -q '^STOP: C0: exit_1' '${W}/out.txt'"
fresh "hang:C0:resume"
go formal --branch memo --seed 100 --approved "${APPROVED}"
g="$(sed -n 's/^C0.2: process group \([0-9]*\)$/\1/p' "${W}/out.txt" | tail -n 1)"
result time_limit_segment2:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new,C0 resume' ]] && grep -q '^STOP: C0: time_limit' '${W}/out.txt'"
result time_limit_segment2:group_gone bash -c "[[ -n '${g}' && \$(ps -eo pgid= | awk -v g='${g}' '\$1 == g' | wc -l) == 0 ]]"
fresh "" "memo_records@2"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result end_gate:stopped bash -c "[[ ${RC} == 1 && '$(launched)' == '$(all18)' ]] && grep -q '^STOP: gate end: the R_B records' '${W}/out.txt'"
fresh "" "rb_candidates@1"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result start_gate_rb:nothing_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: gate start: Stage5 is not the accepted R_B' '${W}/out.txt'"
echo "dirty" > "${M}/untracked.txt"
fresh ""
go formal --branch m1_legacy --seed 100 --approved "${APPROVED}"
result dirty_tree:nothing_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] && grep -q '^STOP: gate start: not clean' '${W}/out.txt'"
rm -f "${M}/untracked.txt"

# 8 report 357.2: FORMAL-R1 the run root, FORMAL-R2 the finalization
fresh ""
mkdir -p "${MEMO_ROOT}"
touch "${W}/ls_fail.txt"
go formal --branch memo --seed 100 --approved "${APPROVED}"
rm -f "${W}/ls_fail.txt"
result r1:existing_root_not_listed_nothing_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] \
  && grep -q '^STOP: the run root could not be listed; nothing was started' '${W}/out.txt' && ! grep -q '^root ' '${W}/calls.txt'"
result r1:no_private_path_in_shared shared_clean
fresh ""
mkdir -p "${PRIV}" && echo "a file" > "${MEMO_ROOT}"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result r1:root_not_a_directory_nothing_started bash -c "[[ ${RC} == 1 && ! -e '${W}/launched.txt' ]] \
  && grep -q '^STOP: the run root is not a directory; nothing was started' '${W}/out.txt'"
rm -f "${MEMO_ROOT}"
fresh ""
mkdir -p "${MEMO_ROOT}"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result r1:existing_empty_root_listed_and_runs test "${RC}" == 0 -a "$(launched)" == "$(all18)"
for how in run_map run_map_empty run_map_ok; do
  fresh "" "${how}"
  go formal --branch memo --seed 100 --approved "${APPROVED}"
  want="run_map_checked"; [[ "${how}" == "run_map" ]] && want="run_map_written"
  result "r2:${how}_fails_after_every_run_passed:exit_1" bash -c "[[ ${RC} == 1 && '$(launched)' == '$(all18)' ]] \
    && grep -q '^STOP: finalization failed: ${want}; the exit before it was 0;' '${W}/out.txt'"
done
fresh ""
touch "${W}/chmod_fail.txt"
go formal --branch memo --seed 100 --approved "${APPROVED}"
rm -f "${W}/chmod_fail.txt"
result r2:session_not_read_only:exit_1 bash -c "[[ ${RC} == 1 && '$(launched)' == '$(all18)' ]] \
  && grep -q '^STOP: finalization failed: session_read_only; the exit before it was 0;' '${W}/out.txt' \
  && [[ -f '${S}/${SESSION_DIR}/run_map.json' ]]"
fresh "fail:C0:new" "run_map"
go formal --branch memo --seed 100 --approved "${APPROVED}"
result r2:both_failures_recorded_exit_kept bash -c "[[ ${RC} == 1 && '$(launched)' == 'C0 new' ]] \
  && grep -q '^STOP: C0: exit_1' '${W}/out.txt' && grep -q '^STOP: finalization failed: run_map_written; the exit before it was 1;' '${W}/out.txt'"

# 9 the production values
result production:values bash -c "grep -qx 'SEG1_LIMIT_SECONDS=5400    # epoch 1, as seed 42'\"'\"'s phase 1 (report 275.5)' '${RUN}' \
  && grep -qx 'SEG2_LIMIT_SECONDS=37800   # epochs 2..20, as seed 42'\"'\"'s phase 2 (report 284.6)' '${RUN}' \
  && grep -q '^BUDGET_SECONDS=388800 ' '${RUN}' && grep -q '^FIRST_ESTIMATE_SECONDS=31500 ' '${RUN}' \
  && grep -qx 'PRESETS=(C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4)' '${RUN}' && grep -qx 'GRACE_SECONDS=60' '${RUN}' \
  && grep -qx 'PRIVATE_BASE=\"/mnt/data/3d_projects/stage5_private_work\"' '${RUN}'"

left=0
for g in "${PGIDS[@]}"; do left=$((left + $(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l))); done
result cleanup:no_process_of_this_test_left test "${left}" == 0

echo "run_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
