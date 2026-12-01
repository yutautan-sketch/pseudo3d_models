#!/usr/bin/env bash
# ------------------------------------------------------------
# S5-19 S19-11 (report 363): synthetic checks of stage5_s5_19_s19_11_run.sh itself. CPU, no real data, no GPU, no
# Stage5 code beyond the stdlib-only comparison rules: everything lives in a temporary directory.
#
# The script under test is a COPY in which exactly four named lines differ (the Stage5 directory, the python, the
# private base, the step limit 3 s). The fake interpreter runs the REAL helper (stage5_s5_19_s19_11.py, with python3)
# and answers rb_check, the geometry diagnosis, the comparison and the window report as the case says; the R_B
# library is the real one. The run correspondence is the REAL accepted one: copies of the shared run maps of seeds
# 100 / 200 and of the accepted phase-2 extracts of seed 42 (shared records; run from Stage5/ on the machine).
#
#   cd Stage5 && bash ../docs/stage5/s5-19/stage5_s5_19_s19_11_run_test.sh; echo "exit=$?"
# ------------------------------------------------------------
set -uo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
RUN="${HERE}/stage5_s5_19_s19_11_run.sh"
REAL_TMP="$(cd "${HERE}/../../../.tmp" 2>/dev/null && pwd)"
T="$(mktemp -d)" || exit 1
W="${T}/w"
M="${T}/models"
S="${M}/Stage5"
D="${M}/docs/stage5/s5-19"
PRIV="${T}/PRIVATEMARK"
PASSED=0
FAILED=0
PGIDS=()
ORDER="C0 C1-1 C2-1 C1-2 C2-2 C1-3 C2-3 C1-4 C2-4"
RB_REV="$(sed -n 's/^RB_REVISION="\([0-9a-f]*\)".*/\1/p' "${HERE}/stage5_s5_19_rb_lib.sh")"
PY3="$(command -v python3)"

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

if [[ -z "${REAL_TMP}" || ! -f "${REAL_TMP}/s5_19_formal/20261126T155841Z_memo_seed100/run_map.json" ]]; then
  echo "FAIL world: run from Stage5/ on the machine (the accepted shared records are needed)"; echo "run_test: 0 passed, 1 failed"; exit 1
fi

# ---- the world ------------------------------------------------------------------------------------------------
mkdir -p "${W}" "${T}/bin" "${PRIV}" "${S}/stage5/s519" "${S}/checks/real_h5" "${D}" || exit 1
for s in 20261126T155841Z_memo_seed100 20261129T092217Z_memo_seed200; do
  mkdir -p "${M}/.tmp/s5_19_formal/${s}" && cp "${REAL_TMP}/s5_19_formal/${s}/run_map.json" "${M}/.tmp/s5_19_formal/${s}/"
done
P2="${M}/.tmp/s5_19_s19_9/20261110T224836Z_phase2"
mkdir -p "${P2}" && for p in ${ORDER}; do cp "${REAL_TMP}/s5_19_s19_9/20261110T224836Z_phase2/run_${p}.json" "${P2}/"; done
chmod -R u+w "${M}/.tmp"   # the copies of read-only records
cp "${HERE}/../../../Stage5/stage5/s519/comparison.py" "${S}/stage5/s519/comparison.py" || exit 1
for f in evaluate_stage5_geometry.py compare_stage5_s5_19_runs.py checks/real_h5/summarize_stage5_s5_19_window_disagreement.py; do
  echo "synthetic" > "${S}/${f}"
done
for f in stage5_s5_19_s19_8_lib.sh stage5_s5_19_s19_7_lib.sh stage5_s5_19_rb_lib.sh stage5_s5_19_s19_11.py; do
  cp "${HERE}/${f}" "${D}/${f}" || exit 1
done
make_runs() {  # the 54 + 27 run directories under the private base; aux best off a fixed epoch for 5 runs
  chmod -R u+w "${PRIV}" 2>/dev/null; rm -rf "${PRIV:?}"/*
  local p s root e aux k=0
  for s in 42 100 200; do
    for p in ${ORDER}; do
      root="s5_19_formal_memo"; [[ "${s}" == 42 ]] && root="s5_19_formal"
      local r="${PRIV}/${root}/s519_${p}_seed${s}"
      mkdir -p "${r}/manifests"
      for e in $(seq 1 20); do printf '{"checkpoint": {"sha256": "%064x"}}\n' "${e}" > "${r}/manifests/epoch_$(printf %04d "${e}")_complete.json"; done
      k=$((k + 1)); aux=20; (( k % 6 == 0 )) && aux=13
      if [[ "${aux}" == 20 ]]; then
        printf '{"status": "selected", "epoch": 20, "ap": 0.5, "alias_of_fixed_epoch": true, "evaluation_label": "%s_s%03d_e20"}\n' "${p}" "${s}" > "${r}/aux_best.json"
      else
        printf '{"status": "selected", "epoch": 13, "ap": 0.5, "alias_of_fixed_epoch": false, "evaluation_label": "%s_s%03d_e13_best"}\n' "${p}" "${s}" > "${r}/aux_best.json"
      fi
    done
  done
}
"${PY3}" - "${W}/comparison.json" <<'EOF'
import json, sys
presets = ["C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4"]
r = {p: {str(s): {"complete": True, "epochs": {str(e): {"ap": 0.3 + 0.01 * e} for e in range(1, 21)},
                  "aux_best": {"epoch": 20, "ap": 0.5, "alias_of_fixed_epoch": True}} for s in (42, 100, 200)} for p in presets}
json.dump({"results": r}, open(sys.argv[1], "w"))
EOF

cat > "${T}/bin/python" <<EOF
#!/usr/bin/env bash
# fake interpreter: the real helper, and the cases of rb_check / geometry / comparison / window report
if [[ "\$1" == "-I" ]]; then shift; fi
script="\$(basename "\$1")"
v() { local k="\$1"; shift; while (( \$# )); do [[ "\$1" == "\$k" ]] && { echo "\$2"; return; }; shift; done; }
fails() { grep -qx -e "\$1" -e "\$1@\$2" "${W}/fail.txt" 2>/dev/null; }
count() { echo "\$1" >> "${W}/calls_\$1.txt"; wc -l < "${W}/calls_\$1.txt"; }
case "\${script}" in
  stage5_s5_19_s19_11.py) exec "${PY3}" -I "\$@" ;;
  stage5_s5_19_rb_check.py) n=\$(count "rb_\$2"); echo "rb \$2" >> "${W}/calls.txt"
    if fails "rb_\$2" "\${n}"; then echo '{"ok": false}'; exit 1; fi; echo '{"ok": true}'; exit 0 ;;
  evaluate_stage5_geometry.py) n=\$(count geometry); label="\$(v --checkpoint_label "\$@")"
    echo "geometry \${label} \$(v --expected_epoch "\$@") \$(v --expected_checkpoint_sha256 "\$@")" >> "${W}/calls.txt"
    echo "diagnose error at ${PRIV}" >&2
    if fails geometry "\${n}"; then exit 2; fi
    if fails hang "\${n}"; then sleep 6061; fi
    echo '{"fake": "geometry"}' > "\$(v --shared_json "\$@")"; exit 0 ;;
  compare_stage5_s5_19_runs.py) echo "compare \$*" >> "${W}/calls.txt"; out="\$(v --private_out_dir "\$@")"
    if fails compare 1; then echo "STOP at ${PRIV}" >&2; exit 2; fi
    cp "${W}/comparison.json" "\${out}/s5_19_comparison_DO_NOT_SHARE.json"; echo '{}' > "\${out}/s5_19_verified_runs_DO_NOT_SHARE.json"
    echo '{"fake": "comparison"}' > "\$(v --shared_json "\$@")"; echo "comparison: final c0_kept"
    fails compare_nosha 1 || echo "verified_runs_sha256 \$(printf 'f%.0s' {1..64})"; exit 0 ;;
  summarize_stage5_s5_19_window_disagreement.py) echo "window \$*" >> "${W}/calls.txt"
    mkdir "\$(v --shared_dir "\$@")" && echo '{"fake": "window"}' > "\$(v --shared_dir "\$@")/summary.json"
    if fails window 1; then exit 4; fi; exit 0 ;;
  *) echo "\${script} \$*" >> "${W}/unexpected.txt"; exit 3 ;;
esac
EOF
REAL_LN="$(command -v ln)"
REAL_MKDIR="$(command -v mkdir)"
cat > "${T}/bin/ln" <<EOF
#!/usr/bin/env bash
# fake ln: fails with an OS-like message naming the private path when the case says so (report 365.2 AGG-R1)
if [[ -e "${W}/ln_fail.txt" ]]; then echo "ln: failed to create symbolic link '\${@: -1}': Permission denied" >&2; exit 1; fi
exec "${REAL_LN}" "\$@"
EOF
cat > "${T}/bin/mkdir" <<EOF
#!/usr/bin/env bash
# fake mkdir: fails on the private subdirectories when the case says so, naming the path
if [[ -e "${W}/mkdir_fail.txt" && "\$*" == *PRIVATEMARK*/targets* ]]; then echo "mkdir: cannot create directory '\${@: -1}': No space left" >&2; exit 1; fi
exec "${REAL_MKDIR}" "\$@"
EOF
chmod +x "${T}/bin/python" "${T}/bin/ln" "${T}/bin/mkdir"
(cd "${M}" && printf '.tmp/\ndocs/\n__pycache__/\n' > .gitignore && git init -q && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm r && git tag "${RB_REV}") || exit 1

ORIG=('STAGE5_DIR_FIXED="/mnt/data/3d_projects/models/Stage5"' 'P="/home/kodaira/anaconda3/envs/dualtrack311/bin/python"'
      'PRIVATE_BASE="/mnt/data/3d_projects/stage5_private_work"'
      'STEP_LIMIT_SECONDS=7200    # one diagnosis, the comparison, the window report or the tables')
NEW=("STAGE5_DIR_FIXED=\"${S}\"" "P=\"${T}/bin/python\"" "PRIVATE_BASE=\"${PRIV}\"" 'STEP_LIMIT_SECONDS=3')
COPY="${D}/stage5_s5_19_s19_11_run.sh"
for i in 0 1 2 3; do result "copy:line_present_once:${ORIG[$i]%%=*}" test "$(grep -cxF -- "${ORIG[$i]}" "${RUN}")" == 1; done
awk -v o0="${ORIG[0]}" -v o1="${ORIG[1]}" -v o2="${ORIG[2]}" -v o3="${ORIG[3]}" -v n0="${NEW[0]}" -v n1="${NEW[1]}" \
    -v n2="${NEW[2]}" -v n3="${NEW[3]}" '{ if ($0 == o0) print n0; else if ($0 == o1) print n1; else if ($0 == o2) print n2;
    else if ($0 == o3) print n3; else print }' "${RUN}" > "${COPY}"
result copy:exactly_four_lines_differ test "$(diff "${RUN}" "${COPY}" | grep -c '^>')" == 4

fresh() { make_runs; rm -f "${W}"/calls*.txt "${W}/unexpected.txt"; printf '%s\n' "$@" > "${W}/fail.txt"; }
next_second() {
  local newest now i
  newest="$(find "${M}/.tmp/s5_19_s19_11" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | sort | tail -n 1)"
  for (( i = 0; i < 50; i++ )); do now="$(date -u +%Y%m%dT%H%M%SZ)"; [[ -z "${newest}" || "${now}" > "${newest}" ]] && return 0; sleep 0.1; done
  return 1
}
go() {
  next_second || exit 1
  (cd "${S}" && env -u CONDA_PREFIX PATH="${T}/bin:${PATH}" bash "${COPY}" "$@" > "${W}/out.txt" 2>&1)
  RC=$?
  local g
  for g in $(grep -rhs 'process group' "${PRIV}"/s5_19_s19_11/*/logs/stage_*.txt | sed -n 's/.*: process group \([0-9]*\)$/\1/p'); do PGIDS+=("${g}"); done
  SESSION_DIR="$(sed -n 's#^== S5-19 S19-11 session \(.*\)$#\1#p' "${W}/out.txt")"
  PRIVD="$(ls -d "${PRIV}"/s5_19_s19_11/*/ 2>/dev/null | tail -n 1)"; PRIVD="${PRIVD%/}"
}
calls() { local n; n="$(grep -c "^$1 " "${W}/calls.txt" 2>/dev/null)"; echo "${n:-0}"; }
export W; export -f calls
shared_clean() { ! grep -qF PRIVATEMARK "${W}/out.txt" && { [[ -z "${SESSION_DIR}" ]] || ! grep -rqF PRIVATEMARK "${S}/${SESSION_DIR}"; }; }

# 1 arguments
for args in "" "s19_11 extra" "run"; do
  fresh; go ${args}
  result "arguments:'${args}':refused_exit_2" test "${RC}" == 2 -a ! -e "${W}/calls.txt"
done

# 2 every step passes
fresh
go s19_11
result pass:exit_0 test "${RC}" == 0
result pass:27_links_from_the_correspondence bash -c "[[ \$(ls '${PRIVD}/runs' | wc -l) == 27 && -L '${PRIVD}/runs/s519_C0_seed42' \
  && \$(readlink '${PRIVD}/runs/s519_C2-4_seed200') == '${PRIV}/s5_19_formal_memo/s519_C2-4_seed200' \
  && \$(readlink '${PRIVD}/runs/s519_C1-1_seed42') == '${PRIV}/s5_19_formal/s519_C1-1_seed42' ]]"
result pass:81_fixed_and_4_aux_best_diagnoses test "$(calls geometry)" == 85
result pass:aux_best_label_epoch_and_checkpoint bash -c "grep -qx \"geometry C1-3_s042_e13_best 13 \$(printf '%064x' 13)\" '${W}/calls.txt' \
  && grep -qx \"geometry C0_s100_e05 5 \$(printf '%064x' 5)\" '${W}/calls.txt'"
result pass:comparison_once_on_the_view test "$(calls compare)" == 1
result pass:window_gets_the_printed_hash bash -c "grep -q -- '--verified_runs_sha256 $(printf 'f%.0s' {1..64}) ' '${W}/calls.txt'"
result pass:tables_27_rows bash -c "[[ -f '${S}/${SESSION_DIR}/tables.json' ]] && grep -q '\"schema\": \"stage5_s5_19_s19_11_tables_v1\"' '${S}/${SESSION_DIR}/tables.json' \
  && [[ \$('${PY3}' -c 'import json,sys; print(len(json.load(open(sys.argv[1]))[\"rows\"]))' '${S}/${SESSION_DIR}/tables.json') == 27 ]]"
result pass:shared_outputs bash -c "[[ \$(ls '${S}/${SESSION_DIR}/geometry' | wc -l) == 85 && -f '${S}/${SESSION_DIR}/comparison.json' \
  && -f '${S}/${SESSION_DIR}/window_disagreement/summary.json' && \$(wc -l < '${S}/${SESSION_DIR}/view_plan.tsv') == 27 ]] \
  && grep -qx 'comparison: final c0_kept' '${S}/${SESSION_DIR}/comparison_stdout.txt'"
result pass:both_rb_gates test "$(calls rb)" == 6
result pass:no_private_path_in_shared shared_clean
result pass:session_read_only_and_finalized bash -c "[[ -z \"\$(find '${S}/${SESSION_DIR}' -perm -u+w -type f)\" ]] && grep -qx 'finalization: ok (exit 0)' '${W}/out.txt'"
result pass:no_unexpected_call test ! -e "${W}/unexpected.txt"

# 3 stops
fresh geometry@3
go s19_11
result geometry_third_fails:no_comparison bash -c "[[ ${RC} == 1 && \$(grep -c '^geometry ' '${W}/calls.txt') == 3 && \$(grep -c '^compare ' '${W}/calls.txt') == 0 ]] \
  && grep -q '^STOP: geometry C0_s042_e20 (fixed): see the private log' '${W}/out.txt'"
result geometry_fails:no_private_path_in_shared shared_clean
fresh compare
go s19_11
result comparison_fails:no_window bash -c "[[ ${RC} == 1 && \$(grep -c '^window ' '${W}/calls.txt') == 0 ]] && grep -q '^STOP: comparison' '${W}/out.txt'"
fresh compare_nosha
go s19_11
result comparison_without_hash:no_window bash -c "[[ ${RC} == 1 && \$(grep -c '^window ' '${W}/calls.txt') == 0 ]] && grep -q 'no verified_runs_sha256' '${W}/out.txt'"
fresh window
go s19_11
result window_exit_4:stopped_no_tables bash -c "[[ ${RC} == 1 && ! -e '${S}/${SESSION_DIR}/tables.json' ]] && grep -q '^STOP: window disagreement' '${W}/out.txt'"
fresh
rm -rf "${PRIV}/s5_19_formal_memo/s519_C1-3_seed200"
go s19_11
result run_of_the_correspondence_missing:nothing_diagnosed bash -c "[[ ${RC} == 1 && \$(calls geometry) == 0 ]] \
  && grep -q '^STOP: a run of the correspondence is not there: s519_C1-3_seed200' '${W}/out.txt'"
fresh
echo '{"status": "stopped", "logical_run_id": "s519_C2-2_seed42"}' > "${P2}/run_C2-2.json"
go s19_11
result correspondence_refused:nothing_linked bash -c "[[ ${RC} == 1 && \$(calls geometry) == 0 ]] && grep -q '^STOP: the run correspondence (view_plan)' '${W}/out.txt'"
cp "${REAL_TMP}/s5_19_s19_9/20261110T224836Z_phase2/run_C2-2.json" "${P2}/" && chmod u+w "${P2}/run_C2-2.json"
fresh rb_rb_candidates@1
go s19_11
result rb_gate:nothing_started bash -c "[[ ${RC} == 1 && \$(calls geometry) == 0 ]] && grep -q '^STOP: gate start: Stage5 is not the accepted R_B' '${W}/out.txt'"
echo dirty > "${M}/untracked.txt"
fresh
go s19_11
result dirty:nothing_started bash -c "[[ ${RC} == 1 && \$(calls geometry) == 0 ]] && grep -q '^STOP: gate start: not clean' '${W}/out.txt'"
rm -f "${M}/untracked.txt"
fresh hang@1
go s19_11
result step_time_limit:stopped bash -c "[[ ${RC} == 1 && \$(calls compare) == 0 ]] && grep -q '(time_limit)' '${W}/out.txt'"
left=0
for g in "${PGIDS[@]}"; do left=$((left + $(ps -eo pgid= | awk -v g="${g}" '$1 == g' | wc -l))); done
result step_time_limit:no_group_left test "${left}" == 0

# 4 report 365.2 AGG-R1: private OS errors never reach the shared output
fresh
touch "${W}/mkdir_fail.txt"
go s19_11
rm -f "${W}/mkdir_fail.txt"
result r1:private_subdirectory_fails:stopped_nothing_run bash -c "[[ ${RC} == 1 && ! -e '${W}/calls.txt' ]] \
  && grep -q '^STOP: cannot create the private subdirectories' '${W}/out.txt'"
result r1:private_subdirectory_fails:no_private_path_shared shared_clean
result r1:private_subdirectory_fails:kept_privately bash -c "grep -q 'No space left' '${PRIVD}/outer_stderr_DO_NOT_SHARE.txt'"
fresh
touch "${W}/ln_fail.txt"
go s19_11
rm -f "${W}/ln_fail.txt"
result r1:link_fails:stopped_no_diagnosis bash -c "[[ ${RC} == 1 && \$(calls geometry) == 0 ]] && grep -q '^STOP: cannot link s519_C0_seed42' '${W}/out.txt'"
result r1:link_fails:no_private_path_shared shared_clean
result r1:link_fails:kept_privately bash -c "grep -q 'failed to create symbolic link' '${PRIVD}/outer_stderr_DO_NOT_SHARE.txt'"
fresh
go s19_11
result r1:normal_run_private_error_file_read_only bash -c "[[ ${RC} == 0 && -f '${PRIVD}/outer_stderr_DO_NOT_SHARE.txt' && ! -w '${PRIVD}/outer_stderr_DO_NOT_SHARE.txt' ]]"

# 5 the production values
result production:values bash -c "grep -qx 'INTERMEDIATE_ROOT=\"/mnt/data/3d_projects/pseudo3d_dataset/pseudo3d_outputs/260711\"   # as S5-18 (report 363: inherited)' '${RUN}' \
  && grep -qx 'INTERMEDIATE_SUFFIX=\"_ts448_oym96_corr.h5\"' '${RUN}' && grep -q '^COORDINATE_MODE=\"pixel\" ' '${RUN}' \
  && grep -qx 'SPLIT_MANIFEST_PIN=\"s5_16_bprime\"' '${RUN}' && grep -qx 'GRACE_SECONDS=60' '${RUN}'"

echo "run_test: ${PASSED} passed, ${FAILED} failed"
[[ "${FAILED}" == "0" ]]
