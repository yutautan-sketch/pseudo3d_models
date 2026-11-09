# shellcheck shell=bash
# ------------------------------------------------------------
# S5-19 S19-8: functions of stage5_s5_19_s19_8_run.sh (report 231/232), sourced by it and by
# stage5_s5_19_s19_8_lib_test.sh (CPU, dummy processes only). No GPU, no Stage5 code, no real data.
# The process functions are those of S19-7 (stage5_s5_19_s19_7_lib.sh, sourced unchanged).
#
#   s8_stage NAME LOG LIMIT GRACE CHECK_FN CMD...
#       CMD in its own session and process group, output to LOG, limit LIMIT s; on the limit or an
#       interruption (S7_INTERRUPTED, set by the caller's trap) the whole group gets TERM, KILL after GRACE s.
#       Then CHECK_FN NAME LOG (also after a failure of CMD, as a record). 0 only when CMD ran to its end,
#       exited 0, no process of its group outlived it (even one s7_wait then stopped) and CHECK_FN returned 0;
#       otherwise S8_WHY says why. What s7_wait prints goes to LOG.wait and to the terminal.
#   s8_after_newest ROOT
#       The launchers name a run by the UTC second (rc.utc_stamp, %Y%m%dT%H%M%SZ) and refuse an existing name, in the
#       shared root and in the private root alike (report 237: P1 took 0.03 s, P2 started in the same second and stopped
#       with parent_failed). Returns 0 once the current UTC second is later than every run id under ROOT (the shared
#       root only; the private area is not listed), 1 if that does not happen within 5 s.
#   s8_in_order STAGE_FN NAME...
#       STAGE_FN NAME for each NAME in order; the first that does not return 0 stops the sequence, and no
#       later NAME is started (report 232.2 J8-1: a failed P1 leaves P2 not run). S8_STARTED lists what was
#       started, S8_STOPPED_AT the NAME that stopped it ("" when every one returned 0).
# ------------------------------------------------------------

S8_LIB_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
# shellcheck source=stage5_s5_19_s19_7_lib.sh
source "${S8_LIB_DIR}/stage5_s5_19_s19_7_lib.sh" || return 1

S8_WHY=""
S8_IN_WAIT=0
S8_STARTED=()
S8_STOPPED_AT=""

s8_stage() {
  local name="$1" log="$2" limit="$3" grace="$4" checkfn="$5" crc=0
  shift 5
  S8_WHY=""
  echo "== stage ${name}: start $(date -u +%Y-%m-%dT%H:%M:%SZ) (limit ${limit} s, then TERM and KILL after ${grace} s)"
  if ! s7_start "${log}" "$@"; then
    kill -TERM "${S7_PID}" 2>/dev/null
    S7_PID=""
    S8_WHY="not_in_its_own_process_group"
    return 1
  fi
  echo "${name}: process group ${S7_PID}"
  S8_IN_WAIT=1
  s7_wait "${S7_PID}" "${limit}" "${grace}" > "${log}.wait"   # a redirection, not a subshell: S7_* stay set here
  S8_IN_WAIT=0
  cat "${log}.wait"
  echo "== stage ${name}: exit=${S7_RC} $(date -u +%Y-%m-%dT%H:%M:%SZ), processes left in its group: ${S7_LEFT}"
  if [[ "${S7_INTERRUPTED}" == "1" ]]; then S8_WHY="interrupted"; return 1; fi
  if [[ "${S7_TIMED_OUT}" == "1" ]]; then S8_WHY="time_limit"; return 1; fi
  "${checkfn}" "${name}" "${log}" || crc=$?
  if [[ "${S7_RC}" != "0" ]]; then S8_WHY="exit_${S7_RC}"; return 1; fi
  if [[ "${crc}" != "0" ]]; then S8_WHY="check_of_this_run"; return 1; fi
  if [[ "${S7_LEFT}" != "0" ]]; then S8_WHY="processes_left"; return 1; fi
  # s7_wait stops what outlived the launcher and reports it; for these stages that alone is not a pass
  if grep -q 'outlived the leader' "${log}.wait"; then S8_WHY="processes_outlived_the_launcher"; return 1; fi
  return 0
}

s8_after_newest() {
  local root="$1" newest="" now i
  if [[ -d "${root}" ]]; then
    newest="$(find "${root}" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | grep -E '^[0-9]{8}T[0-9]{6}Z$' | sort | tail -n 1)"
  fi
  for (( i = 0; i < 50; i++ )); do
    now="$(date -u +%Y%m%dT%H%M%SZ)"
    if [[ -z "${newest}" || "${now}" > "${newest}" ]]; then return 0; fi
    sleep 0.1
  done
  return 1
}

s8_in_order() {
  local fn="$1" name
  shift
  S8_STARTED=()
  S8_STOPPED_AT=""
  for name in "$@"; do
    S8_STARTED+=("${name}")
    if ! "${fn}" "${name}"; then
      S8_STOPPED_AT="${name}"
      return 1
    fi
  done
  return 0
}
