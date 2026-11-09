# shellcheck shell=bash
# ------------------------------------------------------------
# S5-19 S19-7: functions of stage5_s5_19_s19_7_run.sh (report 223 R1/R2), sourced by it and by
# stage5_s5_19_s19_7_lib_test.sh (CPU, dummy processes only). No GPU, no Stage5 code.
#
#   s7_child_env PY DIR   R1: the one environment of the J-1 check and of the V2 launcher: env -i with
#                         PYTHON / STAGE5_DIR / CONDA_PREFIX bound to the checked values and a short allowlist
#                         (S7_ENV). An inherited CONDA_PREFIX that is not the one of PY is refused.
#   s7_inherited          the inherited values of the variables the launcher or torch could read (a record)
#   s7_start OUT CMD...   R2: CMD in its own session and process group (setsid), output to OUT; S7_PID = PGID.
#                         Not 0 only when CMD is still running in another group after 5 s.
#   s7_alive PGID         number of live (not zombie) processes in the group
#   s7_stop PGID GRACE    TERM to the group, KILL after GRACE seconds; prints what is left (0 = none)
#   s7_wait PID LIMIT GRACE
#                         waits for the group leader; on the time limit (S7_TIMED_OUT) or a signal to this
#                         shell (S7_INTERRUPTED, set by the caller's trap) stops the whole group and reaps it.
#                         S7_RC = the exit code, 124 on the time limit, 130 on an interruption.
# ------------------------------------------------------------

S7_ENV=()
S7_PID=""
S7_RC=0
S7_TIMED_OUT=0
S7_INTERRUPTED=0
S7_LEFT=0

s7_child_env() {
  local py="$1" dir="$2" conda name
  conda="$(dirname "$(dirname "${py}")")"
  if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_PREFIX}" != "${conda}" ]]; then
    echo "inherited CONDA_PREFIX=${CONDA_PREFIX} is not the environment of ${py} (${conda})"
    return 1
  fi
  S7_ENV=("PYTHON=${py}" "STAGE5_DIR=${dir}" "CONDA_PREFIX=${conda}")
  for name in PATH HOME USER LOGNAME LANG LC_ALL TERM TMPDIR; do
    if [[ -n "${!name+x}" ]]; then S7_ENV+=("${name}=${!name}"); fi
  done
}

s7_inherited() {
  local name
  for name in PYTHON STAGE5_DIR CONDA_PREFIX CUDA_HOME CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER LD_LIBRARY_PATH \
      LD_PRELOAD PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONNOUSERSITE TORCH_CUDA_ARCH_LIST CUBLAS_WORKSPACE_CONFIG \
      PYTORCH_CUDA_ALLOC_CONF OMP_NUM_THREADS CONFIRM_S5_19_V2 S5_19_V1_SUMMARY S5_19_VERIFY_WORK; do
    if [[ -n "${!name+x}" ]]; then echo "${name}=${!name}"; else echo "${name} (unset)"; fi
  done
}

s7_start() {
  # Right after the fork the child still has this shell's group until setsid runs; a command that has already
  # ended (and was reaped by this shell) has no ps entry any more: that is a start, s7_wait returns its exit code.
  local out="$1" pgid i
  shift
  setsid "$@" > "${out}" 2>&1 < /dev/null &
  S7_PID=$!
  for (( i = 0; i < 50; i++ )); do
    pgid="$(ps -o pgid= -p "${S7_PID}" 2>/dev/null | tr -d ' ')"
    [[ -z "${pgid}" || "${pgid}" == "${S7_PID}" ]] && return 0
    sleep 0.1
  done
  return 1
}

s7_alive() {
  ps -eo pgid=,stat= | awk -v g="$1" '$1 == g && $2 !~ /^Z/ { n++ } END { print n + 0 }'
}

s7_stop() {
  local pgid="$1" grace="$2" i
  [[ -n "${pgid}" ]] || { echo 0; return 0; }
  kill -TERM -- "-${pgid}" 2>/dev/null
  for (( i = 0; i < grace * 5; i++ )); do
    [[ "$(s7_alive "${pgid}")" == "0" ]] && break
    sleep 0.2
  done
  if [[ "$(s7_alive "${pgid}")" != "0" ]]; then
    kill -KILL -- "-${pgid}" 2>/dev/null
    for (( i = 0; i < 50; i++ )); do
      [[ "$(s7_alive "${pgid}")" == "0" ]] && break
      sleep 0.2
    done
  fi
  s7_alive "${pgid}"
}

s7_wait() {
  local pid="$1" limit="$2" grace="$3" wd rc
  S7_TIMED_OUT=0
  S7_LEFT=0
  trap 'S7_TIMED_OUT=1' USR1
  setsid bash -c 'sleep "$1"; kill -USR1 "$2"' s7_watchdog "${limit}" "$$" > /dev/null 2>&1 < /dev/null &
  wd=$!
  while true; do
    wait "${pid}"
    rc=$?
    if ! kill -0 "${pid}" 2>/dev/null; then break; fi     # reaped: rc is its exit code
    if [[ "${S7_TIMED_OUT}" == "1" || "${S7_INTERRUPTED}" == "1" ]]; then
      S7_LEFT="$(s7_stop "${pid}" "${grace}")"
      wait "${pid}" 2>/dev/null
      if [[ "${S7_TIMED_OUT}" == "1" ]]; then rc=124; else rc=130; fi
      break
    fi
  done
  s7_stop "${wd}" 1 > /dev/null
  wait "${wd}" 2>/dev/null
  trap - USR1
  if [[ "$(s7_alive "${pid}")" != "0" ]]; then        # the leader ended, something of its group did not
    S7_LEFT="$(s7_stop "${pid}" "${grace}")"
    echo "s7_wait: processes of group ${pid} outlived the leader; stopped, left ${S7_LEFT}"
  fi
  S7_PID=""
  S7_RC="${rc}"
}
