# S5-18 stage 5 (geometry side diagnosis, CPU) commands -- approved in report 15.7. Git-ignored file; paste as-is.

## 5-0. Commit the report (v47), confirm clean, and clear the leftover shell variables
```bash
cd /mnt/data/3d_projects/models
git status --porcelain | wc -l          # 0 after the commit
unset H5_PATTERN INPUT_DIR TRAIN_LIST   # left in the shell used for stage 4 (report 15.9.1)
cd Stage5 && source checks/real_h5/s5_18_launch_env.sh && s5_18_refuse_controlled_env && echo "no controlled variable"
pgrep -af "train_stage5|run_stage5_s5_18|evaluate_stage5" || echo "no process"
```

## 5-1. Dry run of the targets (prints the geometry commands; nothing runs)
```bash
cd /mnt/data/3d_projects/models/Stage5
for spec in a:fixed:5 a:fixed:10 a:fixed:20 a:aux_best:11 b:fixed:5 b:fixed:10 b:fixed:20 b:aux_best:10; do
  IFS=: read -r arm role epoch <<< "${spec}"
  out=$(ARM=${arm} EX_DATE=261005 ROLE=${role} EPOCH=${epoch} MODE=dry_run bash checks/real_h5/run_stage5_s5_18_evaluate.sh 2>&1); s=$?
  echo "${spec} exit=${s} $(grep -cE 'Dry run: nothing was started|nothing to run' <<< "${out}") $(grep -oE 'label [a-z0-9_]+' <<< "${out}" | head -1)"
done
```
Expected: as in stage 4 (b:aux_best:10 -> "nothing to run": b_e10's diagnosis is reused).

## 5-2. Geometry diagnosis of the seven targets (CPU; stops at the first non-zero exit)
```bash
cd /mnt/data/3d_projects/models/Stage5
bash <<'SH'
set -u
set -o noclobber
LOGROOT=/mnt/data/3d_projects/stage5_private_work/s5_18_logs
SHARED=/mnt/data/3d_projects/stage5_private_work/s5_18_geometry/shared
for spec in a:fixed:5:a_e05 a:fixed:10:a_e10 a:fixed:20:a_e20 a:aux_best:11:a_e11_best b:fixed:5:b_e05 b:fixed:10:b_e10 b:fixed:20:b_e20; do
  IFS=: read -r arm role epoch label <<< "${spec}"
  if [[ -e "${SHARED}/${label}.json" ]]; then echo "STOP: ${label} shared record exists; not overwriting" >&2; exit 1; fi
  log="${LOGROOT}/geometry_${label}_$(date +%Y%m%dT%H%M%S)"
  mkdir "${log}" || { echo "log directory exists; stopping" >&2; exit 1; }
  date --iso-8601=seconds > "${log}/start"
  status=0
  ARM=${arm} EX_DATE=261005 ROLE=${role} EPOCH=${epoch} MODE=geometry CONFIRM=1 \
    bash checks/real_h5/run_stage5_s5_18_evaluate.sh > "${log}/launcher.log" 2>&1 || status=$?
  echo "${status}" > "${log}/exit"
  date --iso-8601=seconds > "${log}/end"
  s=$(date -d "$(cat "${log}/start")" +%s); e=$(date -d "$(cat "${log}/end")" +%s)
  echo "${label} exit=${status} seconds=$((e - s)) shared_json=$([[ -f "${SHARED}/${label}.json" ]] && echo yes || echo no)"
  if [[ ${status} -ne 0 ]]; then
    echo "STOP at ${label}: $(grep -oE '^STOP \([A-Za-z]+\)' "${log}/launcher.log" | tail -1)" >&2; exit 1
  fi
done
SH
```
Expected: seven lines with exit=0 and shared_json=yes. On a STOP, share only the STOP line (class name).

## 5-3. Shared JSONs (privacy-checked by the producer; aggregates only)
```bash
cd /mnt/data/3d_projects/stage5_private_work/s5_18_geometry/shared
for label in a_e05 a_e10 a_e20 a_e11_best b_e05 b_e10 b_e20; do echo "== ${label}"; cat "${label}.json"; done
```
Paste the output into .tmp/log.txt; the files hold aggregates only (checked by the producer before writing).
