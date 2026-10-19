# S5-18 stage 6 (comparison and adoption decision, CPU, once) -- approved by the management chat (relayed).
# Git-ignored file; paste as-is.

## 6-0. Before running (read-only)
```bash
cd /mnt/data/3d_projects/models
git status --porcelain | wc -l          # 0
git rev-parse HEAD                      # 87575bb...
cd Stage5 && source checks/real_h5/s5_18_launch_env.sh && s5_18_refuse_controlled_env && echo "no controlled variable"
pgrep -af "train_stage5|run_stage5_s5_18|evaluate_stage5|compare_stage5" || echo "no process"
ls /mnt/data/3d_projects/stage5_private_work/s5_18_geometry/ | grep -c comparison_EX261005   # 0
```

## 6-1. Comparison (once)
```bash
cd /mnt/data/3d_projects/models/Stage5
bash <<'SH'
set -u
set -o noclobber
source checks/real_h5/s5_18_launch_env.sh
s5_18_refuse_controlled_env || exit 1
s5_18_build_child_env
PRIVATE_ROOT=/mnt/data/3d_projects/stage5_private_work/s5_18_geometry
SPLIT_DIR=/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime
SANITY=/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt
NA=pointnext_s_EX261005_s5_18_a_ce_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad
NB=pointnext_s_EX261005_s5_18_b_cedice_l1_e1_d0_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad
PRIV="${PRIVATE_ROOT}/comparison_EX261005"
SHARED="${PRIVATE_ROOT}/shared/comparison_EX261005.json"
for p in "${PRIV}" "${SHARED}"; do [[ ! -e "${p}" ]] || { echo "exists; not overwriting: $(basename "${p}")" >&2; exit 1; }; done
LOG="/mnt/data/3d_projects/stage5_private_work/s5_18_logs/compare_EX261005_$(date +%Y%m%dT%H%M%S)"
mkdir "${LOG}" || exit 1
date --iso-8601=seconds > "${LOG}/start"
status=0
env -i "${S5_18_CHILD_ENV[@]}" /home/kodaira/anaconda3/envs/dualtrack311/bin/python compare_stage5_s5_18_arms.py \
  --split_manifest s5_16_bprime \
  --train_core_list "${SPLIT_DIR}/train_core_144.txt" --validation_list "${SPLIT_DIR}/validation_18.txt" \
  --train_sanity_list "${SANITY}" \
  --run_a "/mnt/data/3d_projects/stage5_runs/261005/${NA}" --run_b "/mnt/data/3d_projects/stage5_runs/261005/${NB}" \
  --evaluation_root_a "/mnt/data/3d_projects/stage5_evaluations/261005/${NA}" \
  --evaluation_root_b "/mnt/data/3d_projects/stage5_evaluations/261005/${NB}" \
  --geometry_private_a "${PRIVATE_ROOT}/${NA}" --geometry_private_b "${PRIVATE_ROOT}/${NB}" \
  --private_out_dir "${PRIV}" --shared_json "${SHARED}" > "${LOG}/stdout.log" 2>&1 || status=$?
echo "${status}" > "${LOG}/exit"
date --iso-8601=seconds > "${LOG}/end"
s=$(date -d "$(cat "${LOG}/start")" +%s); e=$(date -d "$(cat "${LOG}/end")" +%s)
echo "compare exit=${status} seconds=$((e - s)) log=$(basename "${LOG}")"
grep -E '^comparison complete' "${LOG}/stdout.log" || true
grep -oE '^STOP \([A-Za-z ]+\)' "${LOG}/stdout.log" || true
SH
```
Expected: `compare exit=0` and one line `comparison complete: decision ... (S5-19 base loss ...)`.
On exit 2 (STOP) or 3 (unexpected): share only those lines; do not re-run.

## 6-2. Hand over the shared JSON (privacy-checked aggregates) to the workspace (git-ignored)
```bash
cp -n /mnt/data/3d_projects/stage5_private_work/s5_18_geometry/shared/comparison_EX261005.json \
      /mnt/data/3d_projects/models/.tmp/s5_18_comparison_EX261005.json
stat -c '%s %n' /mnt/data/3d_projects/models/.tmp/s5_18_comparison_EX261005.json
cd /mnt/data/3d_projects/models && git status --porcelain | wc -l   # 0
```
Do not print the JSON in the terminal (it is long); I read it from .tmp/.
