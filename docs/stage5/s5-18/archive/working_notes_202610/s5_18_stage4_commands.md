# S5-18 stage 4 (official evaluation + T-plan agreement) commands -- approved in report 15.7.
# Git-ignored file; paste as-is. Report each step before the next one.

## 4-0. Commit the report (v46, parity recorded) and confirm clean
```bash
cd /mnt/data/3d_projects/models
git status --porcelain | wc -l          # 0 after the commit
git rev-parse HEAD
pgrep -af "train_stage5|run_stage5_s5_18|evaluate_stage5" || echo "no process"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```
Run the steps below in a new session on the train_03 server (e.g. `tmux -L train_03 new-session -s s5_18_eval`).

## 4-1. Import check in the evaluation launcher's exact child environment (no data, no GPU compute)
```bash
cd /mnt/data/3d_projects/models/Stage5
source checks/real_h5/s5_18_launch_env.sh
s5_18_refuse_controlled_env && s5_18_build_child_env
env -i "${S5_18_CHILD_ENV[@]}" /home/kodaira/anaconda3/envs/dualtrack311/bin/python - <<'PY'
import sys
sys.path.insert(0, "/mnt/data/3d_projects/models/Stage5")
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable
_ensure_openpoints_importable()
from openpoints.cpp.pointnet2_batch import pointnet2_cuda
from openpoints.models import build_model_from_cfg
print("openpoints CUDA extension and model builder imported")
PY
echo "import exit=$?"
```
Expected: `cuda_available True`, the `imported` line, `import exit=0`. On an ImportError (e.g. a missing
shared library), stop: the evaluation launcher would fail the same way (it starts evaluate_stage5.py with env -i,
without the LD_LIBRARY_PATH / CUDA_HOME that evaluate_stage5.sh sets); report the exception class and the
library name only.

## 4-2. Dry runs of every target (reads run_provenance.json only; nothing is evaluated)
```bash
cd /mnt/data/3d_projects/models/Stage5
for spec in a:fixed:5 a:fixed:10 a:fixed:20 a:aux_best:11 b:fixed:5 b:fixed:10 b:fixed:20 b:aux_best:10; do
  IFS=: read -r arm role epoch <<< "${spec}"
  out=$(ARM=${arm} EX_DATE=261005 ROLE=${role} EPOCH=${epoch} MODE=dry_run bash checks/real_h5/run_stage5_s5_18_evaluate.sh 2>&1); s=$?
  echo "${spec} exit=${s} $(grep -cE 'Dry run: nothing was started|nothing to run' <<< "${out}") $(grep -oE 'label [a-z0-9_]+' <<< "${out}" | head -1)"
done
```
Expected: exit=0 and 1 for all eight; labels a_e05 a_e10 a_e20 a_e11_best b_e05 b_e10 b_e20; for b:aux_best:10 no
label (the "nothing to run" reuse of b_e10).

## 4-3. First evaluation (A epoch 5) with time and capacity measurement
```bash
cd /mnt/data/3d_projects/models/Stage5
bash <<'SH'
set -u
set -o noclobber
LOGROOT=/mnt/data/3d_projects/stage5_private_work/s5_18_logs
EVALROOT=/mnt/data/3d_projects/stage5_evaluations/261005
arm=a; role=fixed; epoch=5; label=a_e05
tag=$([[ ${arm} == a ]] && echo ce || echo cedice_l1_e1_d0)
evaldir="${EVALROOT}/pointnext_s_EX261005_s5_18_${arm}_${tag}_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad/${label}"
log="${LOGROOT}/eval_${label}_$(date +%Y%m%dT%H%M%S)"
mkdir "${log}" || { echo "log directory exists; not starting" >&2; exit 1; }
df -B1 --output=avail /mnt/data/3d_projects | tail -1 > "${log}/free_before"
date --iso-8601=seconds > "${log}/start"
status=0
ARM=${arm} EX_DATE=261005 ROLE=${role} EPOCH=${epoch} MODE=evaluate CONFIRM=1 \
  bash checks/real_h5/run_stage5_s5_18_evaluate.sh > "${log}/launcher.log" 2>&1 || status=$?
echo "${status}" > "${log}/exit"
date --iso-8601=seconds > "${log}/end"
df -B1 --output=avail /mnt/data/3d_projects | tail -1 > "${log}/free_after"
s=$(date -d "$(cat "${log}/start")" +%s); e=$(date -d "$(cat "${log}/end")" +%s)
du_disk=$( [[ -d "${evaldir}" ]] && du -s -B1 "${evaldir}" | cut -f1 || echo none )
du_app=$( [[ -d "${evaldir}" ]] && du -s -b "${evaldir}" | cut -f1 || echo none )
npz=$( [[ -d "${evaldir}" ]] && find "${evaldir}" -name '*.npz' | wc -l || echo none )
echo "${label} exit=${status} seconds=$((e - s)) disk_bytes=${du_disk} apparent_bytes=${du_app} npz=${npz}" \
     "free_before=$(cat "${log}/free_before") free_after=$(cat "${log}/free_after") log=$(basename "${log}")"
SH
```
Expected: exit=0, npz=21 (validation 18 + sanity 3). Share the one summary line. On a non-zero exit, stop and
share only `exit` and `grep -oE '^[A-Za-z_.]*(Error|Exception)\b' <log>/launcher.log | tail -1`.

## 4-4. The remaining evaluations (only after 4-3 is accepted); stops at the first non-zero exit
Same block as 4-3, looped. Order: a_e10, a_e20, a_e11_best, b_e05, b_e10, b_e20 (b's aux best reuses b_e10).
```bash
cd /mnt/data/3d_projects/models/Stage5
bash <<'SH'
set -u
set -o noclobber
LOGROOT=/mnt/data/3d_projects/stage5_private_work/s5_18_logs
EVALROOT=/mnt/data/3d_projects/stage5_evaluations/261005
for spec in a:fixed:10:a_e10 a:fixed:20:a_e20 a:aux_best:11:a_e11_best b:fixed:5:b_e05 b:fixed:10:b_e10 b:fixed:20:b_e20; do
  IFS=: read -r arm role epoch label <<< "${spec}"
  tag=$([[ ${arm} == a ]] && echo ce || echo cedice_l1_e1_d0)
  evaldir="${EVALROOT}/pointnext_s_EX261005_s5_18_${arm}_${tag}_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad/${label}"
  log="${LOGROOT}/eval_${label}_$(date +%Y%m%dT%H%M%S)"
  mkdir "${log}" || { echo "log directory exists; stopping" >&2; exit 1; }
  df -B1 --output=avail /mnt/data/3d_projects | tail -1 > "${log}/free_before"
  date --iso-8601=seconds > "${log}/start"
  status=0
  ARM=${arm} EX_DATE=261005 ROLE=${role} EPOCH=${epoch} MODE=evaluate CONFIRM=1 \
    bash checks/real_h5/run_stage5_s5_18_evaluate.sh > "${log}/launcher.log" 2>&1 || status=$?
  echo "${status}" > "${log}/exit"
  date --iso-8601=seconds > "${log}/end"
  df -B1 --output=avail /mnt/data/3d_projects | tail -1 > "${log}/free_after"
  s=$(date -d "$(cat "${log}/start")" +%s); e=$(date -d "$(cat "${log}/end")" +%s)
  du_disk=$( [[ -d "${evaldir}" ]] && du -s -B1 "${evaldir}" | cut -f1 || echo none )
  npz=$( [[ -d "${evaldir}" ]] && find "${evaldir}" -name '*.npz' | wc -l || echo none )
  echo "${label} exit=${status} seconds=$((e - s)) disk_bytes=${du_disk} npz=${npz} free_after=$(cat "${log}/free_after")"
  if [[ ${status} -ne 0 ]]; then echo "STOP at ${label}" >&2; exit 1; fi
done
SH
```

## 4-5. T-plan agreement, one per arm (CPU; only after all seven evaluations exited 0)
```bash
cd /mnt/data/3d_projects/models/Stage5
for arm in a b; do
  status=0
  ARM=${arm} EX_DATE=261005 MODE=agreement CONFIRM=1 bash checks/real_h5/run_stage5_s5_18_evaluate.sh || status=$?
  echo "agreement ${arm} exit=${status}"
  cat /mnt/data/3d_projects/stage5_private_work/s5_18_geometry/shared/agreement_EX261005_${arm}.json 2>/dev/null
  if [[ ${status} -ne 0 ]]; then echo "STOP: arm ${arm} agreement is not a pass (2 = auxiliary best not checked)"; break; fi
done
```
Expected per arm: exit 0, `passed: true`, `all_targets_checked: true`, every label `passed: true`
(A: a_e05 a_e10 a_e20 a_e11_best; B: b_e05 b_e10 b_e20 b_e10_best with evaluation_label b_e10).
The shared JSONs passed the privacy check; share them as is. Stage 5 (geometry) follows only after both pass.
