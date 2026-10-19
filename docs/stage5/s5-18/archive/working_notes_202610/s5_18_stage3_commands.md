# S5-18 stage 3 (parity) commands -- approved in report 15.7. Git-ignored file; paste as-is.

## 3-0. Commit the report first (v45 is uncommitted), then confirm clean
```bash
cd /mnt/data/3d_projects/models
git status --porcelain | wc -l          # 0 after the commit
git rev-parse HEAD
```

## 3-1. Select the launch manifests (read-only)
```bash
cd /mnt/data/3d_projects/models/Stage5
/home/kodaira/anaconda3/envs/dualtrack311/bin/python - <<'PY'
import json, sys
from datetime import datetime
from pathlib import Path
RUNS = Path("/mnt/data/3d_projects/stage5_runs/261005")
LOGS = Path("/mnt/data/3d_projects/stage5_private_work/s5_18_logs")
MANIFESTS = Path("/mnt/data/3d_projects/stage5_private_work/s5_18_launch_manifests")
ARMS = {"a": ("a_ce", "train_a_261005_20261005T154526"), "b": ("b_cedice_l1_e1_d0", "train_b_261005_20261006T035349")}
selected, ok = {}, True
for arm, (tag, attempt) in ARMS.items():
    run = RUNS / f"pointnext_s_EX261005_s5_18_{tag}_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad"
    prov = json.loads((run / "run_provenance.json").read_text())
    config = json.loads((run / "config.json").read_text())
    start = datetime.fromisoformat((LOGS / attempt / "start").read_text().strip())
    prov_created = datetime.fromisoformat(prov["created_utc"])
    print(f"== arm {arm}: run git head16 {prov['git']['head'][:16]} dirty {prov['git']['dirty']}")
    candidates = []
    for path in sorted(MANIFESTS.glob(f"s5_18_{arm}_training_*_DO_NOT_SHARE.json")):
        m = json.loads(path.read_text())
        created = datetime.fromisoformat(m["created_utc"])
        checks = {
            "arm": m.get("arm") == arm,
            "mode_training": m.get("mode") == "training",
            "output_dir_equals_run_config": Path(str(m.get("output_dir"))) == Path(str(config.get("output_dir"))),
            "git_head_full_equals_run": (m.get("git") or {}).get("head") == prov["git"]["head"],
            "git_dirty_false": (m.get("git") or {}).get("dirty") is False,
            "created_within_adopted_attempt": start <= created <= prov_created,
        }
        passed = all(checks.values())
        print(f"  {path.name}: head16 {str((m.get('git') or {}).get('head'))[:16]} "
              + " ".join(f"{k}={v}" for k, v in checks.items()) + f" -> {'SELECT' if passed else 'exclude'}")
        if passed:
            candidates.append(path.name)
    if len(candidates) != 1:
        print(f"  STOP: arm {arm} has {len(candidates)} matching manifest(s); expected exactly 1")
        ok = False
    else:
        selected[arm] = candidates[0]
print("selected:", json.dumps(selected))
sys.exit(0 if ok else 1)
PY
echo "select exit=$?"
```
Expected: arm a -> exactly one SELECT (the 06:45 UTC manifest, head16 c590c7688d9ce372); the interrupted
06:09 UTC manifest is excluded (head16 d9b339ed..., created before the adopted attempt). arm b -> exactly one SELECT.
`select exit=0`. Share the whole output (manifest file names hold only times).

## 3-2. Parity check (once; CPU; only after 3-1 printed exit 0)
Put the two selected names into MA / MB.
```bash
cd /mnt/data/3d_projects/models/Stage5
MA=s5_18_a_training_REPLACE_DO_NOT_SHARE.json
MB=s5_18_b_training_REPLACE_DO_NOT_SHARE.json
M=/mnt/data/3d_projects/stage5_private_work/s5_18_launch_manifests
R=/mnt/data/3d_projects/stage5_runs/261005/pointnext_s_EX261005_s5_18_
T=_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad
SHARED=/mnt/data/3d_projects/stage5_private_work/s5_18_geometry/shared/parity_EX261005.json
if [[ -e "${SHARED}" ]]; then echo "parity record exists; not overwriting"; else
  status=0
  env -i PATH="${PATH}" HOME="${HOME}" /home/kodaira/anaconda3/envs/dualtrack311/bin/python \
    checks/real_h5/check_stage5_s5_18_parity.py \
    --run_a "${R}a_ce${T}" --run_b "${R}b_cedice_l1_e1_d0${T}" \
    --manifest_a "${M}/${MA}" --manifest_b "${M}/${MB}" --shared_json "${SHARED}" || status=$?
  echo "parity exit=${status}"
  cat "${SHARED}" 2>/dev/null
fi
```
Expected: `parity: passed (0 problem(s))`, `parity exit=0`, and the shared JSON (`passed: true`, epochs 20/20,
git head16 c590c7688d9ce372 / dirty false for both). The shared JSON passed the checker's own privacy check;
share it as is. On `FAILED` or a STOP: do not go to stage 4; share the problem lines.
