# S5-18 arm B: commands (approved 2026-10-05; draft 15.3.3). Git-ignored file; paste as-is.

## 1. Before launch (read-only)
```bash
pgrep -af "train_stage5|run_stage5_s5_18_arm" || echo "no process"
cd /mnt/data/3d_projects/models
git status --porcelain | wc -l          # 0
git rev-parse HEAD                      # c590c7688d9ce3720d0a9af6fb0333aebd144551
df -B1 --output=avail /mnt/data/3d_projects/stage5_runs | tail -1
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ls /mnt/data/3d_projects/stage5_runs/261005/ | grep -c '_s5_18_b_'   # 0
```

## 2. New session on train_03 (then, inside it)
```bash
tmux -L train_03 new-session -s s5_18_b
```
```bash
tmux display-message -p 'socket=#{socket_path} session=#{session_name}'   # .../train_03, s5_18_b
env | grep -cE '^(EXPERIMENT_NAME=|OUTPUT_DIR=|SEED=|STAGE5_|SPLIT_|EMIT_TEACHER)' || true   # 0
```

## 3. Launch arm B (once, inside s5_18_b)
```bash
cd /mnt/data/3d_projects/models/Stage5
bash <<'SH'
set -u
set -o noclobber
LOGROOT=/mnt/data/3d_projects/stage5_private_work/s5_18_logs
mkdir -p "${LOGROOT}"
ATTEMPT="${LOGROOT}/train_b_261005_$(date +%Y%m%dT%H%M%S)"
mkdir "${ATTEMPT}" || { echo "attempt directory exists; not starting" >&2; exit 1; }
echo "attempt: $(basename "${ATTEMPT}")"
date --iso-8601=seconds > "${ATTEMPT}/start"
status=0
ARM=b EX_DATE=261005 MODE=training CONFIRM=1 bash checks/real_h5/run_stage5_s5_18_arm.sh > "${ATTEMPT}/launcher.log" 2>&1 || status=$?
echo "${status}" > "${ATTEMPT}/exit"
date --iso-8601=seconds > "${ATTEMPT}/end"
echo "exit=${status} start=$(cat "${ATTEMPT}/start") end=$(cat "${ATTEMPT}/end")"
SH
```

## 4. Right after B's run_provenance.json appears (read-only; from any shell)
```bash
python3 - <<'PY'
import json
root = "/mnt/data/3d_projects/stage5_runs/261005/pointnext_s_EX261005_s5_18_"
tail = "_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad/run_provenance.json"
a = json.load(open(root + "a_ce" + tail))["git"]
b = json.load(open(root + "b_cedice_l1_e1_d0" + tail))["git"]
print("b_head16", b["head"][:16], "full_head_equal_to_a", b["head"] == a["head"],
      "a_dirty", a["dirty"], "b_dirty", b["dirty"])
PY
```

## 5. After B ends (set ATTEMPT_NAME to the name printed in 3)
```bash
cd /mnt/data/3d_projects/models/Stage5
ATTEMPT_NAME=train_b_261005_YYYYMMDDTHHMMSS /home/kodaira/anaconda3/envs/dualtrack311/bin/python - <<'PY'
import hashlib, json, math, os, subprocess
from datetime import datetime
from pathlib import Path
run = Path("/mnt/data/3d_projects/stage5_runs/261005/pointnext_s_EX261005_s5_18_b_cedice_l1_e1_d0_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad")
attempt = Path("/mnt/data/3d_projects/stage5_private_work/s5_18_logs") / os.environ["ATTEMPT_NAME"]
EPOCHS, UPDATES_PER_EPOCH = 20, 79
read = lambda p: p.read_text(encoding="utf-8").strip() if p.is_file() else None
finite = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
out = {"attempt_dir_exists": attempt.is_dir(), "exit": read(attempt / "exit")}
start, end = read(attempt / "start"), read(attempt / "end")
out["total_seconds"] = ((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
                        if start and end else None)
out["run_dir_exists"] = run.is_dir()
stop = run / "training_stop_DO_NOT_SHARE.json"
out["training_stop_record_exists"] = stop.is_file()
out["training_stop_reason"] = json.loads(stop.read_text()).get("reason") if stop.is_file() else None
rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()] \
    if (run / "metrics.jsonl").is_file() else []
out["metrics_jsonl_epochs"] = [r.get("epoch") for r in rows]
out["history_json_exists"] = (run / "history.json").is_file()
out["history_json_epochs_equal_metrics_jsonl"] = (
    [r.get("epoch") for r in json.loads((run / "history.json").read_text())] == out["metrics_jsonl_epochs"]
    if out["history_json_exists"] else None)
REQUIRED = (("train", "loss_ce"), ("train", "optimizer_steps"), ("val.aggregated", "ap"),
            ("val.aggregated", "tp0_videos"), ("val.aggregated", "n_videos_with_gt"),
            ("train", "loss_dice"), ("train", "loss_objective_mean"), ("train", "normalizer_rel_diff_max"),
            ("train", "normalizer_groups_exact"), ("train", "normalizer_groups_within_tolerance"))
def field(r, where, key):
    node = r
    for part in where.split("."):
        node = (node or {}).get(part)
    return (node or {}).get(key)
per_epoch, missing, non_finite = [], [], []
for r in rows:
    values = {f"{w}.{k}": field(r, w, k) for w, k in REQUIRED}
    per_epoch.append({"epoch": r.get("epoch"), **values})
    missing += [f"{r.get('epoch')}:{n}" for n, v in values.items() if v is None]
    non_finite += [f"{r.get('epoch')}:{n}" for n, v in values.items() if v is not None and not finite(v)]
out["per_epoch"] = per_epoch
out["required_values_missing"] = missing
out["required_values_non_finite"] = non_finite
out["optimizer_steps_total"] = sum(int(e["train.optimizer_steps"]) for e in per_epoch if finite(e["train.optimizer_steps"]))
prov_path = run / "run_provenance.json"
out["run_provenance_exists"] = prov_path.is_file()
prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
cks = prov.get("checkpoints", [])
matched = [c for c in cks if (run / c["file_name"]).is_file()
           and hashlib.sha256((run / c["file_name"]).read_bytes()).hexdigest() == c["sha256"]]
out["checkpoints_recorded"] = len(cks) if prov else None
out["checkpoints_hash_matched"] = len(matched) if prov else None
out["checkpoint_epochs_recorded"] = sorted(int(c["epoch"]) for c in cks) if prov else None
out["git_head16"] = str((prov.get("git") or {}).get("head") or "")[:16] or None
out["git_dirty"] = (prov.get("git") or {}).get("dirty")
out["best_pt_absent"] = not (run / "best.pt").exists()
aux_path = run / "aux_best_selection.json"
aux = json.loads(aux_path.read_text()) if aux_path.is_file() else None
out["aux_best"] = {k: aux.get(k) for k in ("status", "epoch", "ap")} if aux else None
files = sorted(run.glob("checkpoint_epoch_*.pt"))
sizes = [p.stat().st_size for p in files]
out["checkpoint_files"] = len(files)
out["checkpoint_apparent_bytes"] = {"min": min(sizes, default=None), "max": max(sizes, default=None), "total": sum(sizes)}
mt = [p.stat().st_mtime for p in files]
gaps = sorted(b - a for a, b in zip(mt, mt[1:]))
out["epoch_interval_seconds_reference"] = {"n": len(gaps), "min": gaps[0] if gaps else None,
                                           "median": gaps[len(gaps) // 2] if gaps else None, "max": gaps[-1] if gaps else None}
du = lambda *flags: int(subprocess.run(["du", "-s", *flags, str(run)], capture_output=True, text=True).stdout.split()[0]) \
    if run.is_dir() else None
out["run_dir_disk_usage_bytes"] = du("-B1")
out["run_dir_apparent_bytes"] = du("-b")
out["free_bytes_after"] = int(subprocess.run(["df", "-B1", "--output=avail", str(run.parent if run.parent.is_dir() else run.parent.parent)],
                                             capture_output=True, text=True).stdout.split()[-1])
out["completed_normally"] = (
    out["exit"] == "0" and not out["training_stop_record_exists"]
    and out["metrics_jsonl_epochs"] == list(range(1, EPOCHS + 1)) and out["history_json_epochs_equal_metrics_jsonl"] is True
    and not missing and not non_finite and out["optimizer_steps_total"] == EPOCHS * UPDATES_PER_EPOCH
    and out["run_provenance_exists"] and out["checkpoints_recorded"] == EPOCHS
    and out["checkpoints_hash_matched"] == EPOCHS and out["checkpoint_epochs_recorded"] == list(range(1, EPOCHS + 1))
    and out["git_dirty"] is False and out["best_pt_absent"] and out["aux_best"] is not None)
out["normalizer_groups_sum_is_79_every_epoch"] = all(
    finite(e["train.normalizer_groups_exact"]) and finite(e["train.normalizer_groups_within_tolerance"])
    and int(e["train.normalizer_groups_exact"]) + int(e["train.normalizer_groups_within_tolerance"]) == UPDATES_PER_EPOCH
    for e in per_epoch) if per_epoch else None
out["normalizer_rel_diff_max_over_epochs"] = max(
    (e["train.normalizer_rel_diff_max"] for e in per_epoch if finite(e["train.normalizer_rel_diff_max"])), default=None)
print(json.dumps(out, ensure_ascii=False, indent=1))
PY
```
