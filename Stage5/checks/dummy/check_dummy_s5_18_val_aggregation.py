from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import evaluate_stage5 as ev  # noqa: E402
import train_stage5 as ts  # noqa: E402
from stage5.evaluation import threshold_free as tf  # noqa: E402
from stage5.models import build_stage5_model  # noqa: E402
from stage5.training.val_aggregation import AggregationError, ValidationAggregator  # noqa: E402
from stage5.utils.h5_io import load_stage5_pointcloud_h5  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: the in-training validation aggregation (T plan, management 6).
#
#   [1] through the trainer's own validation dataset / loader, the aggregated
#       probability, vote count and predicted label of every point equal
#       evaluate_stage5.predict_h5 on the same H5 and model -- exactly (the
#       same float32 window probabilities, float64 sums, float32 result);
#   [2] the aggregator's pooled AP / AUROC / recall at FPR and per-video TP /
#       TP0 equal the threshold-free functions applied to predict_h5's output;
#   [3] refusals: a point without a vote, a label that differs between windows,
#       a window that repeats a point index;
#   [4] the TP0 stop rule and the auxiliary-best selection rule (ties -> earliest,
#       every epoch finite, no fallback).
#
# torch on CPU, a tiny mlp_baseline in eval mode, synthetic H5s. No real data.
# ----------------------------------------------------------------------------

SUFFIX = "_pointcloud_annotated_foreground_combined_v2_bboxrank_v7.h5"
IDS = ["20250201_090000_7", "20250201_090000_7_03", "3-4_56"]
FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def write_h5(path: Path, identity: str, seed: int, *, n_frames: int = 23, gt: bool = True) -> Path:
    rng = np.random.default_rng(seed)
    per = 25 + seed                                  # different sizes per video
    n = n_frames * per
    labels = rng.choice([-1, 0, 1], size=n, p=[0.05, 0.75, 0.20]).astype(np.int8)
    if not gt:
        labels[labels == 1] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        pc = f.create_group("point_cloud")
        pc["points"] = rng.normal(size=(n, 3)).astype(np.float32)
        pc["intensity"] = rng.integers(0, 256, size=n, dtype=np.uint8)
        pc["alpha"] = rng.integers(0, 256, size=n, dtype=np.uint8)
        pc["confidence"] = rng.random(n).astype(np.float32)
        pc["frame_order"] = np.repeat(np.arange(n_frames), per).astype(np.int32)
        pc["pixel_xy"] = rng.integers(0, 256, size=(n, 2)).astype(np.float32)
        an = f.create_group("annotation")
        an["point_label"] = labels
        an["valid_mask"] = labels != -1
        f.attrs["video_name"] = identity
    return path


def args_for(paths: list[Path]):
    saved = sys.argv
    try:
        sys.argv = ["train_stage5.py", "--train_list", "t", "--output_dir", "o", "--model", "mlp_baseline",
                    "--window_mode", "overlap", "--window_size_frames", "16", "--window_stride_frames", "8",
                    "--features", "intensity,confidence", "--batch_size", "1", "--num_workers", "0"]
        return ts.parse_args()
    finally:
        sys.argv = saved


def test_parity(root: Path) -> None:
    print("[1-2] aggregation equals predict_h5; metrics equal the threshold-free functions")
    paths = [write_h5(root / f"{i}{SUFFIX}", i, k, gt=(k != 2)) for k, i in enumerate(IDS)]   # the third has no GT
    torch.manual_seed(3)
    model = build_stage5_model("mlp_baseline", num_classes=2, feature_dim=2, width=8, depth=1, expansion=2,
                               dropout=0.0, use_global_context=True)
    model.eval()
    args = args_for(paths)
    dataset = ts.make_dataset(paths, args=args, seed=0, cache_data=False)
    loader = ts.make_loader(dataset, batch_size=1, shuffle=False, num_workers=0, window_mode="overlap")
    aggregator = ValidationAggregator()
    with torch.no_grad():
        for batch in loader:
            aggregator.update(model(batch), batch)
    videos = aggregator.aggregated()
    ys, ps, tp0 = [], [], 0
    for h5_index, path in enumerate(paths):
        data = load_stage5_pointcloud_h5(path)
        prob, pred, votes, _rows = ev.predict_h5(
            model=model, data=data, features=("intensity", "confidence"), normalize_points=True,
            device=torch.device("cpu"), window_size_frames=16, window_stride_frames=8, include_tail_window=True,
            ignore_index=-1, metadata={"checkpoint": "x", "split": "validation", "video_name": "x", "h5_path": "x"})
        mine = videos[h5_index]
        check(np.array_equal(mine["vote_count"], votes), f"video {h5_index}: vote counts identical")
        check(mine["prob_femur"].dtype == prob.dtype and np.array_equal(mine["prob_femur"], prob),
              f"video {h5_index}: aggregated probabilities identical (float32, bit for bit)")
        check(np.array_equal(mine["pred_label"], pred), f"video {h5_index}: predicted labels identical")
        valid = data["valid_mask"] & (data["point_label"] != -1)
        check(np.array_equal(mine["valid"], valid), f"video {h5_index}: valid points identical")
        y = (data["point_label"][valid] == 1).astype(np.int64)
        ys.append(y)
        ps.append(prob[valid].astype(np.float64))
        tp = int(np.sum(valid & (data["point_label"] == 1) & (pred == 1)))
        tp0 += int(y.sum() > 0 and tp == 0)
    summary = aggregator.summary()
    curve = tf.curve_summary(np.concatenate(ys), np.concatenate(ps))
    check(summary["ap"] == curve["ap"]["value"], "pooled AP equals the threshold-free AP of predict_h5's output")
    check(summary["auroc"] == curve["auroc"]["value"], "pooled AUROC equal")
    check(summary["recall_at_fpr"] == {k: v["value"] for k, v in curve["recall_at_fpr"].items()},
          "recall at FPR 1/5/10 % equal")
    check(summary["n_videos_with_gt"] == 2 and summary["tp0_videos"] == tp0,
          "a video without GT is not counted for TP0; TP0 count equal")
    check(summary["n_windows"] == len(dataset), "every validation window was aggregated")


def fake_batch(indices, labels, *, h5_index=0, n_source=10):
    n = len(indices)
    return {"num_points": torch.tensor([n]), "point_indices": torch.tensor([indices]),
            "labels": torch.tensor([labels]), "valid_mask": torch.tensor([[l != -1 for l in labels]]),
            "meta": [{"h5_index": h5_index, "num_source_points": n_source}]}


def test_refusals() -> None:
    print("[3] refusals")
    logits = {"logits": torch.zeros(1, 3, 2)}
    agg = ValidationAggregator()
    agg.update(logits, fake_batch([0, 1, 2], [1, 0, 0], n_source=4))
    try:
        agg.aggregated()
        check(False, "a point without a vote stops")
    except AggregationError:
        check(True, "a point without a vote stops")
    agg = ValidationAggregator()
    agg.update(logits, fake_batch([0, 1, 2], [1, 0, 0], n_source=3))
    try:
        agg.update(logits, fake_batch([0, 1, 2], [0, 0, 0], n_source=3))
        check(False, "a label that differs between windows stops")
    except AggregationError:
        check(True, "a label that differs between windows stops")
    try:
        ValidationAggregator().update(logits, fake_batch([0, 0, 1], [1, 1, 0], n_source=3))
        check(False, "a repeated point index stops")
    except AggregationError:
        check(True, "a repeated point index stops")
    ties = ValidationAggregator()
    ties.update({"logits": torch.zeros(1, 3, 2)}, fake_batch([0, 1, 2], [1, 0, 0], n_source=3))
    check(ties.aggregated()[0]["pred_label"].tolist() == [0, 0, 0], "an exact tie goes to background")


def test_rules() -> None:
    print("[4] TP0 stop and auxiliary best")
    for epoch, tp0, n, stops in ((2, 3, 3, False), (3, 3, 3, True), (3, 2, 3, False), (5, 0, 0, False)):
        try:
            ts._check_tp0_stop({"tp0_videos": tp0, "n_videos_with_gt": n}, epoch)
            check(not stops, f"TP0 {tp0}/{n} at epoch {epoch}: no stop")
        except ts.TrainingStop as stop:
            check(stops and stop.reason == "tp0_all_videos", f"TP0 {tp0}/{n} at epoch {epoch}: stops")
    provenance = {"checkpoints": [{"epoch": e, "file_name": f"checkpoint_epoch_{e:04d}.pt", "sha256": f"{e:064x}"}
                                  for e in range(1, 5)]}
    tie = ts.select_aux_best({1: 0.2, 2: 0.4, 3: 0.4, 4: 0.3}, epochs=4, run_provenance=provenance)
    check(tie["status"] == "selected" and tie["epoch"] == 2 and tie["checkpoint_sha256"] == f"{2:064x}",
          "exact tie -> the earliest epoch, with its recorded checkpoint hash")
    missing = ts.select_aux_best({1: 0.2, 2: 0.4, 4: 0.3}, epochs=4, run_provenance=provenance)
    check(missing["status"] == "not_selected" and "3" in missing["reason"], "a missing epoch selects nothing")
    undefined = ts.select_aux_best({1: 0.2, 2: None, 3: 0.4, 4: 0.3}, epochs=4, run_provenance=provenance)
    check(undefined["status"] == "not_selected", "an undefined AP selects nothing (no fallback)")
    nan = ts.select_aux_best({1: 0.2, 2: float("nan"), 3: 0.4, 4: 0.3}, epochs=4, run_provenance=provenance)
    check(nan["status"] == "not_selected", "a non-finite AP selects nothing")


def main() -> int:
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="s5_18_agg_") as tmp:
        test_parity(Path(tmp))
    test_refusals()
    test_rules()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 validation aggregation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
