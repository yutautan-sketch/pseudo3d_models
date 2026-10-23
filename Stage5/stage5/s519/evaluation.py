from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from stage5.evaluation import threshold_free as tf

from .config import CLASS_WEIGHT
from .errors import S519Error
from .loss import video_loss
from .trainer import move_window_batch
from .video_data import VideoIndex, VideoInput, load_video

# ----------------------------------------------------------------------------
# S5-19 S19-4b: video-level validation / inference, probability mean
# aggregation and the per-epoch point metrics (Policy 6.1-6.3, 6.5, Q1).
#
# Aggregation (as evaluate_stage5.predict_h5): each window's softmax
# probabilities in float32, summed per original point in float64, divided by
# the vote count, stored as float32; the label is the 2-column argmax with
# ties to background (np.argmax keeps the first maximum). Never the single
# column p_femur > 0.5. A point without a vote, a repeated index within a
# window, or a label / valid flag that differs between windows stops.
#
# Window disagreement (Policy 6.5) cannot be recovered from the mean, so it is
# collected here: per point the min / max of the window p_femur and whether
# both a positive and a negative window argmax occurred, over points predicted
# by >= 2 windows only (single-window points are not zero-filled into the
# denominator); split by GT positive / negative (supervised points) and by
# video stratum M = 1 / M >= 2.
#
# Metrics (support = supervised original points counted once, no class
# weight, ignore never turned into background): pooled AP (non-interpolated,
# tied scores grouped) and Recall@FPR 1/5/10 % with the all-negative operating
# point (stage5.evaluation.threshold_free), hard Dice / Precision / Recall,
# per-video AP / Dice / P / R with macro mean, median and defined counts, and
# TP0 over GT-positive videos. Undefined values are None with a reason; a
# failure is an error, never a value. Region diagnostics (frame existence, FP
# spatial classes, P0 geometry) are computed afterwards from the retained
# predictions (Q1), not here.
# ----------------------------------------------------------------------------

FPR_LEVELS = tf.FIXED_FPR_LEVELS


def _undefined(reason: str) -> dict[str, Any]:
    return {"value": None, "undefined_reason": reason}


def _defined(value: float) -> dict[str, Any]:
    return {"value": float(value)}


@dataclass
class VideoPrediction:
    """Aggregated prediction of one video in its H5 point order (the NPZ convention of evaluate_stage5)."""

    h5_index: int
    num_windows: int
    prob_femur: np.ndarray      # float32 [N]
    pred_label: np.ndarray      # uint8 [N], 2-column argmax, ties -> background
    vote_count: np.ndarray      # int32 [N]
    labels: np.ndarray          # int64 [N] effective labels (-1 ignore)
    supervised: np.ndarray      # bool [N] valid and label != -1
    window_min: np.ndarray      # float32 [N] min window p_femur
    window_max: np.ndarray      # float32 [N] max window p_femur
    window_pos: np.ndarray      # bool [N] some window argmax = femur
    window_neg: np.ndarray      # bool [N] some window argmax = background
    window_rows: list[dict[str, int]] = field(default_factory=list)  # per window: id, range, points, confusion

    @property
    def stratum(self) -> str:
        return "M1" if self.num_windows == 1 else "M2plus"


class _VideoAccumulator:
    def __init__(self, n_points: int, num_classes: int) -> None:
        self.sum = np.zeros((n_points, num_classes), dtype=np.float64)
        self.votes = np.zeros((n_points,), dtype=np.int32)
        self.labels = np.full((n_points,), np.iinfo(np.int64).min, dtype=np.int64)
        self.valid = np.zeros((n_points,), dtype=bool)
        self.minimum = np.full((n_points,), np.inf, dtype=np.float32)
        self.maximum = np.full((n_points,), -np.inf, dtype=np.float32)
        self.pos = np.zeros((n_points,), dtype=bool)
        self.neg = np.zeros((n_points,), dtype=bool)

    def add(self, probabilities: np.ndarray, indices: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> None:
        if np.unique(indices).size != indices.size:
            raise S519Error("aggregation_invalid", "a window repeats a point index")
        if indices.size and (indices.min() < 0 or indices.max() >= self.votes.size):
            raise S519Error("aggregation_invalid", "a point index is outside the video")
        seen = self.labels[indices]
        first = seen == np.iinfo(np.int64).min
        if np.any(~first & (seen != labels)) or np.any(~first & (self.valid[indices] != valid)):
            raise S519Error("aggregation_invalid", "a point's label or valid flag differs between windows")
        self.labels[indices] = labels
        self.valid[indices] = valid
        self.sum[indices] += probabilities.astype(np.float64)
        self.votes[indices] += 1
        femur = probabilities[:, 1]
        np.minimum.at(self.minimum, indices, femur)
        np.maximum.at(self.maximum, indices, femur)
        window_label = np.argmax(probabilities, axis=1)
        self.pos[indices] |= window_label == 1
        self.neg[indices] |= window_label == 0

    def finish(self, h5_index: int, num_windows: int,
               window_rows: list[dict[str, int]] | None = None) -> VideoPrediction:
        if np.any(self.votes == 0):
            raise S519Error("aggregation_invalid", f"{int(np.sum(self.votes == 0))} points received no prediction")
        probability = (self.sum / self.votes[:, None].astype(np.float64)).astype(np.float32)
        return VideoPrediction(
            h5_index=h5_index,
            num_windows=num_windows,
            prob_femur=probability[:, 1].copy(),
            pred_label=np.argmax(probability, axis=1).astype(np.uint8),
            vote_count=self.votes.copy(),
            labels=self.labels.copy(),
            supervised=self.valid & (self.labels != -1),
            window_min=self.minimum.copy(),
            window_max=self.maximum.copy(),
            window_pos=self.pos.copy(),
            window_neg=self.neg.copy(),
            window_rows=list(window_rows or []),
        )


@dataclass
class SplitPrediction:
    videos: list[VideoPrediction] = field(default_factory=list)
    empty_videos: int = 0
    empty_h5_indices: list[int] = field(default_factory=list)  # visited videos with M = 0 (no point to predict)
    windows: int = 0
    sum_s: float = 0.0
    sum_z: float = 0.0
    seconds: float = 0.0

    @property
    def loss(self) -> float | None:
        return self.sum_s / self.sum_z if self.sum_z > 0 else None


@torch.no_grad()
def predict_video(model: nn.Module, video: VideoInput, n_points: int, device: torch.device,
                  class_weight: torch.Tensor) -> tuple[VideoPrediction, float, float]:
    """One video's aggregated prediction plus its (S_v, Z_v) for the validation loss curve."""
    batches = [move_window_batch(window.batch, device) for window in video.windows]
    logits = model.forward_video(batches, use_checkpoint=False)
    loss = video_loss(logits, batches, class_weight=class_weight)
    accumulator = _VideoAccumulator(n_points, logits[0].shape[-1])
    window_rows: list[dict[str, int]] = []
    for window_logits, window in zip(logits, video.windows):
        probabilities = torch.softmax(window_logits[0].float(), dim=-1).cpu().numpy().astype(np.float32)
        batch = window.batch
        labels = batch["labels"][0].cpu().numpy().astype(np.int64)
        valid = batch["valid_mask"][0].cpu().numpy().astype(bool)
        accumulator.add(probabilities, batch["point_indices"][0].cpu().numpy(), labels, valid)
        # Window-level confusion of the window's own argmax (window_metrics.csv; the aggregate is separate).
        supervised = valid & (labels != -1)
        gt, pred = labels == 1, np.argmax(probabilities, axis=1) == 1
        window_rows.append({
            "window_id": window.window_id, "window_start": window.start_frame, "window_end": window.end_frame,
            "num_points": window.num_points,
            "true_positive_count": int(np.sum(supervised & gt & pred)),
            "false_positive_count": int(np.sum(supervised & ~gt & pred)),
            "true_negative_count": int(np.sum(supervised & ~gt & ~pred)),
            "false_negative_count": int(np.sum(supervised & gt & ~pred)),
        })
    return accumulator.finish(video.h5_index, video.num_windows, window_rows), loss.s_value, loss.z_v


def predict_split(model: nn.Module, dataset: Any, index: VideoIndex, device: torch.device) -> SplitPrediction:
    """Every video of a split in the fixed Dataset index order (not shuffled), eval mode, no gradient."""
    start = time.perf_counter()
    was_training = model.training
    model.eval()
    class_weight = torch.tensor(CLASS_WEIGHT, dtype=torch.float32, device=device)
    result = SplitPrediction()
    try:
        for entry in index.videos:
            video = load_video(dataset, entry)
            if video.num_windows == 0:
                result.empty_videos += 1  # no point, no prediction (Policy 6.1); visited and recorded
                result.empty_h5_indices.append(entry.h5_index)
                continue
            n_points = int(video.windows[0].batch["meta"][0]["num_source_points"])
            prediction, s_value, z_value = predict_video(model, video, n_points, device, class_weight)
            result.videos.append(prediction)
            result.windows += video.num_windows
            result.sum_s += s_value
            result.sum_z += z_value
    finally:
        model.train(was_training)
    result.seconds = time.perf_counter() - start
    return result


# ---- metrics -------------------------------------------------------------------------------------------------
#
# Output of split_metrics (one split, one epoch):
#   overall   pooled + per-video macro point metrics over every predicted video
#   strata    the same point metrics for M = 1 and M >= 2 separately (an empty stratum, or one without a
#             supervised point, is undefined with a reason -- not a failure of the whole split)
#   window_disagreement   aggregate over the split and per stratum (points with >= 2 votes)
#   per_video  every video: AP, Recall@FPR 1/5/10 % (value, real FPR, threshold or undefined reason), hard
#              Dice / P / R, TP0, and its own window-disagreement breakdown (all / GT positive / GT negative:
#              points, spread mean and median, mixed-label rate)
# Macro values over videos report mean, median and defined / undefined counts; undefined videos are counted,
# never zero-filled.


def _hard_counts(prediction: VideoPrediction) -> dict[str, int]:
    s = prediction.supervised
    gt = prediction.labels == 1
    pred = prediction.pred_label == 1
    return {
        "tp": int(np.sum(s & gt & pred)),
        "fp": int(np.sum(s & ~gt & pred)),
        "fn": int(np.sum(s & gt & ~pred)),
        "tn": int(np.sum(s & ~gt & ~pred)),
    }


def hard_metrics(counts: dict[str, int]) -> dict[str, dict[str, Any]]:
    """Dice = 2TP / (2TP + FP + FN), Precision, Recall with the Policy 6.2 undefined rules."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    gt_positive, pred_positive = tp + fn, tp + fp
    dice = _undefined("no_gt_and_no_prediction") if gt_positive == 0 and pred_positive == 0 \
        else _defined(2 * tp / (2 * tp + fp + fn))
    precision = _undefined("no_predicted_positive") if pred_positive == 0 else _defined(tp / pred_positive)
    recall = _undefined("no_gt_positive") if gt_positive == 0 else _defined(tp / gt_positive)
    return {"dice": dice, "precision": precision, "recall": recall}


def _macro(values: Sequence[dict[str, Any]]) -> dict[str, Any]:
    defined = [entry["value"] for entry in values if entry.get("value") is not None]
    reasons: dict[str, int] = {}
    for entry in values:
        if entry.get("value") is None:
            reason = str(entry.get("undefined_reason"))
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "mean": statistics.fmean(defined) if defined else None,
        "median": statistics.median(defined) if defined else None,
        "defined": len(defined),
        "undefined": len(values) - len(defined),
        "undefined_reasons": reasons,
    }


def _supervised_scores(prediction: VideoPrediction) -> tuple[np.ndarray, np.ndarray]:
    s = prediction.supervised
    return (prediction.labels[s] == 1).astype(np.int64), prediction.prob_femur[s].astype(np.float64)


def _recall_at_fpr(y: np.ndarray, scores: np.ndarray) -> dict[str, dict[str, Any]]:
    """Recall at FPR 1/5/10 % with the real FPR and threshold; undefined (with reason) for a single class."""
    out = {}
    for level in FPR_LEVELS:
        out[f"{level:.2f}"] = tf.recall_at_fpr(y, scores, level) if y.size else _undefined("no_supervised_point")
    return out


def _disagreement_values(prediction: VideoPrediction, selector) -> tuple[np.ndarray, int]:
    """Spreads (max - min window p_femur) and the mixed-label count over the selected points with >= 2 votes."""
    mask = (prediction.vote_count >= 2) & selector(prediction)
    spread = (prediction.window_max[mask] - prediction.window_min[mask]).astype(np.float64)
    mixed = int(np.sum(prediction.window_pos[mask] & prediction.window_neg[mask]))
    return spread, mixed


DISAGREEMENT_GROUPS = {
    "all": lambda p: np.ones_like(p.supervised),
    "gt_positive": lambda p: p.supervised & (p.labels == 1),
    "gt_negative": lambda p: p.supervised & (p.labels == 0),
}


def video_disagreement(prediction: VideoPrediction) -> dict[str, Any]:
    """One video's window-disagreement breakdown (Policy 6.5); no point with >= 2 votes -> undefined."""
    out: dict[str, Any] = {}
    for name, selector in DISAGREEMENT_GROUPS.items():
        spread, mixed = _disagreement_values(prediction, selector)
        if spread.size == 0:
            out[name] = {"points": 0, "spread_mean": None, "spread_median": None, "mixed_rate": None,
                         "undefined_reason": "no_point_with_two_or_more_votes"}
        else:
            out[name] = {"points": int(spread.size), "spread_mean": float(spread.mean()),
                         "spread_median": float(np.median(spread)), "mixed_rate": mixed / int(spread.size)}
    return out


def _disagreement(predictions: Sequence[VideoPrediction], selector) -> dict[str, Any]:
    """Aggregate over videos: all points pooled, plus the mean / median of the per-video spread means."""
    spreads, mixed, per_video = [], 0, []
    for prediction in predictions:
        spread, video_mixed = _disagreement_values(prediction, selector)
        if spread.size == 0:
            continue
        spreads.append(spread)
        mixed += video_mixed
        per_video.append(float(spread.mean()))
    if not spreads:
        return {"points": 0, "spread_mean": None, "spread_median": None, "mixed_rate": None,
                "video_spread_mean_mean": None, "video_spread_mean_median": None, "videos": 0,
                "undefined_reason": "no_point_with_two_or_more_votes"}
    allspread = np.concatenate(spreads)
    return {
        "points": int(allspread.size),
        "spread_mean": float(allspread.mean()),
        "spread_median": float(np.median(allspread)),
        "mixed_rate": mixed / int(allspread.size),
        # mean / median over videos of each video's spread MEAN (each video's own median is in per_video)
        "video_spread_mean_mean": statistics.fmean(per_video),
        "video_spread_mean_median": statistics.median(per_video),
        "videos": len(per_video),
    }


def window_disagreement(predictions: Sequence[VideoPrediction]) -> dict[str, Any]:
    """Split-level aggregate for all videos and per stratum (the per-video breakdown is in per_video)."""
    out: dict[str, Any] = {}
    for stratum in ("all", "M1", "M2plus"):
        selected = [p for p in predictions if stratum == "all" or p.stratum == stratum]
        out[stratum] = {name: _disagreement(selected, selector) for name, selector in DISAGREEMENT_GROUPS.items()}
        out[stratum]["videos"] = len(selected)
    return out


def _video_metrics(prediction: VideoPrediction) -> dict[str, Any]:
    y, scores = _supervised_scores(prediction)
    counts = _hard_counts(prediction)
    positives = int(y.sum())
    return {
        "h5_index": prediction.h5_index,
        "num_windows": prediction.num_windows,
        "stratum": prediction.stratum,
        "supervised_points": int(y.size),
        "gt_positive_points": positives,
        "ap": tf.ap_value(y, scores) if y.size else _undefined("no_supervised_point"),
        "recall_at_fpr": _recall_at_fpr(y, scores),
        **counts,
        **hard_metrics(counts),
        "tp0": positives > 0 and counts["tp"] == 0,
        "window_disagreement": video_disagreement(prediction),
    }


def _check_finite(entries: Sequence[dict[str, Any]]) -> None:
    for entry in entries:
        value = entry.get("value")
        if value is not None and not math.isfinite(float(value)):
            raise S519Error("aggregation_invalid", "a metric is not finite")


def point_metrics(predictions: Sequence[VideoPrediction], per_video: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pooled and per-video-macro point metrics of a set of videos (the whole split or one stratum)."""
    y_all = np.concatenate([_supervised_scores(p)[0] for p in predictions])
    s_all = np.concatenate([_supervised_scores(p)[1] for p in predictions])
    pooled_counts = {key: sum(v[key] for v in per_video) for key in ("tp", "fp", "fn", "tn")}
    with_gt = [v for v in per_video if v["gt_positive_points"] > 0]
    pooled = {
        "points": int(y_all.size),
        "positive": int(y_all.sum()),
        "ap": tf.ap_value(y_all, s_all),
        "auroc": tf.auroc_value(y_all, s_all),
        "recall_at_fpr": _recall_at_fpr(y_all, s_all),
        **pooled_counts,
        **hard_metrics(pooled_counts),
    }
    _check_finite([pooled["ap"], pooled["auroc"], *pooled["recall_at_fpr"].values()])
    return {
        "videos": len(per_video),
        "pooled": pooled,
        "macro": {
            "ap": _macro([v["ap"] for v in per_video]),
            "recall_at_fpr": {key: _macro([v["recall_at_fpr"][key] for v in per_video])
                              for key in pooled["recall_at_fpr"]},
            "dice": _macro([v["dice"] for v in per_video]),
            "precision": _macro([v["precision"] for v in per_video]),
            "recall": _macro([v["recall"] for v in per_video]),
        },
        "tp0": {"gt_positive_videos": len(with_gt), "tp0_videos": sum(1 for v in with_gt if v["tp0"])},
    }


def split_metrics(split: SplitPrediction) -> dict[str, Any]:
    """Point metrics of one split at one epoch: overall, per stratum, window disagreement, per video."""
    if not split.videos:
        raise S519Error("aggregation_invalid", "no video was predicted")
    per_video = [_video_metrics(p) for p in split.videos]
    if sum(v["supervised_points"] for v in per_video) == 0:
        raise S519Error("aggregation_invalid", "no supervised point in the split")
    strata: dict[str, Any] = {}
    for stratum in ("M1", "M2plus"):
        members = [(p, v) for p, v in zip(split.videos, per_video) if p.stratum == stratum]
        if not members:
            strata[stratum] = {"videos": 0, "undefined_reason": "empty_stratum"}
        elif sum(v["supervised_points"] for _, v in members) == 0:
            strata[stratum] = {"videos": len(members), "undefined_reason": "no_supervised_point"}
        else:
            strata[stratum] = point_metrics([p for p, _ in members], [v for _, v in members])
    return {
        "videos": len(per_video),
        "empty_videos": split.empty_videos,
        "windows": split.windows,
        "loss": split.loss,
        "overall": point_metrics(split.videos, per_video),
        "strata": strata,
        "window_disagreement": window_disagreement(split.videos),
        "per_video": per_video,
        "seconds": split.seconds,
    }
