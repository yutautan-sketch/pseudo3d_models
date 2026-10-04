from __future__ import annotations

import math
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------
# S5-18 S18-1: threshold-free metrics for the CE vs CE+Dice comparison.
#
# Management document 3.3 / 7.1. The first four functions are COPIES of the
# functions in checks/real_h5/check_stage5_class_weight_threshold_free.py,
# whose CLI is out of use while internal_test is sealed (FILES.md). They are
# copied, not moved, so the frozen checker keeps its history; the synthetic
# test check_dummy_s5_18_threshold_free pins the copies to the originals.
#
# The comparison-side additions below the copies are new S5-18 rules and are
# tested separately from the copies:
#   * recall at a fixed FPR includes the all-negative operating point, so a
#     split with both classes whose lowest observed threshold already exceeds
#     the FPR target has recall 0 instead of None;
#   * undefined values carry a reason and are never replaced by 0;
#   * ECE uses 15 equal-width bins, left-closed/right-open except the last bin,
#     which is [14/15, 1].
#
# numpy only.
# ----------------------------------------------------------------------------

FIXED_FPR_LEVELS = (0.01, 0.05, 0.10)
ECE_BINS = 15


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


# ---- copies (must stay equal to the frozen checker) --------------------------


def binary_clf_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative TP/FP counts at each distinct descending score threshold."""
    _require(y_true.size == scores.size, "y_true and scores must have the same length")
    _require(y_true.size > 0, "binary_clf_curve requires at least one point")
    order = np.argsort(-scores, kind="mergesort")
    y_true_sorted = y_true[order].astype(np.int64)
    scores_sorted = scores[order]
    distinct = np.where(np.diff(scores_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct, y_true_sorted.size - 1]
    tps = np.cumsum(y_true_sorted)[threshold_idxs].astype(np.float64)
    counts = (threshold_idxs + 1).astype(np.float64)
    fps = counts - tps
    thresholds = scores_sorted[threshold_idxs]
    return thresholds, tps, fps


def average_precision(tps: np.ndarray, fps: np.ndarray, total_positive: float) -> float:
    if total_positive <= 0:
        return float("nan")
    precision = np.where(tps + fps > 0, tps / np.where(tps + fps > 0, tps + fps, 1.0), 1.0)
    recall = tps / total_positive
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def roc_auc(tps: np.ndarray, fps: np.ndarray, total_positive: float, total_negative: float) -> float:
    if total_positive <= 0 or total_negative <= 0:
        return float("nan")
    tpr = np.r_[0.0, tps / total_positive]
    fpr = np.r_[0.0, fps / total_negative]
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))


def recall_at_max_fpr(
    thresholds: np.ndarray, tps: np.ndarray, fps: np.ndarray, *, total_positive: float, total_negative: float, max_fpr: float
) -> dict[str, float] | None:
    if total_positive <= 0 or total_negative <= 0:
        return None
    fpr = fps / total_negative
    feasible = np.flatnonzero(fpr <= max_fpr)
    if feasible.size == 0:
        return None
    idx = int(feasible[-1])
    tp, fp = tps[idx], fps[idx]
    return {
        "threshold": float(thresholds[idx]),
        "recall": float(tp / total_positive),
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan"),
        "fpr": float(fpr[idx]),
    }


# ---- S5-18 comparison-side rules ---------------------------------------------


def _undefined(reason: str) -> dict[str, Any]:
    return {"value": None, "undefined_reason": reason}


def _as_arrays(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    _require(y.ndim == 1 and s.ndim == 1 and y.size == s.size, "y_true and scores must be 1-D of equal length")
    _require(bool(np.all((y == 0) | (y == 1))), "y_true must be 0/1")
    _require(bool(np.all(np.isfinite(s))), "scores must be finite")
    _require(bool(np.all((s >= 0.0) & (s <= 1.0))), "scores must lie in [0, 1]")
    return y.astype(np.int64), s


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> dict[str, Any]:
    """Recall at FPR <= max_fpr with the all-negative operating point included.

    Undefined (value None with a reason) only when a class is missing. When both
    classes are present and no observed threshold satisfies the constraint, the
    all-negative point (threshold above every score: TP = FP = 0) is the answer,
    so recall is 0 -- the frozen recall_at_max_fpr returns None there.
    """
    y, s = _as_arrays(y_true, scores)
    positives, negatives = int(y.sum()), int(y.size - y.sum())
    if positives == 0:
        return _undefined("no_positive")
    if negatives == 0:
        return _undefined("no_negative")
    thresholds, tps, fps = binary_clf_curve(y, s)
    found = recall_at_max_fpr(thresholds, tps, fps, total_positive=positives, total_negative=negatives,
                              max_fpr=max_fpr)
    if found is None:
        return {"value": 0.0, "operating_point": "all_negative", "threshold": None, "fpr": 0.0}
    return {"value": found["recall"], "operating_point": "observed_threshold", "threshold": found["threshold"],
            "fpr": found["fpr"]}


def ap_value(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """AP is defined whenever at least one positive exists, negatives or not."""
    y, s = _as_arrays(y_true, scores)
    if int(y.sum()) == 0:
        return _undefined("no_positive")
    _t, tps, fps = binary_clf_curve(y, s)
    return {"value": average_precision(tps, fps, float(tps[-1]))}


def auroc_value(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y, s = _as_arrays(y_true, scores)
    if int(y.sum()) == 0:
        return _undefined("no_positive")
    if int(y.size - y.sum()) == 0:
        return _undefined("no_negative")
    _t, tps, fps = binary_clf_curve(y, s)
    return {"value": roc_auc(tps, fps, float(tps[-1]), float(fps[-1]))}


def ece_bin_index(scores: np.ndarray, n_bins: int = ECE_BINS) -> np.ndarray:
    """Bin k in 0..n_bins-2 is [k/n, (k+1)/n); the last bin is [(n-1)/n, 1]. Compared in float64."""
    s = np.asarray(scores, dtype=np.float64)
    _require(bool(np.all(np.isfinite(s))), "ECE probabilities must be finite")
    if not bool(np.all((s >= 0.0) & (s <= 1.0))):
        raise ValueError("ECE probabilities must lie in [0, 1]")
    edges = np.arange(n_bins + 1, dtype=np.float64) / float(n_bins)
    # side="right": a value equal to edge k lands in bin k (left-closed). 1.0 would give n_bins; clip into the last bin.
    index = np.searchsorted(edges, s, side="right") - 1
    return np.clip(index, 0, n_bins - 1)


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, n_bins: int = ECE_BINS) -> dict[str, Any]:
    """Point-weighted ECE on the positive-class probability; empty bins contribute 0."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    _require(y.ndim == 1 and y.size == s.size, "y_true and scores must be 1-D of equal length")
    if y.size == 0:
        return _undefined("no_points")
    index = ece_bin_index(s, n_bins)
    total = float(y.size)
    ece = 0.0
    bins = []
    for k in range(n_bins):
        members = index == k
        n = int(members.sum())
        if n == 0:
            bins.append({"n": 0})
            continue
        confidence = float(s[members].mean())
        frequency = float(y[members].mean())
        ece += (n / total) * abs(confidence - frequency)
        bins.append({"n": n, "mean_prob": confidence, "positive_rate": frequency})
    return {"value": ece, "n_bins": n_bins, "bins": bins}


def curve_summary(y_true: np.ndarray, scores: np.ndarray, *, fpr_levels=FIXED_FPR_LEVELS) -> dict[str, Any]:
    """AP, AUROC and recall at the fixed FPR levels, with explicit undefined reasons."""
    y, s = _as_arrays(y_true, scores)
    return {
        "n_points": int(y.size),
        "n_positive": int(y.sum()),
        "n_negative": int(y.size - y.sum()),
        "ap": ap_value(y, s),
        "auroc": auroc_value(y, s),
        "recall_at_fpr": {f"{level:.2f}": recall_at_fpr(y, s, level) for level in fpr_levels},
    }


def is_defined(entry: dict[str, Any]) -> bool:
    value = entry.get("value")
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))
