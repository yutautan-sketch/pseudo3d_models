from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-3: the torch-free arithmetic of the limited diagnosis D1-D3 (diagnostic plan v5, §13-§15;
# §15 > §14 > §13 > §8-§12). numpy only at import; scipy / scikit-learn are imported inside the two functions
# that need them (D1 neighbours, D2 probes), so the synthetic checks of everything else run anywhere.
#
#   weighted AP / AUROC   one sort per score, then each bootstrap replicate is a weighted cumulative sum with
#                         the video multiplicity as point weight (§14.3). Ties form one threshold (sklearn's
#                         average_precision_score / roc_auc_score with sample_weight give the same values).
#   video bootstrap       videos resampled with replacement; a replicate without a positive or a negative is
#                         redrawn, at most MAX_REDRAW times in total, else the comparison is "not computable".
#                         Paired differences; the control maximum is taken INSIDE each replicate (§13.3).
#   D1 neighbours         the OpenPoints ball query: the FIRST nsample support points in index order within the
#                         radius (not the nearest), self is a candidate but not always selected (§13.2, §14.1).
#   D3                    z = logit(femur) - logit(background); RMS_v and R_v; detection
#                         RMS_v(delta) >= max(10 RMS_v(eps), 1e-3) (§14.4).
# ----------------------------------------------------------------------------

DIAG_SEED = 20261218
BOOT_REPLICATES = 10_000
MAX_REDRAW = 1_000
FAMILY_COMPARISONS = 8                    # 4 positions x 2 ranges, per family (§13.3)
INTERVAL_LEVEL = 0.95
BOUNDARY_AP = 0.005                       # "near the boundary" when an interval end is within this of 0 (§14.3)
PER_CLASS_TRAIN = 256                     # T: stratified, per window and class (§13.3)
EVAL_CAP = 4096                           # E (and E_k for SA2): uniform per window (§13.3)
PROBE_CS = (0.01, 0.1, 1.0, 10.0)
PROBE_FOLDS = 5
NSAMPLE = 32
SA1_RADIUS = 0.1
D1_QUERY_PER_CLASS = 256
D3_RMS_FACTOR = 10.0
D3_RMS_FLOOR = 1e-3
D3_UPPER, D3_LOWER = 0.8, 0.2
QUANTILES = (0.1, 0.5, 0.9)


class DiagError(ValueError):
    """An S19.1-3 diagnostic check failed; the command stops."""


# ----------------------------------------------------------------------------
# sampling (deterministic per window)
# ----------------------------------------------------------------------------


def window_rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]))


def uniform_indices(candidates: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Up to `cap` of the candidate positions, uniformly without replacement, returned sorted."""
    candidates = np.asarray(candidates, dtype=np.int64)
    if candidates.size <= cap:
        return np.sort(candidates)
    return np.sort(rng.choice(candidates, size=cap, replace=False))


def stratified_indices(labels: np.ndarray, supervised: np.ndarray, per_class: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Up to `per_class` supervised positives and as many supervised negatives (each capped separately)."""
    labels = np.asarray(labels)
    supervised = np.asarray(supervised, dtype=bool)
    parts = [uniform_indices(np.flatnonzero(supervised & (labels == c)), per_class, rng) for c in (1, 0)]
    return np.sort(np.concatenate(parts))


# ----------------------------------------------------------------------------
# weighted AP / AUROC on a pre-sorted score
# ----------------------------------------------------------------------------


@dataclass
class Ranked:
    """One score over one point set, sorted once. `group` = video ordinal of each point (bootstrap unit)."""

    order: np.ndarray        # point positions, score descending
    ends: np.ndarray         # last position (in `order`) of each tie block
    positive: np.ndarray     # bool, in sorted order
    group: np.ndarray        # int, in sorted order


def rank(score: np.ndarray, positive: np.ndarray, group: np.ndarray) -> Ranked:
    score = np.asarray(score, dtype=np.float64)
    if score.ndim != 1 or score.shape != np.shape(positive) or score.shape != np.shape(group):
        raise DiagError("score, positive and group must be 1-D arrays of one length")
    if not np.all(np.isfinite(score)):
        raise DiagError("a score is not finite")
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    # an empty set has no threshold at all (report 38.2 DIAG-R2); its AP / AUROC are undefined (None)
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if s.size else np.zeros(0, dtype=np.int64)
    return Ranked(order, ends, np.asarray(positive, dtype=bool)[order], np.asarray(group, dtype=np.int64)[order])


def _weighted_counts(r: Ranked, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    w = np.asarray(weight, dtype=np.float64)[r.group]
    tp = np.cumsum(np.where(r.positive, w, 0.0))[r.ends]
    fp = np.cumsum(np.where(r.positive, 0.0, w))[r.ends]
    return tp, fp, float(tp[-1]) if tp.size else 0.0, float(fp[-1]) if fp.size else 0.0


def weighted_ap(r: Ranked, weight: np.ndarray) -> float | None:
    """AP = sum_k (R_k - R_{k-1}) P_k over tie-block thresholds; `weight` is per group (video). None if no
    positive or no negative carries weight."""
    tp, fp, n_pos, n_neg = _weighted_counts(r, weight)
    if n_pos <= 0 or n_neg <= 0:
        return None
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).tiny)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def weighted_auroc(r: Ranked, weight: np.ndarray) -> float | None:
    tp, fp, n_pos, n_neg = _weighted_counts(r, weight)
    if n_pos <= 0 or n_neg <= 0:
        return None
    dtp, dfp = np.diff(np.r_[0.0, tp]), np.diff(np.r_[0.0, fp])
    above = np.r_[0.0, tp[:-1]]
    return float(np.sum(dfp * (above + 0.5 * dtp)) / (n_pos * n_neg))


# ----------------------------------------------------------------------------
# video bootstrap with paired differences
# ----------------------------------------------------------------------------


def class_weights_per_group(positive: np.ndarray, group: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    positive = np.asarray(positive, dtype=bool)
    group = np.asarray(group, dtype=np.int64)
    pos = np.bincount(group[positive], minlength=n_groups)
    neg = np.bincount(group[~positive], minlength=n_groups)
    return pos, neg


def bootstrap_weights(n_groups: int, pos_per_group: Sequence[np.ndarray], neg_per_group: Sequence[np.ndarray], *,
                      replicates: int = BOOT_REPLICATES, seed: int = DIAG_SEED,
                      max_redraw: int = MAX_REDRAW) -> dict[str, Any]:
    """Multiplicity vectors; a draw is redrawn when ANY of the given point sets loses all positives or all
    negatives. More than `max_redraw` redraws in total -> status 'not_computable' (no weights returned)."""
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    redraws = 0
    while len(out) < replicates:
        weight = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups).astype(np.float64)
        if any(float(weight @ p) <= 0 or float(weight @ q) <= 0 for p, q in zip(pos_per_group, neg_per_group)):
            redraws += 1
            if redraws > max_redraw:
                return {"status": "not_computable", "redraws": redraws, "weights": None}
            continue
        out.append(weight)
    return {"status": "ok", "redraws": redraws, "weights": np.stack(out)}


def interval(values: np.ndarray, *, comparisons: int = FAMILY_COMPARISONS, level: float = INTERVAL_LEVEL
             ) -> dict[str, Any]:
    """Bonferroni-corrected percentile interval (two-sided, alpha / comparisons)."""
    alpha = (1.0 - level) / comparisons
    lo, hi = np.quantile(np.asarray(values, dtype=np.float64), [alpha / 2, 1 - alpha / 2])
    return {"level": 1 - alpha, "lo": float(lo), "hi": float(hi)}


def verdict(iv: Mapping[str, float], *, boundary: float = BOUNDARY_AP) -> dict[str, Any]:
    """above / below / not_detected; independently of that, 'near_boundary' when EITHER end of the interval is
    within `boundary` of 0 (plan §14.3; report 38.2 DIAG-R4: also for an interval that contains 0)."""
    lo, hi = iv["lo"], iv["hi"]
    result = "above" if lo > 0 else ("below" if hi < 0 else "not_detected")
    return {"result": result, "near_boundary": bool(min(abs(lo), abs(hi)) <= boundary)}


def replicate_values(ranked: Ranked, weights: np.ndarray,
                     metric: Callable[[Ranked, np.ndarray], float | None] = weighted_ap) -> np.ndarray:
    """The metric of one score in every replicate (computed once, reused by every comparison)."""
    out = np.empty(len(weights))
    for i, w in enumerate(weights):
        value = metric(ranked, w)
        if value is None:   # cannot happen after bootstrap_weights' class check; kept as a hard stop
            raise DiagError("a replicate lost a class after the redraw check")
        out[i] = value
    return out


def paired_comparison(point_target: float, point_others: Sequence[float], rep_target: np.ndarray,
                      rep_others: Sequence[np.ndarray], *, comparisons: int = FAMILY_COMPARISONS) -> dict[str, Any]:
    """target - max(others), the maximum taken inside each replicate (one other: a plain paired difference)."""
    point = point_target - max(point_others)
    diffs = rep_target - np.max(np.stack(list(rep_others)), axis=0)
    iv = interval(diffs, comparisons=comparisons)
    return {"point": float(point), "interval": iv, **verdict(iv)}


# ----------------------------------------------------------------------------
# D1: ball query as OpenPoints does it, and the GT cross-section
# ----------------------------------------------------------------------------


def ball_first_k(support: np.ndarray, frame: np.ndarray, query_positions: np.ndarray, *, radius: float = SA1_RADIUS,
                 nsample: int = NSAMPLE, tree: Any = None) -> dict[str, np.ndarray]:
    """For each query (a position in `support`): n_in, whether self is among the selected, f_cov, s_cov.

    Selection = the first `nsample` support indices (ascending) with d^2 < r^2, as ball_query_gpu.cu.
    f_cov / s_cov are NaN with a reason code when undefined: 1 = not saturated (n_in < nsample), 2 = single
    frame in the ball, 3 = every in-ball point at the query position."""
    from scipy.spatial import cKDTree

    support = np.asarray(support, dtype=np.float64)
    frame = np.asarray(frame, dtype=np.int64)
    tree = tree if tree is not None else cKDTree(support)
    q = np.asarray(query_positions, dtype=np.int64)
    n = q.size
    n_in = np.zeros(n, dtype=np.int64)
    self_sel = np.zeros(n, dtype=bool)
    f_cov = np.full(n, np.nan)
    s_cov = np.full(n, np.nan)
    f_reason = np.zeros(n, dtype=np.int8)
    s_reason = np.zeros(n, dtype=np.int8)
    for i, position in enumerate(q):
        centre = support[position]
        # strict d < r like the kernel; query_ball_point is inclusive, so the boundary is removed below
        cand = np.asarray(tree.query_ball_point(centre, radius), dtype=np.int64)
        d = np.linalg.norm(support[cand] - centre, axis=1)
        keep = d < radius
        cand, d = cand[keep], d[keep]
        order = np.argsort(cand, kind="mergesort")
        cand, d = cand[order], d[order]
        n_in[i] = cand.size
        chosen = cand[:nsample]
        self_sel[i] = bool(np.any(chosen == position))
        if cand.size < nsample:
            f_reason[i] = s_reason[i] = 1
            continue
        f_all = frame[cand].max() - frame[cand].min()
        if f_all == 0:
            f_reason[i] = 2
        else:
            f_cov[i] = (frame[chosen].max() - frame[chosen].min()) / f_all
        s_all = d.max()
        if s_all == 0:
            s_reason[i] = 3
        else:
            s_cov[i] = d[:nsample].max() / s_all
    return {"n_in": n_in, "self_selected": self_sel, "f_cov": f_cov, "s_cov": s_cov,
            "f_reason": f_reason, "s_reason": s_reason}


def gt_extent_per_frame(xyz: np.ndarray, frame: np.ndarray, positive: np.ndarray) -> dict[str, Any]:
    """Max pairwise distance of the GT points of each frame (normalized units). Undefined: < 2 points
    (reason 'fewer_than_two') or all at one position (reason 'single_position')."""
    from scipy.spatial.distance import pdist

    xyz = np.asarray(xyz, dtype=np.float64)
    frame = np.asarray(frame, dtype=np.int64)
    positive = np.asarray(positive, dtype=bool)
    values: list[float] = []
    undefined = {"fewer_than_two": 0, "single_position": 0}
    for f in np.unique(frame[positive]):
        pts = xyz[positive & (frame == f)]
        if len(pts) < 2:
            undefined["fewer_than_two"] += 1
            continue
        if len(pts) > 2000:  # exact max distance lies on the convex hull
            from scipy.spatial import ConvexHull, QhullError
            try:
                pts = pts[ConvexHull(pts).vertices]
            except QhullError:
                pass
        extent = float(pdist(pts).max())
        if extent == 0:
            undefined["single_position"] += 1
            continue
        values.append(extent)
    return {"values": np.asarray(values), "undefined": undefined}


def quantile_summary(values: np.ndarray, undefined: Mapping[str, int] | None = None) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    out: dict[str, Any] = {"n": int(v.size), "undefined": dict(undefined or {})}
    out["quantiles"] = ({f"p{int(q * 100):02d}": float(np.quantile(v, q)) for q in QUANTILES} if v.size else None)
    return out


# ----------------------------------------------------------------------------
# D2: linear probe (standardization inside each fold; C by grouped CV on T only)
# ----------------------------------------------------------------------------


PROBE_MAX_ITER = 2000


def _fit_logistic(x: np.ndarray, y: np.ndarray, c: float, seed: int):
    """One L2 logistic regression; returns (model, converged). Convergence = no ConvergenceWarning and fewer
    iterations than the fixed limit (report 38.2 DIAG-R3: never accepted silently, never retried)."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression(C=c, max_iter=PROBE_MAX_ITER, random_state=seed).fit(x, y)
    warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, bool(not warned and int(np.max(model.n_iter_)) < PROBE_MAX_ITER)


def fit_probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray, *, cs: Sequence[float] = PROBE_CS,
              folds: int = PROBE_FOLDS, seed: int = DIAG_SEED) -> dict[str, Any]:
    """L2 logistic regression. C from grouped (video) k-fold CV on T with AP; each fold standardizes with its
    own training part. The final model is refit on all of T with T's mean / std. Validation is never seen.

    status (report 38.2 DIAG-R3; the folds, Cs and iteration limit are never changed automatically):
      ok              all `folds` folds had both classes on both sides, every fit converged
      too_few_videos  fewer videos than folds;  one_class  T itself lacks a class
      fold_one_class  a fold's training or test side lacks a class (no C is chosen from the remaining folds)
      not_converged   any CV or final fit did not converge
    Only status 'ok' returns a model."""
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupKFold

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)
    base = {"C": None, "cv_ap": {}, "folds_planned": folds, "folds_used": 0, "fold_one_class": 0,
            "not_converged": 0, "model": None}
    if y.size == 0 or len(np.unique(y)) < 2:
        return {**base, "status": "one_class"}
    if len(np.unique(groups)) < folds:
        return {**base, "status": "too_few_videos"}

    def standardize(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std = train.mean(axis=0), train.std(axis=0)
        return mean, np.where(std > 0, std, 1.0)

    scores: dict[float, list[float]] = {c: [] for c in cs}
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(x, y, groups):
        if len(np.unique(y[test_idx])) < 2 or len(np.unique(y[train_idx])) < 2:
            base["fold_one_class"] += 1
            continue
        base["folds_used"] += 1
        mean, std = standardize(x[train_idx])
        xt, xv = (x[train_idx] - mean) / std, (x[test_idx] - mean) / std
        for c in cs:
            model, converged = _fit_logistic(xt, y[train_idx], c, seed)
            base["not_converged"] += int(not converged)
            scores[c].append(float(average_precision_score(y[test_idx], model.decision_function(xv))))
    if base["fold_one_class"]:
        return {**base, "status": "fold_one_class"}
    base["cv_ap"] = {c: float(np.mean(v)) for c, v in scores.items()}
    if base["not_converged"]:
        return {**base, "status": "not_converged"}
    best = max(cs, key=lambda c: (base["cv_ap"][c], -c))   # tie -> the stronger regularization
    mean, std = standardize(x)
    model, converged = _fit_logistic((x - mean) / std, y, best, seed)
    if not converged:
        return {**base, "C": best, "not_converged": 1, "status": "not_converged"}
    return {**base, "status": "ok", "C": best, "mean": mean, "std": std, "model": model}


def probe_score(probe: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    if probe.get("status") != "ok":
        raise DiagError("a probe that did not succeed has no score")
    return probe["model"].decision_function((np.asarray(x, dtype=np.float64) - probe["mean"]) / probe["std"])


# ----------------------------------------------------------------------------
# D3: RMS, R_v and the detection rule
# ----------------------------------------------------------------------------


def d3_video(delta: np.ndarray, eps: np.ndarray) -> dict[str, Any]:
    """delta = z_condition - z_(a), eps = z_(b) - z_(a), both float64 over the video's E points."""
    delta = np.asarray(delta, dtype=np.float64)
    eps = np.asarray(eps, dtype=np.float64)
    if delta.size == 0 or delta.shape != eps.shape:
        raise DiagError("D3 needs equal, non-empty delta and eps")
    rms_d = float(np.sqrt(np.mean(delta ** 2)))
    rms_e = float(np.sqrt(np.mean(eps ** 2)))
    detected = rms_d >= max(D3_RMS_FACTOR * rms_e, D3_RMS_FLOOR)
    out = {"rms_delta": rms_d, "rms_eps": rms_e, "detected": bool(detected), "max_abs_delta": float(np.abs(delta).max()),
           "mean_delta": float(delta.mean()), "r_v": None}
    if detected:
        out["r_v"] = float(1.0 - np.sum((delta - delta.mean()) ** 2) / np.sum(delta ** 2))
    return out


def d3_summary(videos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    r = np.asarray([v["r_v"] for v in videos if v["detected"]], dtype=np.float64)
    summary = quantile_summary(r)
    label = None
    if r.size:
        median = float(np.median(r))
        label = "uniform_shift" if median >= D3_UPPER else ("pointwise" if median <= D3_LOWER else "mixed")
    return {"videos": len(videos), "detected": int(r.size), "not_detected": len(videos) - int(r.size),
            "r_v": summary, "reading": label,
            "rms_delta": quantile_summary(np.asarray([v["rms_delta"] for v in videos])),
            "rms_eps_max": float(max(v["rms_eps"] for v in videos)) if videos else None}


# ----------------------------------------------------------------------------
# shareable payload: numbers, booleans, null and a closed set of strings only
# ----------------------------------------------------------------------------

SHARED_STRINGS = frozenset({
    "ok", "not_computable", "above", "below", "not_detected", "uniform_shift", "pointwise", "mixed",
    "all_frames", "gt_frames", "stem", "sa2", "sa4", "decoder_final", "head", "trained", "random_init",
    "input_only", "coord_only", "intensity", "confidence", "positive", "background", "fewer_than_two",
    "single_position", "not_saturated", "single_frame", "same_position", "own_window", "other_video",
    "repeat", "stopped", "not_run", "empty", "one_class", "redraw_limit", "probe_failed", "too_few_videos",
    "fold_one_class", "not_converged",
})
_KEY = __import__("re").compile(r"^[a-z0-9_]+$")
_TEXT = __import__("re").compile(r"^(?:stage5_s5_19_1_[a-z0-9_]+_v\d+|[0-9a-f]{64}|s5_19_1_[a-z0-9_]+)$")


def check_shareable(payload: Any, *, path: str = "") -> None:
    """Refuse anything that is not an aggregate: unknown strings, non-finite numbers, odd keys."""
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if not isinstance(key, str) or not _KEY.match(key):
                raise DiagError(f"shareable key {key!r} at {path or '/'} is not allowed")
            check_shareable(value, path=f"{path}/{key}")
    elif isinstance(payload, (list, tuple)):
        for i, value in enumerate(payload):
            check_shareable(value, path=f"{path}[{i}]")
    elif isinstance(payload, bool) or payload is None:
        return
    elif isinstance(payload, (int, float)):
        if isinstance(payload, float) and not math.isfinite(payload):
            raise DiagError(f"non-finite number at {path}")
    elif isinstance(payload, str):
        if payload not in SHARED_STRINGS and not _TEXT.match(payload):
            raise DiagError(f"string at {path} is not in the closed set")
    else:
        raise DiagError(f"type {type(payload).__name__} at {path} is not shareable")
