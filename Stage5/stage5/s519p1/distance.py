from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from stage5.geometry.frame_geometry import group_by_frame

from . import stats

# ----------------------------------------------------------------------------
# S5-19.1 auxiliary distances (Policy 6.1, 6.2, 6.4; report 7.2).
#
# Point sets of frame f: G_f = valid & label 1; P_f = valid (label 0 / 1) & pred_label 1. Ignore / invalid
# points are in neither; a predicted positive on them is counted apart. Distances are raw-frame pixels (S5-17
# CropTransform), within one frame only, to the union of the frame's positive points.
#
# Frame states per condition: S11 (G and P), S10 (G only), S01 (P only), S00 (neither).
#
# Main paired comparison: the common frames of a video (G present, and P present under BOTH conditions).
# A video without one is undefined, never 0. Beside it, always: the per-condition S11 statistics (auxiliary),
# the uncovered GT points (S10), the state transitions C0 -> C1-1, and the secondary coverage within the
# existing near radius (0.1 x _gt_scale, '<=' as in metrics.fp_spatial_classes), whose denominator is every
# GT point of a frame with a defined scale (S10 points count as not covered).
#
# Consistency with the existing classes is checked on the FP subset only (valid, label 0, predicted), with
# gt_scale_undefined included; the S01 predicted points must equal gt_absent_frame.
#
# Nearest-neighbour kernel, temporary memory (Policy 6.4): a block of m source x t target points holds the
# difference (16 mt bytes, squared in place) and the squared distance (8 mt bytes) plus an O(m) reduction;
# 40 bytes per pair is the safe bound, and a block holds at most 2^20 pairs (40 MiB < 64 MB). t = min(n_target,
# 2^20), m = max(1, floor(2^20 / t)); both sides are split and the minimum is updated per target chunk. The
# block size is checked before the arrays are made. Empty sets are handled BEFORE the block shape is computed
# (no division by a zero target count). 64 MB bounds the kernel's temporaries, not the process RSS.
# ----------------------------------------------------------------------------

MAX_PAIRS_PER_BLOCK = 1 << 20
BYTES_PER_PAIR_BOUND = 40
TEMPORARY_BUDGET_BYTES = 64_000_000
assert MAX_PAIRS_PER_BLOCK * BYTES_PER_PAIR_BOUND <= TEMPORARY_BUDGET_BYTES
NEAR_FACTOR = 0.1                 # metrics.FP_NEAR_FACTOR, restated so that a change there is noticed by a check
STATES = ("S11", "S10", "S01", "S00")
CONDITIONS = ("C0", "C1-1")
POINT_STATISTICS = ("median", "q75", "q90", "q95", "mean")
DIRECTIONS = ("pred_to_gt", "gt_to_pred")
FP_CLASSES = ("n_gt_near", "n_gt_frame_far", "n_gt_absent_frame", "n_gt_scale_undefined")


class DistanceBudgetError(ValueError):
    """A block would exceed the fixed pair budget; nothing was allocated."""


class DistanceConsistencyError(ValueError):
    """The recomputed FP classes disagree with the existing record: a check failure, not a missing value."""


# ----------------------------------------------------------------------------
# kernel
# ----------------------------------------------------------------------------


def block_shape(n_source: int, n_target: int, max_pairs: int = MAX_PAIRS_PER_BLOCK) -> tuple[int, int]:
    """(m, t) with m * t <= max_pairs. Both counts must be positive: empty sets are the caller's case."""
    if n_source <= 0 or n_target <= 0:
        raise ValueError("an empty point set has no block shape; handle it before the kernel")
    if max_pairs < 1:
        raise DistanceBudgetError("the pair budget must be at least 1")
    t = min(int(n_target), int(max_pairs))
    m = min(max(1, int(max_pairs) // t), int(n_source))
    if m * t > max_pairs:
        raise DistanceBudgetError("the block shape exceeds the pair budget")
    return m, t


def nearest_distance(source: np.ndarray, target: np.ndarray, *, max_pairs: int = MAX_PAIRS_PER_BLOCK
                     ) -> np.ndarray:
    """Euclidean distance from every source point to its nearest target point (float64, exact differences)."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target must be [N, D] arrays of one dimension D")
    if source.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if target.shape[0] == 0:
        raise ValueError("no target point: the distance is undefined, not computed")
    m, t = block_shape(source.shape[0], target.shape[0], max_pairs)
    best = np.full(source.shape[0], np.inf, dtype=np.float64)
    for t0 in range(0, target.shape[0], t):
        chunk_t = target[t0:t0 + t]
        for s0 in range(0, source.shape[0], m):
            chunk_s = source[s0:s0 + m]
            if chunk_s.shape[0] * chunk_t.shape[0] > max_pairs:
                raise DistanceBudgetError("a block exceeds the pair budget")
            diff = chunk_s[:, None, :] - chunk_t[None, :, :]
            np.square(diff, out=diff)
            squared = diff.sum(axis=2)
            del diff
            view = best[s0:s0 + m]
            np.minimum(view, squared.min(axis=1), out=view)
            del squared
    return np.sqrt(best)


def point_statistics(values: np.ndarray) -> dict[str, float | None]:
    """median, q75, q90, q95 (linear, type 7) and mean of one video's pooled point distances."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {name: None for name in POINT_STATISTICS}
    q = np.quantile(values, [0.5, 0.75, 0.90, 0.95])
    return {"median": float(q[0]), "q75": float(q[1]), "q90": float(q[2]), "q95": float(q[3]),
            "mean": float(values.mean())}


# ----------------------------------------------------------------------------
# one video, one (C0, C1-1) pair
# ----------------------------------------------------------------------------


def _state(has_gt: bool, has_pred: bool) -> str:
    return ("S1" if has_gt else "S0") + ("1" if has_pred else "0")


def analyze_video(*, frame_order: np.ndarray, point_label: np.ndarray, valid_mask: np.ndarray, raw_xy: np.ndarray,
                  pred: Mapping[str, np.ndarray], scale: Mapping[int, float | None], universe: Sequence[int],
                  max_pairs: int = MAX_PAIRS_PER_BLOCK) -> dict[str, Any]:
    """Per-condition states, distances, coverage and FP classes, and the common-frame paired values."""
    frames = np.asarray(frame_order, dtype=np.int64)
    label = np.asarray(point_label)
    valid = np.asarray(valid_mask, dtype=bool) & (label != -1)
    xy = np.asarray(raw_xy, dtype=np.float64)
    n = frames.shape[0]
    if label.shape != (n,) or valid.shape != (n,) or xy.shape != (n, 2):
        raise ValueError("per-point arrays of the video do not align")
    if set(pred) != set(CONDITIONS):
        raise ValueError("a pair needs exactly the C0 and C1-1 predictions")
    gt = valid & (label == 1)
    gt_groups = group_by_frame(frames, gt)
    universe = [int(f) for f in universe]
    if set(int(f) for f in np.unique(frames)) != set(universe):
        raise ValueError("the frame universe is not the frames of the points")
    for frame in gt_groups:
        if frame not in scale:
            raise ValueError("a GT frame has no scale entry (undefined must be explicit None)")

    per: dict[str, Any] = {}
    states: dict[str, dict[int, str]] = {}
    frame_distances: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for condition in CONDITIONS:
        mask = np.asarray(pred[condition], dtype=bool)
        if mask.shape != (n,):
            raise ValueError("a prediction mask does not align with the points")
        positive = valid & mask
        fp = positive & (label == 0)
        p_groups = group_by_frame(frames, positive)
        states[condition] = {f: _state(f in gt_groups, f in p_groups) for f in universe}
        distances: dict[int, dict[str, np.ndarray]] = {}
        fp_counts = {name: 0 for name in FP_CLASSES}
        covered = coverage_denominator = 0
        uncovered_points = uncovered_frames = 0
        scale_undefined_frames = scale_undefined_points = 0
        s01_points = 0
        for f in universe:
            g, p = gt_groups.get(f), p_groups.get(f)
            if g is None:
                if p is not None:
                    s01_points += int(p.size)
                    fp_counts["n_gt_absent_frame"] += int(fp[p].sum())
                continue
            frame_scale = scale[f]
            if frame_scale is None:
                scale_undefined_frames += 1
                scale_undefined_points += int(g.size)
            if p is None:                                   # S10: every GT point is uncovered
                uncovered_frames += 1
                uncovered_points += int(g.size)
                if frame_scale is not None:
                    coverage_denominator += int(g.size)
                continue
            d_pg = nearest_distance(xy[p], xy[g], max_pairs=max_pairs)
            d_gp = nearest_distance(xy[g], xy[p], max_pairs=max_pairs)
            distances[f] = {"pred_to_gt": d_pg, "gt_to_pred": d_gp,
                            "scale": None if frame_scale is None else float(frame_scale)}
            fp_in_frame = fp[p]
            if frame_scale is None:
                fp_counts["n_gt_scale_undefined"] += int(fp_in_frame.sum())
            else:
                radius = NEAR_FACTOR * float(frame_scale)
                near = d_pg[fp_in_frame] <= radius
                fp_counts["n_gt_near"] += int(near.sum())
                fp_counts["n_gt_frame_far"] += int((~near).sum())
                coverage_denominator += int(g.size)
                covered += int((d_gp <= radius).sum())
        frame_distances[condition] = distances
        state_counts = {s: sum(1 for v in states[condition].values() if v == s) for s in STATES}
        per[condition] = {
            "frames": state_counts,
            "n_pred_valid": int(positive.sum()),
            "n_pred_ignore": int((mask & ~valid).sum()),
            "n_fp": int(fp.sum()),
            "fp_classes": fp_counts,
            "s01_pred_points": s01_points,
            "gt_frames": len(gt_groups),
            "gt_points": int(gt.sum()),
            "uncovered": {"frames": uncovered_frames, "points": uncovered_points},
            "coverage": {"covered": covered, "denominator": coverage_denominator,
                         "rate": stats.ratio(covered, coverage_denominator),
                         "scale_undefined_frames": scale_undefined_frames,
                         "scale_undefined_points": scale_undefined_points},
            "all_s11": _pooled(distances, list(distances)),
        }
        if sum(fp_counts.values()) != per[condition]["n_fp"]:
            raise DistanceConsistencyError("the FP classes do not partition the FP points")
        if s01_points != fp_counts["n_gt_absent_frame"]:
            raise DistanceConsistencyError("S01 predicted points differ from gt_absent_frame")

    common = [f for f in universe if states["C0"][f] == "S11" and states["C1-1"][f] == "S11"]
    transitions = {a: {b: 0 for b in STATES} for a in STATES}
    for f in universe:
        transitions[states["C0"][f]][states["C1-1"][f]] += 1
    common_stats = {c: _pooled(frame_distances[c], common) for c in CONDITIONS}
    paired = {}
    for key in _metric_keys():
        a = _lookup(common_stats["C1-1"], key)
        b = _lookup(common_stats["C0"], key)
        paired[metric_name(key)] = stats.difference(a, b)
    for c in CONDITIONS:
        per[c]["common"] = common_stats[c]
    return {"conditions": per, "common_frames": len(common), "transitions": transitions, "paired_common": paired,
            "paired_secondary": {
                "uncovered_points": per["C1-1"]["uncovered"]["points"] - per["C0"]["uncovered"]["points"],
                "coverage_rate": stats.difference(per["C1-1"]["coverage"]["rate"], per["C0"]["coverage"]["rate"]),
                "n_pred_valid": per["C1-1"]["n_pred_valid"] - per["C0"]["n_pred_valid"],
            }}


def _pooled(distances: Mapping[int, Mapping[str, Any]], frames: Sequence[int]) -> dict[str, Any]:
    """Point-pooled statistics over the given frames, raw px and normalized by each frame's own scale."""
    out: dict[str, Any] = {"frames": len(frames)}
    for direction in DIRECTIONS:
        raw = [distances[f][direction] for f in frames]
        normalized = [distances[f][direction] / distances[f]["scale"] for f in frames
                      if distances[f]["scale"] is not None]
        raw_all = np.concatenate(raw) if raw else np.empty(0)
        norm_all = np.concatenate(normalized) if normalized else np.empty(0)
        out[direction] = {"points": int(raw_all.size), "raw_px": point_statistics(raw_all),
                          "normalized_points": int(norm_all.size),
                          "normalized_frames": len(normalized),
                          "normalized": point_statistics(norm_all)}
    return out


def _metric_keys() -> list[tuple[str, str, str]]:
    return [(d, unit, s) for d in DIRECTIONS for unit in ("raw_px", "normalized") for s in POINT_STATISTICS]


def metric_name(key: tuple[str, str, str]) -> str:
    return "/".join(key)


def _lookup(pooled: Mapping[str, Any], key: tuple[str, str, str]) -> float | None:
    direction, unit, statistic = key
    return pooled[direction][unit][statistic]


def check_fp_classes(recomputed: Mapping[str, int], recorded: Mapping[str, Any]) -> None:
    """The FP subset classes must equal the existing record's (P0) classes exactly."""
    for name in FP_CLASSES:
        if int(recorded[name]) != int(recomputed[name]):
            raise DistanceConsistencyError(f"FP class {name} differs from the existing geometry record")


# ----------------------------------------------------------------------------
# aggregation over the videos of one pair (cell)
# ----------------------------------------------------------------------------


def aggregate_cell(videos: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Shareable aggregates of one cell: no per-video row, no key."""
    records = list(videos.values())
    out: dict[str, Any] = {"videos": len(records),
                           "videos_with_common_frames": sum(1 for r in records if r["common_frames"] > 0),
                           "common_frames": sum(r["common_frames"] for r in records)}
    conditions: dict[str, Any] = {}
    for c in CONDITIONS:
        items = [r["conditions"][c] for r in records]
        covered = sum(i["coverage"]["covered"] for i in items)
        denominator = sum(i["coverage"]["denominator"] for i in items)
        conditions[c] = {
            "frames": {s: sum(i["frames"][s] for i in items) for s in STATES},
            "gt_frames": sum(i["gt_frames"] for i in items),
            "gt_points": sum(i["gt_points"] for i in items),
            "n_pred_valid": sum(i["n_pred_valid"] for i in items),
            "n_pred_ignore": sum(i["n_pred_ignore"] for i in items),
            "fp_classes": {k: sum(i["fp_classes"][k] for i in items) for k in FP_CLASSES},
            "uncovered": {k: sum(i["uncovered"][k] for i in items) for k in ("frames", "points")},
            "coverage_pooled": {"covered": covered, "denominator": denominator,
                                "rate": stats.ratio(covered, denominator),
                                "scale_undefined_frames": sum(i["coverage"]["scale_undefined_frames"] for i in items),
                                "scale_undefined_points": sum(i["coverage"]["scale_undefined_points"] for i in items)},
            # descriptive only: raw px differs in meaning across videos
            "video_values_all_s11": {metric_name(k): stats.describe([_lookup(i["all_s11"], k) for i in items])
                                     for k in _metric_keys()},
            "video_values_common": {metric_name(k): stats.describe([_lookup(i["common"], k) for i in items])
                                    for k in _metric_keys()},
        }
    out["conditions"] = conditions
    out["transitions_c0_to_c1_1"] = {a: {b: sum(r["transitions"][a][b] for r in records) for b in STATES}
                                     for a in STATES}
    out["paired_common"] = {metric_name(k): stats.paired_summary([r["paired_common"][metric_name(k)] for r in records])
                            for k in _metric_keys()}
    out["paired_secondary"] = {name: stats.paired_summary([r["paired_secondary"][name] for r in records])
                               for name in ("uncovered_points", "coverage_rate", "n_pred_valid")}
    out["concentration"] = {name: stats.concentration([r["paired_secondary"][name] for r in records])
                            for name in ("uncovered_points", "n_pred_valid")}
    return out


def seed_mean_summary(per_seed_videos: Mapping[int, Mapping[str, Mapping[str, Any]]], seeds: Sequence[int],
                      keys: Sequence[str], order: Sequence[str]) -> dict[str, Any]:
    """Per video the 3-seed mean of a paired difference (all three seeds or undefined), then its distribution.
    The population is the fixed validation order (report 9.3 S191-R5): a video absent in every seed (empty in all
    cells) stays in n_total as undefined with 0 defined seeds; it is never dropped."""
    if len(set(order)) != len(order):
        raise ValueError("the validation order repeats a video")
    if {alias for videos in per_seed_videos.values() for alias in videos} - set(order):
        raise ValueError("a seed holds a video outside the validation order")
    aliases = list(order)
    out: dict[str, Any] = {}
    for key in keys:
        means, defined_counts = [], {str(k): 0 for k in range(len(seeds) + 1)}
        for alias in aliases:
            values = {seed: _flat(per_seed_videos.get(seed, {}).get(alias), key) for seed in seeds}
            mean, n_defined = stats.seed_mean(values, seeds)
            means.append(mean)
            defined_counts[str(n_defined)] += 1
        out[key] = {**stats.paired_summary(means), "videos_by_defined_seed_count": defined_counts}
    return out


def _flat(record: Mapping[str, Any] | None, key: str) -> float | None:
    if record is None:
        return None
    if key in record["paired_secondary"]:
        return record["paired_secondary"][key]
    return record["paired_common"][key]
