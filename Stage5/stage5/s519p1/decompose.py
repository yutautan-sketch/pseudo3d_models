from __future__ import annotations

from typing import Any, Mapping, Sequence

from . import stats

# ----------------------------------------------------------------------------
# S5-19.1 numeric decomposition B (Policy 3.1, 3.2 H0-H2, 6.3). Standard library only.
#
# Per label and validation video, from records that were verified before (h5_metrics.csv counts, the S19-11 P0
# FP distance classes and frame presence, the per-video AP of metrics.json):
#
#   n_pred_valid = TP + FP (argmax positives on supervised points), point recall = TP / (TP + FN),
#   remote FP = gt_frame_far + gt_absent_frame (S5-19 Q4d-1), TP0 = GT positive and TP = 0.
#
# A cell is one (seed, epoch) pair C1-1 vs C0 over the same videos. Differences are C1-1 - C0. Aggregates
# only leave this module through the cell's shared part; the per-video rows and the top-k members stay private.
#
# Scopes are kept apart (report 9.3 S191-R5): `pooled_common_videos` sums the counts over the videos analysed
# under BOTH conditions; `label_overall` is each label's own metrics.json pooled AP / Recall@FPR over the videos
# that label predicted. They are different sets when one condition has an empty_no_window video, so the label
# AP difference is given only when both labels' sets equal the common videos (else None). A label AP is never
# re-read as the AP of another set.
# H0 is examined, not assumed: the co-movement counts are descriptive and decide nothing.
# ----------------------------------------------------------------------------

FP_CLASSES = ("n_gt_near", "n_gt_frame_far", "n_gt_absent_frame", "n_gt_scale_undefined")
PAIRED_METRICS = ("point_recall", "n_pred_valid", "remote_fp", "n_gt_frame_far", "n_gt_absent_frame",
                  "n_gt_near", "n_gt_scale_undefined", "tp", "fn", "fp", "ap")
CONCENTRATION_METRICS = ("remote_fp", "n_pred_valid", "tp")
SEED_MEAN_METRICS = ("point_recall", "n_pred_valid", "remote_fp", "ap")


def video_row(*, counts: Mapping[str, int], fp_classes: Mapping[str, int], presence: Mapping[str, int],
              ap: float | None) -> dict[str, Any]:
    tp, fp, fn = int(counts["tp"]), int(counts["fp"]), int(counts["fn"])
    classes = {name: int(fp_classes[name]) for name in FP_CLASSES}
    if sum(classes.values()) != fp:
        raise ValueError("the FP distance classes do not add up to the FP count of h5_metrics")
    return {"tp": tp, "fp": fp, "fn": fn, "n_pred_valid": tp + fp,
            "point_recall": stats.ratio(tp, tp + fn), "tp0": (tp + fn) > 0 and tp == 0,
            **classes, "remote_fp": classes["n_gt_frame_far"] + classes["n_gt_absent_frame"],
            "presence": {k: int(presence[k]) for k in ("tp", "fp", "fn")}, "ap": ap}


def _pooled(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "n_pred_valid", "remote_fp", *FP_CLASSES)}
    presence = {k: sum(r["presence"][k] for r in rows) for k in ("tp", "fp", "fn")}
    return {**total, "point_recall": stats.ratio(total["tp"], total["tp"] + total["fn"]),
            "point_precision": stats.ratio(total["tp"], total["n_pred_valid"]),
            "remote_share_of_pred_valid": stats.ratio(total["remote_fp"], total["n_pred_valid"]),
            "tp0_videos": sum(1 for r in rows if r["tp0"]), "frame_presence": presence}


def _overall(overall: Mapping[str, Any]) -> dict[str, Any]:
    return {"ap": overall.get("ap"), "recall_at_fpr": dict(overall.get("recall_at_fpr") or {})}


def _co_movement(c0: Sequence[Mapping[str, Any]], c1: Sequence[Mapping[str, Any]], a: str, b: str) -> dict[str, int]:
    out = {"same_sign": 0, "opposite_sign": 0, "either_zero": 0}
    for r0, r1 in zip(c0, c1):
        da, db = r1[a] - r0[a], r1[b] - r0[b]
        if da == 0 or db == 0:
            out["either_zero"] += 1
        elif (da > 0) == (db > 0):
            out["same_sign"] += 1
        else:
            out["opposite_sign"] += 1
    return out


def cell(order: Sequence[str], c0: Mapping[str, Mapping[str, Any]], c1: Mapping[str, Mapping[str, Any]],
         overall: Mapping[str, Mapping[str, Any]], *, overall_same_videos: bool) -> dict[str, Any]:
    """One pair C1-1 vs C0 over the analysed videos (keys in manifest order). Returns private and shared parts.
    `overall` holds each label's own metrics.json pooled values; `overall_same_videos` says whether both labels
    predicted exactly the common videos (decided by the caller from the verified empty sets)."""
    keys = [k for k in order if k in c0 or k in c1]
    if set(c0) != set(c1):
        raise ValueError("the two conditions of a cell analysed different videos")
    rows0, rows1 = [c0[k] for k in keys], [c1[k] for k in keys]
    differences = {m: {k: stats.difference(c1[k][m], c0[k][m]) for k in keys} for m in PAIRED_METRICS}
    ratios = {k: stats.ratio(c1[k]["n_pred_valid"], c0[k]["n_pred_valid"]) for k in keys}
    shared = {
        "videos": len(keys),
        "pooled_common_videos": {"C0": _pooled(rows0), "C1-1": _pooled(rows1)},
        "paired_video": {m: stats.paired_summary(list(differences[m].values())) for m in PAIRED_METRICS},
        "n_pred_valid_video_ratio": stats.describe(list(ratios.values())),
        "concentration": {m: stats.concentration(list(differences[m].values())) for m in CONCENTRATION_METRICS},
        "co_movement": {"n_pred_valid_vs_remote_fp": _co_movement(rows0, rows1, "n_pred_valid", "remote_fp"),
                        "n_pred_valid_vs_tp": _co_movement(rows0, rows1, "n_pred_valid", "tp")},
    }
    p0, p1 = shared["pooled_common_videos"]["C0"], shared["pooled_common_videos"]["C1-1"]
    shared["pooled_ratio_c1_1_over_c0"] = {
        "n_pred_valid": stats.ratio(p1["n_pred_valid"], p0["n_pred_valid"]),
        "remote_fp": stats.ratio(p1["remote_fp"], p0["remote_fp"]),
        "n_gt_frame_far": stats.ratio(p1["n_gt_frame_far"], p0["n_gt_frame_far"]),
        "n_gt_absent_frame": stats.ratio(p1["n_gt_absent_frame"], p0["n_gt_absent_frame"])}
    shared["pooled_difference"] = {"point_recall": stats.difference(p1["point_recall"], p0["point_recall"])}
    o0, o1 = _overall(overall["C0"]), _overall(overall["C1-1"])
    shared["label_overall"] = {"same_videos_as_common": bool(overall_same_videos), "C0": o0, "C1-1": o1,
                               "ap_difference": stats.difference(o1["ap"], o0["ap"]) if overall_same_videos
                               else None}
    private = {"differences": differences, "n_pred_valid_ratio": ratios,
               "top_k": {m: stats.top_k_members(differences[m]) for m in CONCENTRATION_METRICS}}
    return {"shared": shared, "private": private}


def seed_means(per_seed_differences: Mapping[int, Mapping[str, Mapping[str, float | None]]], seeds: Sequence[int],
               order: Sequence[str]) -> dict[str, Any]:
    """Per video the 3-seed mean difference (all seeds finite, else undefined with the defined count)."""
    out: dict[str, Any] = {}
    for metric in SEED_MEAN_METRICS:
        means, counts = [], {str(k): 0 for k in range(len(seeds) + 1)}
        for key in order:
            mean, n = stats.seed_mean({s: (per_seed_differences.get(s) or {}).get(metric, {}).get(key)
                                       for s in seeds}, seeds)
            means.append(mean)
            counts[str(n)] += 1
        out[metric] = {**stats.paired_summary(means), "videos_by_defined_seed_count": counts}
    return out
