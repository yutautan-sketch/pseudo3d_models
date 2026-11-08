from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

# ----------------------------------------------------------------------------
# S5-19 S19-4d: comparison and adoption rules (Policy 6.3-6.6), as pure
# functions over plain data (stdlib only; verified by the A-CMP synthetic
# checks of S19-4e before any real result exists).
#
# Input: results[preset][seed] = run result (see RUN_RESULT_KEYS):
#   complete        the run's completion record (run_complete) exists
#   parameters      added parameter count, used only to order candidates (0 for C0). The CLI passes measured["total"] of
#                   module_parameter_counts, which counts s519_context alone
#   epochs[e]       e = 1..20: "ap" (pooled, every epoch); at the fixed epochs also
#                   "recall_at_fpr" {"0.01","0.05","0.10"}, "dice", "recall", "tp0", "gt_positive_videos",
#                   "per_video_ap" {video: value|None}, "per_video_dice" {video: value|None}
#   geometry[e]     fixed epochs only (P0 of the validation table): "presence_precision",
#                   "presence_recall", "remote_fp", "abs_error" {video: |relative error| or None}
# Every comparison uses the UNROUNDED values; None means undefined and is never
# replaced by 0. Each candidate is judged in the Policy 6.6 order: evaluation
# complete -> non-deterioration -> improvement -> degradation hold -> selection.
# ----------------------------------------------------------------------------

SEEDS: tuple[int, ...] = (42, 100, 200)
FIXED_EPOCHS: tuple[int, ...] = (5, 10, 20)
TOTAL_EPOCHS = 20
FPR_KEYS: tuple[str, ...] = ("0.01", "0.05", "0.10")
CONTEXT_PRESETS: tuple[str, ...] = ("C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
PRESETS: tuple[str, ...] = ("C0",) + CONTEXT_PRESETS

AP_IMPROVEMENT = 0.005
RECALL_IMPROVEMENT = 0.01
RECALL_LEVELS_REQUIRED = 2
SEEDS_POSITIVE_REQUIRED = 2
IMPROVED_EPOCHS_REQUIRED = 2
AP_FLOOR = -0.005
DICE_FLOOR = -0.01
POINT_RECALL_FLOOR = -0.01
FRAME_FLOOR = -0.02
REMOTE_FP_RATIO = 1.05
GEOMETRY_MEDIAN_INCREASE = 0.05
TP0_PER_SEED_MAX_INCREASE = 1
DEGRADATION_DROP = 0.005
DEGRADATION_RUN = 3
DEGRADATION_EARLIER = 3
SAME_LEVEL_Q = 0.0025
C2_EXTRA_Q = 0.0025
POSITIONS_DIFFER_NOTE = ("The C1 and C2 representatives sit at different positions: this compares whole configurations "
                         "(method + position), not the method alone.")

# Remote FP (Policy 6.4), fixed by Q4d-1 (report 37.3): P0 FP POINT counts of gt_frame_far + gt_absent_frame.
# gt_near is reported as "FP near GT" and gt_scale_undefined (unclassifiable) is not added; both are reported
# beside the four-class total and the unclassifiable rate (undefined when there is no FP).
REMOTE_FP_CLASSES: tuple[str, ...] = ("n_gt_frame_far", "n_gt_absent_frame")


class ComparisonInputError(ValueError):
    """The comparison input is malformed (not an undefined value: those are carried as None)."""


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _defined(*values: Any) -> bool:
    return all(v is not None and math.isfinite(float(v)) for v in values)


def seed_stats(values: Sequence[float]) -> dict[str, Any]:
    """Policy 6.3: every value, the mean, the sample SD and the range (no identities involved)."""
    values = list(values)
    return {"values": values, "n": len(values), "mean": _mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) >= 2 else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def distribution(values: Sequence[float]) -> dict[str, Any]:
    """Shareable distribution summary (count, quantiles, sign counts) of per-video differences."""
    values = sorted(values)
    if not values:
        return {"n": 0, "min": None, "q1": None, "median": None, "q3": None, "max": None,
                "positive": 0, "negative": 0, "zero": 0}
    q = statistics.quantiles(values, n=4, method="inclusive") if len(values) >= 2 else [values[0]] * 3
    return {"n": len(values), "min": values[0], "q1": q[0], "median": statistics.median(values), "q3": q[2],
            "max": values[-1], "positive": sum(1 for v in values if v > 0),
            "negative": sum(1 for v in values if v < 0), "zero": sum(1 for v in values if v == 0)}


# ---- per-epoch components (candidate a against a base b, usually C0) -----------------------------------------


def paired_video_ap(a: Mapping[int, Any], b: Mapping[int, Any], epoch: int) -> dict[str, Any]:
    """Per video: the 3-seed mean of AP_a - AP_b over the common set (GT-positive, AP defined in all six runs).
    Wins are strictly positive means; ties are not wins. The common set, each excluded video's reason and the
    per-video / per-seed differences are kept for the private record (R4)."""
    keys = set(a[SEEDS[0]]["epochs"][epoch]["per_video_ap"])
    for seed in SEEDS:
        for side in (a, b):
            if set(side[seed]["epochs"][epoch]["per_video_ap"]) != keys:
                raise ComparisonInputError("per-video AP tables cover different videos")
    excluded: dict[Any, list[str]] = {}
    for v in sorted(keys):
        reasons = [f"{name} seed {s}" for name, side in (("candidate", a), ("base", b)) for s in SEEDS
                   if not _defined(side[s]["epochs"][epoch]["per_video_ap"][v])]
        if reasons:
            excluded[v] = reasons
    common = sorted(v for v in keys if v not in excluded)
    per_video = {v: [a[s]["epochs"][epoch]["per_video_ap"][v] - b[s]["epochs"][epoch]["per_video_ap"][v]
                     for s in SEEDS] for v in common}
    diffs = [_mean(per_video[v]) for v in common]
    wins = sum(1 for d in diffs if d > 0)
    per_seed = {s: distribution([per_video[v][i] for v in common]) for i, s in enumerate(SEEDS)}
    return {"n_common": len(common), "n_excluded": len(excluded), "wins": wins,
            "losses": sum(1 for d in diffs if d < 0), "ties": sum(1 for d in diffs if d == 0),
            "median": statistics.median(diffs) if diffs else None,
            "majority_required": len(common) // 2 + 1 if common else None,
            "distribution": distribution(diffs), "per_seed": per_seed,
            "private": {"common": common, "excluded": excluded,
                        "per_video": {v: {"mean_diff": _mean(d), "seed_diffs": d} for v, d in per_video.items()}}}


def improvement(a, b, epoch: int) -> dict[str, Any]:
    """Policy 6.4 'improved fixed epoch': all four conditions; undefined inputs make the epoch undetermined."""
    undefined: list[str] = []
    ap = [a[s]["epochs"][epoch]["ap"] for s in SEEDS], [b[s]["epochs"][epoch]["ap"] for s in SEEDS]
    if not _defined(*ap[0], *ap[1]):
        return {"status": "undetermined", "undefined": ["pooled AP"]}
    seed_diffs = [x - y for x, y in zip(*ap)]
    ap_mean = _mean(seed_diffs)
    recall_means: dict[str, float | None] = {}
    for key in FPR_KEYS:
        values = [(a[s]["epochs"][epoch]["recall_at_fpr"][key], b[s]["epochs"][epoch]["recall_at_fpr"][key])
                  for s in SEEDS]
        recall_means[key] = _mean([x - y for x, y in values]) if all(_defined(x, y) for x, y in values) else None
        if recall_means[key] is None:
            undefined.append(f"recall at FPR {key}")
    paired = paired_video_ap(a, b, epoch)
    if paired["median"] is None:
        undefined.append("paired video AP")
    levels = sum(1 for v in recall_means.values() if v is not None and v >= RECALL_IMPROVEMENT)
    unknown_levels = sum(1 for v in recall_means.values() if v is None)
    positive_seeds = sum(1 for d in seed_diffs if d > 0)  # 0 is not a positive direction
    # True / False on defined values; None when undefined values leave the condition undecided.
    conditions: dict[str, bool | None] = {
        "ap_mean": ap_mean >= AP_IMPROVEMENT,
        "recall_levels": True if levels >= RECALL_LEVELS_REQUIRED else (
            None if levels + unknown_levels >= RECALL_LEVELS_REQUIRED else False),
        "video_ap": None if paired["median"] is None else (
            paired["median"] > 0 and paired["wins"] >= paired["majority_required"]),
        "seed_direction": positive_seeds >= SEEDS_POSITIVE_REQUIRED,
    }
    if any(value is False for value in conditions.values()):
        status = "not_improved"
    elif any(value is None for value in conditions.values()):
        status = "undetermined"
    else:
        status = "improved"
    recall_stats = {}
    for key in FPR_KEYS:
        values = [(a[s]["epochs"][epoch]["recall_at_fpr"][key], b[s]["epochs"][epoch]["recall_at_fpr"][key])
                  for s in SEEDS]
        recall_stats[key] = seed_stats([x - y for x, y in values]) if all(_defined(x, y) for x, y in values) else None
    return {"status": status, "ap_mean_diff": ap_mean, "ap_seed_diffs": seed_diffs,
            "ap_seed_stats": seed_stats(seed_diffs), "recall_seed_stats": recall_stats,
            "positive_seeds": positive_seeds, "recall_mean_diffs": recall_means, "recall_levels": levels,
            "paired_video_ap": paired, "conditions": conditions, "undefined": undefined}


def _macro_on_common(a, b, epoch: int, field: str) -> dict[str, Any]:
    """Macro over the videos defined in all six runs; each excluded video keeps which side / seed was undefined. Tables
    covering different videos are an input inconsistency, apart from a legitimate undefined value (report 170.4 C-3)."""
    keys = set(a[SEEDS[0]]["epochs"][epoch][field])
    for seed in SEEDS:
        for side in (a, b):
            if set(side[seed]["epochs"][epoch][field]) != keys:
                raise ComparisonInputError(f"{field} tables cover different videos")
    excluded: dict[Any, list[str]] = {}
    for v in sorted(keys):
        reasons = [f"{name} seed {s}" for name, side in (("candidate", a), ("base", b)) for s in SEEDS
                   if not _defined(side[s]["epochs"][epoch][field].get(v))]
        if reasons:
            excluded[v] = reasons
    common = sorted(v for v in keys if v not in excluded)
    private = {"common": common, "excluded": excluded}
    if not common:
        return {"n_common": 0, "n_excluded": len(excluded), "mean_diff": None, "private": private}
    diffs = [_mean([a[s]["epochs"][epoch][field][v] for v in common])
             - _mean([b[s]["epochs"][epoch][field][v] for v in common]) for s in SEEDS]
    return {"n_common": len(common), "n_excluded": len(excluded), "seed_stats": seed_stats(diffs),
            "mean_diff": _mean(diffs), "private": private}


def seed_comparison(a, b, epoch: int, key: str, source: str = "epochs") -> dict[str, Any]:
    """Policy 6.3 for one metric: candidate and base values per seed, same-seed differences, and their mean,
    sample SD and range. Any undefined value leaves the differences undefined (never 0)."""
    candidate = [a[s][source][epoch].get(key) for s in SEEDS]
    base = [b[s][source][epoch].get(key) for s in SEEDS]
    defined = all(v is not None for v in candidate + base) and _defined(*candidate, *base)
    diffs = [x - y for x, y in zip(candidate, base)] if defined else None
    return {"candidate": candidate, "base": base, "diffs": diffs,
            "diff_stats": seed_stats(diffs) if diffs is not None else None,
            "mean_diff": _mean(diffs) if diffs is not None else None,
            "undefined": [f"{name} seed {s}" for name, values in (("candidate", candidate), ("base", base))
                          for s, v in zip(SEEDS, values) if v is None or not _defined(v)]}


def geometry_median(a, b, epoch: int) -> dict[str, Any]:
    """P0 |relative error| median increase (Policy 6.4). Every seed is examined first (R3a): per seed the common
    set (defined on both sides), the videos defined for the base but undefined for the candidate (a defined
    failure), those defined only for the candidate, and those undefined on both sides. Overall, in the fixed
    priority: a seed without a common video -> undetermined (any known failure is still recorded); else a lost
    video in any seed -> deteriorated; else the 3-seed mean of the median differences <= 0.05. The order in
    which seeds are listed never changes the result."""
    per_seed: dict[int, dict[str, Any]] = {}
    for s in SEEDS:
        ea, eb = a[s]["geometry"][epoch]["abs_error"], b[s]["geometry"][epoch]["abs_error"]
        if set(ea) != set(eb):
            raise ComparisonInputError("geometry tables cover different videos")
        common = sorted(v for v in eb if eb[v] is not None and ea[v] is not None)
        lost = sorted(v for v in eb if eb[v] is not None and ea[v] is None)
        only_candidate = sorted(v for v in eb if eb[v] is None and ea[v] is not None)
        neither = sorted(v for v in eb if eb[v] is None and ea[v] is None)
        entry = {"n_common": len(common), "n_lost": len(lost), "n_only_candidate": len(only_candidate),
                 "n_neither": len(neither),
                 "private": {"common": common, "lost": lost, "only_candidate": only_candidate, "neither": neither}}
        if common:
            entry["median_increase"] = (statistics.median(ea[v] for v in common)
                                        - statistics.median(eb[v] for v in common))
        per_seed[s] = entry
    no_common = [s for s in SEEDS if not per_seed[s]["n_common"]]
    lost = [s for s in SEEDS if per_seed[s]["n_lost"]]
    if no_common:
        status, reason = "undetermined", "a seed has no video defined on both sides"
    elif lost:
        status, reason = "deteriorated", "defined for the base but undefined for the candidate"
    else:
        status, reason = None, None
    increases = [per_seed[s]["median_increase"] for s in SEEDS if "median_increase" in per_seed[s]]
    result = {"per_seed": {str(s): v for s, v in per_seed.items()}, "seeds_without_common": no_common,
              "seeds_with_lost": lost}
    if len(increases) == len(SEEDS):
        result["seed_increase_stats"] = seed_stats(increases)
        result["mean_increase"] = _mean(increases)
    if status is None:
        status = "not_deteriorated" if result["mean_increase"] <= GEOMETRY_MEDIAN_INCREASE else "deteriorated"
    result.update(status=status, reason=reason)
    return result


def frame_presence(a, b, epoch: int, key: str) -> dict[str, Any]:
    """Frame presence Recall / Precision (Policy 6.4, report 170 K1). Per seed: defined for the base and legitimately
    undefined (None) for the candidate is a lost definition, a failure of this item. Both undefined, undefined for the
    base only, an absent key or a non-finite value is undetermined, never 0 and never a loss. A loss and an
    undetermined seed together stay undetermined with the failure kept. Otherwise the 3-seed mean against the floor."""
    lost, unknown = [], []
    for seed in SEEDS:
        ga, gb = a[seed]["geometry"][epoch], b[seed]["geometry"][epoch]
        if key not in ga or key not in gb:
            unknown.append(seed)
        elif ga[key] is None and gb[key] is not None and _defined(gb[key]):
            lost.append(seed)
        elif ga[key] is None or gb[key] is None or not _defined(ga[key], gb[key]):
            unknown.append(seed)
    comparison = seed_comparison(a, b, epoch, key, "geometry")
    comparison.update(lost_seeds=lost, undetermined_seeds=unknown)
    if unknown:
        ok = None
    elif lost:
        ok = False
    else:
        ok = comparison["mean_diff"] >= FRAME_FLOOR
    return {"ok": ok, "lost": bool(lost), "comparison": comparison}


def tp0_counts(a, b, epoch: int) -> dict[str, Any]:
    """TP0 with its denominator per seed and side (Policy 6.4, report 170.4 C-2). A count outside 0..denominator or
    denominators that differ are an input inconsistency: the GT-positive videos of the fixed set are one number. An
    absent value stays undefined, never 0. `defined` is True when every count and denominator is present."""
    sides = (("candidate", a), ("base", b))
    tp0 = {name: [side[s]["epochs"][epoch].get("tp0") for s in SEEDS] for name, side in sides}
    denominators = {name: [side[s]["epochs"][epoch].get("gt_positive_videos") for s in SEEDS] for name, side in sides}
    every = [*tp0["candidate"], *tp0["base"], *denominators["candidate"], *denominators["base"]]
    for value in every:
        if value is not None and (type(value) is not int or value < 0):
            raise ComparisonInputError("a TP0 count or denominator is not a non-negative integer")
    present = {v for v in [*denominators["candidate"], *denominators["base"]] if v is not None}
    if len(present) > 1:
        raise ComparisonInputError("the TP0 denominators differ between runs of one fixed evaluation set")
    for name in tp0:
        for count, denominator in zip(tp0[name], denominators[name]):
            if count is not None and denominator is not None and count > denominator:
                raise ComparisonInputError("a TP0 count exceeds its denominator")
    return {"tp0": tp0, "denominators": denominators, "defined": all(v is not None for v in every)}


def non_deterioration(a, b, epoch: int) -> dict[str, Any]:
    """Policy 6.4 non-deterioration at one fixed epoch, checked only once every required value is defined
    (Policy 6.6: evaluation first). Status: undetermined (a required value undefined; failed known checks are
    still listed) / deteriorated / ok. A P0 video, or a frame presence value, defined for the base but undefined for
    the candidate is a defined failure (Policy 6.4), not an undefined value."""
    checks: dict[str, Any] = {}
    known_failures: list[str] = []
    comparisons = {key: seed_comparison(a, b, epoch, key) for key in ("dice", "recall", "precision")}
    dice = comparisons["dice"]["mean_diff"]
    checks["pooled_dice"] = None if dice is None else dice >= DICE_FLOOR
    macro = _macro_on_common(a, b, epoch, "per_video_dice")
    checks["macro_dice"] = None if macro["mean_diff"] is None else macro["mean_diff"] >= DICE_FLOOR
    recall = comparisons["recall"]["mean_diff"]
    checks["point_recall"] = None if recall is None else recall >= POINT_RECALL_FLOOR
    # Point Precision is a required report item, never a rejection condition on its own (Policy 6.4).
    counts = tp0_counts(a, b, epoch)
    tp0 = list(zip(counts["tp0"]["candidate"], counts["tp0"]["base"]))
    if counts["defined"]:
        checks["tp0"] = (_mean([x for x, _ in tp0]) <= _mean([y for _, y in tp0])
                         and all(x - y <= TP0_PER_SEED_MAX_INCREASE for x, y in tp0))
    else:
        checks["tp0"] = None
    frame_results = {key: frame_presence(a, b, epoch, key) for key in ("presence_recall", "presence_precision")}
    frame_cmp = {key: value["comparison"] for key, value in frame_results.items()}
    for key, value in frame_results.items():
        checks[f"frame_{key}"] = value["ok"]
        if value["lost"] and value["ok"] is None:   # lost in one seed, undetermined in another: the failure is kept
            known_failures.append(f"frame_{key}")
    fp = [(a[s]["geometry"][epoch]["remote_fp"], b[s]["geometry"][epoch]["remote_fp"]) for s in SEEDS]
    if all(type(x) is int and type(y) is int for x, y in fp):
        base = _mean([y for _, y in fp])
        cand = _mean([x for x, _ in fp])
        checks["remote_fp"] = cand == 0 if base == 0 else cand <= REMOTE_FP_RATIO * base
    else:
        checks["remote_fp"] = None
    geometry = geometry_median(a, b, epoch)
    checks["p0_geometry"] = {"not_deteriorated": True, "deteriorated": False}.get(geometry["status"])
    failed = sorted({*(k for k, v in checks.items() if v is False), *known_failures})
    undefined = sorted(k for k, v in checks.items() if v is None)
    status = "undetermined" if undefined else ("deteriorated" if failed else "ok")
    fp_classes = {side: [x[side_i]["geometry"][epoch].get("fp_classes") for x in ((a[s], b[s]) for s in SEEDS)]
                  for side_i, side in enumerate(("candidate", "base"))}
    tp0_cmp = {"candidate": [x for x, _ in tp0], "base": [y for _, y in tp0], "denominators": counts["denominators"],
               "diffs": [x - y for x, y in tp0] if checks["tp0"] is not None else None}
    if tp0_cmp["diffs"] is not None:
        tp0_cmp["diff_stats"] = seed_stats(tp0_cmp["diffs"])
    fp_cmp = {"candidate": [x for x, _ in fp], "base": [y for _, y in fp],
              "diffs": [x - y for x, y in fp] if checks["remote_fp"] is not None else None}
    if fp_cmp["diffs"] is not None:
        fp_cmp.update(diff_stats=seed_stats(fp_cmp["diffs"]), candidate_mean=_mean(fp_cmp["candidate"]),
                      base_mean=_mean(fp_cmp["base"]))
    return {"status": status, "checks": checks, "failed": failed, "undefined": undefined,
            "values": {"pooled_dice": comparisons["dice"], "macro_dice": macro,
                       "point_recall": comparisons["recall"], "point_precision_reported": comparisons["precision"],
                       "tp0": tp0_cmp, "frame": frame_cmp, "remote_fp": fp_cmp, "fp_classes": fp_classes,
                       "geometry": geometry}}


# ---- degradation (Policy 6.5) ------------------------------------------------------------------------------


def degradation_onset(aps: Sequence[float]) -> int | None:
    """First epoch of the first run of 3 consecutive epochs whose AP is >= 0.005 below the best of all EARLIER
    epochs. None when not observed."""
    best = None
    streak_start, streak = None, 0
    for index, ap in enumerate(aps, start=1):
        degraded = best is not None and ap <= best - DEGRADATION_DROP
        if degraded:
            streak_start = index if streak == 0 else streak_start
            streak += 1
            if streak >= DEGRADATION_RUN:
                return streak_start
        else:
            streak = 0
        best = ap if best is None else max(best, ap)
    return None


def degradation_hold(candidate, base) -> dict[str, Any]:
    """Policy 6.6 table: hold if, for any seed, both observed and the candidate starts >= 3 epochs earlier, or
    only the candidate is observed."""
    per_seed = {}
    hold = False
    for s in SEEDS:
        onset_c = degradation_onset([candidate[s]["epochs"][e]["ap"] for e in range(1, TOTAL_EPOCHS + 1)])
        onset_b = degradation_onset([base[s]["epochs"][e]["ap"] for e in range(1, TOTAL_EPOCHS + 1)])
        if onset_c is not None and onset_b is not None:
            seed_hold = onset_c <= onset_b - DEGRADATION_EARLIER
        else:
            seed_hold = onset_c is not None and onset_b is None
        per_seed[s] = {"candidate_onset": onset_c, "base_onset": onset_b, "hold": seed_hold}
        hold = hold or seed_hold
    return {"hold": hold, "per_seed": per_seed}


# ---- per-candidate decision ----------------------------------------------------------------------------------


def evaluation_complete(run) -> list[str]:
    """Missing pieces of one run (empty = complete): completion record, 20 finite APs, the fixed-epoch metrics, and
    a geometry record whose fixed evaluation set was fully analysed (no input failure, not suspended -- R2)."""
    missing = list(run.get("notes", []))
    if not run.get("complete"):
        missing.append("run not complete")
    epochs = run.get("epochs", {})
    for e in range(1, TOTAL_EPOCHS + 1):
        if not _defined(epochs.get(e, {}).get("ap")):
            missing.append(f"AP epoch {e}")
    for e in FIXED_EPOCHS:
        if "per_video_ap" not in epochs.get(e, {}):
            missing.append(f"fixed-epoch metrics epoch {e}")
        geometry = run.get("geometry", {}).get(e)
        if geometry is None:
            missing.append(f"geometry epoch {e}")
        elif geometry.get("status") != "ok":
            missing.append(f"geometry epoch {e}: {geometry.get('status')} ({geometry.get('reason')})")
    return missing


def q_score(runs) -> float | None:
    """Q of one preset; None (undefined, with no KeyError) while any of its nine fixed-epoch APs is missing (R1)."""
    values = [runs.get(s, {}).get("epochs", {}).get(e, {}).get("ap") for s in SEEDS for e in FIXED_EPOCHS]
    return _mean(values) if all(v is not None for v in values) and _defined(*values) else None


def established(against: Mapping[str, Any]) -> list[str]:
    """Required values still undefined after both rows are complete (Policy 6.6: evaluation first)."""
    undefined = [f"non-deterioration epoch {e}: {name}" for e, nd in against["non_deterioration"].items()
                 for name in nd["undefined"]]
    undefined += [f"improvement epoch {e}: {name}" for e, imp in against["improvement"].items()
                  for name, value in imp.get("conditions", {}).items() if value is None]
    return undefined


def judge_against(a, b) -> dict[str, Any]:
    """Non-deterioration at every fixed epoch, then improvement (>= 2 improved epochs, the rest AP >= -0.005,
    every seed's 3-epoch mean AP difference >= -0.005)."""
    nd = {e: non_deterioration(a, b, e) for e in FIXED_EPOCHS}
    imp = {e: improvement(a, b, e) for e in FIXED_EPOCHS}
    improved = [e for e in FIXED_EPOCHS if imp[e]["status"] == "improved"]
    rest_ok = all(imp[e].get("ap_mean_diff") is not None and imp[e]["ap_mean_diff"] >= AP_FLOOR
                  for e in FIXED_EPOCHS if e not in improved)
    seed_period = {s: _mean([a[s]["epochs"][e]["ap"] - b[s]["epochs"][e]["ap"] for e in FIXED_EPOCHS])
                   for s in SEEDS}
    seeds_ok = all(v >= AP_FLOOR for v in seed_period.values())
    nd_status = ("deteriorated" if any(v["status"] == "deteriorated" for v in nd.values()) else
                 "undetermined" if any(v["status"] == "undetermined" for v in nd.values()) else "ok")
    undetermined_imp = [e for e in FIXED_EPOCHS if imp[e]["status"] == "undetermined"]
    if len(improved) >= IMPROVED_EPOCHS_REQUIRED and rest_ok and seeds_ok:
        imp_status = "improved"
    elif undetermined_imp and len(improved) + len(undetermined_imp) >= IMPROVED_EPOCHS_REQUIRED:
        imp_status = "undetermined"
    else:
        imp_status = "not_improved"
    return {"non_deterioration": nd, "non_deterioration_status": nd_status, "improvement": imp,
            "improved_epochs": improved, "other_epochs_ap_ok": rest_ok, "seed_period_ap_diff": seed_period,
            "seed_period_ok": seeds_ok, "improvement_status": imp_status}


def judge_candidate(preset: str, results) -> dict[str, Any]:
    """Policy 6.6 states: adoptable / rejected / hold / undetermined (in that order of checks)."""
    cand, base = results[preset], results["C0"]
    missing = {f"{p} seed {s}": evaluation_complete(results[p][s]) for p in (preset, "C0") for s in SEEDS}
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        return {"preset": preset, "state": "undetermined", "reason": "evaluation incomplete", "missing": missing}
    against = judge_against(cand, base)
    undefined = established(against)
    if undefined:
        state, reason = "undetermined", "a required value is undefined"
        against["undefined_required"] = undefined
    elif against["non_deterioration_status"] == "deteriorated":
        state, reason = "rejected", "non-deterioration failed"
    elif against["improvement_status"] != "improved":
        state, reason = "rejected", "improvement conditions not met"
    else:
        degradation = degradation_hold(cand, base)
        against["degradation"] = degradation
        state, reason = ("hold", "early degradation to confirm") if degradation["hold"] else ("adoptable", "")
    return {"preset": preset, "state": state, "reason": reason, "q": q_score(cand), "against_c0": against,
            "parameters": cand[SEEDS[0]]["parameters"]}


# ---- selection (Policy 6.5-6.6) ------------------------------------------------------------------------------


def representative(candidates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Same-level set {Q_max - Q < 0.0025} (relative to Q_max only, never chained), then fewest added parameters,
    then the smallest condition number (position k)."""
    if not candidates:
        return None
    q_max = max(c["q"] for c in candidates)
    same = [c for c in candidates if q_max - c["q"] < SAME_LEVEL_Q]
    return min(same, key=lambda c: (c["parameters"], int(c["preset"][-1])))


def c2_extra_effect(c2: str, c1: str, results) -> dict[str, Any]:
    """C2 over the best adoptable C1: dQ >= 0.0025, mean AP difference > 0 at >= 2 fixed epochs, >= 2 seeds with a
    positive period-mean AP difference, and non-deterioration against that C1 at every fixed epoch. The numeric conditions
    alone can decide against C2. Otherwise a required value undefined at any epoch leaves it undetermined, even with a failure
    at another epoch (Policy 6.4; the failure stays in non_deterioration_vs_c1), as against C0 and within one epoch."""
    a, b = results[c2], results[c1]
    dq = q_score(a) - q_score(b)
    epoch_diffs = {e: _mean([a[s]["epochs"][e]["ap"] - b[s]["epochs"][e]["ap"] for s in SEEDS]) for e in FIXED_EPOCHS}
    seed_diffs = {s: _mean([a[s]["epochs"][e]["ap"] - b[s]["epochs"][e]["ap"] for e in FIXED_EPOCHS]) for s in SEEDS}
    nd = {e: non_deterioration(a, b, e) for e in FIXED_EPOCHS}
    numeric = (dq >= C2_EXTRA_Q and sum(1 for d in epoch_diffs.values() if d > 0) >= 2
               and sum(1 for d in seed_diffs.values() if d > 0) >= 2)
    statuses = {e: v["status"] for e, v in nd.items()}
    if not numeric:
        status = "not_satisfied"   # resolving an undefined value could not change this
    elif any(s == "undetermined" for s in statuses.values()):
        status = "undetermined"    # the required non-deterioration against C1 is not established
    elif any(s == "deteriorated" for s in statuses.values()):
        status = "not_satisfied"
    else:
        status = "satisfied"
    return {"c2": c2, "c1": c1, "delta_q": dq, "epoch_ap_diffs": epoch_diffs,
            "seed_period_ap_diffs": seed_diffs, "seed_period_stats": seed_stats(list(seed_diffs.values())),
            "non_deterioration_vs_c1": statuses,
            "undefined_vs_c1": {e: v["undefined"] for e, v in nd.items() if v["undefined"]}, "status": status}


def representative_positions(c1: Mapping[str, Any] | None, c2: Mapping[str, Any] | None) -> dict[str, Any]:
    """Policy 6.5. True / False only when both representatives exist; None means not applicable, not "same position"."""
    if c1 is None or c2 is None:
        return {"representative_positions_differ": None, "representative_positions_note": None}
    differ = c1["preset"][-1] != c2["preset"][-1]
    return {"representative_positions_differ": differ,
            "representative_positions_note": POSITIONS_DIFFER_NOTE if differ else None}


def final_selection(judgements: Mapping[str, dict[str, Any]], results) -> dict[str, Any]:
    """No final winner while any candidate is undetermined (missing / undefined) or held; otherwise C1 / C2
    representatives and the C2-preference rule; no adoptable candidate keeps C0."""
    undetermined = sorted(p for p, j in judgements.items() if j["state"] == "undetermined")
    held = sorted(p for p, j in judgements.items() if j["state"] == "hold")
    if undetermined:
        return {"status": "undetermined", "reason": "a candidate is undetermined", "candidates": undetermined}
    if held:
        return {"status": "pending", "reason": "a held candidate must be resolved first", "candidates": held}
    adoptable = [j for j in judgements.values() if j["state"] == "adoptable"]
    c1 = representative([j for j in adoptable if j["preset"].startswith("C1-")])
    c2 = representative([j for j in adoptable if j["preset"].startswith("C2-")])
    positions = representative_positions(c1, c2)
    if c1 is None and c2 is None:
        return {"status": "selected", "selection": "C0", "reason": "no context met the adoption criteria", **positions}
    if c1 is not None and c2 is not None:
        effect = c2_extra_effect(c2["preset"], c1["preset"], results)
        if effect["status"] == "undetermined":
            return {"status": "undetermined", "reason": "the C2 extra effect over C1 is not established",
                    "c1_representative": c1["preset"], "c2_representative": c2["preset"], "c2_extra_effect": effect,
                    **positions}
        choice = c2["preset"] if effect["status"] == "satisfied" else c1["preset"]
        return {"status": "selected", "selection": choice, "c1_representative": c1["preset"],
                "c2_representative": c2["preset"], "c2_extra_effect": effect, **positions}
    only = c1 or c2
    return {"status": "selected", "selection": only["preset"],
            "c1_representative": c1["preset"] if c1 else None, "c2_representative": c2["preset"] if c2 else None,
            **positions}


def compare_all(results) -> dict[str, Any]:
    """Every context against C0, the Q ranking of the nine conditions, the four same-position C2-k vs C1-k
    comparisons (descriptive) and the final selection."""
    for preset in PRESETS:
        if set(results.get(preset, {})) != set(SEEDS):
            raise ComparisonInputError(f"{preset}: results for seeds {SEEDS} are required (missing runs are "
                                       "passed with complete=False, not left out)")
    judgements = {p: judge_candidate(p, results) for p in CONTEXT_PRESETS}
    incomplete = {f"{p} seed {s}": evaluation_complete(results[p][s]) for p in PRESETS for s in SEEDS}
    incomplete = {k: v for k, v in incomplete.items() if v}
    scores = [(p, q_score(results[p])) for p in PRESETS]
    ranking = sorted(scores, key=lambda item: (item[1] is None, -(item[1] or 0.0), PRESETS.index(item[0])))
    q_computable = all(q is not None for _, q in scores)
    undetermined = sorted(p for p, j in judgements.items() if j["state"] == "undetermined")
    reasons = ([f"incomplete runs: {len(incomplete)}"] if incomplete else []) + \
        ([f"undetermined candidates: {', '.join(undetermined)}"] if undetermined else [])
    # Formal only when every run is complete AND every candidate's required values are established (39.3).
    established_all = not incomplete and not undetermined
    ranking_status = "formal" if established_all else "provisional_descriptive"
    same_position = {}
    for k in range(1, 5):
        c1, c2 = f"C1-{k}", f"C2-{k}"
        complete = not any(evaluation_complete(results[p][s]) for p in (c1, c2) for s in SEEDS)
        same_position[k] = judge_against(results[c2], results[c1]) if complete else {"status": "incomplete"}
    return {"judgements": judgements, "q_ranking_status": ranking_status,
            "status": {"q_computable": q_computable, "all_runs_complete": not incomplete,
                       "all_required_values_established": not undetermined,
                       "formal_comparison_complete": established_all,
                       "not_complete_because": reasons},
            "incomplete_runs": incomplete,
            "q_ranking": [{"preset": p, "q": q, "rank": (i + 1 if q is not None and ranking_status == "formal"
                                                          else None)} for i, (p, q) in enumerate(ranking)],
            "same_position_c2_vs_c1": same_position, "final": final_selection(judgements, results)}
