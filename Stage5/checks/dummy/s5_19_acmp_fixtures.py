"""S5-19 S19-4e-5: hand-calculable tables for the A-CMP checks (plan 4). Stdlib only; synthetic values only.

C0 is flat: AP 0.50 in all 20 epochs, Recall@FPR 0.40, Dice / Recall / Precision 0.60, TP0 1 of 17, 18 videos, frame presence
0.80, remote FP 100, per-video absolute error 0.10. `good()` adds AP +0.01, Recall@FPR +0.02 and video AP +0.01, which makes an
adoptable candidate. A case changes one thing. Expected values are literals in the cases, never computed by the functions under
test, and thresholds are written here as Policy numbers, not read from comparison.py.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Sequence

SEEDS = (42, 100, 200)
FIXED = (5, 10, 20)
PRESETS = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
FPR = ("0.01", "0.05", "0.10")
VIDEOS = tuple(range(18))
PARAMETERS = {"C0": 0, **{f"C1-{k}": 100 for k in range(1, 5)}, **{f"C2-{k}": 200 for k in range(1, 5)}}


class FixtureError(RuntimeError):
    """A table could not be built as the case needs it: an error of the fixture, never a result of the rule."""


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def mean_exactly(target: float) -> tuple[float, float, float]:
    """Three values whose mean, as comparison._mean computes it, is exactly `target`. Not every threshold has that with three
    equal values (0.05 does not), so the third may move by a few ulp. No such values is a fixture error."""
    step = target
    for _ in range(9):
        if _mean((target, target, step)) == target:
            return target, target, step
        step = math.nextafter(step, math.inf if _mean((target, target, step)) < target else -math.inf)
    raise FixtureError(f"no three values with mean exactly {target}")


def mean_adjacent(target: float, direction: float) -> tuple[float, float, float]:
    """Three values whose mean, as comparison._mean computes it (fsum, then divided by 3), is the float next to `target` in that
    direction. For a threshold this computation cannot reach, such as 0.05: three times 0.05 gives the float above it, and the next
    sum down gives the float below it. This says nothing of the mathematical mean or of another algorithm. No such values is a
    fixture error; a nearby value is never taken instead."""
    wanted = math.nextafter(target, direction)
    step = target
    for _ in range(9):
        if _mean((target, target, step)) == wanted:
            return target, target, step
        step = math.nextafter(step, direction)
    raise FixtureError(f"no three values with a mean next to {target}")


def just_below(target: float) -> float:
    value = target
    for _ in range(8):
        value = math.nextafter(value, -math.inf)
        if _mean((value, value, value)) < target:
            return value
    raise FixtureError(f"no value just below {target}")


def just_above(target: float) -> float:
    value = target
    for _ in range(8):
        value = math.nextafter(value, math.inf)
        if _mean((value, value, value)) > target:
            return value
    raise FixtureError(f"no value just above {target}")


def _geometry() -> dict[str, Any]:
    return {"status": "ok", "reason": None, "presence_precision": 0.80, "presence_recall": 0.80, "remote_fp": 100,
            "fp_classes": {"n_gt_near": 5, "n_gt_frame_far": 60, "n_gt_absent_frame": 40, "n_gt_scale_undefined": 1,
                           "n_fp": 106, "unclassifiable_rate": 1 / 106},
            "abs_error": {v: 0.10 for v in VIDEOS}}


def _epoch(epoch: int, ap: float) -> dict[str, Any]:
    entry: dict[str, Any] = {"ap": ap}
    if epoch in FIXED:
        entry.update(recall_at_fpr={k: 0.40 for k in FPR}, dice=0.60, recall=0.60, precision=0.60, tp0=1,
                     gt_positive_videos=17, per_video_ap={v: 0.40 + 0.01 * v for v in VIDEOS},
                     per_video_dice={v: 0.50 for v in VIDEOS})
    return entry


def run(preset: str = "C0", *, ap: float = 0.50) -> dict[str, Any]:
    return {"complete": True, "parameters": PARAMETERS[preset], "notes": [], "aux_best": None,
            "epochs": {e: _epoch(e, ap) for e in range(1, 21)}, "geometry": {e: _geometry() for e in FIXED}}


def base(preset: str = "C0") -> dict[int, dict[str, Any]]:
    """Three seeds of the flat table."""
    return {s: run(preset) for s in SEEDS}


def good(preset: str = "C1-1", bump: float = 0.01) -> dict[int, dict[str, Any]]:
    """Adoptable against base(): improved at every fixed epoch, nothing worse."""
    runs = {s: run(preset, ap=0.50 + bump) for s in SEEDS}
    for s in SEEDS:
        for e in FIXED:
            entry = runs[s]["epochs"][e]
            entry["recall_at_fpr"] = {k: 0.40 + 2 * bump for k in FPR}
            entry["per_video_ap"] = {v: 0.40 + 0.01 * v + bump for v in VIDEOS}
    return runs


def table(**candidates: Any) -> dict[str, dict[int, dict[str, Any]]]:
    """All nine conditions; every context equal to C0 (rejected: nothing improved) unless named, as C1_1=good("C1-1")."""
    results = {p: base(p) for p in PRESETS}
    for name, runs in candidates.items():
        results[name.replace("_", "-")] = runs
    return results


def set_ap(runs: dict[int, Any], epoch: int, values: Sequence[float] | float) -> None:
    for i, s in enumerate(SEEDS):
        runs[s]["epochs"][epoch]["ap"] = values if isinstance(values, (int, float)) else values[i]


def set_epoch(runs: dict[int, Any], epoch: int, key: str, values: Any) -> None:
    for i, s in enumerate(SEEDS):
        runs[s]["epochs"][epoch][key] = copy.deepcopy(values[i] if isinstance(values, tuple) else values)


def set_geometry(runs: dict[int, Any], epoch: int, key: str, values: Any) -> None:
    for i, s in enumerate(SEEDS):
        runs[s]["geometry"][epoch][key] = copy.deepcopy(values[i] if isinstance(values, tuple) else values)


def set_recall(runs: dict[int, Any], epoch: int, by_level: dict[str, Any]) -> None:
    for s in SEEDS:
        runs[s]["epochs"][epoch]["recall_at_fpr"] = dict(by_level)


def video_diffs(diffs: Sequence[float]) -> dict[int, float]:
    """Per-video AP of a candidate whose difference to the base table is `diffs`, for all seeds of one epoch."""
    return {v: 0.40 + 0.01 * v + d for v, d in zip(VIDEOS, diffs)}


def missing_run() -> dict[str, Any]:
    """What compare_stage5_s5_19_runs.load_run returns for an absent run directory."""
    return {"complete": False, "parameters": None, "epochs": {}, "geometry": {}, "notes": ["run directory missing"]}


def apply(runs: dict[int, Any], change: Callable[[dict[int, Any]], None]) -> dict[int, Any]:
    change(runs)
    return runs
