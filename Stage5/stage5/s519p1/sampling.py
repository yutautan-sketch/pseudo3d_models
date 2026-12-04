from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Sequence

from . import stats

# ----------------------------------------------------------------------------
# S5-19.1 visual sample (Policy 3.1, S191-R1; Policy 6.3 for the centre).
#
# Per cell (seed x fixed epoch) the 18 validation videos are ordered by the per-video difference C1-1 - C0 of
# the metric of the epoch's hypothesis:
#
#   epoch 5   point recall   (H1)  negative = worse
#   epoch 10  remote FP      (H2)  positive = worse
#   epoch 20  per-video AP   (H3)  negative = worse
#
# Selection order: the 2 at the worse end, then the 2 at the opposite end, then the 2 unselected candidates
# closest to the median. The median is taken over EVERY finite candidate of the cell (including those already
# chosen at the ends) and does not depend on the selection. Ties are resolved by the validation manifest
# order. The two ends are named "lower_tail" / "upper_tail" and the centre "distribution_center"; the actual
# sign of each difference is recorded apart (improved / worsened / equal), so an end is never called an
# improvement or a deterioration because of its position. A cell with fewer than 6 finite candidates is not
# padded with repeats: the number chosen and the reason are recorded.
#
# The A/B assignment and the display order come from one fixed seed. The plan is hashed before any viewing.
#
# Assignment rule (report 13.2; Policy v4 3.1). `balanced_per_cell_v2` (current): per cell the selected pairs,
# in selection order, are permuted with the seeded generator (cells in sorted order); the first floor(n/2) get
# A = C0, the next floor(n/2) get A = C1-1, and an odd remainder is decided by one more draw. A full cell is 3 / 3
# (9 cells: 27 / 27). The draw uses positions only, never a difference value, and the seed is not searched.
# Then one display order over all pairs is drawn with the same generator. `independent_v1` (the first plan of
# 2026-12-04, kept so that its record can be re-derived) drew A = C0 with probability 1/2 per pair.
# Standard library only.
# ----------------------------------------------------------------------------

SAMPLE_RULE = "s5_19_1_policy_v3_section_3_1"
SAMPLE_SEED = 20261202
PER_CELL = 6
EPOCH_METRIC: dict[int, tuple[str, str]] = {5: ("point_recall", "negative"),
                                            10: ("remote_fp", "positive"),
                                            20: ("ap", "negative")}
LOWER, UPPER, CENTER = "lower_tail", "upper_tail", "distribution_center"
ASSIGNMENT_V1 = "independent_v1"
ASSIGNMENT_V2 = "balanced_per_cell_v2"
ASSIGNMENT_RULE = ASSIGNMENT_V2
SUPERSEDE_REASON = ("report 13.2: A/B balanced per cell before any viewing; the selected pairs are unchanged "
                    "(independent_v1 had given 38 / 16)")


class SamplingError(ValueError):
    pass


def _sign_class(value: float, worse: str) -> str:
    if value == 0:
        return "equal"
    worse_sign = value < 0 if worse == "negative" else value > 0
    return "worsened" if worse_sign else "improved"


def select_cell(candidates: Sequence[tuple[str, float | None]], *, worse: str, per_cell: int = PER_CELL
                ) -> dict[str, Any]:
    """`candidates` are (key, difference) in validation manifest order. Returns the selection and its record."""
    if worse not in ("negative", "positive"):
        raise SamplingError("worse must be 'negative' or 'positive'")
    if per_cell != 6:
        raise SamplingError("the rule fixes 6 per cell (2 + 2 + 2)")
    keys = [key for key, _ in candidates]
    if len(set(keys)) != len(keys):
        raise SamplingError("a candidate key repeats")
    finite = [(order, key, float(value)) for order, (key, value) in enumerate(candidates)
              if stats.finite([value])]
    center = stats.median([value for _, _, value in finite])
    lower = sorted(finite, key=lambda x: (x[2], x[0]))
    upper = sorted(finite, key=lambda x: (-x[2], x[0]))
    worse_end, other_end = ((lower, LOWER), (upper, UPPER)) if worse == "negative" else ((upper, UPPER), (lower, LOWER))
    chosen: list[dict[str, Any]] = []
    taken: set[str] = set()

    def take(ordered, position, count):
        for order, key, value in ordered:
            if count == 0:
                break
            if key in taken:
                continue
            taken.add(key)
            chosen.append({"key": key, "manifest_order": order, "difference": value, "position": position,
                           "sign_class": _sign_class(value, worse)})
            count -= 1

    take(worse_end[0], worse_end[1], 2)
    take(other_end[0], other_end[1], 2)
    if center is not None:
        take(sorted(finite, key=lambda x: (abs(x[2] - center), x[0])), CENTER, 2)
    record = {"n_candidates": len(candidates), "n_finite": len(finite),
              "n_undefined": len(candidates) - len(finite), "median_all_finite": center,
              "n_selected": len(chosen), "expected": per_cell,
              "shortfall_reason": None if len(chosen) == per_cell else "fewer_than_6_finite_candidates",
              "positions": {p: sum(1 for c in chosen if c["position"] == p) for p in (LOWER, UPPER, CENTER)},
              "sign_classes": {s: sum(1 for c in chosen if c["sign_class"] == s)
                               for s in ("improved", "worsened", "equal")}}
    return {"selected": chosen, "record": record}


def _with_a(pair: dict[str, Any], a_is_c0: bool) -> dict[str, Any]:
    return {**pair, "A": "C0" if a_is_c0 else "C1-1", "B": "C1-1" if a_is_c0 else "C0"}


def allocate(pairs: Sequence[dict[str, Any]], *, seed: int = SAMPLE_SEED, rule: str = ASSIGNMENT_RULE
             ) -> list[dict[str, Any]]:
    """A/B assignment, then one shuffled display order; deterministic for the seed, the rule and the pair order."""
    rng = random.Random(seed)
    if rule == ASSIGNMENT_V1:
        assigned = [_with_a(pair, rng.random() < 0.5) for pair in pairs]
    elif rule == ASSIGNMENT_V2:
        keys = [(p["cell"], p["key"]) for p in pairs]
        if len(set(keys)) != len(keys):
            raise SamplingError("a pair repeats within a cell")
        a_is_c0: dict[int, bool] = {}
        for cell in sorted({p["cell"] for p in pairs}):
            members = [i for i, p in enumerate(pairs) if p["cell"] == cell]       # selection order
            rng.shuffle(members)
            half = len(members) // 2
            for i in members[:half]:
                a_is_c0[i] = True
            for i in members[half:2 * half]:
                a_is_c0[i] = False
            if len(members) % 2:
                a_is_c0[members[-1]] = rng.random() < 0.5
        assigned = [_with_a(pair, a_is_c0[i]) for i, pair in enumerate(pairs)]
    else:
        raise SamplingError("unknown assignment rule")
    order = list(range(len(assigned)))
    rng.shuffle(order)
    out = []
    for position, index in enumerate(order):
        out.append({**assigned[index], "display_id": f"pair_{position + 1:03d}"})
    return out


def canonical_sha256(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_plan(cells: dict[tuple[int, int], Sequence[tuple[str, float | None]]], *, seed: int = SAMPLE_SEED,
               assignment_rule: str = ASSIGNMENT_RULE) -> dict[str, Any]:
    """cells: (run_seed, epoch) -> candidates in manifest order. Returns the private plan with its own hash."""
    selections: dict[str, Any] = {}
    pairs: list[dict[str, Any]] = []
    for run_seed, epoch in sorted(cells):
        if epoch not in EPOCH_METRIC:
            raise SamplingError(f"epoch {epoch} is not a fixed epoch of the sample")
        metric, worse = EPOCH_METRIC[epoch]
        result = select_cell(cells[(run_seed, epoch)], worse=worse)
        name = f"s{run_seed:03d}_e{epoch:02d}"
        selections[name] = {"metric": metric, "worse": worse, **result["record"]}
        for item in result["selected"]:
            pairs.append({"cell": name, "run_seed": run_seed, "epoch": epoch, "metric": metric, **item})
    allocated = allocate(pairs, seed=seed, rule=assignment_rule)
    plan = {"rule": SAMPLE_RULE, "seed": seed, "per_cell": PER_CELL,
            "epoch_metric": {str(e): {"metric": m, "worse": w} for e, (m, w) in EPOCH_METRIC.items()},
            "cells": selections, "pairs": allocated,
            "n_pairs": len(allocated), "expected_pairs": PER_CELL * len(cells)}
    if assignment_rule != ASSIGNMENT_V1:          # the v1 plan had no such key; keep its hash re-derivable
        plan["assignment_rule"] = assignment_rule
    plan["plan_sha256"] = canonical_sha256(plan)
    return plan


def shared_view(plan: dict[str, Any]) -> dict[str, Any]:
    """Counts only: no key, no difference value, no assignment, no display order."""
    repeats: dict[str, int] = {}
    for pair in plan["pairs"]:
        repeats[pair["key"]] = repeats.get(pair["key"], 0) + 1
    return {"rule": plan["rule"], "seed": plan["seed"], "n_pairs": plan["n_pairs"],
            "expected_pairs": plan["expected_pairs"],
            "cells": {name: {k: v for k, v in cell.items() if k != "median_all_finite"}
                      for name, cell in plan["cells"].items()},
            "videos_selected_once": sum(1 for n in repeats.values() if n == 1),
            "videos_selected_more_than_once": sum(1 for n in repeats.values() if n > 1),
            "assignment_rule": plan.get("assignment_rule", ASSIGNMENT_V1),
            "assignment_counts": {"A_is_C0": sum(1 for p in plan["pairs"] if p["A"] == "C0"),
                                  "A_is_C1-1": sum(1 for p in plan["pairs"] if p["A"] == "C1-1")},
            "assignment_counts_per_cell": {
                name: {"A_is_C0": sum(1 for p in plan["pairs"] if p["cell"] == name and p["A"] == "C0"),
                       "A_is_C1-1": sum(1 for p in plan["pairs"] if p["cell"] == name and p["A"] == "C1-1")}
                for name in plan["cells"]},
            "plan_sha256": plan["plan_sha256"]}
