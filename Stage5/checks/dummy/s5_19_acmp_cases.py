"""S5-19 S19-4e-5: A-CMP-1..11, the comparison and adoption rules on hand-calculable tables (plan 5). Pure functions: no file, no
torch except for select_aux_best's module (A-CMP-11). Both sides of each boundary are checked, with expected values written as
numbers. The rule under test is stage5.s519.comparison, unchanged by these cases."""

from __future__ import annotations

import math
from typing import Any, Callable

import s5_19_acmp_fixtures as fx
from s5_19_v1_support import Registry, close, raises, verdict
from stage5.s519 import comparison as cmp

REGISTRY = Registry()
case = REGISTRY.case
SEEDS, FIXED = fx.SEEDS, fx.FIXED
EPOCH = 5


def dispatch(table: dict[str, Callable[[], Any]]) -> Callable[[Any, str], Any]:
    def run(_shared: Any, condition: str) -> Any:
        return table[condition]()
    return run


def only_false(conditions: dict[str, Any], name: str) -> bool:
    return conditions[name] is False and all(v is True for k, v in conditions.items() if k != name)


def nd(a: Any, b: Any, epoch: int = EPOCH) -> dict[str, Any]:
    return cmp.non_deterioration(a, b, epoch)


def adoptable_judgement(preset: str, q: float, parameters: int | None = None) -> dict[str, Any]:
    return {"preset": preset, "state": "adoptable", "reason": "", "q": q,
            "parameters": fx.PARAMETERS[preset] if parameters is None else parameters}


# ---- A-CMP-1: boundaries -----------------------------------------------------------------------------------------------


def _ap_boundary():
    def at(value: float) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        fx.set_ap(a, EPOCH, value)
        fx.set_ap(b, EPOCH, 0.0)
        return cmp.improvement(a, b, EPOCH)
    exact, below = at(0.005), at(fx.just_below(0.005))
    return verdict({"exact_is_the_threshold": exact["ap_mean_diff"] == 0.005, "at_passes": exact["conditions"]["ap_mean"] is True,
                    "below_fails": below["conditions"]["ap_mean"] is False and below["ap_mean_diff"] < 0.005})


def _recall_boundary():
    def at(value: float) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        fx.set_recall(a, EPOCH, {"0.01": 0.01, "0.05": value, "0.10": 0.0})
        fx.set_recall(b, EPOCH, {"0.01": 0.0, "0.05": 0.0, "0.10": 0.0})
        return cmp.improvement(a, b, EPOCH)
    exact, below = at(0.01), at(fx.just_below(0.01))
    return verdict({"at_counts": exact["recall_levels"] == 2 and exact["conditions"]["recall_levels"] is True,
                    "below_not_counted": below["recall_levels"] == 1 and below["conditions"]["recall_levels"] is False})


def _ap_floor():
    def other(value: float) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        fx.set_ap(a, 20, 0.0)
        fx.set_ap(b, 20, value)
        return cmp.judge_against(a, b)

    def seed(values: tuple[float, ...]) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        for e in FIXED:
            a[42]["epochs"][e]["ap"] = 0.0
        for e, value in zip(FIXED, values):
            b[42]["epochs"][e]["ap"] = value
        return cmp.judge_against(a, b)
    three = fx.mean_exactly(0.005)
    above = fx.just_above(0.005)
    at, under = seed(three), seed((above, above, above))
    return verdict({
        "other_epoch_at_floor": other(0.005)["other_epochs_ap_ok"] is True,
        "other_epoch_below_floor": other(above)["other_epochs_ap_ok"] is False,
        "seed_period_at_floor": at["seed_period_ok"] is True and at["seed_period_ap_diff"][42] == -0.005,
        "seed_period_below_floor": under["seed_period_ok"] is False})


def _dice_floor():
    def pooled(value: float) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_epoch(a, EPOCH, "dice", 0.0)
        fx.set_epoch(b, EPOCH, "dice", value)
        return nd(a, b)["checks"]["pooled_dice"]

    def macro(value: float) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_epoch(a, EPOCH, "per_video_dice", {0: 0.0})
        fx.set_epoch(b, EPOCH, "per_video_dice", {0: value})
        return nd(a, b)["checks"]["macro_dice"]
    above = fx.just_above(0.01)
    return verdict({"pooled_at": pooled(0.01) is True, "pooled_below": pooled(above) is False,
                    "macro_at": macro(0.01) is True, "macro_below": macro(above) is False})


def _frame_floor():
    def at(key: str, value: float) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_geometry(a, EPOCH, key, 0.0)
        fx.set_geometry(b, EPOCH, key, value)
        return nd(a, b)["checks"][f"frame_{key}"]
    above = fx.just_above(0.02)
    return verdict({"recall_at": at("presence_recall", 0.02) is True, "recall_below": at("presence_recall", above) is False,
                    "precision_at": at("presence_precision", 0.02) is True,
                    "precision_below": at("presence_precision", above) is False})


def _remote_fp_boundary():
    def at(values: tuple[int, int, int]) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_geometry(a, EPOCH, "remote_fp", values)
        return nd(a, b)["checks"]["remote_fp"]
    return verdict({"105_passes": at((105, 105, 105)) is True, "over_fails": at((105, 105, 106)) is False})


def _geometry_boundary():
    def at(values: tuple[float, float, float]) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        fx.set_geometry(b, EPOCH, "abs_error", {v: 0.0 for v in fx.VIDEOS})
        for i, s in enumerate(SEEDS):
            a[s]["geometry"][EPOCH]["abs_error"] = {v: values[i] for v in fx.VIDEOS}
        return cmp.geometry_median(a, b, EPOCH)
    # fsum over three values, then divided by 3, does not reach 0.05 (fixtures.mean_adjacent), so the two sides are its neighbouring
    # floats, each compared exactly. Three seeds of 0.05 land on the upper one: they are not "certain to pass". The rule has no
    # tolerance and none is added here.
    below, above = math.nextafter(0.05, -math.inf), math.nextafter(0.05, math.inf)
    within, over = at(fx.mean_adjacent(0.05, -math.inf)), at(fx.mean_adjacent(0.05, math.inf))
    equal_seeds = at((0.05, 0.05, 0.05))
    return verdict({"within_is_the_float_below": within["mean_increase"] == below,
                    "within_passes": within["status"] == "not_deteriorated",
                    "over_is_the_float_above": over["mean_increase"] == above,
                    "over_fails": over["status"] == "deteriorated",
                    "three_seeds_of_0_05_land_above": equal_seeds["mean_increase"] == above
                    and equal_seeds["status"] == "deteriorated"},
                   within=within["mean_increase"], over=over["mean_increase"])


def _q_boundary():
    def chosen(top: float) -> str:
        return cmp.representative([adoptable_judgement("C1-2", top, 200), adoptable_judgement("C1-1", 0.0, 100)])["preset"]
    # Same level means the cheaper C1-1 wins; not the same level leaves the higher Q of C1-2.
    return verdict({"exactly_0_0025_is_not_same_level": chosen(0.0025) == "C1-2",
                    "just_under_is_same_level": chosen(fx.just_below(0.0025)) == "C1-1"})


def _unrounded():
    a, b = fx.good(), fx.base()
    fx.set_ap(b, EPOCH, 0.5)
    fx.set_ap(a, EPOCH, (0.5 + 0.020, 0.5 + 1e-9, 0.5 - 0.004))
    outcome = cmp.improvement(a, b, EPOCH)
    constants = {"AP_IMPROVEMENT": 0.005, "RECALL_IMPROVEMENT": 0.01, "RECALL_LEVELS_REQUIRED": 2, "SEEDS_POSITIVE_REQUIRED": 2,
                 "IMPROVED_EPOCHS_REQUIRED": 2, "AP_FLOOR": -0.005, "DICE_FLOOR": -0.01, "POINT_RECALL_FLOOR": -0.01,
                 "FRAME_FLOOR": -0.02, "REMOTE_FP_RATIO": 1.05, "GEOMETRY_MEDIAN_INCREASE": 0.05,
                 "TP0_PER_SEED_MAX_INCREASE": 1, "DEGRADATION_DROP": 0.005, "DEGRADATION_RUN": 3, "DEGRADATION_EARLIER": 3,
                 "SAME_LEVEL_Q": 0.0025, "C2_EXTRA_Q": 0.0025}
    return verdict({"tiny_difference_kept": outcome["ap_seed_diffs"][1] > 0 and outcome["positive_seeds"] == 2,
                    "constants_are_the_policy_values": all(getattr(cmp, k) == v for k, v in constants.items()),
                    "fixed_epochs_and_seeds": cmp.FIXED_EPOCHS == (5, 10, 20) and cmp.SEEDS == (42, 100, 200)})


case("A-CMP-1")(dispatch({
    "ap_0_005_boundary": _ap_boundary, "recall_0_01_boundary": _recall_boundary, "ap_floor_boundary": _ap_floor,
    "dice_floor_boundary": _dice_floor, "frame_floor_boundary": _frame_floor, "remote_fp_1_05_boundary": _remote_fp_boundary,
    "geometry_0_05_boundary": _geometry_boundary, "q_0_0025_boundary": _q_boundary, "unrounded_values": _unrounded}))


# ---- A-CMP-2: aggregation and seed direction --------------------------------------------------------------------------


def _same_seed_mean():
    """Report 170 ACMP-P1. The mean of equally weighted differences is the same under any pairing, so the difference vector, the
    positive count and the sample SD are what can see a wrong pairing."""
    def improvement(base_values: tuple[float, ...], *, reverse: bool = False) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        fx.set_ap(a, EPOCH, (0.250, 0.500, 0.750))
        fx.set_ap(b, EPOCH, base_values)
        if reverse:
            a = {s: a[s] for s in reversed(SEEDS)}
            b = {s: b[s] for s in reversed(SEEDS)}
        return cmp.improvement(a, b, EPOCH)
    right = improvement((0.125, 0.375, 0.625))
    rotated = improvement((0.375, 0.625, 0.125))
    reordered = improvement((0.125, 0.375, 0.625), reverse=True)
    return verdict({
        "differences": right["ap_seed_diffs"] == [0.125, 0.125, 0.125], "mean": right["ap_mean_diff"] == 0.125,
        "positive_seeds": right["positive_seeds"] == 3, "sample_sd": right["ap_seed_stats"]["sd"] == 0.0,
        "rotated_differences": rotated["ap_seed_diffs"] == [-0.125, -0.125, 0.625],
        "rotated_same_mean": rotated["ap_mean_diff"] == 0.125,
        "rotated_positive_seeds": rotated["positive_seeds"] == 1,
        "rotated_sd": close(rotated["ap_seed_stats"]["sd"], 0.43301270189221935),
        "rotated_direction_fails": rotated["conditions"]["seed_direction"] is False,
        "insertion_order_keeps_the_pairing": reordered["ap_seed_diffs"] == [0.125, 0.125, 0.125]
        and reordered["positive_seeds"] == 3})


def _two_of_three():
    a, b = fx.good(), fx.base()
    fx.set_ap(a, 20, 0.50)                         # epoch 20 is not improved, and not worse
    two = cmp.judge_against(a, b)
    fx.set_ap(a, 10, 0.50)
    one = cmp.judge_against(a, b)
    return verdict({"two_epochs": two["improved_epochs"] == [5, 10] and two["improvement_status"] == "improved",
                    "one_epoch": one["improved_epochs"] == [5] and one["improvement_status"] == "not_improved"})


def _other_epoch_floor():
    a, b = fx.good(), fx.base()
    fx.set_ap(a, 20, 0.49)                         # -0.01 at the remaining epoch; the period mean stays positive
    outcome = cmp.judge_against(a, b)
    return verdict({"two_improved": outcome["improved_epochs"] == [5, 10], "floor_fails": outcome["other_epochs_ap_ok"] is False,
                    "seed_period_ok": outcome["seed_period_ok"] is True, "not_improved": outcome["improvement_status"] == "not_improved"})


def _seed_period_floor():
    a, b = fx.good(), fx.base()
    for e in FIXED:
        fx.set_ap(a, e, (0.48, 0.54, 0.54))        # every epoch improved on average; seed 42 is -0.02 over the period
    outcome = cmp.judge_against(a, b)
    return verdict({"three_improved": outcome["improved_epochs"] == [5, 10, 20], "seed_floor_fails": outcome["seed_period_ok"] is False,
                    "not_improved": outcome["improvement_status"] == "not_improved"})


def _direction(diffs: tuple[float, float, float], *, positive: int, fails: str | None, mean: float) -> Any:
    a, b = fx.good(), fx.base()
    fx.set_ap(b, EPOCH, 0.5)
    fx.set_ap(a, EPOCH, tuple(0.5 + d for d in diffs))
    outcome = cmp.improvement(a, b, EPOCH)
    conditions = outcome["conditions"]
    return verdict({"positive_seeds": outcome["positive_seeds"] == positive, "mean": close(outcome["ap_mean_diff"], mean, 1e-9),
                    "conditions": only_false(conditions, fails) if fails else all(v is True for v in conditions.values()),
                    "status": outcome["status"] == ("not_improved" if fails else "improved")}, conditions=conditions)


case("A-CMP-2")(dispatch({
    "same_seed_mean": _same_seed_mean, "two_of_three_epochs": _two_of_three, "other_epoch_floor": _other_epoch_floor,
    "seed_period_floor": _seed_period_floor,
    "2a_one_positive_seed": lambda: _direction((0.020, -0.001, -0.002), positive=1, fails="seed_direction", mean=0.017 / 3),
    "2b_two_positive_seeds": lambda: _direction((0.010, 0.006, -0.001), positive=2, fails=None, mean=0.005),
    "2c_zero_is_not_positive": lambda: _direction((0.016, 0.0, -0.0001), positive=1, fails="seed_direction", mean=0.0159 / 3),
    "2d_unrounded_positive": lambda: _direction((0.020, 1e-9, -0.004), positive=2, fails=None, mean=0.016000001 / 3),
    "2e_all_positive_mean_short": lambda: _direction((0.004, 0.004, 0.004), positive=3, fails="ap_mean", mean=0.004)}))


# ---- A-CMP-3, 4: per-video AP, Recall levels ---------------------------------------------------------------------------


def _videos(diffs: list[float]) -> dict[str, Any]:
    a, b = fx.good(), fx.base()
    fx.set_epoch(a, EPOCH, "per_video_ap", fx.video_diffs(diffs))
    return cmp.improvement(a, b, EPOCH)


def _median_and_majority():
    # 9 wins, one tie, 8 losses: the median of 18 is (0 + 0.04) / 2 > 0, yet 9 is not a majority. The reverse cannot exist:
    # a majority of strictly positive differences makes the median positive.
    median_only = _videos([-0.01] * 8 + [0.0] + [0.04] * 9)
    both = _videos([-0.01] * 8 + [0.04] * 10)
    neither = _videos([-0.01] * 18)
    paired = median_only["paired_video_ap"]
    return verdict({"median_positive_alone_is_not_enough": close(paired["median"], 0.02, 1e-9) and paired["wins"] == 9
                    and median_only["conditions"]["video_ap"] is False,
                    "both": both["conditions"]["video_ap"] is True, "neither": neither["conditions"]["video_ap"] is False})


def _ties_not_wins():
    paired = _videos([0.0] * 8 + [0.01] * 10)["paired_video_ap"]
    tied = _videos([0.0] * 9 + [0.01] * 9)
    return verdict({"ties_counted_apart": paired["ties"] == 8 and paired["wins"] == 10 and paired["losses"] == 0,
                    "a_tie_is_not_a_win": tied["paired_video_ap"]["wins"] == 9 and tied["conditions"]["video_ap"] is False})


def _eighteen_needs_ten():
    nine, ten = _videos([-0.01] * 9 + [0.04] * 9), _videos([-0.01] * 8 + [0.04] * 10)
    return verdict({"required": nine["paired_video_ap"]["majority_required"] == 10,
                    "nine_is_not_enough": nine["paired_video_ap"]["median"] > 0 and nine["conditions"]["video_ap"] is False,
                    "ten_is_enough": ten["conditions"]["video_ap"] is True})


def _common_set():
    a, b = fx.good(), fx.base()
    table = {v: 0.40 + 0.01 * v + 0.01 for v in fx.VIDEOS}
    a[100]["epochs"][EPOCH]["per_video_ap"] = {**table, 3: None}
    outcome = cmp.paired_video_ap(a, b, EPOCH)
    wider, other = fx.good(), fx.base()
    wider[200]["epochs"][EPOCH]["per_video_ap"] = {**table, 99: 0.5}
    return verdict({"seventeen_common": outcome["n_common"] == 17 and outcome["n_excluded"] == 1,
                    "reason_kept": outcome["private"]["excluded"] == {3: ["candidate seed 100"]},
                    "majority_of_the_common_set": outcome["majority_required"] == 9,
                    "different_tables_refused": raises(cmp.paired_video_ap, cmp.ComparisonInputError, wider, other, EPOCH) is None})


case("A-CMP-3")(dispatch({"median_and_majority": _median_and_majority, "ties_not_wins": _ties_not_wins,
                          "eighteen_needs_ten": _eighteen_needs_ten, "common_set_exclusions": _common_set}))


def _levels():
    def conditions(levels: dict[str, Any]) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_recall(a, EPOCH, levels)
        return cmp.improvement(a, b, EPOCH)["conditions"]["recall_levels"]
    up, flat = 0.42, 0.40
    return verdict({"three": conditions({"0.01": up, "0.05": up, "0.10": up}) is True,
                    "two": conditions({"0.01": up, "0.05": up, "0.10": flat}) is True,
                    "one": conditions({"0.01": up, "0.05": flat, "0.10": flat}) is False,
                    "one_and_undefined_is_open": conditions({"0.01": up, "0.05": None, "0.10": flat}) is None,
                    "none_and_undefined_is_decided": conditions({"0.01": flat, "0.05": None, "0.10": flat}) is False})


case("A-CMP-4")(dispatch({"two_levels_required": _levels}))


# ---- A-CMP-5: non-deterioration --------------------------------------------------------------------------------------


def _pooled_dice():
    a, b = fx.good(), fx.base()
    fx.set_epoch(a, EPOCH, "dice", 0.58)
    failed = nd(a, b)
    fx.set_epoch(a, EPOCH, "dice", 0.595)
    return verdict({"named": failed["failed"] == ["pooled_dice"] and failed["status"] == "deteriorated",
                    "within": nd(a, b)["status"] == "ok"})


def _macro_dice():
    a, b = fx.good(), fx.base()
    fx.set_epoch(a, EPOCH, "per_video_dice", {**{v: 0.50 for v in fx.VIDEOS}, 2: None})
    fx.set_epoch(b, EPOCH, "per_video_dice", {**{v: 0.50 for v in fx.VIDEOS}, 2: 0.0})   # would sink the base if counted
    outcome = nd(a, b)["values"]["macro_dice"]
    wider = fx.good()
    wider[200]["epochs"][EPOCH]["per_video_dice"] = {**{v: 0.50 for v in fx.VIDEOS}, 99: 0.5}
    narrower = fx.good()
    del narrower[100]["epochs"][EPOCH]["per_video_dice"][0]
    base_wider = fx.base()
    base_wider[42]["epochs"][EPOCH]["per_video_dice"][99] = 0.5
    return verdict({
        "common_only": outcome["n_common"] == 17 and outcome["mean_diff"] == 0.0,
        "reason_kept": set(outcome["private"]["excluded"]) == {2}
        and outcome["private"]["excluded"][2] == ["candidate seed 42", "candidate seed 100", "candidate seed 200"],
        "extra_video_in_a_later_seed": raises(nd, cmp.ComparisonInputError, wider, fx.base()) is None,
        "missing_video_in_a_later_seed": raises(nd, cmp.ComparisonInputError, narrower, fx.base()) is None,
        "extra_video_in_the_base": raises(nd, cmp.ComparisonInputError, fx.good(), base_wider) is None})


def _point_recall():
    a, b = fx.good(), fx.base()
    fx.set_epoch(a, EPOCH, "recall", 0.585)
    failed = nd(a, b)["checks"]["point_recall"]
    fx.set_epoch(a, EPOCH, "recall", 0.595)
    return verdict({"below": failed is False, "within": nd(a, b)["checks"]["point_recall"] is True})


def _tp0():
    def check(candidate: tuple[int, int, int], base: tuple[int, int, int] = (1, 1, 1)) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_epoch(a, EPOCH, "tp0", candidate)
        fx.set_epoch(b, EPOCH, "tp0", base)
        return nd(a, b)["checks"]["tp0"]

    def refused(side: str, seed: int, key: str, value: Any) -> bool:
        a, b = fx.good(), fx.base()
        (a if side == "candidate" else b)[seed]["epochs"][EPOCH][key] = value
        return raises(nd, cmp.ComparisonInputError, a, b) is None

    def undefined(key: str) -> bool:
        a, b = fx.good(), fx.base()
        a[100]["epochs"][EPOCH][key] = None
        outcome = nd(a, b)
        return outcome["checks"]["tp0"] is None and "tp0" in outcome["undefined"] and outcome["values"]["tp0"]["diffs"] is None

    values = nd(fx.good(), fx.base())["values"]["tp0"]
    return verdict({
        "unchanged": check((1, 1, 1)) is True, "mean_up": check((2, 1, 1)) is False,
        "mean_same_seed_up_by_two": check((3, 0, 0)) is False, "seed_up_by_one": check((2, 0, 1)) is True,
        "denominator_per_seed_and_side": values["denominators"] == {"candidate": [17, 17, 17], "base": [17, 17, 17]},
        "denominators_differ": refused("candidate", 100, "gt_positive_videos", 16)
        and refused("base", 200, "gt_positive_videos", 16),
        "negative_count": refused("candidate", 42, "tp0", -1), "negative_denominator": refused("base", 42, "gt_positive_videos", -17),
        "over_the_denominator": refused("candidate", 42, "tp0", 18), "bool_count": refused("candidate", 42, "tp0", True),
        "missing_count_is_not_zero": undefined("tp0"), "missing_denominator_is_not_zero": undefined("gt_positive_videos")})


def _frame_presence():
    """Report 170 K1: every row of plan 2.1, for Precision and for Recall, and against C1 as well as against C0."""
    key = "presence_precision"

    def outcome(candidate: Any, base: Any = 0.80, *, drop: str | None = None) -> dict[str, Any]:
        a, b = fx.good(), fx.base()
        fx.set_geometry(a, EPOCH, key, candidate)
        fx.set_geometry(b, EPOCH, key, base)
        if drop == "candidate":
            del a[100]["geometry"][EPOCH][key]
        if drop == "base":
            del b[100]["geometry"][EPOCH][key]
        return nd(a, b)

    def within(value: float) -> Any:
        return outcome(value)["checks"][f"frame_{key}"]

    lost = outcome((None, 0.80, 0.80))
    both = outcome((None, 0.80, 0.80), (None, 0.80, 0.80))
    base_only = outcome(0.80, (None, 0.80, 0.80))
    together = outcome((None, None, 0.80), (0.80, None, 0.80))
    no_key_candidate, no_key_base = outcome(0.80, drop="candidate"), outcome(0.80, drop="base")
    recall_a, recall_b = fx.good(), fx.base()
    fx.set_geometry(recall_a, EPOCH, "presence_recall", (0.80, 0.80, None))
    recall_lost = nd(recall_a, recall_b)

    def against_c1(candidate: Any, base: Any) -> str:
        c2, c1 = fx.good("C2-1", 0.02), fx.good("C1-1")
        fx.set_geometry(c2, EPOCH, key, candidate)
        fx.set_geometry(c1, EPOCH, key, base)
        return cmp.c2_extra_effect("C2-1", "C1-1", {"C2-1": c2, "C1-1": c1})["status"]

    return verdict({
        "floor_inside": within(0.79) is True, "floor_outside": within(0.77) is False,
        "lost_alone_deteriorated": lost["status"] == "deteriorated" and lost["failed"] == [f"frame_{key}"]
        and lost["checks"][f"frame_{key}"] is False,
        "lost_seed_recorded": lost["values"]["frame"][key]["lost_seeds"] == [42],
        "recall_lost_alike": recall_lost["status"] == "deteriorated" and recall_lost["failed"] == ["frame_presence_recall"],
        "both_undefined_undetermined": both["status"] == "undetermined" and both["failed"] == []
        and both["values"]["frame"][key]["undetermined_seeds"] == [42],
        "base_only_undefined_undetermined": base_only["status"] == "undetermined" and base_only["failed"] == [],
        "not_filled_with_zero": both["values"]["frame"][key]["mean_diff"] is None
        and base_only["values"]["frame"][key]["mean_diff"] is None,
        "lost_and_undetermined_keeps_the_failure": together["status"] == "undetermined"
        and together["failed"] == [f"frame_{key}"] and together["undefined"] == [f"frame_{key}"]
        and together["values"]["frame"][key]["lost_seeds"] == [42]
        and together["values"]["frame"][key]["undetermined_seeds"] == [100],
        "absent_key_is_not_a_loss": no_key_candidate["status"] == "undetermined" and no_key_candidate["failed"] == []
        and no_key_base["status"] == "undetermined" and no_key_base["failed"] == [],
        "against_c1_lost": against_c1((None, 0.80, 0.80), 0.80) == "not_satisfied",
        "against_c1_base_only_undefined": against_c1(0.80, (None, 0.80, 0.80)) == "undetermined"})


def _remote_fp():
    a, b = fx.good(), fx.base()
    fx.set_geometry(a, EPOCH, "remote_fp", 200)
    failed = nd(a, b)["checks"]["remote_fp"]
    near = fx.good()
    near_table = {**near[42]["geometry"][EPOCH]["fp_classes"], "n_gt_near": 10000, "n_gt_scale_undefined": 10000}
    fx.set_geometry(near, EPOCH, "fp_classes", near_table)
    return verdict({"over_ratio": failed is False, "classes_are_q4d_1": cmp.REMOTE_FP_CLASSES == ("n_gt_frame_far", "n_gt_absent_frame"),
                    "near_and_unclassified_do_not_count": nd(near, fx.base())["checks"]["remote_fp"] is True})


def _remote_fp_zero():
    def check(candidate: int) -> Any:
        a, b = fx.good(), fx.base()
        fx.set_geometry(a, EPOCH, "remote_fp", candidate)
        fx.set_geometry(b, EPOCH, "remote_fp", 0)
        return nd(a, b)["checks"]["remote_fp"]
    return verdict({"zero_passes": check(0) is True, "one_fails": check(1) is False})


def _geometry_lost():
    a, b = fx.good(), fx.base()
    a[100]["geometry"][EPOCH]["abs_error"] = {**a[100]["geometry"][EPOCH]["abs_error"], 4: None}
    outcome = nd(a, b)
    return verdict({"deteriorated_not_undetermined": outcome["status"] == "deteriorated" and outcome["failed"] == ["p0_geometry"],
                    "lost_counted": outcome["values"]["geometry"]["per_seed"]["100"]["n_lost"] == 1})


def _geometry_order():
    def status(lost_seed: int | None, empty_seed: int | None) -> str:
        a, b = fx.good(), fx.base()
        if lost_seed is not None:
            a[lost_seed]["geometry"][EPOCH]["abs_error"] = {**a[lost_seed]["geometry"][EPOCH]["abs_error"], 4: None}
        if empty_seed is not None:
            a[empty_seed]["geometry"][EPOCH]["abs_error"] = {v: None for v in fx.VIDEOS}
            b[empty_seed]["geometry"][EPOCH]["abs_error"] = {v: None for v in fx.VIDEOS}
        return cmp.geometry_median(a, b, EPOCH)["status"]
    pairs = [(42, 100), (100, 42), (200, 42), (42, 200), (100, 200), (200, 100)]
    return verdict({"no_common_first": {status(x, y) for x, y in pairs} == {"undetermined"},
                    "lost_next": {status(s, None) for s in SEEDS} == {"deteriorated"},
                    "no_common_alone": {status(None, s) for s in SEEDS} == {"undetermined"},
                    "else_the_mean": status(None, None) == "not_deteriorated"})


def _required_undefined():
    a, b = fx.good(), fx.base()
    fx.set_epoch(a, EPOCH, "dice", None)
    fx.set_geometry(a, EPOCH, "remote_fp", 200)
    both = nd(a, b)
    # Report 170 ACMP-P2: a candidate that predicts nothing at all. The frame failure is known, the P0 geometry has no common
    # video, so it stays undetermined with the failure kept, and the final selection does not go on.
    c = fx.good()
    for epoch in FIXED:
        fx.set_geometry(c, epoch, "presence_precision", None)
        fx.set_geometry(c, epoch, "presence_recall", 0.0)
        fx.set_geometry(c, epoch, "abs_error", {v: None for v in fx.VIDEOS})
    nothing = fx.table(C1_1=c, C1_2=fx.good("C1-2"))
    outcome = cmp.compare_all(nothing)
    judged = outcome["judgements"]["C1-1"]
    at_five = judged["against_c0"]["non_deterioration"][EPOCH]
    return verdict({
        "undetermined_first": both["status"] == "undetermined", "failure_still_listed": both["failed"] == ["remote_fp"],
        "undefined_listed": both["undefined"] == ["pooled_dice"],
        "nothing_predicted_undetermined": judged["state"] == "undetermined",
        "nothing_predicted_keeps_the_failures": "frame_presence_precision" in at_five["failed"]
        and "frame_presence_recall" in at_five["failed"] and at_five["undefined"] == ["p0_geometry"],
        "selection_does_not_go_on": outcome["final"]["status"] == "undetermined"
        and outcome["final"]["candidates"] == ["C1-1"]})


def _precision_report_only():
    a, b = fx.good(), fx.base()
    fx.set_epoch(a, EPOCH, "precision", 0.10)
    outcome = nd(a, b)
    return verdict({"no_failure": outcome["status"] == "ok" and "precision" not in outcome["checks"],
                    "reported": close(outcome["values"]["point_precision_reported"]["mean_diff"], -0.50)})


case("A-CMP-5")(dispatch({
    "pooled_dice": _pooled_dice, "macro_dice_common_set": _macro_dice, "point_recall": _point_recall,
    "tp0_mean_and_per_seed": _tp0, "frame_presence": _frame_presence, "remote_fp": _remote_fp,
    "remote_fp_c0_zero": _remote_fp_zero, "geometry_lost_fails": _geometry_lost,
    "geometry_seed_order_invariant": _geometry_order, "required_undefined_with_other_failure": _required_undefined,
    "point_precision_report_only": _precision_report_only}))


# ---- A-CMP-6: missing and undefined ------------------------------------------------------------------------------------


def _undetermined_when(change: Callable[[dict[str, Any]], None], text: str) -> Any:
    results = fx.table(C1_1=fx.good("C1-1"))
    change(results)
    outcome = cmp.compare_all(results)
    judged = outcome["judgements"]["C1-1"]
    missing = [item for items in judged.get("missing", {}).values() for item in items]
    return verdict({"undetermined": judged["state"] == "undetermined" and judged["reason"] == "evaluation incomplete",
                    "reason_kept": any(text in item for item in missing),
                    "final_not_decided": outcome["final"]["status"] == "undetermined"}, missing=missing[:5])


def _missing_run():
    results = fx.table(C1_1=fx.good("C1-1"))
    results["C1-1"][100] = fx.missing_run()
    outcome = cmp.compare_all(results)
    row = next(r for r in outcome["q_ranking"] if r["preset"] == "C1-1")
    return verdict({"undetermined": outcome["judgements"]["C1-1"]["state"] == "undetermined", "q_undefined": row["q"] is None,
                    "listed": "C1-1 seed 100" in outcome["incomplete_runs"], "not_all_q": outcome["status"]["q_computable"] is False})


def _partial_epochs():
    def change(results: dict[str, Any]) -> None:
        run = results["C1-1"][42]
        run["complete"] = False
        run["epochs"] = {e: v for e, v in run["epochs"].items() if e <= 7}
        run["geometry"] = {5: run["geometry"][5]}
    return _undetermined_when(change, "AP epoch 8")


def _missing_fixed():
    def change(results: dict[str, Any]) -> None:
        results["C0"][200]["epochs"][10] = {"ap": 0.50}
    return _undetermined_when(change, "fixed-epoch metrics epoch 10")


def _missing_geometry():
    def change(results: dict[str, Any]) -> None:
        del results["C1-1"][100]["geometry"][20]
    return _undetermined_when(change, "geometry epoch 20")


def _geometry_input_failure():
    def change(results: dict[str, Any]) -> None:
        results["C1-1"][42]["geometry"][5].update(status="input_failure", reason="1 validation video(s) not evaluable")
    return _undetermined_when(change, "input_failure")


def _geometry_suspended():
    def change(results: dict[str, Any]) -> None:
        results["C0"][42]["geometry"][5].update(status="suspended", reason="the validation table is suspended")
    return _undetermined_when(change, "suspended")


def _no_final_winner():
    results = fx.table(C1_1=fx.good("C1-1"), C2_1=fx.good("C2-1", 0.02))
    results["C1-4"][200] = fx.missing_run()
    outcome = cmp.compare_all(results)
    return verdict({"no_winner": outcome["final"]["status"] == "undetermined" and "selection" not in outcome["final"],
                    "provisional": outcome["q_ranking_status"] == "provisional_descriptive",
                    "no_rank": all(r["rank"] is None for r in outcome["q_ranking"]),
                    "adoptable_stay_adoptable": outcome["judgements"]["C1-1"]["state"] == "adoptable"})


case("A-CMP-6")(dispatch({
    "missing_run": _missing_run, "partial_epochs": _partial_epochs, "missing_fixed_epoch": _missing_fixed,
    "missing_geometry": _missing_geometry, "geometry_input_failure": _geometry_input_failure,
    "geometry_suspended": _geometry_suspended, "no_final_winner": _no_final_winner}))


# ---- A-CMP-7: degradation -------------------------------------------------------------------------------------------------


def _aps(*falling_at: tuple[int, int]) -> list[float]:
    """AP 0.50 for 20 epochs, with 0.49 over each (first, last) range (0.01 below the earlier best)."""
    values = [0.50] * 20
    for first, last in falling_at:
        for e in range(first, last + 1):
            values[e - 1] = 0.49
    return values


def _three_consecutive():
    at_drop = [0.50] * 20
    for e in (8, 9, 10):
        at_drop[e - 1] = 0.495
    under = [0.50] * 20
    for e in (8, 9, 10):
        under[e - 1] = 0.4951
    return verdict({"two_not_enough": cmp.degradation_onset(_aps((8, 9))) is None,
                    "three": cmp.degradation_onset(_aps((8, 10))) == 8,
                    "interrupted_starts_again": cmp.degradation_onset(_aps((3, 4), (6, 7), (10, 12))) == 10,
                    "exactly_0_005_counts": cmp.degradation_onset(at_drop) == 8,
                    "less_does_not": cmp.degradation_onset(under) is None,
                    "the_first_epoch_has_no_past": cmp.degradation_onset([0.1] * 20) is None})


def _onset_first():
    rising = [0.50] * 5 + [0.60] * 15        # the best moves up at epoch 6: 0.59 is measured against 0.60
    rising[9:13] = [0.59, 0.59, 0.59, 0.59]
    return verdict({"first_of_the_run": cmp.degradation_onset(_aps((8, 14))) == 8,
                    "against_the_best_so_far": cmp.degradation_onset(rising) == 10})


def _hold(candidate_ap: list[float], base_ap: list[float]) -> dict[str, Any]:
    c, b = fx.base("C1-1"), fx.base()
    for e in range(1, 21):
        fx.set_ap(c, e, candidate_ap[e - 1])
        fx.set_ap(b, e, base_ap[e - 1])
    return cmp.degradation_hold(c, b)


def _both_observed():
    earlier = _hold(_aps((5, 7)), _aps((8, 10)))
    near = _hold(_aps((6, 8)), _aps((8, 10)))
    later = _hold(_aps((12, 14)), _aps((8, 10)))
    one_seed_c, one_seed_b = fx.base("C1-1"), fx.base()
    for e in range(1, 21):
        fx.set_ap(one_seed_b, e, _aps((8, 10))[e - 1])
        one_seed_c[42]["epochs"][e]["ap"] = _aps((5, 7))[e - 1]
        for s in (100, 200):
            one_seed_c[s]["epochs"][e]["ap"] = _aps((8, 10))[e - 1]
    one = cmp.degradation_hold(one_seed_c, one_seed_b)
    return verdict({"3_earlier_holds": earlier["hold"] is True and earlier["per_seed"][42]["candidate_onset"] == 5,
                    "2_earlier_does_not": near["hold"] is False, "later_does_not": later["hold"] is False,
                    "one_seed_is_enough": one["hold"] is True and one["per_seed"][100]["hold"] is False})


def _final_pending():
    held = fx.good("C1-1")
    for s in SEEDS:
        for e in (15, 16, 17):
            held[s]["epochs"][e]["ap"] = 0.40
    results = fx.table(C1_1=held, C2_1=fx.good("C2-1"))
    outcome = cmp.compare_all(results)
    return verdict({"held": outcome["judgements"]["C1-1"]["state"] == "hold", "other_adoptable": outcome["judgements"]["C2-1"]["state"] == "adoptable",
                    "formal_ranking": outcome["q_ranking_status"] == "formal", "pending": outcome["final"]["status"] == "pending",
                    "named": outcome["final"]["candidates"] == ["C1-1"]})


case("A-CMP-7")(dispatch({
    "three_consecutive": _three_consecutive, "onset_first": _onset_first, "both_observed_3_earlier": _both_observed,
    "candidate_only_observed": lambda: verdict({"holds": _hold(_aps((8, 10)), _aps())["hold"] is True}),
    "c0_only_observed": lambda: verdict({"does_not_hold": _hold(_aps(), _aps((8, 10)))["hold"] is False}),
    "neither_observed": lambda: verdict({"does_not_hold": _hold(_aps(), _aps())["hold"] is False}),
    "final_pending_with_formal_ranking": _final_pending}))


# ---- A-CMP-8: Q and the representative ----------------------------------------------------------------------------------


def _q_nine():
    runs = fx.base("C1-1")
    for s in SEEDS:
        for e, value in zip(FIXED, (0.25, 0.50, 0.75)):
            runs[s]["epochs"][e]["ap"] = value
    q = cmp.q_score(runs)
    runs[42]["epochs"][7]["ap"] = 0.99
    same = cmp.q_score(runs)
    runs[42]["epochs"][5]["ap"] = 0.25 + 0.09
    moved = cmp.q_score(runs)
    runs[100]["epochs"][5]["ap"] = None
    return verdict({"mean": q == 0.50, "other_epochs_do_not_count": same == 0.50, "nine_points": close(moved, 0.51),
                    "undefined_without_every_point": cmp.q_score(runs) is None})


def _not_chained():
    candidates = [adoptable_judgement("C1-1", 0.0050, 300), adoptable_judgement("C1-2", 0.0030, 200),
                  adoptable_judgement("C1-3", 0.0010, 100)]
    # 0.0030 is within 0.0025 of the maximum, 0.0010 only of 0.0030: chaining would pick the cheapest, C1-3.
    return verdict({"not_chained": cmp.representative(candidates)["preset"] == "C1-2"})


def _fewest_parameters():
    chosen = cmp.representative([adoptable_judgement("C1-1", 0.505, 200), adoptable_judgement("C1-2", 0.504, 100)])
    return verdict({"cheaper_at_lower_q": chosen["preset"] == "C1-2"})


def _condition_number():
    chosen = cmp.representative([adoptable_judgement("C2-4", 0.505), adoptable_judgement("C2-3", 0.505),
                                 adoptable_judgement("C2-2", 0.504)])
    return verdict({"smaller_number": chosen["preset"] == "C2-2", "empty": cmp.representative([]) is None})


case("A-CMP-8")(dispatch({"q_nine_points": _q_nine, "same_level_not_chained": _not_chained,
                          "fewest_parameters": _fewest_parameters, "condition_number": _condition_number}))


# ---- A-CMP-9, 10: C2 over C1, the final selection ------------------------------------------------------------------------


def _extra_effect():
    results = fx.table(C1_2=fx.good("C1-2"), C2_2=fx.good("C2-2", 0.03))
    outcome = cmp.compare_all(results)
    final = outcome["final"]
    effect = final["c2_extra_effect"]
    return verdict({"selected": final["selection"] == "C2-2", "status": effect["status"] == "satisfied",
                    "delta_q": close(effect["delta_q"], 0.02), "positions_same": final["representative_positions_differ"] is False,
                    "no_note": final["representative_positions_note"] is None})


def _prefers_c1():
    def status(change: Callable[[dict[int, Any]], None]) -> str:
        c2 = fx.good("C2-1", 0.02)
        change(c2)
        return cmp.c2_extra_effect("C2-1", "C1-1", {"C2-1": c2, "C1-1": fx.good("C1-1")})["status"]

    def small_q(c2: dict[int, Any]) -> None:
        for e in FIXED:
            fx.set_ap(c2, e, 0.512)                               # delta Q 0.002

    def one_epoch(c2: dict[int, Any]) -> None:
        for e, value in zip(FIXED, (0.60, 0.50, 0.50)):           # delta Q large, better at epoch 5 only
            fx.set_ap(c2, e, value)

    def one_seed(c2: dict[int, Any]) -> None:
        for e in FIXED:
            fx.set_ap(c2, e, (0.60, 0.50, 0.50))                  # better in seed 42 only

    def worse_than_c1(c2: dict[int, Any]) -> None:
        fx.set_epoch(c2, EPOCH, "dice", 0.57)                     # -0.03 against C1

    results = fx.table(C1_2=fx.good("C1-2"), C2_3=fx.good("C2-3", 0.011))
    final = cmp.compare_all(results)["final"]
    return verdict({"control": status(lambda c2: None) == "satisfied", "delta_q": status(small_q) == "not_satisfied",
                    "epochs": status(one_epoch) == "not_satisfied", "seeds": status(one_seed) == "not_satisfied",
                    "non_deterioration": status(worse_than_c1) == "not_satisfied",
                    "selection_is_c1": final["selection"] == "C1-2" and final["c2_representative"] == "C2-3",
                    "positions_differ": final["representative_positions_differ"] is True,
                    "note_says_configuration": "method + position" in final["representative_positions_note"]})


def _undetermined_vs_c1():
    c1 = fx.good("C1-1")
    fx.set_epoch(c1, EPOCH, "dice", None)
    results = {"C1-1": c1, "C2-2": fx.good("C2-2", 0.03)}
    judgements = {"C1-1": adoptable_judgement("C1-1", 0.51), "C2-2": adoptable_judgement("C2-2", 0.53)}
    final = cmp.final_selection(judgements, results)

    def across_epochs(bump: float) -> dict[str, Any]:
        """J-3: a failure at epoch 5 and an undefined value at epoch 10, both against C1."""
        c2, base = fx.good("C2-2", bump), fx.good("C1-1")
        fx.set_epoch(c2, 5, "dice", 0.57)        # -0.03 against C1
        fx.set_epoch(base, 10, "dice", None)
        return cmp.c2_extra_effect("C2-2", "C1-1", {"C2-2": c2, "C1-1": base})

    numeric_ok, numeric_short = across_epochs(0.03), across_epochs(0.011)     # delta Q 0.02 and 0.001
    return verdict({"undetermined": final["status"] == "undetermined" and "selection" not in final,
                    "effect": final["c2_extra_effect"]["status"] == "undetermined",
                    "positions_still_stated": final["representative_positions_differ"] is True,
                    "failure_and_undefined_across_epochs": numeric_ok["status"] == "undetermined",
                    "the_failure_is_kept": numeric_ok["non_deterioration_vs_c1"][5] == "deteriorated"
                    and numeric_ok["non_deterioration_vs_c1"][10] == "undetermined" and 10 in numeric_ok["undefined_vs_c1"],
                    "numeric_conditions_alone_decide": numeric_short["status"] == "not_satisfied"})


def _no_adoptable_c1():
    final = cmp.compare_all(fx.table(C2_3=fx.good("C2-3")))["final"]
    only_c1 = cmp.compare_all(fx.table(C1_4=fx.good("C1-4")))["final"]
    return verdict({"selected": final["selection"] == "C2-3" and final["c1_representative"] is None,
                    "no_effect_asked": "c2_extra_effect" not in final,
                    "not_applicable_is_not_false": final["representative_positions_differ"] is None
                    and only_c1["representative_positions_differ"] is None,
                    "c1_alone": only_c1["selection"] == "C1-4"})


case("A-CMP-9")(dispatch({"c2_extra_effect": _extra_effect, "c2_not_satisfied_prefers_c1": _prefers_c1,
                          "c2_undetermined_vs_c1": _undetermined_vs_c1, "no_adoptable_c1": _no_adoptable_c1}))


def _none_keeps_c0():
    outcome = cmp.compare_all(fx.table())
    final = outcome["final"]
    states = {j["state"] for j in outcome["judgements"].values()}
    return verdict({"c0": final["status"] == "selected" and final["selection"] == "C0", "rejected_not_undetermined": states == {"rejected"},
                    "positions_not_applicable": final["representative_positions_differ"] is None,
                    "formal": outcome["q_ranking_status"] == "formal"})


case("A-CMP-10")(dispatch({"held_blocks_final": _final_pending, "none_keeps_c0": _none_keeps_c0}))


# ---- A-CMP-11: the auxiliary best --------------------------------------------------------------------------------------


def _history(aps: list[Any]) -> list[dict[str, Any]]:
    return [{"epoch": e, "validation_ap": ap} for e, ap in enumerate(aps, start=1)]


def _aux_max():
    from stage5.s519.run_state import select_aux_best

    aps = [0.50] * 20
    aps[12] = 0.70
    return verdict({"max": select_aux_best(_history(aps)) == {"status": "selected", "epoch": 13, "ap": 0.70}})


def _aux_tie():
    from stage5.s519.run_state import select_aux_best

    aps = [0.50] * 20
    aps[6], aps[15] = 0.70, 0.70
    return verdict({"earliest": select_aux_best(_history(aps))["epoch"] == 7})


def _aux_no_fallback():
    from stage5.s519.run_state import select_aux_best

    def state(aps: list[Any]) -> str:
        return select_aux_best(_history(aps))["status"]
    gap = _history([0.5] * 20)
    del gap[4]
    return verdict({"none": state([0.5] * 19 + [None]) == "undetermined", "nan": state([float("nan")] + [0.5] * 19) == "undetermined",
                    "inf": state([float("inf")] + [0.5] * 19) == "undetermined",
                    "gap": select_aux_best(gap)["status"] == "undetermined", "short": state([0.5] * 19) == "undetermined"})


case("A-CMP-11")(dispatch({"aux_best_max": _aux_max, "aux_best_earliest_tie": _aux_tie, "aux_best_no_fallback": _aux_no_fallback}))

CASES = REGISTRY.cases
