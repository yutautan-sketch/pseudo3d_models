from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from . import decompose as dc
from . import distance as dist
from . import sampling as smp

# ----------------------------------------------------------------------------
# S5-19.1 shared-output contract (report 9.3 S191-R4; Policy 4.3). Standard library only.
#
# Every shared JSON is checked against its command's schema BEFORE it is written, in addition to the identity /
# alias / path checks: exact keys at every level (an unknown top-level or nested key stops), types (bool is not a
# number), value ranges, counts bounded by the number of analysed videos, and closed key sets for every map
# (labels, cells, metrics, Recall@FPR levels). No free text: every string is a constant, an enumerated value or
# a fixed pattern. No array except constants (the limits, the statistic names). A per-video row or a coordinate
# array therefore has nowhere to go. A failure raises SharedSchemaError and nothing is written.
# ----------------------------------------------------------------------------

HEX64 = r"[0-9a-f]{64}"
HEX16 = r"[0-9a-f]{16}"
FPR_KEYS = ("0.01", "0.05", "0.10")       # stage5.evaluation.threshold_free.FIXED_FPR_LEVELS as metrics.json keys
PRESETS = ("C0", "C1-1")
FIXED_EPOCHS = (5, 10, 20)
GROUPS = ("epoch_05", "epoch_10", "epoch_20", "aux_best")
SEED_MEAN_DISTANCE_KEYS = ("gt_to_pred/raw_px/median", "gt_to_pred/normalized/median", "gt_to_pred/normalized/q90",
                           "pred_to_gt/raw_px/median", "pred_to_gt/normalized/median", "pred_to_gt/normalized/q90",
                           "uncovered_points", "coverage_rate", "n_pred_valid")


class SharedSchemaError(ValueError):
    """A shared payload does not satisfy its schema; nothing was written."""


class Spec:
    def check(self, value: Any, where: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError


def _fail(where: str, what: str) -> None:
    raise SharedSchemaError(f"shared schema: {where}: {what}")


@dataclass(frozen=True)
class Int(Spec):
    lo: int = 0
    hi: int | None = None

    def check(self, value: Any, where: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            _fail(where, "not an integer")
        if value < self.lo or (self.hi is not None and value > self.hi):
            _fail(where, "integer out of range")


@dataclass(frozen=True)
class Num(Spec):
    lo: float | None = None
    hi: float | None = None
    nullable: bool = True

    def check(self, value: Any, where: str) -> None:
        if value is None:
            if not self.nullable:
                _fail(where, "null is not allowed")
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            _fail(where, "not a finite number")
        if (self.lo is not None and value < self.lo - 1e-12) or (self.hi is not None and value > self.hi + 1e-12):
            _fail(where, "number out of range")


@dataclass(frozen=True)
class Bool(Spec):
    nullable: bool = False

    def check(self, value: Any, where: str) -> None:
        if value is None and self.nullable:
            return
        if not isinstance(value, bool):
            _fail(where, "not a boolean")


@dataclass(frozen=True)
class Const(Spec):
    value: Any

    def check(self, value: Any, where: str) -> None:
        if type(value) is not type(self.value) or value != self.value:
            _fail(where, "not the expected constant")


@dataclass(frozen=True)
class Enum(Spec):
    values: tuple

    def check(self, value: Any, where: str) -> None:
        if isinstance(value, bool) or value not in self.values:
            _fail(where, "not an allowed value")


@dataclass(frozen=True)
class Pattern(Spec):
    regex: str

    def check(self, value: Any, where: str) -> None:
        if not isinstance(value, str) or not re.fullmatch(self.regex, value):
            _fail(where, "string does not match its pattern")


@dataclass(frozen=True)
class Nullable(Spec):
    inner: Spec

    def check(self, value: Any, where: str) -> None:
        if value is not None:
            self.inner.check(value, where)


@dataclass(frozen=True)
class Obj(Spec):
    """Exactly these keys; `rule` may add a cross-field check."""
    fields: Mapping[str, Spec]
    rule: Callable[[Mapping[str, Any]], bool] | None = None

    def check(self, value: Any, where: str) -> None:
        if not isinstance(value, dict):
            _fail(where, "not an object")
        unknown, missing = set(value) - set(self.fields), set(self.fields) - set(value)
        if unknown:
            _fail(where, f"{len(unknown)} unknown key(s)")
        if missing:
            _fail(where, f"{len(missing)} missing key(s)")
        for key, spec in self.fields.items():
            spec.check(value[key], f"{where}.{key}")
        if self.rule is not None and not self.rule(value):
            _fail(where, "inconsistent fields")


@dataclass(frozen=True)
class Map(Spec):
    """Keys from a closed set (all of them when `exact`), each value by one spec."""
    keys: tuple
    value: Spec
    exact: bool = True

    def check(self, value: Any, where: str) -> None:
        if not isinstance(value, dict):
            _fail(where, "not an object")
        if set(value) - set(self.keys):
            _fail(where, f"{len(set(value) - set(self.keys))} key(s) outside the closed set")
        if self.exact and set(self.keys) - set(value):
            _fail(where, f"{len(set(self.keys) - set(value))} expected key(s) missing")
        for key in value:
            self.value.check(value[key], f"{where}.{key}")


# ----------------------------------------------------------------------------
# the context a schema is bound to (from the verified inputs, never from the payload)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedContext:
    n_videos: int                  # validation videos of the manifest
    labels: tuple                  # the 24 verified labels (empty for sample)
    fixed_cells: tuple             # s042_e05 ...
    aux_cells: tuple               # s042_aux_best ... (empty for sample)
    seeds: tuple
    limits: tuple                  # the command's limit sentences
    rules: Mapping[str, Any] | None = None
    split_manifest: str | None = None


def _counts_add_up(value: Mapping[str, Any]) -> bool:
    return value["n_defined"] + value["n_undefined"] == value["n_total"]


def describe_spec(n: int) -> Obj:
    return Obj({"n_total": Int(0, n), "n_defined": Int(0, n), "n_undefined": Int(0, n), "median": Num(),
                "q1": Num(), "q3": Num(), "min": Num(), "max": Num(), "mean": Num()}, _counts_add_up)


def paired_spec(n: int, extra: Mapping[str, Spec] | None = None) -> Obj:
    fields = dict(describe_spec(n).fields)
    fields["signs"] = Obj({k: Int(0, n) for k in ("positive", "negative", "zero", "undefined")},
                          lambda v: sum(v.values()) <= n)
    fields.update(extra or {})

    def rule(v: Mapping[str, Any]) -> bool:
        return _counts_add_up(v) and sum(v["signs"].values()) == v["n_total"] \
            and v["signs"]["undefined"] == v["n_undefined"]
    return Obj(fields, rule)


def seed_mean_spec(n: int, seeds: Sequence[int]) -> Obj:
    counts = Map(tuple(str(k) for k in range(len(seeds) + 1)), Int(0, n))
    base = paired_spec(n, {"videos_by_defined_seed_count": counts})

    def rule(v: Mapping[str, Any]) -> bool:
        return base.rule(v) and v["n_total"] == n and sum(v["videos_by_defined_seed_count"].values()) == n \
            and v["videos_by_defined_seed_count"][str(len(seeds))] == v["n_defined"]
    return Obj(base.fields, rule)


def concentration_spec(n: int) -> Obj:
    side = Obj({"n": Int(0, n), "top_k_used": Int(0, 3), "top_k_sum": Num(lo=0.0, nullable=False),
                "total": Num(lo=0.0, nullable=False), "share": Num(0.0, 1.0)},
               lambda v: v["top_k_used"] == min(v["n"], 3))
    return Obj({"k": Const(3), "increase": side, "decrease": side, "net_sum": Num(), "n_defined": Int(0, n),
                "n_undefined": Int(0, n)},
               lambda v: v["increase"]["n"] + v["decrease"]["n"] <= v["n_defined"])


def provenance_spec(ctx: SharedContext, preset: str | None = None) -> Obj:
    labels = tuple(l for l in ctx.labels if preset is None or l.startswith(preset + "_s"))
    return Obj({"label": Enum(labels), "kind": Enum(("fixed", "aux_best")), "epoch": Int(1, 20),
                "checkpoint_sha256_16": Pattern(HEX16), "manifest_sha256_16": Pattern(HEX16),
                "evaluation_verified": Const(True), "generation": Const("training_retained"),
                "empty_no_window": Int(0, ctx.n_videos)})


def _cell_head(ctx: SharedContext, kind: str) -> dict[str, Spec]:
    return {"kind": Const(kind), "seed": Enum(tuple(ctx.seeds)),
            "epoch": Enum(FIXED_EPOCHS) if kind == "fixed" else Const(None),
            "provenance": Obj({p: provenance_spec(ctx, p) for p in PRESETS}),
            "videos_excluded_empty": Int(0, ctx.n_videos), "videos": Int(0, ctx.n_videos)}


def _common(ctx: SharedContext, schema: str) -> dict[str, Spec]:
    return {"schema": Const(schema), "limits": Const(list(ctx.limits)), "git": Obj({"dirty": Bool(nullable=True)})}


def _videos_add_up(n: int) -> Callable[[Mapping[str, Any]], bool]:
    return lambda v: v["videos"] + v["videos_excluded_empty"] == n


# ----------------------------------------------------------------------------
# the four commands
# ----------------------------------------------------------------------------


def check_inputs_schema(ctx: SharedContext, schema: str) -> Obj:
    n = ctx.n_videos
    labels = len(ctx.labels)
    return Obj({**_common(ctx, schema), "pins_sha256": Pattern(HEX64), "runs_verified": Int(0, 2 * len(ctx.seeds)),
                "labels_verified": Obj({"fixed": Int(0, labels), "aux_best": Int(0, labels)}),
                "evaluation_directories_verified": Int(0, labels), "metrics_verified": Int(0, labels),
                "geometry_records_verified": Int(0, labels),
                "empty_no_window_by_label": Map(tuple(ctx.labels), Int(0, n)),
                "validation_videos": Obj({"listed": Const(n), "loaded": Int(0, n), "input_failure": Int(0, n)}),
                "contract": Obj({"manifest": Const(ctx.split_manifest), "validation_identity16": Pattern(HEX16)}),
                "provenance": Map(tuple(ctx.labels), provenance_spec(ctx))})


def decompose_cell_spec(ctx: SharedContext, kind: str) -> Obj:
    n = ctx.n_videos
    count = Int(0)
    rate = Num(0.0, 1.0)
    pooled = Obj({**{k: count for k in ("tp", "fp", "fn", "n_pred_valid", "remote_fp", *dc.FP_CLASSES)},
                  "point_recall": rate, "point_precision": rate, "remote_share_of_pred_valid": rate,
                  "tp0_videos": Int(0, n),
                  "frame_presence": Obj({k: count for k in ("tp", "fp", "fn")})},       # frames, not videos
                 lambda v: v["n_pred_valid"] == v["tp"] + v["fp"]
                 and v["remote_fp"] == v["n_gt_frame_far"] + v["n_gt_absent_frame"]
                 and sum(v[k] for k in dc.FP_CLASSES) == v["fp"])
    overall = Obj({"ap": rate, "recall_at_fpr": Map(FPR_KEYS, rate, exact=False)})
    label_overall = Obj({"same_videos_as_common": Bool(), "C0": overall, "C1-1": overall,
                         "ap_difference": Num(-1.0, 1.0)},
                        lambda v: v["same_videos_as_common"] or v["ap_difference"] is None)
    co = Obj({"same_sign": Int(0, n), "opposite_sign": Int(0, n), "either_zero": Int(0, n)})
    fields = {**_cell_head(ctx, kind),
              "pooled_common_videos": Obj({p: pooled for p in PRESETS}),
              "label_overall": label_overall,
              "paired_video": Map(dc.PAIRED_METRICS, paired_spec(n)),
              "n_pred_valid_video_ratio": describe_spec(n),
              "concentration": Map(dc.CONCENTRATION_METRICS, concentration_spec(n)),
              "co_movement": Obj({"n_pred_valid_vs_remote_fp": co, "n_pred_valid_vs_tp": co}),
              "pooled_ratio_c1_1_over_c0": Obj({k: Num(lo=0.0) for k in
                                                ("n_pred_valid", "remote_fp", "n_gt_frame_far", "n_gt_absent_frame")}),
              "pooled_difference": Obj({"point_recall": Num(-1.0, 1.0)})}

    def rule(v: Mapping[str, Any]) -> bool:
        return _videos_add_up(n)(v) and all(m["n_total"] == v["videos"] for m in v["paired_video"].values()) \
            and v["n_pred_valid_video_ratio"]["n_total"] == v["videos"] \
            and all(sum(c.values()) == v["videos"] for c in v["co_movement"].values())
    return Obj(fields, rule)


def decompose_schema(ctx: SharedContext, schema: str) -> Obj:
    return Obj({**_common(ctx, schema), "pins_sha256": Pattern(HEX64),
                "fixed": Map(tuple(ctx.fixed_cells), decompose_cell_spec(ctx, "fixed")),
                "aux_best": Map(tuple(ctx.aux_cells), decompose_cell_spec(ctx, "aux_best")),
                "seed_means": Map(GROUPS, Map(dc.SEED_MEAN_METRICS, seed_mean_spec(ctx.n_videos, ctx.seeds))),
                "rules": Const(dict(ctx.rules or {}))})


def sample_schema(ctx: SharedContext, schema: str) -> Obj:
    n = ctx.n_videos
    metrics = tuple(m for m, _ in smp.EPOCH_METRIC.values())
    selection = Obj({"metric": Enum(metrics), "worse": Enum(("negative", "positive")), "n_candidates": Const(n),
                     "n_finite": Int(0, n), "n_undefined": Int(0, n), "n_selected": Int(0, smp.PER_CELL),
                     "expected": Const(smp.PER_CELL),
                     "shortfall_reason": Nullable(Const("fewer_than_6_finite_candidates")),
                     "positions": Map((smp.LOWER, smp.UPPER, smp.CENTER), Int(0, 2)),
                     "sign_classes": Map(("improved", "worsened", "equal"), Int(0, smp.PER_CELL))},
                    lambda v: v["n_finite"] + v["n_undefined"] == v["n_candidates"]
                    and sum(v["positions"].values()) == v["n_selected"] == sum(v["sign_classes"].values())
                    and (v["shortfall_reason"] is None) == (v["n_selected"] == v["expected"]))
    total = smp.PER_CELL * len(ctx.fixed_cells)
    per_cell = Obj({"A_is_C0": Int(0, smp.PER_CELL), "A_is_C1-1": Int(0, smp.PER_CELL)},
                   lambda v: abs(v["A_is_C0"] - v["A_is_C1-1"]) <= 1)         # balanced_per_cell_v2
    supersedes = Nullable(Obj({"plan_sha256": Pattern(HEX64), "sample_record_sha256": Pattern(HEX64),
                               "assignment_rule": Const(smp.ASSIGNMENT_V1), "reason": Const(smp.SUPERSEDE_REASON),
                               "before_viewing": Const(True)}))

    def rule(v: Mapping[str, Any]) -> bool:
        return sum(v["assignment_counts"].values()) == v["n_pairs"] == sum(c["n_selected"] for c in v["cells"].values()) \
            and all(sum(v["assignment_counts_per_cell"][k].values()) == v["cells"][k]["n_selected"] for k in v["cells"]) \
            and v["assignment_counts"]["A_is_C0"] == sum(c["A_is_C0"] for c in v["assignment_counts_per_cell"].values()) \
            and (v["supersedes"] is None or v["supersedes"]["plan_sha256"] != v["plan_sha256"])
    return Obj({**_common(ctx, schema), "rule": Const(smp.SAMPLE_RULE), "seed": Const(smp.SAMPLE_SEED),
                "assignment_rule": Const(smp.ASSIGNMENT_RULE),
                "n_pairs": Int(0, total), "expected_pairs": Const(total),
                "cells": Map(tuple(ctx.fixed_cells), selection),
                "videos_selected_once": Int(0, n), "videos_selected_more_than_once": Int(0, n),
                "assignment_counts": Obj({"A_is_C0": Int(0, total), "A_is_C1-1": Int(0, total)}),
                "assignment_counts_per_cell": Map(tuple(ctx.fixed_cells), per_cell),
                "plan_sha256": Pattern(HEX64), "decompose_record_sha256": Pattern(HEX64),
                "supersedes": supersedes}, rule)


def distances_cell_spec(ctx: SharedContext, kind: str) -> Obj:
    n = ctx.n_videos
    count = Int(0)
    metric_keys = tuple(dist.metric_name(k) for k in dist._metric_keys())
    condition = Obj({
        "frames": Map(dist.STATES, count), "gt_frames": count, "gt_points": count, "n_pred_valid": count,
        "n_pred_ignore": count, "fp_classes": Map(dist.FP_CLASSES, count),
        "uncovered": Obj({"frames": count, "points": count}),
        "coverage_pooled": Obj({"covered": count, "denominator": count, "rate": Num(0.0, 1.0),
                                "scale_undefined_frames": count, "scale_undefined_points": count},
                               lambda v: v["covered"] <= v["denominator"]),
        "video_values_all_s11": Map(metric_keys, describe_spec(n)),
        "video_values_common": Map(metric_keys, describe_spec(n))})
    fields = {**_cell_head(ctx, kind), "videos_with_common_frames": Int(0, n), "common_frames": count,
              "conditions": Obj({p: condition for p in PRESETS}),
              "transitions_c0_to_c1_1": Map(dist.STATES, Map(dist.STATES, count)),
              "paired_common": Map(metric_keys, paired_spec(n)),
              "paired_secondary": Map(("uncovered_points", "coverage_rate", "n_pred_valid"), paired_spec(n)),
              "concentration": Map(("uncovered_points", "n_pred_valid"), concentration_spec(n))}

    def rule(v: Mapping[str, Any]) -> bool:
        return _videos_add_up(n)(v) and v["videos_with_common_frames"] <= v["videos"] \
            and all(m["n_total"] == v["videos"] for m in v["paired_common"].values())
    return Obj(fields, rule)


def distances_schema(ctx: SharedContext, schema: str) -> Obj:
    return Obj({**_common(ctx, schema), "pins_sha256": Pattern(HEX64),
                "fixed": Map(tuple(ctx.fixed_cells), distances_cell_spec(ctx, "fixed")),
                "aux_best": Map(tuple(ctx.aux_cells), distances_cell_spec(ctx, "aux_best")),
                "seed_means": Map(GROUPS, Map(SEED_MEAN_DISTANCE_KEYS, seed_mean_spec(ctx.n_videos, ctx.seeds))),
                "fp_subset_consistency": Const("every pair and video equal to the S19-11 P0 classes (else stopped)"),
                "rules": Const(dict(ctx.rules or {}))})


def unblind_schema(ctx: SharedContext, schema: str) -> Obj:
    """Report 17.2 / viewer spec 7: counts per epoch, item and outcome; no pair, video or free text."""
    from . import review as rv                     # imported here: review needs numpy and the viewer module
    total = smp.PER_CELL * len(ctx.fixed_cells)
    groups = tuple(rv.EPOCH_GROUPS.values())
    outcome = Obj({**{k: Int(0, total) for k in rv.OUTCOMES}, "n": Int(0, total)},
                  lambda v: sum(v[k] for k in rv.OUTCOMES) == v["n"])
    choice = ("A", "B", "same", "undecidable")
    a_count = Obj({**{k: Int(0, total) for k in choice}, "n": Int(1, total)},
                  lambda v: sum(v[k] for k in choice) == v["n"])
    local = Map(("possible", "difficult", "undecidable"), Int(0, total))

    def rule(v: Mapping[str, Any]) -> bool:
        per_item = all(sum(v["basic"][g][q]["n"] for g in groups) == v["n_pairs"] for q in rv.ITEMS)
        positions = all(sum(v["by_position"][g][p][q]["n"] for p in (smp.LOWER, smp.UPPER, smp.CENTER))
                        == v["basic"][g][q]["n"] for g in groups for q in rv.ITEMS)
        local_ok = all(sum(v["localizable"][g][c].values()) == v["basic"][g]["q1_presence_position"]["n"]
                       for g in groups for c in PRESETS)
        a_ok = all(v["a_answers"][q]["n"] == v["n_pairs"] for q in rv.ITEMS)
        return per_item and positions and local_ok and a_ok and sum(v["gt_doubt"].values()) == v["n_pairs"] \
            and v["q1_corrections"] <= v["n_pairs"]
    return Obj({**_common(ctx, schema), "plan_sha256": Pattern(HEX64), "view_manifest_sha256": Pattern(HEX64),
                "findings_csv_sha256": Pattern(HEX64), "findings_meta_sha256": Pattern(HEX64),
                "findings_log_sha256": Pattern(HEX64), "n_pairs": Int(1, total),
                "outcome_meaning": Const("answers mapped to conditions through the fixed plan; q1 uses the "
                                         "stage-1 answer; undecidable is its own class; counts are not an "
                                         "improvement rate or a non-inferiority test"),
                "basic": Map(groups, Map(rv.ITEMS, outcome)),
                "by_position": Map(groups, Map((smp.LOWER, smp.UPPER, smp.CENTER), Map(rv.ITEMS, outcome))),
                "localizable": Map(groups, Obj({p: local for p in PRESETS})),
                "a_answers": Map(rv.ITEMS, a_count),
                "q1_corrections": Int(0, total),
                "gt_doubt": Map(("yes", "no", "undecidable"), Int(0, total))}, rule)


BUILDERS = {"check_inputs": check_inputs_schema, "decompose": decompose_schema, "sample": sample_schema,
            "distances": distances_schema, "unblind": unblind_schema}


def validate(command: str, payload: Any, ctx: SharedContext, schema: str) -> None:
    """Raise SharedSchemaError unless `payload` is exactly the command's shared schema bound to `ctx`."""
    if command not in BUILDERS:
        raise SharedSchemaError("shared schema: unknown command")
    BUILDERS[command](ctx, schema).check(payload, command)
