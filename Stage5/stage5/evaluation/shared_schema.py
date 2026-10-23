from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# ----------------------------------------------------------------------------
# S5-18 S18-1: declarative specification of shared JSON items
# (management document 4.3).
#
# S5-17 published a shared run.json that was missing four specified items;
# they had to be recovered afterwards from the private record. Here every item
# a shared JSON must carry is written down once as (item id, JSON path, kind),
# and a payload is checked against the table BEFORE it is written: a missing
# item, a non-finite number or a denominator that does not add up stops the
# write. Placeholders such as {PP} expand over a fixed vocabulary, so every
# combination (group x checkpoint x post-process x representation) must be
# present -- a table that is merely non-empty does not pass.
#
# stdlib only.
# ----------------------------------------------------------------------------

POSTPROCESSES = ("P0", "P1", "P2", "P1+P2", "P3")
REPRESENTATIONS = ("c_axis", "b_obb", "d_bestframe")
PREDICTION_GROUPS = ("validation", "sanity_in_sample")
PAIR_METRICS = ("center_error", "endpoint_error_mean", "endpoint_error_max", "axis_angle_error_deg",
                "length_relative_error", "abs_length_relative_error")


class SharedSchemaError(ValueError):
    """A shareable payload does not satisfy its item specification; nothing is written."""


@dataclass(frozen=True)
class Item:
    item_id: str
    path: str          # dot-separated; {NAME} placeholders expand over the spec's vocabulary
    kind: str          # number | count | summary | denominators | confusion4 | confusion3 | pairs | object | list


@dataclass(frozen=True)
class Spec:
    name: str
    vocabulary: Mapping[str, Sequence[str]]
    items: tuple[Item, ...]


def _split(path: str) -> list[str]:
    return path.split(".")


def _expand(path: str, vocabulary: Mapping[str, Sequence[str]]) -> list[str]:
    names = sorted({part[1:-1] for part in _split(path) if part.startswith("{") and part.endswith("}")})
    if not names:
        return [path]
    unknown = [n for n in names if n not in vocabulary]
    if unknown:
        raise SharedSchemaError(f"placeholder(s) {unknown} have no vocabulary")
    out = []
    for combo in itertools.product(*(vocabulary[n] for n in names)):
        mapping = dict(zip(names, combo))
        out.append(".".join(mapping.get(p[1:-1], p) if p.startswith("{") and p.endswith("}") else p
                            for p in _split(path)))
    return out


def _lookup(payload: Any, path: str) -> tuple[bool, Any]:
    node = payload
    for key in _split(path):
        if not isinstance(node, Mapping) or key not in node:
            return False, None
        node = node[key]
    return True, node


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check_summary(value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return "not an object"
    for key in ("n_total", "n_defined", "n_undefined"):
        if not _count(value.get(key)):
            return f"{key} is not a non-negative integer"
    if value["n_defined"] + value["n_undefined"] != value["n_total"]:
        return "n_defined + n_undefined != n_total"
    for key in ("median", "q1", "q3", "p90"):
        if key not in value:
            return f"{key} is missing"
        if value["n_defined"] > 0 and not _finite_number(value[key]):
            return f"{key} is not finite although values are defined"
        if value["n_defined"] == 0 and value[key] is not None:
            return f"{key} is set although no value is defined (undefined must stay null)"
    return None


def _check_denominators(value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return "not an object"
    for key in ("total", "input_unevaluable", "evaluable", "success", "method_failure"):
        if not _count(value.get(key)):
            return f"{key} is not a non-negative integer"
    if value["input_unevaluable"] + value["evaluable"] != value["total"]:
        return "input_unevaluable + evaluable != total"
    if value["success"] + value["method_failure"] != value["evaluable"]:
        return "success + method_failure != evaluable"
    return None


def _check_confusion(value: Any, keys: Sequence[str]) -> str | None:
    if not isinstance(value, Mapping):
        return "not an object"
    for key in keys:
        if not _count(value.get(key)):
            return f"{key} is not a non-negative integer"
    for key in ("precision", "recall"):
        if key not in value or not (value[key] is None or _finite_number(value[key])):
            return f"{key} is missing or not finite/null"
    return None


def _check_pairs(value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return "not an object"
    if not _count(value.get("n_pairs")) or not _count(value.get("n_videos_with_pairs")):
        return "n_pairs / n_videos_with_pairs are not non-negative integers"
    for metric in PAIR_METRICS:
        problem = _check_summary(value.get(metric))
        if problem:
            return f"{metric}: {problem}"
        if value[metric]["n_total"] != value["n_pairs"]:
            return f"{metric}: defined + undefined != n_pairs"
    return None


def _check(kind: str, value: Any) -> str | None:
    if kind == "number":
        return None if _finite_number(value) else "not a finite number"
    if kind == "count":
        return None if _count(value) else "not a non-negative integer"
    if kind == "summary":
        return _check_summary(value)
    if kind == "denominators":
        return _check_denominators(value)
    if kind == "confusion4":
        return _check_confusion(value, ("tp", "fp", "fn", "tn"))
    if kind == "confusion3":
        return _check_confusion(value, ("tp", "fp", "fn"))
    if kind == "pairs":
        return _check_pairs(value)
    if kind == "object":
        return None if isinstance(value, Mapping) and value else "not a non-empty object"
    if kind == "list":
        return None if isinstance(value, list) else "not a list"
    raise SharedSchemaError(f"unknown item kind {kind!r}")


def problems(payload: Any, spec: Spec) -> list[str]:
    """Every violation of `spec` in `payload`, as 'item_id @ path: reason'. Empty means it conforms."""
    found: list[str] = []
    for item in spec.items:
        for path in _expand(item.path, spec.vocabulary):
            present, value = _lookup(payload, path)
            if not present:
                found.append(f"{item.item_id} @ {path}: missing")
                continue
            problem = _check(item.kind, value)
            if problem:
                found.append(f"{item.item_id} @ {path}: {problem}")
    return found


def assert_conforms(payload: Any, spec: Spec) -> None:
    found = problems(payload, spec)
    if found:
        head = "; ".join(found[:5])
        raise SharedSchemaError(f"{spec.name}: {len(found)} specification problem(s), nothing written: {head}")


# ---- S5-17 published record (run.json + supplement.json) ---------------------
# Used to show that the table would have caught the four items S5-17 missed.

S5_17_SPEC = Spec(
    name="stage5_s5_17_geometry (run + supplement)",
    vocabulary={"GROUP": PREDICTION_GROUPS, "CKPT": ("best", "last"), "PP": POSTPROCESSES, "REP": REPRESENTATIONS,
                "REP4": ("a_aabb",) + REPRESENTATIONS},
    items=(
        Item("constants.p2", "run.constants_from_train_core.p2_distance_raw_px", "number"),
        Item("constants.p3", "run.constants_from_train_core.p3_top_k", "count"),
        Item("h17_1.denominators", "run.h17_1.per_representation.{REP4}.denominators", "denominators"),
        Item("h17_1.selection", "run.h17_1.selection", "object"),
        Item("h17_2.presence", "run.tables.{GROUP}.checkpoints.{CKPT}.postprocess.{PP}.presence_pooled", "confusion4"),
        Item("h17_2.detection", "run.tables.{GROUP}.checkpoints.{CKPT}.postprocess.{PP}.detection_pooled",
             "confusion3"),
        Item("h17_3.fp_classes", "run.tables.{GROUP}.checkpoints.{CKPT}.postprocess.{PP}.fp_classes_pooled", "object"),
        Item("h17_2.denominators",
             "run.tables.{GROUP}.checkpoints.{CKPT}.postprocess.{PP}.representations.{REP}.denominators",
             "denominators"),
        Item("h17_2.abs_relative_error",
             "run.tables.{GROUP}.checkpoints.{CKPT}.postprocess.{PP}.representations.{REP}"
             ".abs_relative_error_of_successes", "summary"),
        # the four items recovered by the S5-17 supplement
        Item("e.pseudo3d_reference", "supplement.e_pseudo3d_reference.value_pseudo3d_units", "summary"),
        Item("h17_1b.bbox_consistency", "supplement.h17_1b_bbox_consistency.iou_video_median", "summary"),
        Item("h17_5.multiple_instances", "supplement.h17_5_multiple_instances.multi_instance_frames", "count"),
        Item("h17_2.matched_pairs", "supplement.h17_2_matched_pairs.{GROUP}.{CKPT}.{PP}", "pairs"),
    ),
)


# ---- S5-18 geometry diagnosis, one checkpoint of one arm (schema _v2) ----------

S5_18_GEOMETRY_SPEC = Spec(
    name="stage5_s5_18_geometry_diagnosis_v2",
    vocabulary={"GROUP": PREDICTION_GROUPS, "PP": POSTPROCESSES, "REP": REPRESENTATIONS},
    items=(
        Item("provenance", "provenance", "object"),
        Item("constants.p2", "constants.p2_distance_raw_px", "number"),
        Item("constants.p3", "constants.p3_top_k", "count"),
        Item("representations", "representations", "list"),
        Item("presence", "tables.{GROUP}.postprocess.{PP}.presence_pooled", "confusion4"),
        Item("detection", "tables.{GROUP}.postprocess.{PP}.detection_pooled", "confusion3"),
        Item("fp_classes", "tables.{GROUP}.postprocess.{PP}.fp_classes_pooled", "object"),
        Item("representation.denominators", "tables.{GROUP}.postprocess.{PP}.representations.{REP}.denominators",
             "denominators"),
        Item("representation.relative_error",
             "tables.{GROUP}.postprocess.{PP}.representations.{REP}.relative_error_of_successes", "summary"),
        Item("representation.abs_relative_error",
             "tables.{GROUP}.postprocess.{PP}.representations.{REP}.abs_relative_error_of_successes", "summary"),
        Item("matched_pairs", "tables.{GROUP}.postprocess.{PP}.matched_pairs", "pairs"),
        # GT-side descriptive items (arm-invariant; the four S5-17 supplement items' counterparts)
        Item("gt.e_pseudo3d_reference", "tables.{GROUP}.gt_side.e_pseudo3d_reference.value_pseudo3d_units", "summary"),
        Item("gt.bbox_consistency", "tables.{GROUP}.gt_side.bbox_consistency.iou_video_median", "summary"),
        Item("gt.multiple_instances", "tables.{GROUP}.gt_side.multiple_instances.multi_instance_frames", "count"),
    ),
)


# ---- S5-19 geometry diagnosis, one evaluation label of one run (S19-4d) ----------
#
# Same tables as the S5-18 diagnosis; the groups follow the label's collection: a fixed epoch holds validation and
# sanity_in_sample, a provisional best outside the fixed epochs holds validation only (report 11.1). The S5-17 /
# S5-18 specs above are unchanged.


def s5_19_geometry_spec(groups: Sequence[str]) -> Spec:
    groups = tuple(groups)
    if groups not in (("validation",), PREDICTION_GROUPS):
        raise SharedSchemaError(f"S5-19 geometry groups must be validation, optionally with sanity: {groups}")
    return Spec(
        name="stage5_s5_19_geometry_diagnosis_v1",
        vocabulary={"GROUP": groups, "PP": POSTPROCESSES, "REP": REPRESENTATIONS},
        items=(
            Item("label", "label", "object"),
            Item("provenance", "provenance", "object"),
            Item("constants.p2", "constants.p2_distance_raw_px", "number"),
            Item("constants.p3", "constants.p3_top_k", "count"),
            Item("representations", "representations", "list"),
            Item("videos", "tables.{GROUP}.videos", "object"),
            Item("presence", "tables.{GROUP}.postprocess.{PP}.presence_pooled", "confusion4"),
            Item("detection", "tables.{GROUP}.postprocess.{PP}.detection_pooled", "confusion3"),
            Item("fp_classes", "tables.{GROUP}.postprocess.{PP}.fp_classes_pooled", "object"),
            Item("representation.denominators", "tables.{GROUP}.postprocess.{PP}.representations.{REP}.denominators",
                 "denominators"),
            Item("representation.relative_error",
                 "tables.{GROUP}.postprocess.{PP}.representations.{REP}.relative_error_of_successes", "summary"),
            Item("representation.abs_relative_error",
                 "tables.{GROUP}.postprocess.{PP}.representations.{REP}.abs_relative_error_of_successes", "summary"),
            Item("matched_pairs", "tables.{GROUP}.postprocess.{PP}.matched_pairs", "pairs"),
            Item("gt.e_pseudo3d_reference", "tables.{GROUP}.gt_side.e_pseudo3d_reference.value_pseudo3d_units",
                 "summary"),
            Item("gt.bbox_consistency", "tables.{GROUP}.gt_side.bbox_consistency.iou_video_median", "summary"),
            Item("gt.multiple_instances", "tables.{GROUP}.gt_side.multiple_instances.multi_instance_frames", "count"),
        ),
    )
