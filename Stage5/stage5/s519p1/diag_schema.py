from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .diag import DiagError

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-3: the exact shape of every shared JSON (report 38.2 DIAG-R1). A payload passes only when every
# key, type and level is the one fixed here for its command; anything else (an unknown key, a list of numbers, a
# per-video map, an array) is refused before the file is written. Lists exist only where named (the limit
# strings). Raw numpy arrays are refused before any conversion (reject_raw), so a conversion cannot hide them.
#
# Spec forms: INT (int >= 0, not bool), NUM (finite int / float, not bool), BOOL, HEX64, Enum({...}),
# Null(spec), Obj({required}, {optional}), Keys(keyset, spec, exact) (keys from a closed set), StrList({...}).
# ----------------------------------------------------------------------------


class _Spec:
    def check(self, value: Any, path: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class _Int(_Spec):
    def check(self, value, path):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise DiagError(f"{path}: expected a non-negative integer")


class _Num(_Spec):
    def check(self, value, path):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise DiagError(f"{path}: expected a finite number")


class _Bool(_Spec):
    def check(self, value, path):
        if not isinstance(value, bool):
            raise DiagError(f"{path}: expected a boolean")


class _Hex64(_Spec):
    def check(self, value, path):
        if not (isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)):
            raise DiagError(f"{path}: expected a SHA-256")


class Enum(_Spec):
    def __init__(self, values) -> None:
        self.values = frozenset(values)

    def check(self, value, path):
        if not isinstance(value, str) or value not in self.values:
            raise DiagError(f"{path}: a string outside its allowed set")


class Null(_Spec):
    def __init__(self, spec: _Spec) -> None:
        self.spec = spec

    def check(self, value, path):
        if value is not None:
            self.spec.check(value, path)


class Obj(_Spec):
    def __init__(self, required: Mapping[str, _Spec], optional: Mapping[str, _Spec] | None = None) -> None:
        self.required, self.optional = dict(required), dict(optional or {})

    def check(self, value, path):
        if not isinstance(value, dict):
            raise DiagError(f"{path or '/'}: expected an object")
        missing = set(self.required) - set(value)
        unknown = set(value) - set(self.required) - set(self.optional)
        if missing or unknown:
            raise DiagError(f"{path or '/'}: {len(missing)} missing and {len(unknown)} unknown key(s)")
        for key, item in value.items():
            (self.required.get(key) or self.optional[key]).check(item, f"{path}/{key}")


class Keys(_Spec):
    """An object whose keys come from a closed set (all of them when exact)."""

    def __init__(self, keys, spec: _Spec, *, exact: bool = True) -> None:
        self.keys, self.spec, self.exact = frozenset(keys), spec, exact

    def check(self, value, path):
        if not isinstance(value, dict):
            raise DiagError(f"{path or '/'}: expected an object")
        if not set(value) <= self.keys or (self.exact and set(value) != self.keys):
            raise DiagError(f"{path or '/'}: keys outside the closed set or missing")
        for key, item in value.items():
            self.spec.check(item, f"{path}/{key}")


class StrList(_Spec):
    def __init__(self, values) -> None:
        self.values = frozenset(values)

    def check(self, value, path):
        if not isinstance(value, list) or not all(isinstance(v, str) and v in self.values for v in value) \
                or len(set(value)) != len(value):
            raise DiagError(f"{path}: expected a list of allowed strings")


INT, NUM, BOOL, HEX64 = _Int(), _Num(), _Bool(), _Hex64()
NNUM = Null(NUM)


def reject_raw(payload: Any, path: str = "") -> None:
    """Before any conversion: plain dict / list / str / bool / None / int / float and numpy scalars only."""
    if isinstance(payload, np.ndarray):
        raise DiagError(f"{path or '/'}: an array is never shared")
    if isinstance(payload, dict):
        for key, value in payload.items():
            reject_raw(value, f"{path}/{key}")
    elif isinstance(payload, (list, tuple)):
        for i, value in enumerate(payload):
            reject_raw(value, f"{path}[{i}]")
    elif not (payload is None or isinstance(payload, (str, bool, int, float, np.generic))):
        raise DiagError(f"{path or '/'}: type {type(payload).__name__} is never shared")


# ----------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------

QUANT = Obj({"p10": NUM, "p50": NUM, "p90": NUM})


def qsum(undefined: Sequence[str] = ()) -> Obj:
    """diag.quantile_summary with exactly these undefined reasons."""
    return Obj({"n": INT, "undefined": Keys(undefined, INT), "quantiles": Null(QUANT)})


METRIC = Obj({"ap": NNUM, "auroc": NNUM})
IDENTITY = Obj({"points": INT, "argmax_agreement": NUM, "max_abs_prob_diff": NUM, "argmax_threshold": NUM,
                "prob_threshold": NUM, "passed": BOOL})
CAPACITY = Obj({"used_before": INT, "planned": INT, "budget": INT})


def build(schema_names: Mapping[str, str], limits: Sequence[str], positions: Sequence[str], ranges: Sequence[str],
          d3_keys: Sequence[str]) -> dict[str, Obj]:
    lim = StrList(limits)
    query = Obj({"n": INT, "saturated": INT, "saturated_rate": NNUM, "self_selected_rate": NNUM,
                 "self_selected_rate_saturated": NNUM, "n_in": qsum(),
                 "f_cov": qsum(("not_saturated", "single_frame")), "s_cov": qsum(("not_saturated", "same_position")),
                 "exploratory_rule": Obj({"saturated_majority": BOOL, "f_cov_median_below_half": BOOL, "met": BOOL})})
    extent_reasons = ("fewer_than_two", "single_position")
    d1 = Obj({"schema": Enum({schema_names["d1"]}), "videos": INT, "windows": INT, "m_min": INT, "m_equal_one": INT,
              "radius": NUM, "nsample": INT, "query_per_class": INT, "seed": INT,
              "queries": Obj({"positive": query, "background": query}),
              "gt_extent": qsum(extent_reasons), "radius_over_gt_extent": qsum(extent_reasons),
              "input_features": Obj({"points": INT, "positive_rate": NNUM, "intensity": METRIC, "confidence": METRIC}),
              "limits": lim})
    sets = ("e", "e_sa2", "e_sa4", "t", "t_sa2", "t_sa4")
    d2e = Obj({"schema": Enum({schema_names["d2_extract"]}), "checkpoint_sha256": HEX64, "pins_sha256": HEX64,
               "identity_check": IDENTITY,
               "fps": Obj({"windows": INT, "equal": INT, "all_equal": BOOL,
                           "by_stage_unequal": Keys(("sa1", "sa2", "sa3", "sa4"), INT)}),
               "points": Keys(sets, INT), "positives": Keys(sets, INT),
               "train24_m": Obj({"videos": INT, "m_min": INT, "m_equal_one": INT, "m_equal_zero": INT, "windows": INT}),
               "random_init": Obj({"run_seed": INT, "s3dis_start": BOOL}),
               "npz_sha256": HEX64, "npz_bytes": INT, "capacity": CAPACITY, "gpu_seconds": NUM, "limits": lim})
    scores = {p: (f"trained_{p}", f"random_{p}", "input_only", "coord_only", "head") for p in positions}
    eval_sets = {"stem": "e", "decoder_final": "e", "sa2": "e_sa2", "sa4": "e_sa4"}
    probe_keys = {f"{eval_sets[p]}__{n}" for p in positions for n in scores[p] if n != "head"}
    cv = Keys(("c_0_01", "c_0_1", "c_1", "c_10"), NUM, exact=False)
    probe = Obj({"status": Enum({"ok", "one_class", "too_few_videos", "fold_one_class", "not_converged"}),
                 "c": NNUM, "cv_ap": cv, "folds_planned": INT, "folds_used": INT, "fold_one_class": INT,
                 "not_converged": INT})
    reason = Enum({"empty", "one_class", "redraw_limit", "probe_failed", "stopped"})
    point_range = {p: Obj({"points": INT, "positives": INT, "status": Enum({"ok", "not_computable"})},
                          {"reason": reason, **{n: METRIC for n in scores[p]}}) for p in positions}
    boot = Obj({"status": Enum({"ok", "not_computable", "not_run"}), "redraws": INT}, {"reason": reason})
    comparison = Obj({"status": Enum({"ok", "stopped", "not_computable"})},
                     {"reason": reason, "point": NUM, "result": Enum({"above", "below", "not_detected"}),
                      "near_boundary": BOOL, "interval": Obj({"level": NUM, "lo": NUM, "hi": NUM})})

    def per_position(spec_of) -> Obj:
        return Obj({p: Keys(ranges, spec_of(p)) for p in positions})

    d2p = Obj({"schema": Enum({schema_names["d2_probe"]}), "npz_sha256": HEX64, "fps_all_equal": BOOL,
               "replicates": INT, "seed": INT, "comparisons_per_family": INT, "interval_level": NUM,
               "boundary_ap": NUM, "max_redraw": INT, "probes": Keys(probe_keys, probe, exact=False),
               "point": per_position(lambda p: point_range[p]), "bootstrap": per_position(lambda p: boot),
               "family_a": per_position(lambda p: comparison), "family_b": per_position(lambda p: comparison),
               "limits": lim})
    d3sum = Obj({"videos": INT, "detected": INT, "not_detected": INT, "r_v": qsum(),
                 "reading": Null(Enum({"uniform_shift", "pointwise", "mixed"})), "rms_delta": qsum(),
                 "rms_eps_max": NNUM})
    condition = Obj({"ap": NNUM, "auroc": NNUM, "positive_predictions": INT})
    checkpoint = Obj({"checkpoint_sha256": HEX64, "identity_check": IDENTITY, "repeat_max_abs": NUM, "points": INT,
                      "positives": INT, "own_window": d3sum, "other_video": d3sum,
                      "descriptive": Keys(("a", "b", "c", "d"), condition)})
    d3 = Obj({"schema": Enum({schema_names["d3"]}), "pins_sha256": HEX64,
              "rule": Obj({"rms_factor": NUM, "rms_floor": NUM, "upper": NUM, "lower": NUM, "repeat_stop": NUM}),
              "checkpoints": Keys(d3_keys, checkpoint), "npz_sha256": HEX64, "capacity": CAPACITY,
              "gpu_seconds": NUM, "limits": lim})
    return {"d1": d1, "d2_extract": d2e, "d2_probe": d2p, "d3": d3}


def validate(spec: Obj, payload: Any) -> None:
    spec.check(payload, "")
