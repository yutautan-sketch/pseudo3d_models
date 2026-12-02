from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# ----------------------------------------------------------------------------
# S5-19.1 aggregation parameters, fixed before any real data (Policy 6.3, report 5.3-2 / 7.2).
#
#   quantile       linear interpolation, Hyndman-Fan type 7 (numpy's default "linear"); no finite value -> None
#   median         q50 of the same method (mean of the two middle values for an even count)
#   concentration  k = 3. Increase share = sum of the 3 largest positive differences / sum of all positive
#                  differences; decrease share = sum of the 3 largest |negative| differences / sum of all
#                  |negative| differences. Fewer than 3 on a side: all of them. A zero total: None. The net sum
#                  is reported apart and never used as a denominator.
#   seed mean      a video's 3-seed mean difference exists only when all three seeds are finite; otherwise it
#                  is undefined with the number of defined seeds (never a 2-seed mean)
#   signs          positive / negative / zero / undefined are counted apart; they are signs, not wins or losses
#                  (the improving direction depends on the metric and is named by the caller)
#
# Standard library only. None is "undefined"; it is never replaced by 0 or by a finite stand-in.
# ----------------------------------------------------------------------------

CONCENTRATION_K = 3
QUANTILE_METHOD = "linear_type7"


def finite(values: Sequence[float | None]) -> list[float]:
    """The finite values, in order. None, NaN and infinities are not finite."""
    out = []
    for value in values:
        if value is None:
            continue
        value = float(value)
        if math.isfinite(value):
            out.append(value)
    return out


def quantile(values: Sequence[float | None], q: float) -> float | None:
    """Type 7: h = (n - 1) q, x[floor h] + (h - floor h)(x[floor h + 1] - x[floor h]) on the sorted finite values."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1]")
    data = sorted(finite(values))
    if not data:
        return None
    h = (len(data) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (h - lo) * (data[hi] - data[lo])


def median(values: Sequence[float | None]) -> float | None:
    return quantile(values, 0.5)


def sign_counts(values: Sequence[float | None]) -> dict[str, int]:
    counts = {"positive": 0, "negative": 0, "zero": 0, "undefined": 0}
    for value in values:
        if value is None or not math.isfinite(float(value)):
            counts["undefined"] += 1
        elif value > 0:
            counts["positive"] += 1
        elif value < 0:
            counts["negative"] += 1
        else:
            counts["zero"] += 1
    return counts


def describe(values: Sequence[float | None]) -> dict[str, Any]:
    """n, undefined count, median, quartiles, min, max and mean of the finite values."""
    data = finite(values)
    out: dict[str, Any] = {"n_total": len(values), "n_defined": len(data), "n_undefined": len(values) - len(data),
                           "median": None, "q1": None, "q3": None, "min": None, "max": None, "mean": None}
    if data:
        out.update(median=median(data), q1=quantile(data, 0.25), q3=quantile(data, 0.75), min=min(data),
                   max=max(data), mean=math.fsum(data) / len(data))
    return out


def paired_summary(differences: Sequence[float | None]) -> dict[str, Any]:
    """The distribution of per-video paired differences with their sign counts."""
    return {**describe(differences), "signs": sign_counts(differences)}


def _side(values: list[float], k: int) -> dict[str, Any]:
    magnitudes = sorted((abs(v) for v in values), reverse=True)
    total = math.fsum(magnitudes)
    used = magnitudes[:k]
    return {"n": len(values), "top_k_used": len(used),
            "top_k_sum": math.fsum(used) if used else 0.0, "total": total,
            "share": None if total == 0 else math.fsum(used) / total}


def concentration(differences: Sequence[float | None], k: int = CONCENTRATION_K) -> dict[str, Any]:
    """Share of the k largest contributions on each side; zero differences belong to neither side."""
    data = finite(differences)
    return {"k": k,
            "increase": _side([v for v in data if v > 0], k),
            "decrease": _side([v for v in data if v < 0], k),
            "net_sum": math.fsum(data) if data else None,
            "n_defined": len(data), "n_undefined": len(differences) - len(data)}


def top_k_members(differences: Mapping[str, float | None], k: int = CONCENTRATION_K) -> dict[str, list[str]]:
    """Which keys make the top k of each side (ties by key order). Private use only: keys can name videos."""
    items = [(key, float(v)) for key, v in differences.items() if v is not None and math.isfinite(float(v))]
    increase = sorted((x for x in items if x[1] > 0), key=lambda x: (-x[1], x[0]))[:k]
    decrease = sorted((x for x in items if x[1] < 0), key=lambda x: (x[1], x[0]))[:k]
    return {"increase": [x[0] for x in increase], "decrease": [x[0] for x in decrease]}


def seed_mean(per_seed: Mapping[int, float | None], seeds: Sequence[int]) -> tuple[float | None, int]:
    """(mean over the seeds, number of defined seeds); the mean exists only when every seed is finite."""
    values = [per_seed.get(seed) for seed in seeds]
    defined = finite(values)
    if len(defined) != len(seeds):
        return None, len(defined)
    return math.fsum(defined) / len(defined), len(defined)


def difference(a: float | None, b: float | None) -> float | None:
    """a - b, undefined when either is."""
    if a is None or b is None:
        return None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    return a - b


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)
