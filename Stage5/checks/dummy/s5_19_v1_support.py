"""S5-19 S19-4e-2: helpers shared by the V1 case modules (results, stop codes, case registration).

A case function returns {"status", "reasons", "values"}; the runner (check_dummy_s5_19_v1.py) turns it into one
result line of s5_19_verify_common. Statuses are never upgraded: a failed check is "fail", a broken fixture or
an unexpected exception inside the case is "error", an L-1 noise above 1e-4 stays "inconclusive".
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping

import s5_19_verify_common as vc

Result = dict[str, Any]


def result(status: str, reasons: Iterable[str] = (), **values: Any) -> Result:
    if status not in vc.STATUSES:
        raise ValueError(f"status {status!r}")
    return {"status": status, "reasons": [str(r) for r in reasons], "values": values}


def verdict(checks: Mapping[str, bool], **values: Any) -> Result:
    """pass only when every named check holds; the failed names are the reasons."""
    failed = [name for name, ok in checks.items() if not ok]
    return result("fail" if failed else "pass", failed, checks={k: bool(v) for k, v in checks.items()}, **values)


def from_comparator(name: str, comparison: Mapping[str, Any], **values: Any) -> Result:
    """A comparator result (vc.compare_*) as a case result, its status kept as it is."""
    return result(comparison["status"], [f"{name}:{r}" for r in comparison.get("reasons", [])],
                  **{name: dict(comparison)}, **values)


def combine(parts: Mapping[str, Result]) -> Result:
    """Several sub-results of one case: the worst status wins (error > fail > inconclusive > needs_review)."""
    status = vc.worst_status(part["status"] for part in parts.values())
    reasons = [f"{name}:{reason}" for name, part in parts.items() for reason in part["reasons"]]
    return result(status, reasons, parts={name: {"status": part["status"], **part["values"]}
                                          for name, part in parts.items()})


STRUCTURAL_REASONS = frozenset({"grad_keys", "none_vs_tensor", "grad_shape"})
NOISE_METHOD = ("L-1: three checkpoint-free repeats on the same state and input, three pairs, "
                "noise_total = max total relative L2, T = min(2e-4, max(1e-5, 2 noise_total))")


def l1_threshold(repeats: list[Any]) -> dict[str, Any]:
    """The L-1 threshold of one G comparison (matrix 7.1) from three checkpoint-free repeats.

    Nothing is turned into a zero noise: a comparator error, a structural mismatch or a missing / null total
    between repeats is an error; repeats that already differ beyond the comparator (not reproducible) or a noise
    above 1e-4 are inconclusive. Only status "pass" carries a threshold."""
    if len(repeats) != 3:
        return {"status": "error", "reasons": [f"noise_needs_three_repeats_got_{len(repeats)}"], "method": NOISE_METHOD}
    pairs = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        comparison = vc.compare_gradients(repeats[i], repeats[j], vc.T_MAX)
        total = comparison.get("grad_total_rel")
        pairs.append({"pair": [i, j], "status": comparison["status"], "reasons": comparison.get("reasons", []),
                      "grad_total_rel": total})
        if comparison["status"] == "error" or STRUCTURAL_REASONS & set(comparison.get("reasons", [])) \
                or total is None:
            return {"status": "error", "reasons": [f"noise_pair_{i}{j}_invalid"], "pairs": pairs,
                    "method": NOISE_METHOD}
        if comparison["status"] != "pass":
            return {"status": "inconclusive", "reasons": [f"noise_pair_{i}{j}_not_reproducible"], "pairs": pairs,
                    "method": NOISE_METHOD}
    noise = max(pair["grad_total_rel"] for pair in pairs)
    threshold = vc.gradient_threshold(noise)
    return {**threshold, "reasons": list(threshold.get("reasons", [])), "pairs": pairs, "noise_total": noise,
            "method": NOISE_METHOD}


def g_compare(reference: Any, other: Any, repeats: list[Any], *, comparison_path: str) -> Result:
    """G with its own L-1 threshold. A threshold that is not "pass" is the result (never a pass), and the
    measured noise, the pairs and the two paths are kept in the values."""
    threshold = l1_threshold(repeats)
    noise = {"threshold": threshold, "comparison_path": comparison_path,
             "noise_path": "checkpoint-free repeats (use_checkpoint=False)"}
    if threshold["status"] != "pass":
        return result(threshold["status"], [f"noise:{r}" for r in threshold["reasons"]], **noise)
    return from_comparator("gradient", vc.compare_gradients(reference, other, threshold["threshold"]), **noise)


def stop_code(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> str | None:
    """The S519Error code the call stops with; None when it does not stop; other:<type> for any other exception
    (never counted as the expected stop)."""
    from stage5.s519.errors import S519Error

    try:
        fn(*args, **kwargs)
    except S519Error as error:
        return error.code
    except Exception as error:  # noqa: BLE001 - reported, never accepted as the expected stop
        return f"other:{type(error).__name__}:{str(error)[:160]}"
    return None


def raises(fn: Callable[..., Any], exception: type[BaseException], *args: Any, **kwargs: Any) -> str | None:
    """None if `fn` raised exactly an instance of `exception`, else what happened instead."""
    try:
        fn(*args, **kwargs)
    except exception:
        return None
    except Exception as error:  # noqa: BLE001
        return f"other:{type(error).__name__}:{str(error)[:160]}"
    return "no_exception"


def stops(expected: Mapping[str, tuple[Callable[[], Any], str]]) -> Result:
    """Each named call must stop with its code (S criterion)."""
    observed = {name: stop_code(call) for name, (call, _code) in expected.items()}
    checks = {name: observed[name] == code for name, (_call, code) in expected.items()}
    return verdict(checks, observed=observed, expected={name: code for name, (_c, code) in expected.items()})


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return a is not None and b is not None and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


class Registry:
    """verification ID -> (setup, case function, uses_fixture). setup() runs once per process (one ID per
    process); case(shared, condition) runs once per condition of V1_CASES[ID]."""

    def __init__(self) -> None:
        self.cases: dict[str, tuple[Callable[[], Any] | None, Callable[[Any, str], Result], bool]] = {}

    def case(self, verification_id: str, *, setup: Callable[[], Any] | None = None, fixture: bool = True):
        def register(fn: Callable[[Any, str], Result]) -> Callable[[Any, str], Result]:
            if verification_id in self.cases:
                raise ValueError(f"{verification_id} registered twice")
            self.cases[verification_id] = (setup, fn, fixture)
            return fn
        return register
