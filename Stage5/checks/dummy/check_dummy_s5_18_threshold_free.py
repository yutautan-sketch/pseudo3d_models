from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

# The frozen checker is imported for its FUNCTIONS only; its CLI is out of use while
# internal_test is sealed (FILES.md) and is never run here.
from checks.real_h5 import check_stage5_class_weight_threshold_free as frozen  # noqa: E402
from stage5.evaluation import threshold_free as tf  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-1: threshold-free metrics (management document 7.1).
#
#   [1] the copies equal the frozen checker's functions (bit-for-bit on the
#       same inputs, including ties and single-class inputs);
#   [2] the S5-18 comparison-side rules, recorded separately from [1]:
#       AP defined without negatives, AUROC/FPR undefined per missing class,
#       the all-negative operating point (recall 0, not None), undefined never
#       replaced by 0;
#   [3] ECE: bin boundaries (left-closed, last bin includes 1), empty bins,
#       out-of-range probabilities stop, point weighting.
#
# numpy only. No torch, no real data.
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def cases():
    rng = np.random.default_rng(18)
    yield "random", (rng.random(500) < 0.1).astype(np.int64), rng.random(500)
    yield "ties", (rng.random(400) < 0.2).astype(np.int64), np.round(rng.random(400), 1)
    yield "all tied", np.array([0, 1, 0, 1, 0]), np.full(5, 0.5)
    yield "no negative", np.ones(6, dtype=np.int64), rng.random(6)
    yield "no positive", np.zeros(6, dtype=np.int64), rng.random(6)
    yield "perfect", np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    yield "inverted", np.array([1, 1, 0, 0, 0]), np.array([0.1, 0.2, 0.7, 0.8, 0.9])
    yield "single point", np.array([1]), np.array([0.3])


def test_copies() -> None:
    print("[1] copies equal the frozen checker")
    for name, y, s in cases():
        a = frozen.binary_clf_curve(y, s)
        b = tf.binary_clf_curve(y, s)
        check(all(same(x, z) for x, z in zip(a, b)), f"{name}: binary_clf_curve")
        thresholds, tps, fps = b
        positives, negatives = float(tps[-1]), float(fps[-1])
        check(same(frozen.average_precision(tps, fps, positives), tf.average_precision(tps, fps, positives)),
              f"{name}: average_precision")
        check(same(frozen.roc_auc(tps, fps, positives, negatives), tf.roc_auc(tps, fps, positives, negatives)),
              f"{name}: roc_auc")
        for level in (0.0, 0.01, 0.05, 0.10, 0.5, 1.0):
            kwargs = dict(total_positive=positives, total_negative=negatives, max_fpr=level)
            check(same(frozen.recall_at_max_fpr(thresholds, tps, fps, **kwargs),
                       tf.recall_at_max_fpr(thresholds, tps, fps, **kwargs)), f"{name}: recall_at_max_fpr {level}")


def test_rules() -> None:
    print("[2] S5-18 comparison-side rules")
    y, s = np.ones(4, dtype=np.int64), np.array([0.1, 0.4, 0.6, 0.9])
    ap = tf.ap_value(y, s)
    check(ap["value"] == 1.0, "AP is defined (1.0) with positives and no negatives")
    check(tf.auroc_value(y, s) == {"value": None, "undefined_reason": "no_negative"}, "AUROC undefined: no_negative")
    check(tf.recall_at_fpr(y, s, 0.05) == {"value": None, "undefined_reason": "no_negative"},
          "recall@FPR undefined without negatives (not 0)")
    z = np.zeros(4, dtype=np.int64)
    check(tf.ap_value(z, s) == {"value": None, "undefined_reason": "no_positive"}, "AP undefined without positives")
    check(tf.recall_at_fpr(z, s, 0.05)["undefined_reason"] == "no_positive", "recall@FPR undefined: no_positive")

    # Both classes present, the top score is a negative: no observed threshold satisfies FPR <= 1 %.
    y2 = np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    s2 = np.array([0.99, 0.9, 0.8, 0.3, 0.2, 0.2, 0.1, 0.1, 0.05, 0.01])
    thresholds, tps, fps = tf.binary_clf_curve(y2, s2)
    check(tf.recall_at_max_fpr(thresholds, tps, fps, total_positive=2, total_negative=8, max_fpr=0.01) is None,
          "the frozen rule returns None when no observed threshold is feasible")
    floor = tf.recall_at_fpr(y2, s2, 0.01)
    check(floor["value"] == 0.0 and floor["operating_point"] == "all_negative" and floor["fpr"] == 0.0,
          "the S5-18 rule answers the all-negative operating point: recall 0")
    observed = tf.recall_at_fpr(y2, s2, 0.125)
    check(observed["operating_point"] == "observed_threshold" and observed["value"] == 1.0,
          "a feasible observed threshold is used when one exists (FPR 1/8 -> recall 1)")
    check(tf.is_defined({"value": 0.0}) and not tf.is_defined({"value": None}), "0 is defined, None is not")

    summary = tf.curve_summary(y2, s2)
    check(set(summary["recall_at_fpr"]) == {"0.01", "0.05", "0.10"}, "curve_summary carries FPR 1/5/10 %")
    check(summary["n_positive"] == 2 and summary["n_negative"] == 8, "curve_summary counts")
    for bad, label in ((np.array([0.1, np.nan]), "non-finite"), (np.array([0.1, 1.2]), "above 1")):
        try:
            tf.ap_value(np.array([0, 1]), bad)
            check(False, f"scores {label} are refused")
        except AssertionError:
            check(True, f"scores {label} are refused")


def test_ece() -> None:
    print("[3] ECE bins and weighting")
    edges = np.arange(16) / 15.0
    index = tf.ece_bin_index(edges)
    check(index.tolist() == list(range(15)) + [14], "k/15 lands in bin k; 1.0 lands in the last bin")
    just_below = np.nextafter(edges[1:15], 0.0)
    check(tf.ece_bin_index(just_below).tolist() == list(range(14)), "just below (k+1)/15 stays in bin k")
    check(tf.ece_bin_index(np.array([0.0]))[0] == 0, "0.0 is in bin 0")
    for bad in (np.array([-0.01]), np.array([1.0001])):
        try:
            tf.ece_bin_index(bad)
            check(False, f"{bad[0]} outside [0,1] stops")
        except ValueError:
            check(True, f"{bad[0]} outside [0,1] stops")

    y = np.array([1, 0, 0, 1])
    s = np.array([1.0, 1.0, 0.0, 0.0])
    result = tf.expected_calibration_error(y, s)
    # last bin: mean prob 1.0, positive rate 0.5 -> 0.5; bin 0: mean 0.0, rate 0.5 -> 0.5; weights 2/4 each
    check(abs(result["value"] - 0.5) < 1e-12, "ECE of a hand-computed example")
    check(sum(1 for b in result["bins"] if b["n"] == 0) == 13, "empty bins are listed with n = 0 and contribute 0")
    calibrated = tf.expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0]))
    check(calibrated["value"] == 0.0, "a perfectly calibrated example has ECE 0")
    check(tf.expected_calibration_error(np.array([], dtype=np.int64), np.array([]))["value"] is None,
          "ECE without points is undefined, not 0")


def main() -> int:
    test_copies()
    test_rules()
    test_ece()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 threshold-free checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
