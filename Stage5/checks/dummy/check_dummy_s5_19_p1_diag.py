from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from stage5.s519p1 import diag as dg  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-3 synthetic checks of the torch-free parts (diagnostic plan v5 §15.3 R13 and §10). Synthetic
# arrays only; temporary files are removed. Run on the real machine (the workspace only does syntax checks).
#
#   [A] weighted AP / AUROC: all-ones weights = sklearn (with and without ties); video multiplicity as weight =
#       sklearn on the really duplicated point set (ties included) = sklearn sample_weight          (R13-1, R13-2)
#   [B] bootstrap: a one-class draw is redrawn and counted; more than 1,000 redraws -> not_computable  (R13-3)
#       Bonferroni level 99.375 %, percentile ends, verdict words, near_boundary at 0.005; the control maximum
#       taken inside each replicate
#   [N] D1 ball query = brute force "first 32 by index with d < r"; self selection; the undefined reasons
#       (not saturated, single frame, same position) are counted as such, never as values         (R13-4)
#       GT extent: fewer_than_two / single_position counted; the convex-hull path = brute force
#   [D] D3: detection rule max(10 RMS(eps), 1e-3) incl. eps = 0 and the floor; R_v = 1 for a uniform shift,
#       0 for a zero-mean change; reading words
#   [P] probe: C chosen by grouped CV with per-fold standardization (= a sklearn Pipeline per fold); validation
#       never passed in; sampling deterministic and capped
#   [S] shareable payload: closed strings, keys, non-finite, arrays refused; a valid payload passes
#   [C] CLI helpers: shared JSON refusals (path, alias, existing file), 0600 exclusive private NPZ, capacity
#       refusal before writing; d2-probe end to end on a synthetic feature NPZ (families, stopped controls
#       when the FPS indices differ)
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def close(a, b, tol=1e-12) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# ----------------------------------------------------------------------------


def test_metrics() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    print("[A] weighted AP / AUROC")
    rng = np.random.default_rng(1)
    for ties in (False, True):
        n, groups = 3000, 9
        y = rng.random(n) < 0.1
        score = rng.normal(size=n) + 1.5 * y
        if ties:
            score = np.round(score, 1)
        group = rng.integers(0, groups, n)
        r = dg.rank(score, y, group)
        ones = np.ones(groups)
        check(close(dg.weighted_ap(r, ones), average_precision_score(y, score), 1e-12), f"AP ones ties={ties}")
        check(close(dg.weighted_auroc(r, ones), roc_auc_score(y, score), 1e-12), f"AUROC ones ties={ties}")
        weight = rng.integers(0, 4, groups).astype(np.float64)
        weight[0] = max(weight[0], 1)
        rows = np.concatenate([np.flatnonzero(group == g) for g in range(groups) for _ in range(int(weight[g]))])
        dup_ap = average_precision_score(y[rows], score[rows])
        dup_auc = roc_auc_score(y[rows], score[rows])
        check(close(dg.weighted_ap(r, weight), dup_ap, 1e-10), f"AP duplicated videos ties={ties}")
        check(close(dg.weighted_auroc(r, weight), dup_auc, 1e-10), f"AUROC duplicated videos ties={ties}")
        sw = weight[group]
        check(close(dg.weighted_ap(r, weight), average_precision_score(y, score, sample_weight=sw), 1e-10),
              f"AP sample_weight ties={ties}")
    r = dg.rank(np.array([0.1, 0.2]), np.array([True, True]), np.array([0, 0]))
    check(dg.weighted_ap(r, np.ones(1)) is None, "AP undefined without negatives")
    check(raises(dg.DiagError, dg.rank, np.array([np.nan, 1.0]), np.array([1, 0]), np.array([0, 0])), "NaN score")
    empty = dg.rank(np.zeros(0), np.zeros(0, bool), np.zeros(0, int))
    check(empty.ends.size == 0 and dg.weighted_ap(empty, np.ones(3)) is None
          and dg.weighted_auroc(empty, np.ones(3)) is None, "R2: an empty set ranks and is undefined (no crash)")


def test_bootstrap() -> None:
    print("[B] bootstrap")
    n = 18
    pos = np.zeros(n)
    pos[0] = 5
    neg = np.full(n, 10.0)
    boot = dg.bootstrap_weights(n, [pos], [neg], replicates=200, seed=3)
    check(boot["status"] == "ok" and boot["redraws"] > 0, "one-positive-video draws are redrawn and counted")
    check(boot["weights"].shape == (200, n) and np.all(boot["weights"] @ pos > 0), "every kept draw has a positive")
    check(np.all(boot["weights"].sum(axis=1) == n), "a draw has n videos")
    again = dg.bootstrap_weights(n, [pos], [neg], replicates=200, seed=3)
    check(np.array_equal(again["weights"], boot["weights"]) and again["redraws"] == boot["redraws"], "deterministic")
    lost = dg.bootstrap_weights(n, [pos], [neg], replicates=dg.BOOT_REPLICATES, seed=3)
    check(lost["status"] == "not_computable" and lost["weights"] is None and lost["redraws"] == dg.MAX_REDRAW + 1,
          "more than 1,000 redraws -> not_computable")
    full = dg.bootstrap_weights(n, [np.ones(n)], [np.ones(n)], replicates=50)
    check(full["status"] == "ok" and full["redraws"] == 0, "no redraw when every video has both classes")
    values = np.linspace(-1, 1, 10001)
    iv = dg.interval(values)
    alpha = 0.05 / 8
    check(close(iv["level"], 0.99375, 1e-15), "Bonferroni level 99.375 %")
    check(close(iv["lo"], np.quantile(values, alpha / 2)) and close(iv["hi"], np.quantile(values, 1 - alpha / 2)),
          "percentile ends")
    check(dg.verdict({"lo": 0.01, "hi": 0.2}) == {"result": "above", "near_boundary": False}, "above")
    check(dg.verdict({"lo": 0.004, "hi": 0.2}) == {"result": "above", "near_boundary": True}, "above near")
    check(dg.verdict({"lo": -0.2, "hi": -0.005}) == {"result": "below", "near_boundary": True}, "below near")
    check(dg.verdict({"lo": -0.1, "hi": 0.1}) == {"result": "not_detected", "near_boundary": False}, "not detected")
    # report 38.2 DIAG-R4: near_boundary is independent of the verdict
    check(dg.verdict({"lo": -0.001, "hi": 0.1}) == {"result": "not_detected", "near_boundary": True},
          "R4: an interval containing 0 with an end within 0.005 is near the boundary")
    check(dg.verdict({"lo": -0.1, "hi": 0.004}) == {"result": "not_detected", "near_boundary": True}, "R4: upper end")
    check(dg.verdict({"lo": 0.0, "hi": 0.2}) == {"result": "not_detected", "near_boundary": True}, "R4: an end at 0")
    check(dg.verdict({"lo": 0.005, "hi": 0.2}) == {"result": "above", "near_boundary": True}, "R4: exactly 0.005")
    check(dg.verdict({"lo": 0.0051, "hi": 0.2})["near_boundary"] is False, "R4: just outside 0.005")
    rng = np.random.default_rng(5)
    t, a, b = rng.normal(1, 0.1, 500), rng.normal(0.5, 0.3, 500), rng.normal(0.6, 0.3, 500)
    out = dg.paired_comparison(1.0, [0.5, 0.6], t, [a, b])
    expected = dg.interval(t - np.maximum(a, b))
    check(close(out["interval"]["lo"], expected["lo"]) and close(out["interval"]["hi"], expected["hi"]),
          "the control maximum is taken inside each replicate")
    check(close(out["point"], 0.4), "point = target - max(controls)")
    # replicate AP equals the AP of the duplicated set for one bootstrap row
    from sklearn.metrics import average_precision_score
    y = rng.random(2000) < 0.2
    s = np.round(rng.normal(size=2000) + y, 2)
    g = rng.integers(0, n, 2000)
    r = dg.rank(s, y, g)
    p_per, n_per = dg.class_weights_per_group(y, g, n)
    w = dg.bootstrap_weights(n, [p_per], [n_per], replicates=3, seed=9)["weights"]
    reps = dg.replicate_values(r, w)
    rows = np.concatenate([np.flatnonzero(g == k) for k in range(n) for _ in range(int(w[1][k]))])
    check(close(reps[1], average_precision_score(y[rows], s[rows]), 1e-10), "replicate AP = duplicated-set AP")


def brute_ball(support, frame, q, radius=dg.SA1_RADIUS, nsample=dg.NSAMPLE):
    d = np.linalg.norm(support - support[q], axis=1)
    cand = np.flatnonzero(d < radius)
    chosen = cand[:nsample]
    return cand, chosen, d


def test_ball() -> None:
    print("[N] D1 neighbours and extents")
    rng = np.random.default_rng(7)
    n = 4000
    support = rng.uniform(-0.3, 0.3, (n, 3)).astype(np.float32)
    frame = np.repeat(np.arange(16), n // 16)
    q = rng.choice(n, 64, replace=False)
    res = dg.ball_first_k(support, frame, q)
    ok_n = ok_self = ok_f = ok_s = True
    for i, position in enumerate(q):
        cand, chosen, d = brute_ball(support.astype(np.float64), frame, position)
        ok_n &= res["n_in"][i] == cand.size
        ok_self &= res["self_selected"][i] == (position in chosen)
        if cand.size >= dg.NSAMPLE:
            f_all = frame[cand].max() - frame[cand].min()
            if f_all:
                ok_f &= close(res["f_cov"][i], (frame[chosen].max() - frame[chosen].min()) / f_all)
            ok_s &= close(res["s_cov"][i], d[chosen].max() / d[cand].max())
    check(ok_n, "n_in = brute force (strict d < r)")
    check(ok_self, "self selected = brute force")
    check(ok_f and ok_s, "f_cov / s_cov = brute force (first 32 by index)")
    check(bool(np.any(~res["self_selected"])), "self is not always selected (dense ball)")
    sparse = np.array([[0, 0, 0], [0.05, 0, 0], [1, 1, 1]], dtype=np.float32)
    r2 = dg.ball_first_k(sparse, np.array([0, 1, 2]), np.array([0]))
    check(r2["n_in"][0] == 2 and np.isnan(r2["f_cov"][0]) and r2["f_reason"][0] == 1 and r2["s_reason"][0] == 1,
          "not saturated -> undefined (reason 1), not 1")
    single = rng.uniform(-0.01, 0.01, (64, 3)).astype(np.float32)
    r3 = dg.ball_first_k(single, np.zeros(64, int), np.array([5]))
    check(np.isnan(r3["f_cov"][0]) and r3["f_reason"][0] == 2 and np.isfinite(r3["s_cov"][0]),
          "single frame -> f_cov undefined (reason 2)")
    same = np.zeros((40, 3), dtype=np.float32)
    r4 = dg.ball_first_k(same, np.arange(40), np.array([0]))
    check(np.isnan(r4["s_cov"][0]) and r4["s_reason"][0] == 3 and np.isfinite(r4["f_cov"][0]),
          "same position -> s_cov undefined (reason 3)")
    edge = np.array([[0, 0, 0], [0.1, 0, 0]], dtype=np.float64)
    check(dg.ball_first_k(edge, np.array([0, 1]), np.array([0]))["n_in"][0] == 1, "boundary d = r excluded")
    # extents
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [5, 5, 5], [3, 3, 3], [3, 3, 3]], dtype=np.float64)
    fr = np.array([0, 0, 0, 1, 2, 2])
    ext = dg.gt_extent_per_frame(xyz, fr, np.ones(6, bool))
    check(np.allclose(ext["values"], [np.sqrt(5)]) and ext["undefined"] == {"fewer_than_two": 1, "single_position": 1},
          "GT extent with undefined frames counted")
    big = rng.normal(size=(2500, 3))
    from scipy.spatial.distance import pdist
    e2 = dg.gt_extent_per_frame(big, np.zeros(2500, int), np.ones(2500, bool))
    check(close(e2["values"][0], pdist(big).max(), 1e-9), "convex-hull extent = brute force")
    qs = dg.quantile_summary(np.array([1.0, np.nan, 3.0]), {"x": 1})
    check(qs["n"] == 2 and qs["undefined"] == {"x": 1} and close(qs["quantiles"]["p50"], 2.0), "quantile summary")
    check(dg.quantile_summary(np.zeros(0))["quantiles"] is None, "empty quantile summary")


def test_d3() -> None:
    print("[D] D3 rules")
    zero = np.zeros(100)
    v = dg.d3_video(np.full(100, 0.5), zero)
    check(v["detected"] and close(v["r_v"], 1.0), "uniform shift with eps = 0: detected, R = 1")
    v = dg.d3_video(np.full(100, 5e-4), zero)
    check(not v["detected"] and v["r_v"] is None, "below the 1e-3 floor: not detected")
    delta = np.r_[np.full(50, 1.0), np.full(50, -1.0)]
    v = dg.d3_video(delta, zero)
    check(v["detected"] and close(v["r_v"], 0.0), "zero-mean change: R = 0")
    eps = np.full(100, 0.25)            # binary-exact: RMS(eps) = 0.25, 10 RMS(eps) = 2.5 (no rounding at the edge)
    check(dg.d3_video(np.full(100, 2.5), eps)["rms_eps"] == 0.25, "fixture RMS(eps) is exact")
    check(not dg.d3_video(np.full(100, 2.0), eps)["detected"], "RMS(delta) < 10 RMS(eps): not detected")
    check(dg.d3_video(np.full(100, 2.5), eps)["detected"], "RMS(delta) = 10 RMS(eps): detected")
    check(raises(dg.DiagError, dg.d3_video, np.zeros(0), np.zeros(0)), "empty video refused")
    vids = [dg.d3_video(np.full(10, 1.0), np.zeros(10)), dg.d3_video(np.full(10, 1.0), np.zeros(10)),
            dg.d3_video(np.full(10, 1e-5), np.zeros(10))]
    s = dg.d3_summary(vids)
    check(s["detected"] == 2 and s["not_detected"] == 1 and s["reading"] == "uniform_shift", "summary uniform")
    s = dg.d3_summary([dg.d3_video(delta, zero)] * 3)
    check(s["reading"] == "pointwise", "summary pointwise")
    mixed = np.r_[np.full(50, 2.0), np.full(50, 0.0)]
    s = dg.d3_summary([dg.d3_video(mixed, zero)])
    check(s["reading"] == "mixed", "summary mixed (R = 0.5)")
    check(dg.d3_summary([vids[2]])["reading"] is None, "nothing detected -> no reading")


def test_probe() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    print("[P] probe and sampling")
    rng = np.random.default_rng(11)
    n = 1200
    groups = rng.integers(0, 24, n)
    y = (rng.random(n) < 0.5).astype(int)
    x = rng.normal(size=(n, 6)) * np.array([1, 10, 100, 1, 1, 1]) + np.outer(y, [1, 0, 0, 0.5, 0, 0])
    x[:, 2] += groups * 50.0           # a per-video offset: a leak through global standardization would show
    fit = dg.fit_probe(x, y, groups)
    ref = {}
    for c in dg.PROBE_CS:
        aps = []
        for tr, te in GroupKFold(n_splits=dg.PROBE_FOLDS).split(x, y, groups):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=dg.DIAG_SEED))
            pipe.fit(x[tr], y[tr])
            aps.append(average_precision_score(y[te], pipe.decision_function(x[te])))
        ref[c] = float(np.mean(aps))
    check(all(close(fit["cv_ap"][c], ref[c], 1e-6) for c in dg.PROBE_CS), "CV AP = per-fold standardized pipeline")
    glob = {}
    xs = (x - x.mean(0)) / x.std(0)
    for c in dg.PROBE_CS:
        aps = []
        for tr, te in GroupKFold(n_splits=dg.PROBE_FOLDS).split(x, y, groups):
            m = LogisticRegression(C=c, max_iter=2000, random_state=dg.DIAG_SEED).fit(xs[tr], y[tr])
            aps.append(average_precision_score(y[te], m.decision_function(xs[te])))
        glob[c] = float(np.mean(aps))
    check(any(abs(glob[c] - ref[c]) > 1e-6 for c in dg.PROBE_CS), "the fixture can tell a global standardization apart")
    check(fit["C"] == max(dg.PROBE_CS, key=lambda c: (ref[c], -c)), "C = best CV AP (ties -> smaller C)")
    final = make_pipeline(StandardScaler(), LogisticRegression(C=fit["C"], max_iter=2000, random_state=dg.DIAG_SEED))
    final.fit(x, y)
    xv = rng.normal(size=(50, 6))
    check(np.allclose(dg.probe_score(fit, xv), final.decision_function(xv), rtol=1e-5, atol=1e-6), "final refit on all of T")
    check(fit["status"] == "ok" and fit["folds_used"] == dg.PROBE_FOLDS and fit["not_converged"] == 0, "status ok")
    few = dg.fit_probe(x[:20], y[:20], np.arange(20) % 3)
    check(few["status"] == "too_few_videos" and few["model"] is None, "R3: fewer videos than folds -> no model")
    check(dg.fit_probe(x, np.zeros(n, int), groups)["status"] == "one_class", "R3: T with one class")
    y_video = (groups < 2).astype(int)                     # only 2 of 24 videos positive: some test folds lack them
    one = dg.fit_probe(x, y_video, groups)
    check(one["status"] == "fold_one_class" and one["fold_one_class"] > 0 and one["C"] is None
          and one["model"] is None, "R3: a one-class fold is not dropped silently (no C from the rest)")
    check(raises(dg.DiagError, dg.probe_score, one, x[:3]), "R3: a failed probe has no score")
    saved = dg.PROBE_MAX_ITER
    try:
        dg.PROBE_MAX_ITER = 1                              # synthetic only: force non-convergence
        nc = dg.fit_probe(x, y, groups)
    finally:
        dg.PROBE_MAX_ITER = saved
    check(nc["status"] == "not_converged" and nc["not_converged"] > 0 and nc["model"] is None,
          "R3: CV non-convergence is detected and not a success")
    original, calls = dg._fit_logistic, {"n": 0}

    def final_fails(xx, yy, c, seed):
        calls["n"] += 1
        model, _ok = original(xx, yy, c, seed)
        return model, calls["n"] <= dg.PROBE_FOLDS * len(dg.PROBE_CS)   # the last (final refit) "does not converge"

    dg._fit_logistic = final_fails
    try:
        fr = dg.fit_probe(x, y, groups)
    finally:
        dg._fit_logistic = original
    check(fr["status"] == "not_converged" and fr["model"] is None and calls["n"] == dg.PROBE_FOLDS * len(dg.PROBE_CS) + 1,
          "R3: final-refit non-convergence is detected")
    cand = np.arange(10000)
    a = dg.uniform_indices(cand, 4096, dg.window_rng(1, 2, 3))
    b = dg.uniform_indices(cand, 4096, dg.window_rng(1, 2, 3))
    check(a.size == 4096 and np.array_equal(a, b) and np.all(np.diff(a) > 0), "uniform: capped, sorted, deterministic")
    check(not np.array_equal(a, dg.uniform_indices(cand, 4096, dg.window_rng(1, 2, 4))), "another window key differs")
    labels = np.r_[np.ones(100, int), np.zeros(1000, int), -np.ones(50, int)]
    sup = labels != -1
    st = dg.stratified_indices(labels, sup, 256, dg.window_rng(1))
    check(int((labels[st] == 1).sum()) == 100 and int((labels[st] == 0).sum()) == 256 and np.all(sup[st]),
          "stratified: each class capped, ignore excluded")


def test_shareable() -> None:
    print("[S] shareable payload")
    good = {"schema": "stage5_s5_19_1_d1_v1", "n": 3, "rate": 0.5, "ok": True, "none": None,
            "result": "above", "sha": "a" * 64, "list": [1, 2.0, "pointwise"]}
    check(not raises(dg.DiagError, dg.check_shareable, good), "a valid payload passes")
    for bad, what in (({"x": "validation_03"}, "alias"), ({"x": "/mnt/data/x"}, "path"), ({"x": float("nan")}, "NaN"),
                      ({"X": 1}, "upper-case key"), ({"x": np.zeros(2)}, "array"), ({"x": "free text"}, "free text"),
                      ({"x": "a" * 63}, "short hash"), ({"a b": 1}, "key with space")):
        check(raises(dg.DiagError, dg.check_shareable, bad), f"refused: {what}")


def test_cli_helpers() -> None:
    import diagnose_stage5_s5_19_p1 as cli
    import evaluate_stage5_geometry as geo

    print("[C] CLI helpers and d2-probe end to end")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        test_shared_shapes(cli, tmp)
        priv = tmp / "private"
        old = os.umask(0o022)
        try:
            npz = cli.write_npz(priv, "x_DO_NOT_SHARE.npz", {"a": np.arange(3)})
        finally:
            os.umask(old)
        check(stat.S_IMODE(npz.stat().st_mode) == 0o600, "private NPZ 0600 under umask 022")
        check(raises(cli.DiagStop, cli.write_npz, priv, "x_DO_NOT_SHARE.npz", {"a": np.arange(3)}), "NPZ not overwritten")

        budget_root = tmp / "budget_root"          # its own empty root: other files of this test do not count
        budget_root.mkdir()
        (budget_root / "used.bin").write_bytes(b"x" * 9_000)

        class A:
            diag_private_root = str(budget_root)
            private_budget_bytes = 10_000

        check(raises(cli.DiagStop, cli.check_capacity, A, 10 ** 6), "capacity refusal before writing")
        check(cli.check_capacity(A, 10) == {"used_before": 9_000, "planned": 10, "budget": 10_000},
              "capacity within budget counts what is already used")
        check(raises(cli.DiagStop, cli.check_capacity, A, 1_001), "capacity: used + planned over the budget refused")

        # d2-probe end to end on a synthetic feature NPZ
        rng = np.random.default_rng(13)
        arrays = {}
        dims = {"stem": 8, "decoder_final": 8, "sa2": 12, "sa4": 16}
        sets = {"E": ("stem", "decoder_final"), "E_sa2": ("sa2",), "E_sa4": ("sa4",),
                "T": ("stem", "decoder_final"), "T_sa2": ("sa2",), "T_sa4": ("sa4",)}
        for name, layers in sets.items():
            evaluation = name.startswith("E")
            n_v = 18 if evaluation else 24
            n = 3000 if evaluation else 2400
            group = np.r_[np.arange(n_v), rng.integers(0, n_v, n - n_v)].astype(np.int16)   # first n_v: one per video
            pos = rng.random(n) < (0.1 if evaluation else 0.5)
            pos[:n_v] = True
            arrays[f"{name}__group"], arrays[f"{name}__positive"] = group, pos
            arrays[f"{name}__input"] = (rng.normal(size=(n, 5)) + 0.3 * pos[:, None]).astype(np.float32)
            for layer in layers:
                arrays[f"{name}__trained_{layer}"] = (rng.normal(size=(n, dims[layer])) + 1.0 * pos[:, None]
                                                      ).astype(np.float16)
                arrays[f"{name}__random_{layer}"] = rng.normal(size=(n, dims[layer])).astype(np.float16)
            if evaluation:
                arrays[f"{name}__head"] = (1 / (1 + np.exp(-(rng.normal(size=n) + 0.5 * pos)))).astype(np.float32)
                gt = rng.random(n) < 0.6
                gt[:n_v] = True
                arrays[f"{name}__gt_frame"] = gt
        for fps_equal in (True, False):
            arrays["fps_all_equal"] = np.asarray(fps_equal)
            path = tmp / f"features_{fps_equal}.npz"
            np.savez(path, **arrays)
            from stage5.utils.split_identity import file_sha256
            shared = tmp / f"probe_{fps_equal}.json"
            rc = cli.main(["d2-probe", "--features_npz", str(path), "--features_npz_sha256", file_sha256(path),
                           "--replicates", "200", "--diag_private_root", str(tmp),
                           "--private_out_dir", str(tmp / f"session_{fps_equal}"), "--shared_json", str(shared)])
            check(rc == 0 and shared.is_file(), f"d2-probe exit 0 (fps_equal={fps_equal})")
            if rc != 0:
                continue
            payload = json.loads(shared.read_text())
            fa, fb = payload["family_a"], payload["family_b"]
            check(set(fa) == set(cli.POSITIONS) and all(set(fa[p]) == set(cli.RANGES) for p in fa),
                  "family A covers 4 positions x 2 ranges")
            check(all(fb[p][r]["status"] == "ok" for p in fb for r in fb[p]), "family B computed everywhere")
            stopped = {p for p in fa if fa[p]["all_frames"]["status"] == "stopped"}
            check(stopped == (set() if fps_equal else set(cli.FPS_DEPENDENT)),
                  f"random-control comparisons stopped only when FPS differs (fps_equal={fps_equal})")
            check(fa["stem"]["all_frames"]["result"] == "above", "a planted signal is detected (family A, stem)")
            check(close(payload["interval_level"], 0.99375, 1e-12), "shared interval level")
        # R2 / R3 through the CLI: sa4 GT frames empty, sa2 GT frames one class, T_sa4 one class (probe fails)
        degenerate = dict(arrays)
        degenerate["fps_all_equal"] = np.asarray(True)
        degenerate["E_sa4__gt_frame"] = np.zeros_like(arrays["E_sa4__gt_frame"])
        degenerate["E_sa2__gt_frame"] = ~arrays["E_sa2__positive"]
        degenerate["T_sa4__positive"] = np.zeros_like(arrays["T_sa4__positive"])
        path_d = tmp / "features_degenerate.npz"
        np.savez(path_d, **degenerate)
        shared_d = tmp / "probe_degenerate.json"
        rc = cli.main(["d2-probe", "--features_npz", str(path_d), "--features_npz_sha256", file_sha256(path_d),
                       "--replicates", "200", "--diag_private_root", str(tmp),
                       "--private_out_dir", str(tmp / "session_degenerate"), "--shared_json", str(shared_d)])
        check(rc == 0 and shared_d.is_file(), "R2/R3: d2-probe completes with empty / one-class sets and a failed probe")
        if rc == 0:
            pd = json.loads(shared_d.read_text())
            fa, fb, pt = pd["family_a"], pd["family_b"], pd["point"]
            check(pt["sa4"]["gt_frames"] == {"points": 0, "positives": 0, "status": "not_computable", "reason": "empty"},
                  "R2: the empty set is recorded with its count and reason")
            check(fa["sa4"]["gt_frames"] == {"status": "not_computable", "reason": "empty"}
                  and fb["sa4"]["gt_frames"]["reason"] == "empty", "R2: comparisons on the empty set: not computable")
            check(pt["sa2"]["gt_frames"]["reason"] == "one_class" and fa["sa2"]["gt_frames"]["reason"] == "one_class",
                  "R2: a one-class set is told apart from an empty one")
            check(pd["probes"]["e_sa4__trained_sa4"]["status"] == "one_class"
                  and fa["sa4"]["all_frames"] == {"status": "not_computable", "reason": "probe_failed"}
                  and fb["sa4"]["all_frames"]["reason"] == "probe_failed", "R3: a failed probe -> its comparisons")
            check(fa["stem"]["all_frames"]["status"] == "ok" and fa["sa2"]["all_frames"]["status"] == "ok"
                  and fb["decoder_final"]["gt_frames"]["status"] == "ok", "R2: the other comparisons are kept")
            check(pd["bootstrap"]["sa4"]["gt_frames"] == {"status": "not_run", "redraws": 0, "reason": "empty"},
                  "R2: no bootstrap on an empty set")
        check(cli.main(["d2-probe", "--features_npz", str(path), "--features_npz_sha256", "0" * 64,
                        "--diag_private_root", str(tmp), "--private_out_dir", str(tmp / "s_bad"),
                        "--shared_json", str(tmp / "bad.json")]) == 2, "a wrong NPZ hash stops (exit 2)")


def test_identity_check() -> None:
    """The identity check against the REAL reader classes (PredictionArrays, the evaluation accumulator); only
    the two file readers are replaced by synthetic arrays (the real-data run stopped on this path, report 41)."""
    import diagnose_stage5_s5_19_p1 as cli
    from stage5.utils.geometry_inputs import PredictionArrays

    print("[I] identity check with the real reader classes")
    rng = np.random.default_rng(23)
    n = 500
    windows = []
    for start in (0, 200):
        idx = np.arange(start, start + 300)
        labels = (rng.random(300) < 0.1).astype(np.int64)
        windows.append({"index": idx, "labels": labels, "valid": np.ones(300, bool)})
    labels = np.zeros(n, np.int64)
    for w in windows:
        labels[w["index"]] = w["labels"]
    for w in windows:
        w["labels"] = labels[w["index"]]
    probs = []
    for w in windows:
        p1 = rng.random(300).astype(np.float32)
        probs.append(np.stack([1 - p1, p1], axis=1).astype(np.float32))
    total = np.zeros((n, 2))
    votes = np.zeros(n)
    for w, p in zip(windows, probs):
        total[w["index"]] += p.astype(np.float64)
        votes[w["index"]] += 1
    agg = (total / votes[:, None]).astype(np.float32)
    saved_ok = PredictionArrays(np.argmax(agg, axis=1) == 1, agg[:, 1].astype(np.float64), votes.astype(np.int64), 0)

    class Teacher:
        n_points = n

    class Video:
        teacher = Teacher()

    class Label:
        ctx = run = None

    originals = (cli.geo.load_video, cli.geo.load_prediction)
    try:
        for saved, expect, what in ((saved_ok, True, "identical"),
                                    (PredictionArrays(saved_ok.pred_label, saved_ok.prob_femur + 2e-4,
                                                      saved_ok.vote_count, 0), False, "prob shifted by 2e-4")):
            cli.geo.load_video = lambda *a, **k: Video()
            cli.geo.load_prediction = lambda *a, _s=saved, **k: _s
            check_ = cli.IdentityCheck()
            check_.video(None, Label(), "x", None, n, windows, probs)
            r = check_.result()
            check(r["passed"] is expect and r["points"] == n, f"identity check through PredictionArrays: {what}")
            if expect:
                check(r["argmax_agreement"] == 1.0 and r["max_abs_prob_diff"] == 0.0, "identical -> exact")
    finally:
        cli.geo.load_video, cli.geo.load_prediction = originals


def test_shared_shapes(cli, tmp: Path) -> None:
    """Report 38.2 DIAG-R1: the shapes of all four commands through write_shared, and refusals on that path."""
    import copy

    from stage5.utils.split_identity import file_sha256  # noqa: F401  (import check only)

    rng = np.random.default_rng(17)
    # d1 from the same builders the command uses
    support = rng.uniform(-0.2, 0.2, (3000, 3)).astype(np.float32)
    res = dg.ball_first_k(support, np.repeat(np.arange(15), 200), np.arange(0, 3000, 50))
    half = {k: v[:30] for k, v in res.items()}
    rest = {k: v[30:] for k, v in res.items()}
    feat_pos = [rng.random(500) < 0.2 for _ in range(3)]
    d1 = cli.d1_shared(videos=3, windows=7, m_values=[2, 3, 2], queries={"positive": [half], "background": [rest]},
                       extents=[np.array([0.3, 0.4])], undefined={"fewer_than_two": 1, "single_position": 0},
                       feat_score={"intensity": [rng.random(500) for _ in range(3)],
                                   "confidence": [rng.random(500) for _ in range(3)]},
                       feat_pos=feat_pos, feat_group=[np.full(500, k) for k in range(3)])
    d1_empty = cli.d1_shared(videos=1, windows=1, m_values=[1], queries={"positive": [], "background": []},
                             extents=[], undefined={"fewer_than_two": 0, "single_position": 0},
                             feat_score={"intensity": [], "confidence": []}, feat_pos=[], feat_group=[])
    hexa = "0" * 64
    ident = {"points": 10, "argmax_agreement": 1.0, "max_abs_prob_diff": 0.0, "argmax_threshold": 0.999,
             "prob_threshold": 1e-4, "passed": True}
    cap = {"used_before": 0, "planned": 10, "budget": 10 ** 9}
    sets = ("e", "e_sa2", "e_sa4", "t", "t_sa2", "t_sa4")
    d2e = cli.d2_extract_shared(checkpoint_sha256=hexa, pins_sha256=hexa, identity=ident,
                                fps_stats={"windows": 4, "equal": 4, "by_stage_unequal": {s: 0 for s in
                                                                                          ("sa1", "sa2", "sa3", "sa4")}},
                                counts={k: 5 for k in sets}, positives={k: 1 for k in sets}, m_train=[1, 2, 0],
                                run_seed=42, npz_sha256=hexa, npz_bytes=100, capacity=cap, gpu_seconds=1.5)
    z = {c: rng.normal(size=400) for c in "abcd"}
    pv = [{"c": dg.d3_video(rng.normal(size=50), np.zeros(50)), "d": dg.d3_video(np.full(50, 1e-5), np.zeros(50))}
          for _ in range(3)]
    block = cli.d3_checkpoint_shared(checkpoint_sha256=hexa, identity=ident, repeat_max=0.0, z=z,
                                     positive=rng.random(400) < 0.3, group=np.repeat(np.arange(3), [100, 150, 150]),
                                     n_videos=3, per_video=pv)
    d3 = cli.d3_shared(pins_sha256=hexa, checkpoints={"e05": block, "e10": block, "e20": block}, npz_sha256=hexa,
                       capacity=cap, gpu_seconds=2.0)
    for name, payload in (("d1", d1), ("d1", d1_empty), ("d2_extract", d2e), ("d3", d3)):
        out = tmp / f"shape_{name}_{id(payload)}.json"
        try:
            cli.write_shared(out, payload, name)
            ok = out.is_file()
        except Exception as error:  # noqa: BLE001
            print(f"    {name}: {error}")
            ok = False
        check(ok, f"R1: the {name} shape built by the command passes write_shared")
    check(raises(cli.DiagStop, cli.write_shared, tmp / f"shape_d1_{id(d1)}.json", d1, "d1"), "no overwrite")

    def refused(payload, command: str, what: str) -> None:
        out = tmp / f"refused_{abs(hash(what))}.json"
        check(raises(dg.DiagError, cli.write_shared, out, payload, command) and not out.exists(),
              f"R1: refused through write_shared and nothing written: {what}")

    bad = copy.deepcopy(d1)
    bad["queries"]["positive"]["n_in"]["quantiles"]["p50"] = np.array([1.0, 2.0])
    refused(bad, "d1", "a numpy array (before conversion)")
    bad = copy.deepcopy(d1)
    bad["queries"]["positive"]["n_in"]["quantiles"]["p50"] = [1.0, 2.0]
    refused(bad, "d1", "a list of numbers")
    bad = copy.deepcopy(d1)
    bad["per_video"] = {"v00": 1}
    refused(bad, "d1", "an unknown top-level key")
    bad = copy.deepcopy(d3)
    bad["checkpoints"]["e10"]["own_window"]["values"] = [0.1, 0.2, 0.3]
    refused(bad, "d3", "per-video values as a list")
    bad = copy.deepcopy(d3)
    bad["checkpoints"]["e07"] = block
    refused(bad, "d3", "a key outside the closed set")
    bad = copy.deepcopy(d2e)
    bad["points"]["validation_03"] = 5
    refused(bad, "d2_extract", "a per-video map entry")
    bad = copy.deepcopy(d2e)
    bad["npz_bytes"] = "100"
    refused(bad, "d2_extract", "a wrong type")
    bad = copy.deepcopy(d2e)
    bad["limits"] = list(bad["limits"]) + [1.0]
    refused(bad, "d2_extract", "a number inside the limit strings")
    bad = copy.deepcopy(d2e)
    del bad["fps"]
    refused(bad, "d2_extract", "a missing key")
    refused(d1, "d3", "one command's payload under another command's shape")


def main() -> int:
    for test in (test_metrics, test_bootstrap, test_ball, test_d3, test_probe, test_shareable, test_identity_check,
                 test_cli_helpers):
        test()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        print("FAILED")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
