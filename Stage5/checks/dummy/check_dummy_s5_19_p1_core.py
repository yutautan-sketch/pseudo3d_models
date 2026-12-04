from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from checks.dummy import check_dummy_geometry_cli_guard as base  # noqa: E402  (synthetic teacher arrays only)
from stage5.geometry import metrics as mt  # noqa: E402
from stage5.geometry.frame_geometry import frame_universe_of, group_by_frame, video_frame_geometries  # noqa: E402
from stage5.geometry.transform import CropTransform  # noqa: E402
from stage5.geometry.types import CoordSpace, Points2D  # noqa: E402
from stage5.s519p1 import decompose as dc  # noqa: E402
from stage5.s519p1 import distance as dist  # noqa: E402
from stage5.s519p1 import sampling as smp  # noqa: E402
from stage5.s519p1 import shared_schema as ss  # noqa: E402
from stage5.s519p1 import stats  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 synthetic checks of the pure parts (Policy v3 3.1, 6.1-6.4; report 7.2). numpy only (plus the
# synthetic teacher arrays of the S5-17 world). No torch, no real data, nothing written. Run on the real
# machine (Policy 6.2).
#
#   [S] aggregation parameters: type-7 quantiles (hand values and numpy), even-count median, signs kept apart,
#       concentration k = 3 (|negative| order, fewer than 3, zero total), 3-seed mean only when complete
#   [P] sampling: direction per metric, order end -> other end -> centre, ties by manifest order, median over
#       every finite candidate, fewer than 6 finite (no padding), all-same-sign naming, determinism, hashes,
#       nothing identifying in the shared view
#   [K] kernel: empty sets before block sizing, block shapes, budget refusal, chunk boundaries and remainders,
#       nearest in a later target chunk, equality with brute force and metrics._nearest_distance
#   [F] one video: hand-computed states, transitions, common frames, distances, uncovered GT, coverage with S10
#       as uncovered, scale undefined, ignore exclusion, FP classes; P = G; far FP; partial missing;
#       single-point translation through the crop transform; round trip 1e-9 (float64 fixture only)
#   [C] FP-subset classes equal metrics.fp_spatial_classes on the S5-17 world, incl. gt_scale_undefined
#   [D] decompose: video row, cell aggregates, co-movement, seed means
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
# [S]
# ----------------------------------------------------------------------------


def test_stats() -> None:
    check(close(stats.quantile([1, 2, 3, 4], 0.25), 1.75), "S type7 q25")
    check(close(stats.quantile(list(range(1, 11)), 0.9), 9.1), "S type7 q90")
    check(close(stats.median([4, 1, 3, 2]), 2.5), "S even median is the mean of the two middle values")
    check(stats.median([]) is None and stats.median([None, float("nan")]) is None, "S no finite value -> None")
    check(close(stats.median([None, float("nan"), 1.0]), 1.0), "S non-finite values are skipped")
    rng = np.random.default_rng(7)
    for n in (1, 2, 5, 18, 101):
        data = rng.normal(size=n).tolist()
        for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0):
            check(close(stats.quantile(data, q), float(np.quantile(data, q)), 1e-12), f"S equals numpy n={n} q={q}")
    check(stats.sign_counts([1, -1, 0, None, float("nan")]) ==
          {"positive": 1, "negative": 1, "zero": 1, "undefined": 2}, "S signs counted apart")
    c = stats.concentration([5, 4, 3, 2, -1, -10, -0.5, 0, None])
    check(close(c["increase"]["share"], 12 / 14) and c["increase"]["top_k_used"] == 3, "S increase share k=3")
    check(close(c["decrease"]["share"], 1.0) and c["decrease"]["n"] == 3, "S decrease: all three negatives")
    check(close(c["net_sum"], 2.5) and c["n_undefined"] == 1, "S net sum apart, undefined counted")
    d = stats.concentration([-1, -2, -3, -4])
    check(close(d["decrease"]["share"], 9 / 10), "S decrease uses the largest |negative| values")
    check(stats.top_k_members({"a": -1, "b": -2, "c": -3, "d": -4})["decrease"] == ["d", "c", "b"],
          "S top-k members by absolute contribution")
    e = stats.concentration([-2])
    check(e["decrease"]["top_k_used"] == 1 and close(e["decrease"]["share"], 1.0) and e["increase"]["share"] is None,
          "S fewer than k: all present; empty side undefined")
    z = stats.concentration([0, 0])
    check(z["increase"]["share"] is None and z["decrease"]["share"] is None and close(z["net_sum"], 0.0),
          "S zero totals are undefined")
    check(stats.seed_mean({42: 1.0, 100: 2.0, 200: 3.0}, (42, 100, 200)) == (2.0, 3), "S 3-seed mean")
    check(stats.seed_mean({42: 1.0, 100: None, 200: 3.0}, (42, 100, 200)) == (None, 2),
          "S a missing seed makes the mean undefined (no 2-seed mean)")
    check(stats.difference(None, 1) is None and stats.ratio(1, 0) is None, "S undefined propagates")


# ----------------------------------------------------------------------------
# [P]
# ----------------------------------------------------------------------------


def test_sampling() -> None:
    cand = [(f"k{i:02d}", float(i)) for i in range(18)]
    neg = smp.select_cell(cand, worse="negative")
    keys = [x["key"] for x in neg["selected"]]
    check(keys == ["k00", "k01", "k17", "k16", "k08", "k09"], f"P negative-worse order {keys}")
    check([x["position"] for x in neg["selected"]] == [smp.LOWER] * 2 + [smp.UPPER] * 2 + [smp.CENTER] * 2,
          "P position names")
    check(close(neg["record"]["median_all_finite"], 8.5), "P median over every finite candidate")
    pos = smp.select_cell(cand, worse="positive")
    check([x["key"] for x in pos["selected"]] == ["k17", "k16", "k00", "k01", "k08", "k09"], "P positive-worse order")
    check(pos["record"]["sign_classes"] == {"improved": 0, "worsened": 5, "equal": 1},
          "P sign classes from the actual sign (k00 = 0 is equal)")
    same = smp.select_cell([(f"k{i:02d}", 1.0) for i in range(18)], worse="negative")
    check([x["key"] for x in same["selected"]] == ["k00", "k01", "k02", "k03", "k04", "k05"],
          "P ties resolved by manifest order")
    check(same["record"]["sign_classes"] == {"improved": 6, "worsened": 0, "equal": 0},
          "P all-same-sign: ends keep their position names, signs say improved")
    short = smp.select_cell([("a", 1.0), ("b", None), ("c", -2.0), ("d", 3.0), ("e", float("nan")), ("f", 0.5)],
                            worse="negative")
    check(short["record"]["n_selected"] == 4 and short["record"]["shortfall_reason"] == "fewer_than_6_finite_candidates"
          and len({x["key"] for x in short["selected"]}) == 4 and short["record"]["n_undefined"] == 2,
          "P fewer than 6 finite: no padding, reason recorded")
    one = smp.select_cell([("a", 1.0)] + [(f"u{i}", None) for i in range(17)], worse="positive")
    check(one["record"]["n_selected"] == 1 and one["record"]["positions"][smp.UPPER] == 1, "P one finite candidate")
    check(raises(smp.SamplingError, smp.select_cell, [("a", 1.0), ("a", 2.0)], worse="negative"),
          "P repeated keys refused")
    cells = {(s, e): [(f"v{i:02d}", float((i * 7 + s + e) % 18) - 8) for i in range(18)]
             for s in (42, 100, 200) for e in (5, 10, 20)}
    plan = smp.build_plan(cells)
    again = smp.build_plan(cells)
    other = smp.build_plan(cells, seed=smp.SAMPLE_SEED + 1)
    check(plan["n_pairs"] == 54 and plan["expected_pairs"] == 54, "P 54 pairs")
    check(plan["plan_sha256"] == again["plan_sha256"], "P deterministic plan hash")
    check([p["A"] for p in plan["pairs"]] != [p["A"] for p in other["pairs"]] or
          [p["display_id"] for p in plan["pairs"]] != [p["display_id"] for p in other["pairs"]],
          "P another seed gives another assignment")
    check(len({p["display_id"] for p in plan["pairs"]}) == 54, "P display ids unique")
    check(all(p["display_id"].startswith("pair_") and "C0" not in p["display_id"] for p in plan["pairs"]),
          "P display ids carry no condition")
    shared = json.dumps(smp.shared_view(plan))
    check("v0" not in shared and '"A":' not in shared and "display_id" not in shared and "difference" not in shared,
          "P shared view has no key, assignment, order or value")
    # report 13.2: balanced_per_cell_v2 (default) against independent_v1, same selection
    v1 = smp.build_plan(cells, assignment_rule=smp.ASSIGNMENT_V1)
    per_cell = {}
    for p in plan["pairs"]:
        per_cell.setdefault(p["cell"], []).append(p["A"])
    check(plan["assignment_rule"] == smp.ASSIGNMENT_V2 and all(v.count("C0") == 3 and v.count("C1-1") == 3
                                                             for v in per_cell.values()) and len(per_cell) == 9,
          "P v2: every cell 3 / 3")
    check(sum(p["A"] == "C0" for p in plan["pairs"]) == 27, "P v2: 27 / 27 over 9 cells")
    check({(p["cell"], p["key"]) for p in plan["pairs"]} == {(p["cell"], p["key"]) for p in v1["pairs"]}
          and plan["cells"] == v1["cells"], "P v2 keeps the v1 selection")
    check("assignment_rule" not in v1 and v1["plan_sha256"] != plan["plan_sha256"],
          "P v1 plan re-derivable as before (no rule key); v1 and v2 plans differ")
    check(len({(p["cell"], p["key"]) for p in plan["pairs"]}) == 54, "P v2: no repeated pair")
    scaled = {k: [(key, None if v is None else 2.0 * v) for key, v in c] for k, c in cells.items()}
    plan_scaled = smp.build_plan(scaled)
    check([(p["cell"], p["key"], p["A"], p["display_id"]) for p in plan["pairs"]]
          == [(p["cell"], p["key"], p["A"], p["display_id"]) for p in plan_scaled["pairs"]],
          "P v2: the assignment does not depend on the difference values")
    odd = smp.allocate([{"cell": "s042_e05", "key": f"k{i}"} for i in range(5)])
    check(abs(sum(p["A"] == "C0" for p in odd) - sum(p["A"] == "C1-1" for p in odd)) == 1, "P v2: odd cell differs by 1")
    check(raises(smp.SamplingError, smp.allocate, [{"cell": "c", "key": "a"}, {"cell": "c", "key": "a"}]),
          "P v2: a repeated pair stops")
    check(raises(smp.SamplingError, smp.allocate, [{"cell": "c", "key": "a"}], rule="other"), "P unknown rule stops")
    view = smp.shared_view(plan)
    check(view["assignment_rule"] == smp.ASSIGNMENT_V2
          and all(v == {"A_is_C0": 3, "A_is_C1-1": 3} for v in view["assignment_counts_per_cell"].values()),
          "P shared view: rule and per-cell counts only")
    plan2 = dict(plan)
    plan2["seed"] = 1
    check(smp.canonical_sha256({k: v for k, v in plan2.items() if k != "plan_sha256"}) != plan["plan_sha256"],
          "P the hash covers the seed")


# ----------------------------------------------------------------------------
# [K]
# ----------------------------------------------------------------------------


def brute(source, target):
    return np.sqrt(((source[:, None, :] - target[None, :, :]) ** 2).sum(axis=2).min(axis=1))


def test_kernel() -> None:
    check(dist.MAX_PAIRS_PER_BLOCK * dist.BYTES_PER_PAIR_BOUND <= 64_000_000, "K budget bound <= 64 MB")
    check(raises(ValueError, dist.block_shape, 10, 0) and raises(ValueError, dist.block_shape, 0, 10),
          "K empty sets have no block shape (no division by zero)")
    check(dist.nearest_distance(np.empty((0, 2)), np.ones((3, 2))).shape == (0,), "K empty source -> empty result")
    check(raises(ValueError, dist.nearest_distance, np.ones((3, 2)), np.empty((0, 2))), "K empty target refused")
    check(raises(dist.DistanceBudgetError, dist.block_shape, 3, 3, 0), "K a budget below 1 is refused")
    check(dist.block_shape(5, 3, 4) == (1, 3) and dist.block_shape(5, 10, 4) == (1, 4)
          and dist.block_shape(100, 10, 1 << 20) == (100, 10) and dist.block_shape(10, 3 << 20) == (1, 1 << 20),
          "K block shapes")
    rng = np.random.default_rng(11)
    source, target = rng.uniform(0, 50, (7, 2)), rng.uniform(0, 50, (9, 2))
    expected = brute(source, target)
    for budget in (1, 2, 3, 7, 8, 9, 10, 17, 18, 62, 63, 64, 1 << 20):
        got = dist.nearest_distance(source, target, max_pairs=budget)
        check(np.array_equal(got, expected), f"K budget {budget}: equal to brute force")
    later = np.array([[100.0, 0.0], [90.0, 0.0], [80.0, 0.0], [70.0, 0.0], [1.0, 0.0]])
    got = dist.nearest_distance(np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]), later, max_pairs=2)
    check(np.allclose(got, [1.0, 1.0, math.sqrt(2.0)], rtol=0, atol=1e-15), "K nearest in the last target chunk")
    big_s, big_t = rng.uniform(0, 400, (5000, 2)), rng.uniform(0, 400, (300, 2))
    ours = dist.nearest_distance(big_s, big_t)
    theirs = mt._nearest_distance(big_s, big_t)
    check(np.allclose(ours, theirs, rtol=0, atol=1e-12), "K equals metrics._nearest_distance (chunk 2048)")
    check(np.array_equal(ours, dist.nearest_distance(big_s, big_t, max_pairs=4096)), "K split target, same values")
    check(close(dist.NEAR_FACTOR, mt.FP_NEAR_FACTOR), "K near factor is the existing one")


# ----------------------------------------------------------------------------
# [F]
# ----------------------------------------------------------------------------


def video_fixture():
    """Hand-made frames in raw px (see the expectations below)."""
    pts, frames, labels, c0, c1 = [], [], [], [], []

    def add(xy, frame, label, p0, p1):
        pts.append(xy), frames.append(frame), labels.append(label), c0.append(p0), c1.append(p1)

    # f0: G = (0,0),(10,0); C0 predicts G; C1-1 predicts G and a far FP at (100,0). scale 100 -> radius 10.
    add((0, 0), 0, 1, 1, 1), add((10, 0), 0, 1, 1, 1), add((100, 0), 0, 0, 0, 1), add((200, 200), 0, 0, 0, 0)
    # f1: G = (0,0); C0 predicts only a background point at (3,4) (distance 5); C1-1 nothing (S10). scale None.
    add((0, 0), 1, 1, 0, 0), add((3, 4), 1, 0, 1, 0)
    # f2: no GT; C0 predicts a background point (S01); C1-1 nothing (S00).
    add((5, 5), 2, 0, 1, 0), add((6, 6), 2, 0, 0, 0)
    # f3: G = (50,50) predicted by both; an ignore point at (51,51) predicted by both. scale 10.
    add((50, 50), 3, 1, 1, 1), add((51, 51), 3, -1, 1, 1)
    # f4: G = (0,0),(1,0); C0 predicts both; C1-1 nothing (S10). scale 20.
    add((0, 0), 4, 1, 1, 0), add((1, 0), 4, 1, 1, 0)
    label = np.array(labels)
    return dict(frame_order=np.array(frames), point_label=label, valid_mask=label != -1,
                raw_xy=np.array(pts, dtype=np.float64),
                pred={"C0": np.array(c0, dtype=bool), "C1-1": np.array(c1, dtype=bool)},
                scale={0: 100.0, 1: None, 3: 10.0, 4: 20.0}, universe=[0, 1, 2, 3, 4])


def test_video() -> None:
    fx = video_fixture()
    r = dist.analyze_video(**fx)
    c0, c1 = r["conditions"]["C0"], r["conditions"]["C1-1"]
    check(c0["frames"] == {"S11": 4, "S10": 0, "S01": 1, "S00": 0}, f"F C0 states {c0['frames']}")
    check(c1["frames"] == {"S11": 2, "S10": 2, "S01": 0, "S00": 1}, f"F C1-1 states {c1['frames']}")
    t = r["transitions"]
    check(t["S11"]["S11"] == 2 and t["S11"]["S10"] == 2 and t["S01"]["S00"] == 1
          and sum(sum(v.values()) for v in t.values()) == 5, "F transitions C0 -> C1-1")
    check(r["common_frames"] == 2, "F common frames are f0 and f3")
    check(c0["fp_classes"] == {"n_gt_near": 0, "n_gt_frame_far": 0, "n_gt_absent_frame": 1, "n_gt_scale_undefined": 1},
          f"F C0 FP classes {c0['fp_classes']}")
    check(c1["fp_classes"] == {"n_gt_near": 0, "n_gt_frame_far": 1, "n_gt_absent_frame": 0, "n_gt_scale_undefined": 0},
          f"F C1-1 FP classes {c1['fp_classes']}")
    check(c0["n_pred_valid"] == 7 and c1["n_pred_valid"] == 4 and c0["n_pred_ignore"] == 1
          and c1["n_pred_ignore"] == 1, "F positive volume and ignore positives counted apart")
    check(c0["uncovered"] == {"frames": 0, "points": 0} and c1["uncovered"] == {"frames": 2, "points": 3},
          "F uncovered GT (S10) kept")
    check(c0["coverage"]["covered"] == 5 and c0["coverage"]["denominator"] == 5
          and c1["coverage"]["covered"] == 3 and c1["coverage"]["denominator"] == 5
          and close(c1["coverage"]["rate"], 0.6) and c1["coverage"]["scale_undefined_points"] == 1,
          "F coverage: S10 with a scale is not covered; undefined scale apart")
    p2g0, p2g1 = c0["common"]["pred_to_gt"]["raw_px"], c1["common"]["pred_to_gt"]["raw_px"]
    check(close(p2g0["mean"], 0.0) and close(p2g1["mean"], 22.5) and close(p2g1["q75"], 22.5)
          and close(p2g1["q95"], 76.5) and close(p2g1["median"], 0.0), "F far FP: pred->GT values (type 7)")
    check(close(c1["common"]["gt_to_pred"]["raw_px"]["q95"], 0.0), "F far FP: GT->pred unchanged (P = G + far)")
    check(close(r["paired_common"]["pred_to_gt/raw_px/mean"], 22.5)
          and close(r["paired_common"]["gt_to_pred/raw_px/mean"], 0.0), "F paired common differences")
    check(close(c1["common"]["pred_to_gt"]["normalized"]["q95"], 0.765), "F normalized by each frame's scale")
    check(close(c0["all_s11"]["gt_to_pred"]["raw_px"]["mean"], 5 / 6),
          "F all-S11 auxiliary includes f1 (single point translated by 5)")
    check(r["paired_secondary"]["uncovered_points"] == 3 and close(r["paired_secondary"]["coverage_rate"], -0.4),
          "F secondary paired values")

    # P = G: every distance 0; partial missing from P = G: the rest 0, the missing GT known
    label = np.array([1, 1, 1, 0])
    xy = np.array([[0.0, 0.0], [3.0, 0.0], [10.0, 0.0], [40.0, 0.0]])
    full = np.array([1, 1, 1, 0], dtype=bool)
    part = np.array([1, 1, 0, 0], dtype=bool)
    r2 = dist.analyze_video(frame_order=np.zeros(4, int), point_label=label, valid_mask=np.ones(4, bool), raw_xy=xy,
                            pred={"C0": full, "C1-1": part}, scale={0: 100.0}, universe=[0])
    a, b = r2["conditions"]["C0"]["common"], r2["conditions"]["C1-1"]["common"]
    check(close(a["pred_to_gt"]["raw_px"]["q95"], 0) and close(a["gt_to_pred"]["raw_px"]["q95"], 0), "F P = G -> 0")
    check(close(b["pred_to_gt"]["raw_px"]["q95"], 0), "F partial missing: remaining pred->GT 0")
    check(close(b["gt_to_pred"]["raw_px"]["mean"], 7 / 3) and close(b["gt_to_pred"]["raw_px"]["median"], 0),
          "F partial missing: the removed GT point at distance 7")
    # one condition without any common frame: undefined, not 0
    r3 = dist.analyze_video(frame_order=np.zeros(4, int), point_label=label, valid_mask=np.ones(4, bool), raw_xy=xy,
                            pred={"C0": full, "C1-1": np.zeros(4, bool)}, scale={0: None}, universe=[0])
    check(r3["common_frames"] == 0 and r3["paired_common"]["gt_to_pred/raw_px/median"] is None
          and r3["conditions"]["C1-1"]["coverage"]["rate"] is None, "F no common frame / no scale: undefined")
    check(raises(ValueError, dist.analyze_video, frame_order=np.zeros(4, int), point_label=label,
                 valid_mask=np.ones(4, bool), raw_xy=xy, pred={"C0": full, "C1-1": part}, scale={}, universe=[0]),
          "F a GT frame without a scale entry is refused")

    # single-point translation through the crop transform; round trip
    attrs = {"local_preprocess_effective": "resize_shorter_then_offset_crop", "local_resize_scale": 448.0 / 480.0,
             "local_crop_left": 170, "local_crop_top": 0, "raw_width": 640, "raw_height": 480}
    transform = CropTransform.from_attrs(attrs, local_shape_hw=(256, 256))
    local = Points2D(np.array([[100.0, 100.0], [103.0, 104.0]]), CoordSpace.LOCAL_CROP_PX)
    raw = transform.local_to_raw(local)
    r4 = dist.analyze_video(frame_order=np.zeros(2, int), point_label=np.array([1, 0]), valid_mask=np.ones(2, bool),
                            raw_xy=raw.xy, pred={"C0": np.array([False, True]), "C1-1": np.array([True, False])},
                            scale={0: 1.0}, universe=[0])
    expected = 5.0 / (448.0 / 480.0)
    check(close(r4["conditions"]["C0"]["common"]["pred_to_gt"]["raw_px"]["median"], expected, 1e-9)
          and close(r4["conditions"]["C0"]["common"]["gt_to_pred"]["raw_px"]["median"], expected, 1e-9),
          "F single point moved by (3, 4) local -> 5 / s raw")
    back = transform.raw_to_local(raw)
    check(np.allclose(back.xy, local.xy, rtol=0, atol=1e-9), "F local -> raw -> local within 1e-9 (float64 fixture)")


# ----------------------------------------------------------------------------
# [C]
# ----------------------------------------------------------------------------


def test_fp_consistency() -> None:
    arrays = base.teacher_arrays()
    label = arrays["point_label"].astype(np.int64)
    frames = arrays["frame_order"].astype(np.int64)
    # frame 3 keeps only 3 GT points: no component of >= 5 points, so its scale is undefined
    gt3 = np.flatnonzero((frames == 3) & (label == 1))
    label[gt3[3:]] = 0
    valid = label != -1
    attrs = {"local_preprocess_effective": "resize_shorter_then_offset_crop", "local_resize_scale": 448.0 / 480.0,
             "local_crop_left": 170, "local_crop_top": 0, "raw_width": 640, "raw_height": 480}
    transform = CropTransform.from_attrs(attrs, local_shape_hw=(256, 256))
    local = Points2D(arrays["pixel_xy"].astype(np.float64), CoordSpace.LOCAL_CROP_PX)
    raw = transform.local_to_raw(local)
    universe = frame_universe_of(frames)
    gt = valid & (label == 1)
    gt_frames = video_frame_geometries(frames, local, raw, gt, frame_universe=universe, local_bounds_wh=(256, 256))
    scale = {f: mt._gt_scale(gt_frames[f]) for f in group_by_frame(frames, gt)}
    check(scale[3] is None and all(v is not None for f, v in scale.items() if f != 3), "C fixture: one undefined scale")
    preds = {}
    for name, seed in (("C0", 1), ("C1-1", 2)):
        pred = base.prediction(arrays, seed=seed)["pred_label"].astype(bool)
        rng = np.random.default_rng(seed)
        flip = rng.random(pred.shape) < 0.08                      # extra FPs near and far, some FNs
        preds[name] = pred ^ flip
    r = dist.analyze_video(frame_order=frames, point_label=label, valid_mask=valid, raw_xy=raw.xy, pred=preds,
                           scale=scale, universe=universe)
    for name in ("C0", "C1-1"):
        expected = mt.fp_spatial_classes(pred_mask=preds[name], point_label=label, valid_mask=valid,
                                         frame_order=frames, raw_points=raw, gt_frames=gt_frames)
        ours = r["conditions"][name]["fp_classes"]
        check(all(ours[k] == expected[k] for k in dist.FP_CLASSES), f"C {name}: FP subset classes equal existing")
        check(ours["n_gt_scale_undefined"] > 0, f"C {name}: the undefined-scale class is exercised")
        check(r["conditions"][name]["n_pred_valid"] == expected["n_pred_valid"]
              and r["conditions"][name]["n_pred_ignore"] == expected["n_pred_ignore"], f"C {name}: volumes equal")
        dist.check_fp_classes(ours, expected)
    wrong = dict(expected)
    wrong["n_gt_near"] += 1
    check(raises(dist.DistanceConsistencyError, dist.check_fp_classes, ours, wrong), "C a difference stops")


# ----------------------------------------------------------------------------
# [D]
# ----------------------------------------------------------------------------


def row(tp, fp, fn, far, absent, ap, near=0, undefined=0):
    classes = {"n_gt_near": near, "n_gt_frame_far": far, "n_gt_absent_frame": absent,
               "n_gt_scale_undefined": undefined}
    return dc.video_row(counts={"tp": tp, "fp": fp, "fn": fn}, fp_classes=classes,
                        presence={"tp": 1, "fp": 0, "fn": 0}, ap=ap)


def test_decompose() -> None:
    check(raises(ValueError, row, 1, 5, 1, 1, 1, 0.1), "D FP classes must add up to FP")
    r = row(2, 4, 2, 3, 1, 0.5)
    check(r["n_pred_valid"] == 6 and close(r["point_recall"], 0.5) and r["remote_fp"] == 4 and not r["tp0"],
          "D video row")
    check(row(0, 0, 0, 0, 0, None)["point_recall"] is None and row(0, 1, 3, 1, 0, 0.0)["tp0"],
          "D recall undefined without GT; TP0 flagged")
    order = ["a", "b", "c"]
    c0 = {"a": row(5, 10, 5, 8, 2, 0.2), "b": row(5, 10, 5, 8, 2, 0.3), "c": row(5, 10, 5, 8, 2, None)}
    c1 = {"a": row(4, 8, 6, 6, 2, 0.25), "b": row(6, 14, 4, 12, 2, 0.2), "c": row(5, 10, 5, 8, 2, 0.1)}
    out = dc.cell(order, c0, c1, {"C0": {"ap": 0.1}, "C1-1": {"ap": 0.12}}, overall_same_videos=True)
    s = out["shared"]
    check(s["pooled_common_videos"]["C0"]["n_pred_valid"] == 45
          and s["pooled_common_videos"]["C1-1"]["n_pred_valid"] == 47
          and close(s["pooled_ratio_c1_1_over_c0"]["n_pred_valid"], 47 / 45), "D pooled volumes and ratio")
    check(s["paired_video"]["ap"]["n_defined"] == 2 and s["paired_video"]["ap"]["n_undefined"] == 1,
          "D undefined AP stays undefined")
    check(s["co_movement"]["n_pred_valid_vs_remote_fp"] == {"same_sign": 2, "opposite_sign": 0, "either_zero": 1},
          "D co-movement counts")
    check(close(s["concentration"]["remote_fp"]["increase"]["share"], 1.0)
          and close(s["concentration"]["remote_fp"]["decrease"]["share"], 1.0), "D concentration per side")
    text = json.dumps(s)
    # Exact keys: the shared concentration legitimately carries the counts "top_k_used" / "top_k_sum".
    check('"a"' not in text and '"b"' not in text and '"top_k":' not in text and '"differences":' not in text
          and '"n_pred_valid_ratio":' not in text, "D shared part has no key, member or per-video value")
    check(all(set(s["concentration"][m]["increase"]) >= {"top_k_used", "top_k_sum"}
              for m in ("remote_fp", "n_pred_valid", "tp")), "D shared concentration keeps only counts and sums")
    check(out["private"]["top_k"]["remote_fp"] == {"increase": ["b"], "decrease": ["a"]}, "D top-k kept private")
    means = dc.seed_means({42: {"ap": {"a": 1.0, "b": None}}, 100: {"ap": {"a": 2.0, "b": 1.0}},
                           200: {"ap": {"a": 3.0, "b": 1.0}}}, (42, 100, 200), ["a", "b"])
    check(close(means["ap"]["median"], 2.0) and means["ap"]["n_undefined"] == 1
          and means["ap"]["videos_by_defined_seed_count"] == {"0": 0, "1": 0, "2": 1, "3": 1},
          "D seed means: complete only; defined-seed counts kept")


# ----------------------------------------------------------------------------
# [M] missing videos and denominators (report 9.3 S191-R5)
# ----------------------------------------------------------------------------


def test_missing() -> None:
    order = ["a", "b", "c"]
    c0 = {"a": row(5, 10, 5, 8, 2, 0.2), "b": row(5, 10, 5, 8, 2, 0.3)}
    c1 = {"a": row(4, 8, 6, 6, 2, 0.25), "b": row(6, 14, 4, 12, 2, 0.2)}
    overall = {"C0": {"ap": 0.1, "recall_at_fpr": {"0.10": 0.4}}, "C1-1": {"ap": 0.12, "recall_at_fpr": {}}}
    same = dc.cell(order, c0, c1, overall, overall_same_videos=True)["shared"]
    # one condition empty on "c": the caller passes the common videos only and says the label sets differ
    differ = dc.cell(order, c0, c1, overall, overall_same_videos=False)["shared"]
    check(close(same["label_overall"]["ap_difference"], 0.02) and same["label_overall"]["same_videos_as_common"],
          "M label AP difference when both label sets are the common videos")
    check(differ["label_overall"]["ap_difference"] is None and differ["label_overall"]["C0"]["ap"] == 0.1
          and not differ["label_overall"]["same_videos_as_common"],
          "M one condition empty: label AP kept per label, no difference across different sets")
    check(differ["pooled_common_videos"] == same["pooled_common_videos"] and differ["videos"] == 2
          and "ap_pooled" not in json.dumps(differ) and "recall_at_fpr" not in json.dumps(differ["pooled_common_videos"]),
          "M common-video counts carry no label-wide AP / Recall@FPR")
    # every video missing in a cell
    empty = dc.cell(order, {}, {}, overall, overall_same_videos=False)["shared"]
    check(empty["videos"] == 0 and empty["pooled_common_videos"]["C0"]["point_recall"] is None
          and empty["paired_video"]["ap"]["n_total"] == 0 and empty["concentration"]["remote_fp"]["net_sum"] is None,
          "M all videos missing: zero videos, undefined rates, no paired value")
    check(dist.aggregate_cell({})["videos"] == 0, "M distances: all videos missing gives an empty cell")
    # decompose 3-seed means: "c" absent in every seed stays in the population with 0 defined seeds
    diffs = {s: {"ap": {"a": 0.1 * s, "b": 0.2}} for s in (42, 100, 200)}
    diffs[200]["ap"]["b"] = None
    means = dc.seed_means(diffs, (42, 100, 200), order)["ap"]
    check(means["n_total"] == 3 and means["n_undefined"] == 2
          and means["videos_by_defined_seed_count"] == {"0": 1, "1": 0, "2": 1, "3": 1},
          "M decompose seed means keep a video missing in all seeds as undefined (0/3)")
    # distances 3-seed means over the fixed order
    r = dist.analyze_video(**video_fixture())
    keys = ss.SEED_MEAN_DISTANCE_KEYS
    per_seed = {42: {"a": r, "b": r}, 100: {"a": r, "b": r}, 200: {"a": r}}
    sm = dist.seed_mean_summary(per_seed, (42, 100, 200), keys, order)
    check(all(sm[k]["n_total"] == 3 for k in keys)
          and sm["n_pred_valid"]["videos_by_defined_seed_count"] == {"0": 1, "1": 0, "2": 1, "3": 1},
          "M distance seed means: the all-seed-missing video stays (n_total 3, 0/3)")
    allmissing = dist.seed_mean_summary({}, (42, 100, 200), keys, order)
    check(allmissing["coverage_rate"]["n_total"] == 3 and allmissing["coverage_rate"]["n_undefined"] == 3
          and allmissing["coverage_rate"]["videos_by_defined_seed_count"]["0"] == 3,
          "M distance seed means: every video missing is 3 undefined, not an empty population")
    check(raises(ValueError, dist.seed_mean_summary, {42: {"z": r}}, (42, 100, 200), keys, order),
          "M a video outside the validation order stops")


# ----------------------------------------------------------------------------
# [R] shared schema (report 9.3 S191-R4)
# ----------------------------------------------------------------------------


def _ctx(n: int = 3) -> ss.SharedContext:
    return ss.SharedContext(n_videos=n, labels=("C0_s042_e05", "C1-1_s042_e05"), fixed_cells=("s042_e05",),
                            aux_cells=(), seeds=(42, 100, 200), limits=("x",))


def _head(videos: int, n: int = 3) -> dict:
    def prov(label):
        return {"label": label, "kind": "fixed", "epoch": 5, "checkpoint_sha256_16": "0" * 16,
                "manifest_sha256_16": "1" * 16, "evaluation_verified": True, "generation": "training_retained",
                "empty_no_window": n - videos}
    return {"kind": "fixed", "seed": 42, "epoch": 5,
            "provenance": {"C0": prov("C0_s042_e05"), "C1-1": prov("C1-1_s042_e05")},
            "videos_excluded_empty": n - videos}


def rejects(spec, value) -> bool:
    try:
        spec.check(value, "t")
    except ss.SharedSchemaError:
        return True
    return False


def test_schema() -> None:
    order = ["a", "b", "c"]
    c0 = {k: row(5, 10, 5, 8, 2, 0.2) for k in order}
    c1 = {k: row(4, 8 + i, 6, 6 + i, 2, 0.25) for i, k in enumerate(order)}
    overall = {"C0": {"ap": 0.1, "recall_at_fpr": {"0.10": 0.4}}, "C1-1": {"ap": 0.12, "recall_at_fpr": {"0.01": 0.1}}}
    spec = ss.decompose_cell_spec(_ctx(), "fixed")
    good = json.loads(json.dumps({**_head(3), **dc.cell(order, c0, c1, overall, overall_same_videos=True)["shared"]}))
    check(not rejects(spec, good), "R a decompose cell passes its schema")
    empty = json.loads(json.dumps({**_head(0), **dc.cell(order, {}, {}, overall, overall_same_videos=False)["shared"]}))
    check(not rejects(spec, empty), "R an all-missing decompose cell passes its schema")

    def mutated(fn):
        value = json.loads(json.dumps(good))
        fn(value)
        return value
    cases = {
        "unknown top-level key": lambda v: v.update(rows={}),
        "unknown nested key": lambda v: v["pooled_common_videos"]["C0"].update(per_video=[]),
        "per-video row under a metric map": lambda v: v["paired_video"].update(a={"value": 1.0}),
        "member list in concentration": lambda v: v["concentration"]["remote_fp"]["increase"].update(top_k=["a"]),
        "coordinate array for a number": lambda v: v["concentration"]["remote_fp"].update(net_sum=[[0.0, 1.0]]),
        "bool as a count": lambda v: v["pooled_common_videos"]["C0"].update(tp=True),
        "string as a number": lambda v: v["paired_video"]["ap"].update(median="0.1"),
        "count above the video number": lambda v: v["co_movement"]["n_pred_valid_vs_tp"].update(same_sign=4),
        "unknown Recall@FPR level": lambda v: v["label_overall"]["C0"]["recall_at_fpr"].update({"0.20": 0.5}),
        "label of another preset": lambda v: v["provenance"]["C0"].update(label="C1-1_s042_e05"),
        "AP difference across different sets": lambda v: v["label_overall"].update(same_videos_as_common=False),
        "videos do not add up": lambda v: v.update(videos_excluded_empty=1),
        "missing key": lambda v: v.pop("co_movement"),
        "free text": lambda v: v["provenance"]["C0"].update(generation="validation_01"),
    }
    for name, fn in cases.items():
        check(rejects(spec, mutated(fn)), f"R refused: {name}")
    r = dist.analyze_video(**video_fixture())
    dspec = ss.distances_cell_spec(_ctx(), "fixed")
    as_json = lambda value: json.loads(json.dumps(value, default=lambda o: o.item()))  # noqa: E731  (numpy scalars)
    dgood = as_json({**_head(1), **dist.aggregate_cell({"a": r})})
    check(not rejects(dspec, dgood), "R a distances cell passes its schema")
    check(not rejects(dspec, as_json({**_head(0), **dist.aggregate_cell({})})),
          "R an all-missing distances cell passes its schema")
    bad = json.loads(json.dumps(dgood))
    bad["conditions"]["C0"]["points_xy"] = [[0.0, 0.0]]
    check(rejects(dspec, bad), "R refused: coordinate array in a distances condition")
    bad = json.loads(json.dumps(dgood))
    bad["transitions_c0_to_c1_1"]["S11"]["S12"] = 0
    check(rejects(dspec, bad), "R refused: unknown state")
    check(raises(ss.SharedSchemaError, ss.validate, "decompose", {"schema": "other"}, _ctx(), "stage5_x_v1"),
          "R refused: wrong schema / missing top-level keys")
    check(raises(ss.SharedSchemaError, ss.validate, "rows", {}, _ctx(), "x"), "R refused: unknown command")


def main() -> int:
    for test in (test_stats, test_sampling, test_kernel, test_video, test_fp_consistency, test_decompose,
                 test_missing, test_schema):
        print(f"- {test.__name__}")
        test()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-19.1 core checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
