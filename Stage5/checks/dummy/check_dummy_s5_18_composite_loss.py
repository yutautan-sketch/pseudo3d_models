from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from stage5.training.losses import (  # noqa: E402
    CompositeCEDiceLoss,
    CrossEntropySegmentationLoss,
    build_loss,
    dice_window_flags,
    soft_dice_terms,
)

# ----------------------------------------------------------------------------
# S5-18 S18-2: soft Dice and the composite loss (management document 5.1 / 5.2 / 10).
#
#   [1] finite values: extreme logits, all-ignore, single point, negative-only;
#   [2] analytic boundaries, including L = 0 exactly at a perfect match;
#   [3] FP growth: loss increases, FP gradient points down; the window, not the
#       frame, is the unit (an FP on a GT-free frame of a GT window counts);
#   [4] GT windows: gradient signs, sparse GT (1 point), autograd = finite difference;
#   [5] D1 (smooth) on negative-only windows: the analytic saturation
#       eps / (sum p + eps)^2 is reproduced; D0 (exclude) leaves them out;
#   [6] the composite's CE part equals CrossEntropySegmentationLoss exactly, and
#       prefetch_normalizer equals the CE loss_normalizer exactly;
#   [7] constructor refusals (no defaults).
#
# torch on CPU, float64 where gradients are compared. No real data.
# ----------------------------------------------------------------------------

EPS = 1.0
WEIGHT = [0.06023312732577324, 1.9397668838500977]
FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def dice(p: torch.Tensor, t: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return soft_dice_terms(p[None], t[None], epsilon=eps)["loss"][0]


def composite(mode: str = "exclude", lam: float = 1.0) -> CompositeCEDiceLoss:
    return CompositeCEDiceLoss(class_weight=WEIGHT, dice_lambda=lam, dice_epsilon=EPS, dice_negative_only=mode)


def test_finite() -> None:
    print("[1] finite values")
    labels = torch.tensor([[1, 0, 0, -1, 1, 0]])
    for scale in (1e4, -1e4):
        logits = torch.zeros(1, 6, 2, dtype=torch.float32)
        logits[..., 1] = scale
        logits.requires_grad_(True)
        for mode in ("exclude", "smooth"):
            out = composite(mode)({"logits": logits}, {"labels": labels})
            check(bool(torch.isfinite(out["dice_loss_windows"]).all()) and bool(torch.isfinite(out["loss"])),
                  f"logits {scale:+.0e}, {mode}: loss terms finite")
            (out["loss_sum"] + out["dice_sum"]).backward()
            check(bool(torch.isfinite(logits.grad).all()), f"logits {scale:+.0e}, {mode}: gradients finite")
            logits.grad = None
    ignore = torch.full((1, 5), -1)
    out = composite("smooth")({"logits": torch.randn(1, 5, 2)}, {"labels": ignore})
    check(float(out["dice_sum"]) == 0.0 and int(out["dice_defined_count"]) == 0 and int(out["dice_all_ignore_count"]) == 1,
          "all-ignore: not defined even under D1, counted as all-ignore")
    check(float(out["loss_normalizer"]) == 0.0, "all-ignore: CE normalizer 0")
    single = composite()({"logits": torch.randn(1, 1, 2)}, {"labels": torch.tensor([[1]])})
    check(bool(torch.isfinite(single["dice_loss_windows"]).all()) and int(single["dice_defined_count"]) == 1,
          "a single GT point: defined and finite")


def test_boundaries() -> None:
    print("[2] analytic boundaries")
    t = torch.tensor([1, 1, 0, 0, 0], dtype=torch.float64)
    n, g = 5.0, 2.0
    check(abs(float(dice(torch.zeros(5, dtype=torch.float64), t)) - (1 - EPS / (g + EPS))) < 1e-15,
          "GT window, all p = 0: 1 - eps/(G + eps)")
    check(abs(float(dice(torch.ones(5, dtype=torch.float64), t)) - (1 - (2 * g + EPS) / (n + g + EPS))) < 1e-15,
          "GT window, all p = 1: 1 - (2G + eps)/(N + G + eps)")
    check(float(dice(t.clone(), t)) == 0.0, "perfect match: L = 0 exactly")
    check(float(dice(t.clone().float(), t.float())) == 0.0, "perfect match in float32: L = 0 exactly")
    neg = torch.zeros(4, dtype=torch.float64)
    check(float(dice(torch.zeros(4, dtype=torch.float64), neg)) == 0.0, "negative-only, all p = 0: L = 0")
    check(abs(float(dice(torch.ones(4, dtype=torch.float64), neg)) - 4.0 / (4.0 + EPS)) < 1e-15,
          "negative-only, all p = 1: N/(N + eps)")
    ignore_t = torch.tensor([[1, -1, 0]])
    p = torch.tensor([[0.2, 0.9, 0.1]], dtype=torch.float64)
    terms = soft_dice_terms(p, ignore_t, epsilon=EPS)
    expected = 1 - (2 * 0.2 + EPS) / (0.2 + 0.1 + 1 + EPS)
    check(abs(float(terms["loss"][0]) - expected) < 1e-15, "ignore points are excluded from every sum")


def test_fp_growth() -> None:
    print("[3] FP growth and the window unit")
    losses = []
    for k in (1, 10, 100, 1000):
        t = torch.cat([torch.ones(20), torch.zeros(1000)]).double()
        p = torch.cat([torch.full((20,), 0.9), torch.full((k,), 0.9), torch.zeros(1000 - k)]).double()
        p.requires_grad_(True)
        loss = dice(p, t)
        loss.backward()
        losses.append(float(loss))
        check(bool((p.grad[20:20 + k] > 0).all()), f"{k} FP points: their gradient pushes p down (positive)")
    check(all(a < b for a, b in zip(losses, losses[1:])), "loss increases with the FP count")
    # the window is the unit: frame 0 has GT, frame 1 has none; an FP on frame 1 still counts
    t = torch.tensor([1, 1, 0, 0, 0, 0]).double()           # points 0-2 frame 0, 3-5 frame 1
    base = torch.tensor([0.9, 0.9, 0.0, 0.0, 0.0, 0.0]).double()
    with_fp = base.clone()
    with_fp[4] = 0.8
    check(float(dice(with_fp, t)) > float(dice(base, t)), "an FP on a GT-free frame of a GT window raises the loss")


def test_gt_windows() -> None:
    print("[4] GT windows: gradient signs, sparse GT, finite differences")
    torch.manual_seed(0)
    t = (torch.rand(50) < 0.3).double()
    p = torch.rand(50, dtype=torch.float64).clamp(0.05, 0.95).requires_grad_(True)
    dice(p, t).backward()
    check(bool((p.grad[t == 1] < 0).all()), "GT points: gradient pushes p up (negative)")
    check(bool((p.grad[t == 0] > 0).all()), "background points: gradient pushes p down (positive)")
    sparse_t = torch.zeros(30, dtype=torch.float64)
    sparse_t[7] = 1
    sp = torch.full((30,), 0.1, dtype=torch.float64, requires_grad=True)
    loss = dice(sp, sparse_t)
    loss.backward()
    check(bool(torch.isfinite(loss)) and float(sp.grad[7]) < 0, "one GT point: finite, gradient raises its p")
    check(abs(float(loss) - (1 - (2 * 0.1 + EPS) / (3.0 + 1 + EPS))) < 1e-15,
          "one GT point: eps is not negligible and matches the analytic value")

    labels = torch.tensor([[1, 1, 0, 0, -1, 0, 1, 0]])
    logits = torch.randn(1, 8, 2, dtype=torch.float64, requires_grad=True)
    loss_fn = composite()

    def objective(x: torch.Tensor) -> torch.Tensor:
        return loss_fn({"logits": x}, {"labels": labels})["dice_sum"]

    objective(logits).backward()
    numeric = torch.zeros_like(logits)
    h = 1e-6
    with torch.no_grad():
        for idx in range(logits.numel()):
            plus, minus = logits.clone(), logits.clone()
            plus.view(-1)[idx] += h
            minus.view(-1)[idx] -= h
            numeric.view(-1)[idx] = (objective(plus) - objective(minus)) / (2 * h)
    check(torch.allclose(logits.grad, numeric, rtol=1e-6, atol=1e-9), "autograd equals finite differences through softmax")


def test_negative_only_modes() -> None:
    print("[5] negative-only windows: D1 saturation, D0 exclusion")
    grads = []
    for s in (0.5, 1.0, 10.0, 100.0):
        n = 200
        p = torch.full((n,), s / n, dtype=torch.float64, requires_grad=True)
        loss = dice(p, torch.zeros(n, dtype=torch.float64))
        loss.backward()
        analytic = EPS / (s + EPS) ** 2
        check(torch.allclose(p.grad, torch.full_like(p.grad, analytic), rtol=1e-12),
              f"sum p = {s}: per-point gradient equals eps/(sum p + eps)^2")
        check(abs(float(loss) - s / (s + EPS)) < 1e-12, f"sum p = {s}: loss equals sum p/(sum p + eps)")
        grads.append(float(p.grad[0]))
    check(all(a > b for a, b in zip(grads, grads[1:])), "the per-point gradient weakens as FP mass grows (saturation)")
    n_valid, n_pos = torch.tensor([5, 5, 0]), torch.tensor([2, 0, 0])
    d0 = dice_window_flags(n_valid, n_pos, negative_only="exclude")
    d1 = dice_window_flags(n_valid, n_pos, negative_only="smooth")
    check(d0["defined"].tolist() == [True, False, False], "D0: only windows with a GT point are defined")
    check(d1["defined"].tolist() == [True, True, False], "D1: negative-only windows are defined too")
    check(d0["negative_only"].tolist() == [False, True, False] and d0["all_ignore"].tolist() == [False, False, True],
          "negative-only and all-ignore flags")
    batch = {"labels": torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]])}
    out = composite("exclude")({"logits": torch.randn(2, 4, 2)}, batch)
    check(int(out["dice_defined_count"]) == 1 and int(out["dice_negative_only_count"]) == 1,
          "D0 on a batch: the negative-only sample is excluded from dice_sum")
    check(torch.allclose(out["dice_sum"], out["dice_loss_windows"][1]), "D0 dice_sum is the GT sample's term only")


def test_ce_part_and_prefetch() -> None:
    print("[6] the CE part and prefetch_normalizer")
    torch.manual_seed(1)
    for weight in (WEIGHT, None):
        for dtype in (torch.float32, torch.float64):
            labels = torch.tensor([[1, 0, 0, -1, 0, 1, 0, 0, 0]])
            valid_mask = torch.tensor([[True, True, True, False, True, True, False, True, True]])
            logits = torch.randn(1, 9, 2, dtype=dtype)
            batch = {"labels": labels, "valid_mask": valid_mask}
            ce = CrossEntropySegmentationLoss(class_weight=weight)({"logits": logits}, batch)
            comp = CompositeCEDiceLoss(class_weight=weight, dice_lambda=1.0, dice_epsilon=EPS,
                                       dice_negative_only="exclude")
            out = comp({"logits": logits}, batch)
            tag = f"weight={'fixed' if weight else 'none'} {str(dtype).split('.')[-1]}"
            check(all(torch.equal(ce[k], out[k]) for k in ("loss", "loss_sum", "loss_normalizer", "ce_loss",
                                                          "valid_point_count")), f"{tag}: CE part identical")
            pre = comp.prefetch_normalizer(labels, valid_mask, dtype=dtype)
            check(pre["normalizer"] == float(ce["loss_normalizer"].item()), f"{tag}: N_pre == CE loss_normalizer")
            check(pre["dice_defined_count"] == int(out["dice_defined_count"]), f"{tag}: Dice window count agrees")
    comp = composite()
    empty = comp.prefetch_normalizer(torch.full((1, 4), -1), None, dtype=torch.float32)
    check(empty["normalizer"] == 0.0 and empty["dice_defined_count"] == 0, "all-ignore prefetch: 0 and no Dice window")
    check(build_loss("ce_dice", class_weight=WEIGHT, dice_lambda=1.0, dice_epsilon=1.0,
                     dice_negative_only="exclude").spec()["loss"] == "ce_dice", "build_loss knows ce_dice")


def test_refusals() -> None:
    print("[7] constructor refusals")
    for kwargs, label in (({"dice_epsilon": 1.0, "dice_negative_only": "exclude"}, "lambda missing"),
                          ({"dice_lambda": 1.0, "dice_negative_only": "exclude"}, "epsilon missing"),
                          ({"dice_lambda": 1.0, "dice_epsilon": 1.0}, "mode missing"),
                          ({"dice_lambda": 1.0, "dice_epsilon": 0.0, "dice_negative_only": "exclude"}, "epsilon 0"),
                          ({"dice_lambda": -1.0, "dice_epsilon": 1.0, "dice_negative_only": "exclude"}, "negative lambda"),
                          ({"dice_lambda": 1.0, "dice_epsilon": 1.0, "dice_negative_only": "d0"}, "unknown mode")):
        try:
            CompositeCEDiceLoss(class_weight=WEIGHT, **kwargs)
            check(False, f"refused: {label}")
        except ValueError:
            check(True, f"refused: {label}")


def main() -> int:
    torch.set_num_threads(1)
    test_finite()
    test_boundaries()
    test_fp_growth()
    test_gt_windows()
    test_negative_only_modes()
    test_ce_part_and_prefetch()
    test_refusals()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 composite loss checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
