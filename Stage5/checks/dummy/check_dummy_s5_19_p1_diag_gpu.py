from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from stage5.s519.adapter import SLOT_SA2, SLOT_SA4  # noqa: E402
from stage5.s519.model import build_initial_model  # noqa: E402
from stage5.s519p1 import diag_model as dm  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-3 synthetic GPU checks of the torch side (diagnostic plan v5 §13.5, §14.2, §15.1, §15.2, §13.6).
# The real PointNeXt-S with OpenPoints' CUDA ops, built from the S5-19 constructors (random initial values, no
# checkpoint, no real data, nothing written). Run on the real machine with the GPU, when no other GPU job runs.
#
#   [F] FpsRecorder: output unchanged with the wrapper installed; 4 calls per forward of the sizes N // 4^k;
#       the composed SA2 / SA4 indices give exactly the encoder's own SA2 / SA4 coordinates; remove() restores
#       the original functions; FPS indices equal between two nets with different weights (same input)
#   [S] staged path (prepare -> encode -> decode_from(1) -> head) = the wrapper's forward; the window softmax is
#       the evaluation's (float32 on the device); seeded_random_c0 is deterministic
#   [C] C1-1: (a) = forward_video; (b) recomputed = (a); (c) own token = forward_video of the window alone
#       (M = 1); (c) and (d) differ from (a) once the fusion output is non-zero
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
SIZES = (20000, 17000, 14000)


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def windows(sizes, seed, device):
    out = []
    for w, n in enumerate(sizes):
        rng = np.random.default_rng(seed * 100 + w)
        pts = np.empty((n, 3), dtype=np.float32)
        pts[:, :2] = rng.uniform(-0.5, 0.5, (n, 2))
        pts[:, 2] = rng.uniform(-0.1, 0.1, n) + (w - 1) * 0.5
        feats = rng.uniform(0, 1, (n, 2)).astype(np.float32)
        labels = torch.from_numpy((rng.random(n) < 0.05).astype(np.int64)).to(device).unsqueeze(0)
        out.append({"points": torch.from_numpy(pts).to(device).unsqueeze(0),
                    "features": torch.from_numpy(feats).to(device).unsqueeze(0),
                    "labels": labels, "valid_mask": torch.ones_like(labels, dtype=torch.bool),
                    "point_indices": torch.arange(n, device=device).unsqueeze(0)})
    return out


def max_diff(a, b) -> float:
    # numpy outputs of diag_model are on the CPU; model outputs may be on the GPU: compare on the CPU in float64
    a, b = (torch.as_tensor(v).detach().to("cpu", torch.float64) for v in (a, b))
    return float((a - b).abs().max())


@torch.no_grad()
def test_fps_and_staged(device) -> None:
    print("[F][S] FPS recorder and staged path (C0)")
    model = build_initial_model("C0", 42).to(device).eval()
    other = dm.seeded_random_c0(42, device)
    again = dm.seeded_random_c0(42, device)
    check(all(torch.equal(a, b) for a, b in zip(other.state_dict().values(), again.state_dict().values())),
          "seeded_random_c0 is deterministic")
    with torch.no_grad():                        # a different net: perturb every weight of `model`
        g = torch.Generator(device="cpu").manual_seed(5)
        for p in model.parameters():
            p.add_((torch.randn(p.shape, generator=g) * 0.05).to(device))
    batches = windows(SIZES, 1, device)
    plain = [model.forward(dict(b))["logits"].float() for b in batches]
    modules = [m for m in model.pointnext.encoder.modules() if hasattr(m, "sample_fn")]
    originals = [m.sample_fn for m in modules]
    rec, rec_o = dm.FpsRecorder(model), dm.FpsRecorder(other)
    worst_wrapper = worst_staged = worst_prob = 0.0
    sizes_ok = coords_ok = fps_equal = True
    for i, b in enumerate(batches):            # by position: list.index on dicts of tensors is not reliable
        n = b["points"].shape[1]
        wrapped = model.forward(dict(b))["logits"].float()
        fps = rec.take()
        worst_wrapper = max(worst_wrapper, max_diff(wrapped, plain[i]))
        expected = [n // 4, n // 16, n // 64, n // 256]
        sizes_ok &= [fps[s].size for s in dm.STAGES] == expected
        sizes_ok &= all(np.unique(fps[s]).size == fps[s].size for s in dm.STAGES)
        out = dm.c0_window_features(model, b, rec)
        worst_staged = max(worst_staged, max_diff(out["logits"], plain[i][0]))
        ref_prob = torch.softmax(plain[i][0], dim=-1).cpu().numpy().astype(np.float32)
        worst_prob = max(worst_prob, float(np.abs(out["prob"] - ref_prob).max()))
        check(out["stem"].shape == (n, 32) and out["decoder_final"].shape == (n, 32) and out["sa2"].shape == (n // 16, 128)
              and out["sa4"].shape == (n // 256, 512) and out["prob"].dtype == np.float32, "feature shapes / dtype")
        pos, x = model.adapter.prepare(b)
        p, _f = model.adapter.encode(pos, x)
        composed = dm.compose_fps(rec.take())
        xyz = pos[0].cpu().numpy()                 # the encoder input (= the window points)
        coords_ok &= np.array_equal(p[SLOT_SA2][0].cpu().numpy(), xyz[composed["sa2"]])
        coords_ok &= np.array_equal(p[SLOT_SA4][0].cpu().numpy(), xyz[composed["sa4"]])
        fps_other = dm.c0_window_features(other, b, rec_o)["fps"]   # c0_window_features already takes the calls
        fps_equal &= all(np.array_equal(out["fps"][s], fps_other[s]) for s in dm.STAGES)
    print(f"  max |logit diff| wrapper {worst_wrapper:.3e}, staged {worst_staged:.3e}, prob {worst_prob:.3e}")
    check(worst_wrapper == 0.0, "the FPS wrapper leaves the forward unchanged (bitwise)")
    check(worst_staged <= 1e-5, "staged path = the wrapper's forward (<= 1e-5)")
    check(worst_prob <= 1e-6, "window softmax = the evaluation's float32 softmax")
    check(sizes_ok, "4 FPS calls of sizes N // 4^k with distinct indices")
    check(coords_ok, "composed SA2 / SA4 indices give the encoder's own SA2 / SA4 coordinates")
    check(fps_equal, "FPS indices equal between two nets with different weights")
    rec.remove()
    rec_o.remove()
    check(all(m.sample_fn is o for m, o in zip(modules, originals)), "remove() restores the original sample_fn")
    model.forward(dict(batches[0]))
    check(rec._calls == [], "nothing is recorded after remove()")


@torch.no_grad()
def test_c1(device) -> None:
    print("[C] C1-1 conditions")
    model = build_initial_model("C1-1", 42).to(device).eval()
    g = torch.Generator(device="cpu").manual_seed(20261019)
    conv2 = model.s519_context.fusion.conv2
    for t in (conv2.weight, conv2.bias):
        t.copy_((torch.randn(t.shape, generator=g) * 0.1).to(device))
    video = windows(SIZES, 2, device)
    reference = [o.float() for o in model.forward_video(video, use_checkpoint=False)]
    targets, tokens = dm.c1_video_tokens(model, video)
    out_a = dm.c1_logits(model, targets, dm.mean_context(model, tokens))
    check(max(max_diff(a[0], r[0]) for a, r in zip(out_a, reference)) <= 1e-6, "(a) = forward_video")
    ref_prob = [torch.softmax(r[0], dim=-1).cpu().numpy().astype(np.float32) for r in reference]
    check(max(float(np.abs(a[1] - p).max()) for a, p in zip(out_a, ref_prob)) <= 1e-6, "(a) prob = evaluation softmax")
    targets_b, tokens_b = dm.c1_video_tokens(model, video)
    out_b = dm.c1_logits(model, targets_b, dm.mean_context(model, tokens_b))
    repeat = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(out_a, out_b))
    print(f"  (b) - (a) max {repeat:.3e}")
    check(repeat <= 1e-5, "(b) recomputed = (a) within the 1e-5 stop rule")
    own = [dm.mean_context(model, [t])[0] for t in tokens]
    out_c = dm.c1_logits(model, targets, own)
    alone = [model.forward_video([w], use_checkpoint=False)[0].float() for w in video]
    check(max(max_diff(c[0], r[0]) for c, r in zip(out_c, alone)) <= 1e-6, "(c) own token = M = 1 forward_video")
    check(max(float(np.abs(c[0] - a[0]).max()) for c, a in zip(out_c, out_a)) > 1e-4, "(c) differs from (a)")
    other_video = windows((15000, 12000), 3, device)
    _t, other_tokens = dm.c1_video_tokens(model, other_video)
    other = dm.mean_context(model, other_tokens)[0]
    out_d = dm.c1_logits(model, targets, [other] * len(targets))
    check(max(float(np.abs(d[0] - a[0]).max()) for d, a in zip(out_d, out_a)) > 1e-4, "(d) differs from (a)")
    z = dm.logit_margin(out_a[0][0])
    check(z.dtype == np.float64 and np.allclose(z, out_a[0][0][:, 1].astype(np.float64) - out_a[0][0][:, 0]),
          "z = logit(femur) - logit(background) in float64")
    model.train()
    check(raises_diag(lambda: dm.check_eval(model)), "check_eval refuses train mode")


def raises_diag(fn) -> bool:
    try:
        fn()
    except dm.DiagError:
        return True
    return False


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA is not available; these checks need the GPU")
        return 1
    device = torch.device("cuda")
    print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}")
    test_fps_and_staged(device)
    test_c1(device)
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        print("FAILED")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
