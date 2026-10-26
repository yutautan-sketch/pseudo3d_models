"""S5-19 S19-4e-3: V2 cases on the real PointNeXt-S (GPU): zero-init identity, adapter positions, negative fixtures,
gradients and checkpointing, video separation (matrix 3.1 V-INIT-4, 3.2, 3.3, 3.4). Synthetic point clouds only."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import torch

import s5_19_v1_fixtures as fx
import s5_19_v2_fixtures as gx
import s5_19_verify_common as vc
from s5_19_v1_support import (Registry, combine, from_comparator, g_compare, result, stop_code, stops, verdict)

REGISTRY = Registry()
case = REGISTRY.case
D = 32


def _gpu_setup() -> dict[str, Any]:
    return {"device": gx.require_cuda()}


def _context_names(model, *, include_conv2: bool) -> list[str]:
    return [n for n, _ in model.named_parameters()
            if n.startswith("s519_context.") and (include_conv2 or not n.startswith("s519_context.fusion.conv2."))]


def _norm(grads, prefix: str) -> float:
    return math.sqrt(math.fsum(float(g.double().norm()) ** 2 for n, g in grads.items()
                               if n.startswith(prefix) and g is not None))


def _subset(grads, prefix: str):
    return OrderedDict((n, g) for n, g in grads.items() if n.startswith(prefix))


def _capture_encode(adapter):
    """Wrap adapter.encode on the instance and keep the lists of the last call (identity checks, E)."""
    captured: dict[str, Any] = {}
    original = adapter.encode

    def encode(pos, x):
        p, f = original(pos, x)
        captured["p"], captured["f"] = p, f
        return p, f
    adapter.encode = encode
    return captured


# ---- V-INIT-4 / V-ADP-1 / V-ADP-2 / V-ADP-4 ----------------------------------------------------------------


def _init4_setup():
    shared = _gpu_setup()
    device = shared["device"]
    shared["video"] = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 1, device)
    c0 = gx.build_gpu("C0", device).eval()
    with torch.no_grad():
        shared["c0_logits"] = [t.detach() for t in c0.forward_video(shared["video"], use_checkpoint=False)]
    del c0
    return shared


@case("V-INIT-4", setup=_init4_setup)
def init_4(shared, preset):
    model = gx.build_gpu(preset, shared["device"]).eval()
    with torch.no_grad():
        logits = model.forward_video(shared["video"], use_checkpoint=False)
    zero = all(torch.count_nonzero(t) == 0 for t in (model.s519_context.fusion.conv2.weight,
                                                     model.s519_context.fusion.conv2.bias))
    if not zero:
        return result("error", ["fixture_conv2_not_zero"])
    return from_comparator("forward", vc.compare_forward(shared["c0_logits"], [t.detach() for t in logits]))


@case("V-ADP-1", setup=_gpu_setup)
def adp_1(shared, _condition):
    from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor

    device = shared["device"]
    model = gx.build_gpu("C0", device).eval()
    video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 1, device)
    calls = {"prepare": 0, "region_a": 0}
    adapter = model.adapter
    for name in calls:
        original = getattr(adapter, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)
        setattr(adapter, name, counted)
    with torch.no_grad():
        ours = model.forward_video(video, use_checkpoint=False)
        existing = [PointNeXtSSegmentor.forward(model, w)["logits"] for w in video]
        wrapper = [model(w)["logits"] for w in video]
    return combine({"existing_forward": from_comparator("forward", vc.compare_forward(existing, ours)),
                    "wrapper_forward": from_comparator("forward", vc.compare_forward(wrapper, ours)),
                    "no_staged_path": verdict({"adapter_not_used_by_c0": calls == {"prepare": 0, "region_a": 0}},
                                              calls=calls)})


@case("V-ADP-2", setup=_gpu_setup)
def adp_2(shared, preset):
    from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor
    from stage5.s519.adapter import REGION_A_LENGTH, SLOT_SA1, SLOT_SA2, SLOT_SA3, SLOT_SA4

    device = shared["device"]
    k = int(preset[-1])
    model = gx.build_gpu(preset, device).eval()
    batch = gx.gpu_video(gx.S_SINGLE, gx.S_INPUT + 1, device)[0]
    n = batch["points"].shape[1]
    adapter = model.adapter
    captured = _capture_encode(adapter)
    with torch.no_grad():
        pos, x = adapter.prepare(batch)
        outputs = adapter.region_a(k, pos, x)
        source, target, rest = adapter.split_region_a(k, outputs)
        p, f = captured["p"], captured["f"]
        resumed = adapter.resume(k, target, pos, rest)
        existing = PointNeXtSSegmentor.forward(model, batch)["logits"]
    del adapter.encode
    expected = {1: ((1, 32, n), (1, 32, n)), 2: ((1, 512, n // 256), (1, 512, n // 256)),
                3: ((1, 256, n // 64), (1, 256, n // 64)), 4: ((1, 256, n // 64), (1, 256, n // 64))}[k]
    checks = {"source_shape": tuple(source.shape) == expected[0], "target_shape": tuple(target.shape) == expected[1],
              "region_a_length": len(outputs) == REGION_A_LENGTH[k]}
    # Point correspondence: the resume state carries the encoder's own position tensors of the stages it resumes.
    if k == 2:
        checks["resume_positions_are_encoder_slots"] = all(a is b for a, b in zip(
            rest[:4], (p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3], p[SLOT_SA4])))
    elif k in (3, 4):
        checks["resume_positions_are_encoder_slots"] = all(a is b for a, b in zip(
            rest[:3], (p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3])))
        checks["target_points_are_sa3_points"] = target.shape[-1] == p[SLOT_SA3].shape[1]
    else:
        checks["target_points_are_input_points"] = target.shape[-1] == pos.shape[1]
    if k == 4:
        checks["source_is_sa3_taken_before_fp1"] = source is f[SLOT_SA3]
        checks["target_is_a_separate_fp1_tensor"] = target is not f[SLOT_SA3]
    parity = vc.compare_forward([existing], [resumed])
    checks["staged_resume_equals_existing_forward"] = parity["status"] == "pass"
    return verdict(checks, source=list(source.shape), target=list(target.shape), parity=parity)


@case("V-ADP-4", setup=_gpu_setup)
def adp_4(shared, condition):
    from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor

    preset = condition.rsplit("_N", 1)[0]
    device = shared["device"]
    model = gx.build_gpu(preset, device).eval()
    batch = gx.gpu_video((768,), gx.S_INPUT + 6, device)
    with torch.no_grad():
        plain = model.forward_video(batch, use_checkpoint=False)
        checkpointed = model.forward_video(batch, use_checkpoint=True)
        parts = {"runs": verdict({"shape": tuple(plain[0].shape) == (1, 768, 2),
                                  "finite": bool(torch.isfinite(plain[0]).all())}),
                 "checkpoint_parity": from_comparator("forward", vc.compare_forward(plain, checkpointed))}
        if preset == "C0":
            existing = [PointNeXtSSegmentor.forward(model, batch[0])["logits"]]
            parts["existing_forward"] = from_comparator("forward", vc.compare_forward(existing, plain))
    return combine(parts)


# ---- V-ADP-3 (FX-NEG-LIST) ---------------------------------------------------------------------------------


class StaleListRegionA:
    """Negative fixture (matrix 3.2 V-ADP-3): region A keeps the encoder lists of its FIRST call in the window state
    and reuses them at the recomputation instead of building new ones, and the FP1 stage call writes into that list
    (as PointNextDecoder.forward does). Positions 3 / 4 only. Verification code; never used elsewhere."""

    def __init__(self, adapter) -> None:
        self.adapter = adapter
        self.states: dict[int, tuple[list, list]] = {}
        self.calls = 0

    def __call__(self, position, pos, x):
        from stage5.s519.adapter import SLOT_SA1, SLOT_SA2, SLOT_SA3, SLOT_STEM, check_position

        check_position(position)
        self.calls += 1
        key = id(x)  # checkpoint hands the same input object to the recomputation
        if key not in self.states:
            self.states[key] = self.adapter.encode(pos, x)
        p, f = self.states[key]
        sa3 = f[SLOT_SA3]
        fp1 = self.adapter.fp_stage(1, p, f)
        f[SLOT_SA3] = fp1  # the shared list is overwritten
        rest = (p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3], f[SLOT_STEM], f[SLOT_SA1], f[SLOT_SA2])
        return ((fp1,) if position == 3 else (sa3, fp1)) + rest


@case("V-ADP-3", setup=_gpu_setup)
def adp_3(shared, preset):
    from torch.utils.checkpoint import CheckpointError

    device = shared["device"]
    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 1, device)
    snap = gx.snapshot(model)
    repeats = [gx.restored_pass(model, snap, video, use_checkpoint=False) for _ in range(3)]
    reference = repeats[0]
    control = gx.restored_pass(model, snap, video, use_checkpoint=True)
    control_g = g_compare(reference["grads"], control["grads"], [r["grads"] for r in repeats],
                          comparison_path="correct region A (new lists per call), checkpointed")
    control_f = vc.compare_forward(reference["logits"], control["logits"], reference["s"], control["s"])
    if control_g["status"] != "pass" or control_f["status"] != "pass":
        return result("inconclusive", ["normal_control_not_matching"], control_gradient=control_g["values"],
                      control_forward=control_f)
    gx.restore(model, snap)
    negative = StaleListRegionA(model.adapter)
    model.adapter.region_a = negative
    phase, detection = "forward", None
    try:
        from stage5.s519.loss import video_loss

        model.zero_grad(set_to_none=True)
        logits = model.forward_video(video, use_checkpoint=True)
        loss = video_loss(logits, video)
        forward_calls = negative.calls
        phase = "backward"
        loss.s_v.backward()
        grads = gx.named_grads(model)
    except CheckpointError as error:
        if phase == "backward" and negative.calls > len(video):
            detection = {"criterion": 3, "message": str(error)[:300], "calls": negative.calls}
        else:
            return result("error", [f"checkpoint_error_not_attributable:{phase}"], calls=negative.calls)
    except Exception as error:  # noqa: BLE001 - an unrelated exception is never a detection
        return result("error", [f"unexpected:{type(error).__name__}:{str(error)[:200]}"], phase=phase)
    finally:
        del model.adapter.region_a
    if detection is None:
        neg_logits = [t.detach().to("cpu") for t in logits]
        total = vc.compare_gradients(reference["grads"], grads, vc.T_MAX).get("grad_total_rel")
        logit_diff = max(float((a - b).abs().max()) for a, b in zip(reference["logits"], neg_logits))
        if total is not None and total >= 1e-3:
            detection = {"criterion": 1, "grad_total_rel": total}
        elif logit_diff > 1e-5:
            detection = {"criterion": 2, "logits_max_abs": logit_diff}
        else:
            return result("inconclusive", ["negative_not_detected"], grad_total_rel=total, logits_max_abs=logit_diff,
                          forward_calls=forward_calls, calls=negative.calls,
                          threshold=control_g["values"]["threshold"])
    return result("pass", [], detected=detection, control_threshold=control_g["values"]["threshold"])


# ---- V-ADP-5 (FX-NEG-SRC) ----------------------------------------------------------------------------------


@case("V-ADP-5", setup=_gpu_setup)
def adp_5(shared, preset):
    """FX-NEG-SRC. Order (report 51.2-R1): the correct path must first agree with itself (F, same state and input),
    shapes and finiteness of every output are checked explicitly, and only then the wrong source (FP1 instead of
    SA3 at position 4) must differ from the correct path by more than 1e-5. A non-finite value is never a
    detection; a failed control or an indistinguishable negative is never a pass."""
    from stage5.s519.adapter import SLOT_SA3

    device = shared["device"]
    model = gx.build_gpu(preset, device).eval()
    video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 1, device)
    adapter = model.adapter
    original_split = adapter.split_region_a

    def fp1_as_source(position, outputs):
        source, target, rest = original_split(position, outputs)
        return (target, target, rest) if position == 4 else (source, target, rest)

    def run(*, wrong: bool):
        if wrong:
            adapter.split_region_a = fp1_as_source
        try:
            with torch.no_grad():
                return [t.detach().to("cpu") for t in model.forward_video(video, use_checkpoint=False)]
        finally:
            if wrong:
                del adapter.split_region_a

    def well_formed(logits) -> bool:
        return len(logits) == len(video) and all(
            tuple(out.shape) == (1, w["points"].shape[1], 2) and bool(torch.isfinite(out).all())
            for out, w in zip(logits, video))

    def max_difference(a, b) -> float:
        return max(float((x - y).abs().max()) for x, y in zip(a, b))

    zero_right, zero_wrong = run(wrong=False), run(wrong=True)
    gx.set_g_fixture(model)
    right, right_again, wrong = run(wrong=False), run(wrong=False), run(wrong=True)
    captured = _capture_encode(adapter)
    with torch.no_grad():
        pos, x = adapter.prepare(video[0])
        source, _target, _rest = adapter.split_region_a(4, adapter.region_a(4, pos, x))
    del adapter.encode
    outputs = {"correct": right, "correct_repeat": right_again, "negative": wrong, "zero_correct": zero_right,
               "zero_negative": zero_wrong}
    malformed = sorted(name for name, logits in outputs.items() if not well_formed(logits))
    if malformed:
        return result("error", [f"non_finite_or_malformed:{name}" for name in malformed])
    control = vc.compare_forward(right, right_again)
    values = {"control": control, "control_max_abs": max_difference(right, right_again),
              "negative_max_abs": max_difference(right, wrong),
              "zero_init_negative_max_abs": max_difference(zero_right, zero_wrong)}
    if control["status"] != "pass":
        return result("inconclusive", ["normal_control_not_matching"], **values)
    if source is not captured["f"][SLOT_SA3]:
        return result("fail", ["source_is_not_sa3"], **values)
    if not values["negative_max_abs"] > 1e-5:
        return result("inconclusive", ["wrong_source_not_distinguished"], **values)
    return result("pass", [], **values,
                  note="detected with the non-zero fusion fixture; zero-init alone cannot see the token source")


# ---- V-GRAD ------------------------------------------------------------------------------------------------


@case("V-GRAD-1", setup=_gpu_setup)
def grad_1(shared, preset):
    device = shared["device"]
    model = gx.build_gpu(preset, device).train()
    out = gx.video_pass(model, gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 1, device), use_checkpoint=True)
    names = _context_names(model, include_conv2=False)
    zero = vc.check_structural_zero(out["grads"], names)
    backbone = _norm(out["grads"], "pointnext.")
    return combine({"context_upstream_zero": from_comparator("Z", zero, checked=len(names)),
                    "backbone_nonzero": verdict({"backbone_norm_positive": gx.finite(backbone) and backbone > 0,
                                                 "supervised": out["z"] > 0}, backbone_norm=backbone,
                                                conv2_norm=_norm(out["grads"], "s519_context.fusion.conv2."))})


@case("V-GRAD-2", setup=_gpu_setup)
def grad_2(shared, preset):
    device = shared["device"]
    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 2, device)
    snap = gx.snapshot(model)
    repeats = [gx.restored_pass(model, snap, video, use_checkpoint=False) for _ in range(3)]
    checked = gx.restored_pass(model, snap, video, use_checkpoint=True)
    all_g = g_compare(repeats[0]["grads"], checked["grads"], [r["grads"] for r in repeats],
                      comparison_path="checkpoint (region A) vs checkpoint-free reference")
    context_g = g_compare(_subset(repeats[0]["grads"], "s519_context."), _subset(checked["grads"], "s519_context."),
                          [_subset(r["grads"], "s519_context.") for r in repeats],
                          comparison_path="context path only, checkpoint vs checkpoint-free")
    # One AdamW step from the checkpointed gradients: tell grad None, an all-zero grad (weight decay only) and a
    # gradient update apart for the context parameters (recorded; None and zero must behave as stated).
    gx.restore(model, snap)
    for name, parameter in model.named_parameters():
        g = checked["grads"][name]
        parameter.grad = None if g is None else g.to(device)
    before = {n: p.detach().to("cpu").clone() for n, p in model.named_parameters() if n.startswith("s519_context.")}
    optimizer = fx.make_optimizer(model)
    optimizer.step()
    from stage5.s519.config import fixed_training_contract

    lr, wd = (fixed_training_contract()["optimizer"][k] for k in ("lr", "weight_decay"))
    classes = {"grad_none": [], "grad_zero_decay_only": [], "grad_update": []}
    consistent = True
    parameters = dict(model.named_parameters())
    for name, old in before.items():
        new = parameters[name].detach().to("cpu")
        g = checked["grads"][name]
        if g is None:
            classes["grad_none"].append(name)
            consistent &= torch.equal(new, old)
        elif not bool((g != 0).any()):
            classes["grad_zero_decay_only"].append(name)
            consistent &= bool(torch.allclose(new, old * (1 - lr * wd), rtol=1e-6, atol=0.0))
        else:
            classes["grad_update"].append(name)
    return combine({"all_gradients_G": all_g, "context_gradients_G": context_g,
                    "update_classes": verdict({"none_and_zero_behave_as_recorded": consistent},
                                              counts={k: len(v) for k, v in classes.items()},
                                              examples={k: v[:3] for k, v in classes.items()})})


@case("V-GRAD-3", setup=_gpu_setup)
def grad_3(shared, preset):
    """Position 4: the three branches out of SA3 (SA4, FP1 skip, token) separated by detaching the others; their
    gradients with respect to the SA3 feature add up to the full one (G)."""
    from stage5.s519.adapter import SLOT_SA1, SLOT_SA2, SLOT_SA3, SLOT_STEM, exists_mask
    from stage5.s519.loss import video_loss

    device = shared["device"]
    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    batch = gx.gpu_video(gx.S_SINGLE, gx.S_INPUT + 1, device)[0]
    adapter, context = model.adapter, model.s519_context
    encoder, fp1_stage = model.pointnext.encoder, model.pointnext.decoder.decoder[-1][0]
    with torch.no_grad():
        pos, x = adapter.prepare(batch)
        p, f = adapter.encode(pos, x)
    rest = (p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3], f[SLOT_STEM].detach(), f[SLOT_SA1].detach(), f[SLOT_SA2].detach())

    def staged(active, *, leaf=None):
        sa3 = f[SLOT_SA3].detach().clone().requires_grad_(True) if leaf is None else leaf
        branch = {name: (sa3 if name in active else sa3.detach()) for name in ("sa4", "skip", "token")}
        p5, f5 = encoder.encoder[4]([p[SLOT_SA3], branch["sa4"]])
        fp1 = fp1_stage([p[SLOT_SA3], branch["skip"]], [p5, f5])
        token = context.tokenizer(branch["token"], exists_mask(branch["token"]))
        fused = context.fusion(fp1, context.mix(token.unsqueeze(0))[0])
        logits = adapter.resume(4, fused, pos, rest)
        return sa3, logits

    def gradient(active):
        model.zero_grad(set_to_none=True)
        sa3, logits = staged(active)
        loss = video_loss([logits], [batch]).s_v
        (g,) = torch.autograd.grad(loss, [sa3])
        return OrderedDict([("sa3", g.detach().to("cpu"))]), logits.detach().to("cpu")

    everything = ("sa4", "skip", "token")
    repeats = [gradient(everything)[0] for _ in range(3)]
    total, manual_logits = gradient(everything)
    parts = {name: gradient((name,))[0]["sa3"] for name in everything}
    summed = OrderedDict([("sa3", parts["sa4"] + parts["skip"] + parts["token"])])
    with torch.no_grad():
        production = model.forward_video([batch], use_checkpoint=False)
    reference = vc.compare_forward([t.detach().to("cpu") for t in production], [manual_logits])
    return combine({"manual_staging_equals_forward_video": from_comparator("forward", reference),
                    "branches_add_up_G": g_compare(total, summed, repeats,
                                                   comparison_path="sum of the three single-branch gradients vs all "
                                                                   "branches (no checkpoint)"),
                    "branch_norms": result("pass", [], **{f"{k}_norm": float(v.double().norm())
                                                          for k, v in parts.items()},
                                           note="a zero token branch is not required at zero-init")})


@case("V-GRAD-4", setup=_gpu_setup)
def grad_4(shared, preset):
    device = shared["device"]
    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + 1, device)
    snap = gx.snapshot(model)
    repeats = [gx.restored_pass(model, snap, video, use_checkpoint=False) for _ in range(3)]
    checked = gx.restored_pass(model, snap, video, use_checkpoint=True)
    region = "the whole window path" if preset == "C0" else "region A"
    return combine({"forward_and_loss": from_comparator("forward", vc.compare_forward(
                        repeats[0]["logits"], checked["logits"], repeats[0]["s"], checked["s"])),
                    "gradient_G": g_compare(repeats[0]["grads"], checked["grads"], [r["grads"] for r in repeats],
                                            comparison_path=f"checkpoint ({region}) vs checkpoint-free")})


@case("V-GRAD-5", setup=_gpu_setup)
def grad_5(shared, _condition):
    from stage5.s519.loss import video_loss

    device = shared["device"]
    model = gx.build_gpu("C2-1", device).train()
    batch = gx.gpu_video((4000,), gx.S_INPUT + 7, device)[0]
    bad = dict(batch, features=batch["features"].clone())
    bad["features"][0, 0, 0] = float("nan")
    logits = torch.zeros(1, 4000, 2, device=device)
    logits[0, 1, 0] = float("inf")
    comparison = vc.compare_gradients(OrderedDict([("w", torch.ones(3, device=device))]),
                                      OrderedDict([("w", torch.tensor([1.0, float("nan"), 1.0], device=device))]),
                                      vc.T_MAX)
    outcome = stops({"nan_input_before_custom_op": (lambda: model.forward_video([bad], use_checkpoint=True),
                                                    "non_finite_input"),
                     "inf_logits": (lambda: video_loss([logits], [batch]), "non_finite_logits")})
    outcome["values"]["comparator_on_gpu_tensors"] = comparison
    if comparison["status"] != "error":
        return result("fail", ["comparator_did_not_stop"], comparator=comparison)
    return outcome


# ---- V-VID -------------------------------------------------------------------------------------------------


@case("V-VID-1", setup=_gpu_setup)
def vid_1(shared, preset):
    from stage5.s519.loss import video_loss

    device = shared["device"]
    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    video_a = gx.gpu_video((9000, 12000), gx.S_INPUT + 11, device)
    variants = {"B1": gx.gpu_video((6000, 8000, 7000), gx.S_INPUT + 12, device),
                "B2": gx.gpu_video((15000,), gx.S_INPUT + 13, device)}
    snap = gx.snapshot(model)

    def visit(video_b, video=video_a, *, use_checkpoint=True):
        gx.restore(model, snap)
        model.zero_grad(set_to_none=True)
        loss_b = video_loss(model.forward_video(video_b, use_checkpoint=use_checkpoint), video_b)
        logits_a = model.forward_video(video, use_checkpoint=use_checkpoint)
        loss_a = video_loss(logits_a, video)
        names, params = zip(*model.named_parameters())
        grads = torch.autograd.grad(loss_a.s_v, list(params), allow_unused=True)
        out = ([t.detach().to("cpu") for t in logits_a],
               OrderedDict((n, None if g is None else g.detach().to("cpu")) for n, g in zip(names, grads)),
               loss_a.z_v + loss_b.z_v)
        del loss_b, logits_a, loss_a, grads
        return out

    repeats = [visit(variants["B1"], use_checkpoint=False)[1] for _ in range(3)]
    first, other = visit(variants["B1"]), visit(variants["B2"])
    changed_a = [dict(video_a[0], features=video_a[0]["features"] + 0.5), video_a[1]]
    sensitive = vc.compare_forward(first[0], visit(variants["B1"], changed_a)[0])["status"] == "fail"
    return combine({"forward_F": from_comparator("forward", vc.compare_forward(first[0], other[0])),
                    "gradient_G": g_compare(first[1], other[1], repeats,
                                            comparison_path="checkpoint (M-1), A after B1 vs A after B2"),
                    "sensitivity": verdict({"changing_A_changes_A": sensitive}),
                    "group_denominator": verdict({"group_Z_differs_with_B": first[2] != other[2]})})


class _Counter:
    def __init__(self) -> None:
        self.calls = 0
        self.shapes: list[list[int]] = []


def _counting(original, counter):
    def wrapped(self, *args, **kwargs):
        counter.calls += 1
        if args and torch.is_tensor(args[0]):
            counter.shapes.append(list(args[0].shape))
        return original(self, *args, **kwargs)
    return wrapped


@case("V-VID-3", setup=_gpu_setup)
def vid_3(shared, preset):
    from stage5.s519.adapter import exists_mask
    from stage5.s519.context import Fusion, S519Context

    k = int(preset[-1])
    device = shared["device"]
    model = gx.build_gpu(preset, device).eval()
    gx.set_g_fixture(model)
    batch = gx.gpu_video(gx.S_SINGLE, gx.S_INPUT + 1, device)[0]
    mix, fusion = _Counter(), _Counter()
    with torch.no_grad():
        with fx.patched(S519Context, "mix", _counting(S519Context.mix, mix)), \
                fx.patched(Fusion, "forward", _counting(Fusion.forward, fusion)):
            logits = model.forward_video([batch], use_checkpoint=False)
        adapter, context = model.adapter, model.s519_context
        pos, x = adapter.prepare(batch)
        source, target, rest = adapter.split_region_a(k, adapter.region_a(k, pos, x))
        token = context.tokenizer(source, exists_mask(source))
        mixed = context.mix(torch.stack([token], dim=0))
        reference = adapter.resume(k, context.fusion(target, mixed[0]), pos, rest)
        bypass = adapter.resume(k, target, pos, rest)
    checks = {"mix_called_once_with_M1": mix.calls == 1 and mix.shapes == [[1, D]],
              "fusion_called_once": fusion.calls == 1,
              "manual_path_parity": vc.compare_forward(logits, [reference])["status"] == "pass",
              "fusion_not_bypassed": vc.compare_forward([bypass], logits)["status"] == "fail"}
    if preset.startswith("C1-"):
        checks["mean_of_one_is_token"] = torch.equal(mixed[0], token)
    return verdict(checks)


@case("V-VID-4", setup=_gpu_setup)
def vid_4(shared, preset):
    device = shared["device"]
    model = gx.build_gpu(preset, device).eval()
    gx.set_g_fixture(model)
    video = gx.gpu_video((9000, 12000), gx.S_INPUT + 14, device)
    changed = [dict(w, labels=torch.full_like(w["labels"], -1), valid_mask=torch.zeros_like(w["valid_mask"]))
               for w in video]
    with torch.no_grad():
        a = model.forward_video(video, use_checkpoint=False)
        b = model.forward_video(changed, use_checkpoint=False)
    comparison = vc.compare_forward([t.detach() for t in a], [t.detach() for t in b])
    return from_comparator("forward", comparison, expected="difference 0 (F; the observed value is recorded)")


CASES = REGISTRY.cases
