"""S5-19 S19-4e-3: V2 cases on the real PointNeXt-S (GPU): zero-init identity, adapter positions, negative fixtures,
gradients and checkpointing, video separation (matrix 3.1 V-INIT-4, 3.2, 3.3, 3.4). Synthetic point clouds only.

The G comparisons of V-ADP-3, V-GRAD-2, V-GRAD-3, V-GRAD-4 and V-VID-1 are measured by the G targets
(s5_19_v2_g_path); their cases are fixed from the saved records, without the GPU (matrix 7.1a)."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import torch

import s5_19_v1_fixtures as fx
import s5_19_v2_fixtures as gx
import s5_19_v2_g_path as gp
import s5_19_verify_common as vc
from s5_19_v1_support import (Registry, combine, from_comparator, result, stop_code, stops, verdict)
from s5_19_v2_g_path import StaleListRegionA  # noqa: F401  (its place before step 2b; the frozen record script)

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




@case("V-ADP-3")
def adp_3(_shared, condition):
    return gp.finalize_case("V-ADP-3", condition)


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


@case("V-GRAD-2")
def grad_2(_shared, condition):
    return gp.finalize_case("V-GRAD-2", condition)


@case("V-GRAD-3")
def grad_3(_shared, condition):
    return gp.finalize_case("V-GRAD-3", condition)


@case("V-GRAD-4")
def grad_4(_shared, condition):
    return gp.finalize_case("V-GRAD-4", condition)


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


@case("V-VID-1")
def vid_1(_shared, condition):
    return gp.finalize_case("V-VID-1", condition)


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
