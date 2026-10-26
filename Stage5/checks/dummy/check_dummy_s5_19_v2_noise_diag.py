"""S5-19: diagnosis of the 15 inconclusive V2 cases of run 20261025T122124Z (report sections 53-56).

DIAGNOSTIC ONLY. Nothing here writes into, or changes, the V2 catalogue / results / summary, and no value here
is a pass or a fail: every line has status "diagnostic" and its own validity (`valid`, `state`, `reasons`). The
L-1 rule, the 1e-4 noise limit and every V2 criterion are unchanged; the 15 cases stay inconclusive.

Per target (one V2 condition; one process each) the same fixture functions, parameters and seeds as the V2
case are used (s5_19_v2_fixtures), and the repeat path of that case is written out here (report 55.2-D-R1):

    V-ADP-3 / V-GRAD-4      parameter gradients of one video (S_VIDEO), restored from the snapshot, no checkpoint
    V-GRAD-2                the same, recorded for all parameters and for the s519_context part separately
    V-GRAD-3                the gradient with respect to the SA3 feature tensor (all branches; main), and the
                            single-branch SA4 / skip / token gradients (auxiliary)
    V-VID-1                 the gradient of S_A after video B1 was processed first (the V2 noise path)

    D1  repeats: the first 3 repeats and their 3 pairs exactly as L-1 (never cut short), kept apart from the
        supplementary statistics over 8 repeats / 28 pairs
    D2  per module group (encoder stages, FP1..FP4, head, tokenizer / block / fusion) and the 10 largest
        parameter differences, per pair of the first 3 repeats
    D3  logits / loss of every repeat against repeat 0 (direct; report 55.2-D-R5)
    D4  the OpenPoints custom ops with a backward (grouping, gather, three_interpolate) run alone, inputs / index /
        weights and a seeded upstream gradient fixed, a new output-gradient buffer each time (report 55.2-D-R3)
    D5  supplementary, V-VID-1 C0 only: window sizes x0.5 / x1.0 / x1.5 (a DIFFERENT condition; not the V2 input)

Identity with the V2 run (report 55.2-D-R2): the hashes this process records (input videos, the state after the
artifact, after the G fixture, at the comparison start, the synthetic artifact) must be among those the V2 line
of the same target recorded; otherwise the target is invalid. New hashes (SA3 feature and resume state of
V-GRAD-3) are recorded but never treated as present in the V2 run.

    CONFIRM_S5_19_V2_DIAG=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      bash checks/dummy/check_dummy_s5_19_v2_noise_diag.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_noise_diag_v1"
RUN_ID_ENV = "S5_19_DIAG_RUN_ID"
V2_RUN_ENV = "S5_19_V2_RUN_DIR"
L1_REPEATS, TOTAL_REPEATS = 3, 8
D4_CALLS_PER_OP, D4_REPEATS = 4, 5          # fixed in advance: the first 4 calls of each op in one forward
D4_UPSTREAM_SEED = 20261026
D5_SCALES = (0.5, 1.0, 1.5)
TARGETS = (["V-ADP-3:C2-4", "V-GRAD-2:C1-2", "V-GRAD-2:C2-2", "V-GRAD-3:C1-4", "V-GRAD-3:C2-4", "V-GRAD-4:C1-3"]
           + [f"V-VID-1:{p}" for p in vc.PRESETS] + [f"D5:x{s}" for s in D5_SCALES])
DIAG_FILES = ("checks/dummy/check_dummy_s5_19_v2_noise_diag.py", "checks/dummy/check_dummy_s5_19_v2_noise_diag.sh",
              "checks/dummy/s5_19_v2_fixtures.py", "checks/dummy/s5_19_v2_cases_model.py",
              "checks/dummy/s5_19_v1_fixtures.py", "checks/dummy/s5_19_verify_common.py",
              "external/PointNeXt/openpoints/models/layers/group.py",
              "external/PointNeXt/openpoints/models/layers/subsample.py",
              "external/PointNeXt/openpoints/models/layers/upsampling.py")


def sources() -> dict[str, str]:
    names = list(DIAG_FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in names}


# ---- numbers without filling undefined values (report 55.2-D-R4) -------------------------------------------


def number(value: float | None) -> dict[str, Any]:
    """A value with its kind: defined, None, or non-finite (never written as 0 or as NaN / Infinity)."""
    if value is None:
        return {"value": None, "kind": "none"}
    if not math.isfinite(value):
        return {"value": None, "kind": "non_finite"}
    return {"value": float(value), "kind": "defined"}


def relative(diff: float, ref: float) -> dict[str, Any]:
    if not (math.isfinite(diff) and math.isfinite(ref)):
        return {"value": None, "kind": "non_finite"}
    if ref == 0:
        return {"value": 0.0 if diff == 0 else None,
                "kind": "both_zero" if diff == 0 else "reference_norm_zero"}
    return {"value": diff / ref, "kind": "defined"}


def stats(values: list[float]) -> dict[str, Any]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return {"n": len(values), "defined": len(finite),
            "min": min(finite) if finite else None, "median": statistics.median(finite) if finite else None,
            "max": max(finite) if finite else None}


def group_of(name: str) -> str:
    parts = name.split(".")
    if name.startswith("pointnext.encoder.encoder.") and len(parts) > 3:
        return f"encoder_stage{parts[3]}"
    if name.startswith("pointnext.decoder.decoder.") and len(parts) > 3:
        return f"decoder_FP{4 - int(parts[3])}"   # decoder.decoder[3] runs first (FP1), [0] last (FP4)
    if name.startswith("pointnext.head."):
        return "head"
    if name.startswith("s519_context.") and len(parts) > 1:
        return f"context_{parts[1]}"
    return "other"


def _norm(tensor) -> float:
    return float(tensor.double().norm())


def pair_breakdown(ref: "OrderedDict[str, Any]", other: "OrderedDict[str, Any]") -> dict[str, Any]:
    """D2 for one pair: per module group and the 10 largest per-parameter relative differences."""
    groups: dict[str, dict[str, Any]] = {}
    per_param = []
    for name in ref:
        a, b = ref[name], other.get(name)
        group = groups.setdefault(group_of(name), {"ref_sq": 0.0, "diff_sq": 0.0, "parameters": 0, "exact": 0,
                                                   "none_both": 0, "none_one_side": 0})
        group["parameters"] += 1
        if a is None or b is None:
            group["none_both" if a is None and b is None else "none_one_side"] += 1
            continue
        ref_n, diff_n = _norm(a), _norm(a.double() - b.double())
        group["ref_sq"] += ref_n ** 2
        group["diff_sq"] += diff_n ** 2
        group["exact"] += int(bool((a == b).all()))
        per_param.append((name, relative(diff_n, ref_n), diff_n))
    out = {}
    for name, g in sorted(groups.items()):
        ref_n, diff_n = math.sqrt(g["ref_sq"]), math.sqrt(g["diff_sq"])
        out[name] = {"reference_norm": number(ref_n), "difference_norm": number(diff_n),
                     "relative": relative(diff_n, ref_n), "parameters": g["parameters"], "exact": g["exact"],
                     "none_both": g["none_both"], "none_one_side": g["none_one_side"]}
    defined = [p for p in per_param if p[1]["kind"] == "defined"]
    top = sorted(defined, key=lambda p: p[1]["value"], reverse=True)[:10]
    return {"groups": out, "top_parameters": [{"name": n, "relative": r, "difference_norm": d} for n, r, d in top],
            "undefined_parameters": sum(1 for p in per_param if p[1]["kind"] != "defined")}


def total_pair(ref, other) -> dict[str, Any]:
    """The pair as L-1 measures it (vc.compare_gradients' total, referenced to the first argument)."""
    comparison = vc.compare_gradients(ref, other, vc.T_MAX)
    total = comparison.get("grad_total_rel")
    return {"grad_total_rel": number(total), "comparator_status": comparison["status"],
            "comparator_reasons": comparison.get("reasons", [])}


def repeats_report(grads: list, *, label: str) -> dict[str, Any]:
    """D1 + D2 for one gradient family: the first 3 repeats as L-1 (all pairs), the supplementary 28 pairs."""
    first = [(i, j) for i, j in ((0, 1), (0, 2), (1, 2)) if j < len(grads)]
    l1_pairs = [{"pair": [i, j], **total_pair(grads[i], grads[j]), **pair_breakdown(grads[i], grads[j])}
                for i, j in first]
    l1_values = [p["grad_total_rel"]["value"] for p in l1_pairs]
    all_pairs = [(i, j) for i in range(len(grads)) for j in range(i + 1, len(grads))]
    supplementary = [total_pair(grads[i], grads[j])["grad_total_rel"]["value"] for i, j in all_pairs]
    noise = max(l1_values) if l1_values and all(v is not None for v in l1_values) else None
    return {"family": label,
            "l1": {"repeats": min(len(grads), L1_REPEATS), "pairs": l1_pairs,
                   "noise_total": number(noise),
                   "above_limit_1e-4": None if noise is None else noise > vc.NOISE_INCONCLUSIVE,
                   "note": "the V2 rule unchanged: measured here, judged nowhere"},
            "supplementary": {"repeats": len(grads), "pairs": len(all_pairs), "grad_total_rel": stats(supplementary),
                              "note": "kept apart from the L-1 noise_total"},
            "repeat_norms": [number(math.sqrt(math.fsum(_norm(g) ** 2 for g in rep.values() if g is not None)))
                             for rep in grads]}


def forward_report(passes: list[dict[str, Any]]) -> dict[str, Any]:
    """D3: logits and loss of every repeat against repeat 0."""
    import torch

    rows = []
    for k, out in enumerate(passes[1:], start=1):
        diff = max(float((a - b).abs().max()) for a, b in zip(passes[0]["logits"], out["logits"])) \
            if passes[0]["logits"] else 0.0
        rows.append({"repeat": k, "logits_max_abs": number(diff),
                     "loss_abs": number(abs(out["s"] - passes[0]["s"])),
                     "logits_identical": all(torch.equal(a, b) for a, b in zip(passes[0]["logits"], out["logits"]))})
    return {"against_repeat0": rows, "all_identical": all(r["logits_identical"] and r["loss_abs"]["value"] == 0.0
                                                          for r in rows)}


# ---- D4: custom ops alone ----------------------------------------------------------------------------------


def custom_op_report(model, window, device) -> dict[str, Any]:
    """D4 (report 55.2-D-R3, 57.3). Target window: the FIRST window of the target's input. In one forward of that
    window (use_checkpoint=False, no backward) the inputs of the first D4_CALLS_PER_OP calls of each op are copied
    (value capture); afterwards each captured call is re-run alone D4_REPEATS times with the same inputs, index,
    weights and a seeded upstream gradient, a fresh output-gradient buffer each time (repeat measurement). An op
    never called is "not_observed". A difference is evidence of non-determinism under this condition; equal
    results are no proof of determinism, and neither settles the cause of the whole-model noise."""
    import torch
    from openpoints.models.layers import group, subsample, upsampling

    captured: dict[str, list] = {"grouping": [], "gather": [], "three_interpolate": []}
    calls = {k: 0 for k in captured}
    originals = {"grouping": (group, "grouping_operation"), "gather_group": (group, "gather_operation"),
                 "gather_subsample": (subsample, "gather_operation"),
                 "three_interpolate": (upsampling, "three_interpolate")}

    def recorder(kind, original):
        def wrapped(*args):
            calls[kind] += 1
            if len(captured[kind]) < D4_CALLS_PER_OP:
                captured[kind].append(tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args))
            return original(*args)
        return wrapped

    saved = {key: getattr(owner, name) for key, (owner, name) in originals.items()}
    try:
        for key, (owner, name) in originals.items():
            kind = "gather" if key.startswith("gather") else key
            setattr(owner, name, recorder(kind, saved[key]))
        with torch.no_grad():
            model.forward_video([window], use_checkpoint=False)
    finally:
        for key, (owner, name) in originals.items():
            setattr(owner, name, saved[key])

    ops = {"grouping": saved["grouping"], "gather": saved["gather_group"], "three_interpolate": saved["three_interpolate"]}
    report: dict[str, Any] = {"window": {"index": 0, "points": int(window["points"].shape[1]),
                                         "rule": "the first window of the target's input"},
                              "selection": f"first {D4_CALLS_PER_OP} calls per op in one forward",
                              "repeats": D4_REPEATS, "calls_in_one_forward": calls,
                              "captured": {k: len(v) for k, v in captured.items()},
                              "scope": "one window, the first calls only: not all videos or stages"}
    for kind, items in captured.items():
        if not items:
            report[kind] = {"observation": "not_observed"}
            continue
        rows = []
        for index, args in enumerate(items):
            features = args[0]
            generator = torch.Generator(device=device)
            outputs, grads = [], []
            for _ in range(D4_REPEATS):
                leaf = features.clone().requires_grad_(True)
                out = ops[kind](leaf, *args[1:])
                upstream = torch.randn(out.shape, generator=generator.manual_seed(D4_UPSTREAM_SEED + index),
                                       device=device, dtype=out.dtype)
                (grad,) = torch.autograd.grad(out, leaf, grad_outputs=upstream)
                outputs.append(out.detach())
                grads.append(grad.detach().clone())
            ref = grads[0]
            rows.append({"call": index, "input_shape": list(features.shape),
                         "forward_identical": all(torch.equal(outputs[0], o) for o in outputs[1:]),
                         "backward_identical": all(torch.equal(ref, g) for g in grads[1:]),
                         "backward_max_abs": number(max(float((g - ref).abs().max()) for g in grads[1:])),
                         "backward_relative": [relative(_norm(g - ref), _norm(ref)) for g in grads[1:]]})
        report[kind] = {"observation": "measured", "calls": rows}
    return report


# ---- the repeat paths of the V2 cases (written out; report 55.2-D-R1) ------------------------------------
#
# setup_target builds exactly what the V2 case builds (same fixture functions, parameters, seeds, snapshot) and
# returns `repeat`, one checkpoint-free repeat from the snapshot. Nothing is measured before the identity check.


def _setup_parameters(preset, device, seed_offset):
    import s5_19_v2_fixtures as gx

    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + seed_offset, device)
    snap = gx.snapshot(model)
    return {"model": model, "first_window": video[0], "snap": snap,
            "repeat": lambda: gx.restored_pass(model, snap, video, use_checkpoint=False),
            "path": "parameter gradients of S_v, one video S_VIDEO, checkpoint-free, restored from the snapshot"}


def _setup_vid1(preset, device, scale=1.0):
    """V-VID-1 (s5_19_v2_cases_model.vid_1) with use_checkpoint=False: video B1 first, its loss KEPT (with its
    graph) while A is forwarded and S_A differentiated, everything released at the end of the repeat
    (report 57.2-DIAG-R1). B2 is built and HELD as in V2 (V2 keeps variants["B2"] alive during the repeats; report
    59.2-DIAG-R1a), but not repeated; holding it reproduces the residency, it is not claimed to cause the noise."""
    import torch

    import s5_19_v2_fixtures as gx
    from stage5.s519.loss import video_loss

    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    sizes = {"A": (9000, 12000), "B1": (6000, 8000, 7000), "B2": (15000,)}
    if scale != 1.0:
        sizes = {k: tuple(int(n * scale) for n in v) for k, v in sizes.items()}
    video_a = gx.gpu_video(sizes["A"], gx.S_INPUT + 11, device)
    video_b = gx.gpu_video(sizes["B1"], gx.S_INPUT + 12, device)
    video_b2 = gx.gpu_video(sizes["B2"], gx.S_INPUT + 13, device)
    snap = gx.snapshot(model)

    def repeat():
        gx.restore(model, snap)
        model.zero_grad(set_to_none=True)
        loss_b = video_loss(model.forward_video(video_b, use_checkpoint=False), video_b)
        logits_a = model.forward_video(video_a, use_checkpoint=False)
        loss_a = video_loss(logits_a, video_a)
        names, params = zip(*model.named_parameters())
        grads = torch.autograd.grad(loss_a.s_v, list(params), allow_unused=True)
        out = {"logits": [t.detach().to("cpu") for t in logits_a], "s": loss_a.s_value,
               "grads": OrderedDict((n, None if g is None else g.detach().to("cpu")) for n, g in zip(names, grads))}
        del loss_b, logits_a, loss_a, grads
        return out

    return {"model": model, "first_window": video_a[0], "snap": snap, "repeat": repeat, "sizes": sizes,
            "held": {"video_b2": video_b2},  # kept until the diagnosis of the target ends
            "path": "gradient of S_A after B1 was forwarded first (B1 loss and graph kept, B2 held), "
                    "checkpoint-free"}


def _setup_grad3(preset, device):
    """V-GRAD-3's staged computation (s5_19_v2_cases_model.grad_3), written out: the SA3 feature gradient."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.adapter import SLOT_SA1, SLOT_SA2, SLOT_SA3, SLOT_STEM, exists_mask
    from stage5.s519.init import state_sha256
    from stage5.s519.loss import video_loss

    model = gx.build_gpu(preset, device).train()
    gx.set_g_fixture(model)
    batch = gx.gpu_video(gx.S_SINGLE, gx.S_INPUT + 1, device)[0]
    adapter, context = model.adapter, model.s519_context
    encoder, fp1_stage = model.pointnext.encoder, model.pointnext.decoder.decoder[-1][0]
    with torch.no_grad():
        pos, x = adapter.prepare(batch)
        p, f = adapter.encode(pos, x)
    rest = (p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3], f[SLOT_STEM].detach(), f[SLOT_SA1].detach(), f[SLOT_SA2].detach())
    fixed = {"sa3_feature": f[SLOT_SA3], "sa3_positions": p[SLOT_SA3], "input_positions": pos}
    for i, tensor in enumerate(rest):
        fixed[f"resume_state_{i}"] = tensor
    for name, tensor in fixed.items():  # new hashes (report 55.2-D-R2): never assumed to exist in the V2 run
        fx.record_content("grad3_fixed_new", name, state_sha256({name: tensor.detach().to("cpu")}))

    def gradient(active):
        model.zero_grad(set_to_none=True)
        sa3 = f[SLOT_SA3].detach().clone().requires_grad_(True)
        branch = {name: (sa3 if name in active else sa3.detach()) for name in ("sa4", "skip", "token")}
        p5, f5 = encoder.encoder[4]([p[SLOT_SA3], branch["sa4"]])
        fp1 = fp1_stage([p[SLOT_SA3], branch["skip"]], [p5, f5])
        token = context.tokenizer(branch["token"], exists_mask(branch["token"]))
        fused = context.fusion(fp1, context.mix(token.unsqueeze(0))[0])
        logits = adapter.resume(4, fused, pos, rest)
        loss = video_loss([logits], [batch])
        (g,) = torch.autograd.grad(loss.s_v, [sa3])
        return {"grads": OrderedDict([("sa3", g.detach().to("cpu"))]), "logits": [logits.detach().to("cpu")],
                "s": loss.s_value}

    return {"model": model, "first_window": batch, "repeat": lambda: gradient(("sa4", "skip", "token")),
            "branch": gradient, "path": "gradient with respect to the SA3 feature (all branches), single window"}


def setup_target(target: str, device) -> dict[str, Any]:
    verification_id, condition = target.split(":", 1)
    if verification_id in ("V-ADP-3", "V-GRAD-4"):
        return _setup_parameters(condition, device, 1)
    if verification_id == "V-GRAD-2":
        return _setup_parameters(condition, device, 2)
    if verification_id == "V-GRAD-3":
        return _setup_grad3(condition, device)
    if verification_id == "V-VID-1":
        return _setup_vid1(condition, device)
    if verification_id == "D5":
        return _setup_vid1("C0", device, scale=float(condition[1:]))
    raise KeyError(target)


# ---- identity with the V2 run (report 55.2-D-R2, 57.2-DIAG-R4) ---------------------------------------------

IDENTITY_KINDS = ("gpu_video", "init_artifact_state", "model_after_artifact", "model_after_g_fixture",
                  "comparison_start_state")
DIAG_ONLY_FILES = ("checks/dummy/check_dummy_s5_19_v2_noise_diag.py", "checks/dummy/check_dummy_s5_19_v2_noise_diag.sh")


def v2_identity(target: str, content: dict[str, Any]) -> dict[str, Any]:
    """Checked before any repeat. The V2 line of the target must be unique; the code the V2 run recorded (shared
    production / fixture / case code) must equal the current files; the V2 results file is hashed; and the inputs
    and states this process built must be among those the V2 line recorded. The diagnosis-only scripts are not part
    of the V2 record and are listed apart."""
    run_dir = os.environ.get(V2_RUN_ENV)
    if not run_dir:
        return {"checked": False, "valid": False, "reason": f"{V2_RUN_ENV} is not set"}
    results = Path(run_dir) / "results.jsonl"
    lines, problems = vc.read_lines(results)
    if problems:
        return {"checked": False, "valid": False, "reason": f"V2 results unreadable: {problems[:3]}"}
    verification_id = target.split(":", 1)[0]
    own_lines = [line for line in lines if isinstance(line, dict) and line.get("id") == target]
    run_ids = sorted({str(line.get("run_id")) for line in lines if isinstance(line, dict)})
    record: dict[str, Any] = {"checked": True, "v2_results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(),
                              "v2_run_ids": run_ids, "target_lines": len(own_lines),
                              "diagnosis_only_files": {n: sources().get(n) for n in DIAG_ONLY_FILES}}
    if len(own_lines) != 1 or len(run_ids) != 1:
        record.update(valid=False, reason="the target line is not unique or the V2 file mixes runs")
        return record
    own = own_lines[0]
    recorded = own.get("source_sha256") or {}
    changed = sorted(name for name, digest in recorded.items()
                     if (hashlib.sha256((STAGE5 / name).read_bytes()).hexdigest() if (STAGE5 / name).is_file()
                         else "missing") != digest)
    record.update(v2_run_id=own.get("run_id"), shared_code_files=len(recorded), shared_code_changed=changed[:50])

    def items(line):
        stored = (line.get("values") or {}).get("fixture_content") or {}
        return [i for part in ("setup", "case") for i in ((stored.get(part) or {}).get("items") or [])]

    initial: dict[str, set] = {kind: set() for kind in IDENTITY_KINDS}
    for item in items(own):
        if item["kind"] in initial:
            initial[item["kind"]].add(item["sha256"])
    for line in lines:  # the artifact is recorded once per V2 process (its first case)
        if isinstance(line, dict) and str(line.get("id", "")).startswith(verification_id + ":"):
            initial["init_artifact_state"] |= {i["sha256"] for i in items(line) if i["kind"] == "init_artifact_state"}
    ours: dict[str, set] = {kind: set() for kind in IDENTITY_KINDS}
    for item in content["items"]:
        if item["kind"] in ours:
            ours[item["kind"]].add(item["sha256"])
    rows = {kind: {"diagnosis": len(ours[kind]), "v2": len(initial[kind]), "contained": ours[kind] <= initial[kind]}
            for kind in IDENTITY_KINDS if ours[kind]}
    required = {"gpu_video", "model_after_g_fixture" if verification_id == "V-GRAD-3" else "comparison_start_state"}
    missing = sorted(k for k in required if k not in rows or not initial[k])
    record.update(kinds=rows, missing_required=missing,
                  valid=not changed and not missing and all(r["contained"] for r in rows.values()))
    return record


# ---- one target, in stages (report 57.2-DIAG-R2) -----------------------------------------------------------

STATES = ("completed", "partial", "identity_mismatch", "setup_failed", "exception", "not_standard_json")


def _stage(stages: dict[str, Any], name: str, fn: Callable[[], Any]) -> Any:
    """Run one stage; keep its outcome (completed / exception / oom) and what it produced, never discard others."""
    import torch

    try:
        value = fn()
    except Exception as error:  # noqa: BLE001 - recorded per stage
        oom = isinstance(error, torch.cuda.OutOfMemoryError)
        if oom:
            torch.cuda.empty_cache()
        stages[name] = {"state": "oom" if oom else "exception", "reason": f"{type(error).__name__}: {error}"[:300],
                        "traceback": traceback.format_exc()[-2000:]}
        return None
    stages[name] = {"state": "completed"}
    return value


def diagnose(target: str, out: dict[str, Any]) -> None:
    """Fills `out` as it goes (report 59.2-DIAG-R2a): whatever fails later, what was obtained stays in `out`."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    verification_id = target.split(":", 1)[0]
    planned = L1_REPEATS if verification_id == "D5" else TOTAL_REPEATS
    stages: dict[str, Any] = {}
    values: dict[str, Any] = {"target": target, "stages": stages}
    out.update(planned_repeats=planned, done_repeats=0, values=values, valid=False, state="partial")
    device = gx.require_cuda()
    fx.reset_content()
    fx.seed_verification_rng()
    ctx = _stage(stages, "setup", lambda: setup_target(target, device))
    if ctx is None:
        out.update(state="setup_failed")
        return
    values["path"] = ctx["path"]
    if "sizes" in ctx:
        values["sizes"] = {k: list(v) for k, v in ctx["sizes"].items()}
    # Identity before any measurement (D5 is a different condition and is not compared).
    if verification_id == "D5":
        values["condition_changed"] = "window sizes scaled; not the V2 input (report 55.3)"
        values["v2_identity"] = {"checked": False, "valid": True, "reason": "D5 is a different condition"}
    else:
        values["v2_identity"] = v2_identity(target, fx.content_record())
        if not values["v2_identity"]["valid"]:
            values["fixture_content"] = fx.content_record()
            out.update(state="identity_mismatch")
            return
    passes: list[dict[str, Any]] = []

    def repeats():
        for _ in range(planned):
            passes.append(ctx["repeat"]())
            out["done_repeats"] = len(passes)
    _stage(stages, "repeats", repeats)
    stages["repeats"]["done"] = len(passes)
    if len(passes) >= 2:
        families = [("all_parameters" if verification_id != "V-GRAD-3" else "sa3_all_branches",
                     [p["grads"] for p in passes])]
        if verification_id == "V-GRAD-2":
            families.append(("s519_context", [OrderedDict((n, g) for n, g in p["grads"].items()
                                                          if n.startswith("s519_context.")) for p in passes]))
        values["D1_D2"] = _stage(stages, "D1_D2", lambda: [repeats_report(g, label=label) for label, g in families])
        values["D3_forward"] = _stage(stages, "D3_forward", lambda: forward_report(passes))
    else:
        stages["D1_D2"] = stages["D3_forward"] = {"state": "skipped", "reason": "fewer than 2 repeats"}
    if verification_id == "V-GRAD-3":
        values["auxiliary_branches"] = _stage(stages, "auxiliary_branches", lambda: {
            name: repeats_report([ctx["branch"]((name,))["grads"] for _ in range(L1_REPEATS)],
                                 label=f"sa3_{name}_only")["l1"] for name in ("sa4", "skip", "token")})
    if verification_id != "D5":
        values["D4_custom_ops"] = _stage(stages, "D4_custom_ops",
                                         lambda: custom_op_report(ctx["model"], ctx["first_window"], device))
    values["fixture_content"] = fx.content_record()
    _stage(stages, "final_sync", lambda: torch.cuda.synchronize(device))  # an asynchronous CUDA error lands here
    measured = [name for name in stages if name != "setup"]
    complete = all(stages[name]["state"] == "completed" for name in measured) and len(passes) == planned
    out.update(valid=complete, state="completed" if complete else "partial")


def _runtime() -> dict[str, Any]:
    import platform

    out: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch

        out.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                   cudnn=int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as error:  # noqa: BLE001
        out["import_error"] = str(error)[:200]
    return out


def exit_code_for(line: dict[str, Any]) -> int:
    """From the line as saved: 0 = a valid completed diagnosis, 3 = recorded but not valid / complete."""
    return 0 if line.get("valid") is True and line.get("state") == "completed" else 3


def mode_run(target: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    if target not in TARGETS:
        raise SystemExit(f"{target} is not a diagnosis target")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": target, "status": "diagnostic",
                            "reasons": [], "valid": False, "state": "exception", "planned_repeats": None,
                            "done_repeats": 0, "values": {}}
    try:
        line["source_sha256"], line["runtime"] = sources(), _runtime()
        diagnose(target, line)  # fills the line progressively
    except BaseException as error:  # noqa: BLE001 - outside the stages: keep everything obtained so far
        line["valid"], line["state"] = False, "exception"
        line["reasons"] = [f"{type(error).__name__}: {error}"[:300]]
        try:
            values = line.get("values") if isinstance(line.get("values"), dict) else {}
            values["traceback"] = traceback.format_exc()[-3000:]
            line["values"] = values
        except Exception:  # noqa: BLE001 - the error handling must not discard the line
            pass
    try:
        text = json.dumps(line, sort_keys=True, allow_nan=False, default=str)
    except ValueError as error:
        text = json.dumps({**{k: line[k] for k in ("schema", "run_id", "target", "status")}, "valid": False,
                           "state": "not_standard_json", "reasons": [str(error)[:300]],
                           "planned_repeats": line.get("planned_repeats"), "done_repeats": line.get("done_repeats")},
                          sort_keys=True)
    saved = json.loads(text)  # the exit code follows the line actually written (report 57.2-DIAG-R3)
    stream.write(text + "\n")
    stream.close()
    return exit_code_for(saved)


def mode_summarize(records: Path, invocations: Path) -> int:
    """Collection and validity, apart; no pass / fail exists here (report 57.2-DIAG-R3)."""
    lines, problems = vc.read_lines(records)
    calls, call_problems = vc.read_lines(invocations)
    problems = list(problems) + [f"invocations:{p}" for p in call_problems]
    run_id = os.environ.get(RUN_ID_ENV)

    def known(target) -> bool:
        return isinstance(target, str) and target in TARGETS

    good: list[dict[str, Any]] = []  # lines whose target is a known string (only these are aggregated)
    for number_, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            problems.append(f"line{number_}:not_an_object")
            continue
        if not known(line.get("target")):
            problems.append(f"line{number_}:target_invalid")
        else:
            good.append(line)
        for key, want in (("schema", SCHEMA), ("run_id", run_id), ("status", "diagnostic")):
            if line.get(key) != want:
                problems.append(f"line{number_}:{key}")
        if line.get("state") not in STATES:
            problems.append(f"line{number_}:state")
        if type(line.get("valid")) is not bool:
            problems.append(f"line{number_}:valid_not_bool")
        elif line["valid"] != (line.get("state") == "completed"):
            problems.append(f"line{number_}:valid_state_disagree")
    covered = 0
    for number_, call in enumerate(calls, start=1):
        where = f"invocation{number_}"
        if not isinstance(call, dict) or any(type(call.get(k)) is not int for k in ("line_start", "line_end",
                                                                                    "exit_code")):
            problems.append(f"{where}:malformed")
            continue
        start, end = call["line_start"], call["line_end"]
        if start != covered or end != start + 1 or end > len(lines):
            problems.append(f"{where}:line_range")
            covered = max(covered, end)
            continue
        covered = end
        line = lines[start]
        if not known(call.get("target")) or not isinstance(line, dict) or line.get("target") != call.get("target"):
            problems.append(f"{where}:target")
        elif call["exit_code"] != exit_code_for(line):
            problems.append(f"{where}:exit_code_{call['exit_code']}_inconsistent")
    if covered != len(lines):
        problems.append("lines_outside_any_invocation")
    seen = [line["target"] for line in good]
    collected = not problems and sorted(seen) == sorted(TARGETS) and len(seen) == len(set(seen))
    out = {"schema": SCHEMA + "_summary", "run_id": run_id, "targets": len(TARGETS), "received": len(lines),
           "received_known_targets": len(seen), "missing": [t for t in TARGETS if t not in seen],
           "duplicated": sorted({t for t in seen if seen.count(t) > 1}),
           "states": {line["target"]: str(line.get("state")) for line in good},
           "all_targets_collected": collected,
           "all_diagnoses_valid_and_complete": collected and all(line.get("valid") is True for line in good),
           "problems": problems[:50],
           "meaning": "collection and validity of the diagnosis only: no pass / fail; the 15 V2 cases stay "
                      "inconclusive"}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if collected else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 diagnosis of the inconclusive V2 cases (record only)")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("targets")
    sub.add_parser("run").add_argument("--target", required=True)
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--records", required=True)
    summarize.add_argument("--invocations", required=True)
    args = parser.parse_args(argv)
    if args.mode == "targets":
        print("\n".join(TARGETS))
        return 0
    if args.mode == "run":
        return mode_run(args.target)
    return mode_summarize(Path(args.records), Path(args.invocations))


if __name__ == "__main__":
    raise SystemExit(main())
