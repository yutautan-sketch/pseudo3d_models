"""S5-19 D plan, stage B (report sections 92-94, 101): layer-level isolation of the W1 residual. RECORD ONLY.

Nothing here writes into, or changes, the V2 run, the diagnosis, the design measurement, the reference-check or the
determinism-check runs, and nothing here is a V2 pass / fail or an adopted threshold. The values come from synthetic
inputs and this implementation / environment and are not generalised.

The residual of run 20261027T010530Z was in one encoder conv weight (S1-S3) or two (S8 / S9) and disappeared under
cuDNN determinism (D1, run 20261027T075505Z_D1). Stage B looks at those layers under the setting where the residual
was observed: nothing is requested (cuDNN deterministic False, benchmark False, no deterministic algorithms, no
CUBLAS_WORKSPACE_CONFIG); the values are read back and recorded.

Targets: U0, then S1, S2, S8, S9 (report 101.2; S3 and S6 are not part of stage B). Each setting runs the reference
check's setup -> U2_U3 (identity, forward kept, op checks) and then:
    B1  5 passes of the reference-mode R path. A forward hook on each target Conv2d records the input activation of
        every call; a tensor hook on the call's output records the gradient arriving at that output (the upstream
        gradient), tied to that call's window. Windows are labelled from the fixed table WINDOWS (checked against the
        videos the setup built), in the order of the initial forwards; a second forward with a window's input shape
        is its checkpoint recomputation. Each record has the window, kind, order, dtype, shape, stride / memory
        format, SHA-256, norm, max |x|, finiteness and max |diff| against pass 1 (null with a reason when a value is
        not finite; the stage then stops as non-finite). Every pass must hold each expected (window, kind) exactly
        once and nothing else, with the same window -> shape map and npoint following the point counts; otherwise
        "mapping_failed" (report 104.2-LB-R4 / R5). Judgement per layer only over complete 5-pass series (report 92.3):
        activation differs -> input side; upstream differs -> output side; both -> both; a recomputation differing
        from its initial forward is an anomaly of its own (LB-R3). B2 is due only when activations and upstream
        gradients are equal and there is no anomaly.
    B2  For each layer due: the pass-1 pairs (activation used by the backward = the recomputation's under checkpoint,
        upstream gradient) are restored on the GPU with their captured strides and checked (values and layout,
        LB-R2), as are the weight / bias / conv parameters. The weight gradient is computed 10 times with
        M1 torch.nn.grad.conv2d_weight and with M2 F.conv2d + autograd.grad over [input, weight] (+ bias only when
        the layer has one; leaves made once and reused), each with cuDNN deterministic False and True (benchmark
        False), in this process. Per repeat: hash, max |diff| and relative L2 against the first repeat (float64,
        diag.relative; zero norm gives 0 for no difference, else null). The fixed-order sum of the M2 contributions
        is compared with the pass-1 weight gradient (not required to be equal). A non-identical 10 is recorded as
        "reproduced by the isolated computation"; identical 10 as "not reproduced with fixed inputs" -- neither
        identifies the source of the original residual on its own (report 91.2).

    CONFIRM_S5_19_V2_LAYER_ISOLATION=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      bash checks/dummy/check_dummy_s5_19_v2_layer_isolation.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v2_design_measure as dm  # noqa: E402  (accepted: check_finite)
import check_dummy_s5_19_v2_determinism_check as dc  # noqa: E402  (accepted: actual_config)
import check_dummy_s5_19_v2_noise_diag as diag  # noqa: E402  (accepted: runtime)
import check_dummy_s5_19_v2_reference_check as rc  # noqa: E402  (accepted: U0, setting_run, gate, hashes)
import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_layer_isolation_v1"
RUN_ID_ENV = "S5_19_LAYER_ISOLATION_RUN_ID"
SETTINGS = ("S1", "S2", "S8", "S9")
TARGETS = ("U0",) + SETTINGS
LAYERS = {"S1": ("pointnext.encoder.encoder.2.0.convs.0.0",),
          "S2": ("pointnext.encoder.encoder.2.0.convs.0.0",),
          "S8": ("pointnext.encoder.encoder.1.0.convs.0.0", "pointnext.encoder.encoder.1.0.convs.1.0"),
          "S9": ("pointnext.encoder.encoder.1.0.convs.0.0", "pointnext.encoder.encoder.1.0.convs.1.0")}
B1_PASSES, B2_REPEATS = 5, 10
B2_METHODS = ("M1_conv2d_weight", "M2_conv2d_autograd")
B2_CONDITIONS = ({"cudnn_deterministic": False, "cudnn_benchmark": False},
                 {"cudnn_deterministic": True, "cudnn_benchmark": False})
# Expected windows per pass (report 92.3, 104.2-LB-R4), from the fixtures dm.build_setting uses: (label, points), in
# the order of the initial forwards. S1 / S2: the setting's video (gx.S_VIDEO), every window with a gradient, no
# checkpoint on R. S8 / S9: video B1 first (forward only, its loss is not differentiated), then video A (gradient),
# both checkpointed, so every A window is recomputed once in the backward. Checked against values["videos_built"].
WINDOWS = {"S1": {"forward_only": (), "with_grad": (("V1", 20000), ("V2", 17000), ("V3", 14000)), "recompute": False},
           "S2": {"forward_only": (), "with_grad": (("V1", 20000), ("V2", 17000), ("V3", 14000)), "recompute": False},
           "S8": {"forward_only": (("B1-1", 6000), ("B1-2", 8000), ("B1-3", 7000)),
                  "with_grad": (("A1", 9000), ("A2", 12000)), "recompute": True},
           "S9": {"forward_only": (("B1-1", 6000), ("B1-2", 8000), ("B1-3", 7000)),
                  "with_grad": (("A1", 9000), ("A2", 12000)), "recompute": True}}
DEFAULT_CONFIG = {"cudnn_deterministic": False, "cudnn_benchmark": False, "deterministic_algorithms": False,
                  "CUBLAS_WORKSPACE_CONFIG": None}
FILES = ("checks/dummy/check_dummy_s5_19_v2_layer_isolation.py",
         "checks/dummy/check_dummy_s5_19_v2_layer_isolation.sh") + dc.FILES


class MappingFailed(RuntimeError):
    """The hook calls, windows or restored tensors do not match the fixed expectation (report 92.3, 104.2)."""

    stage_state = "mapping_failed"     # recorded as such by the reference check's run_stage (LB-R5)


def sources() -> dict[str, str]:
    names = list(FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in dict.fromkeys(names)}


def layout(tensor) -> dict[str, Any]:
    import torch

    t = tensor.detach()
    return {"stride": list(t.stride()), "contiguous": bool(t.is_contiguous()),
            "channels_last": bool(t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last)),
            "storage_offset": int(t.storage_offset())}


def describe(tensor, reference=None) -> dict[str, Any]:
    """Hash, layout and statistics; never a NaN / Inf in the record (LB-R1): a non-finite tensor or reference gives
    null statistics and differences with the reason, and the caller stops on non-finite values."""
    t = tensor.detach()
    finite = bool(t.isfinite().all())
    out = {**rc.tensor_sha256(t), **layout(t), "finite": finite,
           "norm": float(t.double().norm()) if finite else None,
           "max_abs": float(t.abs().max()) if finite and t.numel() else None}
    if reference is not None:
        ref = reference["tensor"]
        if tuple(ref.shape) != tuple(t.shape):
            out.update(max_abs_diff_vs_pass1=None, diff_reason="shape_differs")
        elif not finite or not bool(ref.isfinite().all()):
            out.update(max_abs_diff_vs_pass1=None, diff_reason="non_finite" if not finite else "reference_non_finite")
        else:
            out["max_abs_diff_vs_pass1"] = float((t.double().cpu() - ref.double()).abs().max()) if t.numel() else 0.0
    return out


def keep_copy(tensor) -> dict[str, Any]:
    """A CPU copy with the captured strides (LB-R2), and the layout to restore it with."""
    import torch

    t = tensor.detach()
    cpu = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device="cpu")
    cpu.copy_(t)
    return {"tensor": cpu, "layout": layout(t), "sha256": rc.tensor_sha256(t)["sha256"]}


def restore_copy(kept: dict[str, Any], device, where: str):
    """Back to the GPU with the captured strides; values, dtype, shape and layout checked (LB-R2)."""
    import torch

    cpu = kept["tensor"]
    t = torch.empty_strided(tuple(cpu.shape), tuple(kept["layout"]["stride"]), dtype=cpu.dtype, device=device)
    t.copy_(cpu)
    got = layout(t)
    want = {k: v for k, v in kept["layout"].items() if k != "storage_offset"}
    same_layout = {k: v for k, v in got.items() if k != "storage_offset"} == want
    if not same_layout or rc.tensor_sha256(t)["sha256"] != kept["sha256"]:
        raise MappingFailed(f"{where}: the restored tensor differs from the capture (values or layout)")
    return t


def layer_info(module) -> dict[str, Any]:
    return {"type": type(module).__name__, "weight": rc.tensor_sha256(module.weight),
            "weight_layout": layout(module.weight),
            "bias": "absent" if module.bias is None else rc.tensor_sha256(module.bias),
            "stride": list(module.stride), "padding": list(module.padding) if not isinstance(module.padding, str)
            else module.padding, "dilation": list(module.dilation), "groups": int(module.groups),
            "padding_mode": module.padding_mode}


def expected_windows(setting: str, values: dict[str, Any]) -> dict[str, Any]:
    """The fixed window table, checked against the videos the setup really built (LB-R4)."""
    spec = WINDOWS[setting]
    built = [list(v.get("sizes") or []) for v in values.get("videos_built") or []]
    want = [list(n for _label, n in spec["with_grad"])] + ([list(n for _l, n in spec["forward_only"])]
                                                           if spec["forward_only"] else [])
    if any(sizes not in built for sizes in want):
        raise MappingFailed(f"window table {want} not among the built videos {built}")
    return spec


# ---- B1: capture over 5 passes -----------------------------------------------------------------------------


def b1_stage(setting: str):
    def run(holder, values, progress, device) -> None:
        import torch

        import s5_19_v2_reference_backward as rb

        ctx = holder["ctx"]
        spec = expected_windows(setting, values)
        modules = dict(ctx["model"].named_modules())
        record: dict[str, Any] = {"layers": {}, "passes": [], "windows": {k: [list(x) for x in v] if k != "recompute"
                                                                          else v for k, v in spec.items()}}
        values["B1"] = record
        layers = {}
        for name in LAYERS[setting]:
            module = modules.get(name)
            if not isinstance(module, torch.nn.Conv2d):
                raise MappingFailed(f"{name} is not a Conv2d in this model")
            layers[name] = module
            record["layers"][name] = {"info": layer_info(module)}
        order = [label for label, _n in spec["forward_only"] + spec["with_grad"]]
        keep: dict[tuple, Any] = {}                   # pass-1 copies (CPU, captured strides) for comparisons and B2
        current: dict[str, Any] = {}

        def forward_hook(name):
            def hook(module, inputs, output):
                entry = current["calls"][name]
                x = inputs[0]
                shape = tuple(x.shape)
                initial = [c for c in entry if c["kind"] == "initial"]
                same = [c for c in initial if tuple(c["shape"]) == shape]
                if not same:                          # a new initial forward: the next window of the fixed order
                    label = order[len(initial)] if len(initial) < len(order) else f"unexpected-{len(initial) + 1}"
                    kind = "initial"
                else:
                    label, kind = same[0]["window"], "recompute"
                call: dict[str, Any] = {"order": len(entry) + 1, "kind": kind, "window": label,
                                        "grad_enabled": torch.is_grad_enabled()}
                key = ("act", name, label, kind)
                call.update(describe(x, keep.get(key)))
                if current["pass"] == 1 and key not in keep:
                    keep[key] = keep_copy(x)
                entry.append(call)
                if kind == "initial" and output.requires_grad:
                    def grad_hook(grad, _label=label, _name=name):
                        g_key = ("grad", _name, _label)
                        gcall = {"order": len(current["calls"][_name]) + 1, "kind": "gradient", "window": _label,
                                 **describe(grad, keep.get(g_key))}
                        if current["pass"] == 1 and g_key not in keep:
                            keep[g_key] = keep_copy(grad)
                        current["calls"][_name].append(gcall)
                    output.register_hook(grad_hook)
            return hook

        handles = [layers[name].register_forward_hook(forward_hook(name)) for name in layers]
        try:
            for index in range(1, B1_PASSES + 1):
                progress.update(stage="B1", pass_index=index)
                current.update({"pass": index, "calls": {name: [] for name in layers}})
                entry: dict[str, Any] = {"pass": index, "state": "started", "calls": current["calls"]}
                record["passes"].append(entry)        # registered before the pass runs
                with rb.install("reference", allowed=holder["verified"]):
                    grads = ctx["R"]()
                dm.check_finite(grads, f"B1 pass {index}")
                entry["weight_grad"] = {}
                for name in layers:
                    g = grads.get(f"{name}.weight")
                    if g is None:
                        raise MappingFailed(f"{name}.weight has no gradient")
                    entry["weight_grad"][name] = describe(g, keep.get(("wgrad", name)))
                    if index == 1:
                        keep[("wgrad", name)] = keep_copy(g)
                    if layer_info(layers[name])["weight"] != record["layers"][name]["info"]["weight"]:
                        raise MappingFailed(f"{name}: the weight changed between passes")
                check_calls(setting, spec, current["calls"], record["passes"])
                entry["state"] = "completed"
        finally:
            for handle in handles:
                handle.remove()
        for name in layers:
            record["layers"][name]["judgement"] = judge_b1(record["passes"], name, spec)
        holder["b1_keep"] = keep
        holder["b1_layers"] = layers
    return run


def check_calls(setting: str, spec: dict[str, Any], calls: dict[str, list], passes: list) -> None:
    """Every window of the fixed table exactly once per kind, nothing else (LB-R4): forward-only windows one initial
    forward; windows with a gradient one initial forward, one gradient and (checkpointed) one recomputation. The
    window -> input shape map is the same in every pass, and the npoint dimension follows the point counts."""
    forward_only = [label for label, _n in spec["forward_only"]]
    with_grad = [label for label, _n in spec["with_grad"]]
    points = dict(spec["forward_only"] + spec["with_grad"])
    for name, entry in calls.items():
        if not all(c["finite"] for c in entry):
            raise dm.NonFiniteGradient(f"{name}: a captured tensor is not finite")
        count: dict[tuple, int] = {}
        for c in entry:
            count[(c["window"], c["kind"])] = count.get((c["window"], c["kind"]), 0) + 1
        want = {(w, "initial"): 1 for w in forward_only + with_grad}
        want.update({(w, "gradient"): 1 for w in with_grad})
        if spec["recompute"]:
            want.update({(w, "recompute"): 1 for w in with_grad})
        if count != want:
            raise MappingFailed(f"{name}: calls {sorted(count.items())} differ from the expected "
                                f"{sorted(want.items())}")
        shapes = {c["window"]: tuple(c["shape"]) for c in entry if c["kind"] == "initial"}
        if any(len(s) != 4 for s in shapes.values()) or len(set(shapes.values())) != len(shapes):
            raise MappingFailed(f"{name}: window input shapes not 4-d or not distinct: {shapes}")
        by_points = sorted(shapes, key=lambda w: points[w])
        by_npoint = sorted(shapes, key=lambda w: shapes[w][2])
        if by_points != by_npoint:
            raise MappingFailed(f"{name}: the npoint order {by_npoint} does not follow the point counts {by_points}")
        first = next((p for p in passes if p["calls"] is not calls), None)
        if first is not None:
            first_shapes = {c["window"]: tuple(c["shape"]) for c in first["calls"][name] if c["kind"] == "initial"}
            if first_shapes != shapes:
                raise MappingFailed(f"{name}: the window -> shape map differs from pass 1")


def judge_b1(passes: list, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Per layer over the 5 passes (report 92.3 table, 104.2-LB-R3 / R4). Compared exactly (hash) across passes, per
    window and kind, only when every series has exactly B1_PASSES entries: the activations of the windows with a
    gradient (initial and, checkpointed, recomputation), their upstream gradients, and the weight gradient. A pass
    where the recomputation's activation differs from the initial forward's is an anomaly of its own: B2 is not due
    until that correspondence is understood. Forward-only windows are recorded apart."""
    with_grad = {label for label, _n in spec["with_grad"]}

    def series(kind_filter):
        out: dict[str, list] = {}
        for p in passes:
            for c in p["calls"][name]:
                if kind_filter(c):
                    out.setdefault(f"{c['kind']}:{c['window']}", []).append(c["sha256"])
        return out
    activations = series(lambda c: c["kind"] in ("initial", "recompute") and c["window"] in with_grad)
    forward_only = series(lambda c: c["kind"] == "initial" and c["window"] not in with_grad)
    upstream = series(lambda c: c["kind"] == "gradient")
    weight = [p["weight_grad"][name]["sha256"] for p in passes]
    complete = len(passes) == B1_PASSES and len(weight) == B1_PASSES and all(
        len(v) == B1_PASSES for v in list(activations.values()) + list(upstream.values()) + list(forward_only.values()))
    if not complete:
        raise MappingFailed(f"{name}: a comparison series does not have {B1_PASSES} passes")
    act_equal = all(len(set(v)) == 1 for v in activations.values())
    up_equal = all(len(set(v)) == 1 for v in upstream.values())
    within_pass = []
    for p in passes:                                   # under checkpoint: initial vs recomputation in one pass
        by: dict[str, dict[str, str]] = {}
        for c in p["calls"][name]:
            if c["kind"] in ("initial", "recompute") and c["window"] in with_grad:
                by.setdefault(c["window"], {})[c["kind"]] = c["sha256"]
        within_pass.append({w: v.get("initial") == v.get("recompute") for w, v in by.items() if "recompute" in v})
    recompute_mismatch = sorted({w for row in within_pass for w, ok in row.items() if not ok})
    if not act_equal and not up_equal:
        verdict = "both_differ_investigate_both_sides"
    elif not act_equal:
        verdict = "activation_differs_investigate_input_side"
    elif not up_equal:
        verdict = "upstream_differs_investigate_output_side"
    elif len(set(weight)) > 1:
        verdict = "inputs_equal_weight_grad_differs_candidate_layer_weight_grad"
    else:
        verdict = "not_reproduced_in_5_passes_not_resolved"
    anomalies = (["initial_forward_differs_from_recomputation"] if recompute_mismatch else [])
    b2_due = act_equal and up_equal and not anomalies
    return {"activations_equal": act_equal, "upstream_equal": up_equal, "weight_grad_identical": len(set(weight)) == 1,
            "forward_only_activations_equal": all(len(set(v)) == 1 for v in forward_only.values()),
            "initial_equals_recompute": within_pass, "recompute_mismatch_windows": recompute_mismatch,
            "anomalies": anomalies,
            "distinct_hashes": {"activations": {k: len(set(v)) for k, v in activations.items()},
                                "upstream": {k: len(set(v)) for k, v in upstream.items()},
                                "weight_grad": len(set(weight))},
            "verdict": verdict, "B2_due": b2_due,
            "B2_not_due_reason": None if b2_due else ("anomaly: " + ", ".join(anomalies) if anomalies else verdict)}


# ---- B2: the isolated weight-gradient computation ----------------------------------------------------------


def b2_stage(setting: str):
    def run(holder, values, progress, device) -> None:
        import torch
        import torch.nn.functional as F

        record: dict[str, Any] = {"layers": {}}
        values["B2"] = record
        keep, layers = holder["b1_keep"], holder["b1_layers"]
        b1 = values["B1"]
        spec = expected_windows(setting, values)
        original = {"cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                    "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)}
        record["config_before"] = dc.actual_config()
        try:
            for name, module in layers.items():
                judgement = b1["layers"][name]["judgement"]
                if not judgement["B2_due"]:
                    record["layers"][name] = {"state": "not_due", "reason": judgement["B2_not_due_reason"]}
                    continue
                info = b1["layers"][name]["info"]
                layer_rec: dict[str, Any] = {"state": "started", "pairs": []}
                record["layers"][name] = layer_rec
                if layer_info(module) != info:
                    raise MappingFailed(f"{name}: weight / bias / layout / conv parameters differ from the B1 record")
                conv = {"stride": module.stride, "padding": module.padding, "dilation": module.dilation,
                        "groups": module.groups}
                has_bias = module.bias is not None
                layer_rec["form"] = {"M2_grad_targets": ["input", "weight"] + (["bias"] if has_bias else []),
                                     "bias": "present" if has_bias else "absent",
                                     "leaves": "made once per pair, reused for every repeat and both conditions"}
                act_kind = "recompute" if spec["recompute"] else "initial"
                m2_sum = None
                for label, _points in spec["with_grad"]:
                    where = f"{name} {label}"
                    x = restore_copy(keep[("act", name, label, act_kind)], device, f"{where} activation")
                    g = restore_copy(keep[("grad", name, label)], device, f"{where} upstream")
                    weight = restore_copy(keep_copy(module.weight), device, f"{where} weight")
                    bias = None if not has_bias else restore_copy(keep_copy(module.bias), device, f"{where} bias")
                    # M2 leaves: made once and reused (LB-R2); autograd.grad does not accumulate into them.
                    xi = restore_copy(keep[("act", name, label, act_kind)], device, f"{where} M2 input")
                    xi.requires_grad_(True)
                    wi = weight.detach().clone(memory_format=torch.preserve_format).requires_grad_(True)
                    bi = None if bias is None else bias.detach().clone().requires_grad_(True)
                    targets = [xi, wi] + ([] if bi is None else [bi])
                    pair: dict[str, Any] = {"window": label, "activation_kind": act_kind,
                                            "activation": keep[("act", name, label, act_kind)]["sha256"],
                                            "activation_layout": layout(x),
                                            "upstream": keep[("grad", name, label)]["sha256"],
                                            "upstream_layout": layout(g), "results": {}}
                    layer_rec["pairs"].append(pair)
                    for condition in B2_CONDITIONS:
                        torch.backends.cudnn.deterministic = condition["cudnn_deterministic"]
                        torch.backends.cudnn.benchmark = condition["cudnn_benchmark"]
                        label_c = "deterministic" if condition["cudnn_deterministic"] else "default"
                        for method in B2_METHODS:
                            progress.update(stage="B2", layer=name, window=label, condition=label_c, method=method)
                            pair["results"][f"{method}:{label_c}"] = row = {"condition": dc.actual_config(),
                                                                            "repeats": []}
                            outs = []
                            for repeat in range(B2_REPEATS):
                                if method == "M1_conv2d_weight":
                                    w_grad = torch.nn.grad.conv2d_weight(x, weight.shape, g, **conv)
                                else:
                                    out = F.conv2d(xi, wi, bi, **conv)
                                    w_grad = torch.autograd.grad(out, targets, grad_outputs=g)[1]
                                if not bool(w_grad.isfinite().all()):
                                    raise dm.NonFiniteGradient(f"{where} {method} repeat {repeat}: not finite")
                                cpu = w_grad.detach().to("cpu").double()
                                outs.append(cpu)
                                diff = cpu - outs[0]
                                row["repeats"].append({"sha256": rc.tensor_sha256(w_grad)["sha256"],
                                                       "max_abs_diff_vs_first": float(diff.abs().max()),
                                                       "relative_l2_vs_first": diag.relative(
                                                           float(diff.norm()), float(outs[0].norm()))})
                            row.update(identical=len({r["sha256"] for r in row["repeats"]}) == 1,
                                       max_abs_diff_vs_first=max(r["max_abs_diff_vs_first"] for r in row["repeats"]),
                                       relative_rule="||g_i - g_1||_2 / ||g_1||_2 in float64; ||g_1|| = 0 gives 0 "
                                                     "when the difference is 0, else undefined (null)")
                            if method == "M2_conv2d_autograd" and label_c == "default":
                                m2_sum = outs[0] if m2_sum is None else m2_sum + outs[0]
                pass1_w = keep[("wgrad", name)]["tensor"].double()
                diff = None if m2_sum is None else float((m2_sum - pass1_w).abs().max())
                rows = [r for p in layer_rec["pairs"] for r in p["results"].values()]
                layer_rec.update(
                    state="completed",
                    reproduced_by_isolated_computation=any(not r["identical"] for r in rows),
                    by_condition_method={key: all(p["results"][key]["identical"] for p in layer_rec["pairs"])
                                         for key in layer_rec["pairs"][0]["results"]} if layer_rec["pairs"] else {},
                    m2_sum_vs_pass1_weight_grad={
                        "max_abs_diff": diff,
                        "relative_l2": None if m2_sum is None else diag.relative(float((m2_sum - pass1_w).norm()),
                                                                                 float(pass1_w.norm())),
                        "note": "fixed-order sum of single-call contributions; not required to equal"})
        finally:
            torch.backends.cudnn.deterministic = original["cudnn_deterministic"]
            torch.backends.cudnn.benchmark = original["cudnn_benchmark"]
            record["config_after"] = dc.actual_config()
    return run


# ---- process modes -----------------------------------------------------------------------------------------


def check_default_config() -> dict[str, Any]:
    config = dc.actual_config()
    mismatched = sorted(k for k, v in DEFAULT_CONFIG.items() if config.get(k) != v)
    if mismatched:
        raise RuntimeError(f"stage B runs with nothing requested; found {mismatched}")
    return config


def mode_run(target: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    if target not in TARGETS:
        raise SystemExit(f"{target} is not a stage B target")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": target, "status": "diagnostic",
                            "reasons": [], "valid": False, "state": "exception", "values": {}, "config": {}}
    try:
        line["source_sha256"], line["runtime"] = sources(), diag._runtime()
        line["config"]["at_start"] = check_default_config()
        if target == "U0":
            rc.u0(line)
        else:
            rc.setting_run(target, line, rc.u0_gate(run_id, schema=SCHEMA), through="U2_U3",
                           extra_stages=(("B1", b1_stage(target)), ("B2", b2_stage(target))))
        line["config"]["after"] = dc.actual_config()
        line["config"]["unchanged"] = line["config"]["after"] == line["config"]["at_start"]
        if not line["config"]["unchanged"]:
            line.update(valid=False, state="config_changed")
    except BaseException as error:  # noqa: BLE001 - keep what was obtained
        line["valid"], line["state"] = False, "exception"
        line["reasons"] = [f"{type(error).__name__}: {error}"[:300]]
        try:
            line["values"]["traceback"] = traceback.format_exc()[-3000:]
        except Exception:  # noqa: BLE001
            pass
    try:
        text = json.dumps(line, sort_keys=True, allow_nan=False, default=str)
    except ValueError as error:
        text = json.dumps({**{k: line[k] for k in ("schema", "run_id", "target", "status")}, "valid": False,
                           "state": "not_standard_json", "reasons": [str(error)[:300]]}, sort_keys=True)
    saved = json.loads(text)
    stream.write(text + "\n")
    stream.close()
    return 0 if saved.get("valid") is True and saved.get("state") == "completed" else 3


def mode_summarize(records: Path, invocations: Path) -> int:
    lines, problems = vc.read_lines(records)
    calls, call_problems = vc.read_lines(invocations)
    problems = list(problems) + [f"invocations:{p}" for p in call_problems]
    run_id = os.environ.get(RUN_ID_ENV)
    good: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            problems.append(f"line{number}:not_an_object")
            continue
        target = line.get("target")
        if not (isinstance(target, str) and target in TARGETS):
            problems.append(f"line{number}:target_invalid")
        elif target in good:
            problems.append(f"line{number}:duplicated")
        else:
            good[target] = line
        for key, want in (("schema", SCHEMA), ("run_id", run_id), ("status", "diagnostic")):
            if line.get(key) != want:
                problems.append(f"line{number}:{key}")
        if type(line.get("valid")) is not bool or line["valid"] != (line.get("state") == "completed"):
            problems.append(f"line{number}:valid_state")
    if not lines or not (isinstance(lines[0], dict) and lines[0].get("target") == "U0"):
        problems.append("line1:not_U0")
    covered = 0
    for number, call in enumerate(calls, start=1):
        where = f"invocation{number}"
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
        if not (isinstance(call.get("target"), str) and isinstance(line, dict) and line.get("target") == call["target"]):
            problems.append(f"{where}:target")
        elif call["exit_code"] != (0 if line.get("valid") is True and line.get("state") == "completed" else 3):
            problems.append(f"{where}:exit_code")
    if covered != len(lines):
        problems.append("lines_outside_any_invocation")
    configs = {t: (l.get("config") or {}).get("at_start") for t, l in good.items()}
    if len({json.dumps(c, sort_keys=True) for c in configs.values()}) > 1:
        problems.append("config_differs_between_processes")
    u0_line = good.get("U0")
    u0_met = bool(u0_line) and u0_line.get("valid") is True and u0_line.get("state") == "completed" and (
        (u0_line.get("values") or {}).get("candidate_conditions_met") is True) and sorted(
        (u0_line.get("values") or {}).get("unit_verified_ops") or []) == sorted(rc.OPS)
    for target, line in good.items():
        if target == "U0" or line.get("state") in ("exception", "not_standard_json"):
            continue
        gate = (line.get("values") or {}).get("u0_gate") or {}
        if gate.get("met") is not u0_met or (u0_met and gate.get("line_sha256") != rc.line_sha256(u0_line)):
            problems.append(f"{target}:u0_gate_inconsistent")
    collected = not problems and sorted(good) == sorted(TARGETS)
    overview = {}
    for s in SETTINGS:
        v = (good.get(s) or {}).get("values") or {}
        b1 = (v.get("B1") or {}).get("layers") or {}
        b2 = (v.get("B2") or {}).get("layers") or {}
        overview[s] = {"state": (good.get(s) or {}).get("state"),
                       "stages": {n: st.get("state") for n, st in (v.get("stages") or {}).items()},
                       "progress_at_stop": v.get("progress_at_stop"),
                       "layers": {name: {"B1": (b1.get(name) or {}).get("judgement"),
                                         "B2": {k: (b2.get(name) or {}).get(k) for k in
                                                ("state", "reason", "reproduced_by_isolated_computation",
                                                 "by_condition_method", "m2_sum_vs_pass1_weight_grad")}}
                                  for name in LAYERS[s]}}
    out = {"schema": SCHEMA + "_summary", "run_id": run_id, "targets": len(TARGETS), "received": len(lines),
           "missing": [t for t in TARGETS if t not in good], "all_targets_collected": collected,
           "u0_gate_met": u0_met, "config_at_start": configs.get("U0"),
           "states": {t: l.get("state") for t, l in good.items()}, "overview": overview, "problems": problems[:50],
           "meaning": "record only; a judgement names where to look next, it does not identify the source"}
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0 if collected else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 stage B: layer-level isolation (record only)")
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
