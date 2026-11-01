"""S5-19 D plan (report sections 76-84): checks of the deterministic reference backward. RECORD ONLY.

Nothing here writes into, or changes, the V2 catalogue / results / summary, the diagnosis or the design measurement,
and nothing here is a V2 pass / fail or an adopted threshold. Candidate conditions are evaluated and recorded as
"candidate met / not met"; exceeding a candidate is "unresolved, to be investigated", never a diagnosis of a cause.
The values come from synthetic inputs and this implementation / environment and are not generalised.

Targets (one process each, U0 first):
    U0      U1 gradcheck of the pure float64 reference forward + reference backward (features only; idx and weight
            fixed); hand-made cases against exact Fraction sums; and the GPU unit check of every op class the reference
            can replace (grouping, gather of group.py, gather of subsample.py, three_interpolate) on synthetic inputs.
    S1..S9  the settings of report 68.1 on the V2 fixtures, only when the U0 line of this run is complete and its
            candidate conditions are met (read from records.jsonl; report 79.2-REF-R1). Stages, each a gate for the
            next (a stage that is not met stops the setting and the rest is "not_run"):
            U2_U3  the first D_CALLS_PER_OP calls of each op in one forward of the setting's first window (S8 / S9:
                   the first window of video A, the measured loss), with input / upstream hashes: forward
                   correspondence, reference backward against a NumPy long-double sequential accumulation (exact and,
                   for three_interpolate, float32-rounded products), op-level reference repeat, production backward
                   D_PROD_REPEATS times; plus "the model forward is the production forward" (forward attributes
                   untouched, model outputs equal with and without the swap). Only ops accepted here are swapped.
            W      the R and Q paths in the fixed order R1,Q1,R2,Q2,R3,Q3,R4,R5 with the reference backward and with
                   the production backward: W1 = reference repeats exactly equal; W2 = reference inside the
                   production spread (auxiliary evidence, but a gate); the op calls and their unit coverage
            T3     systematic perturbations of the reference Q; detection needs the normal control, defined
                   differences and a valid (effective-size-checked) perturbation (REF-R2 / REF-R3)
            T4     S1-S5: recompute-only input shift with the reference backward; injection, realised gradient
                   change, normal control and detection recorded apart; only all four make a detection
            Stage completion ("measurement") and discrimination are summarised apart (report 81.2-REF-R1a): the
            D plan negatives (D_REQUIRED_T3, and T4 at every eps; not the B+C dm.REQUIRED, report 83.2-REF-R1c) are
            each detected / missed / not_evaluated (S7 parameter: not_applicable), and only "every applicable
            required one detected" counts towards the candidate conditions.

    CONFIRM_S5_19_V2_REFERENCE=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      bash checks/dummy/check_dummy_s5_19_v2_reference_check.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v2_design_measure as dm  # noqa: E402  (accepted: settings, paths, units, perturbations)
import check_dummy_s5_19_v2_noise_diag as diag  # noqa: E402  (accepted: identity, groups)
import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_reference_check_v2"
RUN_ID_ENV = "S5_19_REFERENCE_RUN_ID"
RECORDS_ENV = "S5_19_REFERENCE_RECORDS"
TARGETS = ("U0",) + tuple(dm.SETTINGS)
OPS = ("grouping", "gather_group", "gather_subsample", "three_interpolate")   # = s5_19_v2_reference_backward.OPS
D_CALLS_PER_OP, D_PROD_REPEATS = 4, 5
UPSTREAM_SEED, U0_GPU_SEED = 20261028, 20261029
U1_SEEDS = (1, 2, 3)
# Candidate conditions (report 76.3 as amended by 77.2-D-R3 / D-R4, 79.2-REF-R6); recorded as met / not met only.
U2_REL_CANDIDATE, U3_REL_CANDIDATE, W2_FACTOR = 1e-6, 1e-5, 1.5
FORWARD_REL_CANDIDATE = 1e-6       # three_interpolate: float32 production forward against the float64 forward
S7_CHANNEL_CANDIDATE = 1e-6        # S7: the rounding of the float32 branch sum allowed in the normal control
# D plan negatives (report 76.4, 83.2-REF-R1c), fixed before the run; the B+C list dm.REQUIRED is not used here.
# Required: every systematic perturbation of 1e-3 and 1e-2 (global / local / parameter) and, S1-S5, T4 at every eps.
# Reference only: the smaller global perturbations of the design measurement. S7 has no parameter type (SA3 tensor
# only); its local perturbation is judged per channel.
D_REQUIRED_T3 = ("global_systematic_0.001", "global_systematic_0.01", "local_systematic_0.001", "local_systematic_0.01",
                 "parameter_systematic_0.001", "parameter_systematic_0.01")
D_REFERENCE_T3 = ("global_random_0.0002", "global_random_0.0005", "global_random_0.001", "global_systematic_0.0002",
                  "global_systematic_0.0005")
D_NOT_APPLICABLE = {"S7": ("parameter_systematic_0.001", "parameter_systematic_0.01")}
# Not in dm.PERTURBATIONS (global systematic stops at 1e-3): added here with dm's functions, seed type 2, size index 4
# (no collision with dm's j = 1..3 or with T4's type 5).
D_EXTRA_T3 = (("global_systematic", 1e-2, 2, 4),)
VIDEO_A_SEED_OFFSET = 11           # S8 / S9: video A of dm.build_setting (gx.S_INPUT + 11), the measured loss
FILES = ("checks/dummy/check_dummy_s5_19_v2_reference_check.py", "checks/dummy/check_dummy_s5_19_v2_reference_check.sh",
         "checks/dummy/s5_19_v2_reference_backward.py") + dm.DESIGN_FILES


class GateNotMet(RuntimeError):
    """A candidate condition or a prerequisite of the next stage is not met (report 79.2-REF-R1)."""


def sources() -> dict[str, str]:
    names = list(FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in dict.fromkeys(names)}


def tensor_sha256(tensor) -> dict[str, Any]:
    """dtype, shape and the bytes of a contiguous CPU copy (report 79.2-REF-R6)."""
    t = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode("utf-8"))
    digest.update(t.numpy().tobytes())
    return {"dtype": str(t.dtype), "shape": list(t.shape), "sha256": digest.hexdigest()}


def window_sha256(window) -> str:
    import torch

    digest = hashlib.sha256()
    for key in sorted(window):
        value = window[key]
        digest.update(key.encode("utf-8"))
        digest.update((tensor_sha256(value)["sha256"] if torch.is_tensor(value) else repr(value)).encode("utf-8"))
    return digest.hexdigest()


def _metrics(ours, reference_np, where: str) -> dict[str, Any]:
    """ours (torch, any dtype) against a long-double / exact reference array: relative L2, max abs, norms. A
    non-finite value or a shape mismatch stops the stage (REF-R6), it is never an undefined value."""
    import numpy as np
    import torch

    a = ours.detach().to("cpu").to(torch.float64).numpy().astype(np.longdouble)
    ref = np.asarray(reference_np, dtype=np.longdouble)
    if a.shape != ref.shape:
        raise RuntimeError(f"{where}: shape {a.shape} against {ref.shape}")
    if not (np.isfinite(a).all() and np.isfinite(ref).all()):
        raise dm.NonFiniteGradient(f"{where}: not finite")
    diff = a - ref
    ref_norm = float(np.sqrt((ref * ref).sum()))
    diff_norm = float(np.sqrt((diff * diff).sum()))
    return {"relative_l2": diag.relative(diff_norm, ref_norm), "max_abs": float(np.abs(diff).max()) if diff.size else 0.0,
            "reference_norm": ref_norm, "difference_norm": diff_norm}


def rel_met(metrics: dict[str, Any], candidate: float) -> bool:
    value = metrics["relative_l2"]["value"]
    return value is not None and math.isfinite(value) and value <= candidate


def run_stage(stages: dict[str, Any], name: str, fn: Callable[[], Any]) -> None:
    """As dm._stage, plus "gate_not_met", "unverified_op_used" and an exception's own `stage_state` attribute (other
    exceptions stay "exception", as before); the stage is registered before it runs."""
    import torch

    import s5_19_v2_reference_backward as rb

    stages[name] = {"state": "started"}
    try:
        fn()
    except GateNotMet as error:
        stages[name] = {"state": "gate_not_met", "reason": str(error)[:500]}
        return
    except Exception as error:  # noqa: BLE001 - recorded per stage
        oom = isinstance(error, torch.cuda.OutOfMemoryError)
        if oom:
            torch.cuda.empty_cache()
        state = ("oom" if oom else "non_finite" if isinstance(error, dm.NonFiniteGradient) else
                 "unverified_op_used" if isinstance(error, rb.UnverifiedOperation) else
                 getattr(error, "stage_state", None) or "exception")   # e.g. stage B "mapping_failed" (104.2-LB-R5)
        stages[name] = {"state": state, "reason": f"{type(error).__name__}: {error}"[:300],
                        "traceback": traceback.format_exc()[-2000:]}
        return
    stages[name] = {"state": "completed"}


def run_plan(plan: list, stages: dict[str, Any], progress: dict[str, Any]) -> None:
    """Runs the stages in order; the progress is reset when a stage starts, so after a stop it holds where that stage
    got (op, call, part, repeat, passes done). The first stage not completed stops the rest ("not_run")."""
    for index, (name, fn) in enumerate(plan):
        progress.clear()
        progress["stage"] = name
        run_stage(stages, name, fn)
        if stages[name]["state"] != "completed":
            for later, _fn in plan[index + 1:]:
                stages[later] = {"state": "not_run", "reason": f"stopped after {name} ({stages[name]['state']})"}
            break


def finish(out: dict[str, Any], values: dict[str, Any], states: dict[str, str], progress: dict[str, Any]) -> None:
    """Measurement completion apart from the candidate / discrimination conditions. The progress is cleared only
    when every stage completed; otherwise it is kept, and copied to progress_at_stop (report 81.2-REF-R4a)."""
    complete = all(state == "completed" for state in states.values())
    stopped = next((n for n, state in states.items() if state != "completed"), None)
    values["measurement"] = {"stopped_at": stopped, "stop_state": states.get(stopped), "all_gates_met": complete}
    if complete:
        progress.clear()
    else:
        values["progress_at_stop"] = dict(progress)
    out.update(valid=complete, state="completed" if complete else
               "gate_not_met" if "gate_not_met" in states.values() else "partial")


# ---- one op call: forward correspondence, U2, U3 (U0 synthetic and S1-S9 captured) ---------------------------


def production_ops() -> dict[str, Any]:
    import s5_19_v2_reference_backward as rb

    group, subsample, upsampling = rb.openpoints_layers()
    return {"grouping": group.grouping_operation, "gather_group": group.gather_operation,
            "gather_subsample": subsample.gather_operation, "three_interpolate": upsampling.three_interpolate}


def op_check(kind: str, args: tuple, upstream_seed: int, device, row: dict[str, Any],
             progress: dict[str, Any]) -> None:
    """Fills `row`, registered by the caller before this starts (report 79.2-REF-R4), as it goes."""
    import numpy as np
    import torch

    import s5_19_v2_reference_backward as rb

    row["state"] = "started"
    features = args[0]
    production_op = production_ops()[kind]
    row["inputs"] = {name: tensor_sha256(t) for name, t in zip(("features", "idx", "weight"), args)}
    if not bool(features.isfinite().all()) or (kind == "three_interpolate" and not bool(args[2].isfinite().all())):
        raise dm.NonFiniteGradient(f"{kind}: captured input not finite")
    with torch.no_grad():
        out_prod = production_op(features, *args[1:])
    if not bool(out_prod.isfinite().all()):
        raise dm.NonFiniteGradient(f"{kind}: production forward not finite")
    generator = torch.Generator(device=device).manual_seed(upstream_seed)
    upstream = torch.randn(out_prod.shape, generator=generator, device=device, dtype=out_prod.dtype)
    row.update(upstream_seed=upstream_seed, upstream=tensor_sha256(upstream))
    # Forward: the production CUDA forward against the pure float64 forward (numerical correspondence only; the model
    # keeps the production forward, checked apart in U2_U3 / D-R1). grouping / gather copy values: exact equality.
    if kind == "grouping":
        ref_fwd = rb.grouping_forward(features.double(), args[1])
    elif kind.startswith("gather"):
        ref_fwd = rb.gather_forward(features.double(), args[1])
    else:
        ref_fwd = rb.three_interpolate_forward(features.double(), args[1], args[2].double())
    forward = _metrics(out_prod, ref_fwd.to("cpu").numpy(), f"{kind} forward")
    forward["rule"] = "exact" if kind != "three_interpolate" else f"relative_l2 <= {FORWARD_REL_CANDIDATE:g}"
    forward["met"] = (forward["max_abs"] == 0.0) if kind != "three_interpolate" else rel_met(forward,
                                                                                               FORWARD_REL_CANDIDATE)
    row["forward"] = forward
    # Independent CPU long-double accumulation in the original order.
    if kind == "three_interpolate":
        idx, weight = args[1], args[2]
        index_flat = idx.reshape(idx.shape[0], -1).to(torch.int64)
        exact_products = (upstream.double().unsqueeze(-1) * weight.double().unsqueeze(1)).reshape(
            upstream.shape[0], upstream.shape[1], -1)
        rounded_products = (upstream.unsqueeze(-1) * weight.unsqueeze(1)).reshape(
            upstream.shape[0], upstream.shape[1], -1).double()
        long_exact = rb.numpy_longdouble_scatter(exact_products, index_flat, features.shape[-1])
        long_rounded = rb.numpy_longdouble_scatter(rounded_products, index_flat, features.shape[-1])
        contributions = exact_products
    else:
        values = upstream.reshape(upstream.shape[0], upstream.shape[1], -1).double()
        index_flat = args[1].reshape(args[1].shape[0], -1).to(torch.int64)
        long_exact = long_rounded = rb.numpy_longdouble_scatter(values, index_flat, features.shape[-1])
        contributions = values
    n_dest = features.shape[-1]
    counts = torch.stack([torch.bincount(index_flat[b], minlength=n_dest) for b in range(index_flat.shape[0])])
    row.update(contributions=int(index_flat.shape[1]), max_contributions_per_destination=int(counts.max()),
               unreferenced_destinations=int((counts == 0).sum()),
               contributions_abs_sum=float(contributions.abs().sum()),
               long_exact_norm=float(np.sqrt((np.asarray(long_exact, dtype=np.longdouble) ** 2).sum())))

    def reference(rounded_product=False):
        if kind == "grouping":
            return rb.grouping_backward(upstream, args[1], n_dest)
        if kind.startswith("gather"):
            return rb.gather_backward(upstream, args[1], n_dest)
        return rb.three_interpolate_backward(upstream, args[1], args[2], n_dest, rounded_product=rounded_product)

    # U2: the reference backward (float32 output, as connected to the model)
    progress.update(part="U2")
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    ours = reference()
    row["reference_peak_extra_bytes"] = int(torch.cuda.max_memory_allocated(device) - before)
    row["reference_layout"] = dict(rb.LAST_LAYOUT)
    row["reference_output"] = tensor_sha256(ours)
    row["U2"] = _metrics(ours, long_exact, f"{kind} U2")
    row["U2_reference_repeat_identical"] = bool(torch.equal(ours, reference()))
    if kind == "three_interpolate":
        row["U2_rounded_product_vs_long_rounded"] = _metrics(reference(rounded_product=True), long_rounded,
                                                             f"{kind} U2 rounded products")
    # U3: the production backward, D_PROD_REPEATS times with fresh output buffers; each repeat stored when done.
    row["U3"] = u3 = []
    for repeat in range(D_PROD_REPEATS):
        progress.update(part="U3", repeat=repeat)
        leaf = features.clone().requires_grad_(True)
        out = production_op(leaf, *args[1:])
        (grad,) = torch.autograd.grad(out, leaf, grad_outputs=upstream)
        u3.append({"repeat": repeat, "output": tensor_sha256(grad),
                   "vs_long_exact": _metrics(grad, long_exact, f"{kind} U3 repeat {repeat}"),
                   "vs_long_rounded_products": _metrics(grad, long_rounded, f"{kind} U3 repeat {repeat}")})
    acceptance = {"forward_corresponds": forward["met"],
                  "U2": rel_met(row["U2"], U2_REL_CANDIDATE),
                  "reference_repeat_identical": row["U2_reference_repeat_identical"],
                  "U3_every_repeat": len(u3) == D_PROD_REPEATS and all(rel_met(r["vs_long_exact"], U3_REL_CANDIDATE)
                                                                       for r in u3)}
    if kind == "three_interpolate":
        acceptance["U2_rounded_product"] = rel_met(row["U2_rounded_product_vs_long_rounded"], U2_REL_CANDIDATE)
    row.update(acceptance=acceptance, accepted=all(acceptance.values()), state="completed")


# ---- U0: U1 gradcheck, hand-made cases, GPU unit check of every op ------------------------------------------


def synthetic_args(kind: str, case: int, device) -> tuple:
    """Fixed synthetic inputs (float32 / int32, contiguous, on the GPU). Case 0 is small with duplicated and
    unreferenced destinations; case 1 has the sizes of a PointNeXt-S stage."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(U0_GPU_SEED + 100 * OPS.index(kind) + case)
    b, c, n = (1, 3, 9) if case == 0 else (2, 64, 1024)
    if kind == "grouping":
        p, s = (4, 5) if case == 0 else (256, 32)
        idx = torch.randint(0, n - 2 if case == 0 else n, (b, p, s), generator=g, dtype=torch.int32)
        return torch.randn(b, c, n, generator=g).to(device), idx.to(device)
    if kind.startswith("gather"):
        m = 6 if case == 0 else 512
        idx = torch.randint(0, n - 2 if case == 0 else n, (b, m), generator=g, dtype=torch.int32)
        return torch.randn(b, c, n, generator=g).to(device), idx.to(device)
    m_known, n_query = (5, 7) if case == 0 else (256, 1024)
    idx = torch.randint(0, m_known - 1 if case == 0 else m_known, (b, n_query, 3), generator=g, dtype=torch.int32)
    weight = torch.rand(b, n_query, 3, generator=g) + 1e-3
    weight = weight / weight.sum(dim=-1, keepdim=True)
    return (torch.randn(b, c, m_known, generator=g).to(device), idx.to(device), weight.to(device).contiguous())


def u0(out: dict[str, Any]) -> None:
    """Stages U1 -> hand_made -> gpu_ops, each a gate for the next (report 81.2-REF-R1b): a candidate condition not
    met is "gate_not_met", an exception is recorded as such, and the later stages are "not_run"."""
    import torch

    import s5_19_v2_fixtures as gx
    import s5_19_v2_reference_backward as rb

    values = out["values"]
    stages: dict[str, Any] = {}
    progress: dict[str, Any] = {}
    values.update(stages=stages, progress=progress)
    out.update(valid=False, state="partial")
    device = gx.require_cuda()

    def u1():
        values["U1_gradcheck"] = gradcheck_rows = []
        for op in ("grouping", "gather", "three_interpolate"):
            for seed in U1_SEEDS:
                progress.update(part="U1", op=op, seed=seed)
                g = torch.Generator(device="cpu").manual_seed(1000 * seed + len(op))
                if op == "grouping":
                    features = torch.randn(1, 3, 7, generator=g, dtype=torch.float64, requires_grad=True)
                    idx = torch.randint(0, 7, (1, 4, 3), generator=g, dtype=torch.int32)
                    fn = lambda f, i=idx: rb.RefGrouping64.apply(f, i)  # noqa: E731
                elif op == "gather":
                    features = torch.randn(1, 3, 6, generator=g, dtype=torch.float64, requires_grad=True)
                    idx = torch.randint(0, 6, (1, 8), generator=g, dtype=torch.int32)
                    fn = lambda f, i=idx: rb.RefGather64.apply(f, i)  # noqa: E731
                else:
                    features = torch.randn(1, 2, 5, generator=g, dtype=torch.float64, requires_grad=True)
                    idx = torch.randint(0, 5, (1, 6, 3), generator=g, dtype=torch.int32)
                    weight = torch.rand(1, 6, 3, generator=g, dtype=torch.float64)
                    fn = lambda f, i=idx, w=weight: rb.RefThreeInterpolate64.apply(f, i, w)  # noqa: E731
                try:
                    ok = bool(torch.autograd.gradcheck(fn, (features,)))
                    gradcheck_rows.append({"op": op, "seed": seed, "passed": ok})
                except Exception as error:  # noqa: BLE001 - a gradcheck failure is recorded, not hidden
                    gradcheck_rows.append({"op": op, "seed": seed, "passed": False,
                                           "reason": f"{type(error).__name__}: {error}"[:300]})
        failed = sorted({r["op"] for r in gradcheck_rows if not r["passed"]})
        if failed:
            raise GateNotMet(f"U1 gradcheck not passed: {failed}")

    def hand_made():
        # Hand-made cases against exact sums (report 77.2-D-R2); the reference runs on the GPU, as in the model. Each
        # case is registered before it runs and completed in place (REF-R4).
        cases = {
            "duplicates_and_unreferenced": ([[[1.0, 2.0, 3.0, 4.0]]], [[2, 0, 2, 2]], 5),
            "cancellation": ([[[1e8, 1.0, -1e8]]], [[1, 1, 1]], 2),
            "mixed_magnitudes": ([[[1e-8, 1.0, 1e8, -1.0, 3e-8]]], [[0, 0, 0, 0, 0]], 1),
            "batch_and_channel_separation": ([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]],
                                              [[-1.0, -2.0, -3.0], [5.0, 6.0, 7.0]]], [[0, 1, 0], [2, 2, 1]], 3),
            "one_destination": ([[[0.1] * 9]], [[0] * 9], 1),
            "no_contribution": ([[[]]], [[]], 3),
        }
        values["hand_made"] = rows = {}
        for name, (vals, idx, n_dest) in cases.items():
            progress.update(part="hand_made", case=name)
            rows[name] = row = {"state": "started"}
            v = torch.tensor(vals, dtype=torch.float64, device=device)   # (B, C, K)
            index = torch.tensor(idx, dtype=torch.int64, device=device).reshape(v.shape[0], v.shape[2])
            ours64 = rb.fixed_order_scatter(v, index, n_dest, out_dtype=torch.float64).to("cpu")
            ours32 = rb.fixed_order_scatter(v, index, n_dest, out_dtype=torch.float32).to("cpu")
            exact = rb.exact_scatter(v, index, n_dest)
            exact64 = torch.tensor([[[float(x) for x in r] for r in ch] for ch in exact], dtype=torch.float64)
            abs_sum = float(v.abs().sum()) if v.numel() else 0.0
            error64 = float((ours64 - exact64).abs().max()) if ours64.numel() else 0.0
            checks = {"float64_error_within_bound": error64 <= max(1, v.shape[-1]) * 2.0 ** -52 * abs_sum,
                      "float32_equals_rounded_exact": bool(torch.equal(ours32, exact64.to(torch.float32))),
                      "unreferenced_exact_zero": True if name != "duplicates_and_unreferenced" else
                      bool(ours64[0, 0, 1] == 0 and ours64[0, 0, 3] == 0 and ours64[0, 0, 4] == 0)}
            row.update(max_abs_error_float64=error64, contributions_abs_sum=abs_sum, checks=checks,
                       accepted=all(checks.values()), state="completed")
        values["prefix_sum_note"] = "the reference uses no prefix sums of values (integer offsets only), so a large " \
                                    "running total of other destinations cannot cancel into a small one"
        failed = sorted(name for name, row in rows.items() if not row["accepted"])
        if failed:
            raise GateNotMet(f"hand-made cases not accepted: {failed}")

    def gpu_ops():
        # GPU unit check of every op class the reference can replace (REF-R5), synthetic inputs.
        values["gpu_ops"] = gpu_rows = {}
        for kind in OPS:
            gpu_rows[kind] = []
            for case in (0, 1):
                progress.update(part="gpu_ops", op=kind, case=case)
                row: dict[str, Any] = {"case": case}
                gpu_rows[kind].append(row)
                op_check(kind, synthetic_args(kind, case, device), U0_GPU_SEED + 100 * OPS.index(kind) + 10 + case,
                         device, row, progress)
        failed = [kind for kind in OPS if not all(r["accepted"] for r in gpu_rows[kind])]
        if failed:
            raise GateNotMet(f"GPU unit checks not accepted: {failed}")

    plan = [("U1", u1), ("hand_made", hand_made), ("gpu_ops", gpu_ops)]
    run_plan(plan, stages, progress)
    states = {name: st["state"] for name, st in stages.items()}
    values["candidate_conditions"] = {name: "met" if state == "completed" else
                                      "not_met" if state == "gate_not_met" else state for name, state in states.items()}
    rows_by_op = values.get("gpu_ops") or {}
    values["unit_verified_ops"] = [kind for kind in OPS if states["gpu_ops"] == "completed" and rows_by_op.get(kind)
                                   and all(r.get("accepted") is True for r in rows_by_op[kind])]
    complete = all(state == "completed" for state in states.values())
    values["candidate_conditions_met"] = complete
    finish(out, values, states, progress)


def u0_gate(run_id: str, schema: str = SCHEMA) -> dict[str, Any]:
    """The U0 line of this run, read back from records.jsonl (REF-R1): it must be the first line, complete, and its
    candidate conditions met. The exit code of U0 is never used for this. `schema` is the schema of the run that
    wrote the line (the determinism check of report 92 writes its own)."""
    path = os.environ.get(RECORDS_ENV)
    if not path:
        return {"met": False, "reason": f"{RECORDS_ENV} is not set"}
    lines, problems = vc.read_lines(Path(path))
    if not lines or not isinstance(lines[0], dict) or lines[0].get("target") != "U0":
        return {"met": False, "reason": "the first line of records.jsonl is not U0", "problems": problems[:5]}
    line = lines[0]
    v = line.get("values") or {}
    checks = {"schema": line.get("schema") == schema, "run_id": line.get("run_id") == run_id,
              "status": line.get("status") == "diagnostic", "valid": line.get("valid") is True,
              "completed": line.get("state") == "completed", "candidate_conditions_met":
              v.get("candidate_conditions_met") is True,
              "every_op_unit_verified": sorted(v.get("unit_verified_ops") or []) == sorted(OPS)}
    return {"met": all(checks.values()), "checks": checks, "line_sha256": line_sha256(line)}


def line_sha256(line: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(line, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


# ---- S1-S9 -------------------------------------------------------------------------------------------------


def capture_calls(model, window):
    """Inputs of the first D_CALLS_PER_OP calls of each op in one forward of the first window (use_checkpoint=False,
    no backward), hashed when captured. Report 77.2-D-R6: the sample is fixed in advance and is not the whole of the
    comparisons. The module-level names patched here are the ones the OpenPoints layers call."""
    import torch

    import s5_19_v2_reference_backward as rb

    group, subsample, upsampling = rb.openpoints_layers()
    captured: dict[str, list] = {k: [] for k in OPS}
    calls = {k: 0 for k in OPS}
    owners = {"grouping": (group, "grouping_operation"), "gather_group": (group, "gather_operation"),
              "gather_subsample": (subsample, "gather_operation"),
              "three_interpolate": (upsampling, "three_interpolate")}
    saved = {kind: getattr(o, n) for kind, (o, n) in owners.items()}

    def recorder(kind, original):
        def wrapped(*args):
            calls[kind] += 1
            if len(captured[kind]) < D_CALLS_PER_OP:
                captured[kind].append(tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args))
            return original(*args)
        return wrapped
    try:
        for kind, (owner, name) in owners.items():
            setattr(owner, name, recorder(kind, saved[kind]))
        with torch.no_grad():
            model.forward_video([window], use_checkpoint=False)
    finally:
        for kind, (owner, name) in owners.items():
            setattr(owner, name, saved[kind])
    return captured, calls


def _tensors(obj) -> list:
    import torch

    if torch.is_tensor(obj):
        return [obj]
    if isinstance(obj, dict):
        return [t for k in sorted(obj) for t in _tensors(obj[k])]
    if isinstance(obj, (list, tuple)):
        return [t for x in obj for t in _tensors(x)]
    return []


def forward_maintained(model, window, reset: Callable[[], None]) -> dict[str, Any]:
    """D-R1 / REF-R6: the model runs the production forward under either install. Distinct from the numerical
    correspondence of the production forward with the float64 forward (op_check). Each forward starts from the
    comparison-start state and the verification seed (train mode: BN statistics, dropout)."""
    import torch

    import s5_19_v2_reference_backward as rb

    before = rb.forward_attributes()
    outputs = {}
    with torch.no_grad():
        reset()
        outputs["none"] = _tensors(model.forward_video([window], use_checkpoint=False))
        for mode in ("reference", "production"):
            reset()
            with rb.install(mode, allowed=OPS if mode == "reference" else None):
                outputs[mode] = _tensors(model.forward_video([window], use_checkpoint=False))
    after = rb.forward_attributes()
    equal = {mode: len(outputs[mode]) == len(outputs["none"]) > 0 and all(
        torch.equal(a, b) for a, b in zip(outputs[mode], outputs["none"])) for mode in ("reference", "production")}
    return {"forward_attributes_unchanged": all(after[op] is before[op] for op in OPS),
            "outputs_equal_to_no_install": equal, "outputs": [tensor_sha256(t) for t in outputs["none"]],
            "met": all(after[op] is before[op] for op in OPS) and all(equal.values())}


def channel_distances(a, b) -> list:
    """S7: relative L2 per SA3 channel (b against a), so a channel-local error is not diluted (report 77.2-D-R5)."""
    x, y = a["sa3"].double(), b["sa3"].double()
    num = (x - y).pow(2).sum(dim=(0, 2)).sqrt()
    den = x.pow(2).sum(dim=(0, 2)).sqrt()
    return [diag.relative(float(n), float(d))["value"] for n, d in zip(num.tolist(), den.tolist())]


def all_distances(rs, qs, names, family) -> dict[str, Any]:
    """Within R, within Q and R x Q, for the whole family, every group, every parameter (S7: every channel)."""
    units = dm.units_of(names, family)
    out = {"units": dm.unit_stats(rs, qs, units)}
    if family != "sa3":
        params = {n: [n] for n in names if rs[0].get(n) is not None}
        out["parameters"] = dm.unit_stats(rs, qs, params)
    else:
        out["channels"] = {"within_R": [channel_distances(rs[i], rs[j]) for i in range(len(rs))
                                        for j in range(i + 1, len(rs))],
                           "within_Q": [channel_distances(qs[i], qs[j]) for i in range(len(qs))
                                        for j in range(i + 1, len(qs))],
                           "R_x_Q": [channel_distances(r, q) for r in rs for q in qs]}
    return out


def defined(values: list) -> bool:
    return bool(values) and all(v is not None and math.isfinite(v) for v in values)


def exact_zero(values: list) -> bool:
    return defined(values) and all(v == 0 for v in values)


def repeats_exact(stats: dict[str, Any]) -> bool:
    """Within R and within Q exactly zero, every unit, nothing structural or undefined."""
    return all(not st["structural"] and exact_zero(st["w"]) and exact_zero(st["q"]) for st in stats.values())


def control_exact(st: dict[str, Any]) -> bool:
    """Normal control of the exact rule for one unit: no perturbation -> R x Q (and the repeats) exactly zero."""
    return not st["structural"] and exact_zero(st["w"]) and exact_zero(st["q"]) and exact_zero(st["c"])


def detected_exact(st: dict[str, Any], control: bool) -> dict[str, Any]:
    """Detection only with the normal control held and every perturbed R x Q difference defined (REF-R2)."""
    c_defined = not st["structural"] and defined(st["c"])
    return {"control_holds": control, "differences_defined": c_defined,
            "detected": control and c_defined and any(v > 0 for v in st["c"]),
            "detected_every_comparison": control and c_defined and all(v > 0 for v in st["c"])}


def s7_control(baseline: dict[str, Any]) -> dict[str, Any]:
    """S7 normal control (REF-R3), the same for the whole and the channel views: the reference repeats exactly
    equal, and R x Q (all branches against the float32 branch sum) defined and <= S7_CHANNEL_CANDIDATE -- the
    rounding of the branch sum allowed; the injected errors are >= 2e-4 of their scope."""
    whole = baseline["units"]["whole"]
    channels = baseline["channels"]
    flat = lambda rows: [v for row in rows for v in row]  # noqa: E731
    checks = {"whole_repeats_exact": exact_zero(whole["w"]) and exact_zero(whole["q"]),
              "channel_repeats_exact": exact_zero(flat(channels["within_R"]))
              and exact_zero(flat(channels["within_Q"])),
              "whole_R_x_Q_within_candidate": defined(whole["c"]) and max(whole["c"]) <= S7_CHANNEL_CANDIDATE,
              "channels_R_x_Q_within_candidate": defined(flat(channels["R_x_Q"])) and max(
                  flat(channels["R_x_Q"])) <= S7_CHANNEL_CANDIDATE}
    return {"checks": checks, "holds": all(checks.values()), "candidate": S7_CHANNEL_CANDIDATE,
            "whole_R_x_Q_max": max(whole["c"]) if defined(whole["c"]) else None,
            "channels_R_x_Q_max": max(flat(channels["R_x_Q"])) if defined(flat(channels["R_x_Q"])) else None}


def w2_unit(ref_list, prod_list, members) -> dict[str, Any]:
    """One unit of w2() (report 110.3: the S3 probe stores W2 unit by unit); the same formula as before."""
    across = [dm.distance(ref_list[0], p, members)["value"] for p in prod_list]
    within = [dm.distance(prod_list[i], prod_list[j], members)["value"] for i in range(len(prod_list))
              for j in range(i + 1, len(prod_list))]
    if not (defined(across) and defined(within)):
        return {"state": "undefined", "across": across, "within": within}
    limit = W2_FACTOR * max(within)
    met = max(across) == 0 if max(within) == 0 else max(across) <= limit
    return {"state": "met" if met else "not_met_needs_investigation", "across_max": max(across),
            "within_max": max(within), "limit": limit}


def w2(ref_list, prod_list, names, family) -> dict[str, Any]:
    """Report 77.2-D-R4: max over production repeats of d(reference, production_i), referenced to the reference norm,
    against W2_FACTOR x the largest within-production difference (pairs referenced to the first); when production has
    no spread, the reference must equal it exactly. Not a proof of equivalence; a gate for T3 / T4 (REF-R1)."""
    return {unit: w2_unit(ref_list, prod_list, members) for unit, members in dm.units_of(names, family).items()}


def setting_run(setting: str, out: dict[str, Any], gate: dict[str, Any], *, through: str | None = None,
                extra_stages: tuple = ()) -> None:
    """`through` ends the plan after that stage (report 92.2: the determinism check runs setup, U2_U3 and W only);
    the stages after it are listed in values["not_planned"] (not in `stages`), never as run or passed.
    `extra_stages` ((name, fn), ...) run after it, under the same gates and stop rules, with
    fn(holder, values, progress, device); holder has the setting's ctx, window and verified ops (report 101.2:
    stage B)."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    import s5_19_v2_reference_backward as rb

    spec = dm.SETTINGS[setting]
    stages: dict[str, Any] = {}
    values: dict[str, Any] = {"setting": setting, "spec": dict(spec), "stages": stages, "u0_gate": gate,
                              "candidates": {"U2_rel": U2_REL_CANDIDATE, "U3_rel": U3_REL_CANDIDATE,
                                             "forward_rel": FORWARD_REL_CANDIDATE, "W2_factor": W2_FACTOR,
                                             "S7_control": S7_CHANNEL_CANDIDATE},
                              "note": "record only: candidate conditions are reported met / not met"}
    out.update(values=values, valid=False, state="partial")
    plan_names = ["setup", "U2_U3", "W", "T3"] + (["T4"] if spec["t4"] else [])
    if through is not None:
        if through not in plan_names:
            raise ValueError(f"through {through!r} is not a stage of {setting}")
        plan_names = plan_names[:plan_names.index(through) + 1]
    plan_names = plan_names + [name for name, _fn in extra_stages]
    if not gate["met"]:
        for name in plan_names:
            stages[name] = {"state": "not_run", "reason": "the U0 gate of this run is not met"}
        out["state"] = "not_run_u0_gate"
        return
    device = gx.require_cuda()
    progress: dict[str, Any] = {}
    values["progress"] = progress
    holder: dict[str, Any] = {}

    def setup():
        fx.reset_content()
        fx.seed_verification_rng()
        videos: list[dict[str, Any]] = []
        original = gx.gpu_video

        def recording(sizes, seed, dev):           # the windows dm.build_setting really uses
            windows = original(sizes, seed, dev)
            videos.append({"sizes": list(sizes), "seed": seed, "windows": windows})
            return windows
        gx.gpu_video = recording
        try:
            ctx = dm.build_setting(setting, device)
        finally:
            gx.gpu_video = original
        values["v2_identity"] = diag.v2_identity(spec["v2_case"], fx.content_record())
        if not values["v2_identity"]["valid"]:
            values["fixture_content"] = fx.content_record()
            raise GateNotMet("identity with the V2 run not reproduced")
        if spec["kind"] == "sa3":
            ctx["snap"] = gx.snapshot(ctx["model"])
            source, window = "diag._setup_grad3 first_window", ctx["first_window"]
        elif spec["kind"] == "vid1":
            matching = [v for v in videos if v["seed"] == gx.S_INPUT + VIDEO_A_SEED_OFFSET]
            if len(matching) != 1:
                raise RuntimeError("video A of the S8 / S9 setting not found among the built videos")
            source, window = "video A (measured loss), window 1", matching[0]["windows"][0]
        else:
            source, window = "the setting's video, window 1", ctx["video"][0]
        values["videos_built"] = [{"sizes": v["sizes"], "seed": v["seed"]} for v in videos]
        values["capture_window"] = {"source": source, "sha256": window_sha256(window)}
        holder.update(ctx=ctx, window=window)

    def u2_u3():
        ctx, window = holder["ctx"], holder["window"]
        record: dict[str, Any] = {"rule": f"first {D_CALLS_PER_OP} calls per op in one forward of the capture window",
                                  "ops": {}}
        values["U2_U3"] = record

        def reset():
            gx.restore(ctx["model"], ctx["snap"])
            fx.seed_verification_rng()
        progress.update(stage="U2_U3", part="forward_maintained")
        record["forward_maintained"] = forward_maintained(ctx["model"], window, reset)
        progress.update(part="capture")
        reset()
        captured, calls = capture_calls(ctx["model"], window)
        reset()                                    # W starts from the comparison-start state as in the design run
        record.update(calls_in_one_forward=calls, captured={k: len(v) for k, v in captured.items()})
        for kind in OPS:
            record["ops"][kind] = rows = []
            for index, args in enumerate(captured[kind]):
                progress.update(op=kind, call=index)
                row: dict[str, Any] = {"call": index}
                rows.append(row)                       # registered before it runs (REF-R4)
                op_check(kind, args, UPSTREAM_SEED + 100 * OPS.index(kind) + index, device, row, progress)
        verified = [kind for kind in OPS if record["ops"][kind] and all(r["accepted"] for r in record["ops"][kind])]
        rejected = [kind for kind in OPS if record["ops"][kind] and kind not in verified]
        record.update(verified_ops=verified, not_accepted_ops=rejected,
                      not_observed_ops=[kind for kind in OPS if not record["ops"][kind]])
        holder["verified"] = frozenset(verified)
        if not record["forward_maintained"]["met"]:
            raise GateNotMet("the model forward is not the production forward under the install")
        if rejected:
            raise GateNotMet(f"op checks not accepted: {rejected}")
        if not verified:
            raise GateNotMet("no op call was captured")

    def w_stage():
        ctx, family = holder["ctx"], spec["family"]
        record: dict[str, Any] = {"modes": {}}
        values["W"] = record
        for mode in ("reference", "production"):
            progress.update(stage="W", mode=mode)
            before = rb.calls_snapshot()
            record["modes"][mode] = entry = {"op_calls_before": before}
            with rb.install(mode, allowed=holder["verified"] if mode == "reference" else None):
                rs, qs = dm.run_trial(ctx, "Q", progress)
            holder[mode] = (rs, qs)
            names = dm.family_names(rs[0], family)
            holder["names"] = names
            entry.update(op_calls_after=rb.calls_snapshot(), distances=all_distances(rs, qs, names, family))
        # Which ops ran with which backward, and which unit check covers each (REF-R5).
        delta = {mode: {op: {m: record["modes"][mode]["op_calls_after"].get(op, {}).get(m, 0)
                             - record["modes"][mode]["op_calls_before"].get(op, {}).get(m, 0)
                             for m in ("reference", "production", "refused_unverified")} for op in OPS}
                 for mode in ("reference", "production")}
        record["op_call_delta"] = delta
        values["op_coverage"] = {op: {
            "reference_backward_calls": delta["reference"][op]["reference"],
            "production_backward_calls": delta["production"][op]["production"],
            "covered_by": (["U0 gpu_ops (synthetic)", f"U2_U3 {len(values['U2_U3']['ops'][op])} captured calls"]
                           if op in holder["verified"] else []),
            "swapped": op in holder["verified"]} for op in OPS}
        mixing = any(delta["reference"][op]["production"] or delta["production"][op]["reference"] for op in OPS)
        unswapped = [op for op in OPS if delta["production"][op]["production"] and op not in holder["verified"]]
        (r_ref, q_ref), (r_prod, q_prod) = holder["reference"], holder["production"]
        stats = record["modes"]["reference"]["distances"]
        if family != "sa3":
            w1 = repeats_exact(stats["units"]) and repeats_exact(stats["parameters"])
        else:
            flat = [v for key in ("within_R", "within_Q") for row in stats["channels"][key] for v in row]
            w1 = repeats_exact(stats["units"]) and exact_zero(flat)
        values["W1_reference_repeats_exactly_equal"] = w1
        values["W2"] = {"R": w2(r_ref, r_prod, holder["names"], family),
                        "Q": w2(q_ref, q_prod, holder["names"], family)}
        w2_met = all(row["state"] == "met" for path in values["W2"].values() for row in path.values())
        values["W2_met"] = w2_met
        if mixing:
            raise GateNotMet("a backward of the other mode ran inside an install")
        if unswapped:
            raise GateNotMet(f"ops used by the model but not unit-checked in this setting: {unswapped}")
        if not w1:
            raise GateNotMet("W1: reference repeats are not exactly equal (cause recorded as unresolved)")
        if not w2_met:
            raise GateNotMet("W2: the reference is not inside the production spread (cause recorded as unresolved)")

    def t3():
        family, names = spec["family"], holder["names"]
        r_ref, q_ref = holder["reference"]
        values["T3"] = results = {}
        units = dm.units_of(names, family)
        dm.perturbation_results(setting, r_ref, q_ref, r_ref[0], names, family, units,
                                dm.deterministic_units(setting), results)
        whole_scope = {"kind": "whole", "members": [n for n in names if r_ref[0].get(n) is not None]}
        for name, size, k, j in D_EXTRA_T3:
            key = f"{name}_{size:g}"
            results["in_progress"] = key
            results[key] = extra = {"state": "started", "size": size, "added_by": "reference check (report 76.4)"}
            perturbed, effective = [], []
            for r, q in enumerate(q_ref):
                error, target_norm = dm.make_error(r_ref[0], names, whole_scope, size, dm.seed_for(setting, k, j, 0),
                                                   family)
                q_new, eff = dm.apply_error(q, error)
                dm.check_finite(q_new, f"T3 {key} Q{r + 1}")
                perturbed.append(q_new)
                effective.append(eff / target_norm if target_norm > 0 else None)
            valid = all(e is not None and dm.EFFECTIVE_RANGE[0] * size <= e <= dm.EFFECTIVE_RANGE[1] * size
                        for e in effective)
            extra.update(state="valid" if valid else "invalid_effective_size", effective_relative=effective)
            if valid:
                extra["stats"] = dm.unit_stats(r_ref, perturbed, units)
        results["in_progress"] = None
        baseline = values["W"]["modes"]["reference"]["distances"]
        values["T3_detection"] = view = {}
        targets = results["targets"]
        if family == "sa3":
            control = s7_control(baseline)
            view["normal_control"] = control
        else:
            view["normal_control"] = {"unit": "whole", "holds": control_exact(baseline["units"]["whole"])}
        for key, entry in results.items():
            if key in ("targets", "in_progress") or not isinstance(entry, dict):
                continue
            row: dict[str, Any] = {"perturbation_state": entry.get("state")}
            view[key] = row
            if entry.get("state") != "valid":
                row.update(detected=False, reason="no valid perturbation (state recorded)")
                continue
            if family == "sa3":
                if key.startswith("local_systematic"):
                    continue                      # the channel view below
                st = entry["stats"]["whole"]
                c_defined = not st["structural"] and defined(st["c"])
                row.update(unit="whole", control_holds=control["holds"], differences_defined=c_defined,
                           perturbed_max=max(st["c"]) if c_defined else None,
                           detected=control["holds"] and c_defined and any(v > S7_CHANNEL_CANDIDATE for v in st["c"]))
                continue
            if key.startswith("global"):
                unit, st_base, st_now = "whole", baseline["units"]["whole"], entry["stats"]["whole"]
            elif key.startswith("local"):
                unit = targets["local"]["group"]
                st_base, st_now = baseline["units"][unit], entry["stats"][unit]
            else:
                unit = entry["target_parameter"]["name"]
                st_base, st_now = entry["target_parameter"]["unperturbed"], entry["target_parameter"]["stats"]
            row.update(unit=unit, **detected_exact(st_now, control_exact(st_base)))
            row["units_detected"] = sorted(u for u, st in entry["stats"].items()
                                           if detected_exact(st, control_exact(baseline["units"][u]))["detected"])
        if family == "sa3":
            s7_channel_view(view, results, control, r_ref, q_ref, names)

    def s7_channel_view(view, results, control, r_ref, q_ref, names):
        """The channel-local perturbations judged on their channel; the recomputed perturbation must reproduce the
        effective sizes dm recorded and leave the other channels unchanged (REF-R3)."""
        target = results["targets"]["local"]
        for j, size in enumerate(dm.PERTURBATIONS[3][1], start=1):
            key = f"local_systematic_{size:g}"
            row = view.get(key)
            if row is None or results[key].get("state") != "valid":
                continue
            progress.update(stage="T3", channel_view=key)
            scope = {"kind": "channel", "channel": target["channel"], "norm": target["norm"]}
            perturbed, effective = [], []
            for q in q_ref:
                error, target_norm = dm.make_error(r_ref[0], names, scope, size, dm.seed_for(setting, 3, j, 0), "sa3")
                q_new, eff = dm.apply_error(q, error)
                dm.check_finite(q_new, f"T3 {key} channel view")
                perturbed.append(q_new)
                effective.append(eff / target_norm if target_norm > 0 else None)
            reproduced = effective == results[key]["effective_relative"]
            others = [c for c in range(q_ref[0]["sa3"].shape[1]) if c != target["channel"]]
            untouched = all(torch_equal(p["sa3"][:, others], q["sa3"][:, others]) for p, q in zip(perturbed, q_ref))
            now = [channel_distances(r, q)[target["channel"]] for r in r_ref for q in perturbed]
            valid = reproduced and untouched and all(
                e is not None and dm.EFFECTIVE_RANGE[0] * size <= e <= dm.EFFECTIVE_RANGE[1] * size for e in effective)
            row.update(unit=f"channel {target['channel']}", effective_relative=effective,
                       effective_reproduces_dm=reproduced, other_channels_unchanged=untouched,
                       channel_perturbation_valid=valid, control_holds=control["holds"],
                       differences_defined=defined(now),
                       perturbed_target_channel_max=max(now) if defined(now) else None,
                       detected=valid and control["holds"] and defined(now) and any(v > S7_CHANNEL_CANDIDATE
                                                                                    for v in now))

    def t4():
        ctx, family, names = holder["ctx"], spec["family"], holder["names"]
        baseline = values["W"]["modes"]["reference"]["distances"]["units"]
        values["T4"] = []
        for eps in dm.T4_EPS:
            progress.update(stage="T4", eps=eps)
            entry: dict[str, Any] = {"eps": eps, "state": "started"}
            values["T4"].append(entry)
            with rb.install("reference", allowed=holder["verified"]):
                dm.recompute_shift_trial(setting, ctx, eps, device, family, dm.units_of(names, family),
                                         dm.deterministic_units(setting), names, entry)
            if entry["state"] != "completed":
                raise GateNotMet(f"T4 eps {eps:g}: {entry['state']}")
            windows = len(ctx["video"])
            logs = entry["injection_logs"]
            injection = len(logs) == dm.ORDER.count("Q") and all(len(log) == windows and all(
                w["calls"] == 2 and w["first_unchanged"] and w["injections"] == 1 and len(w["effective"]) == 1
                and dm.EFFECTIVE_RANGE[0] * eps <= w["effective"][0] <= dm.EFFECTIVE_RANGE[1] * eps for w in log)
                for log in logs)
            realised = [r.get("value") for r in entry["realized_gradient_error"]]
            realised_nonzero = defined(realised) and all(v > 0 for v in realised)
            control = control_exact(baseline["whole"]) and exact_zero(entry["stats"]["whole"]["w"])
            st = entry["stats"]["whole"]
            c_defined = not st["structural"] and defined(st["c"])
            entry["detection"] = {
                "injection_verified": injection, "realised_change_nonzero": realised_nonzero,
                "control_holds": control, "differences_defined": c_defined,
                "detected": injection and realised_nonzero and control and c_defined and any(v > 0 for v in st["c"]),
                "counted": injection and realised_nonzero and control and c_defined,
                "note": "not counted (neither detected nor missed) unless injection, realised change, control and "
                        "defined differences all hold"}

    plan: list[tuple[str, Callable[[], Any]]] = [("setup", setup), ("U2_U3", u2_u3), ("W", w_stage), ("T3", t3)]
    if spec["t4"]:
        plan.append(("T4", t4))
    if through is not None:
        values.update(through=through, not_planned=[name for name, _fn in plan if name not in plan_names])
        plan = [item for item in plan if item[0] in plan_names]
    for name, fn in extra_stages:
        plan.append((name, lambda fn=fn: fn(holder, values, progress, device)))
    run_plan(plan, stages, progress)
    values["op_calls_total"] = rb.calls_snapshot()
    values.setdefault("fixture_content", fx.content_record())
    if "ctx" in holder:
        sync_progress = dict(progress)
        run_stage(stages, "final_sync", lambda: torch.cuda.synchronize(device))
        progress.clear()
        progress.update(sync_progress)            # the stop position, not the sync
    values["discrimination"] = discrimination(setting, values, stages)
    states = {name: st["state"] for name, st in stages.items()}
    finish(out, values, states, progress)
    values["candidate_conditions_met"] = values["measurement"]["all_gates_met"] and values["discrimination"]["met"]


def classify_t3(row: dict[str, Any] | None) -> dict[str, Any]:
    """detected / missed only when the perturbation is valid, the normal control holds and the differences are
    defined; anything else is not_evaluated (or not_applicable), never a detection or a miss (REF-R1a)."""
    if row is None:
        return {"status": "not_evaluated", "reason": "no record"}
    state = row.get("perturbation_state")
    if state == "not_applicable":
        return {"status": "not_applicable"}
    if state != "valid":
        return {"status": "not_evaluated", "reason": f"perturbation {state}"}
    if row.get("channel_perturbation_valid") is False or ("unit" not in row):
        return {"status": "not_evaluated", "reason": "channel perturbation not valid or not judged"}
    if row.get("control_holds") is not True:
        return {"status": "not_evaluated", "reason": "normal control not held"}
    if row.get("differences_defined") is not True:
        return {"status": "not_evaluated", "reason": "differences not defined"}
    return {"status": "detected" if row.get("detected") is True else "missed"}


def classify_t4(entry: dict[str, Any] | None) -> dict[str, Any]:
    """No realised gradient change: neither detected nor missed, and the condition is not evaluated."""
    if entry is None or entry.get("state") != "completed" or "detection" not in entry:
        return {"status": "not_evaluated", "reason": f"T4 {None if entry is None else entry.get('state')}"}
    d = entry["detection"]
    for key, reason in (("injection_verified", "injection not verified"),
                        ("realised_change_nonzero", "no realised gradient change (not counted)"),
                        ("control_holds", "normal control not held"),
                        ("differences_defined", "differences not defined")):
        if d.get(key) is not True:
            return {"status": "not_evaluated", "reason": reason}
    return {"status": "detected" if d.get("detected") is True else "missed"}


def discrimination(setting: str, values: dict[str, Any], stages: dict[str, Any]) -> dict[str, Any]:
    """Discrimination apart from stage completion (REF-R1a), over the D plan negatives (REF-R1c): every required one
    that applies must be detected; a miss makes it not met, an unevaluated one not evaluated. Not applicable (S7
    parameter) is listed apart and never counted as a detection; an applicable one that comes back not applicable is
    not evaluated. The reference perturbations are kept as record only."""
    spec = dm.SETTINGS[setting]
    view = values.get("T3_detection") or {}
    t3_state = stages.get("T3", {}).get("state")
    not_applicable_keys = D_NOT_APPLICABLE.get(setting, ())
    required: dict[str, Any] = {}
    not_applicable: dict[str, Any] = {}
    for key in D_REQUIRED_T3:
        if key in not_applicable_keys:
            not_applicable[f"T3:{key}"] = {"status": "not_applicable", "reason": "S7 has only the SA3 tensor"}
            continue
        if t3_state != "completed":
            required[f"T3:{key}"] = {"status": "not_evaluated", "reason": f"T3 {t3_state}"}
            continue
        row = classify_t3(view.get(key))
        if row["status"] == "not_applicable":
            row = {"status": "not_evaluated", "reason": "applicable perturbation recorded as not applicable"}
        required[f"T3:{key}"] = row
    if spec["t4"]:
        entries = {e.get("eps"): e for e in values.get("T4") or []}
        for eps in dm.T4_EPS:
            required[f"T4:eps_{eps:g}"] = classify_t4(entries.get(eps))
    record_only = {key: classify_t3(view.get(key)) for key in D_REFERENCE_T3} if t3_state == "completed" else {}
    unclassified = sorted(key for key in view if key != "normal_control"
                          and key not in D_REQUIRED_T3 and key not in D_REFERENCE_T3)
    missed = sorted(k for k, r in required.items() if r["status"] == "missed")
    not_evaluated = sorted(k for k, r in required.items() if r["status"] not in ("detected", "missed"))
    met = bool(required) and not missed and not not_evaluated and not unclassified
    return {"normal_control": (view.get("normal_control") or {}).get("holds") if t3_state == "completed" else None,
            "required": required, "not_applicable": not_applicable, "record_only": record_only,
            "unclassified": unclassified, "missed": missed, "not_evaluated": not_evaluated,
            "state": "not_met" if missed else ("not_evaluated" if not_evaluated or unclassified else "met"),
            "met": met}

def torch_equal(a, b) -> bool:
    import torch

    return bool(torch.equal(a, b))


# ---- process modes -----------------------------------------------------------------------------------------


def mode_run(target: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    if target not in TARGETS:
        raise SystemExit(f"{target} is not a reference-check target")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": target, "status": "diagnostic",
                            "reasons": [], "valid": False, "state": "exception", "values": {}}
    try:
        line["source_sha256"], line["runtime"] = sources(), diag._runtime()
        if target == "U0":
            u0(line)
        else:
            setting_run(target, line, u0_gate(run_id))   # read before this process writes its own line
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
    """Collection and validity, the gates and which candidate conditions were met; no pass / fail exists here."""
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
    if lines and not (isinstance(lines[0], dict) and lines[0].get("target") == "U0"):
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
    # The U0 gate each setting used must be the one its U0 line gives (REF-R1).
    u0_line = good.get("U0")
    u0_met = bool(u0_line) and u0_line.get("valid") is True and u0_line.get("state") == "completed" and (
        (u0_line.get("values") or {}).get("candidate_conditions_met") is True) and sorted(
        (u0_line.get("values") or {}).get("unit_verified_ops") or []) == sorted(OPS)
    for target, line in good.items():
        if target == "U0" or line.get("state") in ("exception", "not_standard_json"):
            continue
        gate = (line.get("values") or {}).get("u0_gate") or {}
        if gate.get("met") is not u0_met or (u0_met and gate.get("line_sha256") != line_sha256(u0_line)):
            problems.append(f"{target}:u0_gate_inconsistent")
        if (line.get("state") == "not_run_u0_gate") == u0_met:
            problems.append(f"{target}:u0_gate_state")
    collected = not problems and sorted(good) == sorted(TARGETS)
    overview = {}
    for target, line in good.items():
        v = line.get("values") or {}
        if target == "U0":
            overview[target] = {"state": line.get("state"), "candidate_conditions": v.get("candidate_conditions"),
                                "candidate_conditions_met": v.get("candidate_conditions_met")}
            continue
        u = v.get("U2_U3") or {}
        overview[target] = {
            "state": line.get("state"), "stages": {n: s.get("state") for n, s in (v.get("stages") or {}).items()},
            "stopped_at": (v.get("measurement") or {}).get("stopped_at"),
            "all_gates_met": (v.get("measurement") or {}).get("all_gates_met"),
            "discrimination": {k: (v.get("discrimination") or {}).get(k) for k in ("state", "missed", "not_evaluated",
                                                                                     "normal_control")},
            "candidate_conditions_met": v.get("candidate_conditions_met"),
            "forward_maintained": (u.get("forward_maintained") or {}).get("met"),
            "verified_ops": u.get("verified_ops"), "not_accepted_ops": u.get("not_accepted_ops"),
            "op_coverage": v.get("op_coverage"),
            "W1": v.get("W1_reference_repeats_exactly_equal"), "W2_met": v.get("W2_met"),
            "W2_not_met_units": sorted(f"{path}:{unit}" for path, units in (v.get("W2") or {}).items()
                                       for unit, row in units.items() if row.get("state") != "met"),
            "T3_detection": {k: {x: r.get(x) for x in ("unit", "control_holds", "differences_defined", "detected")}
                             for k, r in (v.get("T3_detection") or {}).items() if k != "normal_control"},
            "T3_S7_normal_control": (v.get("T3_detection") or {}).get("normal_control"),
            "T4": [{"eps": e.get("eps"), "state": e.get("state"), **(e.get("detection") or {})}
                   for e in v.get("T4") or []]}
    out = {"schema": SCHEMA + "_summary", "run_id": run_id, "targets": len(TARGETS), "received": len(lines),
           "missing": [t for t in TARGETS if t not in good], "states": {t: l.get("state") for t, l in good.items()},
           "all_targets_collected": collected, "u0_gate_met": u0_met,
           "all_measurements_complete": collected and all(l.get("valid") is True for l in good.values()),
           "all_settings_gates_met": collected and all(
               ((l.get("values") or {}).get("measurement") or {}).get("all_gates_met") is True
               for t, l in good.items() if t != "U0"),
           "all_discrimination_met": collected and all(
               ((l.get("values") or {}).get("discrimination") or {}).get("met") is True
               for t, l in good.items() if t != "U0"),
           "settings_with_missed": sorted(t for t, l in good.items() if t != "U0" and (
               (l.get("values") or {}).get("discrimination") or {}).get("missed")),
           "settings_with_not_evaluated": sorted(t for t, l in good.items() if t != "U0" and (
               ((l.get("values") or {}).get("discrimination") or {}).get("not_evaluated")
               or not (l.get("values") or {}).get("discrimination"))),
           "all_candidate_conditions_met": collected and u0_met and all(
               (l.get("values") or {}).get("candidate_conditions_met") is True
               for t, l in good.items() if t != "U0"),
           "overview": overview, "problems": problems[:50],
           "meaning": "record only; candidate conditions met / not met are design material, not V2 results; "
                      "collected, complete and conditions met are reported apart"}
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0 if collected else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 checks of the reference backward (record only)")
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
