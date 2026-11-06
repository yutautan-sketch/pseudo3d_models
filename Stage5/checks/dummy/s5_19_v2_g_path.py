"""S5-19 S19-4e-3: the G targets of V2 and their records (matrix 7.1a; integration spec A2-A6, B6, B7).

Two parts, in one direction: the measurement of a target (`run_target`: U0-R, U0-P, FIX:V-SR-2:<preset>, R:<case>,
P:<case>; GPU; one process each, one line each) and the pure evaluation of the saved lines (`evaluate_g_records`,
`case_outcome`, `recheck_summary`; no torch and no GPU). The verification-ID process and the summary use the same
evaluation and never trust an intermediate summary. `g_evidence.ok` means the RECORDS are consistent, nothing else: a
gate that was not met, a stop or an error that was recorded consistently keeps its state in the case (spec B6.0).

The measurement was ported from the record-only script check_dummy_s5_19_v2_discrimination.py and the diagnostic
scripts it used, with the conditions of spec A2.6; this module imports neither them nor any earlier run. It imports
the case modules nowhere; they import it (spec B7).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import s5_19_verify_common as vc

SCHEMA = "s5_19_g_target_v1"
RUN_ID_ENV = "S5_19_VERIFY_RUN_ID"
WORK_ENV = "S5_19_VERIFY_WORK"
RECORDS_ENV = "S5_19_G_RECORDS"
INVOCATIONS_ENV = "S5_19_G_INVOCATIONS"

# The fixed measurement (spec A2.1, A2.6, A3.2).
ORDER = ("R", "Q", "R", "Q", "R", "Q", "R", "R")
OPS = ("grouping", "gather_group", "gather_subsample", "three_interpolate")   # = s5_19_v2_reference_backward.OPS
D_CALLS_PER_OP, D_PROD_REPEATS = 4, 5
UPSTREAM_SEED, U0_GPU_SEED = 20261028, 20261029
U1_SEEDS = (1, 2, 3)
U2_REL_CANDIDATE, U3_REL_CANDIDATE = 1e-6, 1e-5
FORWARD_REL_CANDIDATE = 1e-6
POSITION1_CONTEXT = ("context_tokenizer", "context_block", "context_fusion")
D1_CONFIG = {"cudnn_deterministic": True, "cudnn_benchmark": False, "deterministic_algorithms": False,
             "CUBLAS_WORKSPACE_CONFIG": None}
DEFAULT_CONFIG = {"cudnn_deterministic": False, "cudnn_benchmark": False, "deterministic_algorithms": False,
                  "CUBLAS_WORKSPACE_CONFIG": None}
T3_SIZES = (1e-3, 1e-2)
T4_EPS_R, T4_EPS_P = (1e-5, 1e-4, 1e-3), (1e-3,)
N12_SIZES_R = (1e-5, 1e-4, 1e-3)
N12_SIZES_P = (vc.N12_SIZE_GP_RECORD, vc.N12_SIZE_GP_REQUIRED)    # j = 1, 2 of the seed, and the order they run in
GP_SYSTEMATIC = 1e-2
N1G_SIZE = 1e-3
SEED_BASE = 20261103
SR2_SEED = 42
SR2_BATCH = ((6000, 5000), 15)

TYPES = ("V-GRAD-4", "V-GRAD-2", "V-GRAD-3", "V-VID-1", "V-ADP-3", "V-SR-2")
CONDITIONS = tuple(f"{t}:{p}" for t in TYPES for p in vc.V2_CASES[t])
KIND = {"V-GRAD-4": "parameters", "V-GRAD-2": "parameters", "V-ADP-3": "parameters", "V-GRAD-3": "sa3",
        "V-VID-1": "vid1", "V-SR-2": "sr2"}
OFFSET = {"V-GRAD-4": 1, "V-ADP-3": 1, "V-GRAD-2": 2}
SUBSET = {"V-GRAD-2": "s519_context."}
FAMILY = {"V-GRAD-4": "all", "V-GRAD-2": "context", "V-GRAD-3": "sa3", "V-VID-1": "all", "V-ADP-3": "all",
          "V-SR-2": "all"}
FIX_TARGETS = tuple(f"FIX:V-SR-2:{p}" for p in vc.V2_CASES["V-SR-2"])
TARGETS = ("U0-R", "U0-P") + FIX_TARGETS + tuple(x for c in CONDITIONS for x in (f"R:{c}", f"P:{c}"))
# What the stage `retained` must hold when it completed (spec A3.4); it reads only the saved normal trial.
RETAINED_KEYS = {("R", "V-GRAD-2"): ("all_parameters",), ("P", "V-GRAD-2"): ("update_classes", "all_parameters"),
                 ("P", "V-GRAD-3"): ("manual_staging_equals_forward_video", "branch_norms")}
STRUCTURAL_RETAINED = frozenset({"grad_keys", "none_vs_tensor", "grad_dtype", "grad_shape"})
ACTIVE: dict[str, Any] = {"sources": None}     # the V2 source record of this process, given by the runner


class GateNotMet(RuntimeError):
    """A prerequisite of the next stage is not met: an inconclusive stop, recorded as such."""


def plan_of(target: str) -> tuple[str, ...]:
    """The stages of a target in order; FIX has none (it completes or it raises)."""
    if target in ("U0-R", "U0-P"):
        return ("U1", "hand_made", "gpu_ops")
    if target.startswith("R:"):
        return ("setup", "U2_U3", "normal", "negatives", "retained")
    if target.startswith("P:"):
        return ("setup", "U2_U3", "normal", "h1", "negatives", "retained")
    return ()


def config_wanted(target: str) -> dict[str, Any]:
    return D1_CONFIG if target == "U0-R" or target.startswith("R:") else DEFAULT_CONFIG


class MappingFailed(RuntimeError):
    stage_state = "mapping_failed"


class BudgetExceeded(RuntimeError):
    stage_state = "budget_exceeded"


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def safe_name(cid: str) -> str:
    return cid.replace(":", "_")


def negative_id(negative: str, size: float | None = None) -> str:
    return negative if size is None else f"{negative}:{size:g}"


def work_root() -> Path:
    base = os.environ.get(WORK_ENV)
    if not base:
        raise RuntimeError(f"{WORK_ENV} is not set")
    root = Path(base) / "g_path"
    root.mkdir(parents=True, exist_ok=True)
    return root


def expected_passes(target: str) -> int:
    """Logical passes per process (spec A6.1): 8 for the normal trial plus the negatives."""
    if not target.startswith(("R:", "P:")):
        return 0
    side, cid = target.split(":", 1)
    vid, preset = cid.split(":")
    extra = {"V-GRAD-4": (12, 4), "V-GRAD-2": (24 + (8 if preset.startswith("C2") else 0), 4 * 2 * len(N12_SIZES_P)),
             "V-ADP-3": (1, 1), "V-SR-2": (3, 3)}.get(vid, (0, 0))
    return 8 + (extra[0] if side == "R" else extra[1])


def expected_negatives(target: str) -> dict[str, dict[str, bool]]:
    """The negatives each R / P process must record (spec A3.2), by id. `not_applicable`
    is True where that negative may only be recorded as not applicable (V-GRAD-3 parameter type, N3 on C1);
    `record_only` where it is measured but does not count (the G-P N1 / N2 of V-GRAD-2 at 1e-3)."""
    if not target.startswith(("R:", "P:")):
        return {}
    side, cid = target.split(":", 1)
    vid, preset = cid.split(":")
    out: dict[str, dict[str, bool]] = {}

    def add(negative, size=None, not_applicable=False, record_only=False):
        out[negative_id(negative, size)] = {"not_applicable": not_applicable, "record_only": record_only}
    if side == "R":
        for name in ("global_systematic", "local_systematic", "parameter_systematic"):
            for size in T3_SIZES:
                add(f"T3:{name}", size, not_applicable=vid == "V-GRAD-3" and name == "parameter_systematic")
        if vid == "V-GRAD-4":
            for eps in T4_EPS_R:
                add("T4", eps)
        if vid == "V-GRAD-2":
            for which in ("N1", "N2"):
                for size in N12_SIZES_R:
                    add(which, size)
            add("N3", not_applicable=not preset.startswith("C2"))
        if vid == "V-ADP-3":
            add("V-ADP-3:stale_list")
        if vid == "V-SR-2":
            add("n1g", N1G_SIZE)
    else:
        if vid == "V-GRAD-4":
            for eps in T4_EPS_P:
                add("T4", eps)
        if vid == "V-GRAD-2":
            for which in ("N1", "N2"):
                for size in N12_SIZES_P:
                    add(which, size, record_only=size == vc.N12_SIZE_GP_RECORD)
        if vid in ("V-GRAD-3", "V-VID-1", "V-SR-2"):
            add("GP:global_systematic", GP_SYSTEMATIC)
        if vid == "V-ADP-3":
            add("V-ADP-3:stale_list")
        if vid == "V-SR-2":
            add("n1g", N1G_SIZE)
            add("n1")
            add("n2")
    return out


ERROR_STAGE_STATES = ("exception", "oom", "non_finite", "budget_exceeded", "mapping_failed", "started")
BUDGET: dict[str, int] = {"passes": 0, "limit": 0}


def count_pass() -> None:
    BUDGET["passes"] += 1
    if BUDGET["passes"] > BUDGET["limit"]:
        raise BudgetExceeded(f"logical pass {BUDGET['passes']} exceeds the fixed {BUDGET['limit']}")


def seed_of(cid: str, negative: int, j: int, r: int = 0) -> int:
    vid, preset = cid.split(":")
    return (SEED_BASE + TYPES.index(vid) * 10_000_000 + vc.PRESETS.index(preset) * 100_000 + negative * 1_000
            + j * 10 + r)


class NonFiniteGradient(RuntimeError):
    """A gradient of a measured pass holds NaN / Inf : an error, never an undefined value."""


def check_finite(grads, where: str) -> None:
    for name, tensor in grads.items():
        if tensor is not None and not bool(tensor.isfinite().all()):
            raise NonFiniteGradient(f"{where}: {name} is not finite")


def _sq(tensor) -> float:
    return float(tensor.double().norm()) ** 2


def units_of(names: list[str], family: str) -> dict[str, list[str]]:
    """The whole family and its module groups ; S7 has only the SA3 tensor."""
    units: dict[str, list[str]] = {"whole": list(names)}
    if family != "sa3":
        for name in names:
            units.setdefault(group_of(name), []).append(name)
    return units


def tensor_sha256(tensor) -> dict[str, Any]:
    """dtype, shape and the bytes of a contiguous CPU copy ."""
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


def line_sha256(line: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(line, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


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
        raise NonFiniteGradient(f"{where}: not finite")
    diff = a - ref
    ref_norm = float(np.sqrt((ref * ref).sum()))
    diff_norm = float(np.sqrt((diff * diff).sum()))
    return {"relative_l2": vc.g_relative(diff_norm, ref_norm), "max_abs": float(np.abs(diff).max()) if diff.size else 0.0,
            "reference_norm": ref_norm, "difference_norm": diff_norm}


def rel_met(metrics: dict[str, Any], candidate: float) -> bool:
    value = metrics["relative_l2"]["value"]
    return value is not None and math.isfinite(value) and value <= candidate


def run_stage(stages: dict[str, Any], name: str, fn: Callable[[], Any]) -> None:
    """As _stage, plus "gate_not_met", "unverified_op_used" and an exception's own `stage_state` attribute (other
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
        state = ("oom" if oom else "non_finite" if isinstance(error, NonFiniteGradient) else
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
    when every stage completed; otherwise it is kept, and copied to progress_at_stop ."""
    complete = all(state == "completed" for state in states.values())
    stopped = next((n for n, state in states.items() if state != "completed"), None)
    values["measurement"] = {"stopped_at": stopped, "stop_state": states.get(stopped), "all_gates_met": complete}
    if complete:
        progress.clear()
    else:
        values["progress_at_stop"] = dict(progress)
    out.update(valid=complete, state="completed" if complete else
               "gate_not_met" if "gate_not_met" in states.values() else "partial")


def production_ops() -> dict[str, Any]:
    import s5_19_v2_reference_backward as rb

    group, subsample, upsampling = rb.openpoints_layers()
    return {"grouping": group.grouping_operation, "gather_group": group.gather_operation,
            "gather_subsample": subsample.gather_operation, "three_interpolate": upsampling.three_interpolate}


def op_check(kind: str, args: tuple, upstream_seed: int, device, row: dict[str, Any],
             progress: dict[str, Any]) -> None:
    """Fills `row`, registered by the caller before this starts , as it goes."""
    import numpy as np
    import torch

    import s5_19_v2_reference_backward as rb

    row["state"] = "started"
    features = args[0]
    production_op = production_ops()[kind]
    row["inputs"] = {name: tensor_sha256(t) for name, t in zip(("features", "idx", "weight"), args)}
    if not bool(features.isfinite().all()) or (kind == "three_interpolate" and not bool(args[2].isfinite().all())):
        raise NonFiniteGradient(f"{kind}: captured input not finite")
    with torch.no_grad():
        out_prod = production_op(features, *args[1:])
    if not bool(out_prod.isfinite().all()):
        raise NonFiniteGradient(f"{kind}: production forward not finite")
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
    """Stages U1 -> hand_made -> gpu_ops, each a gate for the next : a candidate condition not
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
        # Hand-made cases against exact sums ; the reference runs on the GPU, as in the model. Each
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
    for name, tensor in fixed.items():  # new hashes : never assumed to exist in the V2 run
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


def actual_config() -> dict[str, Any]:
    """Read back from torch and the environment; nothing is inferred from "not set" ."""
    import torch

    return {"cudnn_enabled": bool(torch.backends.cudnn.enabled),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def hash_grads(grads) -> dict[str, str | None]:
    return {name: None if g is None else tensor_sha256(g)["sha256"] for name, g in grads.items()}


def not_identical(passes: list) -> list[str]:
    if not passes:
        return []
    return sorted(name for name in passes[0] if len({p.get(name) for p in passes}) > 1)


def check_default_config() -> dict[str, Any]:
    config = actual_config()
    mismatched = sorted(k for k, v in DEFAULT_CONFIG.items() if config.get(k) != v)
    if mismatched:
        raise RuntimeError(f"the production path runs with nothing requested; found {mismatched}")
    return config


def deterministic_units(cid: str) -> set[str]:
    """Fixed before the measurement (spec A2.6): head and FP4 for all-parameter families, and the position-1 context."""
    vid, preset = cid.split(":")
    if FAMILY[vid] != "all":
        return set()
    units = {"head", "decoder_FP4"}
    if preset in ("C1-1", "C2-1"):
        units |= set(POSITION1_CONTEXT)
    return units


def choose_targets(reference, names, family, setting) -> dict[str, Any]:
    """The local group (S7: channel) and the parameter, from the reference gradient (T2 trial 1, R1). A target with
    norm 0 is never chosen; ties go to the lexicographically first group / parameter (lowest channel index)."""
    if family == "sa3":
        tensor = reference["sa3"]
        norms = tensor.double().pow(2).sum(dim=(0, 2)).sqrt()
        valid = [(float(v), i) for i, v in enumerate(norms.tolist()) if v > 0]
        channel = min(valid)[1] if valid else None
        return {"local": None if channel is None else {"channel": channel, "norm": float(norms[channel])},
                "parameter": "not_applicable"}
    determined = deterministic_units(setting)
    groups: dict[str, list[str]] = {}
    for name in names:
        if reference.get(name) is not None:
            groups.setdefault(group_of(name), []).append(name)
    candidates = []
    for group, members in groups.items():
        if group in determined:
            continue
        norm = math.sqrt(math.fsum(_sq(reference[n]) for n in members))
        if norm > 0:
            candidates.append((norm, group))
    if not candidates:
        return {"local": None, "parameter": None}
    norm, group = min(candidates)
    params = sorted((math.sqrt(_sq(reference[n])), n) for n in groups[group] if math.sqrt(_sq(reference[n])) >= 1e-12)
    parameter = {"name": params[0][1], "norm": params[0][0]} if params else None
    return {"local": {"group": group, "norm": norm, "members": groups[group]}, "parameter": parameter}


def make_error(reference, names, scope, size, seed, family):
    """One error vector (float64), of relative size `size` against the reference norm of its scope."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    error = OrderedDict()
    if family == "sa3":
        ref = reference["sa3"].double()
        noise = torch.randn(ref.shape, generator=generator, dtype=torch.float64)
        if scope["kind"] == "channel":
            mask = torch.zeros_like(noise)
            mask[:, scope["channel"], :] = 1.0
            noise = noise * mask
            target_norm = scope["norm"]
        else:
            target_norm = float(ref.norm())
        error["sa3"] = noise * (size * target_norm / float(noise.norm()))
        return error, target_norm
    members = scope["members"]
    noise = {n: torch.randn(reference[n].shape, generator=generator, dtype=torch.float64) for n in members}
    noise_norm = math.sqrt(math.fsum(float(v.norm()) ** 2 for v in noise.values()))
    target_norm = math.sqrt(math.fsum(_sq(reference[n]) for n in members))
    for n, v in noise.items():
        error[n] = v * (size * target_norm / noise_norm)
    return error, target_norm


def apply_error(q, error):
    """Add in the real dtype; return the perturbed copy and the effective error norm measured afterwards (BC-R9)."""
    out = OrderedDict(q)
    diff_sq = 0.0
    for name, e in error.items():
        perturbed = q[name] + e.to(q[name].dtype)
        diff_sq += _sq(perturbed.double() - q[name].double())
        out[name] = perturbed
    return out, math.sqrt(diff_sq)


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


def _raw_rng() -> dict[str, Any]:
    """The live global RNG states (Python, NumPy, torch CPU / CUDA), not their saved form."""
    import random

    import numpy as np
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": [s.clone() for s in torch.cuda.get_rng_state_all()]}


def _same_raw_rng(a, b) -> dict[str, bool]:
    import numpy as np
    import torch

    return {"python": a["python"] == b["python"],
            "numpy": a["numpy"][0] == b["numpy"][0] and np.array_equal(a["numpy"][1], b["numpy"][1])
            and tuple(a["numpy"][2:]) == tuple(b["numpy"][2:]),
            "torch_cpu": torch.equal(a["torch_cpu"], b["torch_cpu"]),
            "torch_cuda": len(a["torch_cuda"]) == len(b["torch_cuda"])
            and all(torch.equal(x, y) for x, y in zip(a["torch_cuda"], b["torch_cuda"]))}


def _saved_matches_raw(saved, raw) -> dict[str, bool]:
    """stage5.s519.runtime.capture_rng's record against the live states it was taken from."""
    import numpy as np
    import torch

    version, internal, gauss = raw["python"]
    name, keys, pos, has_gauss, cached = raw["numpy"]
    return {"python": saved["python"]["version"] == version and list(saved["python"]["internal"]) == list(internal)
            and saved["python"]["gauss"] == gauss,
            "numpy": saved["numpy"]["name"] == name and saved["numpy"]["pos"] == pos
            and saved["numpy"]["has_gauss"] == has_gauss and saved["numpy"]["cached_gaussian"] == cached
            and np.array_equal(saved["numpy"]["keys"].numpy().astype(np.uint32), keys),
            "torch_cpu": torch.equal(saved["torch_cpu"], raw["torch_cpu"]),
            "torch_cuda": len(saved["torch_cuda"]) == len(raw["torch_cuda"])
            and all(torch.equal(x, y) for x, y in zip(saved["torch_cuda"], raw["torch_cuda"]))}


def build_condition(cid: str, device) -> dict[str, Any]:
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.loss import video_loss

    vid, preset = cid.split(":")
    kind = KIND[vid]
    stash: dict[str, list] = {"logits": [], "s": [], "z": []}

    def keep(out):
        stash["logits"].append(out["logits"])
        stash["s"].append(out.get("s"))
        z = out.get("z")
        stash["z"].append(float(z) if torch.is_tensor(z) else z)
        return out["grads"]

    if kind == "parameters":
        model = gx.build_gpu(preset, device).train()
        gx.set_g_fixture(model)
        video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + OFFSET[vid], device)
        ctx: dict[str, Any] = {"model": model, "snap": gx.snapshot(model), "video": video}

        def run(ckpt, snap=None):
            count_pass()
            fx.seed_verification_rng()
            return keep(gx.restored_pass(model, snap or ctx["snap"], video, use_checkpoint=ckpt))
        ctx.update(R=lambda: run(False), Q=lambda: run(True), run=run)
    elif kind == "vid1":
        model = gx.build_gpu(preset, device).train()
        gx.set_g_fixture(model)
        video_a = gx.gpu_video((9000, 12000), gx.S_INPUT + 11, device)
        b1 = gx.gpu_video((6000, 8000, 7000), gx.S_INPUT + 12, device)
        b2 = gx.gpu_video((15000,), gx.S_INPUT + 13, device)
        ctx = {"model": model, "snap": gx.snapshot(model), "video": video_a, "b1": b1, "b2": b2}

        def run_vid(video_b, video=None):
            count_pass()
            fx.seed_verification_rng()
            gx.restore(model, ctx["snap"])
            model.zero_grad(set_to_none=True)
            loss_b = video_loss(model.forward_video(video_b, use_checkpoint=True), video_b)
            va = video if video is not None else video_a
            logits_a = model.forward_video(va, use_checkpoint=True)
            loss_a = video_loss(logits_a, va)
            names, params = zip(*model.named_parameters())
            grads = torch.autograd.grad(loss_a.s_v, list(params), allow_unused=True)
            out = {"logits": [t.detach().to("cpu") for t in logits_a], "s": loss_a.s_value,
                   "z": loss_a.z_v + loss_b.z_v,
                   "grads": OrderedDict((n, None if g is None else g.detach().to("cpu")) for n, g in zip(names, grads))}
            del loss_b, logits_a, loss_a, grads
            return keep(out)
        ctx.update(R=lambda: run_vid(b1), Q=lambda: run_vid(b2))
    elif kind == "sa3":
        ctx = _setup_grad3(preset, device)      # the snapshot is taken by run_condition

        def branches(active):
            fx.seed_verification_rng()
            gx.restore(ctx["model"], ctx["snap"])
            return ctx["branch"](active)

        def all_branches():
            count_pass()
            out = branches(("sa4", "skip", "token"))
            return keep(out)

        def summed():
            count_pass()                            # one logical pass: the three single-branch backwards
            parts = [branches((name,)) for name in ("sa4", "skip", "token")]
            ctx.setdefault("first_q_branch_norms", {   # the normal Q1, kept for the stage `retained`
                name: float(part["grads"]["sa3"].double().norm()) for name, part in zip(("sa4", "skip", "token"), parts)})
            total = (parts[0]["grads"]["sa3"] + parts[1]["grads"]["sa3"]) + parts[2]["grads"]["sa3"]
            return keep({"logits": parts[-1]["logits"], "s": parts[-1].get("s"),
                         "grads": OrderedDict([("sa3", total)])})
        ctx.update(R=all_branches, Q=summed)
    else:
        ctx = build_sr2(preset, device, keep)
    ctx.update(stash=stash, kind=kind, cid=cid)
    return ctx


def fix_dir(preset: str) -> Path:
    return work_root() / "sr2" / preset


def fix_run(preset: str, line: dict[str, Any]) -> None:
    """FIX:V-SR-2:<preset>: the V-SR-2 fixture once (training CLI 1 epoch, the state captured when the checkpoint
    payload is built), saved with a manifest for R and P (they never train their own state)."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    import train_stage5_s5_19 as cli

    gx.require_cuda()
    root = fix_dir(preset)
    root.mkdir(parents=True, exist_ok=False)
    srun = gx.GpuRun(root / "inputs")
    out = root / "out"
    captured: dict[str, Any] = {}
    original_payload, original_record = cli.checkpoint_payload, cli.s519_epoch_record

    def capture_record(**kwargs):
        captured["raw_rng"] = _raw_rng()
        record = original_record(**kwargs)
        sampler, epoch = kwargs["sampler"], kwargs["epoch"]
        captured["sampler_state"] = sampler.state_dict(next_epoch=epoch + 1)
        captured["epoch_record"] = sampler.epoch_record(epoch)
        captured["next_order"] = sampler.order(epoch + 1)
        return record

    def capture_payload(**kwargs):
        payload = original_payload(**kwargs)
        captured["model"] = {k: v.detach().to("cpu").clone() for k, v in kwargs["model"].state_dict().items()}
        captured["optimizer"] = gx.deep_state(kwargs["optimizer"].state_dict())
        captured["saved_rng"] = gx.deep_state(payload["s519"]["rng"])
        captured["saved_sampler"] = dict(payload["s519"]["sampler"])
        captured["counters"] = dict(payload["s519"]["counters"])
        return payload

    with fx.patched(cli, "s519_epoch_record", capture_record), fx.patched(cli, "checkpoint_payload", capture_payload):
        code = srun.main(preset, SR2_SEED, "new", 1, out)
    if code != 0 or "model" not in captured or "raw_rng" not in captured:
        raise RuntimeError(f"fixture_run_failed: exit {code}")
    torch.save(captured, root / "captured.pt")
    run = fx.run_dir(out, preset, SR2_SEED)
    inputs = {"root": str(srun.root), "train": [str(p) for p in srun.train], "val": [str(p) for p in srun.val],
              "sanity": [str(p) for p in srun.sanity], "lists": {k: str(v) for k, v in srun.lists.items()},
              "artifact": str(srun.artifact), "artifact_sha256": srun.artifact_sha256}
    files = sorted(set(inputs["train"] + inputs["val"] + list(inputs["lists"].values()) + [inputs["artifact"]]))
    manifest = {"preset": preset, "run_id": line["run_id"], "source_sha256": json_sha256(line["source_sha256"]),
                "config": line["config"].get("at_start"), "out": str(out),
                "captured_sha256": file_sha256(root / "captured.pt"),
                "checkpoint_sha256": file_sha256(run.epoch_dir(1) / "checkpoint.pt"),
                "run_json_sha256": file_sha256(run.run_json), "inputs": inputs,
                "input_files_sha256": {f: file_sha256(Path(f)) for f in files}}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    line["values"].update(manifest=manifest, manifest_sha256=file_sha256(root / "manifest.json"))
    line.update(valid=True, state="completed")


def load_fixture(preset: str) -> dict[str, Any]:
    """The FIX fixture, checked against its manifest and this process (spec A3.3); fixture_mismatch otherwise."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    root = fix_dir(preset)
    path = root / "manifest.json"
    if not path.is_file():
        raise GateNotMet("fixture_mismatch: no manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    run = fx.run_dir(Path(manifest["out"]), preset, SR2_SEED)
    problems = []
    if manifest.get("run_id") != os.environ.get(RUN_ID_ENV):
        problems.append("run_id")
    if manifest.get("source_sha256") != json_sha256(ACTIVE["sources"]):
        problems.append("source")
    if file_sha256(root / "captured.pt") != manifest.get("captured_sha256"):
        problems.append("captured")
    if file_sha256(run.epoch_dir(1) / "checkpoint.pt") != manifest.get("checkpoint_sha256"):
        problems.append("checkpoint")
    if file_sha256(run.run_json) != manifest.get("run_json_sha256"):
        problems.append("run_json")
    if any(file_sha256(Path(f)) != digest for f, digest in (manifest.get("input_files_sha256") or {}).items()):
        problems.append("input_files")
    if problems:
        raise GateNotMet(f"fixture_mismatch: {problems}")
    srun = object.__new__(gx.GpuRun)                # the FIX inputs, reopened without rewriting them
    i = manifest["inputs"]
    srun.root, srun.train, srun.val, srun.sanity = Path(i["root"]), [Path(p) for p in i["train"]], \
        [Path(p) for p in i["val"]], [Path(p) for p in i["sanity"]]
    srun.lists = {k: Path(v) for k, v in i["lists"].items()}
    srun.artifact, srun.artifact_sha256 = Path(i["artifact"]), i["artifact_sha256"]
    captured = torch.load(root / "captured.pt", weights_only=False)
    return {"manifest": manifest, "manifest_sha256": file_sha256(path), "run": run, "srun": srun,
            "captured": captured, "out": Path(manifest["out"])}


def build_sr2(preset: str, device, keep) -> dict[str, Any]:
    import json as _json

    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.init import state_sha256
    from stage5.s519.run_state import resume_run

    fixture = load_fixture(preset)
    run, srun, captured = fixture["run"], fixture["srun"], fixture["captured"]
    checkpoint = fx.load_checkpoint(run.epoch_dir(1) / "checkpoint.pt")
    info = _json.loads(run.run_json.read_text(encoding="utf-8"))
    resume_args = {"run": run, "identity": srun.identity(preset, SR2_SEED, fixture["out"]),
                   "requested_active_sha256": info["active_sha256"],
                   "requested_contract": checkpoint["s519"]["training_contract"],
                   "requested_settings": info["settings"], "make_optimizer": fx.make_optimizer, "num_videos": 2,
                   "index_fingerprint": srun.inputs()["base_index_fingerprint"], "device": device}
    resumed = resume_run(**resume_args)
    after_resume = _raw_rng()                 # nothing else has run since the resume (V-SR-2 (a))
    saved_vs_live = _saved_matches_raw(captured["saved_rng"], captured["raw_rng"])
    resumed_vs_live = _same_raw_rng(after_resume, captured["raw_rng"])
    state_checks = {
        "model": fx.states_equal({k: v.detach().to("cpu") for k, v in resumed.model.state_dict().items()},
                                 captured["model"]),
        "optimizer": fx.states_equal(gx.to_cpu(resumed.optimizer.state_dict()), captured["optimizer"]),
        "counters": resumed.counters == captured["counters"],
        "sampler_saved_equals_live": captured["saved_sampler"] == captured["sampler_state"],
        "sampler_state": resumed.next_epoch == 2
        and resumed.sampler.state_dict(next_epoch=resumed.next_epoch) == captured["sampler_state"],
        "sampler_epoch_record": resumed.sampler.epoch_record(1) == captured["epoch_record"],
        "sampler_next_order": resumed.sampler.order(2) == captured["next_order"],
        **{f"rng_saved_equals_live_{k}": v for k, v in saved_vs_live.items()},
        **{f"rng_resumed_equals_live_{k}": v for k, v in resumed_vs_live.items()}}
    unsaved = gx.build_gpu(preset, device)
    unsaved.load_state_dict({k: v.to(device) for k, v in captured["model"].items()}, strict=True)
    unsaved.train()
    resumed.model.train()
    batch = gx.gpu_video(SR2_BATCH[0], gx.S_INPUT + SR2_BATCH[1], device)
    rstate = {k: v.detach().to("cpu").clone() for k, v in resumed.model.state_dict().items()}
    rsnap = {"state": rstate, "sha256": state_sha256(rstate)}
    ctx: dict[str, Any] = {"model": unsaved, "snap": gx.snapshot(unsaved), "video": batch, "resumed": resumed,
                           "rsnap": rsnap, "captured": captured, "state_checks": state_checks,
                           "resume_args": resume_args, "fixture_manifest_sha256": fixture["manifest_sha256"]}

    def run_unsaved():
        count_pass()
        fx.seed_verification_rng()
        return keep(gx.restored_pass(unsaved, ctx["snap"], batch, use_checkpoint=True))

    def run_resumed(snap=None):
        count_pass()
        fx.seed_verification_rng()
        return keep(gx.restored_pass(resumed.model, snap or rsnap, batch, use_checkpoint=True))
    ctx.update(R=run_unsaved, Q=run_resumed, run_resumed=run_resumed)
    return ctx


def comparison_names(ctx) -> tuple[list[str], list[str], dict[str, str]]:
    """(expected parameter set of the whole model / SA3, the compared family, group of each compared name)."""
    if ctx["kind"] == "sa3":
        return ["sa3"], ["sa3"], {"sa3": "sa3"}
    expected = [n for n, _ in ctx["model"].named_parameters()]
    prefix = SUBSET.get(ctx["cid"].split(":")[0])
    family = [n for n in expected if n.startswith(prefix)] if prefix else list(expected)
    return expected, family, {n: group_of(n) for n in family}


def subset(grads: dict, names: list[str]) -> OrderedDict:
    return OrderedDict((n, grads.get(n)) for n in names)


def path_install(side: str, holder: dict[str, Any]):
    import s5_19_v2_reference_backward as rb

    return rb.install("reference", allowed=holder["verified"]) if side == "R" else rb.install("production")


def run_normal(side: str, holder: dict[str, Any], values: dict[str, Any], progress: dict[str, Any]) -> None:
    import s5_19_v1_fixtures as fx

    ctx = holder["ctx"]
    expected, family, groups = comparison_names(ctx)
    record: dict[str, Any] = {"state": "started", "expected_count": len(expected),
                              "expected_sha256": json_sha256(expected),
                              "expected_sorted_sha256": json_sha256(sorted(expected)), "family_count": len(family),
                              "family_sha256": json_sha256(family), "groups": sorted(set(groups.values())),
                              "content_sha256": json_sha256(fx.content_record()), "snap_sha256": ctx["snap"]["sha256"],
                              "fixture_manifest_sha256": ctx.get("fixture_manifest_sha256")}
    values["normal"] = record
    log: list = []
    record["hashes"] = log
    progress.update(stage="normal", mode="normal")
    with path_install(side, holder):
        rs, qs = run_trial(ctx, progress, log)
    if (len(rs), len(qs)) != (ORDER.count("R"), ORDER.count("Q")):
        raise RuntimeError(f"the normal trial gave {len(rs)} R and {len(qs)} Q passes")
    stash = ctx["stash"]
    holder.update(rs=rs, qs=qs, expected=expected, family=family, groups=groups,
                  normal_stash={k: list(v) for k, v in stash.items()})
    for v in stash.values():
        v.clear()
    entry = log[0]
    done = [p for p in entry["passes"] if p.get("state") == "completed"]
    record.update(trial_state=entry.get("state"), completed_passes=entry.get("completed_passes"),
                  R_not_identical=not_identical([p["hashes"] for p in done if p["side"] == "R"]),
                  Q_not_identical=not_identical([p["hashes"] for p in done if p["side"] == "Q"]),
                  state="completed")


def r_normal_stage(holder, values, progress, device) -> None:
    import torch

    run_normal("R", holder, values, progress)
    ctx, record = holder["ctx"], values["normal"]
    rs, qs, family = holder["rs"], holder["qs"], holder["family"]
    # The H1 reference file first, so that P can judge H1 whatever happens next (spec A5.3).
    root = work_root() / "h1"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{safe_name(ctx['cid'])}.pt"
    torch.save({"R1": subset(rs[0], holder["expected"]), "Q1": subset(qs[0], holder["expected"])}, path)
    manifest = {"condition": ctx["cid"], "run_id": os.environ.get(RUN_ID_ENV),
                "expected_sha256": record["expected_sha256"], "family_sha256": record["family_sha256"],
                "snap_sha256": record["snap_sha256"], "content_sha256": record["content_sha256"],
                "source_sha256": json_sha256(ACTIVE["sources"]), "config": actual_config(),
                "fixture_manifest_sha256": ctx.get("fixture_manifest_sha256"),
                "file_sha256": file_sha256(path),
                "tensors": {side: {n: (None if g is None else tensor_sha256(g)["sha256"])
                                   for n, g in grads.items()} for side, grads in (("R1", rs[0]), ("Q1", qs[0]))}}
    manifest["tensors_sha256"] = json_sha256(manifest["tensors"])
    (root / f"{safe_name(ctx['cid'])}.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    body = {k: v for k, v in manifest.items() if k != "tensors"}      # saved in the line; `tensors` stays in the file
    values["h1_reference"] = {"manifest": body, "body_sha256": json_sha256(body),
                              "manifest_sha256": file_sha256(root / f"{safe_name(ctx['cid'])}.json")}
    # W1: R x5 and Q x3 each reproduce exactly (spec A3.1).
    w1 = record["trial_state"] == "completed" and not record["R_not_identical"] and not record["Q_not_identical"]
    record["W1"] = w1
    # The normal G-R comparison, R1 vs Q1 on the compared family.
    if not (keys_match(holder, rs[0]) and keys_match(holder, qs[0])):
        normal = {"status": "fail", "structural": ["grad_keys"], "numeric": [], "units": {}, "failing_units": []}
    elif ctx["kind"] == "sa3":
        normal = vc.compare_branch_sum(rs[0], qs[0])
    else:
        normal = vc.compare_exact(subset(rs[0], family), subset(qs[0], family), family, holder["groups"])
    values["gr_normal"] = normal
    holder["gr_normal_ok"] = normal["status"] == "pass"
    if not w1:
        raise GateNotMet("W1: the reference repeats do not reproduce")


def comparison_record(cmp: dict[str, Any], target: str) -> dict[str, Any]:
    """What a negative saves of its comparison: enough to derive gr_outcome again, without the whole unit list."""
    return {**{x: cmp.get(x) for x in ("status", "structural", "numeric")},
            "target_unit_failed": target in (cmp.get("failing_units") or ())}


def gr_compare(holder, back: dict) -> dict[str, Any]:
    if not keys_match(holder, back):
        return {"status": "fail", "structural": ["grad_keys"], "numeric": [], "units": {}, "failing_units": []}
    if holder["ctx"]["kind"] == "sa3":
        return vc.compare_branch_sum(holder["rs"][0], back)
    return vc.compare_exact(subset(holder["rs"][0], holder["family"]), subset(back, holder["family"]), holder["family"],
                         holder["groups"])


def gr_outcome(cmp: dict[str, Any], target: str) -> str:
    if cmp["status"] == "error":
        return "error"
    if cmp["status"] == "fail" and target in cmp["failing_units"]:
        return "numeric_fail"
    return cmp["status"] if cmp["status"] in ("pass", "needs_review") else "fail_not_on_target"


def t3_targets(holder) -> list[tuple[str, dict, str]]:
    """(kind, scope, target unit) of the systematic perturbations , from the reference R1."""
    ctx, family = holder["ctx"], holder["family"]
    fam = FAMILY[ctx["cid"].split(":")[0]]
    reference = subset(holder["rs"][0], family)
    targets = choose_targets(reference, family, fam, ctx["cid"])
    rows = [("global_systematic", {"kind": "whole", "members": [n for n in family if reference.get(n) is not None]},
             "whole")]
    local = targets.get("local")
    if local:
        if fam == "sa3":
            rows.append(("local_systematic", {"kind": "channel", **local}, f"channel:{local['channel']}"))
        else:
            rows.append(("local_systematic", {"kind": "group", **local}, local["group"]))
    else:
        rows.append(("local_systematic", None, None))
    parameter = targets.get("parameter")
    if parameter == "not_applicable":
        rows.append(("parameter_systematic", "not_applicable", None))
    elif parameter:
        rows.append(("parameter_systematic", {"kind": "parameter", "members": [parameter["name"]]},
                     f"param:{parameter['name']}"))
    else:
        rows.append(("parameter_systematic", None, None))
    return rows


def perturb(holder, scope, size, seed):
    """One systematic error on Q1 (make_error / apply_error); the effective relative size measured after."""
    fam = FAMILY[holder["ctx"]["cid"].split(":")[0]]
    reference = subset(holder["rs"][0], holder["family"])
    error, target_norm = make_error(reference, holder["family"], scope, size, seed, fam)
    perturbed, eff = apply_error(holder["qs"][0], error)
    check_finite(perturbed, "perturbed Q1")
    return perturbed, (eff / target_norm if target_norm > 0 else None)


def record_negative(store: list, row: dict[str, Any]) -> dict[str, Any]:
    """Registered before the negative runs; its id is the one expected_negatives() lists ."""
    row["id"] = negative_id(row["negative"], row.get("size"))
    store.append(row)
    return row


def r_negatives_stage(holder, values, progress, device) -> None:
    ctx = holder["ctx"]
    vid, preset = ctx["cid"].split(":")
    negatives: list = []
    values["negatives"] = negatives
    normal_ok = holder.get("gr_normal_ok") is True
    with path_install("R", holder):
        for k, (name, scope, target) in enumerate(t3_targets(holder), start=1):
            for j, size in enumerate(T3_SIZES, start=1):
                progress.update(stage="negatives", negative=name, size=size)
                if scope == "not_applicable":
                    record_negative(negatives, {"negative": f"T3:{name}", "size": size, "state": "not_applicable",
                                                "reason": "the SA3 feature gradient has no parameter"})
                    continue
                row = record_negative(negatives, {"negative": f"T3:{name}", "size": size, "target": target,
                                                  "state": "started"})
                if scope is None:
                    row.update(state="completed", negative_outcome=None,
                               **vc.classify_detection(error=None, prerequisites={"valid_target": None}, evidence=False))
                    continue
                perturbed, eff = perturb(holder, scope, size, seed_of(ctx["cid"], k, j))
                cmp = gr_compare(holder, perturbed)
                outcome = gr_outcome(cmp, target)
                row.update(effective=eff, comparison=comparison_record(cmp, target),
                           negative_outcome=outcome, state="completed",
                           **vc.classify_detection(error="comparison_error" if outcome == "error" else None,
                                                prerequisites={"normal_control": normal_ok,
                                                               "effective_size": vc.effective_ok(eff, size)},
                                                evidence=outcome == "numeric_fail"))
        if vid == "V-GRAD-4":
            for j, eps in enumerate(T4_EPS_R, start=1):
                injected_negative(holder, negatives, "T4", eps, seed_of(ctx["cid"], 10, j), progress, "R")
        if vid == "V-GRAD-2":
            for which, code in (("N1", 11), ("N2", 12)):
                for j, size in enumerate(N12_SIZES_R, start=1):
                    injected_negative(holder, negatives, which, size, seed_of(ctx["cid"], code, j), progress, "R")
            n3_negative(holder, negatives, progress)
        if vid == "V-ADP-3":
            adp3_negative(holder, negatives, "R", progress)
        if vid == "V-SR-2":
            injected_negative(holder, negatives, "n1g", N1G_SIZE, 0, progress, "R")


def faulty_passes(holder, which: str, size: float, seed: int, count: int) -> dict[str, Any]:
    """`count` Q passes with the injection, then one correct Q pass (except n1g, compared with the normal Q1)."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    ctx = holder["ctx"]
    model = ctx["model"]
    logs, outs = [], []
    if which == "n1g":
        resumed = ctx["resumed"]
        name = n1_parameter(resumed.model)
        state = {k: v.clone() for k, v in ctx["rsnap"]["state"].items()}
        before = state[name].double()
        state[name] = state[name] * (1.0 + size)
        from stage5.s519.init import state_sha256

        snap = {"state": state, "sha256": state_sha256(state)}
        eff = float((state[name].double() - before).norm()) / float(before.norm()) if float(before.norm()) else None
        for _ in range(count):
            outs.append(ctx["run_resumed"](snap))
            check_finite(outs[-1], "n1g Q")
        return {"faulty": outs, "clean": holder["qs"][0], "logs": [{"parameter": name, "effective": [eff]}],
                "attributed": True, "effective": [eff]}
    if which == "T4":
        preset = ctx["cid"].split(":")[1]
        windows = len(ctx["video"])

        def shifted(x):
            g = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(x.shape, generator=g, dtype=torch.float64).to(device=x.device)
            return x + (noise * (size * float(x.double().norm()) / float(noise.norm()))).to(x.dtype)

        for _ in range(count):
            by_input: dict[int, dict[str, Any]] = {}
            log: list = []
            logs.append(log)

            def record(x, by_input=by_input, log=log):
                window = by_input.get(id(x))
                if window is None:
                    window = {"calls": 0, "first_unchanged": None, "injections": 0, "effective": []}
                    by_input[id(x)] = window
                    log.append(window)
                window["calls"] += 1
                if window["calls"] == 1:
                    window["first_unchanged"] = True
                    return x
                y = shifted(x)
                window["injections"] += 1
                window["effective"].append(float((y.double() - x.double()).norm()) / float(x.double().norm()))
                return y
            if preset == "C0":
                original = model._c0_window
                model._c0_window = lambda points, features, o=original, r=record: o(points, r(features))
            else:
                original = model.adapter.region_a
                model.adapter.region_a = lambda position, pos, x, o=original, r=record: o(position, pos, r(x))
            try:
                outs.append(ctx["run"](True))
            finally:
                if preset == "C0":
                    del model._c0_window
                else:
                    del model.adapter.region_a
            check_finite(outs[-1], "T4 Q")
        attributed = all(len(log) == windows and all(w["calls"] == 2 and w["first_unchanged"]
                                                     and w["injections"] == 1 for w in log) for log in logs)
        effective = [e for log in logs for w in log for e in w["effective"]]
    else:   # N1 (tokenizer input) / N2 (fusion target input)
        module = model.s519_context.tokenizer if which == "N1" else model.s519_context.fusion
        windows = len(ctx["video"])
        for _ in range(count):
            state = {"calls": 0, "effective": []}
            logs.append(state)
            original = module.forward

            def forward(feature, *rest, original=original, state=state):
                index = state["calls"]
                state["calls"] += 1
                norm = float(feature.double().norm())
                if norm == 0:
                    state["effective"].append(None)
                    return original(feature, *rest)
                g = torch.Generator(device="cpu").manual_seed(seed + index)
                noise = torch.randn(feature.shape, generator=g, dtype=torch.float64).to(feature.device)
                y = feature + (noise * (size * norm / float(noise.norm()))).to(feature.dtype)
                state["effective"].append(float((y.double() - feature.double()).norm()) / norm)
                return original(y, *rest)
            module.forward = forward
            try:
                outs.append(ctx["run"](True))
            finally:
                del module.forward
            check_finite(outs[-1], f"{which} Q")
        attributed = all(s["calls"] == windows for s in logs)
        effective = [e for s in logs for e in s["effective"]]
    clean = ctx["Q"]()
    check_finite(clean, f"{which} clean Q")
    fx.seed_verification_rng()
    gx.restore(model, ctx["snap"])
    return {"faulty": outs, "clean": clean, "logs": logs, "attributed": attributed, "effective": effective}


def n1_parameter(model) -> str:
    """The fixed parameter of n1 / n1g : the last head weight in named_parameters order."""
    names = [n for n, _ in model.named_parameters() if n.startswith("pointnext.head") and n.endswith(".weight")]
    if not names:
        raise MappingFailed("no pointnext.head weight for n1 / n1g")
    return names[-1]


def injected_negative(holder, negatives: list, which: str, size: float, seed: int, progress, side: str) -> None:
    progress.update(stage="negatives", negative=which, size=size)
    row = record_negative(negatives, {"negative": which, "size": size, "target": "whole", "state": "started"})
    if expected_negatives(f"{side}:{holder['ctx']['cid']}").get(row["id"], {}).get("record_only"):
        row["record_only"] = True
    count = 3
    try:
        trial = faulty_passes(holder, which, size, seed, count)
    except (BudgetExceeded, MappingFailed):
        raise
    except Exception as error:  # noqa: BLE001 - the negative's own failure is recorded, then the stage stops
        row.update(state="error", **vc.classify_detection(error=f"{type(error).__name__}: {error}"[:200],
                                                       prerequisites={}, evidence=False))
        raise
    family = holder["family"]
    realised = vc.rel_pair(subset(trial["clean"], family), subset(trial["faulty"][0], family), family)
    effective = trial["effective"]
    eff_ok = bool(effective) and all(vc.effective_ok(e, size) for e in effective)
    prerequisites = {"injection_attributed": trial["attributed"], "effective_size": eff_ok,
                     "realised_change_defined": realised["value"] is not None,
                     "realised_change_nonzero": realised["value"] is not None and realised["value"] > 0}
    row.update(logs=trial["logs"], realised_change=realised, effective_values=effective,
               windows=len(holder["ctx"]["video"]))
    if side == "R":
        cmp = gr_compare(holder, trial["faulty"][0])
        outcome = gr_outcome(cmp, "whole")
        prerequisites["normal_control"] = holder.get("gr_normal_ok") is True
        row.update(comparison=comparison_record(cmp, "whole"), negative_outcome=outcome,
                   state="completed", **vc.classify_detection(error="comparison_error" if outcome == "error" else None,
                                                           prerequisites=prerequisites,
                                                           evidence=outcome == "numeric_fail"))
    else:
        dp = gp_detect(holder, trial["faulty"][0])
        prerequisites.update(gp_prerequisites(holder), negative_value_defined=dp["value"] is not None)
        if which in ("N1", "N2"):
            row["auxiliary"] = vc.auxiliary_ratios(realised["value"], dp["value"], dp.get("threshold"))
        row.update(gp=dp, negative_outcome="numeric_fail" if dp["met"] else "pass", state="completed",
                   **vc.classify_detection(error=dp.get("error"), prerequisites=prerequisites, evidence=dp["met"]))


def n3_negative(holder, negatives: list, progress) -> None:
    """N3 / N3c on C2 ; C1 is not applicable (the mean does not depend on the order)."""
    import torch

    ctx = holder["ctx"]
    preset = ctx["cid"].split(":")[1]
    if not preset.startswith("C2"):
        record_negative(negatives, {"negative": "N3", "state": "not_applicable",
                                    "reason": "C1 mean context does not depend on the token order"})
        return
    context = ctx["model"].s519_context
    family = holder["family"]
    results = {}
    for which in ("N3", "N3c"):
        progress.update(stage="negatives", negative=which)
        state = {"calls": [], "outs": []}
        original = context.mix

        def mix(tokens, original=original, which=which, state=state):
            state["calls"].append(int(tokens.shape[0]))
            if tokens.shape[0] != 3:
                return original(tokens)
            order = torch.tensor([0, 2, 1], device=tokens.device)
            out = original(tokens.index_select(0, order))
            return out.index_select(0, order) if which == "N3c" else out
        outs = []
        for _ in range(3):
            context.mix = mix
            try:
                outs.append(ctx["run"](True))
            finally:
                del context.mix
            check_finite(outs[-1], f"{which} Q")
        clean = ctx["Q"]()
        results[which] = {"faulty": outs, "clean": clean, "calls": list(state["calls"]),
                          "attributed": state["calls"] == [3, 3, 3],
                          "realised": vc.rel_pair(subset(clean, family), subset(outs[0], family), family)}
    n3, n3c = results["N3"], results["N3c"]
    cmp = gr_compare(holder, n3["faulty"][0])
    outcome = gr_outcome(cmp, "whole")
    v3, vc_ = n3["realised"]["value"], n3c["realised"]["value"]
    detection = vc.n3_detection(comparison_outcome=outcome, normal_control=holder.get("gr_normal_ok") is True,
                                attributed=n3["attributed"] and n3c["attributed"], realised_n3=v3, realised_n3c=vc_)
    record_negative(negatives, {"negative": "N3", "target": "whole", "state": "completed",
                                "calls": {"N3": n3["calls"], "N3c": n3c["calls"]},
                                "realised_change": {"N3": n3["realised"], "N3c": n3c["realised"]},
                                "ratio_rule": f">= {vc.N3_RATIO:g} x N3c (N3c = 0: N3 > 0)",
                                "comparison": comparison_record(cmp, "whole"),
                                "negative_outcome": outcome, **detection})


def adp3_early_result(*, error: str | None, forward_finite: bool | None, expected_exception: str | None,
                      prerequisites: dict[str, Any]) -> dict[str, Any] | None:
    """V-ADP-3 before the gradient branch : an unrelated error, then a non-finite
    forward (logits / loss obtained before the backward) is an error even with the expected CheckpointError; a
    clean expected exception is a valid detection without any gradient. None: go on to the gradient branch."""
    if error:
        return {"negative_outcome": "error", **vc.classify_detection(error=error, prerequisites={}, evidence=False)}
    if forward_finite is not True:
        return {"negative_outcome": "error",
                **vc.classify_detection(error="non_finite_forward" + ("_with_expected_checkpoint_error"
                                                                   if expected_exception else ""),
                                     prerequisites={}, evidence=False)}
    if expected_exception is not None:
        return {"negative_outcome": "expected_checkpoint_error",
                "gradient_change": "not_applicable_for_expected_checkpoint_error",
                **vc.classify_detection(error=None, prerequisites=prerequisites, evidence=True)}
    return None


def adp3_negative(holder, negatives: list, side: str, progress) -> None:
    """V-ADP-3's list-ownership fixture : the expected CheckpointError, the gradient or (G-P
    only) the logits; the gradient change applies only to the gradient evidence."""
    from torch.utils.checkpoint import CheckpointError

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.loss import video_loss

    ctx = holder["ctx"]
    model, video = ctx["model"], ctx["video"]
    progress.update(stage="negatives", negative="V-ADP-3")
    row = record_negative(negatives, {"negative": "V-ADP-3:stale_list", "state": "started"})
    count_pass()
    fx.seed_verification_rng()
    gx.restore(model, ctx["snap"])
    negative = StaleListRegionA(model.adapter)
    model.adapter.region_a = negative
    phase, error, expected_exception, grads, logits = "forward", None, None, None, None
    forward_finite, forward_calls = None, None
    try:
        import torch

        model.zero_grad(set_to_none=True)
        out = model.forward_video(video, use_checkpoint=True)
        loss = video_loss(out, video)
        logits = [t.detach().to("cpu") for t in out]
        forward_finite = all(bool(torch.isfinite(t).all()) for t in logits) and bool(
            torch.isfinite(loss.s_v.detach()).all())
        forward_calls = negative.calls
        phase = "backward"
        loss.s_v.backward()
        grads = gx.named_grads(model)
    except CheckpointError as exc:
        if phase == "backward" and negative.calls > len(video):
            expected_exception = str(exc)[:300]
        else:
            error = f"checkpoint_error_not_attributable:{phase}"
    except Exception as exc:  # noqa: BLE001 - an unrelated exception is never a detection
        error = f"unexpected:{type(exc).__name__}:{str(exc)[:200]}"
    finally:
        del model.adapter.region_a
    row.update(phase=phase, calls=negative.calls, windows=len(video), forward_finite=forward_finite,
               exception=expected_exception)
    attributed = negative.calls > len(video)
    base = {"normal_control": holder.get("gr_normal_ok") is True} if side == "R" else gp_prerequisites(holder)
    early = adp3_early_result(error=error, forward_finite=forward_finite, expected_exception=expected_exception,
                              prerequisites={**base, "injection_attributed": attributed})
    if early is not None:
        row.update(state="completed", **early)
        return
    check_finite(grads, "V-ADP-3 negative")
    family = holder["family"]
    realised = vc.rel_pair(subset(holder["qs"][0], family), subset(grads, family), family)
    grad_prereq = {**base, "injection_attributed": attributed, "realised_change_defined": realised["value"] is not None,
                   "realised_change_nonzero": realised["value"] is not None and realised["value"] > 0}
    if side == "R":
        cmp = gr_compare(holder, grads)
        outcome = gr_outcome(cmp, "whole")
        row.update(forward_calls=forward_calls, realised_change=realised, negative_outcome=outcome,
                   comparison=comparison_record(cmp, "whole"), state="completed",
                   **vc.classify_detection(error="comparison_error" if outcome == "error" else None,
                                        prerequisites=grad_prereq, evidence=outcome == "numeric_fail"))
        return
    import torch

    reference_logits = holder["normal_stash"]["logits"][0]
    finite = all(bool(torch.isfinite(t).all()) for t in logits) and all(bool(torch.isfinite(t).all())
                                                                        for t in reference_logits)
    if not finite or len(logits) != len(reference_logits) or any(a.shape != b.shape for a, b in
                                                                 zip(logits, reference_logits)):
        row.update(state="completed", negative_outcome="error",
                   **vc.classify_detection(error="logits_non_finite_or_structural", prerequisites={}, evidence=False))
        return
    logit_diff = max(float((a.double() - b.double()).abs().max()) for a, b in zip(reference_logits, logits))
    dp = gp_detect(holder, grads)
    grad_ok = all(v is True for v in grad_prereq.values()) and dp["value"] is not None and dp["met"]
    logits_ok = all(v is True for v in base.values()) and attributed and vc.logits_detected(logit_diff)
    if grad_ok:
        outcome = "numeric_fail"
    elif logits_ok:
        outcome = "logits_detected"
    else:
        outcome = "pass"
    prerequisites = {**base, "injection_attributed": attributed}
    row.update(forward_calls=forward_calls, realised_change=realised, gp=dp, logits_max_abs=logit_diff,
               gradient_change=("measured" if grad_ok else "not_applicable_for_logits_detection" if logits_ok
                                else "measured"),
               negative_outcome=outcome, state="completed",
               **vc.classify_detection(error=dp.get("error"), prerequisites=prerequisites, evidence=grad_ok or logits_ok))


def gp_prerequisites(holder) -> dict[str, Any]:
    gp = holder.get("gp") or {}
    return {"normal_control": gp.get("normal_checks_pass"), "d_p2": gp.get("d_p2")}


def gp_detect(holder, back: dict) -> dict[str, Any]:
    """D_P1 on the compared family: the negative's difference against R1 >= max(DP_FLOOR, DP_FACTOR x noise)."""
    gp = holder.get("gp") or {}
    family = holder["family"]
    if not keys_match(holder, back):
        return {"value": None, "met": False, "error": "negative_comparison_structural", "detail": "grad_keys"}
    value = vc.rel_pair(subset(holder["rs"][0], family), subset(back, family), family)
    if value["kind"] in ("structural", "non_finite", "empty"):
        return {"value": None, "met": False, "error": f"negative_comparison_{value['kind']}", "detail": value}
    threshold = gp.get("threshold")
    met = vc.d_p1_met(value["value"], threshold)
    return {"value": value["value"], "kind": value["kind"], "threshold": threshold, "met": met}


def p_normal_stage(holder, values, progress, device) -> None:
    import torch

    run_normal("P", holder, values, progress)
    ctx = holder["ctx"]
    rs, qs, family = holder["rs"], holder["qs"], holder["family"]
    stash = holder["normal_stash"]
    checks: dict[str, Any] = {}
    kind = ctx["kind"]
    if kind in ("parameters", "sr2"):
        checks["forward_F"] = vc.compare_forward(stash["logits"][0], stash["logits"][1], stash["s"][0], stash["s"][1])
    if kind == "sr2":
        checks["state_E"] = {"status": "pass" if all(ctx["state_checks"].values()) else "fail",
                             "checks": dict(ctx["state_checks"])}
    if kind == "vid1":
        import s5_19_v1_fixtures as fx
        import s5_19_v2_fixtures as gx
        from stage5.s519.loss import video_loss

        checks["forward_F_A"] = vc.compare_forward(stash["logits"][0], stash["logits"][1])
        changed = [dict(ctx["video"][0], features=ctx["video"][0]["features"] + 0.5), ctx["video"][1]]
        with torch.no_grad():                        # forward only (not a logical pass)
            fx.seed_verification_rng()
            gx.restore(ctx["model"], ctx["snap"])
            video_loss(ctx["model"].forward_video(ctx["b1"], use_checkpoint=False), ctx["b1"])
            moved = [t.detach().to("cpu") for t in ctx["model"].forward_video(changed, use_checkpoint=False)]
        checks["sensitivity"] = {"status": "pass" if vc.compare_forward(stash["logits"][0], moved)["status"] == "fail"
                                 else "fail"}
        checks["group_denominator"] = {"status": "pass" if stash["z"][0] != stash["z"][1] else "fail"}
    if kind == "sa3":
        checks["branch_sum_production"] = {"status": "pass", "record": vc.rel_pair(rs[0], qs[0], family)}
    noise_r, noise_q = vc.noise_of(rs[:3], family), vc.noise_of(qs[:3], family)
    normal = (vc.rel_pair(subset(rs[0], family), subset(qs[0], family), family)
              if keys_match(holder, rs[0]) and keys_match(holder, qs[0])
              else {"value": None, "kind": "structural", "reason": "grad_keys"})
    gp: dict[str, Any] = {"checks": checks, "noise_R": noise_r, "noise_Q": noise_q, "normal_comparison": normal}
    values["gp"] = gp
    holder["gp"] = gp
    statuses = [c.get("status") for c in checks.values()]
    if normal["kind"] == "structural":
        statuses.append("fail")
    gp["normal_checks_pass"] = all(s == "pass" for s in statuses)
    gp["normal_checks_status"] = vc.worst_status(statuses) if statuses else "pass"
    if "error" in (noise_r["state"], noise_q["state"]) or normal["kind"] in ("non_finite", "empty"):
        gp.update(state="error")
        raise RuntimeError("G-P noise or normal comparison not computable (structural / non-finite / empty)")
    if "undefined" in (noise_r["state"], noise_q["state"]):
        gp.update(state="inconclusive", reason="noise_undefined", d_p2=None)
        return
    gp["noise"] = max(noise_r["value"], noise_q["value"])
    if not math.isfinite(gp["noise"]):
        gp.update(state="error")
        raise RuntimeError("G-P noise is not finite")
    gp["threshold"] = vc.dp_threshold(gp["noise"])
    if normal["value"] is None:
        gp.update(state="inconclusive", reason="normal_comparison_undefined", d_p2=None)
        return
    gp["d_p2"] = vc.d_p2_met(normal["value"], gp["threshold"])
    gp["state"] = "measured" if gp["d_p2"] else "inconclusive"
    if not gp["d_p2"]:
        gp["reason"] = "production_normal_comparison_deviates"


def p_h1_stage(holder, values, progress, device) -> None:
    """H1 (spec A5.3): the R file checked against this process, then reference vs production."""
    import torch

    ctx = holder["ctx"]
    record = values["normal"]
    root = work_root() / "h1"
    path, mpath = root / f"{safe_name(ctx['cid'])}.pt", root / f"{safe_name(ctx['cid'])}.json"
    h1: dict[str, Any] = {"judged": False}
    values["h1"] = h1
    if not path.is_file() or not mpath.is_file():
        h1["reason"] = "h1_reference_missing"
        raise GateNotMet("h1_reference_missing")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    h1["manifest_sha256"] = file_sha256(mpath)
    h1["body_sha256"] = json_sha256({k: v for k, v in manifest.items() if k != "tensors"})
    want_r = D1_CONFIG
    mismatched = [k for k, ok in {
        "condition": manifest.get("condition") == ctx["cid"],
        "run_id": manifest.get("run_id") == os.environ.get(RUN_ID_ENV),
        "expected": manifest.get("expected_sha256") == record["expected_sha256"],
        "family": manifest.get("family_sha256") == record["family_sha256"],
        "comparison_start_state": manifest.get("snap_sha256") == record["snap_sha256"],
        "fixture_content": manifest.get("content_sha256") == record["content_sha256"],
        "source": manifest.get("source_sha256") == json_sha256(ACTIVE["sources"]),
        "fixture_manifest": manifest.get("fixture_manifest_sha256") == ctx.get("fixture_manifest_sha256"),
        "file": manifest.get("file_sha256") == file_sha256(path),
        "r_config_is_d1": all((manifest.get("config") or {}).get(k) == v for k, v in want_r.items()),
        "p_config_is_default": all(actual_config().get(k) == v for k, v in DEFAULT_CONFIG.items()),
    }.items() if not ok]
    if mismatched:
        h1.update(reason="h1_reference_mismatch", mismatched=mismatched)
        raise GateNotMet(f"h1_reference_mismatch: {mismatched}")
    reference = torch.load(path, weights_only=False)
    family = holder["family"]
    fam = FAMILY[ctx["cid"].split(":")[0]]
    units = units_of(family, fam)
    # W2 / H4 first (a record), then the H1 stop condition.
    w2 = {side: vc.w2_rows(reference[key], prods, units)
          for side, key, prods in (("R", "R1", holder["rs"]), ("Q", "Q1", holder["qs"]))}
    values["w2"] = {"rows": w2, "factor": vc.W2_FACTOR,
                    "h4_review_units": sorted(f"{side}:{unit}" for side, rows in w2.items()
                                              for unit, row in rows.items() if row.get("h4_review")),
                    "undefined_units": sorted(f"{side}:{unit}" for side, rows in w2.items()
                                              for unit, row in rows.items() if row["state"] == "undefined")}
    rows: dict[str, Any] = {}
    gross = False
    for side, ref_key, prods in (("R", "R1", holder["rs"]), ("Q", "Q1", holder["qs"])):
        ref = reference[ref_key]
        for unit, members in units.items():
            row = vc.h1_unit([vc.g_distance(ref, p, members) for p in prods])
            if row["state"] == "error":
                raise RuntimeError(f"H1 {side}:{unit}: structural or non-finite")
            rows[f"{side}:{unit}"] = {"max": row["max"], "undefined": row["undefined"], "met": row["met"]}
            gross = gross or not row["met"]
    path.unlink()
    mpath.unlink()
    h1.update(judged=True, met=not gross, rows=rows, limit=vc.H1_LIMIT, reference_deleted=True)
    if gross:
        raise GateNotMet("reference_production_gross_mismatch")


def p_negatives_stage(holder, values, progress, device) -> None:
    ctx = holder["ctx"]
    vid = ctx["cid"].split(":")[0]
    gp = holder.get("gp") or {}
    negatives: list = []
    values["negatives"] = negatives
    if gp.get("state") != "measured":
        raise GateNotMet(f"G-P normal not measured: {gp.get('reason')}")
    with path_install("P", holder):
        if vid == "V-GRAD-4":
            for j, eps in enumerate(T4_EPS_P, start=1):
                injected_negative(holder, negatives, "T4", eps, seed_of(ctx["cid"], 20, j), progress, "P")
        if vid == "V-GRAD-2":
            for which, code in (("N1", 21), ("N2", 22)):
                for j, size in enumerate(N12_SIZES_P, start=1):
                    injected_negative(holder, negatives, which, size, seed_of(ctx["cid"], code, j), progress, "P")
        if vid in ("V-GRAD-3", "V-VID-1", "V-SR-2"):
            scope = {"kind": "whole", "members": [n for n in holder["family"]
                                                  if holder["rs"][0].get(n) is not None]}
            progress.update(stage="negatives", negative="global_systematic", size=GP_SYSTEMATIC)
            row = record_negative(negatives, {"negative": "GP:global_systematic", "size": GP_SYSTEMATIC,
                                              "target": "whole", "state": "started"})
            perturbed, eff = perturb(holder, scope, GP_SYSTEMATIC, seed_of(ctx["cid"], 23, 1))
            dp = gp_detect(holder, perturbed)
            row.update(effective=eff, gp=dp, negative_outcome="numeric_fail" if dp["met"] else "pass",
                       state="completed",
                       **vc.classify_detection(error=dp.get("error"),
                                            prerequisites={**gp_prerequisites(holder),
                                                           "effective_size": vc.effective_ok(eff, GP_SYSTEMATIC),
                                                           "negative_value_defined": dp["value"] is not None},
                                            evidence=dp["met"]))
        if vid == "V-ADP-3":
            adp3_negative(holder, negatives, "P", progress)
        if vid == "V-SR-2":
            injected_negative(holder, negatives, "n1g", N1G_SIZE, 0, progress, "P")
            sr2_state_negatives(holder, negatives, progress)


def sr2_state_negatives(holder, negatives: list, progress) -> None:
    """n1 / n2 : negatives of the state check E."""
    import random

    import numpy as np
    import torch

    import s5_19_v1_fixtures as fx
    from stage5.s519.run_state import resume_run

    ctx = holder["ctx"]
    e_ok = all(ctx["state_checks"].values())
    progress.update(stage="negatives", negative="n1")
    name = n1_parameter(ctx["resumed"].model)
    state = {k: v.detach().to("cpu").clone() for k, v in ctx["resumed"].model.state_dict().items()}
    before = state[name].double()
    state[name] = state[name] * (1.0 + N1G_SIZE)
    eff = float((state[name].double() - before).norm()) / float(before.norm()) if float(before.norm()) else None
    detected = not fx.states_equal(state, ctx["captured"]["model"])
    record_negative(negatives, {"negative": "n1", "parameter": name, "effective": eff, "state": "completed",
                                "states_differ": detected,
                                "negative_outcome": "numeric_fail" if detected else "pass",
                                **vc.classify_detection(error=None, prerequisites={
                                    "normal_control": e_ok, "effective_size": vc.effective_ok(eff, N1G_SIZE)},
                                    evidence=detected)})
    progress.update(stage="negatives", negative="n2")
    for _ in range(7):                                # move every RNG away from the saved state first
        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, device="cuda")
    before_rng = _raw_rng()
    differs = not _same_raw_rng(before_rng, ctx["captured"]["raw_rng"])["torch_cpu"]
    row = record_negative(negatives, {"negative": "n2", "state": "started", "pre_state_differs": differs})
    original = torch.set_rng_state
    torch.set_rng_state = lambda _state: None         # omit restoring the torch CPU RNG only
    try:
        resumed2 = resume_run(**ctx["resume_args"])
    finally:
        torch.set_rng_state = original
    after = _same_raw_rng(_raw_rng(), ctx["captured"]["raw_rng"])
    del resumed2
    detected = after["torch_cpu"] is False
    row.update(state="completed", rng_checks=after, negative_outcome="numeric_fail" if detected else "pass",
               **vc.classify_detection(error=None, prerequisites={"normal_control": e_ok, "pre_state_differs": differs},
                                    evidence=detected))
    fx.seed_verification_rng()


def case_state(line: dict[str, Any]) -> dict[str, Any]:
    """error > fail > inconclusive > needs_review > pass, every reason kept; a negative's inner fail never counts. A value
    outside its range is never read as a success: it is an error here, and a record problem in evaluate_g_records."""
    values = line.get("values") or {}
    found: list[tuple[str, str]] = []
    if line.get("state") in ("exception", "not_standard_json"):
        found.append(("error", f"line: {line.get('state')}"))
    if line.get("state") == "not_run_u0_gate":
        found.append(("inconclusive", "u0_gate_not_met"))
    if (line.get("config") or {}).get("unchanged") is False:
        found.append(("inconclusive", "setting changed during the process"))
    for name, stage in (values.get("stages") or {}).items():
        st = stage.get("state")
        if st in ERROR_STAGE_STATES:
            found.append(("error", f"{name}: {st}"))
        elif st in ("gate_not_met", "unverified_op_used"):
            found.append(("inconclusive", f"{name}: {st}: {stage.get('reason', '')}"[:200]))
        elif st not in ("completed", "not_run"):
            found.append(("error", f"{name}: unknown state"))
    gr = values.get("gr_normal")
    if gr:
        status = gr.get("status")
        found.append((status, f"G-R normal: {status}") if status in ("pass", "needs_review", "fail", "error")
                     else ("error", "G-R normal: unknown status"))
    gp = values.get("gp")
    if gp:
        checks = gp.get("normal_checks_status")
        if checks in ("fail", "error"):
            found.append((checks, "G-P normal checks"))
        elif checks != "pass":
            found.append(("error", "G-P normal checks: unknown status"))
        if gp.get("state") == "inconclusive":
            found.append(("inconclusive", gp.get("reason") or "G-P"))
        elif gp.get("state") != "measured":
            found.append(("error", "G-P normal: unknown state"))
    for name, row in (values.get("retained") or {}).items():
        status = row.get("status")
        if status in ("fail", "error"):
            found.append((status, f"retained {name}"))
        elif status != "pass":
            found.append(("error", f"retained {name}: unknown status"))
    expected = expected_negatives(str(line.get("target")))
    for row in values.get("negatives") or []:
        test = row.get("detection_test")
        if (expected.get(row.get("id")) or {}).get("record_only"):
            effect = vc.record_only_effect(row)
            if effect == "error":
                found.append(("error", f"negative {row.get('id')}: error"))
            elif effect == "measurement_invalid":
                found.append(("inconclusive", f"record_only_measurement_invalid: {row.get('id')}"))
            continue
        if test == "error":
            found.append(("error", f"negative {row.get('negative')}: error"))
        elif test in ("missed", "not_evaluated"):
            found.append(("inconclusive", f"negative {row.get('negative')}: {test}"))
        elif test != "detected" and row.get("state") not in ("not_applicable", "started"):
            found.append(("error", f"negative {row.get('negative')}: unknown result"))
    status = vc.worst_status([x for x, _ in found]) if found else "pass"
    return {"status": status, "reasons": [f"{x}: {r}" for x, r in found if x != "pass"]}


# ---- the normal trial with the hash of every pass (spec A2.1) ------------------------------------------------------


def run_trial(ctx, progress: dict[str, Any], log: list) -> tuple[list, list]:
    """One trial in the fixed order. Every pass is checked for finiteness, hashed and counted as soon as it is done, so
    a stop leaves how far it got and names the pass in progress; nothing missing is reported as completed."""
    entry: dict[str, Any] = {"state": "started", "order": list(ORDER), "passes": [], "completed_passes": 0}
    log.append(entry)
    rs, qs = [], []
    progress.update(r_done=0, q_done=0)
    try:
        for index, side in enumerate(ORDER):
            grads = ctx[side]()
            record: dict[str, Any] = {"pass": index + 1, "side": side, "state": "checking"}
            entry["passes"].append(record)
            try:
                check_finite(grads, f"pass {index + 1} ({side})")
            except BaseException as error:
                record.update(state="non_finite" if isinstance(error, NonFiniteGradient) else "exception")
                raise
            record.update(state="completed", hashes=hash_grads(grads))
            entry["completed_passes"] = index + 1
            (rs if side == "R" else qs).append(grads)
            progress.update(r_done=len(rs), q_done=len(qs))
    except BaseException as error:
        entry.update(state="stopped", error=f"{type(error).__name__}: {error}"[:300],
                     pass_in_progress=entry["completed_passes"] + 1)
        raise
    entry["state"] = "completed"
    return rs, qs


def keys_match(holder: dict[str, Any], grads) -> bool:
    """Spec A2.2 step 1: `subset` fills a missing name with None, so the expected set is checked on the pass itself."""
    return list(grads) == list(holder["expected"])


# ---- the stage `retained`: checks of the existing cases, measured on the saved normal trial (spec A3.4) ---------------


def retained_all_parameters_r(holder: dict[str, Any]) -> dict[str, Any]:
    """V-GRAD-2, reference path: R1 against Q1 on every parameter. The numeric difference is a record (J6); a structural
    mismatch fails and a non-finite value or an empty comparison is an error."""
    r1, q1, expected = holder["rs"][0], holder["qs"][0], holder["expected"]
    if not (keys_match(holder, r1) and keys_match(holder, q1)):
        return {"status": "fail", "reason": "grad_keys"}
    cmp = vc.compare_exact(subset(r1, expected), subset(q1, expected), expected, {n: group_of(n) for n in expected})
    row = {x: cmp.get(x) for x in ("status", "structural", "numeric", "failing_units")}
    if cmp["status"] == "error":
        return {"status": "error", "comparison": row}
    if STRUCTURAL_RETAINED & set(cmp["structural"]):
        return {"status": "fail", "comparison": row}
    return {"status": "pass", "comparison": row, "units_whole": cmp["units"].get("whole"), "numeric_is_a_record": True}


def retained_all_parameters_p(holder: dict[str, Any]) -> dict[str, Any]:
    """V-GRAD-2, production path: the same on the relative difference."""
    r1, q1, expected = holder["rs"][0], holder["qs"][0], holder["expected"]
    if not (keys_match(holder, r1) and keys_match(holder, q1)):
        return {"status": "fail", "reason": "grad_keys"}
    value = vc.rel_pair(subset(r1, expected), subset(q1, expected), expected)
    if value["kind"] == "structural":
        return {"status": "fail", "value": value}
    if value["kind"] in ("non_finite", "empty"):
        return {"status": "error", "value": value}
    return {"status": "pass", "value": value, "numeric_is_a_record": True}


def update_classes(model, snap, grads, device) -> dict[str, Any]:
    """One AdamW step from the given (normal) gradients, from the comparison-start state: grad None, an all-zero grad
    (weight decay only) and a gradient update told apart on the context parameters. No backward. The caller's model is
    back at the comparison-start state afterwards."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.config import fixed_training_contract

    gx.restore(model, snap)
    for name, parameter in model.named_parameters():
        g = grads[name]
        parameter.grad = None if g is None else g.to(device)
    before = {n: p.detach().to("cpu").clone() for n, p in model.named_parameters() if n.startswith("s519_context.")}
    optimizer = fx.make_optimizer(model)
    optimizer.step()
    lr, wd = (fixed_training_contract()["optimizer"][k] for k in ("lr", "weight_decay"))
    classes: dict[str, list[str]] = {"grad_none": [], "grad_zero_decay_only": [], "grad_update": []}
    consistent = True
    parameters = dict(model.named_parameters())
    for name, old in before.items():
        new = parameters[name].detach().to("cpu")
        g = grads[name]
        if g is None:
            classes["grad_none"].append(name)
            consistent &= torch.equal(new, old)
        elif not bool((g != 0).any()):
            classes["grad_zero_decay_only"].append(name)
            consistent &= bool(torch.allclose(new, old * (1 - lr * wd), rtol=1e-6, atol=0.0))
        else:
            classes["grad_update"].append(name)
    model.zero_grad(set_to_none=True)
    gx.restore(model, snap)
    return {"status": "pass" if consistent else "fail", "consistent": bool(consistent),
            "counts": {k: len(v) for k, v in classes.items()}, "examples": {k: v[:3] for k, v in classes.items()}}


def manual_staging(holder: dict[str, Any]) -> dict[str, Any]:
    """V-GRAD-3: the normal R1 logits (saved in the normal trial) against forward_video without gradients."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    ctx = holder["ctx"]
    fx.seed_verification_rng()
    gx.restore(ctx["model"], ctx["snap"])
    with torch.no_grad():
        production = ctx["model"].forward_video([ctx["first_window"]], use_checkpoint=False)
    comparison = vc.compare_forward([t.detach().to("cpu") for t in production], holder["normal_stash"]["logits"][0])
    return {"status": comparison["status"], "comparison": comparison}


def branch_norms(holder: dict[str, Any]) -> dict[str, Any]:
    """V-GRAD-3: the three branch norms of the normal Q1. A record: a zero token branch is not a failure."""
    norms = holder["ctx"].get("first_q_branch_norms")
    if not norms or not all(math.isfinite(v) for v in norms.values()):
        return {"status": "error", "norms": None if not norms else {k: str(v) for k, v in norms.items()}}
    return {"status": "pass", "norms": norms}


def r_retained_stage(holder, values, progress, device) -> None:
    retained: dict[str, Any] = {}
    values["retained"] = retained
    if holder["ctx"]["cid"].startswith("V-GRAD-2:"):
        retained["all_parameters"] = retained_all_parameters_r(holder)


def p_retained_stage(holder, values, progress, device) -> None:
    ctx = holder["ctx"]
    retained: dict[str, Any] = {}
    values["retained"] = retained
    if ctx["cid"].startswith("V-GRAD-2:"):
        retained["all_parameters"] = retained_all_parameters_p(holder)
        retained["update_classes"] = update_classes(ctx["model"], ctx["snap"], holder["qs"][0], device)
    if ctx["cid"].startswith("V-GRAD-3:"):
        retained["branch_norms"] = branch_norms(holder)
        retained["manual_staging_equals_forward_video"] = manual_staging(holder)


# ---- one condition (the gates and stop rules of the reference check, without its design stages) ---------------------


def run_condition(cid: str, out: dict[str, Any], gate: dict[str, Any], extra_stages: tuple) -> None:
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    import s5_19_v2_reference_backward as rb

    stages: dict[str, Any] = {}
    values: dict[str, Any] = {"condition": cid, "stages": stages, "u0_gate": gate}
    out.update(values=values, valid=False, state="partial")
    if not gate["met"]:
        for name in ("setup", "U2_U3") + tuple(name for name, _fn in extra_stages):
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

        def recording(sizes, seed, dev):           # the windows the condition really uses
            windows = original(sizes, seed, dev)
            videos.append({"sizes": list(sizes), "seed": seed})
            return windows
        gx.gpu_video = recording
        try:
            ctx = build_condition(cid, device)
        finally:
            gx.gpu_video = original
        if ctx["kind"] == "sa3":
            ctx["snap"] = gx.snapshot(ctx["model"])
            source, window = "the SA3 staging, first window", ctx["first_window"]
        elif ctx["kind"] == "vid1":
            source, window = "video A (measured loss), window 1", ctx["video"][0]
        else:
            source, window = "the condition's video, window 1", ctx["video"][0]
        values["videos_built"] = videos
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
        reset()
        record.update(calls_in_one_forward=calls, captured={k: len(v) for k, v in captured.items()})
        for kind in OPS:
            record["ops"][kind] = rows = []
            for index, args in enumerate(captured[kind]):
                progress.update(op=kind, call=index)
                row: dict[str, Any] = {"call": index}
                rows.append(row)                       # registered before it runs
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

    plan: list[tuple[str, Callable[[], Any]]] = [("setup", setup), ("U2_U3", u2_u3)]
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
    finish(out, values, {name: st["state"] for name, st in stages.items()}, progress)


def u0_gate(which: str, run_id: str) -> dict[str, Any]:
    """The U0 line of this run, read back from the saved records; its exit code is never used for this."""
    path = os.environ.get(RECORDS_ENV)
    if not path:
        return {"met": False, "reason": f"{RECORDS_ENV} is not set", "line_sha256": None}
    lines, _ = vc.read_lines(Path(path))
    matches = [line for line in lines if isinstance(line, dict) and line.get("target") == which]
    if len(matches) != 1:
        return {"met": False, "reason": f"{which}: {len(matches)} lines", "line_sha256": None}
    return {"which": which, **u0_line_gate(matches[0], which, run_id)}


def apply_d1() -> dict[str, Any]:
    """D1 in this process; a read-back that differs stops here (spec A4 P2: an error, recorded as an exception)."""
    import torch

    before = actual_config()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    after = actual_config()
    mismatched = sorted(k for k, v in D1_CONFIG.items() if after.get(k) != v)
    if mismatched:
        raise RuntimeError(f"determinism setting not in effect: {mismatched}")
    return {"variant": "D1", "before_apply": before, "at_start": after}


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


def run_target(target: str, run_id: str, srcs: dict[str, str]) -> int:
    """One target, one line on the original stdout. Exit 0 = a valid completed process, 3 = anything else (spec B6.0);
    the state of the case is not in the exit code."""
    if target not in TARGETS:
        raise SystemExit(f"{target} is not a G target")
    ACTIVE["sources"] = srcs
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": target, "status": "diagnostic",
                            "g_rules_version": vc.G_RULES_VERSION, "reasons": [], "valid": False, "state": "exception",
                            "values": {}, "config": {}, "candidates": dict(vc.G_CANDIDATES),
                            "source_sha256": dict(srcs)}
    BUDGET.update(passes=0, limit=expected_passes(target))
    try:
        line["runtime"] = _runtime()
        if target == "U0-R" or target.startswith("R:"):
            line["config"] = apply_d1()
        else:
            line["config"] = {"at_start": check_default_config()}
        if target in ("U0-R", "U0-P"):
            u0(line)
        elif target.startswith("FIX:"):
            fix_run(target.split(":")[-1], line)
        else:
            side, cid = target.split(":", 1)
            stages = ((("normal", r_normal_stage), ("negatives", r_negatives_stage), ("retained", r_retained_stage))
                      if side == "R" else
                      (("normal", p_normal_stage), ("h1", p_h1_stage), ("negatives", p_negatives_stage),
                       ("retained", p_retained_stage)))
            run_condition(cid, line, u0_gate("U0-R" if side == "R" else "U0-P", run_id), stages)
        line["config"]["after"] = actual_config()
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
    line["passes"] = {"counted": BUDGET["passes"], "expected": expected_passes(target)}
    if target.startswith(("R:", "P:")):
        line["case"] = case_state(line)
    try:
        text = json.dumps(line, sort_keys=True, allow_nan=False, default=str)
    except ValueError as error:
        text = json.dumps({k: line[k] for k in ("schema", "run_id", "target", "status")} | {
            "valid": False, "state": "not_standard_json", "reasons": [str(error)[:300]]}, sort_keys=True)
    saved = json.loads(text)
    stream.write(text + "\n")
    stream.close()
    return 0 if saved.get("valid") is True and saved.get("state") == "completed" else 3


# ---- the records: consistency apart from the measurement (spec B6). No torch below this line. --------------------------


def u0_line_gate(line: dict[str, Any] | None, which: str, run_id: str | None) -> dict[str, Any]:
    if not line:
        return {"met": False, "line_sha256": None}
    v = line.get("values") or {}
    config = (line.get("config") or {}).get("at_start") or {}
    met = (line.get("schema") == SCHEMA and line.get("run_id") == run_id and line.get("valid") is True
           and line.get("state") == "completed" and v.get("candidate_conditions_met") is True
           and sorted(v.get("unit_verified_ops") or []) == sorted(OPS)
           and all(config.get(k) == val for k, val in config_wanted(which).items()))
    return {"met": met, "line_sha256": line_sha256(line)}


STAGE_STATES = ("completed", "not_run", "gate_not_met", "unverified_op_used") + ERROR_STAGE_STATES
DETECTION_TESTS = ("detected", "missed", "not_evaluated", "error")
ROW_STATES = ("started", "completed", "error", "not_applicable")
GR_STATUSES = ("pass", "needs_review", "fail", "error")
CHECK_STATUSES = ("pass", "fail", "error")
GP_CHECKS = {"parameters": ("forward_F",), "sr2": ("forward_F", "state_E"),
             "vid1": ("forward_F_A", "sensitivity", "group_denominator"), "sa3": ("branch_sum_production",)}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _gr_outcome_saved(comparison: dict[str, Any]) -> str:
    """gr_outcome from what the row saved."""
    status = comparison.get("status")
    if status == "error":
        return "error"
    if status == "fail" and comparison.get("target_unit_failed") is True:
        return "numeric_fail"
    return status if status in ("pass", "needs_review") else "fail_not_on_target"


def _injection_attributed(row: dict[str, Any]) -> bool:
    """The injection really happened, from its saved log (spec A2.6). n1g changes a fixed parameter: no call to count."""
    name, logs, windows = row.get("negative"), row.get("logs"), row.get("windows")
    if name == "n1g":
        return True
    if not isinstance(logs, list) or len(logs) != 3 or type(windows) is not int:
        return False
    if name == "T4":
        return all(isinstance(log, list) and len(log) == windows and all(
            w.get("calls") == 2 and w.get("first_unchanged") is True and w.get("injections") == 1 for w in log)
            for log in logs)
    return all(s.get("calls") == windows for s in logs)


def _expected_injected(side: str, row: dict[str, Any], gr_ok: bool, gp: dict[str, Any]) -> dict[str, Any]:
    size, effective = row.get("size"), row.get("effective_values")
    effective_ok = isinstance(effective, list) and bool(effective) and all(vc.effective_ok(e, size) for e in effective)
    realised = (row.get("realised_change") or {}).get("value")
    prerequisites = {"injection_attributed": _injection_attributed(row), "effective_size": effective_ok,
                     "realised_change_defined": realised is not None,
                     "realised_change_nonzero": realised is not None and realised > 0}
    if side == "R":
        outcome = _gr_outcome_saved(row.get("comparison") or {})
        prerequisites["normal_control"] = gr_ok
        return {"negative_outcome": outcome, **vc.classify_detection(
            error="comparison_error" if outcome == "error" else None, prerequisites=prerequisites,
            evidence=outcome == "numeric_fail")}
    dp = row.get("gp") or {}
    met = vc.d_p1_met(dp.get("value"), gp.get("threshold"))
    prerequisites.update(normal_control=gp.get("normal_checks_pass"), d_p2=gp.get("d_p2"),
                         negative_value_defined=dp.get("value") is not None)
    return {"negative_outcome": "numeric_fail" if met else "pass",
            **vc.classify_detection(error=dp.get("error"), prerequisites=prerequisites, evidence=met)}


def _expected_adp3(side: str, row: dict[str, Any], gr_ok: bool, gp: dict[str, Any]) -> dict[str, Any]:
    calls, windows = row.get("calls"), row.get("windows")
    attributed = type(calls) is int and type(windows) is int and calls > windows
    base = {"normal_control": gr_ok} if side == "R" else {"normal_control": gp.get("normal_checks_pass"),
                                                          "d_p2": gp.get("d_p2")}
    if row.get("negative_outcome") == "error":
        return {"negative_outcome": "error", "detection_test": "error",
                "reason": row.get("reason") if _text(row.get("reason")) else "error_without_a_reason"}
    if row.get("forward_finite") is not True:
        return {"negative_outcome": "error", "detection_test": "error", "reason": "forward_not_recorded_finite"}
    if row.get("exception") is not None:
        return {"negative_outcome": "expected_checkpoint_error", **vc.classify_detection(
            error=None, prerequisites={**base, "injection_attributed": attributed}, evidence=True)}
    realised = (row.get("realised_change") or {}).get("value")
    gradient = {**base, "injection_attributed": attributed, "realised_change_defined": realised is not None,
                "realised_change_nonzero": realised is not None and realised > 0}
    if side == "R":
        outcome = _gr_outcome_saved(row.get("comparison") or {})
        return {"negative_outcome": outcome, **vc.classify_detection(
            error="comparison_error" if outcome == "error" else None, prerequisites=gradient,
            evidence=outcome == "numeric_fail")}
    dp = row.get("gp") or {}
    met = vc.d_p1_met(dp.get("value"), gp.get("threshold"))
    gradient_ok = all(v is True for v in gradient.values()) and met
    logit = row.get("logits_max_abs")
    logits_ok = all(v is True for v in base.values()) and attributed and _number(logit) and vc.logits_detected(logit)
    outcome = "numeric_fail" if gradient_ok else "logits_detected" if logits_ok else "pass"
    return {"negative_outcome": outcome, **vc.classify_detection(
        error=dp.get("error"), prerequisites={**base, "injection_attributed": attributed},
        evidence=gradient_ok or logits_ok)}


def negative_expected(target: str, row: dict[str, Any], values: dict[str, Any]) -> dict[str, Any] | None:
    """What a finished negative must say, from the evidence it saved and the normal control of its line (spec A2.4,
    A2.6). No tensor is recomputed: this checks the classification against its own grounds. None: unknown negative."""
    side = target.split(":", 1)[0]
    name = str(row.get("negative"))
    gr_ok = (values.get("gr_normal") or {}).get("status") == "pass"
    gp = values.get("gp") or {}
    if name.startswith("T3:"):
        if row.get("target") is None:
            return {"negative_outcome": None, **vc.classify_detection(error=None, prerequisites={"valid_target": None},
                                                                      evidence=False)}
        outcome = _gr_outcome_saved(row.get("comparison") or {})
        return {"negative_outcome": outcome, **vc.classify_detection(
            error="comparison_error" if outcome == "error" else None,
            prerequisites={"normal_control": gr_ok, "effective_size": vc.effective_ok(row.get("effective"),
                                                                                      row.get("size"))},
            evidence=outcome == "numeric_fail")}
    if name == "GP:global_systematic":
        dp = row.get("gp") or {}
        met = vc.d_p1_met(dp.get("value"), gp.get("threshold"))
        return {"negative_outcome": "numeric_fail" if met else "pass", **vc.classify_detection(
            error=dp.get("error"),
            prerequisites={"normal_control": gp.get("normal_checks_pass"), "d_p2": gp.get("d_p2"),
                           "effective_size": vc.effective_ok(row.get("effective"), row.get("size")),
                           "negative_value_defined": dp.get("value") is not None}, evidence=met)}
    if name in ("T4", "N1", "N2", "n1g"):
        return _expected_injected(side, row, gr_ok, gp)
    if name == "N3":
        outcome = _gr_outcome_saved(row.get("comparison") or {})
        calls = row.get("calls") or {}
        realised = row.get("realised_change") or {}
        return {"negative_outcome": outcome, **vc.n3_detection(
            comparison_outcome=outcome, normal_control=gr_ok,
            attributed=calls.get("N3") == [3, 3, 3] and calls.get("N3c") == [3, 3, 3],
            realised_n3=(realised.get("N3") or {}).get("value"), realised_n3c=(realised.get("N3c") or {}).get("value"))}
    if name == "V-ADP-3:stale_list":
        return _expected_adp3(side, row, gr_ok, gp)
    state_e_ok = ((gp.get("checks") or {}).get("state_E") or {}).get("status") == "pass"
    if name == "n1":
        detected = row.get("states_differ") is True
        return {"negative_outcome": "numeric_fail" if detected else "pass", **vc.classify_detection(
            error=None, prerequisites={"normal_control": state_e_ok,
                                       "effective_size": vc.effective_ok(row.get("effective"), N1G_SIZE)},
            evidence=detected)}
    if name == "n2":
        detected = (row.get("rng_checks") or {}).get("torch_cpu") is False
        return {"negative_outcome": "numeric_fail" if detected else "pass", **vc.classify_detection(
            error=None, prerequisites={"normal_control": state_e_ok,
                                       "pre_state_differs": row.get("pre_state_differs")}, evidence=detected)}
    return None


def _negative_problems(target: str, row: dict[str, Any], values: dict[str, Any]) -> list[str]:
    """Spec B6.2: the value range of a negative row, and its classification against its saved grounds."""
    negative = row.get("id")
    state = row.get("state")
    if state not in ROW_STATES:
        return [f"negative_state:{negative}"]
    if state in ("not_applicable", "started"):
        return []
    test = row.get("detection_test")
    if test not in DETECTION_TESTS:
        return [f"negative_test_value:{negative}"]
    if state == "error":
        return [] if test == "error" and _text(row.get("reason")) else [f"negative_error_row:{negative}"]
    if negative != negative_id(row.get("negative"), row.get("size")):
        return [f"negative_id:{negative}"]
    want = negative_expected(target, row, values)
    if want is None:
        return [f"negative_unknown_kind:{negative}"]
    out = []
    if test != want["detection_test"] or row.get("reason") != want.get("reason"):
        out.append(f"negative_classification:{negative}")
    if row.get("negative_outcome") != want["negative_outcome"]:
        out.append(f"negative_outcome:{negative}")
    if "ratio_met" in want and row.get("ratio_met") != want["ratio_met"]:
        out.append(f"negative_ratio:{negative}")
    if isinstance(row.get("comparison"), dict) and row["comparison"].get("status") not in GR_STATUSES:
        out.append(f"negative_comparison_status:{negative}")
    dp = row.get("gp")
    if isinstance(dp, dict) and "error" not in dp:
        threshold = (values.get("gp") or {}).get("threshold")
        if dp.get("threshold") != threshold or dp.get("met") is not vc.d_p1_met(dp.get("value"), threshold):
            out.append(f"negative_gp_contradiction:{negative}")
    return out


def _normal_problems(target: str, values: dict[str, Any]) -> list[str]:
    """The normal trial that completed: its passes, hashes and identities (spec B6.2)."""
    normal = values.get("normal") or {}
    out: list[str] = []
    vid = target.split(":")[1]
    for key in ("expected_sha256", "expected_sorted_sha256", "family_sha256", "snap_sha256", "content_sha256"):
        if not _text(normal.get(key)):
            out.append(f"normal_{key}")
    for key in ("expected_count", "family_count"):
        if type(normal.get(key)) is not int or normal[key] <= 0:
            out.append(f"normal_{key}")
    if FAMILY[vid] != "context" and normal.get("family_sha256") != normal.get("expected_sha256"):
        out.append("normal_family_is_not_the_expected_set")
    if not normal.get("groups"):
        out.append("normal_groups")
    fixture = normal.get("fixture_manifest_sha256")
    if (vid == "V-SR-2") is not _text(fixture):
        out.append("normal_fixture_manifest")
    log = normal.get("hashes")
    entry = log[0] if isinstance(log, list) and len(log) == 1 and isinstance(log[0], dict) else {}
    passes = entry.get("passes") if isinstance(entry.get("passes"), list) else []
    if (entry.get("state") != "completed" or entry.get("completed_passes") != len(ORDER)
            or normal.get("trial_state") != "completed" or normal.get("completed_passes") != len(ORDER)
            or [p.get("side") for p in passes] != list(ORDER) or any(p.get("state") != "completed" for p in passes)):
        return out + ["normal_trial_incomplete"]
    hashes = [p.get("hashes") for p in passes]
    if not all(isinstance(h, dict) and h for h in hashes):
        return out + ["normal_pass_hash_missing"]
    keys_measured = ("grad_keys" in ((values.get("gr_normal") or {}).get("structural") or ())
                     or ((values.get("gp") or {}).get("normal_comparison") or {}).get("reason") == "grad_keys")
    if not keys_measured and any(len(h) != normal.get("expected_count")   # else the comparison's own fail (spec A2.2)
                                 or json_sha256(sorted(h)) != normal.get("expected_sorted_sha256") for h in hashes):
        out.append("normal_pass_hash_names")
    r_hashes = [h for h, side in zip(hashes, ORDER) if side == "R"]
    q_hashes = [h for h, side in zip(hashes, ORDER) if side == "Q"]
    if normal.get("R_not_identical") != not_identical(r_hashes) or normal.get("Q_not_identical") != not_identical(q_hashes):
        out.append("normal_not_identical_contradiction")
    if target.startswith("R:") and normal.get("W1") is not (not not_identical(r_hashes) and not not_identical(q_hashes)):
        out.append("normal_W1_contradiction")
    return out


def _gr_normal_problems(target: str, values: dict[str, Any]) -> list[str]:
    gr = values.get("gr_normal") or {}
    status = gr.get("status")
    if status not in GR_STATUSES:
        return ["gr_normal_status"]
    structural, numeric, failing = gr.get("structural"), gr.get("numeric"), gr.get("failing_units")
    if not all(isinstance(x, list) for x in (structural, numeric, failing)):
        return ["gr_normal_fields"]
    units = gr.get("units") if isinstance(gr.get("units"), dict) else {}
    whole = units.get("whole")
    sa3 = target.split(":")[1] == "V-GRAD-3"
    if status == "pass":
        if structural or numeric or failing:
            return ["gr_normal_pass_with_reasons"]
        if sa3:
            peak = gr.get("channel_max")
            if not _number(whole) or whole > vc.B_TOL or (peak is not None and (not _number(peak) or peak > vc.B_TOL)):
                return ["gr_normal_pass_over_b_tol"]
        elif whole != 0.0:
            return ["gr_normal_pass_not_exact"]
    elif status == "needs_review":
        if sa3 or structural or failing or not _number(whole) or whole > vc.R_REVIEW:
            return ["gr_normal_needs_review_contradiction"]
    elif status == "fail":
        if not (structural or failing):
            return ["gr_normal_fail_without_a_reason"]
    elif not (structural or numeric):
        return ["gr_normal_error_without_a_reason"]
    return []


def _gp_problems(target: str, values: dict[str, Any]) -> list[str]:
    """The G-P normal check that completed, against its saved noise, normal difference and threshold (spec A2.3)."""
    gp = values.get("gp") or {}
    vid = target.split(":")[1]
    checks = gp.get("checks") if isinstance(gp.get("checks"), dict) else {}
    out: list[str] = []
    if sorted(checks) != sorted(GP_CHECKS[KIND[vid]]):
        out.append("gp_checks_names")
    statuses = [c.get("status") if isinstance(c, dict) else None for c in checks.values()]
    if any(s not in CHECK_STATUSES for s in statuses):
        out.append("gp_check_status")
    normal = gp.get("normal_comparison") if isinstance(gp.get("normal_comparison"), dict) else {}
    kind = normal.get("kind")
    if kind not in ("defined", "both_zero", "undefined", "structural"):
        out.append("gp_normal_comparison_kind")
    if kind == "structural":
        statuses = statuses + ["fail"]
    wanted = vc.worst_status([s for s in statuses if s in CHECK_STATUSES]) if statuses else "pass"
    if gp.get("normal_checks_status") != wanted or gp.get("normal_checks_pass") is not (
            bool(statuses) and all(s == "pass" for s in statuses) or not statuses):
        out.append("gp_normal_checks_contradiction")
    noises = []
    for key in ("noise_R", "noise_Q"):
        noise = gp.get(key) if isinstance(gp.get(key), dict) else {}
        noises.append(noise)
        if noise.get("state") == "defined":
            pairs = noise.get("pairs")
            if not (isinstance(pairs, list) and len(pairs) == 3 and all(_number(p) for p in pairs)
                    and noise.get("value") == max(pairs)):
                out.append(f"gp_{key}")
        elif noise.get("state") != "undefined":
            out.append(f"gp_{key}")
    state, reason, d_p2 = gp.get("state"), gp.get("reason"), gp.get("d_p2")
    if any(n.get("state") == "undefined" for n in noises):
        wanted_state = ("inconclusive", "noise_undefined", None)
    else:
        noise_value = max((n.get("value") for n in noises if _number(n.get("value"))), default=None)
        threshold = gp.get("threshold")
        if noise_value is None or gp.get("noise") != noise_value or threshold != vc.dp_threshold(noise_value):
            return out + ["gp_threshold"]
        value = normal.get("value")
        if value is None:
            wanted_state = ("inconclusive", "normal_comparison_undefined", None)
        elif not _number(value):
            return out + ["gp_normal_value"]
        elif vc.d_p2_met(value, threshold):
            wanted_state = ("measured", None, True)
        else:
            wanted_state = ("inconclusive", "production_normal_comparison_deviates", False)
    if (state, reason, d_p2) != wanted_state:
        out.append("gp_d_p2_contradiction")
    return out


def _w2_problems(target: str, values: dict[str, Any]) -> list[str]:
    """W2 stops nothing, so a flag hidden here would hide a review item: recomputed from the saved distances."""
    w2 = values.get("w2") or {}
    rows = w2.get("rows") if isinstance(w2.get("rows"), dict) else {}
    cid = target.split(":", 1)[1]
    want_units = {"whole"} | (set() if cid.startswith("V-GRAD-3:") else set((values.get("normal") or {}).get("groups")
                                                                            or ()))
    out: list[str] = []
    review, undefined = [], []
    for side in ("R", "Q"):
        units = rows.get(side) if isinstance(rows.get(side), dict) else {}
        if set(units) != want_units:
            out.append("w2_units")
        for unit, row in units.items():
            state = row.get("state")
            if state == "undefined":
                undefined.append(f"{side}:{unit}")
                if row.get("h4_review") is not None or row.get("ratio") is not None:
                    out.append("w2_undefined_contradiction")
                continue
            across, within = row.get("across_max"), row.get("within_max")
            if state not in ("met", "not_met_needs_investigation") or not (_number(across) and _number(within)):
                out.append("w2_row")
                continue
            met = across == 0 if within == 0 else across <= vc.W2_FACTOR * within
            if (state == "met") is not met or row.get("h4_review") is not (not met) or type(
                    row.get("n_production")) is not int or row.get("ratio") != (across / within if within > 0 else None):
                out.append("w2_row_contradiction")
            if not met:
                review.append(f"{side}:{unit}")
    if sorted(w2.get("h4_review_units") or []) != sorted(review):
        out.append("w2_review_units")
    if sorted(w2.get("undefined_units") or []) != sorted(undefined):
        out.append("w2_undefined_units")
    return sorted(set(out))


def _retained_problems(target: str, values: dict[str, Any]) -> list[str]:
    """The stage retained that completed: every expected result, its status against its own record (spec A3.4)."""
    side, cid = target.split(":", 1)
    retained = values.get("retained")
    if not isinstance(retained, dict):
        return ["retained_missing"]
    keys = RETAINED_KEYS.get((side, cid.split(":")[0]), ())
    out = [f"retained_key:{key}" for key in sorted(set(keys) ^ set(retained))]
    for key in keys:
        row = retained.get(key)
        if not isinstance(row, dict) or row.get("status") not in CHECK_STATUSES:
            out.append(f"retained_status:{key}")
            continue
        status = row["status"]
        if key == "all_parameters":
            if row.get("reason") == "grad_keys":
                want = "fail"
            elif side == "R":
                comparison = row.get("comparison") or {}
                want = ("error" if comparison.get("status") == "error" else
                        "fail" if STRUCTURAL_RETAINED & set(comparison.get("structural") or ()) else
                        "pass" if comparison.get("status") in GR_STATUSES else None)
            else:
                kind = (row.get("value") or {}).get("kind")
                want = ("fail" if kind == "structural" else "error" if kind in ("non_finite", "empty") else
                        "pass" if kind in ("defined", "both_zero", "undefined") else None)
        elif key == "update_classes":
            want = {True: "pass", False: "fail"}.get(row.get("consistent")) if isinstance(row.get("counts"), dict) else None
        elif key == "manual_staging_equals_forward_video":
            want = (row.get("comparison") or {}).get("status")
        else:
            norms = row.get("norms")
            want = "pass" if isinstance(norms, dict) and sorted(norms) == ["sa4", "skip", "token"] and all(
                _number(v) for v in norms.values()) else "error"
        if status != want:
            out.append(f"retained_contradiction:{key}")
    return out


def _reference_problems(cid: str, values: dict[str, Any], run_id: str | None, source_digest: str) -> list[str]:
    """The H1 reference of the R line. `manifest` is the saved body: the manifest file without `tensors`, identified by
    `body_sha256`; `manifest_sha256` identifies the file itself and is never compared with the body (spec B6.2)."""
    reference = values.get("h1_reference")
    if reference is None:
        return []
    body = reference.get("manifest") if isinstance(reference, dict) else None
    if not isinstance(body, dict):
        return ["h1_reference_body_missing"]
    out: list[str] = []
    if not _text(reference.get("manifest_sha256")) or not _text(body.get("file_sha256")):
        out.append("h1_reference_file_sha256")
    if reference.get("body_sha256") != json_sha256(body):
        out.append("h1_reference_body_sha256")
    normal = values.get("normal") or {}
    for key, want in (("condition", cid), ("run_id", run_id), ("source_sha256", source_digest)):
        if body.get(key) != want:
            out.append(f"h1_reference_{key}")
    for key in ("expected_sha256", "family_sha256", "snap_sha256", "content_sha256", "fixture_manifest_sha256"):
        if body.get(key) != normal.get(key):
            out.append(f"h1_reference_{key}")
    config = body.get("config") if isinstance(body.get("config"), dict) else {}
    if any(config.get(k) != v for k, v in D1_CONFIG.items()):
        out.append("h1_reference_config")
    log = normal.get("hashes")
    passes = log[0].get("passes") if isinstance(log, list) and log and isinstance(log[0], dict) else None
    if not (isinstance(passes, list) and len(passes) >= 2 and body.get("tensors_sha256") == json_sha256(
            {"R1": passes[0].get("hashes"), "Q1": passes[1].get("hashes")})):
        out.append("h1_reference_tensors")
    return out


def _fix_problems(preset: str, line: dict[str, Any], run_id: str | None, source_digest: str) -> list[str]:
    """A FIX line that completed: the saved manifest is the content of the file its hash names (spec B6.2)."""
    values = line.get("values") or {}
    manifest = values.get("manifest")
    if not isinstance(manifest, dict) or not _text(values.get("manifest_sha256")):
        return ["fixture_manifest"]
    out: list[str] = []
    text = json.dumps(manifest, sort_keys=True).encode("utf-8")
    if hashlib.sha256(text).hexdigest() != values["manifest_sha256"]:
        out.append("fixture_manifest_body")
    for key, want in (("preset", preset), ("run_id", run_id), ("source_sha256", source_digest)):
        if manifest.get(key) != want:
            out.append(f"fixture_manifest_{key}")
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    if any(config.get(k) != v for k, v in DEFAULT_CONFIG.items()):
        out.append("fixture_manifest_config")
    for key in ("captured_sha256", "checkpoint_sha256", "run_json_sha256"):
        if not _text(manifest.get(key)):
            out.append(f"fixture_manifest_{key}")
    if not manifest.get("inputs") or not manifest.get("input_files_sha256"):
        out.append("fixture_manifest_inputs")
    return out


def _sanitized(target: str, line: dict[str, Any], flag: Callable[[str, str], None]) -> dict[str, Any]:
    """A field of the wrong type is a record problem, and is then treated as absent."""
    clean = dict(line)
    for key in ("passes", "config"):
        if key in clean and not isinstance(clean[key], dict):
            flag(target, f"{key}_not_an_object")
            del clean[key]
    values = clean.get("values")
    if not isinstance(values, dict):
        flag(target, "values_not_an_object")
        clean["values"] = {}
        return clean
    values = dict(values)
    for key in ("stages", "measurement", "u0_gate", "normal", "gr_normal", "h1_reference", "gp", "h1", "w2", "retained"):
        if key in values and not isinstance(values[key], dict):
            flag(target, f"{key}_not_an_object")
            del values[key]
    stages = values.get("stages")
    if isinstance(stages, dict):
        for name, stage in list(stages.items()):
            if not isinstance(stage, dict) or stage.get("state") not in STAGE_STATES:
                flag(target, f"stage_state:{name}")
                stages = {k: v for k, v in stages.items() if k != name}
        values["stages"] = stages
    if "negatives" in values:
        rows = values["negatives"] if isinstance(values["negatives"], list) else []
        if not isinstance(values["negatives"], list):
            flag(target, "negatives_not_a_list")
        for row in rows:
            if not isinstance(row, dict):
                flag(target, "negative_not_an_object")
        values["negatives"] = [row for row in rows if isinstance(row, dict)]
    clean["values"] = values
    return clean


def _config_problems(target: str, line: dict[str, Any], *, require_unchanged: bool) -> list[str]:
    config = line.get("config") or {}
    at_start = config.get("at_start")
    out = []
    if not isinstance(at_start, dict) or any(at_start.get(k) != v for k, v in config_wanted(target).items()):
        out.append("config_at_start")
    if require_unchanged and config.get("unchanged") is not True:
        out.append("config_unchanged")
    return out


def _stage_evidence(target: str, stage: str, values: dict[str, Any]) -> list[str]:
    """What a stage that completed must have left (spec B6.2)."""
    side, cid = target.split(":", 1)
    vid = cid.split(":")[0]
    missing: list[str] = []

    def need(ok: Any, name: str) -> None:
        if not ok:
            missing.append(f"evidence:{stage}:{name}")
    normal = values.get("normal") or {}
    if stage == "setup":
        need(values.get("capture_window"), "capture_window")
        need(values.get("videos_built"), "videos_built")
    elif stage == "U2_U3":
        record = values.get("U2_U3") or {}
        need((record.get("forward_maintained") or {}).get("met") is True, "forward_maintained")
        verified = record.get("verified_ops")
        need(isinstance(verified, list) and verified and set(verified) <= set(OPS), "verified_ops")
        need(not record.get("not_accepted_ops"), "not_accepted_ops")
    elif stage == "normal":
        need(normal.get("state") == "completed", "normal")
        missing += _normal_problems(target, values)
        if side == "R":
            need(normal.get("W1") is True, "W1")
            need(values.get("h1_reference"), "h1_reference")
            missing += _gr_normal_problems(target, values)
        else:
            missing += _gp_problems(target, values)
    elif stage == "h1":
        h1 = values.get("h1") or {}
        need(h1.get("judged") is True and h1.get("met") is True, "h1_met")
        need(values.get("w2"), "w2")
    elif stage == "retained":
        missing += _retained_problems(target, values)
    return missing


def _h1_problems(target: str, values: dict[str, Any], r_values: dict[str, Any]) -> list[str]:
    """Spec B6.2: what the H1 record claims against its own rows and the R line. A gate that was consistently not met
    or not judged is no problem here: it stays a measurement result."""
    cid = target.split(":", 1)[1]
    stage = (values.get("stages") or {}).get("h1")
    if not stage or stage.get("state") == "not_run":
        return []
    h1 = values.get("h1")
    state = stage.get("state")
    if state == "started":
        return ["h1_stage_started"] if h1 is None else []
    if not isinstance(h1, dict):
        return ["h1_record_missing"]
    if h1.get("judged") is not True:
        if state == "completed":
            return ["h1_completed_not_judged"]
        if state == "gate_not_met" and h1.get("reason") not in ("h1_reference_missing", "h1_reference_mismatch"):
            return ["h1_not_judged_without_reason"]
        if h1.get("reason") == "h1_reference_mismatch" and not h1.get("mismatched"):
            return ["h1_mismatch_without_a_list"]
        return []
    out = []
    want_units = {"whole"} | (set() if cid.startswith("V-GRAD-3:") else set((values.get("normal") or {}).get("groups")
                                                                            or ()))
    rows = h1.get("rows") if isinstance(h1.get("rows"), dict) else {}
    if set(rows) != {f"{side}:{unit}" for side in ("R", "Q") for unit in want_units}:
        out.append("h1_rows")
    if h1.get("limit") != vc.H1_LIMIT:
        out.append("h1_limit")
    recomputed = []
    for row in rows.values():
        peak, undefined = row.get("max"), row.get("undefined")
        met = undefined is False and isinstance(peak, (int, float)) and peak <= vc.H1_LIMIT
        recomputed.append(met)
        if row.get("met") is not met:
            out.append("h1_row_contradiction")
    if bool(rows) and h1.get("met") is not all(recomputed):
        out.append("h1_met_contradiction")
    reference = (r_values.get("h1_reference") or {}).get("manifest_sha256")
    if not h1.get("manifest_sha256") or h1.get("manifest_sha256") != reference:
        out.append("h1_manifest")
    # Equal hash strings are not enough: the body R saved must be the one P read, and describe P's own record too.
    saved = r_values.get("h1_reference") or {}
    if not h1.get("body_sha256") or h1.get("body_sha256") != saved.get("body_sha256"):
        out.append("h1_body_sha256")
    r_normal, p_normal = r_values.get("normal") or {}, values.get("normal") or {}
    body = saved.get("manifest") if isinstance(saved.get("manifest"), dict) else {}
    for key in ("expected_sha256", "family_sha256", "snap_sha256", "content_sha256", "fixture_manifest_sha256"):
        if r_normal.get(key) != p_normal.get(key) or body.get(key) != p_normal.get(key):
            out.append(f"h1_{key}")
    if sorted(r_normal.get("groups") or []) != sorted(p_normal.get("groups") or []):
        out.append("h1_groups")
    if state == "completed" and h1.get("met") is not True:
        out.append("h1_completed_not_met")
    if state == "gate_not_met" and h1.get("met") is not False:
        out.append("h1_stopped_but_met")
    return sorted(set(out))


def _state_problems(target: str, line: dict[str, Any]) -> list[str]:
    """The required evidence of each state of the line (spec B6.2)."""
    state, values = line.get("state"), line.get("values") or {}
    stages = values.get("stages") if isinstance(values.get("stages"), dict) else {}
    plan = plan_of(target)
    passes = line.get("passes") if isinstance(line.get("passes"), dict) else {}
    counted, limit = passes.get("counted"), expected_passes(target)
    measurement = values.get("measurement") if isinstance(values.get("measurement"), dict) else {}
    out: list[str] = []
    if type(counted) is not int:
        return ["passes_missing"]
    is_condition = target.startswith(("R:", "P:"))
    if line.get("valid") is not (state == "completed"):
        out.append("valid_state")
    if state == "completed":
        out += _config_problems(target, line, require_unchanged=True)
        if counted != limit:
            out.append("passes_not_the_fixed_number")
        if plan:
            if any((st.get("state") if isinstance(st, dict) else None) != "completed" for st in stages.values()):
                out.append("completed_with_stage_not_completed")
            if any((stages.get(name) or {}).get("state") != "completed" for name in plan):
                out.append("completed_with_stage_not_completed")
            if measurement.get("all_gates_met") is not True:
                out.append("completed_without_measurement")
        if is_condition:
            for name in plan:
                out += _stage_evidence(target, name, values)
    elif state in ("gate_not_met", "partial"):
        out += _config_problems(target, line, require_unchanged=True)
        stopped, stop_state = measurement.get("stopped_at"), measurement.get("stop_state")
        if "progress_at_stop" not in values:
            out.append("progress_at_stop")
        if not plan or (stopped not in plan and stopped != "final_sync"):
            out.append("stopped_at")
        else:
            index = plan.index(stopped) if stopped in plan else len(plan)
            if any((stages.get(name) or {}).get("state") != "completed" for name in plan[:index]):
                out.append("stage_before_the_stop_not_completed")
            if any((stages.get(name) or {}).get("state") != "not_run" for name in plan[index + 1:]):
                out.append("stage_after_the_stop_ran")
            stage = stages.get(stopped) or {}
            if stage.get("state") != stop_state or stop_state in (None, "completed", "not_run"):
                out.append("stop_state")
            if not stage.get("reason") and stop_state != "started":
                out.append("stop_reason")
            if is_condition:
                for name in plan[:index]:
                    out += _stage_evidence(target, name, values)
        any_gate = "gate_not_met" in {st.get("state") for st in stages.values()}
        if (state == "gate_not_met") is not any_gate:
            out.append("line_state_against_stages")
        over = counted > limit and not (counted == limit + 1 and stop_state == "budget_exceeded")
        if over:
            out.append("passes_over_budget")
    elif state == "not_run_u0_gate":
        out += _config_problems(target, line, require_unchanged=True)
        if not is_condition or (values.get("u0_gate") or {}).get("met") is not False:
            out.append("not_run_without_an_unmet_gate")
        if counted != 0 or values.get("negatives") or values.get("normal"):
            out.append("not_run_with_measurements")
        if any(st.get("state") != "not_run" for st in stages.values()) or not stages:
            out.append("not_run_with_stage_run")
    elif state == "config_changed":
        out += _config_problems(target, line, require_unchanged=False)
        config = line.get("config") or {}
        if config.get("unchanged") is not False or "after" not in config:
            out.append("config_changed_without_record")
        if counted > limit:
            out.append("passes_over_budget")
    elif state == "exception":
        if not line.get("reasons"):
            out.append("exception_without_reason")
        if counted > limit:
            out.append("passes_over_budget")
    else:
        out.append(f"state_not_standard:{state}")
    return out


def _stop_of(line: dict[str, Any]) -> str:
    measurement = (line.get("values") or {}).get("measurement") or {}
    return str(measurement.get("stopped_at") or line.get("state"))


def _u0_measurement(line: dict[str, Any] | None, gate: dict[str, Any]) -> str:
    if gate["met"]:
        return "met"
    if not line:
        return "missing"
    if line.get("state") == "exception":
        return "error"
    stop = ((line.get("values") or {}).get("measurement") or {}).get("stop_state")
    if stop in ERROR_STAGE_STATES:
        return "error"
    return "not_met"


def _fix_measurement(line: dict[str, Any] | None) -> str:
    if not line:
        return "missing"
    return {"completed": "completed", "exception": "error"}.get(str(line.get("state")), "not_completed")


def _review_of(cid: str, r_line: dict[str, Any], p_line: dict[str, Any]) -> dict[str, Any]:
    """H4 and the margin of B_TOL: listed for the acceptance review; they change no state (spec A5.3)."""
    pv, rv = p_line.get("values") or {}, r_line.get("values") or {}
    w2 = pv.get("w2")
    review: dict[str, Any] = {"h4": "not_measured", "w2_undefined_units": "not_measured", "branch_sum": None}
    if isinstance(w2, dict):
        rows = w2.get("rows") if isinstance(w2.get("rows"), dict) else {}
        review["h4"] = [{"path": side, "unit": unit, "ratio": row.get("ratio"), "n_production": row.get("n_production")}
                        for side, units in sorted(rows.items()) for unit, row in sorted(units.items())
                        if row.get("h4_review")]
        review["w2_undefined_units"] = w2.get("undefined_units") or []
    if cid.startswith("V-GRAD-3:"):
        normal = rv.get("gr_normal")
        if not isinstance(normal, dict) or "units" not in normal:
            review["branch_sum"] = "not_measured"
        else:
            whole, peak = normal["units"].get("whole"), normal.get("channel_max")
            review["branch_sum"] = {"whole": whole, "channel_max": peak, "above_margin": any(
                v is not None and v > vc.B_MARGIN_REVIEW for v in (whole, peak))}
    return review


def _detection_tests(target: str, line: dict[str, Any], adopted: bool, why: list[str]) -> dict[str, Any]:
    """Required and record-only negatives of one line, by id. Never run or not adopted stays not_evaluated with its
    reason; it is never detected (spec B6.2)."""
    rows = (line.get("values") or {}).get("negatives") or []
    required: dict[str, Any] = {}
    record_only: dict[str, Any] = {}
    for negative, info in expected_negatives(target).items():
        matches = [row for row in rows if isinstance(row, dict) and row.get("id") == negative]
        row = matches[0] if len(matches) == 1 else None
        if info["record_only"]:
            record_only[negative] = None if row is None else {
                "detection_test": row.get("detection_test"), "reason": row.get("reason"),
                "effect": vc.record_only_effect(row), "auxiliary": row.get("auxiliary"),
                "value": (row.get("gp") or {}).get("value")}
            continue
        if info["not_applicable"]:
            required[negative] = {"detection_test": "not_applicable"}
        elif row is None:
            required[negative] = {"detection_test": "not_evaluated", "reason": f"not_run:{_stop_of(line)}"}
        elif adopted:
            required[negative] = {"detection_test": row.get("detection_test") or "not_evaluated",
                                  "reason": row.get("reason")}
        else:
            required[negative] = {"detection_test": "error" if row.get("detection_test") == "error" else "not_evaluated",
                                  "reason": f"not_adopted:{','.join(why)}", "measured": row.get("detection_test")}
    return {"required": required, "record_only": record_only}


def evaluate_g_records(lines: list, calls: list, run_id: str | None, srcs: dict[str, str],
                       read_problems: list | None = None) -> dict[str, Any]:
    """The whole G evaluation as a pure function of the saved lines. `problems` holds what is wrong with the RECORDS;
    `conditions` and `measurement` hold what was measured, where the records can be used."""
    problems: list[str] = list(read_problems or [])
    line_problems: dict[str, list[str]] = {}
    common_problems: list[str] = list(read_problems or [])

    def flag(target: str, text: str) -> None:
        problems.append(f"{target}:{text}")
        line_problems.setdefault(target, []).append(text)

    def flag_common(text: str) -> None:
        problems.append(text)
        common_problems.append(text)

    def checked(target: str, fn: Callable, *args, default: Any = None) -> Any:
        """A record so malformed that a check cannot read it is a record problem, never a crash of the summary."""
        try:
            return fn(*args)
        except Exception as error:  # noqa: BLE001
            flag(target, f"malformed_record:{getattr(fn, '__name__', 'check')}:{type(error).__name__}")
            return default

    good: dict[str, dict[str, Any]] = {}
    raw_sha256: dict[str, str] = {}
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            flag_common(f"line{number}:not_an_object")
            continue
        target = line.get("target")
        if not (isinstance(target, str) and target in TARGETS):
            flag_common(f"line{number}:target_invalid")
            continue
        if target in good:
            flag(target, "duplicated_line")
            continue
        raw_sha256[target] = line_sha256(line)
        line = _sanitized(target, line, flag)
        good[target] = line
        for key, want in (("schema", SCHEMA), ("run_id", run_id), ("status", "diagnostic"),
                          ("g_rules_version", vc.G_RULES_VERSION)):
            if line.get(key) != want:
                flag(target, key)
        if line.get("candidates") != vc.G_CANDIDATES:
            flag(target, "candidates")
        if line.get("source_sha256") != dict(srcs):
            flag(target, "source")
        for text in checked(target, _state_problems, target, line, default=[]):
            flag(target, text)
    for target in TARGETS:
        if target not in good:
            flag(target, "missing_line")
    order = [line.get("target") for line in lines if isinstance(line, dict)]
    if order != [t for t in TARGETS if t in order]:
        flag_common("order")
    covered = 0
    for number, call in enumerate(calls, start=1):
        where = f"invocation{number}"
        if not isinstance(call, dict) or any(type(call.get(k)) is not int for k in ("line_start", "line_end",
                                                                                    "exit_code")):
            flag_common(f"{where}:malformed")
            continue
        start, end = call["line_start"], call["line_end"]
        if start != covered or end != start + 1 or end > len(lines):
            flag_common(f"{where}:line_range")
            covered = max(covered, end)
            continue
        covered = end
        line = lines[start]
        if not (isinstance(call.get("target"), str) and isinstance(line, dict) and line.get("target") == call["target"]):
            flag_common(f"{where}:target")
        elif call["exit_code"] != (0 if line.get("valid") is True and line.get("state") == "completed" else 3):
            flag(call["target"], "exit_code")
    if covered != len(lines):
        flag_common("lines_outside_any_invocation")
    gates = {w: u0_line_gate(good.get(w), w, run_id) for w in ("U0-R", "U0-P")}
    for which, gate in gates.items():
        line = good.get(which)
        if line and line.get("state") == "completed" and not gate["met"]:
            flag(which, "u0_completed_but_gate_not_met")
        if line and line.get("state") in ("gate_not_met", "partial") and not (
                (line.get("values") or {}).get("candidate_conditions_met") is False):
            flag(which, "u0_stopped_without_the_condition_recorded")
    fixtures: dict[str, Any] = {}
    fix_states: dict[str, str] = {}
    source_digest = json_sha256(dict(srcs))
    for preset in vc.V2_CASES["V-SR-2"]:
        target = f"FIX:V-SR-2:{preset}"
        line = good.get(target) or {}
        values = line.get("values") or {}
        fixtures[preset] = values.get("manifest_sha256")
        fix_states[preset] = _fix_measurement(good.get(target))
        if line.get("state") == "completed":
            for text in checked(target, _fix_problems, preset, line, run_id, source_digest, default=[]):
                flag(target, text)
    conditions: dict[str, Any] = {}
    negatives_not_run = 0
    for cid in CONDITIONS:
        vid, preset = cid.split(":")
        r_t, p_t = f"R:{cid}", f"P:{cid}"
        for side, target in (("R", r_t), ("P", p_t)):
            line = good.get(target)
            if not line:
                continue
            values = line.get("values") or {}
            which = f"U0-{side}"
            if line.get("state") != "exception":
                gate = values.get("u0_gate") or {}
                if gate.get("met") is not gates[which]["met"]:
                    flag(target, "u0_gate_inconsistent")
                elif good.get(which) and gate.get("line_sha256") != gates[which]["line_sha256"]:
                    flag(target, "u0_line_sha256")
                if gates[which]["met"] and line.get("state") == "not_run_u0_gate":
                    flag(target, "not_run_though_u0_met")
                if not gates[which]["met"] and line.get("state") not in ("not_run_u0_gate", "config_changed"):
                    flag(target, "ran_though_u0_not_met")
            if line.get("case") != checked(target, case_state, line):
                flag(target, "case_inconsistent")
            if vid == "V-SR-2" and (values.get("normal") or {}).get("state") == "completed":
                used = (values.get("normal") or {}).get("fixture_manifest_sha256")
                if not used or used != fixtures.get(preset):
                    flag(target, "fixture_mismatch")
            expected = expected_negatives(target)
            rows = values.get("negatives") or []
            ids = [row.get("id") if isinstance(row, dict) else None for row in rows]
            for duplicate in sorted({i for i in ids if ids.count(i) > 1}, key=str):
                flag(target, f"negative_duplicated:{duplicate}")
            for unknown in sorted({i for i in ids if i not in expected}, key=str):
                flag(target, f"negative_unknown:{unknown}")
            for row in rows:
                if not isinstance(row, dict) or row.get("id") not in expected:
                    continue
                info = expected[row["id"]]
                if (row.get("state") == "not_applicable") is not info["not_applicable"]:
                    flag(target, f"negative_not_applicable:{row['id']}")
                for text in checked(target, _negative_problems, target, row, values, default=[]):
                    flag(target, text)
            if line.get("state") == "completed":
                for missing in [i for i in expected if i not in ids]:
                    flag(target, f"negative_missing:{missing}")
                for row in rows:
                    if isinstance(row, dict) and row.get("state") not in ("completed", "not_applicable"):
                        flag(target, f"negative_not_finished:{row.get('id')}")
        r_line, p_line = good.get(r_t) or {}, good.get(p_t) or {}
        rv, pv = r_line.get("values") or {}, p_line.get("values") or {}
        for text in checked(r_t, _reference_problems, cid, rv, run_id, source_digest, default=[]):
            flag(r_t, text)
        for text in checked(p_t, _h1_problems, p_t, pv, rv, default=[]):
            flag(p_t, text)
        if pv.get("w2") is not None:
            for text in checked(p_t, _w2_problems, p_t, pv, default=[]):
                flag(p_t, text)
        fix_t = f"FIX:V-SR-2:{preset}" if vid == "V-SR-2" else None
        involved = [t for t in (r_t, p_t, fix_t, "U0-R", "U0-P") if t]
        record_problems = [f"{t}:{text}" for t in involved for text in line_problems.get(t, [])] + list(common_problems)
        h1 = pv.get("h1") or {}
        h1_ok = h1.get("judged") is True and h1.get("met") is True and not line_problems.get(p_t)
        r_complete = r_line.get("state") == "completed"
        p_complete = p_line.get("state") == "completed"
        fix_ok = fix_t is None or fix_states[preset] == "completed"
        why = [name for name, ok in (("R_not_completed", r_complete), ("P_not_completed", p_complete),
                                     ("h1_not_met", h1_ok), ("fixture", fix_ok),
                                     ("record_problem", not record_problems)) if not ok]
        empty_tests = {"required": {}, "record_only": {}}
        r_tests = checked(r_t, _detection_tests, r_t, r_line, not why, why, default=empty_tests)
        p_why = [name for name in why if name in ("P_not_completed", "fixture", "record_problem")]
        p_tests = checked(p_t, _detection_tests, p_t, p_line, not p_why, p_why, default=empty_tests)
        record_problems = [f"{t}:{text}" for t in involved for text in line_problems.get(t, [])] + list(common_problems)
        statuses: list[str] = []
        reasons: list[str] = []
        for side, line in (("R", r_line), ("P", p_line)):
            case = line.get("case") if isinstance(line.get("case"), dict) else {}
            if case.get("status") in vc.STATUSES:
                statuses.append(case["status"])
            reasons += [f"{side}:{r}" for r in case.get("reasons") or []]
        if not h1_ok:
            statuses.append("inconclusive")
            reasons.append(f"h1_not_met:{h1.get('reason') or ('judged' if h1.get('judged') else 'not_judged')}")
        for side in ("R", "P"):
            state = _u0_measurement(good.get(f"U0-{side}"), gates[f"U0-{side}"])
            if state == "error":
                statuses.append("error")
                reasons.append(f"u0_error:U0-{side}")
            elif state == "not_met":
                statuses.append("inconclusive")
                reasons.append(f"u0_gate_not_met:U0-{side}")
        if fix_t:
            if fix_states[preset] == "error":
                statuses.append("error")
                reasons.append("fix_error")
            elif fix_states[preset] == "not_completed":
                statuses.append("inconclusive")
                reasons.append("fix_not_completed")
        not_run_here = []
        for side, tests in (("R", r_tests), ("P", p_tests)):
            for negative, row in tests["required"].items():
                test = row["detection_test"]
                if test == "error" or test not in ("detected", "not_applicable", "missed", "not_evaluated"):
                    statuses.append("error")
                    reasons.append(f"negative:{side}:{negative}:{test}")
                elif test in ("missed", "not_evaluated"):
                    statuses.append("inconclusive")
                    reasons.append(f"negative:{side}:{negative}:{test}")
                    if str(row.get("reason", "")).startswith("not_run:"):
                        not_run_here.append(f"{side}:{negative}")
        negatives_not_run += len(not_run_here)
        if record_problems:
            statuses.append("error")
            reasons = [f"g_record_problem:{text}" for text in record_problems] + reasons
        status = vc.worst_status(statuses) if statuses else "error"
        conditions[cid] = {
            "status": status, "reasons": reasons, "record_problems": record_problems,
            "condition": {"status": status, "reasons": reasons, "u0": {s: _u0_measurement(
                good.get(f"U0-{s}"), gates[f"U0-{s}"]) for s in ("R", "P")},
                "fix": fix_states[preset] if fix_t else None,
                "h1": {"judged": h1.get("judged"), "met": h1.get("met"), "reason": h1.get("reason")},
                "stopped": {side: None if line.get("state") == "completed" else {
                    "state": line.get("state"), "stopped_at": _stop_of(line),
                    "stop_state": ((line.get("values") or {}).get("measurement") or {}).get("stop_state")}
                    for side, line in (("R", r_line), ("P", p_line))},
                "not_run_negatives": not_run_here, "R_negatives_adopted": not why},
            "detection_tests": {"R": r_tests, "P": p_tests},
            "retained": {side: (line.get("values") or {}).get("retained", "not_run")
                         for side, line in (("R", r_line), ("P", p_line))},
            "review": checked(p_t, _review_of, cid, r_line, p_line,
                              default={"h4": "not_measured", "w2_undefined_units": "not_measured", "branch_sum": None}),
            "lines": {"R": raw_sha256.get(r_t), "P": raw_sha256.get(p_t),
                      "U0-R": gates["U0-R"]["line_sha256"], "U0-P": gates["U0-P"]["line_sha256"],
                      **({"FIX": raw_sha256.get(fix_t)} if fix_t else {})},
        }
    states: dict[str, int] = {}
    for row in conditions.values():
        states[row["status"]] = states.get(row["status"], 0) + 1
    h1_counts = {"met": 0, "not_met": 0, "not_judged": 0}
    for row in conditions.values():
        h1 = row["condition"]["h1"]
        h1_counts["not_judged" if h1["judged"] is not True else "met" if h1["met"] is True else "not_met"] += 1
    measurement = {
        "u0": {w: _u0_measurement(good.get(w), gates[w]) for w in gates}, "fix": fix_states, "h1": h1_counts,
        "stopped": [{"target": t, "state": line.get("state"), "stopped_at": _stop_of(line)}
                    for t, line in good.items() if line.get("state") != "completed"],
        "required_negatives_not_run": negatives_not_run, "conditions": states,
        "logical_passes": {"fixed": sum(expected_passes(t) for t in TARGETS),
                           "counted": sum((line.get("passes") or {}).get("counted") if type(
                               (line.get("passes") or {}).get("counted")) is int else 0 for line in good.values())}}
    return {"ok": not problems, "problems": problems[:200], "problem_count": len(problems),
            "conditions": conditions, "measurement": measurement}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, default=str)


def case_evidence(cid: str, evaluation: dict[str, Any], records_sha256: str | None,
                  invocations_sha256: str | None) -> dict[str, Any]:
    row = evaluation["conditions"][cid]
    return {"g_records_sha256": records_sha256, "g_invocations_sha256": invocations_sha256, "lines": row["lines"],
            "g_rules_version": vc.G_RULES_VERSION, "candidates": dict(vc.G_CANDIDATES),
            "record_problems": row["record_problems"], "condition": row["condition"],
            "detection_tests": row["detection_tests"], "retained": row["retained"], "review": row["review"]}


def case_outcome(cid: str, evaluation: dict[str, Any], records_sha256: str | None,
                 invocations_sha256: str | None) -> dict[str, Any]:
    """The result of a G case, fixed from the records only."""
    row = evaluation["conditions"][cid]
    return {"status": row["status"], "reasons": [str(r) for r in row["reasons"]],
            "values": {"g_evidence": case_evidence(cid, evaluation, records_sha256, invocations_sha256)}}


def _load_records(records: Path | str | None, invocations: Path | str | None, run_id: str | None,
                  srcs: dict[str, str]) -> tuple[dict[str, Any], str | None, str | None, int]:
    read_problems: list[str] = []
    if not records or not invocations:
        return (evaluate_g_records([], [], run_id, srcs, ["g_record_paths_not_given"]), None, None, 0)
    lines, line_problems = vc.read_lines(Path(records))
    calls, call_problems = vc.read_lines(Path(invocations))
    read_problems += [f"g_records:{p}" for p in line_problems] + [f"g_invocations:{p}" for p in call_problems]
    return (evaluate_g_records(lines, calls, run_id, srcs, read_problems), file_sha256(Path(records)),
            file_sha256(Path(invocations)), len(lines) + len(calls))


_CASE_CACHE: dict[str, Any] = {}


def finalize_case(verification_id: str, condition: str) -> dict[str, Any]:
    """A G case in the verification-ID process: no GPU and no measurement; everything comes from the saved records."""
    if "evaluation" not in _CASE_CACHE:
        if ACTIVE["sources"] is None:
            raise RuntimeError("the V2 source record was not given to the G path")
        _CASE_CACHE["evaluation"] = _load_records(os.environ.get(RECORDS_ENV), os.environ.get(INVOCATIONS_ENV),
                                                  os.environ.get(RUN_ID_ENV), ACTIVE["sources"])[:3]
    evaluation, records_sha, invocations_sha = _CASE_CACHE["evaluation"]
    return case_outcome(f"{verification_id}:{condition}", evaluation, records_sha, invocations_sha)


def review_required(evaluation: dict[str, Any]) -> dict[str, Any]:
    h4, margin, not_measured, undefined = [], [], [], []
    for cid, row in evaluation["conditions"].items():
        review = row["review"]
        if review["h4"] == "not_measured":
            not_measured.append(cid)
        else:
            h4 += [{"case": cid, **item} for item in review["h4"]]
            if review["w2_undefined_units"]:
                undefined.append({"case": cid, "units": review["w2_undefined_units"]})
        if review["branch_sum"] == "not_measured":
            not_measured.append(cid)
        elif review["branch_sum"] and review["branch_sum"]["above_margin"]:
            margin.append({"case": cid, "whole": review["branch_sum"]["whole"],
                           "channel_max": review["branch_sum"]["channel_max"]})
    return {"h4": h4, "b_tol_margin": margin, "w2_undefined": undefined, "not_measured": sorted(set(not_measured)),
            "meaning": "listed for the acceptance review of the management chat; changes no state and no exit code. "
                       "all_required_pass=true is not the acceptance"}


def recheck_summary(summary: dict[str, Any], results: Path | str, records: Path | str | None,
                    invocations: Path | str | None, run_id: str | None, srcs: dict[str, str]) -> dict[str, Any]:
    """Spec B6.4, after vc.summarize: the files against every G case, the records evaluated again, every G case against
    that evaluation. `g_evidence.ok` is about the records; the verdict stays with all_required_pass."""
    evaluation, records_sha, invocations_sha, written = _load_records(records, invocations, run_id, srcs)
    case_lines = {}
    for line in vc.read_lines(Path(results))[0]:
        if isinstance(line, dict) and line.get("id") in evaluation["conditions"]:
            case_lines.setdefault(line["id"], []).append(line)
    # A gate failed before any G target started: nothing was claimed, every G case is not_run (spec B4).
    not_started = bool(records) and bool(invocations) and written == 0 and Path(records).is_file() and Path(
        invocations).is_file() and all(
        len(case_lines.get(cid, [])) == 1 and case_lines[cid][0].get("status") == "not_run" for cid in CONDITIONS)
    out = dict(summary)
    if not_started:
        out["g_evidence"] = {"ok": True, "problems": [], "records_sha256": records_sha,
                             "invocations_sha256": invocations_sha, "measurement": {"not_started": True}}
        out["review_required"] = {"h4": [], "b_tol_margin": [], "w2_undefined": [], "not_measured": list(CONDITIONS),
                                  "meaning": "no G target started"}
        return out
    problems = list(evaluation["problems"])
    for cid in CONDITIONS:
        rows = case_lines.get(cid, [])
        if len(rows) != 1:
            problems.append(f"case:{cid}:{len(rows)}_lines")
            continue
        line = rows[0]
        want = case_outcome(cid, evaluation, records_sha, invocations_sha)
        saved = (line.get("values") or {}).get("g_evidence")
        if not isinstance(saved, dict):
            problems.append(f"case:{cid}:no_g_evidence")
            continue
        if saved.get("g_records_sha256") != records_sha or saved.get("g_invocations_sha256") != invocations_sha:
            problems.append(f"case:{cid}:g_files_sha256")
        if line.get("status") != want["status"]:
            problems.append(f"case:{cid}:status_{line.get('status')}_recomputed_{want['status']}")
        if line.get("reasons") != want["reasons"]:
            problems.append(f"case:{cid}:reasons")
        if _canonical(saved) != _canonical(want["values"]["g_evidence"]):
            problems.append(f"case:{cid}:g_evidence")
    ok = not problems
    out["g_evidence"] = {"ok": ok, "problems": problems[:200], "problem_count": len(problems),
                         "records_sha256": records_sha, "invocations_sha256": invocations_sha,
                         "measurement": evaluation["measurement"],
                         "meaning": "ok = the G records are consistent with each other and with the cases; it says "
                                    "nothing about the gates or the verdict (measurement, all_required_pass)"}
    out["review_required"] = review_required(evaluation)
    if not ok:
        out["collection_complete"] = False
        out["all_required_pass"] = False
    return out


def summary_exit(summary: dict[str, Any]) -> int:
    if not summary["collection_complete"]:
        return 2
    return 0 if summary["all_required_pass"] else 4


assert len(CONDITIONS) == 41 and len(TARGETS) == 93
assert sum(expected_passes(t) for t in TARGETS) == 1214
