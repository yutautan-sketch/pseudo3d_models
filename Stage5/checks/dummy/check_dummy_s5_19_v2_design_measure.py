"""S5-19: design measurement for the revised G rule (report sections 64-69). RECORD ONLY.

Nothing here writes into, or changes, the V2 catalogue / results / summary or the diagnosis run, and nothing
here is a V2 pass or fail. It measures, on the V2 fixtures, how the candidate "repeat-difference based
comparison" (report 64.2, 66.2, 68) behaves: false alarms on empty comparisons, the real compared paths,
injected perturbations (random / systematic, global / local / parameter) and recompute-only input shifts. The
candidates (alpha x N_abs) are judged afterwards from the recorded distances; the summary applies the design
decision rule fixed before the measurement (report 66.3 as amended by 68.3 / 68.6). The values come from
synthetic point clouds and this implementation / environment and are not generalised (report 65.4).

Settings (report 68.1):  R = reference repeats (n_R = 5), Q = compared side (n_Q = 3), order R1,Q1,R2,Q2,R3,Q3,R4,R5
    S1-S3  V-GRAD-4 path  (C0, C1-3, C2-4)  R: no checkpoint   Q (T2): checkpoint            all parameters
    S4-S6  V-GRAD-2 path  (C1-2, C2-2, C1-4) R: no checkpoint  Q (T2): checkpoint (region A)  s519_context (all recorded)
    S7     V-GRAD-3 path  (C1-4)  R: SA3 gradient, all branches  Q (T2): (SA4 + skip) + token single branches
    S8-S9  V-VID-1 path   (C0, C2-1) R: A after B1, checkpoint  Q (T2): A after B2, checkpoint; T0: A after B1, none
    T1: Q on the R path (5 trials); T2: the real Q (3 trials); T3: perturbations added to T2 trial 1's Q (no extra
    GPU work); T4 (S1-S5): a recompute-only input shift eps in {1e-5, 1e-4, 1e-3} inside the checkpointed region.

    CONFIRM_S5_19_V2_DESIGN=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      bash checks/dummy/check_dummy_s5_19_v2_design_measure.sh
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

import check_dummy_s5_19_v2_noise_diag as diag  # noqa: E402  (accepted helpers: identity, groups, S7 staging)
import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_design_measure_v1"
RUN_ID_ENV = "S5_19_DESIGN_RUN_ID"
N_R, N_Q = 5, 3
ORDER = ("R", "Q", "R", "Q", "R", "Q", "R", "R")      # R1,Q1,R2,Q2,R3,Q3,R4,R5 (report 64.2)
T1_TRIALS, T2_TRIALS, T0_REPEATS = 5, 3, 5
T4_EPS = (1e-5, 1e-4, 1e-3)
ALPHAS = (1.25, 1.5, 2.0)
D_REQ, ALPHA_FOR_N_ABS, MARGINS = 1e-3, 1.5, (5, 3)
# Report 69.2-BC-R12: N_abs computed from the formula, never a rounded constant; the values used are recorded.
N_ABS = {f"m{m}": D_REQ / (m * math.sqrt(ALPHA_FOR_N_ABS ** 2 - 1.0)) for m in MARGINS}
CANDIDATES = [(alpha, key) for alpha in ALPHAS for key in N_ABS]
SEED_BASE = 20261027
SETTINGS: dict[str, dict[str, Any]] = {
    "S1": {"v2_case": "V-GRAD-4:C0", "kind": "parameters", "preset": "C0", "offset": 1, "family": "all", "t4": True},
    "S2": {"v2_case": "V-GRAD-4:C1-3", "kind": "parameters", "preset": "C1-3", "offset": 1, "family": "all", "t4": True},
    "S3": {"v2_case": "V-GRAD-4:C2-4", "kind": "parameters", "preset": "C2-4", "offset": 1, "family": "all", "t4": True},
    "S4": {"v2_case": "V-GRAD-2:C1-2", "kind": "parameters", "preset": "C1-2", "offset": 2, "family": "context",
           "t4": True},
    "S5": {"v2_case": "V-GRAD-2:C2-2", "kind": "parameters", "preset": "C2-2", "offset": 2, "family": "context",
           "t4": True},
    "S6": {"v2_case": "V-GRAD-2:C1-4", "kind": "parameters", "preset": "C1-4", "offset": 2, "family": "context",
           "t4": False},
    "S7": {"v2_case": "V-GRAD-3:C1-4", "kind": "sa3", "preset": "C1-4", "family": "sa3", "t4": False},
    "S8": {"v2_case": "V-VID-1:C0", "kind": "vid1", "preset": "C0", "family": "all", "t4": False},
    "S9": {"v2_case": "V-VID-1:C2-1", "kind": "vid1", "preset": "C2-1", "family": "all", "t4": False},
}
TYPES = {"all_parameters_checkpoint": ("S1", "S2", "S3"), "context_checkpoint": ("S4", "S5", "S6"),
         "sa3_branches": ("S7",), "video_separation": ("S8", "S9")}
POSITION1_CONTEXT = ("context_tokenizer", "context_block", "context_fusion")
# Perturbations (report 66.3, 68.2-68.5): type k -> sizes j (1-based).
PERTURBATIONS = {1: ("global_random", (2e-4, 5e-4, 1e-3)), 2: ("global_systematic", (2e-4, 5e-4, 1e-3)),
                 3: ("local_systematic", (1e-3, 1e-2)), 4: ("parameter_systematic", (1e-3, 1e-2))}
REQUIRED = (("global_systematic", 1e-3), ("local_systematic", 1e-3))   # report 68.3
EFFECTIVE_RANGE = (0.9, 1.1)
DESIGN_FILES = ("checks/dummy/check_dummy_s5_19_v2_design_measure.py",
                "checks/dummy/check_dummy_s5_19_v2_design_measure.sh") + diag.DIAG_FILES


def seed_for(setting: str, k: int, j: int, r: int) -> int:
    """Report 69.2-BC-R11: setting, type, size and repeat in separate digits (no collisions for s<=9, k<=9, j<=99,
    r<=99). Systematic perturbations use r = 0 for their single vector."""
    return SEED_BASE + int(setting[1:]) * 10_000_000 + k * 1_000_000 + j * 1_000 + r


def sources() -> dict[str, str]:
    names = list(DESIGN_FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in dict.fromkeys(names)}


# ---- gradient families and units ---------------------------------------------------------------------------


def family_names(grads, family: str) -> list[str]:
    if family == "sa3":
        return ["sa3"]
    if family == "context":
        return [n for n in grads if n.startswith("s519_context.")]
    return list(grads)


def units_of(names: list[str], family: str) -> dict[str, list[str]]:
    """The whole family and its module groups (report 64.4); S7 has only the SA3 tensor."""
    units: dict[str, list[str]] = {"whole": list(names)}
    if family != "sa3":
        for name in names:
            units.setdefault(diag.group_of(name), []).append(name)
    return units


def deterministic_units(setting: str) -> set[str]:
    """Fixed before the measurement (report 66.2): head and FP4 for parameter families, and the position-1 context."""
    spec = SETTINGS[setting]
    if spec["family"] != "all":
        return set()
    units = {"head", "decoder_FP4"}
    if spec["preset"] in ("C1-1", "C2-1"):
        units |= set(POSITION1_CONTEXT)
    return units


def _sq(tensor) -> float:
    return float(tensor.double().norm()) ** 2


def distance(a, b, names) -> dict[str, Any]:
    """Relative L2 difference of b against a over `names` (float64). None on one side is structural."""
    ref_sq = diff_sq = 0.0
    for name in names:
        x, y = a.get(name), b.get(name)
        if x is None and y is None:
            continue
        if x is None or y is None or tuple(x.shape) != tuple(y.shape):
            return {"value": None, "kind": "structural"}
        ref_sq += _sq(x)
        diff_sq += _sq(x.double() - y.double())
    return diag.relative(math.sqrt(diff_sq), math.sqrt(ref_sq))


def unit_stats(rs: list, qs: list, units: dict[str, list[str]]) -> dict[str, Any]:
    """w: the 10 pairs within R; q: the 3 pairs within Q; c: the 15 pairs R x Q (referenced to the first side)."""
    pairs_w = [(i, j) for i in range(len(rs)) for j in range(i + 1, len(rs))]
    pairs_q = [(i, j) for i in range(len(qs)) for j in range(i + 1, len(qs))]
    out = {}
    for unit, names in units.items():
        w = [distance(rs[i], rs[j], names) for i, j in pairs_w]
        q = [distance(qs[i], qs[j], names) for i, j in pairs_q]
        c = [distance(r, s, names) for r in rs for s in qs]
        out[unit] = {"w": [d["value"] for d in w], "q": [d["value"] for d in q], "c": [d["value"] for d in c],
                     "structural": any(d["kind"] == "structural" for d in w + q + c),
                     "undefined": any(d["value"] is None for d in w + q + c)}
    return out


def parameter_stats(rs: list, qs: list, names: list[str]) -> dict[str, list]:
    """Per parameter (record only, report 66.1-BC-R3): [max within R, max R x Q] of the relative difference."""
    out = {}
    for name in names:
        if rs[0].get(name) is None:
            continue
        w = [distance(rs[i], rs[j], [name])["value"] for i in range(len(rs)) for j in range(i + 1, len(rs))]
        c = [distance(r, s, [name])["value"] for r in rs for s in qs]
        out[name] = [max((v for v in w if v is not None), default=None), max((v for v in c if v is not None),
                                                                              default=None)]
    return out


def judge(stats: dict[str, Any], alpha: float, n_abs: float, determined: set[str]) -> dict[str, Any]:
    """One candidate on one comparison: per unit pass / fail / inconclusive, the worst wins (report 64.4, 66.1)."""
    units: dict[str, str] = {}
    for unit, st in stats.items():
        if st["structural"]:
            units[unit] = "fail"
        elif st["undefined"]:
            units[unit] = "inconclusive"
        elif unit in determined:
            # Fixed in advance as exact: a non-exact R is "to be reviewed", never relaxed on the spot (BC-R3).
            units[unit] = "inconclusive" if any(v != 0 for v in st["w"]) else (
                "fail" if any(v != 0 for v in st["c"]) else "pass")
        else:
            max_w = max(st["w"])
            if max_w > n_abs:
                units[unit] = "inconclusive"
            else:
                ok = max(st["c"]) <= alpha * max_w and statistics.median(st["c"]) <= alpha * statistics.median(st["w"])
                units[unit] = "pass" if ok else "fail"
    overall = "fail" if "fail" in units.values() else ("inconclusive" if "inconclusive" in units.values() else "pass")
    return {"overall": overall, "not_passing_units": sorted(u for u, s in units.items() if s != "pass")}


def evaluate(stats, determined) -> dict[str, Any]:
    return {f"a{alpha}_{key}": judge(stats, alpha, N_ABS[key], determined) for alpha, key in CANDIDATES}


# ---- passes for each setting kind (same fixtures as V2; report 68.1) -----------------------------------------


def build_setting(setting: str, device) -> dict[str, Any]:
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.loss import video_loss

    spec = SETTINGS[setting]
    if spec["kind"] == "parameters":
        model = gx.build_gpu(spec["preset"], device).train()
        gx.set_g_fixture(model)
        video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + spec["offset"], device)
        snap = gx.snapshot(model)

        def run(path: str):
            fx.seed_verification_rng()
            return gx.restored_pass(model, snap, video, use_checkpoint=(path == "Q"))["grads"]
        return {"model": model, "snap": snap, "video": video, "R": lambda: run("R"), "Q": lambda: run("Q")}
    if spec["kind"] == "vid1":
        model = gx.build_gpu(spec["preset"], device).train()
        gx.set_g_fixture(model)
        video_a = gx.gpu_video((9000, 12000), gx.S_INPUT + 11, device)
        video_b1 = gx.gpu_video((6000, 8000, 7000), gx.S_INPUT + 12, device)
        video_b2 = gx.gpu_video((15000,), gx.S_INPUT + 13, device)
        snap = gx.snapshot(model)

        def run(video_b, use_checkpoint: bool):
            fx.seed_verification_rng()
            gx.restore(model, snap)
            model.zero_grad(set_to_none=True)
            loss_b = video_loss(model.forward_video(video_b, use_checkpoint=use_checkpoint), video_b)
            logits_a = model.forward_video(video_a, use_checkpoint=use_checkpoint)
            loss_a = video_loss(logits_a, video_a)
            names, params = zip(*model.named_parameters())
            grads = torch.autograd.grad(loss_a.s_v, list(params), allow_unused=True)
            out = OrderedDict((n, None if g is None else g.detach().to("cpu")) for n, g in zip(names, grads))
            del loss_b, logits_a, loss_a, grads
            return out
        return {"model": model, "snap": snap, "R": lambda: run(video_b1, True), "Q": lambda: run(video_b2, True),
                "T0": lambda: run(video_b1, False)}
    # S7: V-GRAD-3's staging as accepted in the diagnosis (diag._setup_grad3); the snapshot comes after the identity
    # check because the V2 line of V-GRAD-3 records no comparison-start state.
    ctx = diag._setup_grad3(spec["preset"], device)

    def all_branches():
        fx.seed_verification_rng()
        gx.restore(ctx["model"], ctx["snap"])
        return ctx["branch"](("sa4", "skip", "token"))["grads"]

    def summed():
        fx.seed_verification_rng()
        gx.restore(ctx["model"], ctx["snap"])
        parts = [ctx["branch"]((name,))["grads"]["sa3"] for name in ("sa4", "skip", "token")]
        return OrderedDict([("sa3", (parts[0] + parts[1]) + parts[2])])   # float32, this order (report 68.1)
    ctx.update(R=all_branches, Q=summed)
    return ctx


class NonFiniteGradient(RuntimeError):
    """A gradient of a measured pass holds NaN / Inf (report 71.2-DESIGN-R1): an error, never an undefined value."""


def check_finite(grads, where: str) -> None:
    for name, tensor in grads.items():
        if tensor is not None and not bool(tensor.isfinite().all()):
            raise NonFiniteGradient(f"{where}: {name} is not finite")


def run_trial(ctx, q_path: str, progress: dict[str, Any]) -> tuple[list, list]:
    """One trial in the fixed order; every pass is checked for finiteness and counted in `progress` as it is done,
    so a failure inside the trial leaves how far it got (DESIGN-R2)."""
    rs, qs = [], []
    progress.update(r_done=0, q_done=0)
    for index, side in enumerate(ORDER):
        grads = ctx["R"]() if side == "R" else ctx[q_path]()
        check_finite(grads, f"{progress.get('trial')} pass {index + 1} ({side})")
        (rs if side == "R" else qs).append(grads)
        progress.update(r_done=len(rs), q_done=len(qs))
    return rs, qs


# ---- T3 perturbations (report 66.3, 68.2-68.5, 69.2-BC-R10) ------------------------------------------------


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
            groups.setdefault(diag.group_of(name), []).append(name)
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


def perturbation_results(setting, rs, qs, reference, names, family, units, determined,
                         results: dict[str, Any]) -> dict[str, Any]:
    """Writes into `results`, already registered by the caller (report 73.2-DESIGN-R2c): each perturbation is stored
    as soon as it is done, and the one in progress is named, so a later failure keeps the completed ones."""
    targets = choose_targets(reference, names, family, setting)
    whole = {"kind": "whole", "members": [n for n in names if reference.get(n) is not None]}
    results["targets"] = {k: (v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "members"})
                          for k, v in targets.items()}
    for k, (name, sizes) in PERTURBATIONS.items():
        for j, size in enumerate(sizes, start=1):
            key = f"{name}_{size:g}"
            results["in_progress"] = key
            if name in ("global_random", "global_systematic"):
                scope = whole
            elif name == "local_systematic":
                local = targets["local"]
                scope = None if local is None else ({"kind": "channel", **local} if family == "sa3"
                                                    else {"kind": "group", **local})
            else:
                parameter = targets["parameter"]
                if parameter == "not_applicable":
                    results[key] = {"state": "not_applicable"}
                    continue
                scope = None if parameter is None else {"kind": "parameter", "members": [parameter["name"]]}
            if scope is None:
                results[key] = {"state": "no_valid_target"}   # never a detection (BC-R10)
                continue
            perturbed, effective = [], []
            for r, q in enumerate(qs):
                seed = seed_for(setting, k, j, r if name == "global_random" else 0)
                error, target_norm = make_error(reference, names, scope, size, seed, family)
                q_new, eff = apply_error(q, error)
                perturbed.append(q_new)
                effective.append(eff / target_norm if target_norm > 0 else None)
            for r, q_new in enumerate(perturbed):
                check_finite(q_new, f"T3 {key} Q{r + 1}")
            valid = all(e is not None and EFFECTIVE_RANGE[0] * size <= e <= EFFECTIVE_RANGE[1] * size for e in effective)
            entry: dict[str, Any] = {"state": "valid" if valid else "invalid_effective_size", "size": size,
                                     "effective_relative": effective}
            if valid:
                stats = unit_stats(rs, perturbed, units)
                # The distances themselves are kept (report 71.2-DESIGN-R4), so a detection can be re-derived.
                entry.update(stats=stats, evaluation=evaluate(stats, determined))
                if scope["kind"] == "parameter":
                    target = scope["members"][0]
                    entry["target_parameter"] = {"name": target,
                                                 "stats": unit_stats(rs, perturbed, {"parameter": [target]})["parameter"],
                                                 "unperturbed": unit_stats(rs, qs, {"parameter": [target]})["parameter"]}
            results[key] = entry
    results["in_progress"] = None
    return results


# ---- T4: recompute-only input shift (report 66.3 T4) -------------------------------------------------------


def recompute_shift_trial(setting, ctx, eps, device, family, units, determined, names,
                          entry: dict[str, Any]) -> dict[str, Any]:
    """Inside the checkpointed region (C0: the whole window path, C1/C2: region A) the input features are shifted by
    a relative eps only when the region is called again for the same input (the recomputation in backward). Shapes and
    the number of saved tensors stay the same, so no CheckpointError is expected; one is recorded if it occurs.

    Per window and faulty pass (report 71.2-DESIGN-R3): the calls (first forward / recomputation), whether the first
    call received the input unchanged, the injections and their effective relative size. A pass where a window was
    not recomputed-and-shifted exactly once, or the effective size is outside 0.9..1.1 x eps, makes the condition
    invalid: an injection that did not happen is never counted as a measured gradient error.

    `entry` is registered by the caller before this starts and updated in place (report 73.2-DESIGN-R2a); the log of
    each faulty pass is attached to it before the pass runs and filled during the pass (DESIGN-R2b), so an OOM, a
    non-finite value, a CheckpointError or any other exception keeps the state, the counts and the logs so far."""
    import torch
    from torch.utils.checkpoint import CheckpointError

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    model = ctx["model"]
    preset = SETTINGS[setting]["preset"]
    j = T4_EPS.index(eps) + 1
    generator_seed = seed_for(setting, 5, j, 0)
    windows = len(ctx["video"])

    def shifted(x):
        generator = torch.Generator(device="cpu").manual_seed(generator_seed)
        noise = torch.randn(x.shape, generator=generator, dtype=torch.float64).to(device=x.device)
        return x + (noise * (eps * float(x.double().norm()) / float(noise.norm()))).to(x.dtype)

    def faulty_q(windows_log: list[dict[str, Any]]):
        by_input: dict[int, dict[str, Any]] = {}

        def record(x):
            window = by_input.get(id(x))
            if window is None:
                window = {"calls": 0, "first_unchanged": None, "injections": 0, "effective": []}
                by_input[id(x)] = window
                windows_log.append(window)        # visible in the saved entry from its first call on
            window["calls"] += 1
            if window["calls"] == 1:
                window["first_unchanged"] = True  # the first (forward) call gets x itself
                return x
            y = shifted(x)
            window["injections"] += 1
            window["effective"].append(float((y.double() - x.double()).norm()) / float(x.double().norm()))
            return y

        if preset == "C0":
            original = model._c0_window
            model._c0_window = lambda points, features: original(points, record(features))
        else:
            original = model.adapter.region_a
            model.adapter.region_a = lambda position, pos, x: original(position, pos, record(x))
        try:
            fx.seed_verification_rng()
            return gx.restored_pass(model, ctx["snap"], ctx["video"], use_checkpoint=True)["grads"]
        finally:
            if preset == "C0":
                del model._c0_window
            else:
                del model.adapter.region_a

    entry.update(eps=eps, state="partial", r_done=0, q_done=0, injection_logs=[])
    rs, qs = [], []
    try:
        for index, side in enumerate(ORDER):
            entry["pass_in_progress"] = index + 1
            if side == "R":
                grads = ctx["R"]()
            else:
                windows_log: list[dict[str, Any]] = []
                entry["injection_logs"].append(windows_log)   # attached before the pass runs (DESIGN-R2b)
                grads = faulty_q(windows_log)
                ok = len(windows_log) == windows and all(
                    w["calls"] == 2 and w["first_unchanged"] and w["injections"] == 1
                    and all(EFFECTIVE_RANGE[0] * eps <= e <= EFFECTIVE_RANGE[1] * eps for e in w["effective"])
                    for w in windows_log)
                if not ok:
                    entry.update(state="invalid_not_injected_as_planned", pass_index=index + 1)
                    return entry
            check_finite(grads, f"T4 eps {eps:g} pass {index + 1} ({side})")
            (rs if side == "R" else qs).append(grads)
            entry.update(r_done=len(rs), q_done=len(qs))
    except CheckpointError as error:
        entry.update(state="checkpoint_error", message=str(error)[:300])
        return entry
    except BaseException as error:
        state = "non_finite" if isinstance(error, NonFiniteGradient) else (
            "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "exception")
        entry.update(state=state, message=f"{type(error).__name__}: {error}"[:300])
        raise
    entry["pass_in_progress"] = "clean_checkpoint_run"
    clean = ctx["Q"]()
    check_finite(clean, f"T4 eps {eps:g} clean checkpoint run")
    stats = unit_stats(rs, qs, units)
    entry.update(state="completed", pass_in_progress=None, stats=stats, evaluation=evaluate(stats, determined),
                 realized_gradient_error=[distance(clean, q, names) for q in qs],
                 note="eps is the input shift; realized is the gradient error against a clean checkpointed run")
    return entry


# ---- one setting -------------------------------------------------------------------------------------------


def _stage(stages, name, fn):
    import torch

    try:
        value = fn()
    except Exception as error:  # noqa: BLE001 - recorded per stage
        oom = isinstance(error, torch.cuda.OutOfMemoryError)
        if oom:
            torch.cuda.empty_cache()
        state = "oom" if oom else ("non_finite" if isinstance(error, NonFiniteGradient) else "exception")
        stages[name] = {"state": state, "reason": f"{type(error).__name__}: {error}"[:300],
                        "traceback": traceback.format_exc()[-2000:]}
        return None
    stages[name] = {"state": "completed"}
    return value


def measure(setting: str, out: dict[str, Any]) -> None:
    """Fills `out` as it goes. The first stage that fails (OOM, exception, non-finite gradient, an invalid T4 injection)
    ends the setting (report 66.3 stop condition, 71.2-DESIGN-R2): later stages are recorded as not run, everything
    obtained before -- completed trials, the passes of the trial in progress, the completed eps conditions -- stays."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    spec = SETTINGS[setting]
    stages: dict[str, Any] = {}
    values: dict[str, Any] = {"setting": setting, "spec": {k: v for k, v in spec.items()}, "stages": stages,
                              "n_abs": N_ABS, "candidates": [f"a{a}_{k}" for a, k in CANDIDATES],
                              "count_note": "a 'pass' is one gradient of the compared object (report 68.4 / 69.2-"
                                            "BC-R13); window steps and checkpoint recomputations inside are not "
                                            "counted"}
    out.update(values=values, valid=False, state="partial")
    device = gx.require_cuda()
    fx.reset_content()
    fx.seed_verification_rng()
    ctx = _stage(stages, "setup", lambda: build_setting(setting, device))
    if ctx is None:
        out["state"] = "setup_failed"
        return
    values["v2_identity"] = diag.v2_identity(spec["v2_case"], fx.content_record())
    if not values["v2_identity"]["valid"]:
        values["fixture_content"] = fx.content_record()
        out["state"] = "identity_mismatch"
        return
    if spec["kind"] == "sa3":
        ctx["snap"] = gx.snapshot(ctx["model"])
    family = spec["family"]
    determined = deterministic_units(setting)
    values["deterministic_units_fixed"] = sorted(determined)
    trials: dict[str, list] = {"T1": [], "T2": []}
    progress: dict[str, Any] = {}
    values.update(trials=trials, progress=progress)
    first_t2: dict[str, Any] = {}
    names_box: dict[str, Any] = {}

    def run_kind(kind: str, count: int, q_path: str):
        for number in range(1, count + 1):
            progress.update(stage=kind, trial=f"{kind} trial {number}")
            rs, qs = run_trial(ctx, q_path, progress)
            names = family_names(rs[0], family)
            units = units_of(names, family)
            names_box.update(names=names, units=units)
            stats = unit_stats(rs, qs, units)
            record = {"stats": stats, "evaluation": evaluate(stats, determined)}
            if family != "sa3":
                record["parameters"] = parameter_stats(rs, qs, names)
            if spec["family"] == "context":
                all_units = units_of(family_names(rs[0], "all"), "all")
                record["all_parameters_record_only"] = evaluate(unit_stats(rs, qs, all_units), set())
            trials[kind].append(record)
            if kind == "T2" and not first_t2:
                first_t2.update(rs=rs, qs=qs)

    def t0():
        reps = []
        for index in range(T0_REPEATS):
            grads = ctx["T0"]()
            check_finite(grads, f"T0 pass {index + 1}")
            reps.append(grads)
            progress.update(stage="T0", t0_done=len(reps))
        units = units_of(family_names(reps[0], family), family)
        values["T0"] = {"within": {unit: [distance(reps[i], reps[j], names)["value"] for i in range(len(reps))
                                          for j in range(i + 1, len(reps))] for unit, names in units.items()},
                        "note": "checkpoint-free noise of the V2 noise path, record only (report 68.1)"}

    def t3():
        values["T3"] = {}   # registered first; filled perturbation by perturbation (DESIGN-R2c)
        perturbation_results(setting, first_t2["rs"], first_t2["qs"], first_t2["rs"][0], names_box["names"], family,
                             names_box["units"], determined, values["T3"])

    def t4():
        values["T4"] = []
        for eps in T4_EPS:
            progress.update(stage="T4", eps=eps)
            entry: dict[str, Any] = {"eps": eps, "state": "started"}
            values["T4"].append(entry)   # registered before the condition runs (DESIGN-R2a)
            recompute_shift_trial(setting, ctx, eps, device, family, names_box["units"], determined,
                                  names_box["names"], entry)
            if entry["state"] != "completed":
                raise RuntimeError(f"T4 eps {eps:g}: {entry['state']}")

    plan: list[tuple[str, Callable[[], Any]]] = [("T1", lambda: run_kind("T1", T1_TRIALS, "R")),
                                                 ("T2", lambda: run_kind("T2", T2_TRIALS, "Q"))]
    if "T0" in ctx:
        plan.append(("T0", t0))
    plan.append(("T3", t3))
    if spec["t4"]:
        plan.append(("T4", t4))
    for index, (name, fn) in enumerate(plan):
        _stage(stages, name, fn)
        if stages[name]["state"] != "completed":
            for later, _fn in plan[index + 1:]:
                stages[later] = {"state": "not_run", "reason": f"stopped after {name} ({stages[name]['state']})"}
            break
    values["fixture_content"] = fx.content_record()
    _stage(stages, "final_sync", lambda: torch.cuda.synchronize(device))
    complete = all(s["state"] == "completed" for s in stages.values()) \
        and len(trials["T1"]) == T1_TRIALS and len(trials["T2"]) == T2_TRIALS
    out.update(valid=complete, state="completed" if complete else "partial")


def mode_run(setting: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    if setting not in SETTINGS:
        raise SystemExit(f"{setting} is not a design setting")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": setting, "status": "diagnostic",
                            "reasons": [], "valid": False, "state": "exception", "values": {}}
    try:
        line["source_sha256"], line["runtime"] = sources(), diag._runtime()
        measure(setting, line)
    except BaseException as error:  # noqa: BLE001 - outside the stages: keep what was obtained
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


# ---- summary: collection, validity and the design decision (report 66.3 / 68.3 / 68.6) ----------------------


def decide(lines: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per type and candidate, "usable" only when every setting of the type: T1 5/5 pass, T2 3/3 pass, the required
    systematic perturbations valid and detected (fail), and no N_abs inconclusive in T1 / T2. Selection: smaller
    N_abs first, then smaller alpha; different choices across types go back to management."""
    order = sorted(CANDIDATES, key=lambda c: (N_ABS[c[1]], c[0]))
    decisions: dict[str, Any] = {}
    for type_name, settings in TYPES.items():
        rows = {}
        for alpha, key in order:
            name = f"a{alpha}_{key}"
            reasons = []
            for setting in settings:
                line = lines.get(setting)
                if not line or line.get("state") != "completed":
                    reasons.append(f"{setting}:not_measured")
                    continue
                trials = line["values"]["trials"]
                if any(t["evaluation"][name]["overall"] != "pass" for t in trials["T1"]):
                    reasons.append(f"{setting}:T1_not_all_pass")
                if any(t["evaluation"][name]["overall"] != "pass" for t in trials["T2"]):
                    reasons.append(f"{setting}:T2_not_all_pass")
                t3 = line["values"].get("T3") or {}
                for kind, size in REQUIRED:
                    entry = t3.get(f"{kind}_{size:g}") or {}
                    if entry.get("state") != "valid":
                        reasons.append(f"{setting}:{kind}_{size:g}_{entry.get('state', 'missing')}")
                    elif entry["evaluation"][name]["overall"] != "fail":
                        reasons.append(f"{setting}:{kind}_{size:g}_not_detected")
            rows[name] = {"usable": not reasons, "reasons": reasons}
        usable = [n for n in rows if rows[n]["usable"]]
        decisions[type_name] = {"candidates": rows, "selected": usable[0] if usable else None,
                                "outcome": "candidate_selected" if usable else "unresolved_consider_D"}
    chosen = {d["selected"] for d in decisions.values() if d["selected"]}
    parameter_evidence = {}
    for setting, line in lines.items():
        t3 = (line.get("values") or {}).get("T3") or {}
        parameter_evidence[setting] = {k: (v.get("state"), {c: e["overall"] for c, e in v.get("evaluation", {}).items()})
                                       for k, v in t3.items() if k.startswith("parameter_systematic")}
    return {"per_type": decisions, "same_candidate_for_all_types": len(chosen) == 1 and all(
                d["selected"] for d in decisions.values()),
            "back_to_management": len(chosen) != 1 or not all(d["selected"] for d in decisions.values()),
            "parameter_check_replacement_evidence": parameter_evidence,
            "note": "design material only: neither a V2 result nor an adopted threshold; parameter-level replacement is "
                    "a separate decision (report 68.3)"}


def mode_summarize(records: Path, invocations: Path) -> int:
    lines, problems = vc.read_lines(records)
    calls, call_problems = vc.read_lines(invocations)
    problems = list(problems) + [f"invocations:{p}" for p in call_problems]
    run_id = os.environ.get(RUN_ID_ENV)
    good: dict[str, dict[str, Any]] = {}
    for number_, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            problems.append(f"line{number_}:not_an_object")
            continue
        target = line.get("target")
        if not (isinstance(target, str) and target in SETTINGS):
            problems.append(f"line{number_}:target_invalid")
        elif target in good:
            problems.append(f"line{number_}:duplicated")
        else:
            good[target] = line
        for key, want in (("schema", SCHEMA), ("run_id", run_id), ("status", "diagnostic")):
            if line.get(key) != want:
                problems.append(f"line{number_}:{key}")
        if type(line.get("valid")) is not bool or line["valid"] != (line.get("state") == "completed"):
            problems.append(f"line{number_}:valid_state")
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
        if not (isinstance(call.get("target"), str) and isinstance(line, dict) and line.get("target") == call["target"]):
            problems.append(f"{where}:target")
        elif call["exit_code"] != (0 if line.get("valid") is True and line.get("state") == "completed" else 3):
            problems.append(f"{where}:exit_code")
    if covered != len(lines):
        problems.append("lines_outside_any_invocation")
    collected = not problems and sorted(good) == sorted(SETTINGS)
    out = {"schema": SCHEMA + "_summary", "run_id": run_id, "settings": len(SETTINGS), "received": len(lines),
           "missing": [s for s in SETTINGS if s not in good], "states": {s: l.get("state") for s, l in good.items()},
           "all_settings_collected": collected,
           "all_measurements_valid_and_complete": collected and all(l.get("valid") is True for l in good.values()),
           "n_abs": N_ABS, "problems": problems[:50],
           "design_decision": decide(good) if collected else None,
           "meaning": "record only; no V2 case changes; values from synthetic fixtures are not generalised"}
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0 if collected else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 design measurement for the revised G rule (record only)")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("settings")
    sub.add_parser("run").add_argument("--setting", required=True)
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--records", required=True)
    summarize.add_argument("--invocations", required=True)
    args = parser.parse_args(argv)
    if args.mode == "settings":
        print("\n".join(SETTINGS))
        return 0
    if args.mode == "run":
        return mode_run(args.setting)
    return mode_summarize(Path(args.records), Path(args.invocations))


if __name__ == "__main__":
    raise SystemExit(main())
