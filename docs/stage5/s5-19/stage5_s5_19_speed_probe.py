"""S5-19 training-speed probe (survey T7, section 9). Synthetic input only; never reads private data.

Version 3 (report 305 SP-R1..R5, report 308 SP2-R1..R4). Run it only through stage5_s5_19_speed_probe_run.sh
(trial once, then main once), never while another GPU job runs. It refuses to start when nvidia-smi fails or
lists any compute process; there is no override. The trial and main settings are fixed in this file
(TRIAL_CONFIG, MAIN_CONFIG); the command line only names the stage, the output and, for main, the trial record.

Status: only `python3 -m py_compile` was run in the development container; the CPU tests
(stage5_s5_19_speed_probe_test.py, stage5_s5_19_speed_probe_run_test.sh) run on the real machine. GPU
execution needs the management approval.

Model: built from the fixed presets with build_initial_model(preset, 42); the initial artifact is NOT loaded.
Every value here comes from synthetic point clouds; s_value is a synthetic-input loss, not a formal-run value.
Synthetic point order is spatially random, unlike real windows (frame order): use the synthetic times ONLY to
compare modes with each other, never as real-data times.

Phases, per preset and synthetic video (all videos are non-empty; every window has >= 768 points):
  verify  checkpoint early stop OFF:
            m1_full      model.forward_video(use_checkpoint=True)                    -> reference
            memo_verify  checkpoint whose recompute replays the geometry indices recorded in the first forward
                         AND re-runs the geometry ops, comparing type, tuple length, shape, dtype, device, value.
          Pass needs: no memo error, every window replayed exactly once to the end (consumed == recorded),
          logits bitwise equal to m1_full, s_value equal, and on both sides a finite gradient of the expected
          shape and dtype for EVERY trainable parameter (a missing gradient is never dropped, SP2-R1).
          Any failure stops the whole probe (status verify_failed) before any speed measurement.
  speed   checkpoint early stop ON (torch default = the formal runs' setting):
            m1    the formal path (reference; its rep 1 gradients are checked before they become the reference)
            memo  the replay prototype (no re-run of the geometry ops); a truncated recompute is not a failure,
                  the replayed range (consumed / recorded) is recorded
            none  model.forward_video(use_checkpoint=False), only when the estimate fits
          rep 0 is a warm-up. m1 rep 2 vs rep 1 is the sequential-vs-sequential control at one step (needs
          repeats >= 2; otherwise recorded as not_measured). Gradient comparisons are against m1 rep 1.
          grads status ok means "comparable", not "numerically equivalent".
  micro   CUDA time of FPS, ball query and three_nn at the window sizes given.
  profile torch.profiler table (top 40 by device time) of one m1 step, early stop ON, one chosen video.

Output: the JSONL file is created exclusively (it must not exist) BEFORE any GPU work, and every row is written
and fsynced as soon as it exists; a failure, an OOM or a TERM writes a failure row and an end row. No absolute
path, no command line and no process name is recorded or printed: only the fixed configuration, the output's
base name and counts. The header holds the SHA-256 of this script, of the launcher and of 11 sources; the main
stage starts only when the trial record passes check_record() with the same hashes (SP2-R2).

The memo prototype lives ONLY in this file (it replaces instance/module attributes at run time). It does not
modify Stage5 or OpenPoints files. Wrappers are installed before the first step, so every mode pays the same
call overhead.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "s5_19_speed_probe_v3"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # docs/stage5/s5-19 -> repository root
STAGE5 = REPO / "Stage5"
LAUNCHER = HERE / "stage5_s5_19_speed_probe_run.sh"
PRESETS = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
SPEED_MODES = ("m1", "memo", "none")
MIN_WINDOW_POINTS = 768  # adapter.MIN_POINTS_FP_NEIGHBORS: smaller windows stop before any custom op
MAX_REPEATS = 10
BYTES_PER_POINT_NO_CKPT = 12_346  # R-3: 28.4 GiB / ~2.47M points. An estimate from a record, NOT a bound.
NONE_FREE_FRACTION = 0.9  # mode none also needs estimate <= this fraction of the free device memory
MICRO_OPS = ("fps_n_to_n/4", "ball_query_r0.1_k32", "three_nn_n_from_n/4")
# Trainable parameters that may legitimately get no gradient, by preset. Empty: every trainable parameter must
# get one. An entry may only come from an explicit, reviewed reason (preset / path), never from what a run saw.
EXPECTED_NO_GRAD: dict[str, frozenset[str]] = {}
SOURCES = (  # hashed into the header (relative to the repository root)
    "Stage5/stage5/s519/model.py", "Stage5/stage5/s519/adapter.py", "Stage5/stage5/s519/context.py",
    "Stage5/stage5/s519/loss.py", "Stage5/stage5/s519/config.py", "Stage5/stage5/s519/presets.py",
    "Stage5/stage5/models/pointnext_s_segmentor.py",
    "Stage5/external/PointNeXt/openpoints/models/backbone/pointnext.py",
    "Stage5/external/PointNeXt/openpoints/models/layers/group.py",
    "Stage5/external/PointNeXt/openpoints/models/layers/subsample.py",
    "Stage5/external/PointNeXt/openpoints/models/layers/upsampling.py",
)
TRIAL_CONFIG: dict[str, Any] = {
    "stage": "trial", "presets": ["C0", "C1-1"], "modes": ["m1", "memo", "none"], "repeats": 1,
    "window_sizes": [52266], "videos": [[52266, 52266, 52266]], "no_ckpt_budget_gib": 12.0,
    "profile": True, "profile_video": 0, "micro": True, "out_name": "trial.jsonl",
}
MAIN_CONFIG: dict[str, Any] = {
    "stage": "main", "presets": ["C0", "C1-1", "C2-1", "C1-4"], "modes": ["m1", "memo", "none"], "repeats": 3,
    "window_sizes": [52266, 120000, 165000, 189970],
    "videos": [[165000] * 3, [165000] * 8,
               [189970, 180000, 170000, 165000, 165000, 165000, 165000, 165000, 165000, 165000, 160000, 160000,
                150000, 150000, 120000]],
    "no_ckpt_budget_gib": 12.0, "profile": True, "profile_video": 0, "micro": True, "out_name": "main.jsonl",
}
CONFIGS = {"trial": TRIAL_CONFIG, "main": MAIN_CONFIG}
EXIT = {"ok": 0, "error": 1, "usage": 2, "refused": 3, "verify_failed": 4, "step_failed": 5, "terminated": 6}


# ----------------------------------------------------------------------------------------------- errors
class ProbeStop(Exception):
    """A stop with a status of the end row (verify_failed / step_failed / terminated / refused)."""

    def __init__(self, status: str, reason: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(f"{status}: {reason}")
        self.status, self.reason, self.detail = status, reason, detail or {}


class MemoError(ProbeStop):
    def __init__(self, reason: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__("verify_failed", reason, detail)


class Terminated(ProbeStop):
    def __init__(self, signum: int) -> None:
        super().__init__("terminated", f"signal_{signum}")


_PATH = re.compile(r"(?:[A-Za-z]:)?(?:/[^\s/'\":,()\[\]]+){2,}/?")


def scrub(message: str, limit: int = 400) -> str:
    """No path in the shared record: any path-like token becomes <path>; the text is cut to `limit`."""
    text = _PATH.sub("<path>", str(message))
    return text if len(text) <= limit else text[:limit] + "...(cut)"


# ----------------------------------------------------------------------------------------------- config
def validate_config(config: dict[str, Any]) -> None:
    """Every check that needs no GPU (SP-R4). Raises ValueError with the reason."""
    if config.get("stage") not in CONFIGS:
        raise ValueError(f"stage must be one of {tuple(CONFIGS)}")
    presets = config.get("presets")
    if not isinstance(presets, list) or not presets or len(set(presets)) != len(presets) \
            or any(p not in PRESETS for p in presets):
        raise ValueError(f"presets: unknown, repeated or empty in {presets!r}; allowed {PRESETS}")
    modes = config.get("modes")
    if not isinstance(modes, list) or len(set(modes)) != len(modes) or any(m not in SPEED_MODES for m in modes):
        raise ValueError(f"modes: unknown or repeated in {modes!r}; allowed {SPEED_MODES}")
    if not modes or modes[0] != "m1":
        raise ValueError("modes must start with m1 (the reference of the speed phase)")
    repeats = config.get("repeats")
    if type(repeats) is not int or not 1 <= repeats <= MAX_REPEATS:
        raise ValueError(f"repeats must be an integer in 1..{MAX_REPEATS}")
    videos = config.get("videos")
    for what, groups in (("window_sizes", [config.get("window_sizes")]), ("videos", videos)):
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{what}: empty")
        for sizes in groups:
            if not isinstance(sizes, list) or not sizes:
                raise ValueError(f"{what}: an empty list")
            for n in sizes:
                if type(n) is not int or n < MIN_WINDOW_POINTS:
                    raise ValueError(f"{what}: window size {n!r} is not an integer >= {MIN_WINDOW_POINTS}")
    budget = config.get("no_ckpt_budget_gib")
    if type(budget) is not float or not math.isfinite(budget) or budget <= 0:
        raise ValueError("no_ckpt_budget_gib must be a finite float > 0")
    if type(config.get("profile")) is not bool or type(config.get("micro")) is not bool:
        raise ValueError("profile and micro must be booleans")
    if config["profile"] and not (type(config.get("profile_video")) is int and 0 <= config["profile_video"] < len(videos)):
        raise ValueError(f"profile_video must index one of the {len(videos)} videos")
    if config.get("out_name") != f"{config['stage']}.jsonl":
        raise ValueError("out_name must be <stage>.jsonl")


def none_guard(sum_n: int, budget_gib: float, free_bytes: int) -> dict[str, Any]:
    """SP-R5: the estimate, the budget and the free memory are kept apart; mode none runs only if both fit."""
    estimate = sum_n * BYTES_PER_POINT_NO_CKPT
    budget = int(budget_gib * 2**30)
    allowed_free = int(free_bytes * NONE_FREE_FRACTION)
    reasons = []
    if estimate > budget:
        reasons.append("estimate_over_budget")
    if estimate > allowed_free:
        reasons.append("estimate_over_free_memory")
    return {"none_estimate_bytes": estimate, "none_estimate_is_bound": False, "none_budget_bytes": budget,
            "free_bytes_before": free_bytes, "free_fraction_allowed": NONE_FREE_FRACTION,
            "margin_bytes": min(budget, allowed_free) - estimate, "run": not reasons, "skip_reasons": reasons}


# ----------------------------------------------------------------------------------------------- record
class Recorder:
    """SP-R3: exclusive creation, one fsynced line per row, never overwritten or deleted."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("x", encoding="utf-8")  # FileExistsError / OSError before any GPU work
        self.rows = 0

    def write(self, row: dict[str, Any]) -> None:
        row = {"seq": self.rows, **row}
        self.handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.rows += 1

    def close(self) -> None:
        self.handle.close()


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def provenance(script: Path | None = None, launcher: Path | None = None, repo: Path | None = None) -> dict[str, Any]:
    """SHA-256 of this script, the launcher and the sources. Raises ProbeStop when any hash is unavailable."""
    repo = repo or REPO
    record = {"script_sha256": sha256_file(script or Path(__file__).resolve()),
              "launcher_sha256": sha256_file(launcher or LAUNCHER),
              "sources_sha256": {rel: sha256_file(repo / rel) for rel in SOURCES}}
    missing = [k for k in ("script_sha256", "launcher_sha256") if record[k] is None]
    missing += [rel for rel, h in record["sources_sha256"].items() if h is None]
    if missing:
        raise ProbeStop("refused", "hash_unavailable", {"missing": len(missing)})
    return record


def finite_or_none(value: float | None) -> float | None:
    """JSON has no NaN/Inf: such a value is written as null and the row says why (never as a normal number)."""
    return value if value is not None and math.isfinite(value) else None


# ----------------------------------------------------------------------------------------------- safety
def other_gpu_processes() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=True)
    except Exception as error:  # noqa: BLE001 - any failure means we cannot prove the GPU is free
        return [f"nvidia-smi failed: {type(error).__name__}"]
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


# ----------------------------------------------------------------------------------------- synthetic data
def synthetic_video(torch: Any, sizes: list[int], seed: int, device: Any) -> list[dict[str, Any]]:
    """Windows [1, N, 3]/[1, N, 2] + labels/valid_mask. Points: a few anisotropic clusters in [-1, 1]^3."""
    g = torch.Generator().manual_seed(seed)
    windows = []
    for n in sizes:
        centers = torch.rand(8, 3, generator=g) * 1.6 - 0.8
        scales = torch.rand(8, 3, generator=g) * 0.25 + 0.05
        which = torch.randint(0, 8, (n,), generator=g)
        pts = centers[which] + torch.randn(n, 3, generator=g) * scales[which]
        pts = pts.clamp(-1.0, 1.0)
        feats = torch.rand(n, 2, generator=g)
        labels = (torch.rand(n, generator=g) < 0.05).long()
        valid = torch.rand(n, generator=g) < 0.9
        windows.append({
            "points": pts.unsqueeze(0).contiguous().to(device),
            "features": feats.unsqueeze(0).contiguous().to(device),
            "labels": labels.unsqueeze(0).to(device),
            "valid_mask": valid.unsqueeze(0).to(device),
        })
    return windows


# ------------------------------------------------------------------------------------- geometry memo
def _parts(value: Any) -> tuple[bool, tuple[Any, ...]]:
    return (True, tuple(value)) if isinstance(value, tuple) else (False, (value,))


def same_output(fresh: Any, recorded: Any) -> str | None:
    """None when equal; otherwise the first difference (type, tuple length, shape, dtype, device, value)."""
    fresh_tuple, fresh_parts = _parts(fresh)
    rec_tuple, rec_parts = _parts(recorded)
    if fresh_tuple != rec_tuple:
        return "type"
    if len(fresh_parts) != len(rec_parts):
        return "tuple_length"
    for a, b in zip(fresh_parts, rec_parts):
        if tuple(a.shape) != tuple(b.shape):
            return "shape"
        if a.dtype != b.dtype:
            return "dtype"
        if a.device != b.device:
            return "device"
        if not a.equal(b):
            return "value"
    return None


class GeometryMemo:
    """Per-checkpoint-region record/replay of geometry-only op outputs (they depend on input xyz only)."""

    def __init__(self, verify: bool) -> None:
        self.items: list[tuple[str, Any]] = []
        self.mode = "off"
        self.cursor = 0
        self.verify = verify
        self.verified = 0
        self.errors: list[dict[str, Any]] = []  # kept even when the autograd engine re-wraps the exception
        self.replays: list[dict[str, Any]] = []  # one entry per recompute: consumed / total / completed

    def fail(self, reason: str, **detail: Any) -> MemoError:
        entry = {"reason": reason, **detail}
        self.errors.append(entry)
        return MemoError(reason, entry)

    @contextlib.contextmanager
    def recording(self):
        self.mode, self.items = "record", []
        try:
            yield
        finally:
            self.mode = "off"

    @contextlib.contextmanager
    def replaying(self):
        """Count check ONLY on normal exit. An exception passing through (the non-reentrant checkpoint's
        early-stop signal, a MemoError, any real error) is re-raised unchanged; the consumed count is recorded
        either way."""
        self.mode, self.cursor = "replay", 0
        try:
            yield
        except BaseException:
            self.replays.append({"consumed": self.cursor, "total": len(self.items), "completed": False})
            self.mode = "off"
            raise
        self.replays.append({"consumed": self.cursor, "total": len(self.items), "completed": True})
        self.mode = "off"
        if self.cursor != len(self.items):
            raise self.fail("replay_count", consumed=self.cursor, total=len(self.items))

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for _, out in self.items for t in _parts(out)[1])


ACTIVE: list[GeometryMemo] = []  # stack; the innermost memo is used


def _memoized(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(fn, "_s519_memo", False):  # already wrapped (module globals survive across presets)
        return fn

    def wrapper(*args: Any) -> Any:
        memo = ACTIVE[-1] if ACTIVE else None
        if memo is None or memo.mode == "off":
            return fn(*args)
        if memo.mode == "record":
            out = fn(*args)
            memo.items.append((name, out))
            return out
        index = memo.cursor
        if index >= len(memo.items):
            raise memo.fail("replay_overflow", op=name, index=index, total=len(memo.items))
        recorded_name, recorded = memo.items[index]
        memo.cursor += 1
        if recorded_name != name:
            raise memo.fail("replay_order", op=name, recorded=recorded_name, index=index)
        if memo.verify:
            difference = same_output(fn(*args), recorded)
            if difference is not None:
                raise memo.fail("replay_mismatch", op=name, index=index, difference=difference)
            memo.verified += 1
        return recorded
    wrapper._s519_memo = True  # type: ignore[attr-defined]
    return wrapper


def install_memo(model: Any) -> None:
    from openpoints.models.backbone.pointnext import SetAbstraction
    from openpoints.models.layers import group as group_mod
    from openpoints.models.layers import upsampling as up_mod

    for module in model.modules():
        if isinstance(module, SetAbstraction) and hasattr(module, "sample_fn"):
            module.sample_fn = _memoized("fps", module.sample_fn)
    group_mod.ball_query = _memoized("ball_query", group_mod.ball_query)
    up_mod.three_nn = _memoized("three_nn", up_mod.three_nn)


def memo_contexts(memo: GeometryMemo):
    @contextlib.contextmanager
    def fwd():
        ACTIVE.append(memo)
        try:
            with memo.recording():
                yield
        finally:
            ACTIVE.pop()

    @contextlib.contextmanager
    def rec():
        ACTIVE.append(memo)
        try:
            with memo.replaying():
                yield
        finally:
            ACTIVE.pop()

    return lambda: (fwd(), rec())


def check_replays(memos: list[GeometryMemo], *, require_complete: bool) -> dict[str, Any]:
    """After one backward: every region was recorded and recomputed exactly once. With require_complete
    (early stop OFF) every recompute ran to the end and consumed every record. Raises MemoError otherwise."""
    if not memos:
        raise MemoError("no_memo_regions")
    for index, memo in enumerate(memos):
        if memo.errors:
            raise MemoError(memo.errors[0]["reason"], {"region": index, **memo.errors[0]})
        if not memo.items:
            raise MemoError("region_without_records", {"region": index})
        if len(memo.replays) != 1:
            raise MemoError("region_replay_count", {"region": index, "replays": len(memo.replays)})
        replay = memo.replays[0]
        if replay["consumed"] > replay["total"]:
            raise MemoError("replay_overflow", {"region": index, **replay})
        if require_complete and not (replay["completed"] and replay["consumed"] == replay["total"]):
            raise MemoError("replay_incomplete", {"region": index, **replay})
    total = sum(len(m.items) for m in memos)
    consumed = sum(m.replays[0]["consumed"] for m in memos)
    return {"memo_regions": len(memos), "memo_items": total, "memo_items_replayed": consumed,
            "memo_items_verified": sum(m.verified for m in memos),
            "memo_regions_truncated": sum(not m.replays[0]["completed"] for m in memos),
            "memo_bytes": sum(m.bytes() for m in memos),
            "memo_bytes_max_region": max(m.bytes() for m in memos)}


def forward_video_memo(model: Any, windows: list[dict[str, Any]], verify: bool) -> tuple[list[Any], list[GeometryMemo]]:
    """Replica of S519Segmentor.forward_video with the M-1 checkpoint regions (C0: whole window path; C1/C2:
    region A), plus the memo context_fn. Same M = 0 return and the same logits shape check as the original."""
    from torch.utils.checkpoint import checkpoint

    from stage5.s519.adapter import check_window_input, exists_mask
    from stage5.s519.errors import S519Error

    memos: list[GeometryMemo] = []
    if model.method == "none":
        logits = []
        for w in windows:
            check_window_input(w["points"], w["features"], feature_dim=model.feature_dim)
            memo = GeometryMemo(verify)
            memos.append(memo)
            logits.append(checkpoint(model._c0_window, w["points"], w["features"], use_reentrant=False,
                                     context_fn=memo_contexts(memo)))
    else:
        import torch
        tokens, states = [], []
        for w in windows:
            pos, x = model.adapter.prepare(w)
            memo = GeometryMemo(verify)
            memos.append(memo)
            outputs = checkpoint(model.adapter.region_a, model.position, pos, x, use_reentrant=False,
                                 context_fn=memo_contexts(memo))
            source, target, rest = model.adapter.split_region_a(model.position, outputs)
            tokens.append(model.s519_context.tokenizer(source, exists_mask(source)))
            states.append((pos, target, rest))
        if not states:
            return [], memos
        context = model.s519_context.mix(torch.stack(tokens, dim=0))
        logits = [model.adapter.resume(model.position, model.s519_context.fusion(t, context[i]), p, r)
                  for i, (p, t, r) in enumerate(states)]
    for window, out in zip(windows, logits):
        n_points = window["points"].shape[1]
        if tuple(out.shape) != (1, n_points, model.num_classes):
            raise S519Error("window_shape_invalid", f"logits shape {tuple(out.shape)} for N={n_points}")
    return logits, memos


# ------------------------------------------------------------------------------------------ comparisons
def expected_grad_names(model: Any, preset: str) -> list[str]:
    """Every trainable parameter, minus an explicit reviewed exclusion (EXPECTED_NO_GRAD, empty by default)."""
    excluded = EXPECTED_NO_GRAD.get(preset, frozenset())
    return sorted(n for n, p in model.named_parameters() if p.requires_grad and n not in excluded)


def collect_grads(model: Any) -> dict[str, Any]:
    """name -> CPU copy of the gradient, or None, for EVERY trainable parameter (SP2-R1: None is never dropped)."""
    return {n: (p.grad.detach().to("cpu", copy=True) if p.grad is not None else None)
            for n, p in model.named_parameters() if p.requires_grad}


def grad_problems(grads: dict[str, Any], expected: list[str]) -> list[str]:
    """Problems of one gradient set against the expected names: key set, missing (None), non-finite."""
    problems = []
    if not expected:
        problems.append("expected_empty")
    if set(grads) - set(expected):
        problems.append("unexpected_keys")
    if any(grads.get(n) is None for n in expected):
        problems.append("missing")
    if any(grads.get(n) is not None and not bool(grads[n].isfinite().all()) for n in expected):
        problems.append("non_finite")
    return problems


def compare_grads(a: dict[str, Any], b: dict[str, Any], expected: list[str]) -> dict[str, Any]:
    """Gradients of one step against a reference, both checked against the expected names. status invalid when a
    side has a missing, unexpected or non-finite gradient, a shape or dtype differs (checked before any
    subtraction, so broadcasting never hides it), or a relative difference is not finite. ok means comparable."""
    reasons = [f"{side}:{p}" for side, g in (("a", a), ("b", b)) for p in grad_problems(g, expected)]
    missing = sorted({n for n in expected if a.get(n) is None or b.get(n) is None})
    if not reasons:
        for name in expected:
            if tuple(a[name].shape) != tuple(b[name].shape):
                reasons.append("shape_differs")
            if a[name].dtype != b[name].dtype:
                reasons.append("dtype_differs")
    if reasons:
        return {"status": "invalid", "reasons": sorted(set(reasons)), "expected": len(expected),
                "missing_count": len(missing), "missing_first": missing[:5]}
    num = den = 0.0
    per: list[tuple[float, str]] = []
    differing = 0
    for name in expected:
        d2 = float((a[name].double() - b[name].double()).pow(2).sum())
        r2 = float(b[name].double().pow(2).sum())
        num, den = num + d2, den + r2
        differing += d2 > 0
        if r2 > 0:
            per.append((math.sqrt(d2 / r2), name))
        elif d2 > 0:
            reasons.append("zero_reference_with_difference")
    rel = math.sqrt(num / den) if den > 0 else (0.0 if num == 0 else math.inf)
    if not math.isfinite(rel) or any(not math.isfinite(v) for v, _ in per):
        reasons.append("relative_not_finite")
    if reasons:
        return {"status": "invalid", "reasons": sorted(set(reasons)), "expected": len(expected),
                "missing_count": 0, "missing_first": []}
    per.sort(reverse=True)
    return {"status": "ok", "expected": len(expected), "params_differing": differing, "global_rel_l2": rel,
            "per_param_rel_l2_max": per[0][0] if per else 0.0,
            "per_param_top": [{"name": n, "rel_l2": v} for v, n in per[:5]]}


def compare_logits(a: list[Any], b: list[Any]) -> dict[str, Any]:
    if len(a) != len(b):
        return {"equal": False, "reason": "window_count"}
    for index, (x, y) in enumerate(zip(a, b)):
        if tuple(x.shape) != tuple(y.shape):
            return {"equal": False, "reason": "shape", "window": index}
        if not x.equal(y):
            return {"equal": False, "reason": "value", "window": index,
                    "max_abs": finite_or_none(float((x.double() - y.double()).abs().max()))}
    return {"equal": True}


# ------------------------------------------------------------------------------------------ measurement
def settle(torch: Any, device: Any) -> dict[str, int]:
    """SP-R5: free what the previous case left, then start the peak counters from a recorded baseline."""
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    free, _ = torch.cuda.mem_get_info(device)
    return {"baseline_allocated": torch.cuda.memory_allocated(device),
            "baseline_reserved": torch.cuda.memory_reserved(device), "free_bytes_before": free}


def video_step(torch: Any, model: Any, windows: list[dict[str, Any]], mode: str, device: Any,
               early_stop: bool) -> tuple[dict[str, Any], dict[str, Any], list[Any], list[GeometryMemo]]:
    """One video step. The early-stop flag is read when checkpoint() runs the forward, so the forward is inside.
    Returns (row, CPU gradients, CPU logits, memos); the copies are made after the timers and peak counters."""
    from torch.utils.checkpoint import set_checkpoint_early_stop

    from stage5.s519.config import CLASS_WEIGHT
    from stage5.s519.loss import video_loss

    model.zero_grad(set_to_none=True)
    class_weight = torch.tensor(CLASS_WEIGHT, dtype=torch.float32, device=device)
    base = settle(torch, device)
    memos: list[GeometryMemo] = []
    with set_checkpoint_early_stop(early_stop):
        t0 = time.perf_counter()
        if mode == "m1":
            logits = model.forward_video(windows, use_checkpoint=True)
        elif mode == "none":
            logits = model.forward_video(windows, use_checkpoint=False)
        elif mode in ("memo", "memo_verify"):
            logits, memos = forward_video_memo(model, windows, verify=(mode == "memo_verify"))
        else:
            raise ValueError(mode)
        loss = video_loss(logits, windows, class_weight=class_weight)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        if not loss.z_v > 0:
            raise ProbeStop("step_failed", "no_supervised_points", {"mode": mode})
        try:
            loss.s_v.backward()
        except MemoError:
            raise
        except BaseException:
            failed = [(i, m.errors[0]) for i, m in enumerate(memos) if m.errors]
            if failed:  # a MemoError the autograd engine re-wrapped: still a verification failure
                raise MemoError(failed[0][1]["reason"], {"region": failed[0][0], **failed[0][1]})
            raise
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
    row = {"mode": mode, "checkpoint_early_stop": early_stop, "forward_s": t1 - t0, "backward_s": t2 - t1,
           "total_s": t2 - t0, **base,
           "peak_allocated": torch.cuda.max_memory_allocated(device),
           "peak_reserved": torch.cuda.max_memory_reserved(device),
           "s_value": loss.s_value, "z_v": loss.z_v}
    grads = collect_grads(model)  # every trainable parameter; None is kept (SP2-R1)
    logits_cpu = [t.detach().to("cpu", copy=True) for t in logits]
    del logits, loss
    model.zero_grad(set_to_none=True)
    return row, grads, logits_cpu, memos


def micro(torch: Any, sizes: list[int], device: Any, repeats: int) -> list[dict[str, Any]]:
    from openpoints.models.layers.group import ball_query
    from openpoints.models.layers.subsample import furthest_point_sample
    from openpoints.models.layers.upsampling import three_nn

    rows = []
    for n in sizes:
        pts = synthetic_video(torch, [n], 7, device)[0]["points"]
        m = n // 4
        for name, call in (
            ("fps_n_to_n/4", lambda: furthest_point_sample(pts, m)),
            ("ball_query_r0.1_k32", lambda: ball_query(0.1, 32, pts, pts[:, :m].contiguous())),
            ("three_nn_n_from_n/4", lambda: three_nn(pts, pts[:, :m].contiguous())),
        ):
            call()
            torch.cuda.synchronize(device)
            times = []
            for _ in range(repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                call()
                end.record()
                torch.cuda.synchronize(device)
                times.append(start.elapsed_time(end) / 1000.0)
            rows.append({"kind": "micro", "op": name, "n": n, "repeats": repeats,
                         "seconds_median": sorted(times)[len(times) // 2]})
        del pts
    return rows


def verify_case(torch: Any, model: Any, windows: list[dict[str, Any]], device: Any,
                expected: list[str]) -> dict[str, Any]:
    """SP-R1/R2: full-replay check with early stop OFF, against m1 with early stop OFF. Raises on failure."""
    ref_row, ref_grads, ref_logits, _ = video_step(torch, model, windows, "m1", device, early_stop=False)
    initial_load(model)
    row, grads, logits, memos = video_step(torch, model, windows, "memo_verify", device, early_stop=False)
    replay = check_replays(memos, require_complete=True)
    logit_cmp = compare_logits(logits, ref_logits)
    grad_cmp = compare_grads(grads, ref_grads, expected)
    keys = ("forward_s", "backward_s", "total_s", "peak_allocated", "peak_reserved", "checkpoint_early_stop")
    result = {"reference": {k: ref_row[k] for k in keys}, "memo_verify": {k: row[k] for k in keys},
              **replay, "logits": logit_cmp, "s_value_equal": row["s_value"] == ref_row["s_value"],
              "grads_vs_reference": grad_cmp}
    problems = []
    if not logit_cmp["equal"]:
        problems.append("logits_differ")
    if not result["s_value_equal"]:
        problems.append("s_value_differs")
    if grad_cmp["status"] != "ok":
        problems.append("grads_invalid")
    if replay["memo_regions"] != len(windows):
        problems.append("regions_not_windows")
    if problems:
        raise MemoError(",".join(problems), result)
    return result


_INITIAL: dict[int, dict[str, Any]] = {}


def initial_load(model: Any) -> None:
    model.load_state_dict(_INITIAL[id(model)])


def run_probe(config: dict[str, Any], rec: Recorder) -> None:
    sys.path.insert(0, str(STAGE5))
    import torch

    from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable
    from stage5.s519.model import build_initial_model

    _ensure_openpoints_importable()  # micro() imports openpoints before any model is built
    device = torch.device("cuda")
    rec.write({"kind": "runtime", "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
               "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
               "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
               "float32_matmul_precision": torch.get_float32_matmul_precision(),
               "cudnn_benchmark": torch.backends.cudnn.benchmark,
               "cudnn_deterministic": torch.backends.cudnn.deterministic,
               "gpu": torch.cuda.get_device_name(device),
               "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory})
    where: dict[str, Any] = {"phase": "micro"}
    try:
        if config["micro"]:
            for row in micro(torch, config["window_sizes"], device, config["repeats"]):
                rec.write(row)
        for preset in config["presets"]:
            where = {"phase": "build", "preset": preset}
            model = build_initial_model(preset, 42).to(device)
            model.train()
            install_memo(model)
            expected = expected_grad_names(model, preset)
            _INITIAL[id(model)] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            for v_index, sizes in enumerate(config["videos"]):
                case = {"preset": preset, "video": v_index, "windows": len(sizes), "sum_n": sum(sizes)}
                windows = synthetic_video(torch, sizes, 1000 + v_index, device)
                where = {"phase": "verify", **case}
                initial_load(model)
                rec.write({"kind": "verify", **case, "status": "pass", "expected_grads": len(expected),
                           **verify_case(torch, model, windows, device, expected)})
                reference: dict[str, Any] = {}
                for mode in config["modes"]:
                    for rep in range(config["repeats"] + 1):  # rep 0 = warm-up, recorded and flagged
                        where = {"phase": "speed", **case, "mode": mode, "rep": rep}
                        if mode == "none":
                            settle(torch, device)
                            guard = none_guard(sum(sizes), config["no_ckpt_budget_gib"],
                                               torch.cuda.mem_get_info(device)[0])
                            if not guard["run"]:
                                rec.write({"kind": "step", **case, "mode": mode, "rep": rep,
                                           "skipped": True, **guard})
                                break
                        initial_load(model)
                        row, grads, logits, memos = video_step(torch, model, windows, mode, device,
                                                               early_stop=True)
                        problems = grad_problems(grads, expected)
                        if problems:  # also guards m1 rep 1 before it becomes the reference
                            raise ProbeStop("step_failed", "grads_invalid", {"grad_problems": problems})
                        if mode == "memo":
                            row.update(check_replays(memos, require_complete=False))
                        if mode == "none":
                            row.update(guard)
                        if mode == "m1" and rep == 1:
                            reference = {"grads": grads, "logits": logits, "s_value": row["s_value"]}
                        elif reference:
                            grad_cmp = compare_grads(grads, reference["grads"], expected)
                            row["grads_vs_m1_rep1"] = grad_cmp
                            row["logits_vs_m1_rep1"] = compare_logits(logits, reference["logits"])
                            row["s_value_equal_m1_rep1"] = row["s_value"] == reference["s_value"]
                            if mode == "m1" and rep == 2:
                                row["control"] = "sequential_vs_sequential_one_step"
                            if grad_cmp["status"] != "ok":
                                raise ProbeStop("step_failed", "grads_invalid", {"grads_vs_m1_rep1": grad_cmp})
                            if mode == "memo" and not row["logits_vs_m1_rep1"]["equal"]:
                                raise ProbeStop("step_failed", "memo_logits_differ",
                                                {"logits_vs_m1_rep1": row["logits_vs_m1_rep1"]})
                        rec.write({"kind": "step", **case, "rep": rep, "warmup": rep == 0, **row})
                        del grads, logits, memos
                if config["repeats"] < 2:
                    rec.write({"kind": "control", **case, "status": "not_measured",
                               "why": "the m1 rep 2 vs rep 1 control needs repeats >= 2"})
                if config["profile"] and v_index == config["profile_video"]:
                    where = {"phase": "profile", **case}
                    from torch.profiler import ProfilerActivity, profile
                    initial_load(model)
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        video_step(torch, model, windows, "m1", device, early_stop=True)
                    try:
                        table = prof.key_averages().table(sort_by="device_time_total", row_limit=40)
                    except Exception:  # noqa: BLE001 - older key name
                        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40)
                    rec.write({"kind": "profile", **case, "mode": "m1", "checkpoint_early_stop": True,
                               "table": scrub(table, limit=20000)})
                    del prof
                del windows, reference
                settle(torch, device)
            _INITIAL.pop(id(model), None)
            del model
            settle(torch, device)
    except ProbeStop as stop:
        stop.detail = {**where, **stop.detail}
        raise
    except BaseException as error:  # OOM, checkpoint errors, anything: recorded, never retried
        oom = type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error)
        raise ProbeStop("step_failed", "out_of_memory" if oom else "exception",
                        {**where, "error_type": type(error).__name__, "message": scrub(str(error))}) from error


# ------------------------------------------------------------------------------------------- record check
ROW_KINDS = {"header", "gpu_gate", "runtime", "micro", "verify", "step", "control", "profile", "end"}


def _positive_finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def check_record(rows: list[dict[str, Any]], config: dict[str, Any], prov: dict[str, Any] | None) -> list[str]:
    """SP2-R2: a record of a completed stage against its FIXED configuration (not against what its header says):
    seq, one header (schema, config, provenance) and one end (ok), the gate and runtime rows, every micro row,
    one passing verify row per case with its internal checks, every speed step (allowed skip: mode none only,
    ending that mode), the control and profile rows, and nothing else. Returns problem tokens (empty = ok)."""
    problems: list[str] = []
    if not rows:
        return ["empty"]
    if [r.get("seq") for r in rows] != list(range(len(rows))):
        problems.append("seq")
    kinds = [r.get("kind") for r in rows]
    if any(k not in ROW_KINDS for k in kinds):
        problems.append("unknown_or_failure_row")
    header = rows[0]
    if kinds[0] != "header" or kinds.count("header") != 1 or header.get("schema") != SCHEMA:
        return problems + ["header"]
    if header.get("config") != config:
        problems.append("config_differs")
    for key in ("script_sha256", "launcher_sha256", "sources_sha256"):
        value = header.get(key)
        if value is None or (key == "sources_sha256" and (not isinstance(value, dict) or None in value.values())):
            problems.append("provenance_missing")
            break
    else:
        if prov is not None and any(header.get(k) != prov[k] for k in ("script_sha256", "launcher_sha256",
                                                                         "sources_sha256")):
            problems.append("provenance_differs")
    end = rows[-1]
    if kinds[-1] != "end" or kinds.count("end") != 1 or end.get("status") != "ok" or end.get("exit_code") != 0:
        problems.append("end_not_ok")
    gates = [r for r in rows if r.get("kind") == "gpu_gate"]
    if len(gates) != 1 or gates[0].get("ok") is not True:
        problems.append("gpu_gate")
    if kinds.count("runtime") != 1:
        problems.append("runtime")
    micro_rows = [r for r in rows if r.get("kind") == "micro"]
    want_micro = {(op, n) for n in config["window_sizes"] for op in MICRO_OPS} if config["micro"] else set()
    got_micro = [(r.get("op"), r.get("n")) for r in micro_rows]
    if len(got_micro) != len(set(got_micro)) or set(got_micro) != want_micro \
            or any(not _positive_finite(r.get("seconds_median")) for r in micro_rows):
        problems.append("micro")
    seen_steps: set[tuple[Any, ...]] = set()
    expected_rows = 3 + len(want_micro) + 1  # header, gate, runtime, micro, end
    for preset in config["presets"]:
        for v_index, sizes in enumerate(config["videos"]):
            case = (preset, v_index)
            verify = [r for r in rows if r.get("kind") == "verify" and (r.get("preset"), r.get("video")) == case]
            expected_rows += 1
            if len(verify) != 1 or not _verify_ok(verify[0], len(sizes)):
                problems.append("verify")
            for mode in config["modes"]:
                steps = sorted((r for r in rows if r.get("kind") == "step"
                                and (r.get("preset"), r.get("video"), r.get("mode")) == (*case, mode)),
                               key=lambda r: r.get("rep", -1))
                reps = [r.get("rep") for r in steps]
                for r in steps:
                    seen_steps.add((*case, mode, r.get("rep")))
                expected_rows += len(steps)
                full = list(range(config["repeats"] + 1))
                skipped = [r for r in steps if r.get("skipped")]
                if skipped:
                    ok = mode == "none" and len(skipped) == 1 and steps[-1] is skipped[0] \
                        and reps == list(range(len(steps))) and skipped[0].get("skip_reasons")
                else:
                    ok = reps == full
                if not ok:
                    problems.append("steps")
                for r in steps:
                    if not r.get("skipped") and not _step_ok(r, mode):
                        problems.append("step_content")
            controls = [r for r in rows if r.get("kind") == "control" and (r.get("preset"), r.get("video")) == case]
            if config["repeats"] < 2:
                expected_rows += 1
                if len(controls) != 1 or controls[0].get("status") != "not_measured":
                    problems.append("control")
            elif controls or not any(r.get("kind") == "step" and (r.get("preset"), r.get("video"), r.get("mode"),
                                                                  r.get("rep")) == (*case, "m1", 2)
                                     and r.get("control") == "sequential_vs_sequential_one_step" for r in rows):
                problems.append("control")
            profiles = [r for r in rows if r.get("kind") == "profile" and (r.get("preset"), r.get("video")) == case]
            want_profile = 1 if config["profile"] and v_index == config["profile_video"] else 0
            expected_rows += want_profile
            if len(profiles) != want_profile or any(not r.get("table") or r.get("checkpoint_early_stop") is not True
                                                    for r in profiles):
                problems.append("profile")
    if len(rows) != expected_rows:
        problems.append("row_count")
    return sorted(set(problems))


def _verify_ok(row: dict[str, Any], windows: int) -> bool:
    items = row.get("memo_items")
    return (row.get("status") == "pass" and row.get("logits", {}).get("equal") is True
            and row.get("s_value_equal") is True and row.get("grads_vs_reference", {}).get("status") == "ok"
            and row.get("memo_regions") == windows and type(items) is int and items > 0
            and row.get("memo_items_replayed") == items and row.get("memo_items_verified") == items
            and row.get("memo_regions_truncated") == 0
            and row.get("reference", {}).get("checkpoint_early_stop") is False
            and row.get("memo_verify", {}).get("checkpoint_early_stop") is False)


def _step_ok(row: dict[str, Any], mode: str) -> bool:
    rep = row.get("rep")
    ok = (row.get("checkpoint_early_stop") is True and _positive_finite(row.get("total_s"))
          and row.get("warmup") == (rep == 0))
    compared = not (mode == "m1" and rep in (0, 1))
    if compared:
        ok = ok and row.get("grads_vs_m1_rep1", {}).get("status") == "ok"
    if mode == "memo":
        items = row.get("memo_items")
        ok = ok and row.get("logits_vs_m1_rep1", {}).get("equal") is True and type(items) is int and items > 0 \
            and type(row.get("memo_items_replayed")) is int and 0 <= row["memo_items_replayed"] <= items
    return ok


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_trial(path: Path, prov: dict[str, Any] | None) -> list[str]:
    """The main stage may start only after a complete, passing trial made by the same code (prov)."""
    try:
        rows = read_rows(path)
    except (OSError, ValueError) as error:
        return [f"unreadable:{type(error).__name__}"]
    return check_record(rows, TRIAL_CONFIG, prov)


# ------------------------------------------------------------------------------------------- time check
TIME_KEYS = ("start", "end", "used", "limit", "rc", "record_sha256")


def main_limit(time_path: Path, trial_path: Path, *, budget: int, grace: int, trial_limit: int, main_min: int,
               slack: int = 2) -> tuple[int | None, list[str]]:
    """SP2-R3: the trial's time record must be complete and consistent before the remaining budget is used.
    Keys unique and complete, values non-negative integers, used = end - start, limit = the fixed trial limit,
    used <= limit + grace + slack (whole-second clock), rc 0, record_sha256 = the trial record's hash.
    Returns (main TERM limit = budget - used - grace, problems)."""
    for value in (budget, grace, trial_limit, main_min, slack):
        if type(value) is not int or value < 0:
            return None, ["bad_parameter"]
    try:
        lines = time_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        return None, [f"time_unreadable:{type(error).__name__}"]
    values: dict[str, str] = {}
    problems: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 2 or parts[0] not in TIME_KEYS:
            problems.append("time_bad_line")
            continue
        if parts[0] in values:
            problems.append("time_duplicate_key")
        values[parts[0]] = parts[1]
    if set(values) != set(TIME_KEYS):
        problems.append("time_missing_key")
    if problems:
        return None, sorted(set(problems))
    numbers: dict[str, int] = {}
    for key in ("start", "end", "used", "limit", "rc"):
        if not re.fullmatch(r"[0-9]+", values[key]):
            return None, ["time_not_non_negative_integer"]
        numbers[key] = int(values[key])
    if numbers["end"] < numbers["start"] or numbers["used"] != numbers["end"] - numbers["start"]:
        problems.append("time_used_inconsistent")
    if numbers["limit"] != trial_limit:
        problems.append("time_limit_differs")
    if numbers["used"] > trial_limit + grace + slack:
        problems.append("time_over_limit")
    if numbers["rc"] != 0:
        problems.append("trial_rc_not_zero")
    if not re.fullmatch(r"[0-9a-f]{64}", values["record_sha256"]) or values["record_sha256"] != sha256_file(trial_path):
        problems.append("trial_record_hash_differs")
    limit = budget - numbers["used"] - grace
    if limit < main_min:
        problems.append("remaining_under_minimum")
    return (None, problems) if problems else (limit, [])


# ------------------------------------------------------------------------------------------------- main
def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=tuple(CONFIGS), default=None, help="trial or main (fixed settings)")
    ap.add_argument("--out", default=None, help="new <stage>.jsonl (must not exist)")
    ap.add_argument("--trial", default=None, help="main: the trial record; --main-limit: the trial record")
    ap.add_argument("--check-trial", default=None, help="only check a trial record (no GPU, no output)")
    ap.add_argument("--main-limit", default=None, help="only print the main TERM limit from the trial time file")
    for name in ("--budget", "--grace", "--trial-limit", "--main-min"):
        ap.add_argument(name, type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if args.check_trial is not None:
        try:
            prov = provenance()
        except ProbeStop:
            print("trial_not_ok: hash_unavailable")
            return EXIT["refused"]
        problems = check_trial(Path(args.check_trial), prov)
        print("trial_ok" if not problems else "trial_not_ok: " + ",".join(problems))
        return 0 if not problems else EXIT["refused"]
    if args.main_limit is not None:
        if args.trial is None or None in (args.budget, args.grace, args.trial_limit, args.main_min):
            print("refused: --trial, --budget, --grace, --trial-limit and --main-min are required")
            return EXIT["usage"]
        limit, problems = main_limit(Path(args.main_limit), Path(args.trial), budget=args.budget,
                                     grace=args.grace, trial_limit=args.trial_limit, main_min=args.main_min)
        print(limit if limit is not None else "refused: " + ",".join(problems))
        return 0 if limit is not None else EXIT["refused"]
    if args.out is None or args.stage is None:
        print("--stage and --out are required", file=sys.stderr)
        return EXIT["usage"]
    config = CONFIGS[args.stage]
    try:
        validate_config(config)
        if Path(args.out).name != config["out_name"]:
            raise ValueError(f"--out must be named {config['out_name']}")
        if (args.stage == "main") != (args.trial is not None):
            raise ValueError("--trial is required for main and only for main")
    except ValueError as error:
        print(f"usage: {error}", file=sys.stderr)
        return EXIT["usage"]
    try:
        rec = Recorder(Path(args.out))
    except OSError as error:
        print(f"cannot create the output (it must be new): {type(error).__name__}", file=sys.stderr)
        return EXIT["usage"]

    started = time.monotonic()
    status, detail = "error", {}
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def on_signal(signum: int, _frame: Any) -> None:
        raise Terminated(signum)

    try:
        for s in previous:
            signal.signal(s, on_signal)
        header = {"kind": "header", "schema": SCHEMA,
                  "run_id": f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{os.getpid()}",
                  "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": config}
        try:
            prov = provenance()
        except ProbeStop:
            rec.write(header)
            raise
        rec.write({**header, **prov})
        if args.stage == "main":
            problems = check_trial(Path(args.trial), prov)
            if problems:
                raise ProbeStop("refused", "trial_not_ok", {"problems": problems})
        others = other_gpu_processes()
        rec.write({"kind": "gpu_gate", "ok": not others, "other_entries": len(others),
                   "nvidia_smi_failed": any(o.startswith("nvidia-smi failed") for o in others)})
        if others:
            print(f"GPU is not free or nvidia-smi failed ({len(others)} entries); refusing to run", file=sys.stderr)
            raise ProbeStop("refused", "gpu_not_free")
        run_probe(config, rec)
        status = "ok"
    except ProbeStop as stop:
        status, detail = stop.status, {"reason": stop.reason, **stop.detail}
    except BaseException as error:  # noqa: BLE001 - recorded, then the exit code says error
        status, detail = "error", {"reason": "exception", "error_type": type(error).__name__,
                                   "message": scrub(str(error))}
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    try:
        if status != "ok":
            rec.write({"kind": "failure", "status": status, **detail})
        rec.write({"kind": "end", "status": status, "exit_code": EXIT[status],
                   "elapsed_s": time.monotonic() - started, "rows_before_end": rec.rows})
    finally:
        rec.close()
    print(f"{status}: {rec.rows} rows in {rec.path.name}")
    return EXIT[status]


if __name__ == "__main__":
    sys.exit(main())
