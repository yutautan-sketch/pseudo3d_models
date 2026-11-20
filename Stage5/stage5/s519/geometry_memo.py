"""Geometry memo for the M-1 checkpoint recompute (`m1_geometry_memo`, Policy I-7a; memo plan v3, report 318).

The checkpoint regions stay those of M-1 (C0: the whole window path; C1/C2: region A). In the recompute of a
non-reentrant checkpoint, the outputs of the parameter-free geometry ops (FPS, ball query, three_nn) are replayed
from what the first forward recorded; every learned-feature op is recomputed as before, so no gradient path is cut.

Checks while replaying (plan 2.1), against the ACTUAL call, not against the stored output alone:
  1 op name and order        2 no more calls than recorded       3 scalar arguments (npoint / radius, nsample)
  4 input shape, dtype, device                                    6 region identity (window, region kind)
  in-place: the version counter of each recorded input is unchanged (at replay and when the region is released)
  output spec: the replayed output matches what the op returns for these arguments (type, tuple length, shape,
               dtype, device)
  5 input values: compared on the GPU without a sync; the flags are read once by finalize(), which the trainer
    calls right after the video's backward and before any group normalisation / clip / optimizer step.
  7 a recompute that ends normally consumed every record.
The checkpoint early-stop exception passes through (recorded as truncated); any other exception is recorded as
abnormal and passes through. Records and input references are released at the end of each recompute; a second
replay of a region is refused. Every violation raises S519Error("geometry_memo_invalid").

verify=True (verification only, never in formal training) also re-runs each geometry op in the recompute and
requires a bitwise-equal output.

The replacements are installed only for the duration of a memo training epoch (installed()), and restored with
an identity check, so a plain M-1 run and every evaluation call the original functions.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import torch

from .errors import S519Error

MEMO_VERSION = 1
RECOMPUTE_MODES = ("m1", "m1_geometry_memo")
OP_NAMES = ("fps", "ball_query", "three_nn")


def early_stop_error_type() -> type[BaseException] | None:
    """torch's internal early-stop signal of the non-reentrant checkpoint (torch 2.x), or None if absent."""
    from torch.utils import checkpoint as ckpt

    kind = getattr(ckpt, "_StopRecomputationError", None)
    return kind if isinstance(kind, type) and issubclass(kind, BaseException) else None


def _fail(reason: str, **detail: Any) -> S519Error:
    return S519Error("geometry_memo_invalid", f"geometry memo: {reason} {detail}", reason=reason, **detail)


# ----------------------------------------------------------------------------------------------- call specs
def split_call(name: str, args: Sequence[Any]) -> tuple[tuple[Any, ...], tuple[torch.Tensor, ...]]:
    """(scalar arguments, input tensors) of one geometry op call."""
    if name == "fps":            # furthest_point_sample(xyz, npoint)
        xyz, npoint = args
        return (int(npoint),), (xyz,)
    if name == "ball_query":     # ball_query(radius, nsample, xyz, new_xyz)
        radius, nsample, xyz, new_xyz = args
        return (float(radius), int(nsample)), (xyz, new_xyz)
    if name == "three_nn":       # three_nn(unknown, known)
        unknown, known = args
        return (), (unknown, known)
    raise _fail("unknown_op", op=name)


def expected_output(name: str, scalars: tuple[Any, ...], inputs: tuple[torch.Tensor, ...]) -> list[tuple]:
    """[(shape, dtype)] of the op's output for these arguments; the device is that of the first input."""
    batch = int(inputs[0].shape[0])
    if name == "fps":
        return [((batch, scalars[0]), torch.int32)]
    if name == "ball_query":
        return [((batch, int(inputs[1].shape[1]), scalars[1]), torch.int32)]
    n = int(inputs[0].shape[1])
    return [((batch, n, 3), torch.float32), ((batch, n, 3), torch.int32)]


def output_spec_problem(name: str, scalars: tuple[Any, ...], inputs: tuple[torch.Tensor, ...], output: Any) -> str | None:
    parts = output if isinstance(output, tuple) else (output,)
    expected = expected_output(name, scalars, inputs)
    if (name == "three_nn") != isinstance(output, tuple):
        return "output_type"
    if len(parts) != len(expected):
        return "output_tuple_length"
    for part, (shape, dtype) in zip(parts, expected):
        if not torch.is_tensor(part):
            return "output_type"
        if tuple(part.shape) != shape:
            return "output_shape"
        if part.dtype != dtype:
            return "output_dtype"
        if part.device != inputs[0].device:
            return "output_device"
    return None


def _meta(tensors: Sequence[torch.Tensor]) -> tuple:
    return tuple((tuple(t.shape), t.dtype, t.device) for t in tensors)


# ----------------------------------------------------------------------------------------------- memo
@dataclass
class _Call:
    name: str
    scalars: tuple[Any, ...]
    inputs: tuple[torch.Tensor, ...]
    versions: tuple[int, ...]
    meta: tuple
    output: Any


@dataclass
class RegionMemo:
    """Record/replay of one checkpoint region (one window)."""

    session: "GeometryMemoSession"
    key: tuple[int, str]                  # (window index, region kind)
    mode: str = "off"
    calls: list[_Call] = field(default_factory=list)
    cursor: int = 0
    recorded: int = 0
    replays: list[dict[str, Any]] = field(default_factory=list)
    released: bool = False
    op_counts: dict[str, int] = field(default_factory=dict)   # recorded calls per op (kept after release)

    def record(self, name: str, args: Sequence[Any], fn: Callable[..., Any]) -> Any:
        scalars, inputs = split_call(name, args)
        output = fn(*args)
        problem = output_spec_problem(name, scalars, inputs, output)
        if problem:
            raise self.session.error(problem, region=self.key, op=name, index=len(self.calls), at="record")
        self.calls.append(_Call(name, scalars, inputs, tuple(t._version for t in inputs), _meta(inputs), output))
        self.recorded += 1
        self.op_counts[name] = self.op_counts.get(name, 0) + 1
        return output

    def replay(self, name: str, args: Sequence[Any], fn: Callable[..., Any]) -> Any:
        where = {"region": self.key, "op": name, "index": self.cursor}
        if self.cursor >= len(self.calls):
            raise self.session.error("replay_overflow", **where, recorded=len(self.calls))
        call = self.calls[self.cursor]
        if call.name != name:
            raise self.session.error("replay_order", **where, recorded_op=call.name)
        scalars, inputs = split_call(name, args)
        if scalars != call.scalars:
            raise self.session.error("replay_scalars", **where)
        if _meta(inputs) != call.meta:
            raise self.session.error("replay_input_meta", **where)
        if tuple(t._version for t in call.inputs) != call.versions:
            raise self.session.error("input_modified_in_place", **where)
        problem = output_spec_problem(name, scalars, inputs, call.output)
        if problem:
            raise self.session.error(problem, **where, at="replay")
        for position, (fresh, saved) in enumerate(zip(inputs, call.inputs)):
            if fresh is not saved:  # check 5: on the device, no sync; read by finalize()
                self.session.add_value_check({**where, "input": position}, (fresh != saved).any())
        if self.session.verify:
            again = fn(*args)
            again_parts = again if isinstance(again, tuple) else (again,)
            saved_parts = call.output if isinstance(call.output, tuple) else (call.output,)
            if len(again_parts) != len(saved_parts) or not all(
                    tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and torch.equal(a, b)
                    for a, b in zip(again_parts, saved_parts)):
                raise self.session.error("verify_output_differs", **where)
            self.session.verified += 1
        self.cursor += 1
        return call.output

    def release(self) -> None:
        for index, call in enumerate(self.calls):
            if tuple(t._version for t in call.inputs) != call.versions:
                self.calls = []
                raise self.session.error("input_modified_in_place", region=self.key, op=call.name, index=index,
                                         at="release")
        self.calls = []
        self.released = True

    @contextlib.contextmanager
    def recording(self) -> Iterator[None]:
        if self.mode != "off" or self.recorded:
            raise self.session.error("region_recorded_twice", region=self.key)
        self.mode = "record"
        try:
            yield
        finally:
            self.mode = "off"

    @contextlib.contextmanager
    def replaying(self, expected_key: tuple[int, str]) -> Iterator[None]:
        if self.key != expected_key:
            raise self.session.error("region_mismatch", region=self.key, expected=expected_key)
        if self.released or self.replays:
            raise self.session.error("replayed_twice", region=self.key)
        self.mode, self.cursor = "replay", 0
        early_stop = self.session.early_stop_type
        try:
            yield
        except BaseException as error:
            truncated = early_stop is not None and isinstance(error, early_stop)
            self.replays.append({"consumed": self.cursor, "recorded": len(self.calls), "completed": False,
                                 "truncated": truncated})
            if not truncated:
                self.session.note_abnormal(self.key, error)
            self.mode = "off"
            self.release()
            raise
        self.replays.append({"consumed": self.cursor, "recorded": len(self.calls), "completed": True,
                             "truncated": False})
        self.mode = "off"
        consumed, recorded = self.cursor, len(self.calls)
        self.release()
        if consumed != recorded:
            raise self.session.error("replay_count", region=self.key, consumed=consumed, recorded=recorded)


ACTIVE: list[RegionMemo] = []  # stack; the innermost region is used


def _memoized(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(*args: Any) -> Any:
        region = ACTIVE[-1] if ACTIVE else None
        if region is None or region.mode == "off":
            return fn(*args)
        if region.mode == "record":
            return region.record(name, args, fn)
        return region.replay(name, args, fn)
    wrapper._s519_geometry_memo = (name, fn)  # type: ignore[attr-defined]
    return wrapper


class GeometryMemoSession:
    """The memo of one video's forward/backward. Create one per video, pass it to forward_video, call finalize()
    after the backward (or instead of it when there is no backward) and release() on any exception path."""

    def __init__(self, *, verify: bool = False) -> None:
        self.verify = bool(verify)
        self.regions: list[RegionMemo] = []
        self.value_checks: list[tuple[dict[str, Any], torch.Tensor]] = []
        self.errors: list[dict[str, Any]] = []
        self.verified = 0
        self.finalized = False
        self.early_stop_type = early_stop_error_type()

    # -- errors
    def error(self, reason: str, **detail: Any) -> S519Error:
        entry = {"reason": reason, **{k: v for k, v in detail.items()}}
        self.errors.append(entry)
        return _fail(reason, **{k: v for k, v in detail.items()})

    def note_abnormal(self, key: tuple[int, str], error: BaseException) -> None:
        if not (isinstance(error, S519Error) and getattr(error, "code", None) == "geometry_memo_invalid"):
            self.errors.append({"reason": "recompute_exception", "region": key, "type": type(error).__name__})

    def add_value_check(self, where: dict[str, Any], flag: torch.Tensor) -> None:
        self.value_checks.append((where, flag))

    # -- regions
    def context_fn(self, window: int, kind: str) -> Callable[[], tuple]:
        """For checkpoint(..., context_fn=...): forward records, recompute replays (region identity checked)."""
        region = RegionMemo(self, (int(window), str(kind)))
        self.regions.append(region)
        return self._contexts(region, region.key)

    @staticmethod
    def _contexts(region: RegionMemo, expected_key: tuple[int, str]) -> Callable[[], tuple]:
        @contextlib.contextmanager
        def forward() -> Iterator[None]:
            ACTIVE.append(region)
            try:
                with region.recording():
                    yield
            finally:
                ACTIVE.pop()

        @contextlib.contextmanager
        def recompute() -> Iterator[None]:
            ACTIVE.append(region)
            try:
                with region.replaying(expected_key):
                    yield
            finally:
                ACTIVE.pop()

        return lambda: (forward(), recompute())

    # -- end of the video
    def finalize(self) -> dict[str, Any]:
        """Read the value flags (one sync), raise on any recorded problem, release everything. Call it after the
        video's backward and BEFORE any optimizer step; call it also when the video had no backward."""
        try:
            if self.errors:
                first = self.errors[0]
                raise _fail(first["reason"], **{k: v for k, v in first.items() if k != "reason"})
            if self.value_checks:
                flags = torch.stack([flag.reshape(()) for _, flag in self.value_checks]).to("cpu")
                bad = [where for (where, _), flag in zip(self.value_checks, flags.tolist()) if flag]
                if bad:
                    raise _fail("input_value_mismatch", first=bad[0], count=len(bad))
            for region in self.regions:
                if len(region.replays) > 1:
                    raise _fail("replayed_twice", region=region.key)
            summary = {"regions": len(self.regions),
                       "recorded": sum(r.recorded for r in self.regions),
                       "replayed": sum(rep["consumed"] for r in self.regions for rep in r.replays),
                       "truncated": sum(rep["truncated"] for r in self.regions for rep in r.replays),
                       "not_recomputed": sum(not r.replays for r in self.regions),
                       "value_checks": len(self.value_checks), "verified": self.verified,
                       "per_region": [{"key": list(r.key), "recorded": r.recorded, "ops": dict(r.op_counts),
                                       "replayed": [rep["consumed"] for rep in r.replays],
                                       "truncated": [rep["truncated"] for rep in r.replays]}
                                      for r in self.regions]}
            return summary
        finally:
            self.release()
            self.finalized = True

    def release(self) -> None:
        """Drop every record, input reference and flag (also on exception paths)."""
        for region in self.regions:
            region.calls = []
            region.released = True
            region.mode = "off"
        self.value_checks = []

    def reraise(self, error: BaseException) -> None:
        """An exception left the backward: if the memo recorded a violation, report that (the autograd engine may
        re-wrap the original S519Error)."""
        if self.errors and not (isinstance(error, S519Error) and getattr(error, "code", None) == "geometry_memo_invalid"):
            first = self.errors[0]
            raise _fail(first["reason"], **{k: v for k, v in first.items() if k != "reason"}) from error


# ----------------------------------------------------------------------------------------------- install
@dataclass
class _Targets:
    sa_class: type
    group: Any
    upsampling: Any


def default_targets() -> _Targets:
    from openpoints.models.backbone.pointnext import SetAbstraction
    from openpoints.models.layers import group as group_mod
    from openpoints.models.layers import upsampling as up_mod

    return _Targets(SetAbstraction, group_mod, up_mod)


class Installation:
    """Replace the three geometry entry points; restore() puts back the very same objects (checked with `is`)."""

    _active: "Installation | None" = None

    def __init__(self, model: torch.nn.Module, targets: _Targets | None = None) -> None:
        if Installation._active is not None:
            raise S519Error("geometry_memo_invalid", "geometry memo is already installed in this process")
        if early_stop_error_type() is None:
            raise S519Error("geometry_memo_invalid", "torch has no checkpoint early-stop type (unsupported version)")
        self.targets = targets or default_targets()
        self.instances = [m for m in model.modules() if isinstance(m, self.targets.sa_class) and hasattr(m, "sample_fn")]
        self.originals = {"ball_query": self.targets.group.ball_query, "three_nn": self.targets.upsampling.three_nn,
                          "sample_fn": [m.sample_fn for m in self.instances]}
        for original in [self.originals["ball_query"], self.originals["three_nn"], *self.originals["sample_fn"]]:
            if hasattr(original, "_s519_geometry_memo"):
                raise S519Error("geometry_memo_invalid", "a geometry entry point is already wrapped")
        for module, original in zip(self.instances, self.originals["sample_fn"]):
            module.sample_fn = _memoized("fps", original)
        self.targets.group.ball_query = _memoized("ball_query", self.originals["ball_query"])
        self.targets.upsampling.three_nn = _memoized("three_nn", self.originals["three_nn"])
        Installation._active = self

    def restore(self) -> None:
        for module, original in zip(self.instances, self.originals["sample_fn"]):
            module.sample_fn = original
        self.targets.group.ball_query = self.originals["ball_query"]
        self.targets.upsampling.three_nn = self.originals["three_nn"]
        Installation._active = None
        if not self.restored():
            raise S519Error("geometry_memo_invalid", "the geometry entry points were not restored")

    def restored(self) -> bool:
        return (self.targets.group.ball_query is self.originals["ball_query"]
                and self.targets.upsampling.three_nn is self.originals["three_nn"]
                and all(m.sample_fn is o for m, o in zip(self.instances, self.originals["sample_fn"])))


def entry_points_state(model: torch.nn.Module, targets: _Targets | None = None) -> dict[str, str]:
    """Which function each entry point is now: 'original' or 'memo_wrapper' (recorded per verification step)."""
    targets = targets or default_targets()
    fps = {("memo_wrapper" if hasattr(m.sample_fn, "_s519_geometry_memo") else "original")
           for m in model.modules() if isinstance(m, targets.sa_class) and hasattr(m, "sample_fn")}
    return {"fps": ",".join(sorted(fps)) or "none",
            "ball_query": "memo_wrapper" if hasattr(targets.group.ball_query, "_s519_geometry_memo") else "original",
            "three_nn": "memo_wrapper" if hasattr(targets.upsampling.three_nn, "_s519_geometry_memo") else "original"}


@contextlib.contextmanager
def installed(model: torch.nn.Module, targets: _Targets | None = None) -> Iterator[Installation]:
    installation = Installation(model, targets)
    try:
        yield installation
    finally:
        installation.restore()


def check_recompute_mode(mode: Any) -> str:
    if type(mode) is not str or mode not in RECOMPUTE_MODES:
        raise S519Error("config_invalid", f"recompute must be one of {RECOMPUTE_MODES}, got {mode!r}")
    return mode


def contract_recompute(mode: str) -> dict[str, Any]:
    """The training contract's `recompute` for a mode (the one definition; the builder and the saved-record check use
    it): m1 -> memo_version None, m1_geometry_memo -> memo_version MEMO_VERSION (an int, never bool or float)."""
    check_recompute_mode(mode)
    return {"mode": mode, "memo_version": MEMO_VERSION if mode == "m1_geometry_memo" else None}


def check_recorded_recompute(requested: Any, contract: Any) -> str | None:
    """Saved requested record + training contract (report 321 MB-C1). Both without the key: a record written before the
    mode existed (the M-1 runs of 75b794d) -> None. Otherwise both must have it, the requested value must be an allowed
    mode string and the contract value exactly contract_recompute(mode), with exact types. Returns the mode."""
    if not isinstance(requested, dict) or not isinstance(contract, dict):
        raise S519Error("checkpoint_spec_invalid", "the requested record or the training contract is not a mapping")
    has_requested, has_contract = "recompute" in requested, "recompute" in contract
    if not has_requested and not has_contract:
        return None
    if has_requested != has_contract:
        raise S519Error("checkpoint_spec_invalid", "recompute is recorded on one side only")
    mode, saved = requested["recompute"], contract["recompute"]
    if type(mode) is not str or mode not in RECOMPUTE_MODES:
        raise S519Error("checkpoint_spec_invalid", f"unknown recorded recompute mode {mode!r}")
    expected = contract_recompute(mode)
    if type(saved) is not dict or set(saved) != set(expected) or type(saved["mode"]) is not str \
            or saved["mode"] != mode or type(saved["memo_version"]) is not type(expected["memo_version"]) \
            or saved["memo_version"] != expected["memo_version"]:
        raise S519Error("checkpoint_spec_invalid", f"the contracted recompute {saved!r} is not the one of {mode!r}")
    return mode
