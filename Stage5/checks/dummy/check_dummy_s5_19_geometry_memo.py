"""CPU checks of the geometry memo (memo plan v3 VB-C1 / VB-C2, Policy I-7a). No GPU, no private data.

  VB-C1  the memo logic on CPU fake geometry ops (deterministic stand-ins with the custom ops' signatures and
         output specs) inside a real non-reentrant torch.utils.checkpoint: record / replay, every always-on check
         (order, count, scalars, input meta, input values read by finalize(), region identity, in-place versions,
         output spec), early stop vs abnormal exceptions, release, the verify mode, install / restore identity.
  VB-C2  the integration on the V1 stub model (FX-STUB, CPU): M-1 keeps its checkpoint call and never installs;
         train_epoch with the memo restores the entry points; an injected value mismatch stops BEFORE any
         optimizer step; recompute in the requested record, the training contract and resume; the CLI.

Run on the real machine (torch on CPU only):
    CUDA_VISIBLE_DEVICES= "$PY" Stage5/checks/dummy/check_dummy_s5_19_geometry_memo.py
Prints one line per case and "<n> cases, <f> failed"; exit 0 only when every case passes.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop  # noqa: E402

from stage5.s519 import geometry_memo as gm  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402

CASES: list[tuple[str, bool, str]] = []


def case(name: str):
    def deco(fn):
        try:
            fn()
            CASES.append((name, True, ""))
        except Exception as error:  # noqa: BLE001
            CASES.append((name, False, f"{type(error).__name__}: {error}"))
        return fn
    return deco


def memo_reason(fn) -> str:
    """Run fn; return the geometry_memo_invalid reason it raised (directly or re-wrapped), else fail."""
    try:
        fn()
    except S519Error as error:
        if error.code != "geometry_memo_invalid":
            raise AssertionError(f"other code {error.code}") from error
        return str(error.details.get("reason"))
    raise AssertionError("no geometry_memo_invalid")


# ------------------------------------------------------------------------------------- fake geometry ops
def fake_fps(xyz, npoint):
    return torch.argsort(xyz[..., 0], dim=1)[:, :int(npoint)].to(torch.int32)


def fake_ball_query(radius, nsample, xyz, new_xyz):
    d = torch.cdist(new_xyz, xyz)
    return torch.topk(d, int(nsample), dim=-1, largest=False).indices.to(torch.int32)


def fake_three_nn(unknown, known):
    d = torch.cdist(unknown, known)
    top = torch.topk(d, 3, dim=-1, largest=False)
    return top.values.to(torch.float32), top.indices.to(torch.int32)


FPS_IMPL = {"fn": fake_fps}  # what a new FakeSA uses as sample_fn (a case may swap it)


class FakeSA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sample_fn = FPS_IMPL["fn"]


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sa = FakeSA()
        self.w = nn.Parameter(torch.linspace(0.5, 1.5, 4))


def fake_targets():
    return gm._Targets(FakeSA, SimpleNamespace(ball_query=fake_ball_query),
                       SimpleNamespace(three_nn=fake_three_nn))


def region_fn(model, targets, behaviour):
    """One checkpoint region: FPS -> gather -> ball query -> three_nn -> learned features. behaviour(call_no,
    stage) lets a case change what the RECOMPUTE (call 2) does."""
    calls = {"n": 0}

    def run(xyz, feats):
        calls["n"] += 1
        n = calls["n"]
        npoint = behaviour(n, "npoint", xyz.shape[1] // 2)
        idx = model.sa.sample_fn(behaviour(n, "fps_xyz", xyz), npoint)
        sub = torch.gather(xyz, 1, idx.long().unsqueeze(-1).expand(-1, -1, 3)).contiguous()
        sub = behaviour(n, "sub", sub)
        if behaviour(n, "swap", False):
            d, i3 = targets.upsampling.three_nn(xyz, sub)
            nb = targets.group.ball_query(0.5, 4, xyz, sub)
        else:
            nb = targets.group.ball_query(0.5, 4, xyz, sub)
            d, i3 = targets.upsampling.three_nn(xyz, sub)
        if behaviour(n, "extra", False):
            targets.group.ball_query(0.5, 4, xyz, sub)
        f = feats * model.w
        out = f[0, nb.long().flatten()].sum()
        if not behaviour(n, "skip_tail", False):
            weight = 1.0 / (d + 1e-3)
            out = out + (f[0][i3.long()[0]] * weight[0].unsqueeze(-1)).sum()
        behaviour(n, "after", sub)
        return out

    return run


def plain(n, stage, value):
    return value


def inputs(seed=0, n=16):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, n, 3, generator=g), torch.rand(1, n, 4, generator=g)


def step(behaviour=plain, *, memo=True, early_stop=False, verify=False, mutate=None, finalize=True, windows=1):
    """Forward + backward of `windows` regions; returns (grad of w, session, summary)."""
    model, targets = FakeModel(), fake_targets()
    session = gm.GeometryMemoSession(verify=verify) if memo else None
    install = gm.installed(model, targets) if memo else contextlib.nullcontext()
    with install, set_checkpoint_early_stop(early_stop):
        total = 0
        for k in range(windows):
            xyz, feats = inputs(k)
            fn = region_fn(model, targets, behaviour)
            if memo:
                total = total + checkpoint(fn, xyz, feats, use_reentrant=False, context_fn=session.context_fn(k, "full"))
            else:
                total = total + checkpoint(fn, xyz, feats, use_reentrant=False)
        if mutate is not None:
            mutate(session)
        try:
            total.backward()
            summary = session.finalize() if (memo and finalize) else None
        except BaseException as error:
            if session is not None:
                session.release()
                session.reraise(error)
            raise
    return model.w.grad.clone(), session, summary


# ------------------------------------------------------------------------------------- VB-C1
@case("C1 record/replay: gradient bitwise equal to plain M-1, every record replayed, values checked")
def _():
    ref, _, _ = step(memo=False, windows=2)
    got, session, summary = step(windows=2)
    assert torch.equal(ref, got), (ref, got)
    assert summary["regions"] == 2 and summary["recorded"] == 6 and summary["replayed"] == 6
    assert summary["truncated"] == 0 and summary["value_checks"] > 0 and session.finalized


@case("C1 early stop on (torch default): no error, truncated recomputes allowed, gradient equal")
def _():
    ref, _, _ = step(memo=False, early_stop=True)
    got, _, summary = step(early_stop=True)
    assert torch.equal(ref, got) and summary["replayed"] <= summary["recorded"]


@case("C1 verify mode: every replayed op re-run and equal")
def _():
    _, session, summary = step(verify=True)
    assert summary["verified"] == 3


@case("C1 verify mode: a differing re-run is refused (verify_output_differs)")
def _():
    state = {"n": 0}
    original = fake_fps

    def flaky(xyz, npoint):
        state["n"] += 1
        out = original(xyz, npoint)
        return out.flip(1).contiguous() if state["n"] == 2 else out  # call 1: record, call 2: verify re-run
    FPS_IMPL["fn"] = flaky
    try:
        assert memo_reason(lambda: step(verify=True)) == "verify_output_differs"
    finally:
        FPS_IMPL["fn"] = fake_fps


for _label, _behaviour, _reason in (
        ("order (swap ball query / three_nn)", lambda n, s, v: (True if (n == 2 and s == "swap") else v), "replay_order"),
        ("an extra call (overflow)", lambda n, s, v: (True if (n == 2 and s == "extra") else v), "replay_overflow"),
        ("scalar argument (npoint)", lambda n, s, v: (v - 1 if (n == 2 and s == "npoint") else v), "replay_scalars"),
        ("input meta (shape)", lambda n, s, v: (v[:, :-1].contiguous() if (n == 2 and s == "sub") else v), "replay_input_meta"),
        ("input meta (dtype)", lambda n, s, v: (v.double() if (n == 2 and s == "sub") else v), "replay_input_meta"),
        ("input meta (device, meta tensor)", lambda n, s, v: (v.to("meta") if (n == 2 and s == "sub") else v),
         "replay_input_meta")):
    case(f"C1 replay refuses: {_label}")(lambda b=_behaviour, r=_reason: (
        None if memo_reason(lambda: step(b)) == r else (_ for _ in ()).throw(AssertionError(memo_reason(lambda: step(b))))))


@case("C1 replay refuses: fewer calls on a normal recompute end (replay_count)")
def _():
    model, targets = FakeModel(), fake_targets()
    session = gm.GeometryMemoSession()
    with gm.installed(model, targets):
        region = gm.RegionMemo(session, (0, "full"))
        gm.ACTIVE.append(region)
        with region.recording():
            xyz, _ = inputs()
            model.sa.sample_fn(xyz, 8)
            model.sa.sample_fn(xyz, 8)
        gm.ACTIVE.pop()

        def short():
            gm.ACTIVE.append(region)
            try:
                with region.replaying((0, "full")):
                    model.sa.sample_fn(xyz, 8)
            finally:
                gm.ACTIVE.pop()
        assert memo_reason(short) == "replay_count"


@case("C1 input values: a different value of the same shape is caught by finalize (input_value_mismatch)")
def _():
    behaviour = lambda n, s, v: (v + 1e-3 if (n == 2 and s == "sub") else v)  # noqa: E731
    assert memo_reason(lambda: step(behaviour)) == "input_value_mismatch"


@case("C1 input values: the mismatch is not raised before finalize (the flag is read there, once)")
def _():
    behaviour = lambda n, s, v: (v + 1e-3 if (n == 2 and s == "sub") else v)  # noqa: E731
    _, session, summary = step(behaviour, finalize=False)
    assert summary is None and session.value_checks and not session.errors
    try:
        session.finalize()
    except S519Error as error:
        assert error.details["reason"] == "input_value_mismatch"
    else:
        raise AssertionError("finalize did not raise")
    assert session.value_checks == []


@case("C1 region identity: replaying another window's memo is refused (region_mismatch)")
def _():
    def mutate(session):
        session.regions[1].key = (0, "full")
    assert memo_reason(lambda: step(windows=2, mutate=mutate)) == "region_mismatch"


@case("C1 in-place: a recorded input changed in place after its use is refused (input_modified_in_place)")
def _():
    behaviour = lambda n, s, v: (v.add_(0.0) if (n == 1 and s == "after") else v)  # noqa: E731
    assert memo_reason(lambda: step(behaviour)) == "input_modified_in_place"


@case("C1 output spec: an op output of the wrong dtype is refused at record (output_dtype)")
def _():
    def bad_fps(xyz, npoint):
        return fake_fps(xyz, npoint).long()
    FPS_IMPL["fn"] = bad_fps
    try:
        assert memo_reason(lambda: step()) == "output_dtype"
    finally:
        FPS_IMPL["fn"] = fake_fps


@case("C1 output spec: shapes and tuple of every op as the custom ops return them")
def _():
    xyz, _ = inputs()
    sub = xyz[:, :8].contiguous()
    assert gm.output_spec_problem("fps", (8,), (xyz,), fake_fps(xyz, 8)) is None
    assert gm.output_spec_problem("ball_query", (0.5, 4), (xyz, sub), fake_ball_query(0.5, 4, xyz, sub)) is None
    assert gm.output_spec_problem("three_nn", (), (xyz, sub), fake_three_nn(xyz, sub)) is None
    assert gm.output_spec_problem("three_nn", (), (xyz, sub), fake_three_nn(xyz, sub)[0]) == "output_type"
    assert gm.output_spec_problem("fps", (7,), (xyz,), fake_fps(xyz, 8)) == "output_shape"


@case("C1 output spec: tuple length, device, type and shape branches")
def _():
    xyz, _ = inputs()
    sub = xyz[:, :8].contiguous()
    dist, idx = fake_three_nn(xyz, sub)
    assert gm.output_spec_problem("three_nn", (), (xyz, sub), (dist, idx, idx)) == "output_tuple_length"
    assert gm.output_spec_problem("three_nn", (), (xyz, sub), (dist.to("meta"), idx)) == "output_device"
    assert gm.output_spec_problem("fps", (8,), (xyz,), (fake_fps(xyz, 8),)) == "output_type"
    assert gm.output_spec_problem("fps", (8,), (xyz,), [fake_fps(xyz, 8)]) == "output_type"
    assert gm.output_spec_problem("ball_query", (0.5, 4), (xyz, sub), fake_ball_query(0.5, 3, xyz, sub)) == "output_shape"
    assert gm.output_spec_problem("three_nn", (), (xyz, sub), (dist.double(), idx)) == "output_dtype"


@case("C1 second replay of a region is refused (replayed_twice)")
def _():
    _, session, _ = step(finalize=False)
    region = session.regions[0]
    assert memo_reason(lambda: region.replaying(region.key).__enter__()) == "replayed_twice"


@case("C1 abnormal exception in the recompute: recorded and reported as geometry_memo_invalid")
def _():
    def behaviour(n, s, v):
        if n == 2 and s == "sub":
            raise RuntimeError("boom in recompute")
        return v
    assert memo_reason(lambda: step(behaviour)) == "recompute_exception"


@case("C1 release: after finalize no record or input reference is kept")
def _():
    _, session, _ = step(windows=2)
    assert all(r.calls == [] and r.released for r in session.regions) and session.value_checks == []


@case("C1 release: recorded tensors are freed after backward + finalize")
def _():
    holder = {}

    def behaviour(n, s, v):
        if n == 1 and s == "sub":
            holder["ref"] = weakref.ref(v)
        return v
    step(behaviour)
    assert holder["ref"]() is None


@case("C1 no backward (z_v = 0): finalize releases every region, nothing replayed")
def _():
    model, targets = FakeModel(), fake_targets()
    session = gm.GeometryMemoSession()
    with gm.installed(model, targets):
        xyz, feats = inputs()
        checkpoint(region_fn(model, targets, plain), xyz, feats, use_reentrant=False, context_fn=session.context_fn(0, "full"))
        summary = session.finalize()
    assert summary["not_recomputed"] == 1 and summary["replayed"] == 0
    assert session.regions[0].calls == []


@case("C1 exception in the forward: release leaves no reference")
def _():
    model, targets = FakeModel(), fake_targets()
    session = gm.GeometryMemoSession()

    def behaviour(n, s, v):
        if s == "after":
            raise RuntimeError("forward failure")
        return v
    with gm.installed(model, targets):
        xyz, feats = inputs()
        try:
            checkpoint(region_fn(model, targets, behaviour), xyz, feats, use_reentrant=False,
                       context_fn=session.context_fn(0, "full"))
        except RuntimeError:
            session.release()
    assert session.regions[0].calls == [] and session.regions[0].released


@case("C1 install/restore: wrappers installed, originals restored by identity, state reported")
def _():
    model, targets = FakeModel(), fake_targets()
    originals = (model.sa.sample_fn, targets.group.ball_query, targets.upsampling.three_nn)
    with gm.installed(model, targets) as installation:
        state = gm.entry_points_state(model, targets)
        assert state == {"fps": "memo_wrapper", "ball_query": "memo_wrapper", "three_nn": "memo_wrapper"}
        assert not installation.restored()
    assert (model.sa.sample_fn, targets.group.ball_query, targets.upsampling.three_nn) == originals
    assert all(a is b for a, b in zip((model.sa.sample_fn, targets.group.ball_query, targets.upsampling.three_nn),
                                       originals))
    assert gm.entry_points_state(model, targets) == {"fps": "original", "ball_query": "original", "three_nn": "original"}


@case("C1 install: a second installation in the process is refused; restore happens on exceptions too")
def _():
    model, targets = FakeModel(), fake_targets()
    original = targets.group.ball_query
    try:
        with gm.installed(model, targets):
            try:
                gm.Installation(FakeModel(), fake_targets())
            except S519Error:
                pass
            else:
                raise AssertionError("second install accepted")
            raise KeyError("leave")
    except KeyError:
        pass
    assert targets.group.ball_query is original and gm.Installation._active is None


@case("C1 wrappers pass through when no memo is active (evaluation inside an install)")
def _():
    model, targets = FakeModel(), fake_targets()
    xyz, _ = inputs()
    with gm.installed(model, targets):
        assert torch.equal(model.sa.sample_fn(xyz, 8), fake_fps(xyz, 8))


@case("C1 recompute mode names")
def _():
    assert gm.check_recompute_mode("m1") == "m1" and gm.check_recompute_mode("m1_geometry_memo")
    try:
        gm.check_recompute_mode("m3")
    except S519Error as error:
        assert error.code == "config_invalid"
    else:
        raise AssertionError("accepted")
    assert gm.early_stop_error_type() is not None


# ------------------------------------------------------------------------------------- VB-C2 (V1 stub, CPU)
import s5_19_v1_fixtures as fx  # noqa: E402

fx.install_stub_backbone()
from stage5.s519 import model as model_mod  # noqa: E402
from stage5.s519 import trainer  # noqa: E402
from stage5.s519.config import active_record, build_training_contract, requested_record  # noqa: E402
from stage5.s519.state import check_resume_request, spec_from_record  # noqa: E402


def windows_of(setup, video=0):
    from stage5.s519.video_data import load_video

    v = load_video(setup["dataset"], setup["index"].videos[video])
    return [trainer.move_window_batch(w.batch, torch.device("cpu")) for w in v.windows]


@case("C2 M-1 keeps its checkpoint call (no context_fn) and does not install; memo passes context_fn")
def _():
    for preset in ("C0", "C1-1"):
        setup = fx.training_setup(preset, [(24, "mixed")])
        seen = []
        real = model_mod.checkpoint

        def spy(*args, **kwargs):
            seen.append(sorted(kwargs))
            return real(*args, **kwargs)
        targets = gm.default_targets()
        before = (targets.group.ball_query, targets.upsampling.three_nn)
        with fx.patched(model_mod, "checkpoint", spy):
            setup["model"].forward_video(windows_of(setup), use_checkpoint=True)
            assert seen and all(k == ["use_reentrant"] for k in seen), seen
            assert (targets.group.ball_query, targets.upsampling.three_nn) == before
            seen.clear()
            session = gm.GeometryMemoSession()
            setup["model"].forward_video(windows_of(setup), use_checkpoint=True, geometry_memo=session)
            session.release()
            assert seen and all(k == ["context_fn", "use_reentrant"] for k in seen), seen


@case("C2 forward_video refuses a memo without checkpoint or a non-session value")
def _():
    setup = fx.training_setup("C0", [(24, "mixed")])
    for kwargs in ({"use_checkpoint": False, "geometry_memo": gm.GeometryMemoSession()},
                   {"use_checkpoint": True, "geometry_memo": True}):
        try:
            setup["model"].forward_video(windows_of(setup), **kwargs)
        except S519Error as error:
            assert error.code == "config_invalid"
        else:
            raise AssertionError(kwargs)


@case("C2 train_epoch with the memo: updates happen and the real entry points are restored afterwards")
def _():
    setup = fx.training_setup("C0", [(24, "mixed"), (16, "mixed")])
    targets = gm.default_targets()
    before = (targets.group.ball_query, targets.upsampling.three_nn)
    result = trainer.train_epoch(model=setup["model"], optimizer=setup["optimizer"], dataset=setup["dataset"],
                                 index=setup["index"], sampler=setup["sampler"], epoch=1,
                                 device=torch.device("cpu"), geometry_memo=True)
    assert result.updates >= 1
    assert targets.group.ball_query is before[0] and targets.upsampling.three_nn is before[1]
    assert gm.Installation._active is None


@case("C2 train_epoch: an injected value mismatch stops BEFORE any optimizer step (parameters unchanged)")
def _():
    setup = fx.training_setup("C0", [(24, "mixed"), (16, "mixed")])
    model, optimizer = setup["model"], setup["optimizer"]
    original = model.forward_video
    steps = {"n": 0}
    real_step = optimizer.step

    def counting_step(*a, **k):
        steps["n"] += 1
        return real_step(*a, **k)

    def injected(batches, *, use_checkpoint, geometry_memo=None):
        out = original(batches, use_checkpoint=use_checkpoint, geometry_memo=geometry_memo)
        geometry_memo.add_value_check({"injected": True}, torch.tensor(True))
        return out
    before = fx.state_items(model)
    with fx.patched(model, "forward_video", injected), fx.patched(optimizer, "step", counting_step):
        reason = memo_reason(lambda: trainer.train_epoch(
            model=model, optimizer=optimizer, dataset=setup["dataset"], index=setup["index"],
            sampler=setup["sampler"], epoch=1, device=torch.device("cpu"), geometry_memo=True))
    assert reason == "input_value_mismatch" and steps["n"] == 0
    assert fx.states_equal(before, fx.state_items(model)) and gm.Installation._active is None


@case("C2 train_epoch refuses the memo without checkpointing, and a non-bool flag")
def _():
    setup = fx.training_setup("C0", [(24, "mixed")])
    kw = dict(model=setup["model"], optimizer=setup["optimizer"], dataset=setup["dataset"], index=setup["index"],
              sampler=setup["sampler"], epoch=1, device=torch.device("cpu"))
    try:
        trainer.train_epoch(**kw, use_checkpoint=False, geometry_memo=True)
    except S519Error as error:
        assert error.code == "config_invalid"
    else:
        raise AssertionError("accepted")
    try:
        trainer.train_epoch(**kw, geometry_memo=1)
    except TypeError:
        pass
    else:
        raise AssertionError("accepted")


KW = dict(run_seed=100, split_manifest="m", split_manifest_sha256="a" * 64, train_identity_sha256="b" * 64,
          validation_identity_sha256="c" * 64, base_index_fingerprint="d" * 64)


@case("C2 contract: recompute is required, recorded, hashed; invalid values refused")
def _():
    try:
        build_training_contract(**KW)
    except TypeError:
        pass
    else:
        raise AssertionError("no recompute accepted")
    m1, memo = build_training_contract(**KW, recompute="m1"), build_training_contract(**KW, recompute="m1_geometry_memo")
    assert m1["training_contract"]["recompute"] == {"mode": "m1", "memo_version": None}
    assert memo["training_contract"]["recompute"] == {"mode": "m1_geometry_memo", "memo_version": gm.MEMO_VERSION}
    assert m1["training_contract_sha256"] != memo["training_contract_sha256"]
    try:
        build_training_contract(**KW, recompute="m2")
    except S519Error as error:
        assert error.code == "config_invalid"
    else:
        raise AssertionError("m2 accepted")
    assert requested_record(preset="C0", run_seed=100, recompute="m1_geometry_memo")["recompute"] == "m1_geometry_memo"


@case("C2 resume: a saved memo contract and a requested m1 contract differ (resume_contract_mismatch), and vice versa")
def _():
    setup = fx.training_setup("C0", [(24, "mixed")])
    active = active_record(setup["model"].spec, setup["model"])
    for saved_mode, requested_mode in (("m1_geometry_memo", "m1"), ("m1", "m1_geometry_memo")):
        saved = build_training_contract(**KW, recompute=saved_mode)
        record = {"active_sha256": active["active_sha256"], "training_contract": saved["training_contract"],
                  "training_contract_sha256": saved["training_contract_sha256"]}
        requested = build_training_contract(**KW, recompute=requested_mode)["training_contract"]
        try:
            check_resume_request(record, requested_active_sha256=active["active_sha256"],
                                 requested_training_contract=requested)
        except S519Error as error:
            assert error.code == "resume_contract_mismatch"
        else:
            raise AssertionError((saved_mode, requested_mode))
        check_resume_request(record, requested_active_sha256=active["active_sha256"],
                             requested_training_contract=saved["training_contract"])


@case("C2 checkpoint record: requested and contracted recompute must agree (checkpoint_spec_invalid)")
def _():
    model = fx.build("C0", 100)
    active = active_record(model.spec, model)
    contract = build_training_contract(**KW, recompute="m1_geometry_memo")
    record = {"active": active["active"], "training_contract": contract["training_contract"],
              "requested": requested_record(preset="C0", run_seed=100, recompute="m1_geometry_memo")}
    spec_from_record(record)
    record["requested"] = requested_record(preset="C0", run_seed=100, recompute="m1")
    try:
        spec_from_record(record)
    except S519Error as error:
        assert error.code == "checkpoint_spec_invalid"
    else:
        raise AssertionError("accepted")


def _record(requested_mode="m1_geometry_memo", contract_value="default", requested_value="default"):
    model = fx.build("C0", 100)
    active = active_record(model.spec, model)
    contract = build_training_contract(**KW, recompute="m1_geometry_memo" if requested_mode not in gm.RECOMPUTE_MODES
                                       else requested_mode)["training_contract"]
    requested = requested_record(preset="C0", run_seed=100, recompute="m1")
    requested["recompute"] = requested_mode if requested_value == "default" else requested_value
    if contract_value != "default":
        contract["recompute"] = contract_value
    return {"active": active["active"], "training_contract": contract, "requested": requested}


def _drop(record, side):
    record["requested" if side == "requested" else "training_contract"].pop("recompute")
    return record


for _label, _make in (
        ("the same unknown mode on both sides", lambda: _record("m2", {"mode": "m2", "memo_version": None})),
        ("contracted recompute as a string", lambda: _record("m1", "m1")),
        ("memo_version missing", lambda: _record("m1_geometry_memo", {"mode": "m1_geometry_memo"})),
        ("memo_version True", lambda: _record("m1_geometry_memo", {"mode": "m1_geometry_memo", "memo_version": True})),
        ("memo_version 1.0", lambda: _record("m1_geometry_memo", {"mode": "m1_geometry_memo", "memo_version": 1.0})),
        ("memo_version 2", lambda: _record("m1_geometry_memo", {"mode": "m1_geometry_memo", "memo_version": 2})),
        ("m1 with memo_version 1", lambda: _record("m1", {"mode": "m1", "memo_version": 1})),
        ("an extra key", lambda: _record("m1", {"mode": "m1", "memo_version": None, "extra": 0})),
        ("contract mode differs from requested", lambda: _record("m1", {"mode": "m1_geometry_memo", "memo_version": 1})),
        ("requested only", lambda: _drop(_record("m1"), "contract")),
        ("contract only", lambda: _drop(_record("m1"), "requested")),
        ("explicit null in requested", lambda: _record("m1", requested_value=None)),
        ("requested mode not a str", lambda: _record("m1", requested_value=["m1"]))):
    def _schema(make=_make):
        try:
            spec_from_record(make())
        except S519Error as error:
            assert error.code == "checkpoint_spec_invalid", error.code
        else:
            raise AssertionError("accepted")
    case(f"C2 recorded recompute schema rejects (MB-C1): {_label}")(_schema)


@case("C2 recorded recompute schema accepts the two builder outputs exactly")
def _():
    for mode in gm.RECOMPUTE_MODES:
        spec_from_record(_record(mode))
        assert gm.contract_recompute(mode) == build_training_contract(**KW, recompute=mode)["training_contract"]["recompute"]


@case("C2 checkpoint record: an old record without recompute (seed 42, 75b794d) still loads")
def _():
    model = fx.build("C0", 42)
    active = active_record(model.spec, model)
    contract = build_training_contract(**{**KW, "run_seed": 42}, recompute="m1")["training_contract"]
    contract.pop("recompute")
    requested = requested_record(preset="C0", run_seed=42, recompute="m1")
    requested.pop("recompute")
    spec_from_record({"active": active["active"], "training_contract": contract, "requested": requested})


@case("C2 CLI: --recompute is required and only m1 / m1_geometry_memo are accepted")
def _():
    import train_stage5_s5_19 as cli

    base = ["--preset", "C0", "--seed", "100", "--mode", "new", "--stop_after_epoch", "1", "--output_root", "o",
            "--train_list", "t", "--val_list", "v", "--sanity_list", "s", "--split_manifest", "m", "--init_artifact", "i",
            "--input_check_record", "r", "--approved_pins_sha256", "a" * 64]
    for extra in ([], ["--recompute", "m3"]):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                cli.parse_args(base + extra)
            except SystemExit:
                continue
        raise AssertionError(extra)
    assert cli.parse_args(base + ["--recompute", "m1_geometry_memo"]).recompute == "m1_geometry_memo"


failed = [c for c in CASES if not c[1]]
for name, ok, why in CASES:
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {why}" if why else ""))
print(f"{len(CASES)} cases, {len(failed)} failed")
sys.exit(1 if failed else 0)
