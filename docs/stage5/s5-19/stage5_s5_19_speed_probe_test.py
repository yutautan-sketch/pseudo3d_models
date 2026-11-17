"""CPU checks of stage5_s5_19_speed_probe.py (report 305, SP-R2..R4). No GPU, no model, no private data.

Run on the real machine with the environment's python (torch on CPU only):
    CUDA_VISIBLE_DEVICES= "$PY" docs/stage5/s5-19/stage5_s5_19_speed_probe_test.py
It prints one line per case and "<n> cases, <f> failed"; the exit code is 0 only when every case passes.
Temporary files go to a fresh directory under the system temp dir and are removed at the end.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_s5_19_speed_probe as P  # noqa: E402
import torch  # noqa: E402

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


def expect_raises(kind, fn, reason: str | None = None):
    try:
        fn()
    except kind as error:
        if reason is not None and getattr(error, "reason", None) != reason:
            raise AssertionError(f"reason {getattr(error, 'reason', None)!r} != {reason!r}")
        return error
    raise AssertionError(f"{kind.__name__} not raised")


def args(*extra: str) -> argparse.Namespace:
    return P.make_parser().parse_args(["--stage", "trial", "--out", "o.jsonl", *extra])


TMP = Path(tempfile.mkdtemp(prefix="s519_probe_test_"))


# ------------------------------------------------------------------------------------- config (SP-R4)
@case("config: defaults accepted, out recorded by base name only")
def _():
    c = P.build_config(P.make_parser().parse_args(["--stage", "main", "--out", "/a/b/c/x.jsonl"]))
    assert c["out_name"] == "x.jsonl" and "/" not in json.dumps(c)


for _bad, _why in ((["--presets", "C9"], "unknown preset"), (["--presets", "C0,C0"], "repeated preset"),
                   (["--presets", ""], "empty preset"), (["--modes", "memo,m1"], "m1 not first"),
                   (["--modes", "m1,memo_verify"], "verify is not a speed mode"),
                   (["--modes", "m1,m1"], "repeated mode"), (["--repeats", "0"], "repeats 0"),
                   (["--repeats", "-1"], "repeats negative"), (["--repeats", "11"], "repeats over 10"),
                   (["--video", "100,52266"], "window under 768"), (["--video", ""], "empty video"),
                   (["--window-sizes", "x"], "not integers"), (["--no-ckpt-budget-gib", "nan"], "budget nan"),
                   (["--no-ckpt-budget-gib", "inf"], "budget inf"), (["--no-ckpt-budget-gib", "0"], "budget 0"),
                   (["--profile", "--profile-video", "1"], "profile index out of range")):
    case(f"config rejects: {_why}")(lambda b=_bad: expect_raises(ValueError, lambda: P.build_config(args(*b))))


@case("config: there is no --allow-shared option")
def _():
    with contextlib.redirect_stderr(io.StringIO()):
        expect_raises(SystemExit, lambda: P.make_parser().parse_args(["--stage", "trial", "--out", "o", "--allow-shared"]))


@case("main: bad config exits 2 and creates no output")
def _():
    out = TMP / "bad.jsonl"
    with contextlib.redirect_stderr(io.StringIO()):
        rc = P.main(["--stage", "trial", "--out", str(out), "--repeats", "0"])
    assert rc == 2 and not out.exists()


@case("main: existing output is refused (exit 2) and left unchanged")
def _():
    out = TMP / "exists.jsonl"
    out.write_text("keep\n")
    with contextlib.redirect_stderr(io.StringIO()):
        rc = P.main(["--stage", "trial", "--out", str(out)])
    assert rc == 2 and out.read_text() == "keep\n"


@case("main: output in a missing directory is refused before any GPU work (exit 2)")
def _():
    with contextlib.redirect_stderr(io.StringIO()):
        rc = P.main(["--stage", "trial", "--out", str(TMP / "no" / "dir.jsonl")])
    assert rc == 2


def _run_with_gpu_list(entries):
    out = TMP / f"gate_{len(list(TMP.iterdir()))}.jsonl"
    original = P.other_gpu_processes
    P.other_gpu_processes = lambda: entries
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            rc = P.main(["--stage", "trial", "--out", str(out)])
    finally:
        P.other_gpu_processes = original
    return rc, [json.loads(line) for line in out.read_text().splitlines()]


@case("gpu gate: another compute process -> refused (exit 3), header/gate/failure/end rows written")
def _():
    rc, rows = _run_with_gpu_list(["123, /x/y/python, 7000 MiB"])
    assert rc == 3 and [r["kind"] for r in rows] == ["header", "gpu_gate", "failure", "end"]
    assert rows[-1]["status"] == "refused" and rows[1]["ok"] is False and "/x/y" not in json.dumps(rows)


@case("gpu gate: nvidia-smi failure -> refused (exit 3)")
def _():
    rc, rows = _run_with_gpu_list(["nvidia-smi failed: FileNotFoundError"])
    assert rc == 3 and rows[1]["nvidia_smi_failed"] is True and rows[-1]["status"] == "refused"


@case("gpu gate: nvidia-smi query failure is reported as a failure entry")
def _():
    original = subprocess.run

    def broken(*a, **k):
        raise subprocess.CalledProcessError(9, "nvidia-smi")
    subprocess.run = broken
    try:
        got = P.other_gpu_processes()
    finally:
        subprocess.run = original
    assert got and got[0].startswith("nvidia-smi failed")


@case("header: schema, run id, sources hashes, config; no argv and no absolute path")
def _():
    _, rows = _run_with_gpu_list(["1, p, 1 MiB"])
    h = rows[0]
    assert h["schema"] == P.SCHEMA and h["run_id"] and len(h["sources_sha256"]) == len(P.SOURCES)
    assert "argv" not in h and h["config"]["out_name"].endswith(".jsonl")
    assert all(v is None or len(v) == 64 for v in h["sources_sha256"].values()) and len(h["script_sha256"]) == 64


# ------------------------------------------------------------------------------------- record (SP-R3)
@case("recorder: rows are on disk right after each write (seq numbered)")
def _():
    rec = P.Recorder(TMP / "rec.jsonl")
    rec.write({"kind": "a"})
    first = (TMP / "rec.jsonl").read_text().splitlines()
    rec.write({"kind": "b"})
    rec.close()
    lines = [json.loads(x) for x in (TMP / "rec.jsonl").read_text().splitlines()]
    assert len(first) == 1 and [r["seq"] for r in lines] == [0, 1]


@case("recorder: refuses NaN/Inf instead of writing them as numbers")
def _():
    rec = P.Recorder(TMP / "nan.jsonl")
    expect_raises(ValueError, lambda: rec.write({"x": math.nan}))
    rec.close()


@case("scrub: path-like tokens removed, long text cut")
def _():
    s = P.scrub("cannot open /home/u/env/lib/a.py and C:/x/y: bad " + "z" * 500)
    assert "/home" not in s and "<path>" in s and s.endswith("...(cut)")


@case("none guard: estimate, budget and free memory kept apart; both must fit")
def _():
    ok = P.none_guard(100_000, 20.0, 30 * 2**30)
    over_budget = P.none_guard(2_000_000, 20.0, 31 * 2**30)
    over_free = P.none_guard(1_000_000, 20.0, 10 * 2**30)
    assert ok["run"] and ok["none_estimate_is_bound"] is False
    assert not over_budget["run"] and "estimate_over_budget" in over_budget["skip_reasons"]
    assert not over_free["run"] and over_free["skip_reasons"] == ["estimate_over_free_memory"]


# ------------------------------------------------------------------------------------- memo (SP-R2)
def _op(fn_value):
    calls = []

    def fn(*a):
        calls.append(a)
        return fn_value() if callable(fn_value) else fn_value
    return fn, calls


def _record(memo, wrapped_calls):
    P.ACTIVE.append(memo)
    try:
        with memo.recording():
            for w in wrapped_calls:
                w()
    finally:
        P.ACTIVE.pop()


def _replay(memo, wrapped_calls):
    P.ACTIVE.append(memo)
    try:
        with memo.replaying():
            for w in wrapped_calls:
                w()
    finally:
        P.ACTIVE.pop()


IDX = torch.arange(6, dtype=torch.int32).reshape(1, 6)
PAIR = (torch.ones(1, 4, 3), torch.arange(12, dtype=torch.int32).reshape(1, 4, 3))


@case("memo: record then verified replay returns the recorded objects, all verified")
def _():
    fps_fn, _ = _op(IDX)
    nn_fn, _ = _op(PAIR)
    fps, nn = P._memoized("fps", fps_fn), P._memoized("three_nn", nn_fn)
    memo = P.GeometryMemo(verify=True)
    _record(memo, [lambda: fps(1), lambda: nn(2)])
    _replay(memo, [lambda: fps(1), lambda: nn(2)])
    s = P.check_replays([memo], require_complete=True)
    assert s["memo_items"] == 2 and s["memo_items_replayed"] == 2 and s["memo_items_verified"] == 2
    assert s["memo_bytes"] == IDX.numel() * 4 + 12 * 4 + 12 * 4


@case("memo: wrapping twice keeps one wrapper")
def _():
    fn, _ = _op(IDX)
    w = P._memoized("fps", fn)
    assert P._memoized("fps", w) is w


@case("memo: no active memo -> plain call")
def _():
    fn, calls = _op(IDX)
    assert P._memoized("fps", fn)(5) is IDX and calls == [(5,)]


for _name, _fresh in (("value", lambda: IDX + 1), ("dtype", lambda: IDX.long()), ("shape", lambda: IDX[:, :5]),
                      ("type", lambda: (IDX,)), ):
    def _mismatch(fresh=_fresh, name=_name):
        values = iter([IDX, fresh()])
        fn, _ = _op(lambda: next(values))
        w = P._memoized("fps", fn)
        memo = P.GeometryMemo(verify=True)
        _record(memo, [lambda: w(0)])
        err = expect_raises(P.MemoError, lambda: _replay(memo, [lambda: w(0)]), "replay_mismatch")
        assert err.detail["difference"] == name and memo.errors and memo.replays[0]["completed"] is False
    case(f"memo verify: {_name} difference stops (MemoError, error kept on the memo)")(_mismatch)


@case("memo verify: tuple length difference stops")
def _():
    values = iter([PAIR, PAIR[:1]])
    fn, _ = _op(lambda: next(values))
    w = P._memoized("three_nn", fn)
    memo = P.GeometryMemo(verify=True)
    _record(memo, [lambda: w(0)])
    err = expect_raises(P.MemoError, lambda: _replay(memo, [lambda: w(0)]), "replay_mismatch")
    assert err.detail["difference"] == "tuple_length"


@case("memo verify: device difference is detected by same_output")
def _():
    class FakeDevice:
        shape, dtype, device = (1, 6), torch.int32, "meta-x"

        def equal(self, other):
            return True
    assert P.same_output(FakeDevice(), IDX) == "device"


@case("memo replay: order difference stops")
def _():
    a, _ = _op(IDX)
    b, _ = _op(PAIR)
    fa, fb = P._memoized("fps", a), P._memoized("ball_query", b)
    memo = P.GeometryMemo(verify=False)
    _record(memo, [lambda: fa(0), lambda: fb(0)])
    expect_raises(P.MemoError, lambda: _replay(memo, [lambda: fb(0), lambda: fa(0)]), "replay_order")


@case("memo replay: more calls than records stops (overflow)")
def _():
    a, _ = _op(IDX)
    fa = P._memoized("fps", a)
    memo = P.GeometryMemo(verify=False)
    _record(memo, [lambda: fa(0)])
    expect_raises(P.MemoError, lambda: _replay(memo, [lambda: fa(0), lambda: fa(0)]), "replay_overflow")


@case("memo replay: fewer calls on a normal exit stops (count)")
def _():
    a, _ = _op(IDX)
    fa = P._memoized("fps", a)
    memo = P.GeometryMemo(verify=False)
    _record(memo, [lambda: fa(0), lambda: fa(0)])
    expect_raises(P.MemoError, lambda: _replay(memo, [lambda: fa(0)]), "replay_count")


@case("memo replay: a passing exception (early stop) is re-raised unchanged, consumed recorded")
def _():
    class EarlyStop(Exception):
        pass
    a, _ = _op(IDX)
    fa = P._memoized("fps", a)
    memo = P.GeometryMemo(verify=False)
    _record(memo, [lambda: fa(0), lambda: fa(0)])

    def stop():
        raise EarlyStop()
    expect_raises(EarlyStop, lambda: _replay(memo, [lambda: fa(0), stop]))
    assert memo.replays == [{"consumed": 1, "total": 2, "completed": False}] and not memo.errors


def _memo_with(replays, items=1, errors=()):
    m = P.GeometryMemo(verify=False)
    m.items = [("fps", IDX)] * items
    m.replays = list(replays)
    m.errors = list(errors)
    return m


@case("check_replays: truncated replay allowed only without require_complete")
def _():
    m = _memo_with([{"consumed": 1, "total": 2, "completed": False}], items=2)
    s = P.check_replays([m], require_complete=False)
    assert s["memo_regions_truncated"] == 1 and s["memo_items_replayed"] == 1
    expect_raises(P.MemoError, lambda: P.check_replays([m], require_complete=True), "replay_incomplete")


for _label, _memos, _reason in (
        ("no regions", [], "no_memo_regions"),
        ("region not replayed", [_memo_with([])], "region_replay_count"),
        ("region replayed twice", [_memo_with([{"consumed": 1, "total": 1, "completed": True}] * 2)], "region_replay_count"),
        ("region without records", [_memo_with([{"consumed": 0, "total": 0, "completed": True}], items=0)], "region_without_records"),
        ("error kept on the memo", [_memo_with([{"consumed": 1, "total": 1, "completed": True}], errors=[{"reason": "replay_mismatch"}])], "replay_mismatch")):
    case(f"check_replays rejects: {_label}")(
        lambda ms=_memos, r=_reason: expect_raises(P.MemoError, lambda: P.check_replays(ms, require_complete=False), r))


# ------------------------------------------------------------------------------------- comparisons (SP-R2)
G = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([[3.0]])}


@case("grads: identical -> ok, global and per-parameter 0")
def _():
    r = P.compare_grads({k: v.clone() for k, v in G.items()}, G)
    assert r["status"] == "ok" and r["global_rel_l2"] == 0.0 and r["params_differing"] == 0


@case("grads: small difference -> ok with per-parameter values (top list)")
def _():
    r = P.compare_grads({"a": G["a"] * 1.001, "b": G["b"]}, G)
    assert r["status"] == "ok" and r["params_differing"] == 1 and r["per_param_top"][0]["name"] == "a"
    assert 0 < r["global_rel_l2"] < r["per_param_rel_l2_max"]


for _label, _a, _b, _why in (
        ("key sets differ", {"a": G["a"]}, G, "key_sets_differ"),
        ("missing gradient (None)", {"a": None, "b": G["b"]}, G, "none:a"),
        ("NaN gradient", {"a": torch.tensor([math.nan, 1.0]), "b": G["b"]}, G, "non_finite:a"),
        ("Inf in the reference", G, {"a": torch.tensor([math.inf, 1.0]), "b": G["b"]}, "non_finite:b"),
        ("empty reference", {}, {}, "reference_empty"),
        ("zero reference with a difference", {"a": torch.tensor([1.0, 0.0])}, {"a": torch.zeros(2)},
         "zero_reference_with_difference")):
    def _invalid(a=_a, b=_b, why=_why):
        r = P.compare_grads(a, b)
        assert r["status"] == "invalid" and why in r["reasons"], r
        assert "global_rel_l2" not in r
    case(f"grads invalid (never a number): {_label}")(_invalid)


@case("logits: equal / value / shape / count")
def _():
    a = [torch.zeros(1, 4, 2), torch.ones(1, 3, 2)]
    assert P.compare_logits(a, [t.clone() for t in a]) == {"equal": True}
    assert P.compare_logits(a, [a[0], a[1] + 1e-7])["reason"] == "value"
    assert P.compare_logits(a, [a[0], torch.ones(1, 2, 2)])["reason"] == "shape"
    assert P.compare_logits(a, a[:1])["reason"] == "window_count"


# ------------------------------------------------------------------------------------- trial gate (SP-R4)
def _trial(rows):
    path = TMP / f"trial_{len(list(TMP.iterdir()))}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


HEADER = {"kind": "header", "schema": P.SCHEMA, "config": {"stage": "trial", "presets": ["C0"], "videos": [[1000]]}}
VERIFY = {"kind": "verify", "preset": "C0", "video": 0, "status": "pass"}
END = {"kind": "end", "status": "ok"}


@case("trial check: a complete passing trial is ok")
def _():
    assert P.check_trial(_trial([HEADER, VERIFY, END])) == []


for _label, _rows, _problem in (
        ("end not ok", [HEADER, VERIFY, {"kind": "end", "status": "verify_failed"}], "end_not_ok"),
        ("no end row (killed)", [HEADER, VERIFY], "end_not_ok"),
        ("failure row", [HEADER, VERIFY, {"kind": "failure"}, END], "failure_row"),
        ("verify missing", [HEADER, END], "verify_missing"),
        ("main record given", [{**HEADER, "config": {**HEADER["config"], "stage": "main"}}, VERIFY, END], "not_a_trial"),
        ("wrong schema", [{**HEADER, "schema": "old"}, VERIFY, END], "no_header_or_schema")):
    case(f"trial check rejects: {_label}")(lambda rows=_rows, p=_problem: (
        None if p in P.check_trial(_trial(rows)) else (_ for _ in ()).throw(AssertionError(P.check_trial(_trial(rows))))))


@case("trial check: unreadable file")
def _():
    assert P.check_trial(TMP / "missing.jsonl")[0].startswith("unreadable")


@case("main --check-trial: exit 0 for ok, 3 otherwise, no output created")
def _():
    good, bad = _trial([HEADER, VERIFY, END]), _trial([HEADER])
    with contextlib.redirect_stdout(io.StringIO()):
        assert P.main(["--check-trial", str(good)]) == 0 and P.main(["--check-trial", str(bad)]) == 3


# ------------------------------------------------------------------------------------------------- report
for path in sorted(TMP.iterdir()):
    path.unlink()
TMP.rmdir()
failed = [c for c in CASES if not c[1]]
for name, ok, why in CASES:
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {why}" if why else ""))
print(f"{len(CASES)} cases, {len(failed)} failed")
sys.exit(1 if failed else 0)
