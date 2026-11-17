"""CPU checks of stage5_s5_19_speed_probe.py (reports 305 and 308). No GPU, no model, no private data.

Run on the real machine with the environment's python (torch on CPU only):
    CUDA_VISIBLE_DEVICES= "$PY" docs/stage5/s5-19/stage5_s5_19_speed_probe_test.py
It prints one line per case and "<n> cases, <f> failed"; the exit code is 0 only when every case passes.
Temporary files go to a fresh directory under the system temp dir and are removed at the end.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_s5_19_speed_probe as P  # noqa: E402
import torch  # noqa: E402

CASES: list[tuple[str, bool, str]] = []
TMP = Path(tempfile.mkdtemp(prefix="s519_probe_test_"))
_N = [0]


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


def fresh_dir() -> Path:
    _N[0] += 1
    d = TMP / f"d{_N[0]}"
    d.mkdir()
    return d


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = P.main(argv)
    return rc, out.getvalue() + err.getvalue()


# ------------------------------------------------------------------------------------- config (SP-R4)
@case("config: the fixed trial and main settings are valid; trial is C0+C1-1, 1 video of 3 windows, repeats 1")
def _():
    P.validate_config(P.TRIAL_CONFIG)
    P.validate_config(P.MAIN_CONFIG)
    t = P.TRIAL_CONFIG
    assert t["presets"] == ["C0", "C1-1"] and t["videos"] == [[52266] * 3] and t["repeats"] == 1
    assert P.MAIN_CONFIG["no_ckpt_budget_gib"] == 12.0 and t["no_ckpt_budget_gib"] == 12.0


for _key, _value, _why in (
        ("presets", ["C9"], "unknown preset"), ("presets", ["C0", "C0"], "repeated preset"), ("presets", [], "no preset"),
        ("modes", ["memo", "m1"], "m1 not first"), ("modes", ["m1", "memo_verify"], "verify is not a speed mode"),
        ("modes", ["m1", "m1"], "repeated mode"), ("repeats", 0, "repeats 0"), ("repeats", -1, "repeats negative"),
        ("repeats", 11, "repeats over 10"), ("repeats", 1.0, "repeats not int"),
        ("videos", [[100, 52266]], "window under 768"), ("videos", [[]], "empty video"), ("videos", [], "no video"),
        ("window_sizes", [52266.5], "window not int"), ("no_ckpt_budget_gib", math.nan, "budget nan"),
        ("no_ckpt_budget_gib", math.inf, "budget inf"), ("no_ckpt_budget_gib", 0.0, "budget 0"),
        ("profile_video", 1, "profile index out of range"), ("out_name", "x.jsonl", "out name"),
        ("stage", "other", "stage")):
    def _bad(key=_key, value=_value):
        c = copy.deepcopy(P.TRIAL_CONFIG)
        c[key] = value
        expect_raises(ValueError, lambda: P.validate_config(c))
    case(f"config rejects: {_why}")(_bad)


@case("cli: there is no --allow-shared and no free setting option")
def _():
    for extra in (["--allow-shared"], ["--presets", "C0"], ["--repeats", "1"]):
        with contextlib.redirect_stderr(io.StringIO()):
            expect_raises(SystemExit, lambda e=extra: P.make_parser().parse_args(["--stage", "trial", "--out", "o", *e]))


for _label, _argv in (("wrong output name", ["--stage", "trial", "--out", "{d}/x.jsonl"]),
                      ("main without --trial", ["--stage", "main", "--out", "{d}/main.jsonl"]),
                      ("trial with --trial", ["--stage", "trial", "--out", "{d}/trial.jsonl", "--trial", "{d}/t"]),
                      ("output in a missing directory", ["--stage", "trial", "--out", "{d}/no/trial.jsonl"])):
    def _usage(argv=_argv):
        d = fresh_dir()
        rc, _ = run_main([a.format(d=d) for a in argv])
        assert rc == 2 and not list(d.rglob("*.jsonl"))
    case(f"main: {_label} -> exit 2, no output")(_usage)


@case("main: an existing output is refused (exit 2) and left unchanged")
def _():
    d = fresh_dir()
    (d / "trial.jsonl").write_text("keep\n")
    rc, _ = run_main(["--stage", "trial", "--out", str(d / "trial.jsonl")])
    assert rc == 2 and (d / "trial.jsonl").read_text() == "keep\n"


def _gate(entries):
    d = fresh_dir()
    original = P.other_gpu_processes
    P.other_gpu_processes = lambda: entries
    try:
        rc, text = run_main(["--stage", "trial", "--out", str(d / "trial.jsonl")])
    finally:
        P.other_gpu_processes = original
    return rc, [json.loads(x) for x in (d / "trial.jsonl").read_text().splitlines()], text


@case("gpu gate: another process -> refused (exit 3); no process name or path in the record, stdout or stderr")
def _():
    rc, rows, text = _gate(["123, /home/someone/env/bin/python, 7000 MiB"])
    assert rc == 3 and [r["kind"] for r in rows] == ["header", "gpu_gate", "failure", "end"]
    assert rows[-1]["status"] == "refused" and rows[1]["other_entries"] == 1
    assert "/home" not in json.dumps(rows) and "/home" not in text and "python" not in text


@case("gpu gate: nvidia-smi failure -> refused (exit 3)")
def _():
    rc, rows, _ = _gate(["nvidia-smi failed: FileNotFoundError"])
    assert rc == 3 and rows[1]["nvidia_smi_failed"] is True


@case("gpu gate: a failing nvidia-smi query is reported as a failure entry")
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


@case("header: schema, run id, fixed config, script/launcher/11 source hashes; no argv, no absolute path")
def _():
    _, rows, _ = _gate(["1, p, 1 MiB"])
    h = rows[0]
    assert h["schema"] == P.SCHEMA and h["run_id"] and h["config"] == P.TRIAL_CONFIG and "argv" not in h
    assert len(h["script_sha256"]) == 64 and len(h["launcher_sha256"]) == 64
    assert len(h["sources_sha256"]) == len(P.SOURCES) and None not in h["sources_sha256"].values()
    assert str(P.REPO) not in json.dumps(rows)


@case("provenance: an unavailable hash refuses (exit 3, hash_unavailable), never null in the header")
def _():
    d = fresh_dir()
    original = P.LAUNCHER
    P.LAUNCHER = d / "missing.sh"
    try:
        rc, _ = run_main(["--stage", "trial", "--out", str(d / "trial.jsonl")])
    finally:
        P.LAUNCHER = original
    rows = [json.loads(x) for x in (d / "trial.jsonl").read_text().splitlines()]
    assert rc == 3 and rows[-2]["reason"] == "hash_unavailable" and "launcher_sha256" not in rows[0]


# ------------------------------------------------------------------------------------- record (SP-R3)
@case("recorder: rows are on disk right after each write (seq numbered)")
def _():
    path = fresh_dir() / "rec.jsonl"
    rec = P.Recorder(path)
    rec.write({"kind": "a"})
    first = path.read_text().splitlines()
    rec.write({"kind": "b"})
    rec.close()
    assert len(first) == 1 and [json.loads(x)["seq"] for x in path.read_text().splitlines()] == [0, 1]


@case("recorder: refuses NaN/Inf instead of writing them as numbers")
def _():
    rec = P.Recorder(fresh_dir() / "nan.jsonl")
    expect_raises(ValueError, lambda: rec.write({"x": math.nan}))
    rec.close()


@case("scrub: path-like tokens removed, long text cut")
def _():
    s = P.scrub("cannot open /home/u/env/lib/a.py and C:/x/y: bad " + "z" * 500)
    assert "/home" not in s and "<path>" in s and s.endswith("...(cut)")


@case("none guard: estimate, budget and free memory kept apart; both must fit")
def _():
    ok = P.none_guard(100_000, 12.0, 30 * 2**30)
    over_budget = P.none_guard(1_320_000, 12.0, 31 * 2**30)
    over_free = P.none_guard(495_000, 12.0, 6 * 2**30)
    assert ok["run"] and ok["none_estimate_is_bound"] is False
    assert not over_budget["run"] and over_budget["skip_reasons"] == ["estimate_over_budget"]
    assert not over_free["run"] and over_free["skip_reasons"] == ["estimate_over_free_memory"]
    assert P.none_guard(495_000, 12.0, 30 * 2**30)["run"]  # main: the 3-window video fits 12 GiB


# ------------------------------------------------------------------------------------- memo (SP-R2)
def _op(fn_value):
    def fn(*a):
        return fn_value() if callable(fn_value) else fn_value
    return fn


def _within(memo, ctx, calls):
    P.ACTIVE.append(memo)
    try:
        with ctx():
            for c in calls:
                c()
    finally:
        P.ACTIVE.pop()


IDX = torch.arange(6, dtype=torch.int32).reshape(1, 6)
PAIR = (torch.ones(1, 4, 3), torch.arange(12, dtype=torch.int32).reshape(1, 4, 3))


@case("memo: record then verified replay returns the recorded objects, all verified")
def _():
    fps, nn = P._memoized("fps", _op(IDX)), P._memoized("three_nn", _op(PAIR))
    memo = P.GeometryMemo(verify=True)
    _within(memo, memo.recording, [lambda: fps(1), lambda: nn(2)])
    _within(memo, memo.replaying, [lambda: fps(1), lambda: nn(2)])
    s = P.check_replays([memo], require_complete=True)
    assert s["memo_items"] == 2 and s["memo_items_replayed"] == 2 and s["memo_items_verified"] == 2
    assert s["memo_bytes"] == 24 + 48 + 48


@case("memo: wrapping twice keeps one wrapper; no active memo -> plain call")
def _():
    w = P._memoized("fps", _op(IDX))
    assert P._memoized("fps", w) is w and w(5) is IDX


for _name, _fresh in (("value", lambda: IDX + 1), ("dtype", lambda: IDX.long()), ("shape", lambda: IDX[:, :5]),
                      ("type", lambda: (IDX,))):
    def _mismatch(fresh=_fresh, name=_name):
        values = iter([IDX, fresh()])
        w = P._memoized("fps", _op(lambda: next(values)))
        memo = P.GeometryMemo(verify=True)
        _within(memo, memo.recording, [lambda: w(0)])
        err = expect_raises(P.MemoError, lambda: _within(memo, memo.replaying, [lambda: w(0)]), "replay_mismatch")
        assert err.detail["difference"] == name and memo.errors and memo.replays[0]["completed"] is False
    case(f"memo verify: {_name} difference stops (MemoError, error kept on the memo)")(_mismatch)


@case("memo verify: tuple length difference stops")
def _():
    values = iter([PAIR, PAIR[:1]])
    w = P._memoized("three_nn", _op(lambda: next(values)))
    memo = P.GeometryMemo(verify=True)
    _within(memo, memo.recording, [lambda: w(0)])
    err = expect_raises(P.MemoError, lambda: _within(memo, memo.replaying, [lambda: w(0)]), "replay_mismatch")
    assert err.detail["difference"] == "tuple_length"


@case("memo verify: device difference is detected by same_output")
def _():
    class FakeDevice:
        shape, dtype, device = (1, 6), torch.int32, "meta-x"

        def equal(self, other):
            return True
    assert P.same_output(FakeDevice(), IDX) == "device"


@case("memo replay: order difference / overflow / count stop")
def _():
    fa, fb = P._memoized("fps", _op(IDX)), P._memoized("ball_query", _op(PAIR))
    m = P.GeometryMemo(verify=False)
    _within(m, m.recording, [lambda: fa(0), lambda: fb(0)])
    expect_raises(P.MemoError, lambda: _within(m, m.replaying, [lambda: fb(0)]), "replay_order")
    m = P.GeometryMemo(verify=False)
    _within(m, m.recording, [lambda: fa(0)])
    expect_raises(P.MemoError, lambda: _within(m, m.replaying, [lambda: fa(0), lambda: fa(0)]), "replay_overflow")
    m = P.GeometryMemo(verify=False)
    _within(m, m.recording, [lambda: fa(0), lambda: fa(0)])
    expect_raises(P.MemoError, lambda: _within(m, m.replaying, [lambda: fa(0)]), "replay_count")


@case("memo replay: a passing exception (early stop) is re-raised unchanged, consumed recorded")
def _():
    class EarlyStop(Exception):
        pass
    fa = P._memoized("fps", _op(IDX))
    m = P.GeometryMemo(verify=False)
    _within(m, m.recording, [lambda: fa(0), lambda: fa(0)])

    def stop():
        raise EarlyStop()
    expect_raises(EarlyStop, lambda: _within(m, m.replaying, [lambda: fa(0), stop]))
    assert m.replays == [{"consumed": 1, "total": 2, "completed": False}] and not m.errors


def _memo_with(replays, items=1, errors=()):
    m = P.GeometryMemo(verify=False)
    m.items, m.replays, m.errors = [("fps", IDX)] * items, list(replays), list(errors)
    return m


@case("check_replays: truncated replay allowed only without require_complete")
def _():
    m = _memo_with([{"consumed": 1, "total": 2, "completed": False}], items=2)
    assert P.check_replays([m], require_complete=False)["memo_regions_truncated"] == 1
    expect_raises(P.MemoError, lambda: P.check_replays([m], require_complete=True), "replay_incomplete")


for _label, _memos, _reason in (
        ("no regions", [], "no_memo_regions"),
        ("region not replayed", [_memo_with([])], "region_replay_count"),
        ("region replayed twice", [_memo_with([{"consumed": 1, "total": 1, "completed": True}] * 2)], "region_replay_count"),
        ("region without records", [_memo_with([{"consumed": 0, "total": 0, "completed": True}], items=0)], "region_without_records"),
        ("error kept on the memo", [_memo_with([{"consumed": 1, "total": 1, "completed": True}], errors=[{"reason": "replay_mismatch"}])], "replay_mismatch")):
    case(f"check_replays rejects: {_label}")(
        lambda ms=_memos, r=_reason: expect_raises(P.MemoError, lambda: P.check_replays(ms, require_complete=False), r))


# ------------------------------------------------------------------------------------- gradients (SP2-R1)
class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Linear(2, 2)
        self.b = torch.nn.Linear(2, 2)
        self.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)

    def forward(self, x, use_b=True):
        y = self.a(x)
        return (self.b(y) if use_b else y).sum()


def _grads(use_b=True, backward=True, seed=0):
    torch.manual_seed(seed)
    m = Tiny()
    m.zero_grad(set_to_none=True)
    if backward:
        m(torch.ones(1, 2), use_b).backward()
    return m, P.collect_grads(m)


@case("grads (collected): every trainable parameter present, frozen excluded, equal -> ok")
def _():
    m, a = _grads()
    _, b = _grads()
    expected = P.expected_grad_names(m, "C0")
    assert expected == ["a.bias", "a.weight", "b.bias", "b.weight"] and set(a) == set(expected)
    r = P.compare_grads(a, b, expected)
    assert r["status"] == "ok" and r["global_rel_l2"] == 0.0 and r["params_differing"] == 0


@case("grads (collected): the SAME parameter missing on both sides -> invalid (not dropped)")
def _():
    m, a = _grads(use_b=False)
    _, b = _grads(use_b=False)
    assert a["b.weight"] is None
    r = P.compare_grads(a, b, P.expected_grad_names(m, "C0"))
    assert r["status"] == "invalid" and "a:missing" in r["reasons"] and "b:missing" in r["reasons"]
    assert r["missing_count"] == 2 and "global_rel_l2" not in r


@case("grads (collected): missing on one side only -> invalid")
def _():
    m, a = _grads(use_b=False)
    _, b = _grads()
    r = P.compare_grads(a, b, P.expected_grad_names(m, "C0"))
    assert r["status"] == "invalid" and r["reasons"] == ["a:missing"]


@case("grads (collected): no backward at all -> invalid, every parameter missing")
def _():
    m, a = _grads(backward=False)
    _, b = _grads(backward=False)
    r = P.compare_grads(a, b, P.expected_grad_names(m, "C0"))
    assert r["status"] == "invalid" and r["missing_count"] == 4
    assert P.grad_problems(a, P.expected_grad_names(m, "C0")) == ["missing"]


@case("grads: shape difference is rejected before subtraction (no broadcast)")
def _():
    m, a = _grads()
    _, b = _grads()
    a["a.bias"] = a["a.bias"][:1]  # [1] would broadcast against [2]
    r = P.compare_grads(a, b, P.expected_grad_names(m, "C0"))
    assert r["status"] == "invalid" and r["reasons"] == ["shape_differs"]


@case("grads: dtype difference is rejected")
def _():
    m, a = _grads()
    _, b = _grads()
    a["a.bias"] = a["a.bias"].double()
    assert P.compare_grads(a, b, P.expected_grad_names(m, "C0"))["reasons"] == ["dtype_differs"]


@case("grads: small difference -> ok with per-parameter values")
def _():
    m, a = _grads()
    _, b = _grads()
    a["b.weight"] = a["b.weight"] * 1.001
    r = P.compare_grads(a, b, P.expected_grad_names(m, "C0"))
    assert r["status"] == "ok" and r["params_differing"] == 1 and r["per_param_top"][0]["name"] == "b.weight"


for _label, _mutate, _why in (
        ("NaN", lambda g: g.__setitem__("a.bias", torch.tensor([math.nan, 1.0])), "a:non_finite"),
        ("unexpected key", lambda g: g.__setitem__("extra", torch.ones(1)), "a:unexpected_keys"),
        ("zero reference with a difference", None, "zero_reference_with_difference")):
    def _invalid(mutate=_mutate, why=_why):
        m, a = _grads()
        _, b = _grads()
        if mutate is None:
            b["a.bias"] = torch.zeros_like(b["a.bias"])
            a["a.bias"] = torch.ones_like(a["a.bias"])
        else:
            mutate(a)
        r = P.compare_grads(a, b, P.expected_grad_names(m, "C0"))
        assert r["status"] == "invalid" and why in r["reasons"], r
    case(f"grads invalid (never a number): {_label}")(_invalid)


@case("grads: an empty expected set is invalid")
def _():
    assert "expected_empty" in P.grad_problems({}, [])


@case("logits: equal / value / shape / count")
def _():
    a = [torch.zeros(1, 4, 2), torch.ones(1, 3, 2)]
    assert P.compare_logits(a, [t.clone() for t in a]) == {"equal": True}
    assert P.compare_logits(a, [a[0], a[1] + 1e-7])["reason"] == "value"
    assert P.compare_logits(a, [a[0], torch.ones(1, 2, 2)])["reason"] == "shape"
    assert P.compare_logits(a, a[:1])["reason"] == "window_count"


# ------------------------------------------------------------------------------------- record check (SP2-R2)
PROV = {"script_sha256": "1" * 64, "launcher_sha256": "2" * 64, "sources_sha256": {s: "3" * 64 for s in P.SOURCES}}


def fixture(config, prov=PROV, none_skip_from=None):
    """A complete record shaped like run_probe() writes it (values synthetic)."""
    rows = [{"kind": "header", "schema": P.SCHEMA, "run_id": "x", "config": copy.deepcopy(config), **copy.deepcopy(prov)},
            {"kind": "gpu_gate", "ok": True, "other_entries": 0}, {"kind": "runtime"}]
    rows += [{"kind": "micro", "op": op, "n": n, "seconds_median": 0.01}
             for n in config["window_sizes"] for op in P.MICRO_OPS]
    for preset in config["presets"]:
        for v, sizes in enumerate(config["videos"]):
            c = {"preset": preset, "video": v, "windows": len(sizes)}
            rows.append({"kind": "verify", **c, "status": "pass", "memo_regions": len(sizes), "memo_items": 30,
                         "memo_items_replayed": 30, "memo_items_verified": 30, "memo_regions_truncated": 0,
                         "logits": {"equal": True}, "s_value_equal": True, "grads_vs_reference": {"status": "ok"},
                         "reference": {"checkpoint_early_stop": False}, "memo_verify": {"checkpoint_early_stop": False}})
            for mode in config["modes"]:
                for rep in range(config["repeats"] + 1):
                    if mode == "none" and none_skip_from is not None and rep == none_skip_from:
                        rows.append({"kind": "step", **c, "mode": mode, "rep": rep, "skipped": True,
                                     "skip_reasons": ["estimate_over_budget"]})
                        break
                    row = {"kind": "step", **c, "mode": mode, "rep": rep, "warmup": rep == 0,
                           "checkpoint_early_stop": True, "total_s": 1.0}
                    if not (mode == "m1" and rep in (0, 1)):
                        row["grads_vs_m1_rep1"] = {"status": "ok"}
                        row["logits_vs_m1_rep1"] = {"equal": True}
                    if mode == "m1" and rep == 2:
                        row["control"] = "sequential_vs_sequential_one_step"
                    if mode == "memo":
                        row.update({"memo_items": 30, "memo_items_replayed": 12})
                    rows.append(row)
            if config["repeats"] < 2:
                rows.append({"kind": "control", **c, "status": "not_measured"})
            if config["profile"] and v == config["profile_video"]:
                rows.append({"kind": "profile", **c, "checkpoint_early_stop": True, "table": "t"})
    rows.append({"kind": "end", "status": "ok", "exit_code": 0})
    return renumber(rows)


def renumber(rows):
    for i, r in enumerate(rows):
        r["seq"] = i
    return rows


def find(rows, **kv):
    return next(i for i, r in enumerate(rows) if all(r.get(k) == v for k, v in kv.items()))


@case("record check: a complete trial and a complete main record are ok")
def _():
    assert P.check_record(fixture(P.TRIAL_CONFIG), P.TRIAL_CONFIG, PROV) == []
    assert P.check_record(fixture(P.MAIN_CONFIG), P.MAIN_CONFIG, PROV) == []


@case("record check: mode none skipped (ending that mode) is allowed")
def _():
    assert P.check_record(fixture(P.MAIN_CONFIG, none_skip_from=0), P.MAIN_CONFIG, PROV) == []
    assert P.check_record(fixture(P.MAIN_CONFIG, none_skip_from=2), P.MAIN_CONFIG, PROV) == []


def _mut_delete_step(r):
    del r[find(r, kind="step", mode="memo", rep=1)]


def _mut_duplicate_step(r):
    r.insert(5, dict(r[find(r, kind="step", mode="memo", rep=1)]))


def _mut_memo_skip(r):
    r[find(r, kind="step", mode="memo", rep=1)].update(skipped=True, skip_reasons=["x"])


for _label, _mutate, _want in (
        ("a step deleted", _mut_delete_step, "steps"),
        ("a step duplicated", _mut_duplicate_step, "steps"),
        ("a skip of mode memo", _mut_memo_skip, "steps"),
        ("all steps deleted", lambda r: r.__setitem__(slice(None), [x for x in r if x["kind"] != "step"]), "steps"),
        ("micro missing", lambda r: r.__setitem__(slice(None), [x for x in r if x["kind"] != "micro"]), "micro"),
        ("profile missing", lambda r: r.__setitem__(slice(None), [x for x in r if x["kind"] != "profile"]), "profile"),
        ("control missing", lambda r: r.__setitem__(slice(None), [x for x in r if x["kind"] != "control"]), "control"),
        ("verify missing", lambda r: r.__setitem__(slice(None), [x for x in r if x["kind"] != "verify"]), "verify"),
        ("verify logits differ", lambda r: r[find(r, kind="verify")].__setitem__("logits", {"equal": False}), "verify"),
        ("verify replay incomplete", lambda r: r[find(r, kind="verify")].__setitem__("memo_items_replayed", 29), "verify"),
        ("verify grads invalid", lambda r: r[find(r, kind="verify")].__setitem__("grads_vs_reference", {"status": "invalid"}), "verify"),
        ("verify early stop on", lambda r: r[find(r, kind="verify")].__setitem__("reference", {"checkpoint_early_stop": True}), "verify"),
        ("step grads invalid", lambda r: r[find(r, kind="step", mode="none", rep=1)].__setitem__("grads_vs_m1_rep1", {"status": "invalid"}), "step_content"),
        ("memo logits differ", lambda r: r[find(r, kind="step", mode="memo", rep=0)].__setitem__("logits_vs_m1_rep1", {"equal": False}), "step_content"),
        ("step early stop off", lambda r: r[find(r, kind="step", mode="m1", rep=0)].__setitem__("checkpoint_early_stop", False), "step_content"),
        ("config changed (presets)", lambda r: r[0]["config"].__setitem__("presets", ["C0", "C2-1"]), "config_differs"),
        ("provenance differs (old source)", lambda r: r[0]["sources_sha256"].__setitem__(P.SOURCES[0], "4" * 64), "provenance_differs"),
        ("provenance null", lambda r: r[0].__setitem__("launcher_sha256", None), "provenance_missing"),
        ("a failure row", lambda r: r.insert(-1, {"kind": "failure"}), "unknown_or_failure_row"),
        ("an extra micro row", lambda r: r.insert(4, dict(r[3])), "micro"),
        ("end not ok", lambda r: r[-1].__setitem__("status", "verify_failed"), "end_not_ok"),
        ("no end row (killed)", lambda r: r.pop(), "end_not_ok"),
        ("gpu gate not ok", lambda r: r[1].__setitem__("ok", False), "gpu_gate"),
        ("wrong schema", lambda r: r[0].__setitem__("schema", "s5_19_speed_probe_v2"), "header")):
    def _reject(mutate=_mutate, want=_want):
        rows = fixture(P.TRIAL_CONFIG)
        mutate(rows)
        if want != "seq":
            renumber(rows)
        got = P.check_record(rows, P.TRIAL_CONFIG, PROV)
        assert want in got, got
    case(f"record check rejects: {_label}")(_reject)


@case("record check rejects: a seq gap")
def _():
    rows = fixture(P.TRIAL_CONFIG)
    rows[3]["seq"] = 99
    assert "seq" in P.check_record(rows, P.TRIAL_CONFIG, PROV)


@case("record check rejects: the v2 minimal record (header + verify + end)")
def _():
    rows = renumber([fixture(P.TRIAL_CONFIG)[0], {"kind": "verify", "preset": "C0", "video": 0, "status": "pass"},
                     {"kind": "end", "status": "ok", "exit_code": 0}])
    got = P.check_record(rows, P.TRIAL_CONFIG, PROV)
    assert {"steps", "micro", "verify", "row_count"} <= set(got), got


@case("check_trial: reads a file, unreadable and main records rejected")
def _():
    d = fresh_dir()
    good, main = d / "trial.jsonl", d / "main.jsonl"
    good.write_text("".join(json.dumps(r) + "\n" for r in fixture(P.TRIAL_CONFIG)))
    main.write_text("".join(json.dumps(r) + "\n" for r in fixture(P.MAIN_CONFIG)))
    assert P.check_trial(good, PROV) == [] and "config_differs" in P.check_trial(main, PROV)
    assert P.check_trial(d / "missing.jsonl", PROV)[0].startswith("unreadable")


@case("main stage: refused (exit 3, trial_not_ok) before the GPU gate when the trial record is not ok")
def _():
    d = fresh_dir()
    (d / "trial.jsonl").write_text(json.dumps({"seq": 0, "kind": "header"}) + "\n")
    rc, _ = run_main(["--stage", "main", "--out", str(d / "main.jsonl"), "--trial", str(d / "trial.jsonl")])
    rows = [json.loads(x) for x in (d / "main.jsonl").read_text().splitlines()]
    assert rc == 3 and [r["kind"] for r in rows] == ["header", "failure", "end"] and rows[1]["reason"] == "trial_not_ok"


@case("cli --check-trial: a record of other code (provenance) -> exit 3")
def _():
    d = fresh_dir()
    (d / "trial.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fixture(P.TRIAL_CONFIG)))
    rc, text = run_main(["--check-trial", str(d / "trial.jsonl")])
    assert rc == 3 and "provenance_differs" in text


# ------------------------------------------------------------------------------------- time check (SP2-R3)
def _time(d, text, record=b"rec\n"):
    (d / "trial.jsonl").write_bytes(record)
    (d / "trial_time.txt").write_text(text)
    return d / "trial_time.txt", d / "trial.jsonl"


def _sha(b=b"rec\n"):
    import hashlib
    return hashlib.sha256(b).hexdigest()


GOOD = "start 1000\nend 1300\nused 300\nlimit 900\nrc 0\nrecord_sha256 {sha}\n"
KW = {"budget": 7200, "grace": 60, "trial_limit": 900, "main_min": 1800}


@case("time check: a consistent trial record gives the main limit 7200 - used - 60")
def _():
    t, r = _time(fresh_dir(), GOOD.format(sha=_sha()))
    assert P.main_limit(t, r, **KW) == (6840, [])


for _label, _text, _want in (
        ("missing key", "start 1000\nend 1300\nused 300\nlimit 900\nrecord_sha256 {sha}\n", "time_missing_key"),
        ("duplicate key", GOOD + "rc 0\n", "time_duplicate_key"),
        ("bad line", GOOD + "junk\n", "time_bad_line"),
        ("negative value", GOOD.replace("used 300", "used -300"), "time_not_non_negative_integer"),
        ("non-integer value", GOOD.replace("rc 0", "rc x"), "time_not_non_negative_integer"),
        ("used inconsistent", GOOD.replace("used 300", "used 10"), "time_used_inconsistent"),
        ("end before start", GOOD.replace("end 1300", "end 900"), "time_used_inconsistent"),
        ("limit differs", GOOD.replace("limit 900", "limit 5000"), "time_limit_differs"),
        ("over the limit", "start 0\nend 1000\nused 1000\nlimit 900\nrc 0\nrecord_sha256 {sha}\n", "time_over_limit"),
        ("trial rc not zero", GOOD.replace("rc 0", "rc 124"), "trial_rc_not_zero"),
        ("record hash differs", GOOD.replace("{sha}", "0" * 64), "trial_record_hash_differs"),
        ("record hash none", GOOD.replace("{sha}", "none"), "trial_record_hash_differs")):
    def _bad_time(text=_text, want=_want):
        t, r = _time(fresh_dir(), text.replace("{sha}", _sha()))
        limit, problems = P.main_limit(t, r, **KW)
        assert limit is None and want in problems, problems
    case(f"time check rejects: {_label}")(_bad_time)


@case("time check rejects: remaining under the minimum")
def _():
    t, r = _time(fresh_dir(), GOOD.format(sha=_sha()))
    limit, problems = P.main_limit(t, r, budget=2000, grace=60, trial_limit=900, main_min=1800)
    assert limit is None and problems == ["remaining_under_minimum"]


@case("cli --main-limit: prints only the integer, exit 0; refusal exit 3")
def _():
    d = fresh_dir()
    t, r = _time(d, GOOD.format(sha=_sha()))
    rc, text = run_main(["--main-limit", str(t), "--trial", str(r), "--budget", "7200", "--grace", "60",
                         "--trial-limit", "900", "--main-min", "1800"])
    assert rc == 0 and text.strip() == "6840"
    rc, text = run_main(["--main-limit", str(t), "--trial", str(r), "--budget", "1000", "--grace", "60",
                         "--trial-limit", "900", "--main-min", "1800"])
    assert rc == 3 and text.startswith("refused:")


# ------------------------------------------------------------------------------------------------- report
shutil.rmtree(TMP)
failed = [c for c in CASES if not c[1]]
for name, ok, why in CASES:
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {why}" if why else ""))
print(f"{len(CASES)} cases, {len(failed)} failed")
sys.exit(1 if failed else 0)
