"""CPU checks of check_dummy_s5_19_memo_gpu.py (memo plan v6 3.4, report 324.3 conditions 1-3). No GPU.

  condition 1  d1_setting: D1 inside, the production setting back afterwards, also on an exception; passes_ok
               refuses a pass with another setting or the wrong geometry entry points.
  condition 2  judge_preset / judge_capacity / aggregate on synthetic records: a complete record passes; a missing,
               duplicated or out-of-order stage, other sources, a failure row, no end, a negative missed /
               not_evaluated / error, G-R fail or needs_review, G-P without D_P2 or noise, H1 over the limit or
               undefined, replay counts off or 0 = 0, incomplete gradients, a missing preset or capacity record...
               never pass.
  condition 3  counting: per checkpoint region (C0 window path / C1-C2 region A) and outside, wrappers restored by
               identity, also on an exception.
Run on the real machine (torch on CPU only):
    CUDA_VISIBLE_DEVICES= "$PY" Stage5/checks/dummy/check_dummy_s5_19_memo_gpu_test.py
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_dummy_s5_19_memo_gpu as M  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

CASES: list[tuple[str, bool, str]] = []
TMP = Path(tempfile.mkdtemp(prefix="s519_memo_gpu_test_"))


def case(name: str):
    def deco(fn):
        try:
            fn()
            CASES.append((name, True, ""))
        except Exception as error:  # noqa: BLE001
            CASES.append((name, False, f"{type(error).__name__}: {error}"))
        return fn
    return deco


# ------------------------------------------------------------------------------------- condition 1
@case("cond1 d1_setting: D1 inside, production setting after")
def _():
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, False
    with M.d1_setting() as d1:
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark and d1["cudnn_deterministic"]
    assert not torch.backends.cudnn.deterministic and M.in_production_setting()


@case("cond1 d1_setting: the production setting is back after an exception")
def _():
    try:
        with M.d1_setting():
            raise KeyError("inside")
    except KeyError:
        pass
    assert not torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark and M.in_production_setting()


@case("cond1 production_setting also undoes benchmark; in_production_setting sees a leftover")
def _():
    torch.backends.cudnn.benchmark = True
    assert not M.in_production_setting()
    M.production_setting()
    assert M.in_production_setting()


PROD = {"cudnn_deterministic": False, "cudnn_benchmark": False, "deterministic_algorithms": False,
        "CUBLAS_WORKSPACE_CONFIG": None}
WRAP = {"fps": "memo_wrapper", "ball_query": "memo_wrapper", "three_nn": "memo_wrapper"}


def records(r_points=M.ORIGINAL, q_during=WRAP, q_after=M.ORIGINAL, config=PROD):
    return [{"side": "R", "config": dict(config), "entry_points": dict(r_points)},
            {"side": "Q", "config": dict(config), "entry_points_during": dict(q_during),
             "entry_points_after": dict(q_after)}]


@case("cond1 passes_ok: right setting and entry points pass; each deviation refused")
def _():
    assert M.passes_ok(records(), PROD)
    assert not M.passes_ok(records(config={**PROD, "cudnn_deterministic": True}), PROD)
    assert not M.passes_ok(records(r_points=WRAP), PROD)
    assert not M.passes_ok(records(q_after=WRAP), PROD)
    assert not M.passes_ok(records(q_during=M.ORIGINAL), PROD)


@case("report 349: next F/G -- two memo passes in the R/Q slots are recorded and accepted with MEMO_MEMO, refused as M1_MEMO")
def _():
    from types import SimpleNamespace as NS
    saved = M.pass_record.__globals__.get("grads_hash")
    M.pass_record.__globals__["grads_hash"] = lambda grads: {}
    real_gp = sys.modules.get("s5_19_v2_g_path")
    sys.modules["s5_19_v2_g_path"] = NS(actual_config=lambda: dict(PROD))
    try:
        memo_out = {"grads": {}, "memo": {"ok": True, "per_region": []}, "entry_points_during": dict(WRAP),
                    "entry_points_after": dict(M.ORIGINAL)}
        m1_out = {"grads": {}, "entry_points": dict(M.ORIGINAL)}
        both = [M.pass_record("R", memo_out), M.pass_record("Q", memo_out)]     # the slot no longer decides the kind
        assert [r["mode"] for r in both] == ["memo", "memo"]
        assert M.passes_ok(both, PROD, M.MEMO_MEMO)
        assert not M.passes_ok(both, PROD)                                       # g1's slots stay m1 / memo
        normal = [M.pass_record("R", m1_out), M.pass_record("Q", memo_out)]
        assert M.passes_ok(normal, PROD) and not M.passes_ok(normal, PROD, M.MEMO_MEMO)
        bad = dict(memo_out, entry_points_during=dict(M.ORIGINAL))
        assert not M.passes_ok([M.pass_record("R", bad), M.pass_record("Q", memo_out)], PROD, M.MEMO_MEMO)
    finally:
        M.pass_record.__globals__["grads_hash"] = saved
        if real_gp is None:
            sys.modules.pop("s5_19_v2_g_path", None)
        else:
            sys.modules["s5_19_v2_g_path"] = real_gp


# ------------------------------------------------------------------------------------- condition 2
SOURCES = {rel: "1" * 64 for rel in M.SOURCES}
PER_WINDOW = [{"fps": 4, "ball_query": 4, "three_nn": 4}] * 3


def rows_g1(preset="C0", **edits):
    stages = {
        "count": {"windows": 3, "per_window": copy.deepcopy(PER_WINDOW), "outside_regions": {}, "wrappers_restored": True},
        "u23": {"met": True, "verified_ops": ["grouping"]},
        "gr": {"status": "pass", "passes_ok": True, "config_restored": True, "r_repeats_identical": True,
               "q_repeats_identical": True},
        "gp": {"noise_state": "defined", "normal_defined": True, "d_p2": True, "passes_ok": True},
        "h1": {"max": 1e-5},
        "replay": {"regions": 3, "per_window_ops": copy.deepcopy(PER_WINDOW), "all_replayed": True, "all_verified": True,
                   "truncated": 0, "logits_equal": True, "loss_equal": True, "entry_points_restored": True},
        "production": {"grads_complete": True, "entry_points_restored": True},
        **{n: {"detection_test": "detected"} for n in M.NEGATIVES},
    }
    for key, value in edits.items():
        stage, _, field = key.partition("__")
        stages[stage][field] = value
    rows = [{"kind": "header", "schema": M.SCHEMA, "part": "g1", "preset": preset, "sources_sha256": dict(SOURCES)}]
    rows += [{"kind": "stage", "stage": s, **stages[s]} for s in M.G1_STAGES]
    rows.append({"kind": "end", "status": "completed"})
    return renumber(rows)


def renumber(rows):
    for i, r in enumerate(rows):
        r["seq"] = i
    return rows


def judged(rows, preset="C0"):
    return M.judge_preset(rows, preset, SOURCES)


@case("cond2 judge: a complete record passes; needs_review is not pass")
def _():
    assert judged(rows_g1()) == {"status": "pass", "problems": []}
    assert judged(rows_g1(gr__status="needs_review"))["status"] == "needs_review"


for _label, _rows, _problem in (
        ("a stage missing", lambda: renumber([r for r in rows_g1() if r.get("stage") != "h1"]), "stages_missing_duplicated_or_out_of_order"),
        ("a stage duplicated", lambda: renumber(rows_g1()[:3] + [dict(rows_g1()[2])] + rows_g1()[3:]), "stages_missing_duplicated_or_out_of_order"),
        ("stages out of order", lambda: renumber([rows_g1()[0], rows_g1()[2], rows_g1()[1], *rows_g1()[3:]]), "stages_missing_duplicated_or_out_of_order"),
        ("other sources", lambda: (lambda r: (r[0]["sources_sha256"].update({M.SOURCES[0]: "2" * 64}), r)[1])(rows_g1()), "sources_differ"),
        ("a missing source hash", lambda: (lambda r: (r[0]["sources_sha256"].update({M.SOURCES[0]: None}), r)[1])(rows_g1()), "sources_missing"),
        ("another preset's record", lambda: rows_g1("C1-1"), "header_part_or_preset"),
        ("a failure row", lambda: renumber(rows_g1()[:-1] + [{"kind": "failure"}, rows_g1()[-1]]), "failure_row"),
        ("no end row", lambda: rows_g1()[:-1], "end_not_completed"),
        ("a seq gap", lambda: (lambda r: (r[2].update(seq=99), r)[1])(rows_g1()), "seq"),
        ("N-M1 missed", lambda: rows_g1(**{"N-M1__detection_test": "missed"}), "N-M1:missed"),
        ("N-M2a not_evaluated", lambda: rows_g1(**{"N-M2a__detection_test": "not_evaluated"}), "N-M2a:not_evaluated"),
        ("N-M2b error", lambda: rows_g1(**{"N-M2b__detection_test": "error"}), "N-M2b:error"),
        ("G-R fail", lambda: rows_g1(gr__status="fail"), "gr"),
        ("G-R passes with another setting", lambda: rows_g1(gr__passes_ok=False), "gr_setting_or_passes"),
        ("G-R setting not restored", lambda: rows_g1(gr__config_restored=False), "gr_setting_or_passes"),
        ("G-R R repeats not identical (MB-G3)", lambda: rows_g1(gr__r_repeats_identical=False), "gr_repeats_not_identical"),
        ("G-R Q repeats not identical (MB-G3)", lambda: rows_g1(gr__q_repeats_identical=False), "gr_repeats_not_identical"),
        ("G-R repeats not recorded (MB-G3)", lambda: (lambda r: ([x.pop("r_repeats_identical") for x in r if x.get("stage") == "gr"], r)[1])(rows_g1()), "gr_repeats_not_identical"),
        ("G-R both repeats differ, R1/Q1 equal (MB-G3)", lambda: rows_g1(gr__r_repeats_identical=False, gr__q_repeats_identical=False), "gr_repeats_not_identical"),
        ("G-P without D_P2", lambda: rows_g1(gp__d_p2=False), "gp"),
        ("G-P noise undefined", lambda: rows_g1(gp__noise_state="undefined"), "gp"),
        ("H1 over the limit", lambda: rows_g1(h1__max=2e-3), "h1"),
        ("H1 undefined", lambda: rows_g1(h1__max=None), "h1"),
        ("replay counts differ from count", lambda: rows_g1(replay__per_window_ops=[{"fps": 4, "ball_query": 3, "three_nn": 4}] * 3), "replay"),
        ("replay truncated", lambda: rows_g1(replay__truncated=1), "replay"),
        ("replay not verified", lambda: rows_g1(replay__all_verified=False), "replay"),
        ("replay logits differ", lambda: rows_g1(replay__logits_equal=False), "replay"),
        ("count 0 = 0 (no geometry op in a region)", lambda: rows_g1(count__per_window=[{"fps": 0, "ball_query": 0, "three_nn": 0}] * 3,
                                                                     replay__per_window_ops=[{"fps": 0, "ball_query": 0, "three_nn": 0}] * 3), "count"),
        ("count wrappers not restored", lambda: rows_g1(count__wrappers_restored=False), "count"),
        ("u23 not met", lambda: rows_g1(u23__met=False), "u23"),
        ("production gradients incomplete", lambda: rows_g1(production__grads_complete=False), "production")):
    def _bad(make=_rows, problem=_problem):
        got = judged(make())
        assert got["status"] == "not_pass" and problem in got["problems"], got
    case(f"cond2 judge refuses: {_label}")(_bad)


GIB = 2 ** 30


def cap_groups(peaks=(10 * GIB, 9 * GIB), non_alloc=(GIB, GIB), total=32 * GIB, complete=(True, True)):
    return [{"group": k, "total": total, "peak_reserved": p, "non_allocator": n, "grads_complete_before_step": c}
            for k, (p, n, c) in enumerate(zip(peaks, non_alloc, complete))]


def rows_cap(preset="C0", fraction=0.4, finalized=4, groups=2, updates=2, state=True, group_rows=None):
    return renumber([{"kind": "header", "schema": M.SCHEMA, "part": "capacity", "preset": preset,
                      "sources_sha256": dict(SOURCES)},
                     {"kind": "stage", "stage": "capacity", "margin_effective_fraction": fraction,
                      "groups": cap_groups() if group_rows is None else group_rows,
                      "memo_finalized": finalized, "groups_completed": groups, "updates": updates,
                      "optimizer_state_created": state, "grads_complete": True},
                     {"kind": "end", "status": "completed"}])


@case("cond2 capacity: whole update groups >= 10 % pass; below, missing videos / groups / updates / state do not")
def _():
    assert M.judge_capacity(rows_cap(), "C0", SOURCES)["status"] == "pass"
    for bad in ({"finalized": 3}, {"groups": 1}, {"updates": 0}, {"updates": 1}, {"state": False},
                {"group_rows": cap_groups()[:1]}, {"group_rows": []}):
        assert M.judge_capacity(rows_cap(**bad), "C0", SOURCES)["status"] == "not_pass", bad


@case("MB-G4 capacity: the smallest margin over the groups decides (non-allocator reversal)")
def _():
    # group 0 has the larger peak but little non-allocator use; group 1 a smaller peak and much more of it:
    # 32 - 26 - 1 = 5 GiB (15.6 %) vs 32 - 24 - 5 = 3 GiB (9.4 %) -> group 1 decides, below 10 %
    rows = cap_groups(peaks=(26 * GIB, 24 * GIB), non_alloc=(GIB, 5 * GIB))
    m = M.group_margins(rows)
    assert m["min_group"] == 1 and abs(m["min_fraction"] - 3 / 32) < 1e-12
    assert M.judge_capacity(rows_cap(group_rows=rows), "C0", SOURCES)["status"] == "not_pass"
    ok = cap_groups(peaks=(26 * GIB, 24 * GIB), non_alloc=(GIB, 2 * GIB))
    assert M.judge_capacity(rows_cap(group_rows=ok), "C0", SOURCES)["status"] == "pass"


@case("MB-G4 capacity: a group without complete gradients before its step, or undefined values, do not pass")
def _():
    assert M.judge_capacity(rows_cap(group_rows=cap_groups(complete=(True, False))), "C0", SOURCES)["status"] == "not_pass"
    bad = cap_groups()
    bad[0]["non_allocator"] = None
    assert M.group_margins(bad)["defined"] is False
    assert M.judge_capacity(rows_cap(group_rows=bad), "C0", SOURCES)["status"] == "not_pass"


@case("MB-G4 check_before_step: complete finite gradients pass; missing, non-finite, Z_G <= 0, non-finite norm stop")
def _():
    names = ["a", "b"]
    good = {"a": torch.ones(2), "b": torch.zeros(3)}
    M.check_before_step(good, names, 2.0)
    M.check_before_step(good, names, 2.0, 1.5)
    for grads, sum_z, norm in (({"a": torch.ones(2), "b": None}, 2.0, None),
                               ({"a": torch.tensor([float("nan"), 1.0]), "b": torch.zeros(3)}, 2.0, None),
                               ({"a": torch.ones(2)}, 2.0, None),
                               (good, 0.0, None), (good, float("nan"), None), (good, 2.0, float("inf"))):
        try:
            M.check_before_step(grads, names, sum_z, norm)
        except RuntimeError:
            continue
        raise AssertionError((list(grads), sum_z, norm))
    rows = rows_cap()
    rows.insert(2, {"kind": "failure"})
    assert M.judge_capacity(renumber(rows), "C0", SOURCES)["status"] == "not_pass"


def rows_g2(preset="C0", **edits):
    gr = {"status": "pass", "passes_ok": True, "config_restored": True, "r_repeats_identical": True,
          "q_repeats_identical": True}
    stages = {
        "cli_new": {"exit": 0, "recompute_recorded": True, "entry_points_restored": True},
        "cli_resume": {"exit": 0, "updates": 1, "recompute_recorded": True},
        "cli_mode_refused": {"refused": True, "files_unchanged": True},
        "restore": {"state_checks": {"model": True, "optimizer": True, "rng_resumed_equals_live_torch_cuda": True}},
        "next_fg": {"u23_met": True, "gr": gr, "gp": {"noise_state": "defined", "d_p2": True, "passes_ok": True},
                    "h1_max": 1e-6, "forward": {"status": "pass"}},
        "pre_update": {"noise_state": "defined", "d_p2": True, "entry_points_restored": True, "passes": 8},
        "post_update": {"recorded": True},
    }
    for key, value in edits.items():
        stage, _, field = key.partition("__")
        if "." in field:
            outer, inner = field.split(".", 1)
            stages[stage][outer] = {**stages[stage][outer], inner: value}
        else:
            stages[stage][field] = value
    rows = [{"kind": "header", "schema": M.SCHEMA, "part": "g2", "preset": preset, "sources_sha256": dict(SOURCES)}]
    rows += [{"kind": "stage", "stage": s, **stages[s]} for s in M.G2_STAGES]
    rows.append({"kind": "end", "status": "completed"})
    return renumber(rows)


@case("g2 judge: a complete record passes; G-R needs_review is not pass")
def _():
    assert M.judge_g2(rows_g2(), "C0", SOURCES) == {"status": "pass", "problems": []}
    assert M.judge_g2(rows_g2(**{"next_fg__gr.status": "needs_review"}), "C0", SOURCES)["status"] == "needs_review"


for _label, _edits, _problem in (
        ("cli new failed", {"cli_new__exit": 1}, "cli_new"),
        ("recompute not recorded", {"cli_new__recompute_recorded": False}, "cli_new"),
        ("resume without updates", {"cli_resume__updates": 0}, "cli_resume"),
        ("mode change not refused", {"cli_mode_refused__refused": False}, "cli_mode_refused"),
        ("refused but files changed (MB-G5)", {"cli_mode_refused__files_unchanged": False}, "cli_mode_refused"),
        ("restored optimizer differs", {"restore__state_checks": {"model": True, "optimizer": False}}, "restore"),
        ("restore checks empty", {"restore__state_checks": {}}, "restore"),
        ("next F/G u23 not met", {"next_fg__u23_met": False}, "next_fg:u23"),
        ("next G-R fail", {"next_fg__gr.status": "fail"}, "next_fg:gr"),
        ("next G-R repeats differ", {"next_fg__gr.q_repeats_identical": False}, "next_fg:gr_setting_or_repeats"),
        ("next G-P without D_P2", {"next_fg__gp.d_p2": False}, "next_fg:gp"),
        ("next H1 over", {"next_fg__h1_max": 2e-3}, "next_fg:h1"),
        ("next forward fail", {"next_fg__forward": {"status": "fail"}}, "next_fg:forward"),
        ("pre-update without D_P2", {"pre_update__d_p2": False}, "pre_update"),
        ("pre-update passes missing", {"pre_update__passes": 7}, "pre_update"),
        ("pre-update entry points not restored", {"pre_update__entry_points_restored": False}, "pre_update"),
        ("post-update not recorded", {"post_update__recorded": False}, "post_update")):
    def _g2bad(edits=_edits, problem=_problem):
        got = M.judge_g2(rows_g2(**edits), "C0", SOURCES)
        assert got["status"] == "not_pass" and problem in got["problems"], got
    case(f"g2 judge refuses: {_label}")(_g2bad)


@case("MB-G5 tree_hashes: an addition, a removal and an overwrite with the same name are all seen")
def _():
    root = TMP / "tree"
    (root / "a").mkdir(parents=True)
    (root / "a" / "x.json").write_text("1")
    (root / "y.txt").write_text("y")
    before = M.tree_hashes(root)
    (root / "a" / "x.json").write_text("2")                       # same name, other content
    assert M.tree_hashes(root) != before and set(M.tree_hashes(root)) == set(before)
    (root / "a" / "x.json").write_text("1")
    assert M.tree_hashes(root) == before
    (root / "z").write_text("new")
    assert set(M.tree_hashes(root)) - set(before) == {"z"}
    (root / "z").unlink()
    (root / "y.txt").unlink()
    assert set(before) - set(M.tree_hashes(root)) == {"y.txt"}


@case("g2 judge refuses: a stage missing, a failure row, another preset")
def _():
    assert "stages_missing_duplicated_or_out_of_order" in M.judge_g2(
        renumber([r for r in rows_g2() if r.get("stage") != "restore"]), "C0", SOURCES)["problems"]
    rows = rows_g2()
    rows.insert(-1, {"kind": "failure"})
    assert "failure_or_end" in M.judge_g2(renumber(rows), "C0", SOURCES)["problems"]
    assert M.judge_g2(rows_g2("C1-1"), "C0", SOURCES)["problems"] == ["header"]


def write(name, rows):
    path = TMP / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def caps9(prefix):
    return {p: write(f"{prefix}_cap_{p}.jsonl", rows_cap(p)) for p in M.PRESETS}


def g2s9(prefix):
    return {p: write(f"{prefix}_g2_{p}.jsonl", rows_g2(p)) for p in M.PRESETS}


@case("cond2 aggregate: nine passing presets and nine capacity records pass")
def _():
    files = {p: write(f"g1_{p}.jsonl", rows_g1(p)) for p in M.PRESETS}
    got = M.aggregate(files, caps9("ok"), SOURCES, g2s9("ok"))
    assert got["status"] == "pass", got
    assert M.aggregate(files, caps9("ok2"), SOURCES)["status"] == "not_pass"              # g2 records required


for _label, _mutate, _want in (
        ("a preset missing", lambda f, c: f.pop("C2-4"), "not_pass"),
        ("no capacity record", lambda f, c: c.clear(), "not_pass"),
        ("a capacity preset missing (MB-G2)", lambda f, c: c.pop("C2-4"), "not_pass"),
        ("an extra capacity name (MB-G2)", lambda f, c: c.__setitem__("C3-1", c["C0"]), "not_pass"),
        ("a capacity record of another preset under a name (MB-G2)", lambda f, c: c.__setitem__("C0", c["C1-1"]), "not_pass"),
        ("one preset needs_review", lambda f, c: f.__setitem__("C0", write("rev.jsonl", rows_g1(gr__status="needs_review"))), "needs_review"),
        ("one preset with a missed negative", lambda f, c: f.__setitem__("C0", write("miss.jsonl", rows_g1(**{"N-M1__detection_test": "missed"}))), "not_pass"),
        ("a record of another preset under a name", lambda f, c: f.__setitem__("C0", f["C1-1"]), "not_pass"),
        ("an unreadable file", lambda f, c: f.__setitem__("C0", TMP / "absent.jsonl"), "not_pass")):
    def _agg(mutate=_mutate, want=_want):
        files = {p: write(f"a_{p}.jsonl", rows_g1(p)) for p in M.PRESETS}
        caps = caps9("a")
        mutate(files, caps)
        got = M.aggregate(files, caps, SOURCES, g2s9("a"))
        assert got["status"] == want, got
    case(f"cond2 aggregate: {_label} -> {_want}")(_agg)


@case("cond2 aggregate CLI: exit 0 only for pass, 4 otherwise, usage errors 2")
def _():
    import io
    import contextlib
    files = [f"{p}={write(f'c_{p}.jsonl', rows_g1(p))}" for p in M.PRESETS]
    cap = [f"{p}={path}" for p, path in caps9("c").items()]
    sec = ["--g2", *[f"{p}={path}" for p, path in g2s9("c").items()]]
    original = M.sources_sha256
    M.sources_sha256 = lambda: dict(SOURCES)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert M.main(["--aggregate", *files, "--capacity", *cap, *sec]) == 0
            assert M.main(["--aggregate", *files[:-1], "--capacity", *cap, *sec]) == 4
            assert M.main(["--aggregate", "C0"]) == 2
            assert M.main(["--aggregate", *files, files[0], "--capacity", *cap, *sec]) == 2
            assert M.main(["--aggregate", *files, "--capacity", *cap, cap[0], *sec]) == 2     # MB-G2: duplicate
            assert M.main(["--aggregate", *files, "--capacity", *cap[:-1], *sec]) == 4        # MB-G2: one missing
            assert M.main(["--aggregate", *files, "--capacity", *cap, *sec[:-1]]) == 4        # g2: one missing
            assert M.main(["--aggregate", *files, "--capacity", *cap]) == 4                   # g2: none
    finally:
        M.sources_sha256 = original


# ------------------------------------------------------------------------------------- condition 3
def op(name, store):
    def fn(*args):
        store.append(name)
        return name
    return fn


class SA(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.sample_fn = fn


class FakeC0(nn.Module):
    method = "none"

    def __init__(self, targets):
        super().__init__()
        self.t = targets
        self.sa = SA(op("fps", []))

    def _c0_window(self, x):
        self.sa.sample_fn(x, 1)
        self.t.group.ball_query(0.1, 2, x, x)
        self.t.upsampling.three_nn(x, x)
        return x

    def forward_video(self, windows):
        out = [self._c0_window(w) for w in windows]
        self.t.upsampling.three_nn(windows[0], windows[0])          # outside any region
        return out


class Adapter:
    def __init__(self, owner):
        self.owner = owner

    def region_a(self, x):
        self.owner.sa.sample_fn(x, 1)
        self.owner.t.group.ball_query(0.1, 2, x, x)
        return x


class FakeC1(nn.Module):
    method = "mean"

    def __init__(self, targets):
        super().__init__()
        self.t = targets
        self.sa = SA(op("fps", []))
        self.adapter = Adapter(self)

    def forward_video(self, windows):
        out = [self.adapter.region_a(w) for w in windows]
        for w in windows:                                            # region B: decoder interpolation
            self.t.upsampling.three_nn(w, w)
            self.sa.sample_fn(w, 1)
        return out


def targets():
    return SimpleNamespace(sa_class=SA, group=SimpleNamespace(ball_query=op("ball_query", [])),
                           upsampling=SimpleNamespace(three_nn=op("three_nn", [])))


@case("cond3 counting C0: every op of the window path per window, the rest outside, restored by identity")
def _():
    t = targets()
    model = FakeC0(t)
    originals = (model.sa.sample_fn, t.group.ball_query, t.upsampling.three_nn)
    with M.counting(model, t) as counted:
        model.forward_video([1, 2, 3])
    assert counted["per_window"] == [{"fps": 1, "ball_query": 1, "three_nn": 1}] * 3
    assert counted["outside"] == {"fps": 0, "ball_query": 0, "three_nn": 1} and counted["restored"]
    assert (model.sa.sample_fn, t.group.ball_query, t.upsampling.three_nn) == originals
    assert "_c0_window" not in vars(model)


@case("cond3 counting C1/C2: region A only; decoder ops outside; three_nn 0 in the region is not required")
def _():
    t = targets()
    model = FakeC1(t)
    with M.counting(model, t) as counted:
        model.forward_video([1, 2])
    assert counted["per_window"] == [{"fps": 1, "ball_query": 1, "three_nn": 0}] * 2
    assert counted["outside"] == {"fps": 2, "ball_query": 0, "three_nn": 2} and counted["restored"]
    assert "region_a" not in vars(model.adapter)


@case("cond3 counting: restored on an exception too")
def _():
    t = targets()
    model = FakeC0(t)
    original = t.group.ball_query
    try:
        with M.counting(model, t):
            raise KeyError("x")
    except KeyError:
        pass
    assert t.group.ball_query is original and "_c0_window" not in vars(model)


# ------------------------------------------------------------------------------------- injections
def fake_session(n_regions=2, first="fps"):
    calls = [SimpleNamespace(name=first, output=torch.arange(6, dtype=torch.int32).reshape(1, 6))]
    regions = [SimpleNamespace(key=(k, "full"), calls=list(calls)) for k in range(n_regions)]
    return SimpleNamespace(regions=regions)


@case("injections: swap_regions and shift_fps change the records and report it")
def _():
    s = fake_session()
    assert M.swap_regions(s) == {"swapped": True, "regions": 2} and s.regions[1].key == (0, "full")
    assert M.swap_regions(fake_session(1)) == {"swapped": False}
    s = fake_session()
    got = M.shift_fps(s)
    assert got["changed"] and got["range_ok"] and s.regions[0].calls[0].output[0, 0].item() == 5
    assert M.shift_fps(fake_session(first="three_nn"))["changed"] is False


@case("report 345: every default_targets() in the GPU parts comes after the openpoints path is made (a model build or the explicit call)")
def _():
    import inspect
    seen = 0
    for name, fn in inspect.getmembers(M, inspect.isfunction) + [("Bench.__init__", M.Bench.__init__)]:
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            continue
        at = src.find("default_targets()")
        if at < 0 or fn.__module__ != M.__name__ and name != "Bench.__init__":
            continue
        seen += 1
        before = src[:at]
        given = list(inspect.signature(fn).parameters)[:1] == ["model"]   # a model built by the caller (update_groups)
        assert given or "build_gpu(" in before or "_ensure_openpoints_importable()" in before, name
    assert seen >= 3, seen


shutil.rmtree(TMP)
failed = [c for c in CASES if not c[1]]
for name, ok, why in CASES:
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {why}" if why else ""))
print(f"{len(CASES)} cases, {len(failed)} failed")
sys.exit(1 if failed else 0)
