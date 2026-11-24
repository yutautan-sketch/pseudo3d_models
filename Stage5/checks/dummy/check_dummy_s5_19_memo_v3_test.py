"""CPU self-check of check_stage5_s5_19_memo_v3.py (VB-G3): the pure parts only -- judgement, the nine-condition
summary, the time budget, the frozen-selection gate, the shared schema and the shared row built from a child's result.
No GPU, no torch, no real data (the real-data child runs only in the approved VB-G3 run).

    "$PY" Stage5/checks/dummy/check_dummy_s5_19_memo_v3_test.py
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_h5"))
import check_stage5_s5_19_memo_v3 as G  # noqa: E402
import s5_19_real_common as rc  # noqa: E402

CASES: list[tuple[str, bool, str]] = []
TMP = Path(tempfile.mkdtemp(prefix="s519_memo_v3_test_"))


def case(name: str):
    def deco(fn):
        try:
            fn()
            CASES.append((name, True, ""))
        except Exception as error:  # noqa: BLE001
            CASES.append((name, False, f"{type(error).__name__}: {error}"))
        return fn
    return deco


def good(preset="C0", ratio=0.55):
    return {"schema": G.SCHEMA, "kind": "preset", "preset": preset, "status": "pass", "problems": [], "failure_code": None,
            "seconds": 120.0, "u23_met": True, "verified_ops": ["grouping", "three_interpolate"],
            "r1": {"all_ok": True, "regions_equal_windows": True, "counts_equal": True, "replayed_all": True,
                   "verified_all": True, "truncated": 0, "logits_equal": True, "loss_equal": True, "records_total": 240},
            "r2": {"grads_complete": True, "videos": 3},
            "r3": {"min_margin_fraction": 0.6, "groups_completed": 2, "updates": 2, "state_created": True,
                   "grads_complete": True, "peak_reserved": 8 * 2 ** 30},
            "r4": {"m1_median_s": 7.0, "memo_median_s": 7.0 * ratio, "ratio": ratio},
            "r5": {"noise_state": "defined", "noise": 2e-5, "threshold": 1e-3, "normal": 3e-5, "d_p2": True,
                   "passes_ok": True}}


def edit(row, path, value):
    row = copy.deepcopy(row)
    *outer, last = path.split(".")
    target = row
    for key in outer:
        target = target[key]
    target[last] = value
    return row


@case("judge: a complete condition passes; a high time ratio alone never fails it")
def _():
    assert G.judge(good()) == [] and G.judge(good(ratio=0.97)) == []


for _label, _path, _value, _want in (
        ("u23 not met", "u23_met", False, "u23"), ("r1 not all ok", "r1.all_ok", False, "r1"),
        ("r1 truncated", "r1.truncated", 1, "r1"), ("r1 zero records (0 = 0)", "r1.records_total", 0, "r1"),
        ("r2 incomplete gradients", "r2.grads_complete", False, "r2"), ("r2 two videos", "r2.videos", 2, "r2"),
        ("r3 margin under 10 %", "r3.min_margin_fraction", 0.05, "r3"), ("r3 one group", "r3.groups_completed", 1, "r3"),
        ("r3 no update", "r3.updates", 1, "r3"), ("r3 state not created", "r3.state_created", False, "r3"),
        ("r4 missing ratio", "r4.ratio", None, "r4_not_recorded"), ("r4 NaN", "r4.m1_median_s", math.nan, "r4_not_recorded"),
        ("r5 noise undefined", "r5.noise_state", "undefined", "r5"), ("r5 no D_P2", "r5.d_p2", False, "r5"),
        ("r5 passes not ok", "r5.passes_ok", False, "r5")):
    def _bad(path=_path, value=_value, want=_want):
        assert want in G.judge(edit(good(), path, value)), G.judge(edit(good(), path, value))
    case(f"judge refuses: {_label}")(_bad)


@case("judge: a stopped child is reported by its code only")
def _():
    assert G.judge(edit(good(), "failure_code", "walltime_exceeded")) == ["stopped:walltime_exceeded"]


@case("summarize: nine passing conditions pass, with the median ratio; >= 0.9 is flagged, still pass")
def _():
    rows = [good(p, 0.5 + 0.01 * i) for i, p in enumerate(G.PRESETS)]
    s = G.summarize(rows)
    assert s["status"] == "pass" and s["presets_passed"] == 9 and abs(s["ratio_median"] - 0.54) < 1e-12 and not s["ratio_review"]
    s = G.summarize([good(p, 0.95) for p in G.PRESETS])
    assert s["status"] == "pass" and s["ratio_review"] is True


@case("summarize: a missing, duplicated or failed condition is not pass; nothing is not_run")
def _():
    rows = [good(p) for p in G.PRESETS]
    assert G.summarize(rows[:-1])["status"] == "not_pass"
    assert G.summarize(rows[:-1] + [rows[0]])["status"] == "not_pass"
    assert G.summarize(rows[:-1] + [edit(rows[-1], "status", "not_pass")])["status"] == "not_pass"
    assert G.summarize([])["status"] == "not_run"


@case("remaining_ok: a child starts only if its budget and grace fit in the total")
def _():
    lim = G.PRESET_LIMITS
    assert G.remaining_ok(0.0, lim) and G.remaining_ok(G.TOTAL_SECONDS - lim.walltime_seconds - lim.term_grace_seconds, lim)
    assert not G.remaining_ok(G.TOTAL_SECONDS - lim.walltime_seconds, lim)


def selection(**edits):
    record = {"status": "pass", "selection_record_sha256": G.FROZEN_SELECTION_SHA256, "m_min": 2, "m_median": 3,
              "m_max": 15, "sum_m": 87, "failure_code": None, "schema": "s5_19_v3_selection_v1"}
    record.update(edits)
    path = TMP / f"sel_{len(list(TMP.iterdir()))}.json"
    path.write_text(json.dumps(record))
    return path


@case("frozen selection: V3's shared record with the frozen hash and M passes; any other refuses")
def _():
    assert G.frozen_selection_ok(selection())
    for bad in ({"selection_record_sha256": "0" * 64}, {"m_max": 14}, {"status": "needs_review"}):
        assert not G.frozen_selection_ok(selection(**bad)), bad
    assert not G.frozen_selection_ok(TMP / "absent.json")


@case("schema: a full row is accepted, with a real-size peak (32 GiB device)")
def _():
    assert G.RESULT_SCHEMA(good()) and G.RESULT_SCHEMA(edit(good(), "r3.peak_reserved", 30 * 2 ** 30))


for _label, _make in (
        ("an extra key", lambda: {**good(), "loss": 0.3}),
        ("a loss inside r1", lambda: edit(good(), "r1", {**good()["r1"], "loss": 0.3})),
        ("a string where a number is", lambda: edit(good(), "r4.ratio", "0.5")),
        ("NaN", lambda: edit(good(), "r5.normal", math.nan)),
        ("a path-like problem", lambda: edit(good(), "problems", ["/mnt/data/x"])),
        ("an unknown preset", lambda: edit(good(), "preset", "C9")),
        ("an unknown failure code", lambda: edit(good(), "failure_code", "boom")),
        ("a negative peak", lambda: edit(good(), "r3.peak_reserved", -1))):
    case(f"schema refuses: {_label}")(lambda make=_make: (None if not G.RESULT_SCHEMA(make()) else
                                                         (_ for _ in ()).throw(AssertionError("accepted"))))


@case("shared_result: only the listed parts of the child's result reach the shared row, and it fits the schema")
def _():
    child_result = {k: v for k, v in good().items() if k in ("u23_met", "verified_ops", "r1", "r2", "r3", "r4", "r5")}
    child_result["private_note"] = "never shared"
    row = G.shared_result("C1-1", rc.ChildResult(None, 12.5, child_result))
    assert "private_note" not in row and row["status"] == "pass" and G.RESULT_SCHEMA(row)
    stopped = G.shared_result("C1-1", rc.ChildResult("gpu_oom", 3.0, {"u23_met": True}))
    assert stopped["status"] == "stopped" and stopped["problems"] == ["stopped:gpu_oom"] and G.RESULT_SCHEMA(stopped)


@case("shared_result: a partial child result is not pass and still fits the schema")
def _():
    row = G.shared_result("C0", rc.ChildResult(None, 5.0, {"u23_met": True, "verified_ops": ["grouping"]}))
    assert row["status"] == "not_pass" and "r1" in row["problems"] and G.RESULT_SCHEMA(row)


shutil.rmtree(TMP)
failed = [c for c in CASES if not c[1]]
for name, ok, why in CASES:
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {why}" if why else ""))
print(f"{len(CASES)} cases, {len(failed)} failed")
sys.exit(1 if failed else 0)
