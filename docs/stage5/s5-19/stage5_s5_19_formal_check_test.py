#!/usr/bin/env python3
"""S5-19 seeds 100 / 200 (report 356, VB-C4 part 1): synthetic checks of stage5_s5_19_formal_check.py. Standard
library only, temporary files only; no Stage5 code, no GPU, no private record.

1. The ACCEPTED seed-42 suites of the reading rules and the run checks (stage5_s5_19_s19_9_check_test.py, 107 cases;
   stage5_s5_19_s19_9_phase2_check_test.py, 96 cases) are run again for seed 100 THROUGH stage5_s5_19_formal_check.py:
   a copy of each suite is made with only named substitutions (each with its expected count, so a change of the
   suite is seen), its extract and check calls go to formal_check (extract1 / extract2 / phase1_run, and the phase-2
   checker module as formal_check loads it with SEED = 100). Cases about seed 42's own accepted records are left to
   the seed-42 suites (they are removed from the copies by name, and counted).
2. The phase-2 copy also checks formal_check's own phase2_run (the baseline is this session's segment-1 extract),
   untouched and recompute on its synthetic runs.
3. memo_records, root, recompute_ok, run_map and budget directly.

    cd Stage5 && python3 -I ../docs/stage5/s5-19/stage5_s5_19_formal_check_test.py; echo "exit=$?"
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAL = HERE / "stage5_s5_19_formal_check.py"
_spec = importlib.util.spec_from_file_location("formal", FORMAL)
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)
RESULTS: list[tuple[str, bool, object]] = []
TMP = Path(tempfile.mkdtemp(prefix="s519_formal_check_test_"))


def case(name: str, good: bool, detail: object = None) -> None:
    RESULTS.append((name, bool(good), None if good else detail))


def call(fn, **kw) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            result = fn(argparse.Namespace(**kw))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            result = {"problems": [f"exception:{type(exc).__name__}"]}
    result["ok"] = not result["problems"]
    return result


def substitute(text: str, subs: list[tuple[str, str, int]], name: str) -> str:
    for old, new, count in subs:
        got = text.count(old)
        case(f"variant:{name}:{old[:40]!r}_x{count}", got == count, f"{got} found")
        text = text.replace(old, new)
    return text


# ---- shims: the suites call a script with the seed-42 arguments; these send them to formal_check ------------------
SHIM_EXTRACT = '''import sys, runpy
sys.argv = [{formal!r}, {kind!r}, *sys.argv[1:]]
runpy.run_path({formal!r}, run_name="__main__")
'''
SHIM_CHECK = '''import sys, runpy
args = sys.argv[1:]
if args[:1] == ["phase1_run"]:
    sys.argv = [{formal!r}, *args, "--seed", "100"]
    runpy.run_path({formal!r}, run_name="__main__")
sys.argv = [{c9!r}, *args]
runpy.run_path({c9!r}, run_name="__main__")
'''
for kind in ("extract1", "extract2"):
    (TMP / f"shim_{kind}.py").write_text(SHIM_EXTRACT.format(formal=str(FORMAL), kind=kind))
(TMP / "shim_check.py").write_text(SHIM_CHECK.format(formal=str(FORMAL), c9=str(HERE / "stage5_s5_19_s19_9_check.py")))

COMMON = [("_seed42", "_seed100", None), ('"run_seed": 42', '"run_seed": 100', None), ("_s042_", "_s100_", None)]


def counted(path: Path, subs) -> list[tuple[str, str, int]]:
    text = path.read_text()
    return [(o, n, text.count(o) if c is None else c) for o, n, c in subs]


# ---- 1a: the phase-1 suite for seed 100 ---------------------------------------------------------------------------
P1 = HERE / "stage5_s5_19_s19_9_check_test.py"
p1_subs = counted(P1, COMMON) + [
    ("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})", 1),
    ('EXTRACT = HERE / "stage5_s5_19_s19_9_extract.py"', f"EXTRACT = Path({str(TMP / 'shim_extract1.py')!r})", 1),
    ('CHECK = HERE / "stage5_s5_19_s19_9_check.py"', f"CHECK = Path({str(TMP / 'shim_check.py')!r})", 1),
    ('seed: str = "42"', 'seed: str = "100"', 1),
    ('kw.get("seed", "42")', 'kw.get("seed", "100")', 1),
    ('"preset_or_seed_not_phase1", seed="100")', '"preset_or_seed_not_phase1", seed="42")', 1),   # seed 42 refused
    ("x.update(seed=42.0)", "x.update(seed=100.0)", 1),
    ("\nfresh(accepted)\n", "\n", 1),        # seed 42's accepted A-CMP / E4 records: the seed-42 suite
]
# the seed-42 count of the common substitutions must not be zero (else the copy proves nothing)
case("variant:phase1:seed_literals_found", all(c > 0 for _o, _n, c in p1_subs[:3]), p1_subs[:3])
(TMP / "v_phase1.py").write_text(substitute(P1.read_text(), p1_subs, "phase1"))

# ---- 1b + 2: the phase-2 suite for seed 100, and formal_check's own phase2_run / untouched / recompute ------------
P2 = HERE / "stage5_s5_19_s19_9_phase2_check_test.py"
LOAD = '''_spec = importlib.util.spec_from_file_location("p2check", HERE / "stage5_s5_19_s19_9_phase2_check.py")
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)'''
FORMAL_LOAD = f'''_spec = importlib.util.spec_from_file_location("formal", {str(FORMAL)!r})
FC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FC)
chk = FC._with_seed(100)[3]'''
EXTRA = '''

def formal_own(w: World) -> None:   # report 356: formal_check phase2_run with this session's segment-1 extract
    rc, out = run_extract(EXTRACT2, w.root)
    path = w.base / "e2.json"
    path.write_text(out)
    base = w.session / f"run_{w.preset}.json"
    kw = dict(extract=str(path), preset=w.preset, seed=100, approved=APPROVED, head=HEAD2, limit_seconds=37800)
    r = call(FC.cmd_phase2_run, baseline=str(base), **kw)
    case("formal:phase2_run_with_this_sessions_segment1", r["ok"] is True, r)
    x = json.loads(base.read_text())
    alt = w.base / "alt.json"
    alt.write_text(json.dumps(dict(x, checkpoint_sha256="0" * 64)))
    r = call(FC.cmd_phase2_run, baseline=str(alt), **kw)
    case("formal:phase2_run_other_segment1_refused", r["ok"] is False and "epoch_1_not_the_accepted_one" in r["problems"], r)
    alt.write_text(json.dumps(dict(x, status="stopped")))
    r = call(FC.cmd_phase2_run, baseline=str(alt), **kw)
    case("formal:phase2_run_incomplete_segment1_refused", r["ok"] is False
         and "segment1_extract_not_complete" in r["problems"], r)
    r = call(FC.cmd_phase2_run, baseline=str(base), **dict(kw, preset="C1-1"))
    case("formal:phase2_run_other_preset_refused", r["ok"] is False, r)
    r = call(FC.cmd_untouched, extract=str(base), baseline=str(base))
    case("formal:untouched_same_bytes", r["ok"] is True, r)
    alt.write_text(base.read_text() + " ")
    r = call(FC.cmd_untouched, extract=str(alt), baseline=str(base))
    case("formal:untouched_changed_refused", r["ok"] is False, r)
    run_json = w.root / f"s519_{w.preset}_seed100" / "run.json"
    meta = json.loads(run_json.read_text())
    for name, requested, want in (("memo", {"recompute": "m1_geometry_memo"}, "m1_geometry_memo"),
                                  ("m1", {"recompute": "m1"}, "m1"), ("legacy", {"preset": "C0"}, "absent"),
                                  ("other", {"recompute": "fast"}, "other")):
        meta["base"]["requested"] = requested
        run_json.write_text(json.dumps(meta))
        r = call(FC.cmd_recompute, run_root=str(w.root), preset=w.preset, seed=100)
        case(f"formal:recompute_{name}", r["ok"] is True and r.get("recompute") == want and "/" not in json.dumps(r), r)
    meta["base"].pop("requested")
    run_json.write_text(json.dumps(meta))
    r = call(FC.cmd_recompute, run_root=str(w.root), preset=w.preset, seed=100)
    case("formal:recompute_no_requested_refused", r["ok"] is False, r)
world(formal_own)

'''
p2_subs = counted(P2, COMMON) + [
    ("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})", 1),
    ('EXTRACT1 = HERE / "stage5_s5_19_s19_9_extract.py"', f"EXTRACT1 = Path({str(TMP / 'shim_extract1.py')!r})", 1),
    ('EXTRACT2 = HERE / "stage5_s5_19_s19_9_phase2_extract.py"', f"EXTRACT2 = Path({str(TMP / 'shim_extract2.py')!r})", 1),
    (LOAD, FORMAL_LOAD, 1),
    ('"--seed", "42"]', '"--seed", "100"]', 1),
    ("\naccepted_session()\n", EXTRA, 1),    # seed 42's accepted phase-1 session: the seed-42 suite
]
case("variant:phase2:seed_literals_found", all(c > 0 for _o, _n, c in p2_subs[:3]), p2_subs[:3])
(TMP / "v_phase2.py").write_text(substitute(P2.read_text(), p2_subs, "phase2"))

# the seed-42 suites less their accepted-record cases (6, 2), the phase-2 copy plus formal_own (11)
for name, want in (("v_phase1.py", 107 - 6), ("v_phase2.py", 96 - 2 + 11)):
    done = subprocess.run([sys.executable, "-I", str(TMP / name)], capture_output=True, text=True, cwd=TMP, check=False)
    lines = [json.loads(l) for l in done.stdout.splitlines() if l.startswith("{")]
    summary = lines[-1] if lines else {}
    failed = [l for l in lines if l.get("pass") is False]
    case(f"suite:{name}:no_failed_case", done.returncode == 0 and summary.get("failed") == 0,
         failed[:5] or done.stderr[-500:])
    case(f"suite:{name}:cases_{want}", summary.get("cases") == want, summary)


# ---- 3: the gates and the small subcommands -----------------------------------------------------------------------
def write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return path


real = {"v1": Path(f"../.tmp/s5_19_verify/v1_runs/{fc.RB_V1_RUN_ID}/summary.json"),
        "p3": Path(f"../.tmp/s5_19_speed/vbg1/{fc.P3_RUN_ID}/aggregate.json"),
        "p4": Path(f"../.tmp/s5_19_speed/vbg3/{fc.P4_RUN_ID}/summary.json")}
if all(p.is_file() for p in real.values()):
    r = call(fc.cmd_memo_records, v1=str(real["v1"]), p3=str(real["p3"]), p4=str(real["p4"]))
    case("memo_records:the_accepted_records_as_they_are", r["ok"] is True, r)
else:
    case("memo_records:run_from_stage5_with_the_accepted_records", False, "run this test from Stage5/")
fake = {k: write(TMP / "fake" / (fc.RB_V1_RUN_ID if k == "v1" else fc.P3_RUN_ID if k == "p3" else fc.P4_RUN_ID)
                 / f"{k}.json", {"status": "pass"}) for k in real}
r = call(fc.cmd_memo_records, v1=str(fake["v1"]), p3=str(fake["p3"]), p4=str(fake["p4"]))
case("memo_records:other_files_refused", r["ok"] is False and {"v1_at_rb_not_the_accepted_one",
     "p3_aggregate_not_the_accepted_one", "p4_summary_not_the_accepted_one"} <= set(r["problems"]), r)

s42, s100, s200 = fc.run_names(42), fc.run_names(100), fc.run_names(200)
for name, branch, seed, names, ok, must in (
        ("memo_100_empty", "memo", 100, [], True, None),
        ("memo_100_with_seed42_refused", "memo", 100, s42, False, "not_allowed_in_the_root"),
        ("memo_100_exists_refused", "memo", 100, s100[:1], False, "exists:s519_C0_seed100"),
        ("memo_200_after_100", "memo", 200, s100, True, None),
        ("memo_200_without_100_refused", "memo", 200, [], False, "seed100_runs_not_all_there"),
        ("memo_200_part_of_100_refused", "memo", 200, s100[:8], False, "seed100_runs_not_all_there"),
        ("legacy_100_after_42", "m1_legacy", 100, s42, True, None),
        ("legacy_100_without_42_refused", "m1_legacy", 100, s42[:8], False, "seed42_runs_not_all_there"),
        ("legacy_100_other_entry_refused", "m1_legacy", 100, s42 + ["notes"], False, "not_allowed_in_the_root"),
        ("legacy_200_after_42_100", "m1_legacy", 200, s42 + s100, True, None),
        ("legacy_200_exists_refused", "m1_legacy", 200, s42 + s100 + s200[3:4], False, "exists:s519_C1-2_seed200"),
        ("other_branch_refused", "fast", 100, [], False, "branch_or_seed"),
        ("seed42_refused", "memo", 42, [], False, "branch_or_seed")):
    listing = write(TMP / f"listing_{name}.txt", "".join(n + "\n" for n in names))
    r = call(fc.cmd_root, listing=str(listing), seed=seed, branch=branch)
    case(f"root:{name}", r["ok"] is ok and (must is None or must in r["problems"]), r)

for name, rec, branch, ok in (("memo", {"recompute": "m1_geometry_memo", "ok": True}, "memo", True),
                              ("memo_got_m1_refused", {"recompute": "m1", "ok": True}, "memo", False),
                              ("memo_got_absent_refused", {"recompute": "absent", "ok": True}, "memo", False),
                              ("legacy", {"recompute": "absent", "ok": True}, "m1_legacy", True),
                              ("legacy_got_memo_refused", {"recompute": "m1_geometry_memo", "ok": True}, "m1_legacy", False),
                              ("record_not_ok_refused", {"recompute": "m1_geometry_memo", "ok": False}, "memo", False),
                              ("other_branch_refused", {"recompute": "m1", "ok": True}, "m1", False)):
    record = write(TMP / f"rec_{name}.json", json.dumps(rec) + "\n")
    r = call(fc.cmd_recompute_ok, record=str(record), branch=branch)
    case(f"recompute_ok:{name}", r["ok"] is ok, r)

r = call(fc.cmd_run_map, branch="memo", seed=100, revision="a" * 40, done=["C0", "C1-1"])
case("run_map:rows", r["ok"] is True and r["rows"] == [
    {"seed": 100, "condition": "C0", "branch": "memo", "recompute": "m1_geometry_memo", "source_revision": "a" * 40,
     "run_root": "s5_19_formal_memo", "run_name": "s519_C0_seed100"},
    {"seed": 100, "condition": "C1-1", "branch": "memo", "recompute": "m1_geometry_memo", "source_revision": "a" * 40,
     "run_root": "s5_19_formal_memo", "run_name": "s519_C1-1_seed100"}], r)
r = call(fc.cmd_run_map, branch="m1_legacy", seed=200, revision="b" * 40, done=["C2-4"])
case("run_map:legacy", r["ok"] is True and r["rows"][0]["recompute"] == "absent"
     and r["rows"][0]["run_root"] == "s5_19_formal", r)
r = call(fc.cmd_run_map, branch="memo", seed=100, revision="a" * 40, done=["C9"])
case("run_map:unknown_condition_refused", r["ok"] is False, r)
r = call(fc.cmd_seed100_accepted, branch="m1_legacy", sessions_root=str(TMP))
case("seed100_accepted:none_recorded_yet_refused", r["ok"] is False and r["problems"] == ["seed100_not_accepted_yet"], r)
# report 361.2: memo's accepted seed-100 session is recorded; m1_legacy's is not
case("seed100_accepted:memo_recorded_legacy_not", fc.SEED100_ACCEPTED == {
    "memo": ("20261126T155841Z_memo_seed100", "96e523a549552e2ff78cd3bfbdea23b12a20f4ef45181b12532669d7d8fe48ca"),
    "m1_legacy": None})
if Path("../.tmp/s5_19_formal/20261126T155841Z_memo_seed100/run_map.json").is_file():
    r = call(fc.cmd_seed100_accepted, branch="memo", sessions_root="../.tmp/s5_19_formal")
    case("seed100_accepted:the_accepted_memo_session_as_it_is", r["ok"] is True, r)
else:
    case("seed100_accepted:run_from_stage5_with_the_accepted_session", False, "run this test from Stage5/")
r = call(fc.cmd_seed100_accepted, branch="memo", sessions_root=str(TMP))
case("seed100_accepted:memo_elsewhere_refused", r["ok"] is False and "run_map_not_the_accepted_one" in r["problems"], r)
rows = call(fc.cmd_run_map, branch="memo", seed=100, revision="a" * 40, done=list(fc.PRESETS))
rmap = write(TMP / "20991231T000000Z_memo_seed100" / "run_map.json", {"rows": rows["rows"]})
fixed = {"memo": ("20991231T000000Z_memo_seed100", hashlib.sha256(rmap.read_bytes()).hexdigest()), "m1_legacy": None}
r = fc.cmd_seed100_accepted(argparse.Namespace(branch="memo", sessions_root=str(TMP)), fixed)
case("seed100_accepted:the_recorded_session", r["problems"] == [], r)
r = fc.cmd_seed100_accepted(argparse.Namespace(branch="m1_legacy", sessions_root=str(TMP)), fixed)
case("seed100_accepted:other_branch_refused", r["problems"] == ["seed100_not_accepted_yet"], r)
short = write(TMP / "20991230T000000Z_memo_seed100" / "run_map.json", {"rows": rows["rows"][:8]})
r = fc.cmd_seed100_accepted(argparse.Namespace(branch="memo", sessions_root=str(TMP)),
                            {"memo": ("20991230T000000Z_memo_seed100", hashlib.sha256(short.read_bytes()).hexdigest())})
case("seed100_accepted:eight_rows_refused", "not_nine_seed100_rows_of_this_branch" in r["problems"], r)
write(rmap, {"rows": rows["rows"], "x": 1})
r = fc.cmd_seed100_accepted(argparse.Namespace(branch="memo", sessions_root=str(TMP)), fixed)
case("seed100_accepted:changed_run_map_refused", "run_map_not_the_accepted_one" in r["problems"], r)
# report 357.2 FORMAL-R2: the saved run map is exactly what run_map gives
args = dict(branch="memo", seed=100, revision="a" * 40, done=["C0", "C1-1"])
good = call(fc.cmd_run_map, **args)
saved = write(TMP / "saved_run_map.json", json.dumps(good, sort_keys=True) + "\n")
r = call(fc.cmd_run_map_ok, record=str(saved), **args)
case("run_map_ok:as_written", r["ok"] is True, r)
for name, text in (("empty", ""), ("two_lines", json.dumps(good) + "\n" + json.dumps(good) + "\n"),
                   ("not_json", "{\n"), ("not_ok", json.dumps(dict(good, ok=False)) + "\n"),
                   ("a_row_less", json.dumps(dict(good, rows=good["rows"][:1])) + "\n"),
                   ("other_revision", json.dumps(dict(good, rows=[dict(x, source_revision="b" * 40) for x in good["rows"]])) + "\n")):
    write(saved, text)
    r = call(fc.cmd_run_map_ok, record=str(saved), **args)
    case(f"run_map_ok:{name}_refused", r["ok"] is False, r)
write(saved, json.dumps(good) + "\n")
r = call(fc.cmd_run_map_ok, record=str(saved), **dict(args, done=["C0", "C1-1", "C2-1"]))
case("run_map_ok:other_done_list_refused", r["ok"] is False, r)
r = call(fc.cmd_budget, used=10, remaining_runs=2, estimate=5, budget=20)
case("budget:fits", r["ok"] is True, r)
r = call(fc.cmd_budget, used=11, remaining_runs=2, estimate=5, budget=20)
case("budget:over_refused", r["ok"] is False, r)
case("strict_seed:42_refused", call(lambda a: fc._with_seed(42) and {"problems": []})["ok"] is False)

shutil.rmtree(TMP)
failed = [r for r in RESULTS if not r[1]]
for name, good, detail in RESULTS:
    print(json.dumps({"case": name, "pass": good, **({} if good else {"detail": str(detail)[:600]})}, sort_keys=True))
print(json.dumps({"summary": "formal_check_test", "cases": len(RESULTS), "failed": len(failed)}))
sys.exit(1 if failed else 0)
