#!/usr/bin/env python3
"""S5-19 S19-11 (report 363): synthetic checks of stage5_s5_19_s19_11.py. Standard library only, temporary files only;
no real record, no Stage5 code beyond the stdlib-only comparison rules.

    cd Stage5 && python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_11_test.py; echo "exit=$?"
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s19_11", HERE / "stage5_s5_19_s19_11.py")
h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h)
RESULTS: list[tuple[str, bool, object]] = []
TMP = Path(tempfile.mkdtemp(prefix="s519_s19_11_test_"))
PRESETS = h.PRESETS


def case(name: str, good: bool, detail: object = None) -> None:
    RESULTS.append((name, bool(good), None if good else detail))


def write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value) + "\n")
    return path


def refused(fn, *args) -> str | None:
    try:
        fn(*args)
    except h.Refused as r:
        return str(r)
    return None


# ---- view_plan -----------------------------------------------------------------------------------------------------
def world(tag: str):
    root = TMP / tag
    p2 = root / h.PHASE2_SESSION
    for p in PRESETS:
        write(p2 / f"run_{p}.json", {"status": "phase2_complete", "logical_run_id": f"s519_{p}_seed42"})
    maps = {}
    for seed in (100, 200):
        arm = ["C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4"]   # the launcher's order
        rows = [{"seed": seed, "condition": p, "branch": "memo", "run_name": f"s519_{p}_seed{seed}",
                 "run_root": "s5_19_formal_memo", "recompute": "m1_geometry_memo", "source_revision": "a" * 40}
                for p in arm]
        path = write(root / "sessions" / f"sess{seed}" / "run_map.json", {"check": "run_map", "ok": True, "rows": rows})
        maps[seed] = (f"sess{seed}", hashlib.sha256(path.read_bytes()).hexdigest())
    return root, p2, maps


root, p2, maps = world("a")
saved = dict(h.RUN_MAPS)
h.RUN_MAPS.clear()
h.RUN_MAPS.update(maps)
rows = h.view_plan(root / "sessions", p2)
case("view_plan:the_27_runs", len(rows) == 27 and rows[0] == ("s519_C0_seed42", "s5_19_formal", 42, "C0")
     and rows[9] == ("s519_C0_seed100", "s5_19_formal_memo", 100, "C0") and rows[-1][0] == "s519_C2-4_seed200", rows[:2])
data = json.loads((root / "sessions" / "sess100" / "run_map.json").read_text())
data["rows"][2]["run_name"] = "s519_C1-1_seed100"
alt = write(root / "sessions" / "sess100x" / "run_map.json", data)
h.RUN_MAPS[100] = ("sess100x", hashlib.sha256(alt.read_bytes()).hexdigest())
case("view_plan:run_name_not_of_its_condition_refused", refused(h.view_plan, root / "sessions", p2) == "run_map_rows:seed100")
h.RUN_MAPS[100] = maps[100]
case("view_plan:no_seed_twice", len({r[0] for r in rows}) == 27)
case("view_plan:other_phase2_session_refused",
     refused(h.view_plan, root / "sessions", root / "other") == "phase2_session_not_the_accepted_one")
write(p2 / "run_C1-3.json", {"status": "stopped", "logical_run_id": "s519_C1-3_seed42"})
case("view_plan:seed42_not_complete_refused", refused(h.view_plan, root / "sessions", p2) == "seed42_not_complete:C1-3")
write(p2 / "run_C1-3.json", {"status": "phase2_complete", "logical_run_id": "s519_C1-3_seed42"})
rm = root / "sessions" / "sess200" / "run_map.json"
rm.write_text(rm.read_text() + " ")
case("view_plan:changed_run_map_refused", refused(h.view_plan, root / "sessions", p2) == "run_map_not_the_accepted_one:seed200")
data = json.loads(rm.read_text())
data["rows"] = data["rows"][:8]
write(rm, data)
h.RUN_MAPS[200] = (maps[200][0], hashlib.sha256(rm.read_bytes()).hexdigest())
case("view_plan:eight_rows_refused", refused(h.view_plan, root / "sessions", p2) == "run_map_rows:seed200")
h.RUN_MAPS.clear()
h.RUN_MAPS.update(saved)
case("view_plan:fixed_accepted_hashes", h.RUN_MAPS == {
    100: ("20261126T155841Z_memo_seed100", "96e523a549552e2ff78cd3bfbdea23b12a20f4ef45181b12532669d7d8fe48ca"),
    200: ("20261129T092217Z_memo_seed200", "3c9f051ac93f0eef56c30fdf212d7292ce0db54492f67a40545001665d7a2875")})
real = Path("../.tmp/s5_19_formal")
if real.is_dir() and Path("../.tmp/s5_19_s19_9/20261110T224836Z_phase2").is_dir():
    rows = h.view_plan(real, Path("../.tmp/s5_19_s19_9/20261110T224836Z_phase2"))
    case("view_plan:the_accepted_records_as_they_are", len(rows) == 27, len(rows))
else:
    case("view_plan:run_from_stage5_with_the_accepted_records", False, "run this test from Stage5/")


# ---- targets -------------------------------------------------------------------------------------------------------
def run_dir(tag: str, aux_epoch: int, **aux_extra) -> Path:
    run = TMP / tag
    for e in range(1, 21):
        write(run / "manifests" / f"epoch_{e:04d}_complete.json", {"checkpoint": {"sha256": f"{e:064x}"}})
    alias = aux_epoch in (5, 10, 20)
    aux = {"status": "selected", "epoch": aux_epoch, "ap": 0.5, "alias_of_fixed_epoch": alias,
           "evaluation_label": f"C1-2_s100_e{aux_epoch:02d}" + ("" if alias else "_best")}
    aux.update(aux_extra)
    write(run / "aux_best.json", aux)
    return run


t = h.targets(run_dir("r1", 13), "C1-2", 100)
case("targets:three_fixed_and_the_aux_best", [x[0] for x in t] == ["C1-2_s100_e05", "C1-2_s100_e10", "C1-2_s100_e20",
                                                                    "C1-2_s100_e13_best"]
     and t[3][1:] == (13, f"{13:064x}", "epochs/epoch_0013/evaluation", "aux_best") and t[0][4] == "fixed", t)
t = h.targets(run_dir("r2", 10), "C1-2", 100)
case("targets:aux_best_at_a_fixed_epoch_is_an_alias", [x[0] for x in t] == ["C1-2_s100_e05", "C1-2_s100_e10",
                                                                            "C1-2_s100_e20"], t)
case("targets:aux_not_selected_refused", refused(h.targets, run_dir("r3", 13, status="undetermined"), "C1-2", 100)
     == "aux_best_not_selected")
case("targets:alias_flag_refused", refused(h.targets, run_dir("r4", 13, alias_of_fixed_epoch=True), "C1-2", 100)
     == "aux_best_alias_flag")
case("targets:label_refused", refused(h.targets, run_dir("r5", 13, evaluation_label="C1-2_s100_e13"), "C1-2", 100)
     == "aux_best_label")
bad = run_dir("r6", 13)
write(bad / "manifests" / "epoch_0010_complete.json", {"checkpoint": {"sha256": "x"}})
case("targets:bad_checkpoint_hash_refused", refused(h.targets, bad, "C1-2", 100) == "checkpoint_hash:epoch10")


# ---- tables --------------------------------------------------------------------------------------------------------
def comparison(drop=None):
    results = {}
    for p in PRESETS:
        results[p] = {}
        for s in h.SEEDS:
            aps = [0.3 + 0.01 * e for e in range(1, 21)]
            if p == "C1-1" and s == 100:   # a lasting drop from epoch 12 (best 0.42 at 12? no: best at 11)
                aps = [0.3 + 0.01 * e for e in range(1, 12)] + [0.40] * 9
            if drop == (p, s):
                aps[3] = None
            results[p][str(s)] = {"complete": True,
                                  "epochs": {str(e): {"ap": aps[e - 1]} for e in range(1, 21)},
                                  "aux_best": {"epoch": 20, "ap": aps[19], "alias_of_fixed_epoch": True}}
    return {"results": results}


out = h.tables(comparison())
row = next(r for r in out["rows"] if r["condition"] == "C1-1" and r["seed"] == 100)
case("tables:27_rows", len(out["rows"]) == 27 and out["schema"] == h.SCHEMA)
case("tables:onset_by_the_comparison_rule", row["degradation_onset_epoch"] == 12
     and out["per_condition"]["C1-1"]["degradation_observed_seeds"] == 1
     and out["per_condition"]["C0"]["degradation_onset_epochs"] == [None, None, None], row)
case("tables:fixed_aps_and_aux", row["ap_fixed"] == {"5": 0.35, "10": 0.4, "20": 0.4} and row["aux_best_epoch"] == 20,
     row)
case("tables:aux_summary", abs(out["per_condition"]["C0"]["aux_best_ap"]["mean"] - 0.5) < 1e-12
     and out["per_condition"]["C0"]["aux_best_ap"]["sd"] == 0.0)
out = h.tables(comparison(drop=("C2-3", 200)))
row = next(r for r in out["rows"] if r["condition"] == "C2-3" and r["seed"] == 200)
case("tables:missing_ap_no_onset_never_filled", row["degradation_onset_epoch"] is None
     and row["ap_all_epochs_finite"] is False)
case("tables:nothing_private", refused(h._no_private, out) is None
     and refused(h._no_private, {"x": "/mnt/data/a.h5"}) == "path_like_value"
     and refused(h._no_private, {"per_video": 1}) == "video_level_value")

# CLI: tables refuses an existing output; prints no path
cmpf = write(TMP / "cmp.json", comparison())
outf = TMP / "tables.json"
done = subprocess.run([sys.executable, "-I", str(HERE / "stage5_s5_19_s19_11.py"), "tables", "--comparison", str(cmpf),
                       "--out", str(outf)], capture_output=True, text=True, check=False)
case("cli:tables_written", done.returncode == 0 and outf.is_file() and str(TMP) not in done.stdout + done.stderr, done)
done = subprocess.run([sys.executable, "-I", str(HERE / "stage5_s5_19_s19_11.py"), "tables", "--comparison", str(cmpf),
                       "--out", str(outf)], capture_output=True, text=True, check=False)
case("cli:existing_output_refused", done.returncode == 2 and "output_exists" in done.stderr, done)
done = subprocess.run([sys.executable, "-I", str(HERE / "stage5_s5_19_s19_11.py"), "targets", "--run-dir",
                       str(TMP / "none"), "--preset", "C0", "--seed", "100"], capture_output=True, text=True, check=False)
case("cli:missing_run_no_path_printed", done.returncode == 2 and str(TMP) not in done.stderr, done)

shutil.rmtree(TMP)
failed = [r for r in RESULTS if not r[1]]
for name, good, detail in RESULTS:
    print(json.dumps({"case": name, "pass": good, **({} if good else {"detail": str(detail)[:600]})}, sort_keys=True))
print(json.dumps({"summary": "s19_11_test", "cases": len(RESULTS), "failed": len(failed)}))
sys.exit(1 if failed else 0)
