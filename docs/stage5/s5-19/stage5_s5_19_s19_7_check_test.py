#!/usr/bin/env python3
"""S5-19 S19-7: check of stage5_s5_19_s19_7_check.py on altered copies of a saved V2 run (report 223 R3).

Standard library only; no GPU, no torch, no Stage5 code. Run from Stage5/:

  python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_7_check_test.py; echo "exit=$?"

The base is a COPY of the development V2 run 20261105T141026Z (S19-4e-3; older sources, so its known problems
are the old sources, the 128 self-check cases and its V1 gate on an older V1 run). Each case alters the copy
and expects the named problem, which the base does not have. The saved run is never changed. One line per
case, then a summary; exit 0 = every case passed.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import stat
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s19_7_check", HERE / "stage5_s5_19_s19_7_check.py")
ck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ck)

BASE_RUN = Path("../.tmp/s5_19_verify/v2_runs/20261105T141026Z")
BASE_SUMMARY_SHA256 = "2f6f4bd329db25e6d455350f9aa5d174d8864113849c5da9e0857e72ed8c04c1"  # report 154.1
OLD_SOURCE_PROBLEMS = ("results:sources_61_not_82", "results:source_hash_differs:", "selftest:cases_not_129", "v1_gate")


def read(path: Path) -> list:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_check(root: Path, run: Path) -> dict:
    before = root / "before.txt"
    before.write_text("")
    log = root / "v2.log"
    lines = [f"[v2] run directory: {run}"] + [f"{ck.s6.sha256(run / n)}  {run / n}" for n in ck.RUN_FILES]
    log.write_text("\n".join(lines) + "\n")
    return ck.cmd_stage(Namespace(log=str(log), root=str(root / "runs"), before=str(before)))


def fresh(tmp: Path, name: str) -> tuple[Path, Path]:
    root = tmp / name
    run = root / "runs" / BASE_RUN.name
    shutil.copytree(BASE_RUN, run)
    for p in [run, *run.iterdir()]:
        p.chmod(p.stat().st_mode | stat.S_IWUSR)
    return root, run


def alter_invocations(run: Path, fn) -> None:
    rows = read(run / "invocations.jsonl")
    write(run / "invocations.jsonl", fn(rows))


def case_drop(rows):
    return [r for r in rows if r["label"] != "V-GRAD-5"]


def case_empty_range(rows):
    k = next(i for i, r in enumerate(rows) if r["label"] == "V-INF-1")
    at = rows[k]["line_end"]
    return rows[:k + 1] + [{"label": "V-INF-1", "expected_ids": [], "line_start": at, "line_end": at, "exit_code": 0}] + rows[k + 1:]


def case_reversed(rows):
    rows[3]["line_start"], rows[3]["line_end"] = rows[3]["line_end"], rows[3]["line_start"]
    return rows


def case_not_integer(rows):
    rows[0]["line_end"] = str(rows[0]["line_end"])
    return rows


def case_labels_swapped(rows):
    rows[1]["label"], rows[2]["label"] = rows[2]["label"], rows[1]["label"]
    return rows


def g_targets_swapped(run: Path) -> None:
    inv = read(run / "g_invocations.jsonl")
    inv[11]["target"], inv[12]["target"] = inv[12]["target"], inv[11]["target"]
    write(run / "g_invocations.jsonl", inv)


def g_records_swapped(run: Path) -> None:
    rec = read(run / "g_records.jsonl")
    rec[11], rec[12] = rec[12], rec[11]
    write(run / "g_records.jsonl", rec)


def cap_condition_replaced(run: Path) -> None:
    rows = read(run / "results.jsonl")
    for r in rows:
        if r["id"] == "V-CAP-1:C2-4":
            r["id"] = "V-CAP-1:C3-1"
    write(run / "results.jsonl", rows)


def cuda_visible_set(run: Path) -> None:
    rows = read(run / "results.jsonl")
    for r in rows:
        r["runtime"]["cuda_visible_devices"] = "0"
    write(run / "results.jsonl", rows)


CASES = (
    ("invocation_missing", lambda run: alter_invocations(run, case_drop), "invocation:count_18_not_19"),
    ("invocation_extra_empty_range", lambda run: alter_invocations(run, case_empty_range), "invocation:count_20_not_19"),
    ("invocation_extra_empty_range_rejected", lambda run: alter_invocations(run, case_empty_range), ":line_range_"),
    ("invocation_reversed_range", lambda run: alter_invocations(run, case_reversed), "invocation3:V-ADP-3:line_range_"),
    ("invocation_not_integer", lambda run: alter_invocations(run, case_not_integer), "invocation0:V-INIT-4:not_integers"),
    ("invocation_labels_swapped_order", lambda run: alter_invocations(run, case_labels_swapped), "invocation:labels_or_order"),
    ("invocation_labels_swapped_rows", lambda run: alter_invocations(run, case_labels_swapped), ":rows_do_not_belong"),
    ("g_invocation_targets_swapped_order", g_targets_swapped, "g_invocation:labels_or_order"),
    ("g_invocation_targets_swapped_rows", g_targets_swapped, ":record_does_not_belong"),
    ("g_records_swapped", g_records_swapped, "g_records:targets_or_order"),
    ("v_cap_1_condition_replaced", cap_condition_replaced, "v_cap_1:conditions"),
    ("cuda_visible_devices_set", cuda_visible_set, "results:cuda_visible_devices_set"),
)


def main() -> int:
    if ck.s6.sha256(BASE_RUN / "summary.json") != BASE_SUMMARY_SHA256:
        print(json.dumps({"summary": "s5_19_s19_7_check_test", "status": "fail", "reason": "base run differs"}))
        return 1
    failed = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        root, run = fresh(tmp, "base")
        base = run_check(root, run)["problems"]
        unknown = [p for p in base if not p.startswith(OLD_SOURCE_PROBLEMS)]
        ok = bool(base) and not unknown
        print(json.dumps({"case": "base_only_old_source_problems", "status": "pass" if ok else "fail",
                          "detail": unknown[:10]}))
        if not ok:
            failed.append("base_only_old_source_problems")
        for name, alter, want in CASES:
            root, run = fresh(tmp, name)
            alter(run)
            got = run_check(root, run)["problems"]
            hit = [p for p in got if want in p and p not in base]
            print(json.dumps({"case": name, "status": "pass" if hit else "fail", "want": want,
                              "detail": hit[:3] if hit else [p for p in got if p not in base][:5]}))
            if not hit:
                failed.append(name)
        busy = tmp / "gpu_busy.txt"
        busy.write_text("name, memory.total [MiB], memory.used [MiB], utilization.gpu [%]\n"
                        "NVIDIA GeForce RTX 5090, 32607 MiB, 2000 MiB, 5 %\npid, used_gpu_memory [MiB]\n1234, 1500 MiB\n")
        ok = "compute_processes_present:1" in ck.cmd_gpu(Namespace(record=str(busy)))["problems"]
        print(json.dumps({"case": "gpu_compute_process_refused", "status": "pass" if ok else "fail"}))
        if not ok:
            failed.append("gpu_compute_process_refused")
    print(json.dumps({"summary": "s5_19_s19_7_check_test", "cases": len(CASES) + 2, "failed": failed,
                      "status": "pass" if not failed else "fail"}))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
