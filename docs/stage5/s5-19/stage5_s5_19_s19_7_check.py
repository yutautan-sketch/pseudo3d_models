#!/usr/bin/env python3
"""S5-19 S19-7 (formal V2, GPU synthetic): checks around the one V2 run (report 222).

Standard library only. Run from Stage5/ by stage5_s5_19_s19_7_run.sh; it never imports Stage5 code, never
touches the GPU and never changes a file. The candidate-list and environment checks are the ones of S19-6
(stage5_s5_19_s19_6_check.py, loaded by path, unchanged). Each subcommand prints one JSON line and exits
0 (ok) or 1 (not ok).

  candidates --output F         as S19-6: the 98 listed paths, each ": OK"
  env --record F --baseline LOG as S19-6: the environment section equals the J-1 record
  gpu --record F                the GPU before the run: the expected device, no compute process
  v1 --summary F                the formal V1 run (S19-6) is the one V2 is gated on, unchanged
  stage --log F --root D --before F
                                the V2 run of this session: one new run directory, the one the launcher printed;
                                files, counts, collection, required pass, G evidence, V1 gate, V-CAP-1, sources.
                                review_required (H4 etc.) is reported apart and does not change "ok".
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

_spec = importlib.util.spec_from_file_location("s19_6_check", Path(__file__).resolve().parent / "stage5_s5_19_s19_6_check.py")
s6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s6)

V1_RUN_ID = "20261108T153247Z"
V1_SUMMARY_SHA256 = "016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d"
V1_SOURCES = 74
V2_CASES = 122
V2_SOURCES = 82  # the V1 74 and the eight V2 harness files (audit package)
PER_ID = {"V-ADP-4": 9, "V-GRAD-4": 9, "V-VID-1": 9, "V-VID-4": 9, "V-SR-2": 9, "V-CAP-1": 9, "V-CAP-2": 9,
          "V-INIT-4": 8, "V-ADP-2": 8, "V-GRAD-1": 8, "V-GRAD-2": 8, "V-VID-3": 8, "V-INF-3": 8, "V-ADP-3": 4,
          "V-ADP-5": 2, "V-GRAD-3": 2, "V-ADP-1": 1, "V-GRAD-5": 1, "V-INF-1": 1}
CONDITIONS = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
ID_ORDER = ("V-INIT-4", "V-ADP-1", "V-ADP-2", "V-ADP-3", "V-ADP-4", "V-ADP-5", "V-GRAD-1", "V-GRAD-2", "V-GRAD-3",
            "V-GRAD-4", "V-GRAD-5", "V-VID-1", "V-VID-3", "V-VID-4", "V-SR-2", "V-INF-1", "V-INF-3", "V-CAP-1", "V-CAP-2")
# the G targets in the launcher's order (s5_19_v2_g_path.TARGETS): U0, FIX, then R and P per condition
_G_CONDS = (("V-GRAD-4", CONDITIONS), ("V-GRAD-2", CONDITIONS[1:]), ("V-GRAD-3", ("C1-4", "C2-4")),
            ("V-VID-1", CONDITIONS), ("V-ADP-3", ("C1-3", "C2-3", "C1-4", "C2-4")), ("V-SR-2", CONDITIONS))
G_ORDER = ("U0-R", "U0-P", *(f"FIX:V-SR-2:{c}" for c in CONDITIONS),
           *(f"{side}:{vid}:{c}" for vid, conds in _G_CONDS for c in conds for side in ("R", "P")))
RECORD_ONLY = sorted(f"V-CAP-2:{c}" for c in CONDITIONS)
G_CONDITIONS, G_PASSES = 41, 1214
SELFTEST_CASES, G_SELFTEST_CASES = 129, 276
M_SAFE_FRACTION = 0.10
GPU_NAME, GPU_TOTAL_MIB = "NVIDIA GeForce RTX 5090", "32607 MiB"
RUN_FILES = ("gpu_preflight.txt", "selftest.jsonl", "g_selftest.jsonl", "v1_gate.json", "g_records.jsonl",
             "g_invocations.jsonl", "results.jsonl", "invocations.jsonl", "summary.json")
V1_GATE_CHECKS = ("catalog", "lines_readable", "one_source_record", "recomputed_all_required_pass", "recomputed_cases",
                  "recomputed_collection_complete", "sources_unchanged_now", "summary_agrees", "summary_schema")


def cmd_gpu(a) -> dict:
    lines = [l.strip() for l in Path(a.record).read_text().splitlines() if l.strip()]
    problems = []
    gpus = [l for l in lines if l.startswith("NVIDIA ")]
    if len(gpus) != 1:
        problems.append(f"gpu_lines_{len(gpus)}_not_1")
    else:
        name, total = [x.strip() for x in gpus[0].split(",")][:2]
        if name != GPU_NAME or total != GPU_TOTAL_MIB:
            problems.append(f"gpu_differs:{name},{total}")
    if "pid, used_gpu_memory [MiB]" not in lines:
        problems.append("compute_app_header_missing")
    else:
        apps = lines[lines.index("pid, used_gpu_memory [MiB]") + 1:]
        if apps:
            problems.append(f"compute_processes_present:{len(apps)}")
    return {"check": "gpu", "gpu": gpus, "problems": problems}


def cmd_v1(a) -> dict:
    path = Path(a.summary)
    problems = []
    if s6.sha256(path) != V1_SUMMARY_SHA256:
        problems.append("v1_summary_hash_differs")
    s = json.loads(path.read_text())
    if s.get("run_id") != V1_RUN_ID or s.get("stage") != "V1" or s.get("all_required_pass") is not True:
        problems.append("v1_summary_content")
    if path.parent.name != V1_RUN_ID:
        problems.append("v1_summary_not_in_the_formal_run")
    return {"check": "v1", "run": V1_RUN_ID, "problems": problems}


def _last(path: Path) -> tuple[dict, list]:
    lines = s6.jsonl(path)
    return (lines[-1], lines[:-1]) if lines else ({}, [])


def _invocations(inv: list, lines: list, key: str, order: tuple, where: str) -> list[str]:
    """R3: the expected number, labels / targets in the expected order, integer non-empty ranges that follow each
    other and cover every line, exit 0, and the lines of each range belong to that label / target."""
    problems, covered = [], 0
    if len(inv) != len(order):
        problems.append(f"{where}:count_{len(inv)}_not_{len(order)}")
    if [i.get(key) for i in inv] != list(order):
        problems.append(f"{where}:labels_or_order")
    for k, i in enumerate(inv):
        start, end, rc = i.get("line_start"), i.get("line_end"), i.get("exit_code")
        name = f"{where}{k}:{i.get(key)}"
        if not all(type(x) is int for x in (start, end, rc)):
            problems.append(f"{name}:not_integers")
            continue
        if rc != 0:
            problems.append(f"{name}:exit_{rc}")
        if start != covered or end <= start or end > len(lines):
            problems.append(f"{name}:line_range_{start}_{end}")
            covered = max(covered, end if isinstance(end, int) else covered)
            continue
        covered = end
        rows = lines[start:end]
        if key == "label":
            if any(r.get("verification_id") != i.get("label") for r in rows) \
                    or i.get("expected_ids") != [r.get("id") for r in rows] or len(rows) != PER_ID.get(i.get("label")):
                problems.append(f"{name}:rows_do_not_belong")
        elif len(rows) != 1 or rows[0].get("target") != i.get("target"):
            problems.append(f"{name}:record_does_not_belong")
    if covered != len(lines):
        problems.append(f"{where}:lines_outside")
    return problems


def cmd_stage(a) -> dict:
    cand = s6.candidates()
    log_text = Path(a.log).read_text()
    printed, problems = s6.one_line(log_text, "[v2] run directory: ")
    run, more = s6.new_run(Path(a.root), Path(a.before), printed)
    problems += more
    if run is None:
        return {"check": "stage:v2", "problems": problems}
    files = [run / n for n in RUN_FILES]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        return {"check": "stage:v2", "run": str(run), "problems": problems + [f"file_missing:{m}" for m in missing]}
    problems += s6.check_printed(log_text, files)
    f = dict(zip(RUN_FILES, files))

    # self-checks and the V1 gate
    problems += s6.selftest_problems(s6.jsonl(f["selftest.jsonl"]), "selftest")
    last, body = _last(f["g_selftest.jsonl"])
    if last.get("summary") != "s5_19_v2_g_selftest" or last.get("status") != "pass" or last.get("failed") != [] \
            or last.get("cases") != G_SELFTEST_CASES or len(body) != G_SELFTEST_CASES \
            or any(c.get("status") != "pass" for c in body):
        problems.append("g_selftest")
    gate = json.loads(f["v1_gate.json"].read_text())
    checks = gate.get("checks", {})
    if gate.get("status") != "pass" or gate.get("v1_run_id") != V1_RUN_ID or gate.get("changed_sources") != [] \
            or gate.get("recorded_sources") != V1_SOURCES or gate.get("recomputed_problems") != [] \
            or sorted(checks) != sorted(V1_GATE_CHECKS) or not all(v is True for v in checks.values()):
        problems.append("v1_gate")

    # summary
    s = json.loads(f["summary.json"].read_text())
    want = {"schema": "s5_19_verify_summary_v1", "stage": "V2", "run_id": run.name, "catalog_sha256": s6.CATALOG_SHA256,
            "expected_cases": V2_CASES, "received_cases": V2_CASES, "collection_complete": True,
            "all_required_pass": True, "missing": [], "duplicated": [], "unknown": [], "invalid_lines": [],
            "not_passed": {}, "record_only": RECORD_ONLY, "problems": []}
    problems += [f"summary:{k}" for k, v in want.items() if s.get(k) != v]
    counts = s.get("status_counts", {})
    if counts.get("pass") != V2_CASES or sum(v for v in counts.values() if isinstance(v, int)) != V2_CASES:
        problems.append("summary:status_counts")
    ge = s.get("g_evidence", {})
    m = ge.get("measurement", {})
    if ge.get("ok") is not True or ge.get("problem_count") != 0 or ge.get("problems") != [] \
            or ge.get("records_sha256") != s6.sha256(f["g_records.jsonl"]) \
            or ge.get("invocations_sha256") != s6.sha256(f["g_invocations.jsonl"]):
        problems.append("g_evidence")
    if m.get("conditions") != {"pass": G_CONDITIONS} or m.get("h1") != {"met": G_CONDITIONS, "not_judged": 0, "not_met": 0} \
            or m.get("logical_passes") != {"counted": G_PASSES, "fixed": G_PASSES} or m.get("stopped") != [] \
            or m.get("required_negatives_not_run") != 0 or m.get("u0") != {"U0-P": "met", "U0-R": "met"} \
            or m.get("fix") != {c: "completed" for c in CONDITIONS}:
        problems.append("g_evidence:measurement")

    # results and invocations
    rows = s6.jsonl(f["results.jsonl"])
    if len(rows) != V2_CASES or len({r.get("id") for r in rows}) != V2_CASES:
        problems.append("results:rows_not_unique_cases")
    if Counter(r.get("verification_id") for r in rows) != Counter(PER_ID):
        problems.append("results:cases_per_id")
    first = rows[0].get("source_sha256") if rows else None
    runtimes = set()
    for r in rows:
        if r.get("run_id") != run.name or r.get("catalog_sha256") != s6.CATALOG_SHA256 or r.get("status") != "pass":
            problems.append(f"results:{r.get('id')}:run_catalog_or_status")
        if r.get("source_sha256") != first:
            problems.append(f"results:{r.get('id')}:sources_differ_between_rows")
        runtimes.add(json.dumps(r.get("runtime"), sort_keys=True))
    problems += s6.sources_match(first, V2_SOURCES, cand, "results")
    runtime = json.loads(next(iter(runtimes))) if len(runtimes) == 1 else {}
    if len(runtimes) != 1 or runtime.get("device") != "cuda:0" or runtime.get("gpu_name") != GPU_NAME \
            or runtime.get("backbone") != "real PointNeXt-S (FX-STUB not installed)":
        problems.append(f"results:runtime_{len(runtimes)}_kinds_or_not_the_gpu")
    if runtime.get("cuda_visible_devices") is not None:
        problems.append("results:cuda_visible_devices_set")  # R1: not set in the launcher's environment
    problems += _invocations(s6.jsonl(f["invocations.jsonl"]), rows, "label", ID_ORDER, "invocation")

    # G records
    g = s6.jsonl(f["g_records.jsonl"])
    if [x.get("target") for x in g] != list(G_ORDER):
        problems.append("g_records:targets_or_order")
    for x in g:
        if x.get("run_id") != run.name or x.get("state") != "completed" or x.get("valid") is not True:
            problems.append(f"g_records:{x.get('target')}:run_state_or_valid")
        if x.get("source_sha256") != first:
            problems.append(f"g_records:{x.get('target')}:sources_differ_from_results")
    problems += _invocations(s6.jsonl(f["g_invocations.jsonl"]), g, "target", G_ORDER, "g_invocation")

    # V-CAP-1: margin_effective >= M_safe = 10 % of the total, on all nine conditions (M-1, L, K = 2)
    cap = {}
    for r in rows:
        if r.get("verification_id") != "V-CAP-1":
            continue
        v = r.get("values", {})
        c = v.get("C", {})
        total = v.get("total_bytes")
        ok = (c.get("status") == "pass" and v.get("checkpoint") == "M-1" and isinstance(total, int)
              and abs(c.get("m_safe", -1) - M_SAFE_FRACTION * total) < 1.0 and c.get("margin_effective", -1) >= c.get("m_safe", 0))
        if not ok:
            problems.append(f"v_cap_1:{r.get('id')}")
        cap[r.get("id")] = {"margin_effective_gb": round(c.get("margin_effective", 0) / 1e9, 2),
                            "m_safe_gb": round(c.get("m_safe", 0) / 1e9, 2),
                            "peak_reserved_max_gb": round(v.get("peak_reserved_max", 0) / 1e9, 2)}
    if sorted(cap) != sorted(f"V-CAP-1:{c}" for c in CONDITIONS):
        problems.append("v_cap_1:conditions")

    review = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in s.get("review_required", {}).items()
              if k != "meaning"}
    return {"check": "stage:v2", "run": str(run), "cases": len(rows), "sources": len(first or {}),
            "g_targets": len(g), "v_cap_1": cap, "review_required": review, "problems": problems}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--output", required=True)
    e = sub.add_parser("env")
    e.add_argument("--record", required=True)
    e.add_argument("--baseline", required=True)
    sub.add_parser("gpu").add_argument("--record", required=True)
    sub.add_parser("v1").add_argument("--summary", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--log", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--before", required=True)
    a = p.parse_args()
    run = {"candidates": s6.cmd_candidates, "env": s6.cmd_env, "gpu": cmd_gpu, "v1": cmd_v1, "stage": cmd_stage}
    try:
        out = run[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}:{exc}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
