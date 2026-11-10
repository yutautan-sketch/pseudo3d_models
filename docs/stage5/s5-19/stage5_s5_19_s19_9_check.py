#!/usr/bin/env python3
"""S5-19 S19-9 phase 1: checks of stage5_s5_19_s19_9_run.sh (report 274, 275). Standard library only.

Run from Stage5/. Never imports Stage5 code, never touches the GPU, never changes a file and never opens the private
area: it reads the repository, the candidate list, the SHARED records of the accepted runs and the files the outer
script wrote into its shared session (the extract of a run, the output of the record helper, a resource record).
Each subcommand prints one JSON line and exits 0 (ok) or 1 (not ok); the acceptance is the management chat's.

  acmp_accepted --summary F      the formal A-CMP run (S19-6, report 220/273.4): its summary hash; 67 cases of the
                                 12 A-CMP IDs, each once, all passed, collected under the fixed catalog; one source
                                 record of 75 files equal to the listed (current) ones; the 129-case self-check
  e4_accepted --summary F        the accepted E4 run (report 273.3): its summary hash, passed, its fingerprint and
                                 record hash
  e4_record --output F           the record helper's line for that run: passed, the fixed record hash
  resources --record F --disk-min B --ram-min-percent R
                                 disk available >= B bytes, RAM available / total >= R % (report 275.2 P4)
  phase1_run --extract F --preset P --approved D --head H --limit-seconds S
                                 one run of phase 1, from the enumerated extract: epoch 1 complete and bound to its
                                 files, one attempt, the fixed initial artifact, the E4 record and fingerprint, the
                                 pins D, HEAD H and clean, no resource_stops and every resource recorded (P1, P3),
                                 times within S; the exact keys, no metric, nothing path-like
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s8 = _load("s19_8_check", "stage5_s5_19_s19_8_check.py")
s6 = s8.s6

ACMP_RUN_ID = "20261108T153030Z"
ACMP_SUMMARY_SHA256 = "9eb1659f06f71f37a9c9b20fa045f783033835a7718a9f053653f08db0956dfd"   # report 274.2, 275.3
ACMP_CASES, ACMP_IDS, ACMP_SOURCES = 67, tuple(f"A-CMP-{i}" for i in range(1, 13)), 75
CATALOG_PY = "checks/dummy/s5_19_verify_common.py"   # ACMP_CASES, the catalog of the A-CMP harness (fixed source)
E4_RUN_ID = "20261109T200158Z"                                                               # report 273.3
E4_SUMMARY_SHA256 = "ab2b39763f1135463fd4b8d5b714a5d293ed9e0f956bf49954427e98a91ad6e4"
E4_FINGERPRINT = "e7ea4b9f5d058f86539e86f7ec398df726d89a50a8c2291282514a2da8eea1b9"
E4_RECORD_SHA256 = "d818730bd3f0b47050214baf657f0abed7f0449260414246d4e67e2748e70622"
PRESETS = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")
SEED = 42
EXTRACT_SCHEMA = "s5_19_phase1_extract_v1"
EXTRACT_KEYS = {"schema", "logical_run_id", "preset", "seed", "output_dir_is_the_run_root", "init_artifact_sha256",
                "attempts", "attempt_ids", "attempt_end", "stop_records", "input_check", "startup_seconds", "git",
                "status", "epoch", "manifest_sha256", "checkpoint_sha256", "files_listed", "new_best", "seconds",
                "resources", "resource_stops", "disk_need_remaining_bytes", "checkpoint_bytes", "evaluation_bytes",
                "run_dir_bytes"}
END_KEYS = {"attempt_id", "status", "last_complete_epoch", "epoch", "type", "code", "rss_high_water_bytes"}
SECONDS = ("train", "validation", "save", "epoch_total")
RESOURCES = ("gpu_peak_reserved_bytes", "gpu_peak_allocated_bytes", "gpu_free_bytes", "gpu_total_bytes",
             "ram_total_bytes", "ram_available_bytes", "rss_bytes", "rss_high_water_bytes", "disk_free_bytes",
             "disk_total_bytes")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
_hex = s8._hex


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _seconds(value, limit: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= limit


# ---- the accepted runs ----------------------------------------------------------------------------------------


def acmp_expected_cases() -> tuple[set[str], list[str]]:
    """The 67 case IDs of the fixed catalog (report 278.2 P1-A): ACMP_CASES of checks/dummy/s5_19_verify_common.py,
    read as text (never imported) after that file is found to be the listed one."""
    problems = []
    if s6.candidates().get(CATALOG_PY) != s6.sha256(Path(CATALOG_PY)):
        problems.append("catalog_file_not_the_listed_one")
    found = []
    for node in ast.parse(Path(CATALOG_PY).read_text(encoding="utf-8")).body:
        target = node.target if isinstance(node, ast.AnnAssign) else \
            (node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id == "ACMP_CASES":
            found.append(ast.literal_eval(node.value))
    if len(found) != 1 or not isinstance(found[0], dict):
        return set(), problems + ["catalog_acmp_cases_not_found_once"]
    cases = {f"{vid}:{name}" for vid, names in found[0].items() for name in names}
    if sorted(found[0]) != sorted(ACMP_IDS) or len(cases) != ACMP_CASES \
            or sum(len(v) for v in found[0].values()) != ACMP_CASES:
        problems.append("catalog_not_12_ids_67_cases")
    return cases, problems


def cmd_acmp_accepted(a) -> dict:
    path = Path(a.summary)
    run = path.parent
    problems = []
    if s6.sha256(path) != ACMP_SUMMARY_SHA256:
        problems.append("acmp_summary_hash_differs")
    if run.name != ACMP_RUN_ID:
        problems.append("acmp_summary_not_in_the_formal_run")
    s = json.loads(path.read_text())
    want = {"stage": "ACMP", "run_id": ACMP_RUN_ID, "catalog_sha256": s6.CATALOG_SHA256, "expected_cases": ACMP_CASES,
            "received_cases": ACMP_CASES, "collection_complete": True, "all_required_pass": True, "missing": [],
            "duplicated": [], "unknown": [], "invalid_lines": [], "not_passed": {}}
    problems += [f"summary:{k}" for k, v in want.items() if s.get(k) != v]
    counts = s.get("status_counts") or {}
    if counts.get("pass") != ACMP_CASES or sum(v for v in counts.values() if type(v) is int) != ACMP_CASES:
        problems.append("summary:status_counts")
    rows = s6.jsonl(run / "results.jsonl")
    ids = [r.get("id") for r in rows]
    expected, catalog_problems = acmp_expected_cases()
    problems += catalog_problems
    problems += [f"results:missing:{c}" for c in sorted(expected - set(ids))]
    problems += [f"results:unknown:{c}" for c in sorted(set(map(str, ids)) - expected)]
    problems += [f"results:duplicate:{c}" for c in sorted({str(i) for i in ids if ids.count(i) > 1})]
    if len(rows) != ACMP_CASES:
        problems.append("results:not_67_rows")
    if sorted({str(r.get("verification_id")) for r in rows}) != sorted(ACMP_IDS):
        problems.append("results:not_the_12_ids")
    first = rows[0].get("source_sha256") if rows else None
    for r in rows:
        if not str(r.get("id")).startswith(f"{r.get('verification_id')}:") or r.get("status") != "pass" \
                or r.get("run_id") != ACMP_RUN_ID or r.get("catalog_sha256") != s6.CATALOG_SHA256:
            problems.append(f"results:{r.get('id')}")
        if r.get("source_sha256") != first:
            problems.append(f"results:{r.get('id')}:sources_differ_between_rows")
    problems += s6.sources_match(first, ACMP_SOURCES, s6.candidates(), "results")
    problems += s6.selftest_problems(s6.jsonl(run / "selftest.jsonl"), "selftest")
    return {"check": "acmp_accepted", "run": ACMP_RUN_ID, "cases": len(rows), "sources": len(first or {}),
            "problems": problems}


def cmd_e4_accepted(a) -> dict:
    path = Path(a.summary)
    problems = []
    if s6.sha256(path) != E4_SUMMARY_SHA256:
        problems.append("e4_summary_hash_differs")
    if path.parent.name != E4_RUN_ID:
        problems.append("e4_summary_not_in_the_accepted_run")
    s = json.loads(path.read_text())
    r = s.get("result") or {}
    if s.get("run_id") != E4_RUN_ID or s.get("status") != "pass" or s.get("failure_code") is not None \
            or r.get("input_content_fingerprint") != E4_FINGERPRINT or r.get("record_sha256") != E4_RECORD_SHA256:
        problems.append("e4_summary_content")
    return {"check": "e4_accepted", "run": E4_RUN_ID, "problems": problems}


def cmd_e4_record(a) -> dict:
    lines = [l for l in Path(a.output).read_text().splitlines() if l.strip()]
    problems = []
    try:
        out = json.loads(lines[0]) if len(lines) == 1 else None
    except ValueError:
        out = None
    if out != {"check": "e4_record", "run": E4_RUN_ID, "record_sha256": E4_RECORD_SHA256, "matches_summary": True,
               "status": "pass"}:
        problems.append("e4_record_not_the_fixed_one")
    return {"check": "e4_record", "run": E4_RUN_ID, "problems": problems}


def cmd_resources(a) -> dict:
    values = {}
    for line in Path(a.record).read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key in ("disk_available_bytes", "ram_total_kib", "ram_available_kib") and value.isdigit():
            if key in values:
                return {"check": "resources", "problems": [f"repeated:{key}"]}
            values[key] = int(value)
    problems = []
    if set(values) != {"disk_available_bytes", "ram_total_kib", "ram_available_kib"}:
        return {"check": "resources", "problems": ["record_incomplete"]}
    if values["disk_available_bytes"] < a.disk_min:
        problems.append("disk_below_the_minimum")
    if values["ram_total_kib"] <= 0 or values["ram_available_kib"] * 100 < a.ram_min_percent * values["ram_total_kib"]:
        problems.append("ram_available_below_the_minimum")
    return {"check": "resources", **values, "problems": problems}


# ---- one phase-1 run --------------------------------------------------------------------------------------------


def cmd_phase1_run(a) -> dict:
    lines = [l for l in Path(a.extract).read_text().splitlines() if l.strip()]
    where = f"phase1_run:{a.preset}"
    if a.preset not in PRESETS:
        return {"check": where, "problems": ["preset_not_phase1"]}
    try:
        x = json.loads(lines[0]) if len(lines) == 1 else None
    except ValueError:
        x = None
    if not isinstance(x, dict):
        return {"check": where, "problems": ["extract_not_one_json_line"]}
    problems = s8.path_like(x, where)
    if x.get("status") != "epoch_1_complete":
        code = x.get("failure_code") if isinstance(x.get("failure_code"), str) else None
        end = x.get("attempt_end") if isinstance(x.get("attempt_end"), dict) else {}
        return {"check": where, "status": x.get("status"), "failure_code": code,
                "attempt_end": {k: end.get(k) for k in ("status", "type", "code", "epoch")},
                "problems": problems + [f"not_complete:{x.get('status')}"]}
    if set(x) != EXTRACT_KEYS:
        return {"check": where, "problems": problems + ["extract_keys"]}
    run_id = f"s519_{a.preset}_seed{SEED}"
    if (x["schema"], x["logical_run_id"], x["preset"], x["seed"]) != (EXTRACT_SCHEMA, run_id, a.preset, SEED) \
            or type(x["seed"]) is not int:
        problems.append("identity")
    if x["output_dir_is_the_run_root"] is not True:
        problems.append("output_dir")
    if x["init_artifact_sha256"] != s8.INIT_SHA256:
        problems.append("init_artifact")
    if x["attempts"] != 1 or x["attempt_ids"] != ["a001"] or x["stop_records"] != 0:
        problems.append("not_one_clean_attempt")
    end = x["attempt_end"]
    if not isinstance(end, dict) or set(end) != END_KEYS or end["attempt_id"] != "a001" \
            or end["status"] != "stopped_at_epoch_boundary" or end["last_complete_epoch"] != 1 \
            or end["type"] is not None or end["code"] is not None:
        problems.append("attempt_end")
    ic = x["input_check"]
    if not isinstance(ic, dict) or set(ic) != {"record_sha256", "input_content_fingerprint", "pins_sha256",
                                               "recompute_seconds"}:
        problems.append("input_check_keys")
    else:
        if ic["record_sha256"] != E4_RECORD_SHA256 or ic["input_content_fingerprint"] != E4_FINGERPRINT:
            problems.append("input_check_not_the_accepted_e4")
        if ic["pins_sha256"] != a.approved:
            problems.append("pins_not_the_approved_digest")
        if not _seconds(ic["recompute_seconds"], a.limit_seconds):
            problems.append("recompute_seconds")
    git = x["git"]
    if not isinstance(git, dict) or git.get("head") != a.head or git.get("dirty") is not False:
        problems.append("git_state")
    if not _seconds(x["startup_seconds"], a.limit_seconds):
        problems.append("startup_seconds")
    if x["epoch"] != 1 or type(x["epoch"]) is not int or not _hex(x["manifest_sha256"]) \
            or not _hex(x["checkpoint_sha256"]) or not (type(x["files_listed"]) is int and x["files_listed"] >= 2) \
            or x["new_best"] not in (True, False):
        problems.append("epoch_record")
    sec = x["seconds"]
    if not isinstance(sec, dict) or set(sec) != set(SECONDS) or not all(_seconds(sec[k], a.limit_seconds) for k in SECONDS):
        problems.append("seconds")
    elif sec["epoch_total"] + 1e-6 < sec["train"] + sec["validation"] + sec["save"]:
        problems.append("seconds_parts_exceed_the_total")
    res = x["resources"]
    if not isinstance(res, dict) or set(res) != set(RESOURCES) or not all(_count(res[k]) for k in RESOURCES):
        problems.append("resources_not_all_recorded")
    if x["resource_stops"] != []:
        problems.append("resource_stops")
    for key in ("disk_need_remaining_bytes", "checkpoint_bytes", "evaluation_bytes", "run_dir_bytes"):
        if not _count(x[key]):
            problems.append(f"size:{key}")
    if _count(x["checkpoint_bytes"]) and (x["checkpoint_bytes"] == 0 or not _count(x["run_dir_bytes"])
                                          or x["run_dir_bytes"] < x["checkpoint_bytes"] + x["evaluation_bytes"]):
        problems.append("sizes_inconsistent")
    out = {"check": where, "status": x["status"], "seconds": sec, "startup_seconds": x["startup_seconds"],
           "recompute_seconds": ic.get("recompute_seconds") if isinstance(ic, dict) else None,
           "sizes": {k: x[k] for k in ("checkpoint_bytes", "evaluation_bytes", "run_dir_bytes",
                                       "disk_need_remaining_bytes")}}
    return {**out, "problems": problems}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("acmp_accepted").add_argument("--summary", required=True)
    sub.add_parser("e4_accepted").add_argument("--summary", required=True)
    sub.add_parser("e4_record").add_argument("--output", required=True)
    r = sub.add_parser("resources")
    r.add_argument("--record", required=True)
    r.add_argument("--disk-min", required=True, type=int)
    r.add_argument("--ram-min-percent", required=True, type=int)
    q = sub.add_parser("phase1_run")
    for name in ("--extract", "--preset", "--approved", "--head"):
        q.add_argument(name, required=True)
    q.add_argument("--limit-seconds", required=True, type=int)
    a = p.parse_args()
    run = {"acmp_accepted": cmd_acmp_accepted, "e4_accepted": cmd_e4_accepted, "e4_record": cmd_e4_record,
           "resources": cmd_resources, "phase1_run": cmd_phase1_run}
    try:
        out = run[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration, SyntaxError) as exc:
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
