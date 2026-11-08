#!/usr/bin/env python3
"""S5-19 S19-6 (formal CPU synthetic verification): checks between the stages (report 218/219).

Standard library only. Run from Stage5/ by stage5_s5_19_s19_6_run.sh; it never imports Stage5 code and
never changes a file. Each subcommand prints one JSON line and exits 0 (ok) or 1 (not ok).

  candidates --output F            the full `sha256sum -c` output: exactly the 98 listed paths, each ": OK"   (R1)
  env --record F --baseline LOG    the environment section equals the J-1 record of report 217.2           (R3)
  stage --name N --log F --root D --before F [--stdout F]
                                   the run of this stage only: one new run directory, the one the launcher
                                   printed; counts, collection, required pass, printed hashes, sources      (R2)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CANDIDATES = Path("../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256")
CANDIDATE_COUNT = 98
CATALOG_SHA256 = "cf1da5ceed57af950bd3f1d60f6335449a02a07e511a1aafbd22d988af9d0b1a"
BASELINE_LOG_SHA256 = "31f33079788e8c46150b933b405760d271d3b27b206eb294e94ad544cd5b413e"  # .tmp/log_261108_s216_j1.log
ENV_FIRST, ENV_END = "== PointNeXt", "== done"
SELFTEST_CASES = 129  # comparator self-check, as recorded in the development runs
REGRESSION_TESTS = ("check_dummy_shell_syntax", "check_dummy_geometry_core", "check_dummy_geometry_cli_guard",
                    "check_dummy_geometry_supplement", "check_dummy_s5_18_geometry_producer",
                    "check_dummy_s5_18_shared_schema", "check_dummy_s5_18_compare", "check_dummy_s5_18_val_agreement",
                    "check_dummy_s5_18_evaluator_provenance", "check_dummy_s5_18_val_aggregation")
# stage -> (summary stage, expected cases, number of recorded sources, run root, line printing the run)
SUMMARY_STAGES = {"acmp": ("ACMP", 67, 75, "acmp_runs", "[acmp] run directory: "),
                  "v1": ("V1", 229, 74, "v1_runs", "[v1] run directory: ")}
SELF_4E4 = {"input_check": ("s5_19_input_check_selftest", 261), "v3_selftest": ("s5_19_v3_selftest", 127)}
SOURCES_4E4 = 93
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in CANDIDATES.read_text().splitlines():
        digest, _, name = line.partition("  ")
        if not HEX64.match(digest) or not name or name in out:
            raise SystemExit(f"candidate list malformed: {line!r}")
        out[name] = digest
    if len(out) != CANDIDATE_COUNT:
        raise SystemExit(f"candidate list has {len(out)} entries, not {CANDIDATE_COUNT}")
    return out


def jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def json_lines_of(text: str) -> list:
    out = []
    for line in text.splitlines():
        if line.startswith("{"):
            out.append(json.loads(line))
    return out


def sources_match(recorded: dict, want_count: int, cand: dict[str, str], where: str) -> list[str]:
    problems = []
    if not isinstance(recorded, dict):
        return [f"{where}:sources_not_a_mapping"]
    if len(recorded) != want_count:
        problems.append(f"{where}:sources_{len(recorded)}_not_{want_count}")
    for name, digest in recorded.items():
        if name not in cand:
            problems.append(f"{where}:source_not_a_candidate:{name}")
        elif digest != cand[name]:
            problems.append(f"{where}:source_hash_differs:{name}")
    return problems


def printed_hashes(log_text: str) -> dict[str, str]:
    out = {}
    for line in log_text.splitlines():
        parts = line.split("  ", 1)
        if len(parts) == 2 and HEX64.match(parts[0]):
            out[parts[1]] = parts[0]
    return out


def check_printed(log_text: str, files: list[Path]) -> list[str]:
    printed = printed_hashes(log_text)
    problems = []
    for f in files:
        key = next((k for k in printed if Path(k) == f), None)
        if key is None:
            problems.append(f"hash_not_printed:{f}")
        elif printed[key] != sha256(f):
            problems.append(f"printed_hash_differs:{f}")
    return problems


def one_line(log_text: str, prefix: str) -> tuple[str | None, list[str]]:
    hits = [line[len(prefix):].strip() for line in log_text.splitlines() if line.startswith(prefix)]
    if len(hits) != 1:
        return None, [f"printed_run_lines_{len(hits)}_not_1"]
    return hits[0], []


def new_run(root: Path, before: Path, printed: str | None) -> tuple[Path | None, list[str]]:
    """This run = the only directory under root that was not there before, and the one the launcher printed."""
    old = {line.strip() for line in before.read_text().splitlines() if line.strip()}
    now = {p.name for p in root.iterdir() if p.is_dir()} if root.is_dir() else set()
    new = sorted(now - old)
    problems = [] if len(new) == 1 else [f"new_run_directories_{len(new)}_not_1"]
    if not new:
        return None, problems
    run = root / new[0]
    if printed is not None and Path(printed).resolve() != run.resolve():
        problems.append("printed_run_is_not_the_new_one")
    if old - now:
        problems.append("an_earlier_run_directory_disappeared")
    return run, problems


def selftest_problems(lines: list, where: str) -> list[str]:
    if not lines:
        return [f"{where}:empty"]
    last, cases = lines[-1], lines[:-1]
    problems = []
    if last.get("summary") != "s5_19_selftest" or last.get("status") != "pass":
        problems.append(f"{where}:summary_not_pass")
    if last.get("cases") != SELFTEST_CASES or len(cases) != SELFTEST_CASES:
        problems.append(f"{where}:cases_not_{SELFTEST_CASES}")
    if last.get("failed") or last.get("missing") or last.get("unknown"):
        problems.append(f"{where}:failed_missing_or_unknown")
    if any(c.get("status") != "pass" for c in cases):
        problems.append(f"{where}:a_case_not_pass")
    return problems


def stage_summary(name: str, log_text: str, root: Path, before: Path, cand: dict[str, str]) -> dict:
    stage, n_cases, n_sources, _, prefix = SUMMARY_STAGES[name]
    printed, problems = one_line(log_text, prefix)
    run, more = new_run(root, before, printed)
    problems += more
    if run is None:
        return {"problems": problems}
    files = [run / "selftest.jsonl", run / "results.jsonl", run / "invocations.jsonl", run / "summary.json"]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        return {"run": str(run), "problems": problems + [f"file_missing:{m}" for m in missing]}
    problems += check_printed(log_text, files)
    s = json.loads(files[3].read_text())
    want = {"schema": "s5_19_verify_summary_v1", "stage": stage, "run_id": run.name, "catalog_sha256": CATALOG_SHA256,
            "expected_cases": n_cases, "received_cases": n_cases, "collection_complete": True,
            "all_required_pass": True, "missing": [], "duplicated": [], "unknown": [], "invalid_lines": [],
            "not_passed": {}, "record_only": [], "problems": []}
    problems += [f"summary:{k}" for k, v in want.items() if s.get(k) != v]
    counts = s.get("status_counts", {})
    if counts.get("pass") != n_cases or sum(v for v in counts.values() if isinstance(v, int)) != n_cases:
        problems.append("summary:status_counts")
    problems += selftest_problems(jsonl(files[0]), "selftest")
    rows = jsonl(files[1])
    if len(rows) != n_cases or len({r.get("id") for r in rows}) != n_cases:
        problems.append("results:rows_not_unique_cases")
    first = rows[0].get("source_sha256") if rows else None
    for r in rows:
        if r.get("run_id") != run.name or r.get("catalog_sha256") != CATALOG_SHA256 or r.get("status") != "pass":
            problems.append(f"results:{r.get('id')}:run_catalog_or_status")
        if r.get("source_sha256") != first:
            problems.append(f"results:{r.get('id')}:sources_differ_between_rows")
    problems += sources_match(first, n_sources, cand, "results")
    return {"run": str(run), "cases": len(rows), "sources": len(first or {}), "problems": problems}


def stage_4e4(log_text: str, root: Path, before: Path, cand: dict[str, str]) -> dict:
    printed, problems = one_line(log_text, "[4e4] run directory: ")
    run, more = new_run(root, before, printed)
    problems += more
    if run is None:
        return {"problems": problems}
    names = ["sources.txt"] + [f"{k}{ext}" for k in SELF_4E4 for ext in (".jsonl", ".stderr.txt")]
    files = [run / n for n in names]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        return {"run": str(run), "problems": problems + [f"file_missing:{m}" for m in missing]}
    problems += check_printed(log_text, files)
    recorded = {}
    for line in files[0].read_text().splitlines():
        digest, _, path = line.partition("  ")
        if path in recorded:
            problems.append(f"sources:duplicate:{path}")
        recorded[path] = digest
    problems += sources_match(recorded, SOURCES_4E4, cand, "sources")
    cases = {}
    for label, (summary_name, n) in SELF_4E4.items():
        lines = jsonl(run / f"{label}.jsonl")
        last, body = (lines[-1], lines[:-1]) if lines else ({}, [])
        if last.get("summary") != summary_name or last.get("status") != "pass" or last.get("failed") != []:
            problems.append(f"{label}:summary_not_pass")
        if last.get("cases") != n or len(body) != n or len({c.get("case") for c in body}) != n:
            problems.append(f"{label}:cases_not_{n}")
        if any(c.get("status") != "pass" for c in body):
            problems.append(f"{label}:a_case_not_pass")
        if f"[4e4] {label}: exit=0" not in log_text.splitlines():
            problems.append(f"{label}:exit_not_0")
        cases[label] = len(body)
    return {"run": str(run), "cases": cases, "sources": len(recorded), "problems": problems}


def stage_regression(log_text: str, root: Path, before: Path) -> dict:
    printed, problems = one_line(log_text, "[regression] record: ")
    run, more = new_run(root, before, None)
    problems += more
    if run is None:
        return {"problems": problems}
    record = run / "regression.jsonl"
    if printed is None or Path(printed).resolve() != record.resolve():
        problems.append("printed_record_is_not_the_new_one")
    if not record.is_file():
        return {"run": str(run), "problems": problems + ["file_missing:regression.jsonl"]}
    problems += check_printed(log_text, [record])
    lines = jsonl(record)
    tests, last = lines[:-1], (lines[-1] if lines else {})
    if tuple(t.get("test") for t in tests) != REGRESSION_TESTS:
        problems.append("tests_differ_from_the_list")
    problems += [f"exit_not_0:{t.get('test')}" for t in tests if t.get("exit_code") != 0]
    if last != {"summary": "s5_19_regression", "tests": len(REGRESSION_TESTS), "failed": 0}:
        problems.append("summary_line")
    return {"run": str(run), "tests": len(tests), "problems": problems}


def cmd_candidates(a) -> dict:
    cand = candidates()
    lines = Path(a.output).read_text().splitlines()
    seen = []
    problems = []
    for line in lines:
        name, sep, status = line.rpartition(": ")
        if not sep or status != "OK":
            problems.append(f"not_ok:{line}")
        seen.append(name)
    if sorted(seen) != sorted(cand) or len(seen) != len(set(seen)):
        problems.append("paths_differ_from_the_candidate_list")
    return {"check": "candidates", "lines": len(lines), "ok": sum(1 for l in lines if l.endswith(": OK")),
            "problems": problems}


def env_section(text: str) -> list[str] | None:
    lines = text.splitlines()
    if lines.count(ENV_FIRST) != 1 or lines.count(ENV_END) != 1:
        return None
    i, j = lines.index(ENV_FIRST), lines.index(ENV_END)
    return lines[i:j] if i < j else None


def cmd_env(a) -> dict:
    base = Path(a.baseline)
    problems = []
    if sha256(base) != BASELINE_LOG_SHA256:
        problems.append("baseline_log_hash_differs")
    want, got = env_section(base.read_text()), env_section(Path(a.record).read_text())
    if want is None or got is None:
        problems.append("section_not_found")
    elif got != want:
        problems.append("environment_differs_from_baseline")
        problems += [f"line:{w!r}->{g!r}" for w, g in zip(want, got) if w != g][:20]
        if len(want) != len(got):
            problems.append(f"line_count:{len(want)}->{len(got)}")
    return {"check": "env", "lines": len(got or []), "problems": problems}


def cmd_stage(a) -> dict:
    log_text = Path(a.log).read_text()
    root, before = Path(a.root), Path(a.before) if a.before else None
    if a.name == "selftest":
        out = {"problems": selftest_problems(json_lines_of(Path(a.stdout).read_text()), "selftest")}
    elif a.name in SUMMARY_STAGES:
        out = stage_summary(a.name, log_text, root, before, candidates())
    elif a.name == "4e4":
        out = stage_4e4(log_text, root, before, candidates())
    else:
        out = stage_regression(log_text, root, before)
    return {"check": f"stage:{a.name}", **out}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--output", required=True)
    e = sub.add_parser("env")
    e.add_argument("--record", required=True)
    e.add_argument("--baseline", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--name", required=True, choices=["selftest", "acmp", "4e4", "v1", "regression"])
    s.add_argument("--log", required=True)
    s.add_argument("--root", default="")
    s.add_argument("--before", default="")
    s.add_argument("--stdout", default="")
    a = p.parse_args()
    try:
        out = {"candidates": cmd_candidates, "env": cmd_env, "stage": cmd_stage}[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:  # unreadable or malformed = not ok
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}:{exc}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
