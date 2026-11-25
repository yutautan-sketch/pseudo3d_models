#!/usr/bin/env python3
"""S5-19 R_B gates (memo plan v8 2.5, 3.3, 3.4 conditions 4-5; reports 324, 335). Standard library only. Run from
Stage5/. Never imports Stage5 code, never touches the GPU, never changes a file, never opens the private area. Each
subcommand prints one JSON line and exits 0 (ok) or 1 (not ok); writing a result here is not the acceptance.

R_B is the Stage5 content of RB_REVISION (the approved pins included: no pins exception, report 324.3-4).

  rb_candidates                 the R_B candidate list (its fixed SHA-256, RB_CANDIDATE_COUNT paths, each once) and
                                every listed file equal to its listed hash now; the pins file is the approved digest
  rb_tree --diff F --status F --revision R
                                R is RB_REVISION (the launcher made F against it, report 339 MB-P3-1);
                                `git diff --relative --name-only RB_REVISION HEAD -- .` (F) is empty and
                                `git status --porcelain --untracked-files=all` (F) is empty: no committed, staged,
                                unstaged or untracked difference
  rb_acmp_accepted --summary F  the A-CMP run at R_B: its fixed summary hash and run id (written here after the run;
                                none yet -> not ok), 67 cases of the 12 IDs, each once, all passed, under the catalog;
                                one source record per row, its SET equal to the A-CMP source set expected at R_B (the
                                accepted 75b794d run's set plus the new stage5/s519 package files) and every hash equal
                                to the R_B list; the self-check. The A-CMP set and the whole candidate list are
                                different sets (report 324.3-5): the whole list is the rb_candidates gate
"""
from __future__ import annotations

import argparse
import hashlib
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


RB_REVISION = "18200c6"   # report 346: the commit whose Stage5 content is R_B (before: c5333b9, report 337)
RB_LIST = Path("../docs/stage5/s5-19/stage5_s5_19_rb_source_candidate.sha256")
RB_LIST_SHA256 = "d91264ba5a829e8ef22ada10671aaf1bbf65ef33b43ac7b4d71f4f29411084c4"   # report 349 (before: bf8c1e2a…ccf5, ac7fdc45…e0fe1)
RB_CANDIDATE_COUNT = 104                     # the V0 list's 98 paths + 6 new Stage5 files
PINS = "checks/real_h5/s5_19_real_pins.json"
APPROVED_PINS_SHA256 = "7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690"   # report 242.5
NEW_PACKAGE_FILES = ("stage5/s519/geometry_memo.py",)   # new files of the glob stage5/s519/*.py (A-CMP / V1 set)
OLD_ACMP_RESULTS = Path("../.tmp/s5_19_verify/acmp_runs/20261108T153030Z/results.jsonl")
OLD_ACMP_SUMMARY = Path("../.tmp/s5_19_verify/acmp_runs/20261108T153030Z/summary.json")
OLD_ACMP_SUMMARY_SHA256 = "9eb1659f06f71f37a9c9b20fa045f783033835a7718a9f053653f08db0956dfd"   # report 274.2
RB_ACMP_RUN_ID: str | None = "20261124T050828Z"   # the A-CMP run at R_B (report 338); written before its acceptance
RB_ACMP_SUMMARY_SHA256: str | None = "cea5db8d895a6b9cdc3ed917a8d52820b66f62ef1c6beaa5977e9f7e55c5a0e3"
ACMP_CASES, ACMP_IDS = 67, tuple(f"A-CMP-{i}" for i in range(1, 13))
HEX64 = re.compile(r"[0-9a-f]{64}")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_list(path: Path) -> tuple[dict[str, str], list[str]]:
    out: dict[str, str] = {}
    problems: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("  ", 1)
        if len(parts) != 2 or not HEX64.fullmatch(parts[0]):
            problems.append("list_line_malformed")
            continue
        if parts[1] in out:
            problems.append(f"list_duplicate:{parts[1]}")
        out[parts[1]] = parts[0]
    return out, problems


def check_candidates(list_path: Path = RB_LIST, *, list_sha256: str = RB_LIST_SHA256, count: int = RB_CANDIDATE_COUNT,
                     root: Path = Path("."), approved: str = APPROVED_PINS_SHA256) -> dict:
    problems: list[str] = []
    if sha256(list_path) != list_sha256:
        problems.append("list_hash_differs")
    cand, list_problems = read_list(list_path)
    problems += list_problems
    if len(cand) != count:
        problems.append(f"list_{len(cand)}_not_{count}")
    if cand.get(PINS) != approved:
        problems.append("pins_not_the_approved_digest_in_the_list")
    same = 0
    for name, digest in cand.items():
        path = Path(root) / name
        now = sha256(path) if path.is_file() else "missing"
        if now != digest:
            problems.append(f"hash_differs:{name}")
        else:
            same += 1
    return {"check": "rb_candidates", "listed": len(cand), "unchanged": same, "problems": problems}


def check_tree(diff_record: Path, status_record: Path, revision: str = RB_REVISION) -> dict:
    diff = [x for x in Path(diff_record).read_text().splitlines() if x.strip()]
    status = [x for x in Path(status_record).read_text().splitlines() if x.strip()]
    problems = [] if revision == RB_REVISION else ["diff_not_against_rb_revision"]
    problems += [f"differs_from_rb:{len(diff)}"] if diff else []
    problems += [f"not_clean:{len(status)}"] if status else []
    return {"check": "rb_tree", "diff_paths": len(diff), "status_lines": len(status), "problems": problems}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def expected_acmp_sources(old_results: Path = OLD_ACMP_RESULTS, old_summary: Path = OLD_ACMP_SUMMARY,
                          old_summary_sha256: str = OLD_ACMP_SUMMARY_SHA256) -> tuple[set[str], list[str]]:
    """The A-CMP source set at R_B: the accepted run's recorded set plus the new package files (its harness collects
    stage5/s519/*.py by glob). Only names are taken from the old run, after its summary is found to be the accepted one."""
    problems = []
    if sha256(old_summary) != old_summary_sha256:
        return set(), ["old_acmp_summary_differs"]
    rows = jsonl(old_results)
    first = rows[0].get("source_sha256") if rows else None
    if not isinstance(first, dict) or len(first) != 75:
        problems.append("old_acmp_sources_not_75")
    return set(first or {}) | set(NEW_PACKAGE_FILES), problems


def check_acmp(summary_path: Path, *, run_id: str | None = RB_ACMP_RUN_ID,
               summary_sha256: str | None = RB_ACMP_SUMMARY_SHA256, list_path: Path = RB_LIST,
               expected: tuple[set[str], list[str]] | None = None, catalog_cases: set[str] | None = None) -> dict:
    if run_id is None or summary_sha256 is None:
        return {"check": "rb_acmp_accepted", "problems": ["rb_acmp_not_recorded_yet"]}
    path = Path(summary_path)
    problems = []
    if sha256(path) != summary_sha256:
        problems.append("summary_hash_differs")
    if path.parent.name != run_id:
        problems.append("summary_not_in_the_rb_run")
    s = json.loads(path.read_text(encoding="utf-8"))
    for key, want in {"stage": "ACMP", "run_id": run_id, "expected_cases": ACMP_CASES, "received_cases": ACMP_CASES,
                      "collection_complete": True, "all_required_pass": True, "missing": [], "duplicated": [],
                      "unknown": [], "invalid_lines": [], "not_passed": {}}.items():
        if s.get(key) != want:
            problems.append(f"summary:{key}")
    rows = jsonl(path.parent / "results.jsonl")
    ids = [r.get("id") for r in rows]
    if catalog_cases is not None:
        problems += [f"results:missing:{c}" for c in sorted(catalog_cases - set(ids))]
        problems += [f"results:unknown:{c}" for c in sorted(set(map(str, ids)) - catalog_cases)]
    problems += [f"results:duplicate:{c}" for c in sorted({str(i) for i in ids if ids.count(i) > 1})]
    if len(rows) != ACMP_CASES:
        problems.append(f"results:{len(rows)}_rows_not_{ACMP_CASES}")
    if sorted({str(r.get("verification_id")) for r in rows}) != sorted(ACMP_IDS):
        problems.append("results:not_the_12_ids")
    first = rows[0].get("source_sha256") if rows else None
    for r in rows:
        if r.get("status") != "pass" or r.get("run_id") != run_id:
            problems.append(f"results:{r.get('id')}")
        if r.get("source_sha256") != first:
            problems.append(f"results:{r.get('id')}:sources_differ_between_rows")
    want_set, set_problems = expected if expected is not None else expected_acmp_sources()
    problems += set_problems
    cand, _ = read_list(list_path)
    recorded = first if isinstance(first, dict) else {}
    problems += [f"source_missing:{n}" for n in sorted(want_set - set(recorded))]
    problems += [f"source_extra:{n}" for n in sorted(set(recorded) - want_set)]
    problems += [f"source_hash_differs:{n}" for n, d in sorted(recorded.items()) if cand.get(n) != d]
    return {"check": "rb_acmp_accepted", "run": run_id, "cases": len(rows), "sources": len(recorded),
            "problems": problems}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rb_candidates")
    t = sub.add_parser("rb_tree")
    t.add_argument("--diff", required=True)
    t.add_argument("--status", required=True)
    t.add_argument("--revision", required=True)
    sub.add_parser("rb_acmp_accepted").add_argument("--summary", required=True)
    a = p.parse_args()
    try:
        if a.cmd == "rb_candidates":
            out = check_candidates()
        elif a.cmd == "rb_tree":
            out = check_tree(Path(a.diff), Path(a.status), a.revision)
        else:
            s9 = _load("s19_9_check", "stage5_s5_19_s19_9_check.py")
            cases, catalog_problems = s9.acmp_expected_cases()
            out = check_acmp(Path(a.summary), catalog_cases=cases)
            out["problems"] = catalog_problems + out["problems"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
