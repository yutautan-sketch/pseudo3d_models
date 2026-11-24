#!/usr/bin/env python3
"""Synthetic checks of stage5_s5_19_rb_check.py (report 324.3 conditions 4-5). Standard library only, temporary
files only; nothing of the repository is changed.  python3 docs/stage5/s5-19/stage5_s5_19_rb_check_test.py"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rb", HERE / "stage5_s5_19_rb_check.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

CASES: list[tuple[str, bool, str]] = []
TMP = Path(tempfile.mkdtemp(prefix="s519_rb_check_test_"))
APPROVED = "7" * 64


def case(name):
    def deco(fn):
        try:
            fn()
            CASES.append((name, True, ""))
        except Exception as error:  # noqa: BLE001
            CASES.append((name, False, f"{type(error).__name__}: {error}"))
        return fn
    return deco


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree(n=3, pins=APPROVED):
    root = TMP / f"tree{len(list(TMP.iterdir()))}"
    (root / "checks" / "real_h5").mkdir(parents=True)
    files = {f"f{i}.py": f"x{i}".encode() for i in range(n)}
    for name, data in files.items():
        (root / name).write_bytes(data)
    (root / rb.PINS).write_bytes(b"pins")
    lines = [f"{sha(d)}  {n}" for n, d in files.items()] + [f"{pins}  {rb.PINS}"]
    listing = root / "list.sha256"
    listing.write_text("\n".join(lines) + "\n")
    return root, listing


def cand(root, listing, **kw):
    args = dict(list_sha256=rb.sha256(listing), count=4, root=root, approved=APPROVED)
    args.update(kw)
    return rb.check_candidates(listing, **args)


# the pins file of the synthetic tree has the bytes b"pins": the approved digest of the check is that file's hash
@case("candidates: a list equal to the files passes (pins = the approved digest)")
def _():
    root, listing = tree(pins=sha(b"pins"))
    assert cand(root, listing, approved=sha(b"pins"))["problems"] == []


for _label, _mutate, _want in (
        ("a file changed", lambda r, l: (r / "f0.py").write_bytes(b"changed"), "hash_differs:f0.py"),
        ("a file missing", lambda r, l: (r / "f1.py").unlink(), "hash_differs:f1.py"),
        ("a duplicated line", lambda r, l: l.write_text(l.read_text() + l.read_text().splitlines()[0] + "\n"), "list_duplicate:f0.py")):
    def _cbad(mutate=_mutate, want=_want):
        root, listing = tree(pins=sha(b"pins"))
        mutate(root, listing)
        got = cand(root, listing, approved=sha(b"pins"))
        assert want in got["problems"], got
    case(f"candidates refuses: {_label}")(_cbad)


@case("candidates refuses: the list's own hash, its count, and pins other than the approved digest")
def _():
    root, listing = tree(pins=sha(b"pins"))
    assert "list_hash_differs" in cand(root, listing, list_sha256="0" * 64, approved=sha(b"pins"))["problems"]
    assert "list_4_not_5" in cand(root, listing, count=5, approved=sha(b"pins"))["problems"]
    got = cand(root, listing, approved="1" * 64)
    assert "pins_not_the_approved_digest_in_the_list" in got["problems"]


@case("tree: empty diff and status pass; any diff path or status line refuses")
def _():
    d, s = TMP / "d.txt", TMP / "s.txt"
    d.write_text(""), s.write_text("")
    assert rb.check_tree(d, s)["problems"] == []
    d.write_text("stage5/s519/model.py\n")
    assert rb.check_tree(d, s)["problems"] == ["differs_from_rb:1"]
    d.write_text(""), s.write_text("?? new.txt\n")
    assert rb.check_tree(d, s)["problems"] == ["not_clean:1"]
    s.write_text("")
    assert rb.check_tree(d, s, "0000000")["problems"] == ["diff_not_against_rb_revision"]


def acmp_run(sources, *, rows=67, run_id="20991231T000000Z", tamper=None):
    run = TMP / f"acmp{len(list(TMP.iterdir()))}" / run_id
    run.mkdir(parents=True)
    ids = [(f"A-CMP-{1 + i % 12}", f"A-CMP-{1 + i % 12}:c{i}") for i in range(rows)]
    lines = [{"id": cid, "verification_id": vid, "status": "pass", "run_id": run_id, "source_sha256": dict(sources)}
             for vid, cid in ids]
    if tamper:
        tamper(lines)
    (run / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    summary = {"stage": "ACMP", "run_id": run_id, "expected_cases": 67, "received_cases": 67, "collection_complete": True,
               "all_required_pass": True, "missing": [], "duplicated": [], "unknown": [], "invalid_lines": [],
               "not_passed": {}}
    (run / "summary.json").write_text(json.dumps(summary))
    return run / "summary.json", {cid for _, cid in ids}


def acmp(summary, cases, sources, listing, **kw):
    args = dict(run_id=summary.parent.name, summary_sha256=rb.sha256(summary), list_path=listing,
                expected=(set(sources), []), catalog_cases=cases)
    args.update(kw)
    return rb.check_acmp(summary, **args)


@case("acmp: not recorded yet is not ok")
def _():
    assert rb.check_acmp(TMP / "x", run_id=None, summary_sha256=None)["problems"] == ["rb_acmp_not_recorded_yet"]


@case("acmp: a complete run with the expected source set and the listed hashes passes")
def _():
    root, listing = tree()
    sources = {"f0.py": sha(b"x0"), "f1.py": sha(b"x1")}
    summary, cases = acmp_run(sources)
    assert acmp(summary, cases, sources, listing)["problems"] == []


for _label, _how, _want in (
        ("a source missing from the expected set", "missing", "source_missing:f2.py"),
        ("an extra source", "extra", "source_extra:f2.py"),
        ("a source hash not the listed one", "hash", "source_hash_differs:f0.py"),
        ("the summary hash", "summary", "summary_hash_differs"),
        ("a row not passed", "row", "results:"),
        ("sources differing between rows", "rows_differ", "sources_differ_between_rows"),
        ("a duplicated case", "dup", "results:duplicate:"),
        ("66 rows", "short", "results:66_rows_not_67")):
    def _abad(how=_how, want=_want):
        root, listing = tree()
        good = {"f0.py": sha(b"x0"), "f1.py": sha(b"x1")}
        recorded = dict(good)
        expected = dict(good)
        tamper = None
        rows = 67
        if how == "missing":
            expected["f2.py"] = sha(b"x2")
        elif how == "extra":
            recorded["f2.py"] = sha(b"x2")
        elif how == "hash":
            recorded["f0.py"] = "0" * 64
        elif how == "row":
            tamper = lambda lines: lines[3].update(status="fail")  # noqa: E731
        elif how == "rows_differ":
            tamper = lambda lines: lines[5].update(source_sha256={"f0.py": "1" * 64})  # noqa: E731
        elif how == "dup":
            tamper = lambda lines: lines[7].update(id=lines[6]["id"])  # noqa: E731
        elif how == "short":
            rows = 66
        summary, cases = acmp_run(recorded, rows=rows, tamper=tamper)
        kw = {"summary_sha256": "0" * 64} if how == "summary" else {}
        got = acmp(summary, cases, expected, listing, **kw)
        assert any(p.startswith(want) or want in p for p in got["problems"]), got
    case(f"acmp refuses: {_label}")(_abad)


shutil.rmtree(TMP)
failed = [c for c in CASES if not c[1]]
for name, ok, why in CASES:
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {why}" if why else ""))
print(f"{len(CASES)} cases, {len(failed)} failed")
sys.exit(1 if failed else 0)
