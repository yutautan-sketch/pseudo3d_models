"""Synthetic checks of stage5_s5_19_s19_8_d0_size.py (report 258.2). Standard library only; everything lives in a temporary
directory (synthetic lists and files of known sizes, never opened by the script). No real data, no Stage5 code.

    python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_d0_size_test.py; echo "exit=$?"
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("d0", HERE / "stage5_s5_19_s19_8_d0_size.py")
d0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d0)

PASSED, FAILED = 0, 0


def case(name: str, ok: bool) -> None:
    global PASSED, FAILED
    print(("pass " if ok else "FAIL ") + name)
    PASSED, FAILED = PASSED + ok, FAILED + (not ok)


def build(root: Path, train: int = 144, val: int = 18, size: int = 3) -> tuple[Path, Path]:
    data = root / "data"
    data.mkdir()
    lists = root / "lists"
    lists.mkdir()
    names = []
    for i in range(train + val):
        f = data / f"video_{i:03d}.h5"
        f.write_bytes(b"x" * size)
        names.append(str(f))
    (lists / "train.txt").write_text("# comment\n\n" + "\n".join(names[:train]) + "\n")
    (lists / "val.txt").write_text("\n".join(names[train:]) + "\n")
    return lists / "train.txt", lists / "val.txt"


def stopped(code: str, train: Path, val: Path) -> bool:
    try:
        d0.measure(train, val)
    except d0.Stop as stop:
        return stop.code == code
    return False


def run_main(train: Path, val: Path) -> tuple[int, str]:
    old = d0.measure.__defaults__   # main() calls measure() with its defaults, the fixed lists: rebind them for this call
    out = io.StringIO()
    try:
        d0.measure.__defaults__ = (train, val)
        with contextlib.redirect_stdout(out):
            rc = d0.main()
    finally:
        d0.measure.__defaults__ = old
    return rc, out.getvalue()


with tempfile.TemporaryDirectory() as tmp:
    for label in ("ok", "count", "dup", "missing", "dir", "relative", "unreadable", "leak"):
        (Path(tmp) / label).mkdir()
    t = Path(tmp)

    # passes: 162 files, comments and blank lines skipped, total = 162 * 3
    train, val = build(t / "ok")
    r = d0.measure(train, val)
    case("ok:counts_and_total", r["files"] == 162 and r["total_bytes"] == 162 * 3 and r["status"] == "pass")
    case("ok:walltime_floor_120", r["walltime_minutes"] == 120 and r["outer_limit_minutes"] == 130
         and r["walltime_over_1440"] is False)

    # counts
    train, val = build(t / "count", train=143, val=19)
    case("count:143_and_19_refused", stopped("count_mismatch", train, val))
    lines = train.read_text().splitlines()
    train2 = train.with_name("train_145.txt")
    train2.write_text("\n".join([*lines, str(Path(tmp) / "count" / "data" / "video_000.h5")]) + "\n")
    case("count:sanity_style_extra_line_refused", stopped("count_mismatch", train2, val))

    # duplicates: the same path twice, and the same file through a symbolic link
    train, val = build(t / "dup")
    lines = [x for x in train.read_text().splitlines() if x and not x.startswith("#")]
    v = val.read_text().splitlines()
    val.write_text("\n".join([lines[0], *v[1:]]) + "\n")
    case("dup:same_path_refused", stopped("duplicate_inputs", train, val))
    link = Path(tmp) / "dup" / "link.h5"
    os.symlink(lines[0], link)
    val.write_text("\n".join([str(link), *v[1:]]) + "\n")
    case("dup:same_file_by_link_refused", stopped("duplicate_inputs", train, val))

    # a missing file; a directory in place of a file
    train, val = build(t / "missing")
    Path(val.read_text().splitlines()[0]).unlink()
    case("missing:refused", stopped("input_missing", train, val))
    train, val = build(t / "dir")
    first = Path(val.read_text().splitlines()[0])
    first.unlink()
    first.mkdir()
    case("dir:not_regular_refused", stopped("input_not_regular_file", train, val))

    # a relative entry is taken from the list's directory (read_path_list)
    train, val = build(t / "relative")
    v = val.read_text().splitlines()
    val.write_text("\n".join([os.path.relpath(v[0], val.parent), *v[1:]]) + "\n")
    case("relative:from_the_list_directory", d0.measure(train, val)["files"] == 162)

    # an unreadable list
    case("unreadable:list_missing", stopped("list_unreadable", t / "unreadable" / "no.txt", val))

    # the printed line: on success and on a stop, one JSON line without any path or file name
    train, val = build(t / "leak")
    rc, out = run_main(train, val)
    case("leak:pass_one_line_no_path", rc == 0 and out.count("\n") == 1 and "/" not in out and "video_" not in out
         and json.loads(out)["total_bytes"] == 162 * 3)
    Path(val.read_text().splitlines()[0]).unlink()
    rc, out = run_main(train, val)
    case("leak:stop_fixed_code_no_path", rc == 4 and "/" not in out and "video_" not in out
         and json.loads(out) == {"check": "d0_size", "status": "stopped", "failure_code": "input_missing"})

    # the formula (report 258.4), the floor and a value over 1440 (reported, not rounded)
    gib = 1024 ** 3
    case("formula:100_GiB_is_148", d0.walltime_minutes(100 * gib) == 148)   # (4096 s + 1800 s) * 1.5 / 60 = 147.4
    case("formula:floor", d0.walltime_minutes(0) == 120)
    case("formula:over_1440_not_rounded", d0.walltime_minutes(2000 * gib) > 1440)

print(f"d0_size_test: {PASSED} passed, {FAILED} failed")
sys.exit(0 if FAILED == 0 else 1)
