"""S5-19 S19-8: the SHA-256 of the final input_check record of one E4 run (report 257.2 (3), 258.3-5). Standard library.

The record (`input_check_record_DO_NOT_SHARE.json`, the INPUT_CHECK_RECORD of S19-9) lies in the private area, at the
fixed place of the E4 launcher: /mnt/data/3d_projects/stage5_private_work/s5_19_v3/<run id>/e4/. This script hashes that
one file (read as bytes, never parsed or printed) and compares the digest with `record_sha256` of the shared summary of
the same run. Only the run named by --run is looked at, and only a run whose shared summary says it passed: a stopped
run, a run with a failure record, or one whose summary reports a temporary record left (`record_retract_failed` and the
like) is refused before the private file is opened, since no record of such a run may be used.

Output, one JSON line on stdout and nothing else:
    {"check": "e4_record", "run": R, "record_sha256": <64 hex>, "matches_summary": true, "status": "pass"}
    {"check": "e4_record", "run": R, "status": "stopped", "failure_code": <fixed code>}
No path and no exception text is printed (`sha256sum` would print the path).

    Exit 0 = the record exists and its digest equals the summary's; 4 = stopped with a fixed code.

    cd /mnt/data/3d_projects/models/Stage5
    /home/kodaira/anaconda3/envs/dualtrack311/bin/python -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_e4_record.py --run <run id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

PRIVATE_ROOT = Path("/mnt/data/3d_projects/stage5_private_work/s5_19_v3")   # check_stage5_s5_19_inputs.PRIVATE_ROOT
SHARED_ROOT = Path("../.tmp/s5_19_verify/input_check")                     # from Stage5/, as the launcher's SHARED_ROOT
RECORD_NAME = "input_check_record_DO_NOT_SHARE.json"
RUN_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Stop(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def record_digest(run: str, *, private_root: Path = PRIVATE_ROOT, shared_root: Path = SHARED_ROOT) -> str:
    if not RUN_ID.match(run):
        raise Stop("run_id_malformed")
    shared = shared_root / run
    if not shared.is_dir():
        raise Stop("shared_run_missing")
    if (shared / "failure.json").exists():
        raise Stop("run_stopped")
    try:
        summary = json.loads((shared / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Stop("summary_unreadable") from None
    result = summary.get("result") if isinstance(summary, dict) else None
    if summary.get("run_id") != run or summary.get("status") != "pass" or summary.get("failure_code") is not None \
            or not isinstance(result, dict):
        raise Stop("run_not_passed")
    if summary.get("final_record_temporary_left") is not False:
        raise Stop("record_not_usable")
    want = result.get("record_sha256")
    if not isinstance(want, str) or not HEX64.match(want):
        raise Stop("summary_record_hash_malformed")
    record = private_root / run / "e4" / RECORD_NAME
    digest = hashlib.sha256()
    try:
        with record.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except FileNotFoundError:
        raise Stop("record_missing") from None
    except OSError:
        raise Stop("record_unreadable") from None
    if digest.hexdigest() != want:
        raise Stop("record_differs_from_summary")
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run", default="")
    try:
        run = parser.parse_known_args(argv)[0].run
    except SystemExit:
        run = ""
    shown = run if RUN_ID.match(run) else None
    try:
        out, rc = {"check": "e4_record", "run": shown, "record_sha256": record_digest(run), "matches_summary": True,
                   "status": "pass"}, 0
    except Stop as stop:
        out, rc = {"check": "e4_record", "run": shown, "status": "stopped", "failure_code": stop.code}, 4
    except BaseException:  # noqa: BLE001 - no path or exception text may reach the output
        out, rc = {"check": "e4_record", "run": shown, "status": "stopped", "failure_code": "e4_record_failed"}, 4
    print(json.dumps(out, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
