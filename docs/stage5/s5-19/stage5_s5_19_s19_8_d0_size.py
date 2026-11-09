"""S5-19 S19-8 D0 (report 257.2 (1), 258.2): the number and the total size of the E4 inputs, for the E4 walltime.

Standard library only. Reads the two fixed lists E4 uses (train_core 144, validation 18; not the sanity list, nothing of
internal_test) and, for each listed file, `os.stat` only: it exists and is a regular file, and its size. No input file is
opened, hashed or interpreted; nothing is searched for. The lists are read by the rule of stage5.utils.h5_io.read_path_list
(blank and `#` lines skipped, a relative entry taken from the list's directory), restated here so that nothing but the
standard library is imported.

Output, one JSON line on stdout and nothing else:
    passed   {"check": "d0_size", "status": "pass", "files": 162, "total_bytes": B, "walltime_minutes": W,
              "outer_limit_minutes": W + 10, "walltime_over_1440": false}
    stopped  {"check": "d0_size", "status": "stopped", "failure_code": <fixed code>}
No path, identity, file name, exception text or partial sum is printed, whatever happens.

W follows report 258.4:  W = max(120, ceil(((2 * B / (50 * 1024 * 1024) + 30 * 60) * 1.5) / 60)).
It is the estimate to submit, not an approval; a W over 1440 is reported as such (walltime_over_1440) and not rounded.

    Exit 0 = passed, 4 = stopped with a fixed code.

    cd /mnt/data/3d_projects/models/Stage5
    timeout 300 /home/kodaira/anaconda3/envs/dualtrack311/bin/python -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_d0_size.py
"""
from __future__ import annotations

import json
import math
import os
import stat
import sys
from pathlib import Path

SPLIT_DIR = Path("/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime")   # as check_stage5_s5_19_inputs.Config
TRAIN_LIST = SPLIT_DIR / "train_core_144.txt"
VAL_LIST = SPLIT_DIR / "validation_18.txt"
TRAIN_COUNT, VAL_COUNT = 144, 18
RATE_BYTES_PER_SECOND = 50 * 1024 * 1024
RULES_SECONDS = 30 * 60
FACTOR = 1.5
FLOOR_MINUTES, CEILING_MINUTES, OUTER_EXTRA_MINUTES = 120, 1440, 10


class Stop(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def read_list(path: Path) -> list[Path]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except (OSError, UnicodeDecodeError):
        raise Stop("list_unreadable") from None
    items = []
    for line in lines:
        token = line.strip()
        if not token or token.startswith("#"):
            continue
        item = Path(token)
        items.append(item if item.is_absolute() else path.parent / item)
    return items


def walltime_minutes(total_bytes: int) -> int:
    seconds = (2 * total_bytes / RATE_BYTES_PER_SECOND + RULES_SECONDS) * FACTOR
    return max(FLOOR_MINUTES, math.ceil(seconds / 60))


def measure(train_list: Path = TRAIN_LIST, val_list: Path = VAL_LIST) -> dict:
    train, val = read_list(train_list), read_list(val_list)
    if len(train) != TRAIN_COUNT or len(val) != VAL_COUNT:
        raise Stop("count_mismatch")
    paths = [*train, *val]
    if len({str(p) for p in paths}) != len(paths) or len({os.path.realpath(p) for p in paths}) != len(paths):
        raise Stop("duplicate_inputs")
    total = 0
    for path in paths:
        try:
            info = os.stat(path)
        except FileNotFoundError:
            raise Stop("input_missing") from None
        except PermissionError:
            raise Stop("input_not_permitted") from None
        except OSError:
            raise Stop("input_stat_failed") from None
        if not stat.S_ISREG(info.st_mode):
            raise Stop("input_not_regular_file")
        total += info.st_size
    w = walltime_minutes(total)
    return {"check": "d0_size", "status": "pass", "files": len(paths), "total_bytes": total, "walltime_minutes": w,
            "outer_limit_minutes": w + OUTER_EXTRA_MINUTES, "walltime_over_1440": w > CEILING_MINUTES}


def main() -> int:
    try:
        result, rc = measure(), 0
    except Stop as stop:
        result, rc = {"check": "d0_size", "status": "stopped", "failure_code": stop.code}, 4
    except BaseException:  # noqa: BLE001 - no path or exception text may reach the output
        result, rc = {"check": "d0_size", "status": "stopped", "failure_code": "d0_failed"}, 4
    print(json.dumps(result, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
