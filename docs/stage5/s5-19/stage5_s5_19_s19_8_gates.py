#!/usr/bin/env python3
"""S5-19 S19-8 S8-0(a) (report 231.3, 232.2 J8-5, 232.3-1): the V1 and V2 gate functions of the V3 check itself
(check_stage5_s5_19_v3.gate_v1 / gate_v2, unchanged) on the formal V1 run (S19-6) and the formal V2 run (S19-7).

Only those two functions are called; the V3 launcher, its parent and its stages are not started, and the pins are not
read. Their inputs are the saved shared records of the two synthetic runs and the source files of the repository.
The whole call runs under the real-read guard of the entry cases (checks/dummy/s5_19_real_read_guard.py): an open,
a listing, an h5py.File or a process start under a real-data root (stage5_splits, stage5_private_work,
pseudo3d_dataset, stage5_runs, stage5_evaluations, Stage5/work_dirs) is refused before it happens and counted. No
GPU (CUDA_VISIBLE_DEVICES is empty), no change of a file. Native I/O of a library is not limited by the guard.

    cd /mnt/data/3d_projects/models/Stage5
    env -i ... CUDA_VISIBLE_DEVICES= <python> -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_gates.py

Prints one JSON line (statuses, checks, run ids, refusals; never a path) and exits 0 when both gates pass with every
check true for the expected runs and nothing was refused, 1 otherwise.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

STAGE5 = Path("/mnt/data/3d_projects/models/Stage5")
V1_RUN_ID, V2_RUN_ID = "20261108T153247Z", "20261109T015726Z"
V1_SUMMARY = STAGE5.parent / ".tmp" / "s5_19_verify" / "v1_runs" / V1_RUN_ID / "summary.json"
V2_SUMMARY = STAGE5.parent / ".tmp" / "s5_19_verify" / "v2_runs" / V2_RUN_ID / "summary.json"
V1_SHA256 = "016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d"
V2_SHA256 = "295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619"


def main() -> int:
    problems: list[str] = []
    if Path.cwd().resolve() != STAGE5 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print(json.dumps({"check": "s8_0_gates", "ok": False, "problems": ["cwd_or_cuda_visible_devices"]}))
        return 1
    for path, want, name in ((V1_SUMMARY, V1_SHA256, "v1"), (V2_SUMMARY, V2_SHA256, "v2")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            problems.append(f"{name}_summary_hash_differs")
    for extra in (STAGE5, STAGE5 / "checks" / "real_h5", STAGE5 / "checks" / "dummy"):
        sys.path.insert(0, str(extra))
    import s5_19_real_read_guard as rg

    guard = rg.Guard()   # no program is allowed: a process start is refused as well
    out: dict = {}
    try:
        with guard.active():
            import check_stage5_s5_19_v3 as v3

            out = {"v1": v3.gate_v1(V1_SUMMARY), "v2": v3.gate_v2(V2_SUMMARY)}
    except BaseException as exc:  # noqa: BLE001 - the text can hold a path; the type is enough
        problems.append(f"exception:{type(exc).__name__}")
    for name, run_id in (("v1", V1_RUN_ID), ("v2", V2_RUN_ID)):
        record = out.get(name) or {}
        checks = record.get("checks") or {}
        if record.get("status") != "pass" or not checks or not all(v is True for v in checks.values()):
            problems.append(f"{name}_gate_not_passed")
        if record.get("run_id") != run_id:
            problems.append(f"{name}_gate_run_id")
    if guard.violations:
        problems.append(f"guard_refusals_{len(guard.violations)}")
    print(json.dumps({"check": "s8_0_gates", "v1": out.get("v1"), "v2": out.get("v2"),
                      "guard_refusals": len(guard.violations), "problems": problems, "ok": not problems},
                     sort_keys=True))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
