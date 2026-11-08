"""S5-19 report 189 V0-R5: what git_state records when git answers, fails or is absent (CPU, synthetic, no repository change).

`git` is replaced by a stub inside both modules, so every combination is produced without touching the real repository.
Also checked: evaluate_stage5_geometry.git_state gives the same record, an unknown state passes the shareable check as null,
and the comparison CLI counts it as unknown, never as clean. The SHA-256 of the files under test is printed with the result.

    python checks/dummy/check_dummy_s5_19_git_state.py; echo "exit=$?"
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
if str(STAGE5) not in sys.path:
    sys.path.insert(0, str(STAGE5))

import compare_stage5_s5_19_runs as cli  # noqa: E402
import evaluate_stage5_geometry as geo  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402

FILES = ("stage5/evaluation/provenance.py", "evaluate_stage5_geometry.py", "compare_stage5_s5_19_runs.py",
         "checks/dummy/check_dummy_s5_19_git_state.py")
HEAD = "d" * 40


def stub(head: Any, status: Any):
    """A git that answers rev-parse with `head` and status with `status`: a string is the output, None a failure (exit
    128), and the class FileNotFoundError no git at all."""
    def run(args, **kwargs):
        if head is FileNotFoundError:
            raise FileNotFoundError("git")
        answer = head if args[1] == "rev-parse" else status
        if answer is None:
            return subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal")
        return subprocess.CompletedProcess(args, 0, stdout=answer + "\n", stderr="")
    return run


def state(head: Any, status: Any) -> dict[str, dict[str, Any]]:
    real = subprocess.run
    subprocess.run = stub(head, status)       # both modules call subprocess.run through the module
    try:
        return {"provenance": prov.git_state(STAGE5), "geometry": geo.git_state()}
    finally:
        subprocess.run = real


def main() -> int:
    cases: dict[str, bool] = {}
    expected = {
        "clean": ((HEAD, ""), {"head": HEAD, "dirty": False}),
        "dirty": ((HEAD, " M a.py"), {"head": HEAD, "dirty": True}),
        "head_ok_status_failed": ((HEAD, None), {"head": HEAD, "dirty": None}),
        "head_failed_status_clean": ((None, ""), {"head": None, "dirty": False}),
        "head_failed_status_dirty": ((None, "?? b.py"), {"head": None, "dirty": True}),
        "both_failed": ((None, None), {"head": None, "dirty": None}),
        "no_git": ((FileNotFoundError, None), {"head": None, "dirty": None}),
    }
    for name, (args, want) in expected.items():
        got = state(*args)
        cases[f"provenance:{name}"] = got["provenance"] == want
        cases[f"geometry_same:{name}"] = got["geometry"] == want
    unknown = state(HEAD, None)["geometry"]
    try:
        text = geo.assert_shareable({"git": {"dirty": unknown["dirty"]}})
        cases["shareable_keeps_null"] = json.loads(text)["git"]["dirty"] is None
    except Exception:  # noqa: BLE001 - a refusal is a failure of this case
        cases["shareable_keeps_null"] = False
    summary = cli.code_summary({"C0": {42: {"attempt_git": [unknown, {"head": HEAD, "dirty": False}]}}})
    cases["comparison_counts_unknown"] = (summary["attempts_with_unknown_dirty"] == 1 and summary["dirty_attempts"] == 0
                                          and summary["attempts"] == 2)
    real = prov.git_state(STAGE5)            # this machine, not asserted: only its form
    cases["real_call_form"] = set(real) == {"head", "dirty"} and real["dirty"] in (True, False, None)
    failed = sorted(k for k, ok in cases.items() if not ok)
    print(json.dumps({"summary": "s5_19_git_state", "cases": len(cases), "failed": failed,
                      "status": "pass" if not failed else "fail",
                      "sources": {f: hashlib.sha256((STAGE5 / f).read_bytes()).hexdigest() for f in FILES}},
                     indent=1, sort_keys=True))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
