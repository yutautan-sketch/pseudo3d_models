"""S5-19 S19-4e-5: the additional comparison / adoption checks A-CMP-1..12 (CPU, synthetic only; plan 5, 6).

Kept apart from the 43 IDs (report 9.3): its own stage "ACMP" and summary, 12 IDs and 67 cases from the catalog. One process runs one
ID. Modes: ids / list-ids --id X / run --id X / not-run --id X --reason R / summarize / coverage, as in V1.

Reads no private data and no real checkpoint, uses no GPU. Passing here is a condition of the formal first nine epochs (Policy 7.5.1)
only on the final source; it says nothing about real results.

    bash checks/dummy/check_dummy_s5_19_acmp.sh; echo "exit=$?"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v1 as v1  # noqa: E402  (stage-independent helpers only)
import s5_19_verify_common as vc  # noqa: E402

STAGE = "ACMP"
HARNESS_FILES = ("checks/dummy/s5_19_verify_common.py", "checks/dummy/check_dummy_s5_19_selftest.py",
                 "checks/dummy/check_dummy_s5_19_acmp.py", "checks/dummy/check_dummy_s5_19_acmp.sh",
                 "checks/dummy/s5_19_acmp_fixtures.py", "checks/dummy/s5_19_acmp_cases.py",
                 "checks/dummy/s5_19_acmp_cases_cli.py", "checks/dummy/s5_19_v1_fixtures.py",
                 "checks/dummy/s5_19_v1_support.py",
                 "checks/dummy/check_dummy_s5_19_v1.py",             # the record and run helpers of mode_run
                 "checks/dummy/check_dummy_geometry_cli_guard.py")   # World and the predictions of A-CMP-12
# What the comparison CLI and the geometry CLI import directly, beyond V1's CODE_FILES (report 174 ACMP-R2).
CLI_FILES = ("stage5/geometry/fl_estimate.py", "stage5/geometry/postprocess.py", "stage5/geometry/prior.py",
             "stage5/geometry/transform.py", "stage5/geometry/types.py", "stage5/utils/file_list_mode.py",
             "stage5/utils/geometry_inputs.py", "stage5/utils/split_contract.py", "stage5/utils/split_identity.py")


def sources() -> dict[str, str]:
    """The same code as V1 (the S5-19 package and the CLIs), with this harness in place of V1's: a change of the shared code
    asks for this check again, and a change of this harness does not touch V1 or V2."""
    names = list(HARNESS_FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    names += [*v1.CODE_FILES, *CLI_FILES]
    return {name: hashlib.sha256((STAGE5 / name).read_bytes()).hexdigest() if (STAGE5 / name).is_file() else "missing"
            for name in names}


def registry() -> dict[str, Any]:
    import s5_19_acmp_cases
    import s5_19_acmp_cases_cli

    overlap = set(s5_19_acmp_cases.CASES) & set(s5_19_acmp_cases_cli.CASES)
    if overlap:
        raise RuntimeError(f"verification IDs registered twice: {sorted(overlap)}")
    return {**s5_19_acmp_cases.CASES, **s5_19_acmp_cases_cli.CASES}


def _case_module(verification_id: str) -> dict[str, Any]:
    """Only what the ID needs: A-CMP-1..10 do not load torch."""
    if verification_id == "A-CMP-12":
        import s5_19_acmp_cases_cli

        return s5_19_acmp_cases_cli.CASES
    import s5_19_acmp_cases

    return s5_19_acmp_cases.CASES


def _fixture_identity() -> str:
    return vc.file_sha256(HERE / "s5_19_acmp_fixtures.py")


def _runtime() -> dict[str, Any]:
    return {"python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def _record(case_id: str, outcome: dict[str, Any], *, run_id: str, srcs: dict[str, str], fixture: str) -> dict[str, Any]:
    common = dict(run_id=run_id, stage=STAGE, case_id=case_id, sources=srcs, fixture_sha256=fixture, runtime=_runtime())
    try:
        return vc.make_record(status=outcome["status"], reasons=outcome["reasons"], values=v1._clean(outcome["values"]), **common)
    except (TypeError, ValueError) as error:
        return vc.make_record(status="error", reasons=[f"result_not_standard_json: {error}"[:300]], values={}, **common)


def mode_run(verification_id: str) -> int:
    run_id = v1._run_id()
    if verification_id not in vc.ACMP_CASES:
        raise SystemExit(f"{verification_id} is not an A-CMP ID")
    stream = v1._results_stream()
    srcs = sources()
    fixture = _fixture_identity()
    shared, setup_failure = None, None
    entry = None
    try:
        entry = _case_module(verification_id).get(verification_id)
        if entry is None:
            setup_failure = {"status": "not_run", "reasons": ["no_case_implementation"], "values": {}}
        elif entry[0] is not None:
            shared = entry[0]()
    except Exception as error:  # noqa: BLE001 - every condition of the ID is an error, and says why
        setup_failure = v1._failure(error, "setup")
    statuses = []
    for condition in vc.ACMP_CASES[verification_id]:
        case_id = f"{verification_id}:{condition}"
        start = time.perf_counter()
        if setup_failure is not None:
            outcome = setup_failure
        else:
            try:
                outcome = entry[1](shared, condition)
            except Exception as error:  # noqa: BLE001 - a broken fixture or an unexpected stop is an error, not a pass
                outcome = v1._failure(error, "case")
        outcome = dict(outcome, values=dict(outcome.get("values", {}), seconds=round(time.perf_counter() - start, 3)))
        record = _record(case_id, outcome, run_id=run_id, srcs=srcs, fixture=fixture)
        vc.write_record(stream, record)
        statuses.append(record["status"])
        print(f"[acmp] {case_id}: {record['status']} {record['reasons'][:3]}", file=sys.stderr)
    stream.close()
    return vc.exit_code(statuses)


def mode_not_run(verification_id: str, reason: str) -> int:
    run_id = v1._run_id()
    stream = v1._results_stream()
    srcs = sources()
    statuses = []
    for condition in vc.ACMP_CASES[verification_id]:
        record = _record(f"{verification_id}:{condition}", {"status": "not_run", "reasons": [reason], "values": {}},
                         run_id=run_id, srcs=srcs, fixture=vc.FIXTURE_NOT_APPLICABLE)
        vc.write_record(stream, record)
        statuses.append(record["status"])
    stream.close()
    return vc.exit_code(statuses)


def mode_summarize(results: Path, invocations: Path) -> int:
    summary = vc.summarize(results, invocations, run_id=v1._run_id(), stage=STAGE, sources=sources())
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    if not summary["collection_complete"]:
        return 2
    return 0 if summary["all_required_pass"] else 4


def mode_coverage() -> int:
    cases = registry()
    rows = {vid: {"conditions": len(c), "implemented": vid in cases} for vid, c in vc.ACMP_CASES.items()}
    unknown = sorted(set(cases) - set(vc.ACMP_CASES))
    print(json.dumps({"stage": STAGE, "ids": len(rows), "cases": sum(r["conditions"] for r in rows.values()),
                      "implemented_ids": sum(r["implemented"] for r in rows.values()),
                      "unknown_registrations": unknown, "rows": rows}, indent=2))
    return 0 if all(r["implemented"] for r in rows.values()) and not unknown else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 A-CMP CPU synthetic checks")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("ids")
    for name in ("list-ids", "run"):
        sub.add_parser(name).add_argument("--id", required=True)
    not_run = sub.add_parser("not-run")
    not_run.add_argument("--id", required=True)
    not_run.add_argument("--reason", required=True)
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--results", required=True)
    summarize.add_argument("--invocations", required=True)
    sub.add_parser("coverage")
    args = parser.parse_args(argv)
    if args.mode == "ids":
        print("\n".join(vc.ACMP_CASES))
        return 0
    if args.mode == "list-ids":
        print(" ".join(f"{args.id}:{c}" for c in vc.ACMP_CASES[args.id]))
        return 0
    if args.mode == "run":
        return mode_run(args.id)
    if args.mode == "not-run":
        return mode_not_run(args.id, args.reason)
    if args.mode == "summarize":
        return mode_summarize(Path(args.results), Path(args.invocations))
    return mode_coverage()


if __name__ == "__main__":
    raise SystemExit(main())
