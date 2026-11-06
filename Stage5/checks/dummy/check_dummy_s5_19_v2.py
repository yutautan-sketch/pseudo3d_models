"""S5-19 S19-4e-3: stage V2 of the S6-4 verification matrix (GPU, the real PointNeXt-S, synthetic point clouds).

One process runs ONE verification ID (matrix 4). Modes:

    ids / list-ids --id V-X / run --id V-X / not-run --id V-X --reason R / summarize / coverage   (as in V1)
    gate-v1 --summary PATH     V0 -> V1 -> V2 (matrix 4): the V1 run next to the summary is summarised again from
                               its results / invocations, its recorded sources must equal the current files, and
                               collection complete + every required case passed must hold; exit 0 only then
    targets-g / run-g --target T   the G targets (matrix 7.1a): one process, one line of g_records.jsonl. The six G
                               types are then fixed from those records by `run`, without the GPU, and checked again
                               by `summarize` (integration spec B6)

Reads no private data and no checkpoint other than the ones it writes. The launcher refuses to start without
CONFIRM_S5_19_V2=1 (GPU use is a separate approval).

    CONFIRM_S5_19_V2=1 S5_19_V1_SUMMARY=<V1 summary.json> bash checks/dummy/check_dummy_s5_19_v2.sh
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
import s5_19_v2_g_path as gp  # noqa: E402
import s5_19_verify_common as vc  # noqa: E402

STAGE = "V2"
HARNESS_FILES = v1.HARNESS_FILES + ("checks/dummy/check_dummy_s5_19_v2.py", "checks/dummy/check_dummy_s5_19_v2.sh",
                                    "checks/dummy/s5_19_v2_fixtures.py", "checks/dummy/s5_19_v2_cases_model.py",
                                    "checks/dummy/s5_19_v2_cases_run.py", "checks/dummy/s5_19_v2_g_path.py",
                                    "checks/dummy/s5_19_v2_reference_backward.py",
                                    "checks/dummy/check_dummy_s5_19_v2_g_selftest.py")
CODE_FILES = v1.CODE_FILES + ("infer_stage5.py", "stage5/utils/feature_normalization.py", "stage5/utils/h5_io.py")


def sources() -> dict[str, str]:
    names = list(HARNESS_FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    names += list(CODE_FILES)
    return {name: hashlib.sha256((STAGE5 / name).read_bytes()).hexdigest() if (STAGE5 / name).is_file() else "missing"
            for name in names}


def registry() -> dict[str, Any]:
    import s5_19_v2_cases_model
    import s5_19_v2_cases_run

    overlap = set(s5_19_v2_cases_model.CASES) & set(s5_19_v2_cases_run.CASES)
    if overlap:
        raise RuntimeError(f"verification IDs registered twice: {sorted(overlap)}")
    return {**s5_19_v2_cases_model.CASES, **s5_19_v2_cases_run.CASES}


def _runtime() -> dict[str, Any]:
    runtime: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import numpy as np
        import torch

        import s5_19_v1_fixtures as fx

        runtime.update(torch=str(torch.__version__), numpy=str(np.__version__),
                       cuda=None if torch.version.cuda is None else str(torch.version.cuda),
                       cudnn=int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
                       backbone="real PointNeXt-S (FX-STUB not installed)" if not fx._STUB["installed"]
                       else "FX-STUB INSTALLED (invalid for V2)", verification_seed=fx.VERIFICATION_SEED)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            runtime.update(device="cuda:0", gpu_name=str(props.name), gpu_total_memory_bytes=int(props.total_memory))
        else:
            runtime["device"] = "cuda unavailable"
    except Exception as error:  # noqa: BLE001
        runtime["import_error"] = f"{type(error).__name__}: {error}"[:300]
    return runtime


def _record(case_id: str, outcome: dict[str, Any], *, run_id: str, srcs: dict[str, str], fixture: str) -> dict:
    common = dict(run_id=run_id, stage=STAGE, case_id=case_id, sources=srcs, fixture_sha256=fixture,
                  runtime=_runtime())
    try:
        return vc.make_record(status=outcome["status"], reasons=outcome["reasons"],
                              values=v1._clean(outcome["values"]), **common)
    except (TypeError, ValueError) as error:
        return vc.make_record(status="error", reasons=[f"result_not_standard_json: {error}"[:300]], values={},
                              **common)


def mode_run(verification_id: str) -> int:
    run_id = v1._run_id()
    if verification_id not in vc.V2_CASES:
        raise SystemExit(f"{verification_id} is not a V2 verification ID")
    stream = v1._results_stream()
    srcs = sources()
    gp.ACTIVE["sources"] = srcs
    statuses: list[str] = []
    try:
        entry = registry().get(verification_id)
    except Exception as error:  # noqa: BLE001
        entry, setup_failure = None, v1._failure(error, "import")
    else:
        setup_failure = None if entry else {"status": "not_run", "reasons": ["no_case_implementation"], "values": {}}
    shared, setup_content, fixture = None, None, vc.FIXTURE_NOT_APPLICABLE
    if entry is not None:
        import s5_19_v1_fixtures as fx
        import s5_19_v2_fixtures as gx

        setup, fn, uses_fixture = entry
        if uses_fixture:
            fixture = gx.fixture_identity(verification_id)
        start = time.perf_counter()
        fx.reset_content()
        fx.seed_verification_rng()
        try:
            if verification_id not in gp.TYPES:     # a G case is fixed from the saved records, without the GPU
                gx.require_cuda()
            shared = setup() if setup is not None else None
        except Exception as error:  # noqa: BLE001 - no GPU, a stub in the process, or a broken fixture
            setup_failure = v1._failure(error, "setup")
        setup_content = fx.content_record()
        print(f"[v2] {verification_id} setup {time.perf_counter() - start:.1f}s", file=sys.stderr)
    for condition in vc.V2_CASES[verification_id]:
        case_id = f"{verification_id}:{condition}"
        start = time.perf_counter()
        if entry is not None:
            fx.reset_content()
            fx.seed_verification_rng()
        if setup_failure is not None:
            outcome = setup_failure
        else:
            try:
                outcome = fn(shared, condition)
            except Exception as error:  # noqa: BLE001
                outcome = v1._failure(error, "case")
        content = {"setup": setup_content, "case": fx.content_record() if entry is not None else None}
        outcome = dict(outcome, values=dict(outcome.get("values", {}), fixture_content=content,
                                            seconds=round(time.perf_counter() - start, 3)))
        record = _record(case_id, outcome, run_id=run_id, srcs=srcs, fixture=fixture)
        vc.write_record(stream, record)
        statuses.append(record["status"])
        print(f"[v2] {case_id}: {record['status']} {record['reasons'][:3]}", file=sys.stderr)
    stream.close()
    return vc.exit_code(statuses)


def mode_not_run(verification_id: str, reason: str) -> int:
    run_id = v1._run_id()
    stream = v1._results_stream()
    srcs = sources()
    statuses = []
    for condition in vc.V2_CASES[verification_id]:
        record = _record(f"{verification_id}:{condition}", {"status": "not_run", "reasons": [reason], "values": {}},
                         run_id=run_id, srcs=srcs, fixture=vc.FIXTURE_NOT_APPLICABLE)
        vc.write_record(stream, record)
        statuses.append(record["status"])
    stream.close()
    return vc.exit_code(statuses)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate_v1(summary_path: Path) -> dict[str, Any]:
    """The V1 gate (report 51.2-R4). The summary's own claims are not enough: the run's results.jsonl and
    invocations.jsonl (next to the summary) are summarised again, every V1 line must carry one and the same
    source record, and every file in that record must still have the recorded SHA-256 now. Only then do
    collection complete and every required case passed open V2."""
    summary_path = Path(summary_path)
    directory = summary_path.parent
    results, invocations = directory / "results.jsonl", directory / "invocations.jsonl"
    record: dict[str, Any] = {"gate": "v1", "summary": str(summary_path), "checks": {}}
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        record["files_sha256"] = {name: _file_sha256(directory / name)
                                  for name in ("summary.json", "results.jsonl", "invocations.jsonl")}
        lines, problems = vc.read_lines(results)
    except (OSError, ValueError) as error:
        record.update(status="fail", reason=f"unreadable: {error}"[:300])
        return record
    sources_seen = {json.dumps(line.get("source_sha256"), sort_keys=True) for line in lines if isinstance(line, dict)}
    recorded = json.loads(next(iter(sources_seen))) if len(sources_seen) == 1 else None
    current = None
    if isinstance(recorded, dict):
        current = {name: _file_sha256(STAGE5 / name) if (STAGE5 / name).is_file() else "missing" for name in recorded}
    changed = sorted(name for name in (recorded or {}) if current is None or current[name] != recorded[name])
    recomputed = vc.summarize(results, invocations, run_id=str(summary.get("run_id")), stage="V1",
                              sources=recorded or {}) if isinstance(recorded, dict) else None
    checks = {
        "summary_schema": summary.get("schema") == vc.SUMMARY_SCHEMA and summary.get("stage") == "V1",
        "catalog": summary.get("catalog_sha256") == vc.catalog_sha256(),
        "lines_readable": not problems,
        "one_source_record": isinstance(recorded, dict) and bool(recorded),
        "sources_unchanged_now": isinstance(recorded, dict) and not changed,
        "recomputed_collection_complete": bool(recomputed and recomputed["collection_complete"]),
        "recomputed_all_required_pass": bool(recomputed and recomputed["all_required_pass"]),
        "recomputed_cases": bool(recomputed and recomputed["expected_cases"] == len(vc.expected_cases("V1"))
                                 == recomputed["received_cases"]),
        "summary_agrees": bool(recomputed) and summary.get("collection_complete") is True
        and summary.get("all_required_pass") is True,
    }
    record.update(checks=checks, status="pass" if all(checks.values()) else "fail", v1_run_id=summary.get("run_id"),
                  changed_sources=changed[:50], recorded_sources=len(recorded or {}),
                  recomputed=None if recomputed is None else {k: recomputed[k] for k in (
                      "collection_complete", "all_required_pass", "expected_cases", "received_cases",
                      "status_counts", "missing", "duplicated", "unknown", "invalid_lines")},
                  recomputed_problems=None if recomputed is None else recomputed["problems"][:20])
    return record


def mode_gate_v1(summary_path: Path) -> int:
    record = gate_v1(summary_path)
    print(json.dumps(record, sort_keys=True, allow_nan=False))
    return 0 if record["status"] == "pass" else 1


def mode_run_g(target: str) -> int:
    return gp.run_target(target, v1._run_id(), sources())


def mode_summarize(results: Path, invocations: Path) -> int:
    srcs = sources()
    summary = vc.summarize(results, invocations, run_id=v1._run_id(), stage=STAGE, sources=srcs)
    summary = gp.recheck_summary(summary, results, os.environ.get(gp.RECORDS_ENV), os.environ.get(gp.INVOCATIONS_ENV),
                                 v1._run_id(), srcs)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return gp.summary_exit(summary)


def mode_coverage() -> int:
    cases = registry()
    rows = {vid: {"conditions": len(c), "implemented": vid in cases} for vid, c in vc.V2_CASES.items()}
    unknown = sorted(set(cases) - set(vc.V2_CASES))
    print(json.dumps({"stage": STAGE, "ids": len(rows), "cases": sum(r["conditions"] for r in rows.values()),
                      "implemented_ids": sum(r["implemented"] for r in rows.values()),
                      "unknown_registrations": unknown, "rows": rows}, indent=2))
    return 0 if all(r["implemented"] for r in rows.values()) and not unknown else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 V2 GPU synthetic verification")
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
    sub.add_parser("gate-v1").add_argument("--summary", required=True)
    sub.add_parser("targets-g")
    sub.add_parser("run-g").add_argument("--target", required=True)
    sub.add_parser("coverage")
    args = parser.parse_args(argv)
    if args.mode == "ids":
        print("\n".join(vc.V2_CASES))
        return 0
    if args.mode == "list-ids":
        print(" ".join(f"{args.id}:{c}" for c in vc.V2_CASES[args.id]))
        return 0
    if args.mode == "run":
        return mode_run(args.id)
    if args.mode == "not-run":
        return mode_not_run(args.id, args.reason)
    if args.mode == "summarize":
        return mode_summarize(Path(args.results), Path(args.invocations))
    if args.mode == "gate-v1":
        return mode_gate_v1(Path(args.summary))
    if args.mode == "targets-g":
        print("\n".join(gp.TARGETS))
        return 0
    if args.mode == "run-g":
        return mode_run_g(args.target)
    return mode_coverage()


if __name__ == "__main__":
    raise SystemExit(main())
