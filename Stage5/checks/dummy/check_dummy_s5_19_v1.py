"""S5-19 S19-4e-2: stage V1 of the S6-4 verification matrix (CPU, synthetic only).

One process runs ONE verification ID (matrix 4: "1 process 1 verification", the R-3 form). Modes:

    ids                        the V1 verification IDs, one per line, in catalogue order
    list-ids --id V-X          the expected case ids of one ID (space separated, for the invocation record)
    run --id V-X               every condition of V-X: one result line each on stdout
    not-run --id V-X --reason  not_run lines for every condition (a failed gate)
    summarize --results --invocations   the summary (collection apart from pass), exit 0 only if both hold
    coverage                   which IDs have a case implementation (static; not a result)

Results are written to a duplicate of the original stdout; while cases run, file descriptor 1 points to stderr,
so nothing a library prints can enter results.jsonl. Reads no private data, no checkpoint other than the ones
it writes itself, uses no GPU (the launcher sets CUDA_VISIBLE_DEVICES="").

    bash checks/dummy/check_dummy_s5_19_v1.sh; echo "exit=$?"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_verify_common as vc  # noqa: E402

STAGE = "V1"
RUN_ID_ENV = "S5_19_VERIFY_RUN_ID"
HARNESS_FILES = ("checks/dummy/s5_19_verify_common.py", "checks/dummy/check_dummy_s5_19_selftest.py",
                 "checks/dummy/check_dummy_s5_19_v1.py", "checks/dummy/check_dummy_s5_19_v1.sh",
                 "checks/dummy/s5_19_v1_fixtures.py", "checks/dummy/s5_19_v1_support.py",
                 "checks/dummy/s5_19_v1_cases_model.py", "checks/dummy/s5_19_v1_cases_train.py",
                 "checks/dummy/s5_19_v1_cases_eval.py", "checks/dummy/check_dummy_geometry_cli_guard.py")
CODE_FILES = ("train_stage5_s5_19.py", "train_stage5_s5_19.sh", "infer_stage5_s5_19.py", "evaluate_stage5.py",
              "evaluate_stage5_geometry.py", "compare_stage5_s5_19_runs.py",
              "stage5/models/pointnext_s_segmentor.py", "stage5/models/pointnext_decoder_patch.py",
              "stage5/models/norm_layers.py", "stage5/models/model_factory.py",
              "stage5/datasets/pseudo3d_pointcloud_dataset.py", "stage5/datasets/collate.py",
              "stage5/utils/frame_windows.py", "stage5/evaluation/threshold_free.py",
              "stage5/evaluation/provenance.py", "stage5/evaluation/roles.py", "stage5/evaluation/shared_schema.py",
              "stage5/geometry/metrics.py", "stage5/geometry/frame_geometry.py",
              "train_stage5.sh",  # where the teacher rules of stage5/s519/input_check.py are extracted from
              "external/PointNeXt/openpoints/models/backbone/pointnext.py",
              # Direct imports of the code above, none of them recorded before (report 181 V0-2). V2, A-CMP and V3 inherit
              # this one list. It was checked over imports inside this repository only: a dependency reached otherwise, and
              # the rest of external/ (ignored by this repository's git; its revision is recorded apart), are not covered by it.
              "external/PointNeXt/openpoints/models/build.py",
              "external/PointNeXt/openpoints/models/segmentation/base_seg.py",   # also in runtime.SOURCE_FILES
              "infer_stage5.py", "stage5/training/losses.py",
              "stage5/models/base_segmentor.py", "stage5/models/mlp_baseline_segmentor.py",
              "stage5/utils/h5_io.py", "stage5/utils/feature_normalization.py", "stage5/utils/label_policy.py",
              "stage5/utils/point_sampling.py", "stage5/utils/rotation_augmentation.py",
              "stage5/utils/visualization_export.py", "stage5/utils/file_list_mode.py", "stage5/utils/geometry_inputs.py",
              "stage5/utils/split_contract.py", "stage5/utils/split_identity.py",
              "stage5/geometry/fl_estimate.py", "stage5/geometry/matching.py", "stage5/geometry/postprocess.py",
              "stage5/geometry/prior.py", "stage5/geometry/transform.py", "stage5/geometry/types.py")


def package_files() -> list[str]:
    return sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))


def source_names() -> list[str]:
    return [*HARNESS_FILES, *package_files(), *CODE_FILES]


def hash_sources(names: list[str]) -> dict[str, str]:
    """A listed file that does not exist is recorded as "missing"; vc.summarize refuses such a record."""
    return {name: hashlib.sha256((STAGE5 / name).read_bytes()).hexdigest() if (STAGE5 / name).is_file() else "missing"
            for name in names}


def sources() -> dict[str, str]:
    """SHA-256 of the harness, the S5-19 package and the code the V1 cases exercise (every line carries it)."""
    return hash_sources(source_names())


def registry() -> dict[str, Any]:
    import s5_19_v1_cases_eval
    import s5_19_v1_cases_model
    import s5_19_v1_cases_train

    cases: dict[str, Any] = {}
    for module in (s5_19_v1_cases_model, s5_19_v1_cases_train, s5_19_v1_cases_eval):
        overlap = set(cases) & set(module.CASES)
        if overlap:
            raise RuntimeError(f"verification IDs registered twice: {sorted(overlap)}")
        cases.update(module.CASES)
    return cases


def _clean(value: Any) -> Any:
    """Plain JSON values; a non-finite float is kept so that make_record refuses it (an error, never hidden)."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 32 else f"ndarray{list(value.shape)}"
    try:
        import torch

        if torch.is_tensor(value):
            return value.tolist() if value.numel() <= 32 else f"tensor{list(value.shape)}"
    except ImportError:
        pass
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)[:200]


def _runtime() -> dict[str, Any]:
    runtime: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                               "device": "cpu", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import numpy as np
        import torch

        import s5_19_v1_fixtures as fx

        runtime.update(torch=str(torch.__version__), numpy=str(np.__version__), backbone=fx.stub_record(),
                       verification_seed=fx.VERIFICATION_SEED)
    except Exception as error:  # noqa: BLE001 - recorded, the case lines still say what happened
        runtime["import_error"] = f"{type(error).__name__}: {error}"[:300]
    return runtime


def _record(case_id: str, outcome: dict[str, Any], *, run_id: str, srcs: dict[str, str], fixture: str) -> dict:
    common = dict(run_id=run_id, stage=STAGE, case_id=case_id, sources=srcs, fixture_sha256=fixture,
                  runtime=_runtime())
    try:
        return vc.make_record(status=outcome["status"], reasons=outcome["reasons"], values=_clean(outcome["values"]),
                              **common)
    except (TypeError, ValueError) as error:
        return vc.make_record(status="error", reasons=[f"result_not_standard_json: {error}"[:300]], values={},
                              **common)


def _failure(error: BaseException, where: str) -> dict[str, Any]:
    return {"status": "error", "reasons": [f"{where}:{type(error).__name__}:{str(error)[:300]}"],
            "values": {"traceback": traceback.format_exc()[-3000:]}}


def _results_stream():
    """A duplicate of the original stdout for the result lines; fd 1 (and sys.stdout) then point to stderr."""
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return stream


def _run_id() -> str:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set (the launcher sets it for one run directory)")
    return run_id


def mode_run(verification_id: str) -> int:
    run_id = _run_id()
    if verification_id not in vc.V1_CASES:
        raise SystemExit(f"{verification_id} is not a V1 verification ID")
    stream = _results_stream()
    srcs = sources()
    conditions = list(vc.V1_CASES[verification_id])
    statuses: list[str] = []
    try:
        cases = registry()
        entry = cases.get(verification_id)
    except Exception as error:  # noqa: BLE001
        entry, setup_failure = None, _failure(error, "import")
    else:
        setup_failure = None if entry else {"status": "not_run", "reasons": ["no_case_implementation"], "values": {}}
    shared = None
    fixture = vc.FIXTURE_NOT_APPLICABLE
    setup_content: dict[str, Any] | None = None
    if entry is not None:
        import s5_19_v1_fixtures as fx  # imported by the case modules already (the registry loaded)

        setup, fn, uses_fixture = entry
        if uses_fixture:
            fixture = fx.fixture_identity(verification_id)
        if setup is not None:
            start = time.perf_counter()
            fx.reset_content()
            fx.seed_verification_rng()
            try:
                shared = setup()
            except Exception as error:  # noqa: BLE001
                setup_failure = _failure(error, "setup")
            setup_content = fx.content_record()
            print(f"[v1] {verification_id} setup {time.perf_counter() - start:.1f}s", file=sys.stderr)
    for condition in conditions:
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
                outcome = _failure(error, "case")
        # Recipe (fixture_sha256) and content (what this case actually built / wrote) are recorded apart.
        content = {"setup": setup_content, "case": fx.content_record() if entry is not None else None}
        outcome = dict(outcome, values=dict(outcome.get("values", {}), fixture_content=content,
                                            seconds=round(time.perf_counter() - start, 3)))
        record = _record(case_id, outcome, run_id=run_id, srcs=srcs, fixture=fixture)
        vc.write_record(stream, record)
        statuses.append(record["status"])
        print(f"[v1] {case_id}: {record['status']} {record['reasons'][:3]}", file=sys.stderr)
    stream.close()
    return vc.exit_code(statuses)


def mode_not_run(verification_id: str, reason: str) -> int:
    run_id = _run_id()
    stream = _results_stream()
    srcs = sources()
    statuses = []
    for condition in vc.V1_CASES[verification_id]:
        record = _record(f"{verification_id}:{condition}", {"status": "not_run", "reasons": [reason], "values": {}},
                         run_id=run_id, srcs=srcs, fixture=vc.FIXTURE_NOT_APPLICABLE)
        vc.write_record(stream, record)
        statuses.append(record["status"])
    stream.close()
    return vc.exit_code(statuses)


def mode_summarize(results: Path, invocations: Path) -> int:
    summary = vc.summarize(results, invocations, run_id=_run_id(), stage=STAGE, sources=sources())
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    if not summary["collection_complete"]:
        return 2
    return 0 if summary["all_required_pass"] else 4


def mode_coverage() -> int:
    """Static: which V1 IDs have an implementation (implemented is not executed, executed is not passed)."""
    cases = registry()
    rows = {vid: {"conditions": len(conditions), "implemented": vid in cases}
            for vid, conditions in vc.V1_CASES.items()}
    print(json.dumps({"stage": STAGE, "ids": len(rows), "cases": sum(r["conditions"] for r in rows.values()),
                      "implemented_ids": sum(r["implemented"] for r in rows.values()),
                      "unknown_registrations": sorted(set(cases) - set(vc.V1_CASES)), "rows": rows}, indent=2))
    return 0 if all(r["implemented"] for r in rows.values()) and not set(cases) - set(vc.V1_CASES) else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 V1 CPU synthetic verification")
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
        print("\n".join(vc.V1_CASES))
        return 0
    if args.mode == "list-ids":
        print(" ".join(f"{args.id}:{c}" for c in vc.V1_CASES[args.id]))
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
