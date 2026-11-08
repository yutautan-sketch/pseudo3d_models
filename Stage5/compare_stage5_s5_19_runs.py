from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate_stage5_geometry as geo  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.s519 import comparison as cmp  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402
from stage5.s519.run_state import (  # noqa: E402
    RunDirectory, _read_jsonl, load_manifest, logical_run_id, run_is_complete, verify_run,
)
from stage5.utils.geometry_inputs import InputContractError  # noqa: E402
from stage5.utils.split_contract import SplitContractError  # noqa: E402
from stage5.utils.split_identity import ArtifactCoverage, IdentityError, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19 S19-4d: minimal comparison CLI over the 27 runs (Policy 6.3-6.6).
#
# Inputs, verified before use: each run directory (run.json identity, every
# epoch manifest via verify_run; complete only with a run_complete record --
# report 35.2-1), the per-epoch metrics.json listed in the manifests, and the
# diagnose-s519 private geometry record of every fixed epoch (guarded by its
# generation-time coverage, bound to the run's checkpoint hash and to a
# trainer-kept evaluation). A missing run or record enters as incomplete and
# makes the candidates that need it undetermined; nothing is zero-filled. A run
# directory under an unexpected name stops the comparison (report 170.4 C-4), and so do
# runs of one seed with different training contracts or runs of one preset with
# different structures (J-4). Which code made the runs is summarised for the
# management's judgement, not stopped on.
# The rules are stage5.s519.comparison (verified by A-CMP before any real
# result). Output: a private JSON with everything, and an aggregate-only
# shared JSON that passes the privacy check. Presentation is minimal.
# Report 195.3 (plan A): a third, private record of what was verified here --
# per run its identity and per fixed epoch the SHA-256 of the manifest and of
# the metrics it lists -- for the window-disagreement report, which reads only
# what this record names. Its SHA-256 is printed (a hash, no path).
# ----------------------------------------------------------------------------

SHARED_SCHEMA = "stage5_s5_19_comparison_v1"
VERIFIED_RUNS_SCHEMA = "stage5_s5_19_verified_runs_v1"
VERIFIED_RUNS_NAME = "s5_19_verified_runs_DO_NOT_SHARE.json"
# The four P0 FP distance classes (point counts); remote FP = cmp.REMOTE_FP_CLASSES (Q4d-1, report 37.3).
FP_CLASS_KEYS = ("n_gt_near", "n_gt_frame_far", "n_gt_absent_frame", "n_gt_scale_undefined")


class ComparisonStop(ValueError):
    pass


def _value(entry: Any) -> Any:
    return entry.get("value") if isinstance(entry, dict) else None


def _epoch_entry(metrics: dict[str, Any], fixed: bool) -> dict[str, Any]:
    overall = metrics["validation"]["overall"]
    entry: dict[str, Any] = {"ap": _value(overall["pooled"]["ap"])}
    if fixed:
        per_video = metrics["validation"]["per_video"]
        entry.update(
            recall_at_fpr={k: _value(overall["pooled"]["recall_at_fpr"][k]) for k in cmp.FPR_KEYS},
            dice=_value(overall["pooled"]["dice"]),
            recall=_value(overall["pooled"]["recall"]),
            precision=_value(overall["pooled"]["precision"]),
            tp0=int(overall["tp0"]["tp0_videos"]),
            gt_positive_videos=int(overall["tp0"]["gt_positive_videos"]),
            per_video_ap={int(v["h5_index"]): _value(v["ap"]) for v in per_video if v["gt_positive_points"] > 0},
            per_video_dice={int(v["h5_index"]): _value(v["dice"]) for v in per_video},
        )
    return entry


def _geometry(ctx, root: Path, label: str, checkpoint_sha256: str) -> dict[str, Any]:
    record_path = root / f"geometry_diagnosis_{label}_DO_NOT_SHARE.json"
    coverage_path = root / geo.geometry_coverage_name(label)
    if not record_path.is_file() or not coverage_path.is_file():
        raise ComparisonStop(f"{label}: the geometry record or its coverage is missing")
    coverage = ArtifactCoverage.from_json(coverage_path)
    gctx = geo.dataclasses.replace(ctx, contract=geo.dataclasses.replace(ctx.contract, coverage=coverage))
    geo.guard(gctx, [record_path], geo.PURPOSE_RUN_ARTIFACT)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    evaluation = record["evaluation_provenance"]
    if evaluation.get("label") != label or evaluation["checkpoint"]["sha256"] != checkpoint_sha256 \
            or evaluation.get("generation") != "training_retained":
        raise ComparisonStop(f"{label}: the geometry record belongs to another evaluation")
    # Report 37.1-R2: the fixed validation set, and what happened to each video. M = 0 is a legitimate
    # exclusion; an input failure or a suspended table leaves the required geometry undetermined.
    inventory = (record.get("inventory") or {}).get("validation")
    expected = [ctx.alias_of[ctx.identity_of[str(p)]] for p in ctx.validation]
    if not inventory or inventory["listed"] != expected:
        raise ComparisonStop(f"{label}: the diagnosis inventory is not the fixed validation set")
    analysed, empty, failed = set(inventory["analysed"]), set(inventory["empty_no_window"]), \
        set(inventory["input_failure"])
    if analysed & empty or analysed & failed or empty & failed or analysed | empty | failed != set(expected) \
            or set(record["prediction_records"]["validation"]) != analysed:
        raise ComparisonStop(f"{label}: the diagnosis inventory does not partition the validation set")
    classes = {name: 0 for name in FP_CLASS_KEYS}
    n_fp = 0
    presence = {k: 0 for k in ("tp", "fp", "fn")}
    errors: dict[str, float | None] = {}
    for alias, item in record["prediction_records"]["validation"].items():
        p0 = item["postprocess"]["P0"]
        for k in presence:
            presence[k] += int(p0["presence"][k])
        for name in FP_CLASS_KEYS:
            classes[name] += int(p0["fp_classes"][name])
        n_fp += int(p0["fp_classes"]["n_fp"])
        rep = p0["representations"][geo.fl.REP_AXIS]
        errors[alias] = None if rep["relative_error"] is None else abs(float(rep["relative_error"]))
    if sum(classes.values()) != n_fp:
        raise ComparisonStop(f"{label}: the four FP distance classes do not add up to the FP count")
    tp, fp, fn = presence["tp"], presence["fp"], presence["fn"]
    status, reason = "ok", None
    if failed:
        status, reason = "input_failure", f"{len(failed)} validation video(s) not evaluable"
    elif inventory["suspension"].get("suspended"):
        status, reason = "suspended", "the validation table is suspended"
    return {"status": status, "reason": reason,
            "presence_precision": tp / (tp + fp) if tp + fp else None,
            "presence_recall": tp / (tp + fn) if tp + fn else None,
            "remote_fp": sum(classes[name] for name in cmp.REMOTE_FP_CLASSES),
            "fp_classes": {**classes, "n_fp": n_fp,
                           "unclassifiable_rate": classes["n_gt_scale_undefined"] / n_fp if n_fp else None},
            "abs_error": errors,
            "inventory": {"listed": len(expected), "analysed": len(analysed), "empty_no_window": len(empty),
                          "input_failure": dict(inventory["input_failure"])}}


def load_run(ctx, run_root: Path, geometry_root: Path, preset: str, seed: int,
             split_manifest_sha256: str) -> dict[str, Any]:
    run = RunDirectory(run_root / logical_run_id(preset, seed))
    result: dict[str, Any] = {"complete": False, "parameters": None, "epochs": {}, "geometry": {}, "notes": [],
                              "completed_epochs": [], "fixed_epoch_files": {}}
    if not run.run_json.is_file():
        result["notes"].append("run directory missing")
        return result
    info = json.loads(run.run_json.read_text(encoding="utf-8"))
    identity = {key: info[key] for key in ("logical_run_id", "preset", "run_seed", "active_sha256",
                                           "training_contract_sha256", "split_manifest_sha256")}
    if identity["preset"] != preset or identity["run_seed"] != seed or \
            identity["split_manifest_sha256"] != split_manifest_sha256:
        raise ComparisonStop(f"{run.root.name}: run identity differs from the expected preset / seed / split")
    epochs = verify_run(run, identity)
    result["identity"] = identity
    result["attempt_git"] = [entry.get("git") for entry in _read_jsonl(run.ledger) if entry.get("event") == "attempt_start"]
    result["complete"] = run_is_complete(run)
    result["completed_epochs"] = list(epochs)
    result["parameters"] = int(info["base"]["parameter_counts"]["measured"]["total"])
    for epoch in epochs:
        manifest = load_manifest(run, epoch)
        metrics_name = str(Path("epochs") / f"epoch_{epoch:04d}" / "metrics.json")
        if metrics_name not in manifest["files"]["permanent"]:
            raise ComparisonStop(f"{run.root.name}: epoch {epoch} lists no metrics")
        metrics = json.loads((run.root / metrics_name).read_text(encoding="utf-8"))
        fixed = epoch in cmp.FIXED_EPOCHS
        result["epochs"][epoch] = _epoch_entry(metrics, fixed)
        if fixed:
            # verify_run has checked the chain and that the listed metrics file has this hash (report 195.3, plan A).
            result["fixed_epoch_files"][epoch] = {"manifest_sha256": file_sha256(run.manifest_path(epoch)),
                                                  "metrics_sha256": manifest["files"]["permanent"][metrics_name]}
            label = f"{preset}_s{seed:03d}_e{epoch:02d}"
            try:
                result["geometry"][epoch] = _geometry(ctx, geometry_root, label, manifest["checkpoint"]["sha256"])
            except ComparisonStop as error:
                result["notes"].append(str(error))  # missing geometry: the run stays incomplete for the rules
    aux = run.root / "aux_best.json"
    result["aux_best"] = json.loads(aux.read_text(encoding="utf-8")) if aux.is_file() else None
    return result


def _strip_private(value: Any) -> Any:
    """Drop every `private` sub-record (common sets, excluded videos, per-video differences): they can identify
    videos, so they stay in the private JSON only (report 37.1-R4)."""
    if isinstance(value, dict):
        return {k: _strip_private(v) for k, v in value.items() if k != "private"}
    if isinstance(value, list):
        return [_strip_private(v) for v in value]
    return value


def _shared_view(outcome: dict[str, Any]) -> dict[str, Any]:
    """Aggregates only: states, Q and its ranking status, every seed value with mean / sample SD / range,
    per-video paired-difference distributions and per-seed summaries, set sizes, the non-deterioration values
    (incl. the four FP distance classes and the unclassifiable rate) and the final selection."""
    return _strip_private({key: outcome[key] for key in (
        "judgements", "q_ranking_status", "status", "incomplete_runs", "q_ranking", "same_position_c2_vs_c1",
        "final")})


def check_run_root(run_root: Path) -> None:
    """Only the 27 logical run directories may be there: a missing one is an incomplete run, an unknown one is not
    something to skip quietly. What a named directory holds is checked by load_run (preset, seed, split)."""
    expected = {logical_run_id(p, s) for p in cmp.PRESETS for s in cmp.SEEDS}
    unknown = [p.name for p in run_root.iterdir() if p.is_dir() and p.name not in expected] if run_root.is_dir() else []
    if unknown:
        raise ComparisonStop(f"{len(unknown)} unknown run director(ies) under the run root")


def check_run_consistency(results: dict[str, Any]) -> None:
    """Within a seed one training contract, within a preset one structure. A missing run is incomplete, not a difference."""
    for seed in cmp.SEEDS:
        found = {results[p][seed]["identity"]["training_contract_sha256"] for p in cmp.PRESETS if "identity" in results[p][seed]}
        if len(found) > 1:
            raise ComparisonStop(f"seed {seed}: the runs hold different training contracts")
    for preset in cmp.PRESETS:
        found = {results[preset][s]["identity"]["active_sha256"] for s in cmp.SEEDS if "identity" in results[preset][s]}
        if len(found) > 1:
            raise ComparisonStop(f"{preset}: the runs hold different structures")


def code_summary(results: dict[str, Any]) -> dict[str, Any]:
    """Counts over every attempt_start of the runs read: whether they differ is for the management to judge (Policy 7.5.4)."""
    records = [git if isinstance(git, dict) else {} for seeds in results.values() for run in seeds.values()
               for git in run.get("attempt_git", [])]
    heads = [git["head"] for git in records if git.get("head")]
    # git_state now writes dirty=None when `git status` fails (report 189 V0-R5). Records written before that hold False
    # for a failure too, so False without a revision is still not counted as clean.
    clean = sum(1 for git in records if git.get("dirty") is False and git.get("head"))
    dirty = sum(1 for git in records if git.get("dirty") is True)
    return {"attempts": len(records), "attempts_without_a_revision": len(records) - len(heads),
            "distinct_heads": len(set(heads)), "dirty_attempts": dirty,
            "attempts_with_unknown_dirty": len(records) - dirty - clean,
            "meaning": "Counts only. Not a verdict: a difference needs a judgement of its effect. "
                       "An attempt with an unknown dirty state is not a clean one."}


def verified_runs_record(results: dict[str, Any], split_manifest_sha256: str) -> dict[str, Any]:
    """Report 195.3 (plan A): what this comparison verified, per logical run. A run that was not there is `missing`;
    a verified run states whether it is complete, so a partial record is never read as a complete one. Private."""
    runs: dict[str, Any] = {}
    for preset in cmp.PRESETS:
        for seed in cmp.SEEDS:
            run = results[preset][seed]
            entry: dict[str, Any] = {"preset": preset, "run_seed": seed}
            if "identity" not in run:
                entry.update(status="missing", identity=None, run_complete=False, completed_epochs=[], fixed_epochs={})
            else:
                entry.update(status="verified", identity=dict(run["identity"]), run_complete=bool(run["complete"]),
                             completed_epochs=list(run["completed_epochs"]),
                             fixed_epochs={str(e): dict(f) for e, f in sorted(run["fixed_epoch_files"].items())})
            runs[logical_run_id(preset, seed)] = entry
    return {"schema": VERIFIED_RUNS_SCHEMA, "split_manifest_sha256": split_manifest_sha256,
            "fixed_epochs": list(cmp.FIXED_EPOCHS), "runs": runs,
            "meaning": "Verified by the S5-19 comparison CLI (verify_run, identity, split): run identity and, per fixed "
                       "epoch, the manifest and metrics hashes. Private: it names runs and epochs."}


def run_comparison(args: argparse.Namespace) -> int:
    ctx = geo.load_context(args, coverage_path=None)
    check_run_root(Path(args.run_root))
    results = {p: {s: load_run(ctx, Path(args.run_root), Path(args.geometry_private_dir), p, s,
                               ctx.contract.manifest.sha256)
                   for s in cmp.SEEDS} for p in cmp.PRESETS}
    check_run_consistency(results)
    outcome = cmp.compare_all(results)
    private = {"results": {p: {str(s): r for s, r in seeds.items()} for p, seeds in results.items()},
               "outcome": outcome,
               "rule": "Policy 6.3-6.6; remote FP = P0 point counts of " + " + ".join(cmp.REMOTE_FP_CLASSES)
                       + " (Q4d-1, report 37.3)"}
    geo.write_private_json(Path(args.private_out_dir), "s5_19_comparison_DO_NOT_SHARE.json",
                           json.loads(json.dumps(private, default=str)))
    verified = geo.write_private_json(Path(args.private_out_dir), VERIFIED_RUNS_NAME,
                                      verified_runs_record(results, ctx.contract.manifest.sha256))
    shared = {"schema": SHARED_SCHEMA, **_shared_view(outcome),
              "completeness": {p: {str(s): r["complete"] for s, r in seeds.items()} for p, seeds in results.items()},
              "code_consistency": code_summary(results),
              "limits": ["Validation is a development set (18 videos); seeds are not independent patients.",
                         "Geometry is a 2D cross-section diagnosis, not FL accuracy.",
                         "Descriptive comparison; no statistical significance is claimed."],
              "git": {"dirty": geo.git_state()["dirty"]}}
    geo.write_shared_json(Path(args.shared_json), json.loads(json.dumps(shared, default=str)))
    print(f"comparison: final {outcome['final']['status']} {outcome['final'].get('selection', '')}")
    # The expected input hash of the window-disagreement report: fixed here, never recomputed by the report itself.
    print(f"verified_runs_sha256 {file_sha256(verified)}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-19: compare the 27 runs and apply Policy 6.3-6.6.")
    parser.add_argument("--split_manifest", default=geo.DEFAULT_MANIFEST)
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument("--train_core_list", required=True)
    parser.add_argument("--validation_list", required=True)
    parser.add_argument("--train_sanity_list", required=True)
    parser.add_argument("--run_root", required=True, help="holds s519_<preset>_seed<seed> run directories")
    parser.add_argument("--geometry_private_dir", required=True, help="diagnose-s519 --private_out_dir")
    parser.add_argument("--private_out_dir", required=True)
    parser.add_argument("--shared_json", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_comparison(args)
    except (ComparisonStop, cmp.ComparisonInputError, S519Error, SplitContractError, InputContractError,
            IdentityError, prov.ProvenanceError, geo.PrivacyError) as error:
        print(f"STOP ({error.__class__.__name__}): {geo.scrub(str(error))}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 -- the traceback may carry paths; keep it private
        target = geo.private_dir(Path(args.private_out_dir)) / "error_traceback_DO_NOT_SHARE.txt"
        target.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"STOP (unexpected {error.__class__.__name__}); traceback written to the private directory",
              file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
