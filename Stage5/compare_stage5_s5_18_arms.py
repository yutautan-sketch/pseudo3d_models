from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import evaluate_stage5_geometry as geo  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.evaluation import threshold_free as tf  # noqa: E402
from stage5.utils.geometry_inputs import InputContractError, read_teacher_arrays, read_teacher_attrs  # noqa: E402
from stage5.utils.split_contract import SplitContractError  # noqa: E402
from stage5.utils.split_identity import ArtifactCoverage, IdentityError  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: compare arm A (CE) and arm B (CE + Dice) and apply the adoption
# rules fixed before the runs (management document 7).
#
# Inputs, all verified before use:
#   * each arm's run directory: run_provenance.json gives the expected epoch and
#     SHA-256 of every checkpoint (never typed in), aux_best_selection.json the
#     auxiliary best;
#   * one evaluate_stage5.py --evaluation_profile s5_18 directory per checkpoint
#     label (a_e05 ... b_e20, a_eNN_best, b_eNN_best; an auxiliary best at a
#     fixed epoch reuses that epoch's directory, resolve_targets): its generation-time
#     provenance / coverage / artifact hashes are checked, then summary.json,
#     h5_metrics.csv and window_metrics.csv are read under that coverage and the
#     seal / purpose guard, and each NPZ is checked against the window layout and
#     h5_metrics.csv (evaluate_stage5_geometry's producer-profile loader);
#   * the geometry diagnosis private record of each label, guarded by its
#     generation-time coverage and bound to the same evaluation record;
#   * teacher H5 GT of validation18 and sanity3 only.
#
# Metrics (management 7.1): pooled AP / AUROC / recall at FPR 1/5/10 % (with the
# all-negative operating point), per-video AP for the paired statistics, TP0,
# ECE (15 bins), threshold-0.5 precision / recall / F1 / IoU / FPR, window vs
# aggregated F1, positive rate on ignore points; sanity3 in a separate table.
#
# The decision (management 7.2) is computed mechanically from the three fixed
# epochs; the auxiliary best is reported beside it and does not change it. A
# required metric that is undefined makes the result "undetermined_keep_ce".
#
# Outputs: a private JSON (per-video values, aliases) and a shared JSON of
# aggregates that passes the privacy check before it is written.
# ----------------------------------------------------------------------------

SHARED_SCHEMA = "stage5_s5_18_comparison_v1"
FIXED_EPOCHS = (5, 10, 20)
FPR_KEYS = ("0.01", "0.05", "0.10")
AP_IMPROVEMENT = 0.005
RECALL_IMPROVEMENT = 0.01            # 1.0 percentage point
AP_NON_DETERIORATION = -0.005        # a non-improving epoch must keep AP difference > this
GEOMETRY_ABS_ERROR_INCREASE = 0.05
GEOMETRY_PRESENCE_DECREASE = 0.02
GROUPS = (("validation", "validation", geo.PURPOSE_PRED), ("sanity_in_sample", "train_sanity", geo.PURPOSE_IN_SAMPLE))


class ComparisonError(ValueError):
    """An input needed by the comparison is missing, inconsistent or undefined in a way that stops."""


# ---- per-label evaluation ------------------------------------------------------------------------------


def _threshold_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    def ratio(a, b):
        return a / b if b else None

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn), "fpr": ratio(fp, fp + tn)}


def _window_f1(directory: Path, ctx, split: str) -> dict[str, Any]:
    path = directory / "window_metrics.csv"
    geo.guard(ctx, [path], geo.PURPOSE_RUN_ARTIFACT)          # generation-time coverage, before parsing
    tp = fp = fn = tn = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            tp += int(float(row["true_positive_count"]))
            fp += int(float(row["false_positive_count"]))
            fn += int(float(row["false_negative_count"]))
            tn += int(float(row["true_negative_count"]))
    return _threshold_metrics(tp, fp, fn, tn)


def evaluate_label(ctx, args: argparse.Namespace, label: str, directory: Path, epoch: int, sha256: str,
                   groups: Sequence[tuple[str, str, str]] = GROUPS) -> dict[str, Any]:
    """Official metrics of one evaluation directory; only the teacher H5 / NPZ of `groups` are opened.

    The comparison uses both groups (the default); the T-plan agreement check passes validation only (report
    14.25.2). The record-level checks (provenance, coverage, h5_metrics rows of both splits) run either way.
    """
    record = prov.verify_evaluation_directory(directory, expected_epoch=epoch, expected_checkpoint_sha256=sha256)
    geo._check_record_roles(ctx, record)
    coverage = ArtifactCoverage.from_json(directory / prov.EVALUATION_COVERAGE_NAME)
    lctx = geo.dataclasses.replace(ctx, contract=geo.dataclasses.replace(ctx.contract, coverage=coverage))
    run = geo.load_evaluation_run_producer(lctx, directory, label, epoch, sha256, record)
    out: dict[str, Any] = {"provenance": prov.shared_summary(record), "groups": {}, "per_video": {}}
    for group, split, purpose in groups:
        ids = ([lctx.identity_of[str(p)] for p in lctx.validation] if group == "validation" else lctx.sanity_ids)
        ys, ps = [], []
        tp = fp = fn = tn = 0
        ignore_points = ignore_positive = 0
        per_video = {}
        for identity in ids:
            path = lctx.path_of[identity]
            geo.guard(lctx, [path], purpose)
            attrs = read_teacher_attrs(path)
            teacher = read_teacher_arrays(path)
            video = geo.VideoInput(identity=identity, alias=lctx.alias_of[identity], video_name=attrs["video_name"],
                                   teacher=teacher)
            pred = geo.load_prediction(lctx, run, video, split, purpose)   # window layout + h5_metrics checks
            valid = teacher.valid_mask & (teacher.point_label != -1)
            y = (teacher.point_label[valid] == 1).astype(np.int64)
            p = pred.prob_femur[valid]
            ys.append(y)
            ps.append(p)
            positive = pred.pred_label.astype(bool)
            v_tp = int(np.sum(valid & (teacher.point_label == 1) & positive))
            tp += v_tp
            fp += int(np.sum(valid & (teacher.point_label == 0) & positive))
            fn += int(np.sum(valid & (teacher.point_label == 1) & ~positive))
            tn += int(np.sum(valid & (teacher.point_label == 0) & ~positive))
            ignore_points += int(np.sum(~valid))
            ignore_positive += int(np.sum(~valid & positive))
            gt_positive = int(y.sum())
            per_video[video.alias] = {"ap": tf.ap_value(y, p)["value"] if gt_positive else None,
                                      "gt_positive_points": gt_positive, "tp": v_tp,
                                      "tp0": gt_positive > 0 and v_tp == 0}
        y_all, p_all = np.concatenate(ys), np.concatenate(ps)
        curve = tf.curve_summary(y_all, p_all)
        with_gt = [a for a, r in per_video.items() if r["gt_positive_points"] > 0]
        out["groups"][group] = {
            "n_videos": len(ids),
            "n_videos_with_gt": len(with_gt),
            "ap": curve["ap"]["value"],
            "auroc": curve["auroc"]["value"],
            "recall_at_fpr": {k: v["value"] for k, v in curve["recall_at_fpr"].items()},
            "ece_15": tf.expected_calibration_error(y_all, p_all)["value"],
            "threshold_0_5": _threshold_metrics(tp, fp, fn, tn),
            "window_level_threshold_0_5": _window_f1(directory, lctx, split),
            "tp0_videos": sum(1 for a in with_gt if per_video[a]["tp0"]),
            "ignore_positive_rate": (ignore_positive / ignore_points) if ignore_points else None,
            "n_points": curve["n_points"],
            "n_positive": curve["n_positive"],
        }
        out["per_video"][group] = per_video
    return out


# ---- geometry (private record, guarded by its own coverage) ---------------------------------------------


def load_geometry(ctx, directory: Path, label: str, evaluation_record_summary: dict[str, Any]) -> dict[str, Any]:
    record_path = directory / f"geometry_diagnosis_{label}_DO_NOT_SHARE.json"
    coverage_path = directory / geo.geometry_coverage_name(label)
    if not record_path.is_file() or not coverage_path.is_file():
        raise ComparisonError(f"{label}: the geometry record or its generation-time coverage is missing")
    coverage = ArtifactCoverage.from_json(coverage_path)
    gctx = geo.dataclasses.replace(ctx, contract=geo.dataclasses.replace(ctx.contract, coverage=coverage))
    geo.guard(gctx, [record_path], geo.PURPOSE_RUN_ARTIFACT)      # hash-bound coverage, seal, allow-list
    record = json.loads(record_path.read_text(encoding="utf-8"))
    bound = prov.shared_summary(record["evaluation_provenance"])
    if bound["checkpoint_sha256"] != evaluation_record_summary["checkpoint_sha256"] or \
            bound["checkpoint_epoch"] != evaluation_record_summary["checkpoint_epoch"]:
        raise ComparisonError(f"{label}: the geometry record belongs to another evaluation")
    validation = record["prediction_records"]["validation"]
    presence = {k: 0 for k in ("tp", "fp", "fn", "tn")}
    errors, failures = {}, {}
    for alias, item in validation.items():
        p0 = item["postprocess"]["P0"]
        for k in presence:
            presence[k] += int(p0["presence"][k])
        rep = p0["representations"][geo.fl.REP_AXIS]
        errors[alias] = None if rep["relative_error"] is None else abs(float(rep["relative_error"]))
        failures[alias] = rep["failure"]
    return {"presence": presence, "abs_error": errors, "failure": failures}


def geometry_non_deterioration(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """(c) P0 median |relative error| on the common defined set, presence precision/recall (management 7.2)."""
    lost = sorted(v for v in a["abs_error"] if a["abs_error"][v] is not None and b["abs_error"].get(v) is None)
    common = sorted(v for v in a["abs_error"] if a["abs_error"][v] is not None and b["abs_error"].get(v) is not None)

    def pr(p):
        return (p["tp"] / (p["tp"] + p["fp"]) if (p["tp"] + p["fp"]) else None,
                p["tp"] / (p["tp"] + p["fn"]) if (p["tp"] + p["fn"]) else None)

    (pa, ra), (pb, rb) = pr(a["presence"]), pr(b["presence"])
    result: dict[str, Any] = {
        "n_common_defined": len(common), "n_defined_a": sum(v is not None for v in a["abs_error"].values()),
        "n_defined_b": sum(v is not None for v in b["abs_error"].values()), "n_lost_in_b": len(lost),
        "presence_precision": {"a": pa, "b": pb}, "presence_recall": {"a": ra, "b": rb},
    }
    if lost:
        result.update(status="deteriorated", reason="a video defined in A is undefined in B")
        return result
    if not common or None in (pa, ra, pb, rb):
        result.update(status="undetermined", reason="no common defined video, or presence precision/recall undefined")
        return result
    med_a = statistics.median(a["abs_error"][v] for v in common)
    med_b = statistics.median(b["abs_error"][v] for v in common)
    ok = (med_b - med_a <= GEOMETRY_ABS_ERROR_INCREASE and pb >= pa - GEOMETRY_PRESENCE_DECREASE
          and rb >= ra - GEOMETRY_PRESENCE_DECREASE)
    result.update(median_abs_error={"a": med_a, "b": med_b}, status="not_deteriorated" if ok else "deteriorated")
    return result


# ---- decision (management 7.2) --------------------------------------------------------------------------


def paired_ap(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Per-video AP difference B - A over the videos with GT (AP defined on both sides)."""
    evaluable = sorted(v for v in a if a[v]["ap"] is not None and b[v]["ap"] is not None)
    undefined = sorted(v for v in a if v not in evaluable)
    diffs = [b[v]["ap"] - a[v]["ap"] for v in evaluable]
    wins = sum(d > 0 for d in diffs)
    return {"n_evaluable": len(evaluable), "n_undefined": len(undefined), "wins_b": wins,
            "losses_b": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
            "median_diff": statistics.median(diffs) if diffs else None}


def epoch_components(ea: dict[str, Any], eb: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    va, vb = ea["groups"]["validation"], eb["groups"]["validation"]
    undefined = []
    ap_diff = None if va["ap"] is None or vb["ap"] is None else vb["ap"] - va["ap"]
    if ap_diff is None:
        undefined.append("pooled AP")
    recall = {}
    for key in FPR_KEYS:
        ra, rb = va["recall_at_fpr"].get(key), vb["recall_at_fpr"].get(key)
        recall[key] = None if ra is None or rb is None else rb - ra
        if recall[key] is None:
            undefined.append(f"recall at FPR {key}")
    paired = paired_ap(ea["per_video"]["validation"], eb["per_video"]["validation"])
    if paired["median_diff"] is None:
        undefined.append("paired video AP")
    improved = (ap_diff is not None and ap_diff >= AP_IMPROVEMENT
                and sum(1 for d in recall.values() if d is not None and d >= RECALL_IMPROVEMENT) >= 2
                and paired["median_diff"] is not None and paired["median_diff"] > 0
                and paired["wins_b"] > paired["n_evaluable"] / 2)
    tp0_ok = vb["tp0_videos"] <= va["tp0_videos"]
    if geometry["status"] == "undetermined":
        undefined.append("geometry non-deterioration")
    return {"ap_diff": ap_diff, "recall_diff": recall, "recall_levels_improved": sum(
                1 for d in recall.values() if d is not None and d >= RECALL_IMPROVEMENT),
            "paired": paired, "improved": improved,
            "tp0": {"a": va["tp0_videos"], "b": vb["tp0_videos"], "not_increased": tp0_ok},
            "geometry": geometry, "undefined": undefined}


def decide(components: dict[int, dict[str, Any]]) -> dict[str, Any]:
    undefined = {e: c["undefined"] for e, c in components.items() if c["undefined"]}
    improved = [e for e, c in components.items() if c["improved"]]
    rest_ok = all(c["ap_diff"] is not None and c["ap_diff"] > AP_NON_DETERIORATION
                  for e, c in components.items() if e not in improved)
    guards_ok = all(c["tp0"]["not_increased"] and c["geometry"]["status"] == "not_deteriorated"
                    for c in components.values())
    if undefined:
        decision = "undetermined_keep_ce"
    elif len(improved) >= 2 and rest_ok and guards_ok:
        decision = "adopt_dice"
    else:
        decision = "keep_ce"
    return {"decision": decision, "improved_epochs": improved, "non_improving_epochs_ap_ok": rest_ok,
            "tp0_and_geometry_ok_all_epochs": guards_ok, "undefined_by_epoch": {str(k): v for k, v in undefined.items()},
            "s5_19_base_loss": "ce_dice" if decision == "adopt_dice" else "cross_entropy",
            "rule": "management document 7.2 (fixed before the runs); threshold-0.5 changes alone never adopt"}


# ---- CLI ------------------------------------------------------------------------------------------------


def _run_records(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    record = prov.load_run_provenance(run_dir / prov.RUN_PROVENANCE_NAME)
    aux_path = run_dir / "aux_best_selection.json"
    aux = json.loads(aux_path.read_text(encoding="utf-8")) if aux_path.is_file() else {"status": "missing"}
    return record, aux


def resolve_targets(aux: dict[str, Any], arm: str) -> dict[str, tuple[int, str]]:
    """Report label -> (epoch, evaluation directory label) for the fixed epochs and the auxiliary best.

    An auxiliary best at a fixed epoch is the same checkpoint: it keeps its own report label but reuses that
    fixed epoch's evaluation directory (report 14.28-3 (a)). The comparison, the T-plan agreement check and
    the evaluation launcher resolve targets by this one rule.
    """
    targets = {f"{arm}_e{e:02d}": (e, f"{arm}_e{e:02d}") for e in FIXED_EPOCHS}
    if aux.get("status") == "selected":
        epoch = int(aux["epoch"])
        label = f"{arm}_e{epoch:02d}_best"
        targets[label] = (epoch, f"{arm}_e{epoch:02d}" if epoch in FIXED_EPOCHS else label)
    return targets


def run(args: argparse.Namespace) -> int:
    ctx = geo.load_context(args, coverage_path=None)
    geo.guard(ctx, ctx.validation, geo.PURPOSE_PRED)
    records, auxes, evaluations, evaluation_labels, geometry = {}, {}, {}, {}, {}
    for arm, run_dir in (("a", Path(args.run_a)), ("b", Path(args.run_b))):
        records[arm], auxes[arm] = _run_records(run_dir)
        for label, (epoch, directory_label) in resolve_targets(auxes[arm], arm).items():
            if directory_label in evaluations:
                # the auxiliary best at a fixed epoch: the same checkpoint, already verified and evaluated
                evaluations[label] = evaluations[directory_label]
                evaluation_labels[label] = directory_label
                continue
            sha = prov.checkpoint_entry(records[arm], epoch)["sha256"]
            directory = Path(getattr(args, f"evaluation_root_{arm}")) / directory_label
            evaluations[label] = evaluate_label(ctx, args, label, directory, epoch, sha)
            evaluation_labels[label] = directory_label
            if not label.endswith("_best"):
                geometry[label] = load_geometry(ctx, Path(getattr(args, f"geometry_private_{arm}")), label,
                                                evaluations[label]["provenance"])
    components = {}
    for epoch in FIXED_EPOCHS:
        la, lb = f"a_e{epoch:02d}", f"b_e{epoch:02d}"
        components[epoch] = epoch_components(evaluations[la], evaluations[lb],
                                             geometry_non_deterioration(geometry[la], geometry[lb]))
    decision = decide(components)
    best = {arm: next((l for l in evaluations if l.startswith(f"{arm}_") and l.endswith("_best")), None)
            for arm in ("a", "b")}
    auxiliary = {"status": "not_available"}
    if best["a"] and best["b"]:
        va, vb = evaluations[best["a"]]["groups"]["validation"], evaluations[best["b"]]["groups"]["validation"]
        diff = None if va["ap"] is None or vb["ap"] is None else vb["ap"] - va["ap"]
        auxiliary = {"status": "compared", "labels": best, "ap_diff": diff,
                     "sign_agrees_with_decision": (None if diff is None else
                                                   (diff > 0) == (decision["decision"] == "adopt_dice")),
                     "note": "reported beside the main comparison; never changes the decision (13.15 / 7.2)"}
    shared = {
        "schema": SHARED_SCHEMA,
        "labels": {label: {"groups": e["groups"], "provenance": e["provenance"],
                           "evaluation_label": evaluation_labels[label]} for label, e in evaluations.items()},
        "fixed_epochs": {str(e): {k: v for k, v in c.items()} for e, c in components.items()},
        "decision": decision,
        "auxiliary_best": auxiliary,
        "aux_best_selection": {arm: {k: auxes[arm].get(k) for k in ("status", "epoch", "ap")} for arm in ("a", "b")},
        "limits": ["Single training run and seed per arm.", "Validation is a development set.",
                   "Geometry is a 2D cross-section diagnosis, not FL accuracy.",
                   "Files are the unit; same-exam sibling files understate exam-level spread."],
        "git": {"dirty": geo.git_state()["dirty"]},
    }
    private = {"per_video": {label: e["per_video"] for label, e in evaluations.items()},
               "geometry": geometry, "alias_map_note": "aliases as in the geometry records"}
    geo.write_private_json(Path(args.private_out_dir), "s5_18_comparison_DO_NOT_SHARE.json", private)
    geo.write_shared_json(Path(args.shared_json), shared)
    print(f"comparison complete: decision {decision['decision']} (S5-19 base loss {decision['s5_19_base_loss']})")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-18: compare arm A (CE) and arm B (CE + Dice).")
    parser.add_argument("--split_manifest", default=geo.DEFAULT_MANIFEST)
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument("--train_core_list", required=True)
    parser.add_argument("--validation_list", required=True)
    parser.add_argument("--train_sanity_list", required=True)
    parser.add_argument("--run_a", required=True)
    parser.add_argument("--run_b", required=True)
    parser.add_argument("--evaluation_root_a", required=True, help="holds one directory per label (a_e05, ...)")
    parser.add_argument("--evaluation_root_b", required=True)
    parser.add_argument("--geometry_private_a", required=True, help="the arm's diagnose --private_out_dir")
    parser.add_argument("--geometry_private_b", required=True)
    parser.add_argument("--private_out_dir", required=True)
    parser.add_argument("--shared_json", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (ComparisonError, SplitContractError, InputContractError, IdentityError, prov.ProvenanceError,
            geo.PrivacyError, geo.GeometryContractError) as error:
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
