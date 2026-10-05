from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import compare_stage5_s5_18_arms as cmp  # noqa: E402
import evaluate_stage5_geometry as geo  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.geometry_inputs import InputContractError  # noqa: E402
from stage5.utils.split_contract import SplitContractError  # noqa: E402
from stage5.utils.split_identity import IdentityError, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18: T-plan agreement of one run (management document 6 "照合", report
# 14.21.2 / 14.23.2 / 14.25).
#
# For every evaluated checkpoint of one arm (fixed epochs 5 / 10 / 20 and the
# auxiliary best), the validation aggregation computed during training
# (history.json val.aggregated) must agree with the official evaluation:
#
#   |AP_training - AP_official| <= 1e-4 (unrounded, management 7.2), and
#   the TP0 video sets, over GT-positive videos only, are identical.
#
# Before any metric is compared:
#   * the run's own val_files.txt (the training-time h5_index order) is
#     re-hashed with the order-sensitive list identity SHA-256 and must equal
#     run_provenance.json val_identity_sha256, the evaluation record's
#     roles.validation.identity_sha256 and the active manifest (14.25.1);
#   * every evaluation is bound to this run: checkpoint epoch and SHA-256 from
#     run_provenance.json, and the evaluation's run_provenance_sha256 equal to
#     the run_provenance.json file itself (this also binds the arm).
#
# Official values come from compare_stage5_s5_18_arms.evaluate_label with the
# validation group only: no sanity3 teacher H5 or prediction NPZ is opened.
# Targets come from compare_stage5_s5_18_arms.resolve_targets: an auxiliary best
# at a fixed epoch reuses that epoch's evaluation (report 14.28-3 (a)), and is
# still reported, and its bindings still checked, under its own label.
# history.json and aux_best_selection.json are read with duplicate JSON keys
# refused (report 14.28-2).
#
# Exit codes: 0 every target checked and agreeing; 1 an agreement failure, an
# undefined AP, or a stop on an inconsistent input; 2 the fixed epochs agree
# but the auxiliary best was not selected, so it was not checked; 3 an
# unexpected error (traceback kept private). The shared JSON carries labels,
# epochs, AP differences, set-equality booleans and TP0 counts only.
# ----------------------------------------------------------------------------

SHARED_SCHEMA = "stage5_s5_18_val_agreement_v1"
AP_TOLERANCE = 1e-4
VALIDATION_ONLY = tuple(g for g in cmp.GROUPS if g[0] == "validation")
ARM_LOSS = {"a": "cross_entropy", "b": "ce_dice"}
VAL_FILES_NAME = "val_files.txt"
HISTORY_NAME = "history.json"


class AgreementStop(ValueError):
    """An input needed by the agreement check is missing or inconsistent; nothing is shared."""


# ---- run side -------------------------------------------------------------------------------------------


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    duplicated = sorted({key for key in keys if keys.count(key) > 1})
    if duplicated:
        raise AgreementStop(f"duplicate JSON key(s) {duplicated}: a later value would silently replace an earlier one")
    return dict(pairs)


def read_strict_json(path: Path) -> Any:
    """json.loads keeps the last of duplicated keys; a duplicated per_video_tp index must stop instead (14.28-2)."""
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)


def read_val_files(path: Path) -> list[Path]:
    """The run's own validation list as training wrote it (one path per line, the h5_index order)."""
    if not path.is_file():
        raise AgreementStop(f"{VAL_FILES_NAME} is missing from the run directory")
    paths = [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not paths:
        raise AgreementStop(f"{VAL_FILES_NAME} is empty")
    return paths


def training_order(ctx, run_dir: Path, record: dict[str, Any]) -> list[str]:
    """Identity of each training-time h5_index, bound to the run and evaluation records by the ordered hash."""
    paths = read_val_files(run_dir / VAL_FILES_NAME)
    expected = ctx.contract.manifest.lists["validation"]["identity_sha256"]
    recomputed = list_identity_sha256(paths)
    if record.get("val_identity_sha256") != expected:
        raise AgreementStop("run_provenance.json val_identity_sha256 differs from the active manifest")
    if recomputed != expected:
        raise AgreementStop(f"{VAL_FILES_NAME} (order included) differs from the run's recorded validation identity")
    identities = geo._list_identities(paths, "val_files")
    if set(identities) != ctx.allow[geo.PURPOSE_PRED] or len(identities) != len(ctx.validation):
        raise AgreementStop(f"{VAL_FILES_NAME} is not exactly the validation videos")
    return identities


def load_history(run_dir: Path) -> dict[int, dict[str, Any]]:
    path = run_dir / HISTORY_NAME
    if not path.is_file():
        raise AgreementStop(f"{HISTORY_NAME} is missing from the run directory")
    rows = read_strict_json(path)
    if not isinstance(rows, list):
        raise AgreementStop(f"{HISTORY_NAME} is not a list of epochs")
    by_epoch: dict[int, dict[str, Any]] = {}
    for row in rows:
        epoch = int(row["epoch"])
        if epoch in by_epoch:
            raise AgreementStop(f"{HISTORY_NAME} records epoch {epoch} more than once")
        by_epoch[epoch] = row
    return by_epoch


def load_aux(run_dir: Path, record: dict[str, Any]) -> dict[str, Any]:
    path = run_dir / "aux_best_selection.json"
    if not path.is_file():
        raise AgreementStop("aux_best_selection.json is missing (the run did not complete)")
    aux = read_strict_json(path)
    if aux.get("status") == "selected":
        entry = prov.checkpoint_entry(record, int(aux["epoch"]))
        if str(aux.get("checkpoint_sha256", "")).lower() != str(entry["sha256"]).lower():
            raise AgreementStop("the auxiliary best's checkpoint SHA-256 differs from run_provenance.json")
    return aux


def training_values(history: dict[int, dict[str, Any]], epoch: int, order: list[str]) -> dict[str, Any]:
    """AP and per-video TP of the epoch's val.aggregated, re-keyed from h5_index to identity."""
    aggregated = ((history.get(epoch) or {}).get("val") or {}).get("aggregated")
    if not isinstance(aggregated, dict):
        raise AgreementStop(f"{HISTORY_NAME} has no val.aggregated for epoch {epoch}")
    per_index = aggregated.get("per_video_tp")
    if not isinstance(per_index, dict):
        raise AgreementStop(f"epoch {epoch}: val.aggregated has no per_video_tp")
    keys = list(per_index)
    if sorted(keys) != sorted(str(i) for i in range(len(order))) or int(aggregated.get("n_videos", -1)) != len(order):
        raise AgreementStop(f"epoch {epoch}: per_video_tp indices are missing, duplicated or out of range")
    per_video = {}
    for key, row in per_index.items():
        if not isinstance(row, dict) or row.get("tp0") is None or row.get("gt_positive_points") is None:
            raise AgreementStop(f"epoch {epoch}: per_video_tp lacks TP0 information")
        per_video[order[int(key)]] = row
    return {"ap": aggregated.get("ap"), "n_videos_with_gt": aggregated.get("n_videos_with_gt"),
            "per_video": per_video}


# ---- one label ------------------------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def bind_evaluation(ctx, directory: Path, epoch: int, sha256: str, run_provenance_sha256: str,
                    record: dict[str, Any]) -> None:
    """Checkpoint, run and validation role of the evaluation, before any metric is compared."""
    evaluation = prov.verify_evaluation_directory(directory, expected_epoch=epoch, expected_checkpoint_sha256=sha256)
    if str(evaluation["run_provenance_sha256"]).lower() != run_provenance_sha256.lower():
        raise AgreementStop("the evaluation refers to a different run_provenance.json (run or arm differs)")
    validation = (evaluation.get("roles") or {}).get("validation") or {}
    if validation.get("identity_sha256") != record["val_identity_sha256"]:
        raise AgreementStop("the evaluation's validation identity differs from the run's")


def compare_label(ctx, label: str, epoch: int, official: dict[str, Any], training: dict[str, Any]
                  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """The agreement judgement of one label: (shared row, private row)."""
    group = official["groups"]["validation"]
    official_videos = official["per_video"]["validation"]          # keyed by alias
    alias_of = ctx.alias_of
    gt_official, tp0_official, gt_training, tp0_training = set(), set(), set(), set()
    for identity in ctx.allow[geo.PURPOSE_PRED]:
        alias = alias_of[identity]
        o, t = official_videos.get(alias), training["per_video"].get(identity)
        if o is None or t is None or any(side.get(key) is None for side in (o, t)
                                          for key in ("tp0", "gt_positive_points")):
            # Either side, never read as "no TP0" (report 14.22-2).
            raise AgreementStop(f"{label}: a validation video lacks TP0 information")
        if int(o["gt_positive_points"]) > 0:
            gt_official.add(alias)
            if o["tp0"]:
                tp0_official.add(alias)
        if int(t["gt_positive_points"]) > 0:
            gt_training.add(alias)
            if t["tp0"]:
                tp0_training.add(alias)
    if gt_official != gt_training or int(training["n_videos_with_gt"]) != int(group["n_videos_with_gt"]):
        raise AgreementStop(f"{label}: the GT-positive videos differ between training and the official evaluation")
    ap_training, ap_official = training["ap"], group["ap"]
    defined = _finite(ap_training) and _finite(ap_official)
    ap_diff = (ap_training - ap_official) if defined else None
    ap_ok = defined and abs(ap_diff) <= AP_TOLERANCE
    sets_equal = tp0_training == tp0_official
    shared = {"label": label, "epoch": epoch, "ap_defined": defined, "ap_diff": ap_diff, "ap_within_tolerance": ap_ok,
              "tp0_sets_equal": sets_equal, "tp0_videos_training": len(tp0_training),
              "tp0_videos_official": len(tp0_official), "n_videos_with_gt": len(gt_official),
              "passed": bool(ap_ok and sets_equal)}
    private = {"label": label, "epoch": epoch, "ap_training": ap_training, "ap_official": ap_official,
               "tp0_training": sorted(tp0_training), "tp0_official": sorted(tp0_official)}
    return shared, private


# ---- run ------------------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    if args.arm not in ARM_LOSS:
        raise AgreementStop(f"--arm must be a or b; got {args.arm!r}")
    ctx = geo.load_context(args, coverage_path=None)
    geo.guard(ctx, ctx.validation, geo.PURPOSE_PRED)
    run_dir = Path(args.run_dir)
    provenance_path = run_dir / prov.RUN_PROVENANCE_NAME
    record = prov.load_run_provenance(provenance_path)
    run_provenance_sha256 = file_sha256(provenance_path)
    if record.get("manifest_sha256") != ctx.contract.manifest.sha256:
        raise AgreementStop("the run was trained under a different manifest")
    if (record.get("loss_spec") or {}).get("loss") != ARM_LOSS[args.arm]:
        raise AgreementStop(f"the run's loss is not arm {args.arm}'s")
    order = training_order(ctx, run_dir, record)
    history = load_history(run_dir)
    aux = load_aux(run_dir, record)
    targets = cmp.resolve_targets(aux, args.arm)     # the same targets the comparison reads
    aux_checked = aux.get("status") == "selected"

    rows, private_rows, officials = [], [], {}
    for label, (epoch, directory_label) in targets.items():
        sha256 = prov.checkpoint_entry(record, epoch)["sha256"]
        directory = Path(args.evaluation_root) / directory_label
        bind_evaluation(ctx, directory, epoch, sha256, run_provenance_sha256, record)
        training = training_values(history, epoch, order)
        if directory_label not in officials:
            officials[directory_label] = cmp.evaluate_label(ctx, args, label, directory, epoch, sha256,
                                                            groups=VALIDATION_ONLY)
        shared_row, private_row = compare_label(ctx, label, epoch, officials[directory_label], training)
        shared_row["role"] = "aux_best" if label.endswith("_best") else "fixed"
        shared_row["evaluation_label"] = directory_label
        rows.append(shared_row)
        private_rows.append(private_row)

    passed = all(r["passed"] for r in rows)
    shared = {
        "schema": SHARED_SCHEMA,
        "arm": args.arm,
        "rule": {"ap_abs_diff_max": AP_TOLERANCE, "tp0": "identical sets over GT-positive validation videos"},
        "labels": rows,
        "aux_best_status": aux.get("status"),
        "aux_best_check": "performed" if aux_checked else "not_performed",
        "all_targets_checked": aux_checked,
        "passed": passed,
        "git": {"dirty": geo.git_state()["dirty"]},
    }
    geo.write_private_json(Path(args.private_out_dir), f"s5_18_val_agreement_{args.arm}_DO_NOT_SHARE.json",
                           {"labels": private_rows, "alias_note": "aliases as in load_context"})
    geo.write_shared_json(Path(args.shared_json), shared)
    if not passed:
        print(f"agreement FAILED for arm {args.arm}: " + ", ".join(r["label"] for r in rows if not r["passed"]),
              file=sys.stderr)
        return 1
    if not aux_checked:
        print(f"agreement: fixed epochs agree for arm {args.arm}; auxiliary best not selected, so not checked")
        return 2
    print(f"agreement: every target agrees for arm {args.arm} ({len(rows)} labels)")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-18: training-time validation aggregation vs official evaluation.")
    parser.add_argument("--split_manifest", default=geo.DEFAULT_MANIFEST)
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument("--train_core_list", required=True)
    parser.add_argument("--validation_list", required=True)
    parser.add_argument("--train_sanity_list", required=True)
    parser.add_argument("--arm", required=True, choices=sorted(ARM_LOSS))
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--evaluation_root", required=True, help="holds one directory per label (a_e05, ...)")
    parser.add_argument("--private_out_dir", required=True)
    parser.add_argument("--shared_json", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (AgreementStop, cmp.ComparisonError, SplitContractError, InputContractError, IdentityError,
            prov.ProvenanceError, geo.PrivacyError, geo.GeometryContractError) as error:
        print(f"STOP ({error.__class__.__name__}): {geo.scrub(str(error))}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 -- the traceback may carry paths; keep it private
        target = geo.private_dir(Path(args.private_out_dir)) / "error_traceback_DO_NOT_SHARE.txt"
        target.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"STOP (unexpected {error.__class__.__name__}); traceback written to the private directory",
              file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
