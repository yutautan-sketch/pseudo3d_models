from __future__ import annotations

import csv
import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import compare_stage5_s5_18_arms as cmp  # noqa: E402
import evaluate_stage5_geometry as geo_cli  # noqa: E402
from checks.dummy import check_dummy_geometry_cli_guard as base  # noqa: E402  (synthetic world builders only)
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.utils import geometry_inputs as gi  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: the arm comparison (management document 7).
#
#   [1] the decision functions on hand-made inputs: improvement thresholds
#       (AP +0.005, recall +1.0 pt at 2 of 3 FPR levels, paired median > 0 and a
#       strict majority of wins), the adoption rule over the three fixed epochs,
#       TP0 / geometry required at every epoch, undefined -> undetermined_keep_ce,
#       geometry non-deterioration (common defined set, a video lost in B, empty
#       common set, presence precision / recall tolerances);
#   [2] end to end on a synthetic world: two arms' run records, S5-18-profile
#       evaluation directories for every label, geometry diagnose for the fixed
#       epochs, then the comparison; the shared JSON is aggregate-only and the
#       recorded decision equals the rule applied to the recorded components;
#   [3] refusals with nothing shared: a changed artifact, a missing geometry
#       coverage, a geometry record changed after generation, a missing label;
#   [4] target resolution (report 14.28-3 (a)): an auxiliary best at a fixed
#       epoch reuses that epoch's evaluation (no _best directory exists in [2]),
#       one at another epoch is read from its own _best directory, and that
#       directory missing is refused.
#
# numpy/h5py and git (the S5-17 synthetic world). No torch, no real data.
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
BEST_EPOCH = 10              # the auxiliary best at a fixed epoch: reuses a_e10 / b_e10
OTHER_BEST_EPOCH = 7         # an auxiliary best at a non-fixed epoch: its own _best directory


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


# ---- [1] decision functions ------------------------------------------------------------------------------


def group(ap, recalls, tp0, per_video):
    return {"groups": {"validation": {"ap": ap, "recall_at_fpr": dict(zip(cmp.FPR_KEYS, recalls)), "tp0_videos": tp0}},
            "per_video": {"validation": {f"v{i}": {"ap": a} for i, a in enumerate(per_video)}}}


OK_GEOMETRY = {"status": "not_deteriorated"}


def test_decision_functions() -> None:
    print("[1] decision functions")
    # Boundary values are chosen so that the float difference is on the intended side of the threshold:
    # 0.505 - 0.5 = 0.0050000000000000044 >= 0.005 and 0.51 - 0.5 = 0.010000000000000009 >= 0.01
    # (0.105 - 0.100 and 0.11 - 0.10 fall just below in float, so they would test rounding, not the rule).
    a = group(0.500, [0.50, 0.50, 0.50], 1, [0.1, 0.2, 0.3, 0.4])
    better = group(0.505, [0.51, 0.51, 0.50], 1, [0.2, 0.3, 0.4, 0.3])
    c = cmp.epoch_components(a, better, OK_GEOMETRY)
    check(c["improved"] and abs(c["ap_diff"] - 0.005) < 1e-12, "AP +0.005, recall +1 pt at 2 levels, 3/4 wins: improved")
    c = cmp.epoch_components(a, group(0.505, [0.51, 0.505, 0.50], 1, [0.2, 0.3, 0.4, 0.3]), OK_GEOMETRY)
    check(not c["improved"] and c["recall_levels_improved"] == 1, "recall improved at one level only: not improved")
    c = cmp.epoch_components(a, group(0.504, [0.51, 0.51, 0.50], 1, [0.2, 0.3, 0.4, 0.3]), OK_GEOMETRY)
    check(not c["improved"], "AP +0.004: not improved")
    c = cmp.epoch_components(a, group(0.6, [0.6, 0.6, 0.6], 1, [0.2, 0.3, 0.2, 0.3]), OK_GEOMETRY)
    check(not c["improved"] and c["paired"]["wins_b"] == 2 and c["ap_diff"] > 0.005 and c["recall_levels_improved"] == 3,
          "AP and recall improved but 2 of 4 wins is not a strict majority: not improved")
    c = cmp.epoch_components(a, group(0.2, [None, 0.4, 0.5], 1, [0.2, 0.3, 0.4, 0.5]), OK_GEOMETRY)
    check("recall at FPR 0.01" in c["undefined"], "an undefined recall is reported as undefined")
    p = cmp.paired_ap({"v0": {"ap": 0.1}, "v1": {"ap": None}}, {"v0": {"ap": 0.3}, "v1": {"ap": None}})
    check(p["n_evaluable"] == 1 and p["n_undefined"] == 1 and p["wins_b"] == 1, "videos without AP are excluded and counted")

    def comp(improved, ap_diff, tp0_ok=True, geometry="not_deteriorated", undefined=()):
        return {"improved": improved, "ap_diff": ap_diff, "tp0": {"not_increased": tp0_ok},
                "geometry": {"status": geometry}, "undefined": list(undefined)}

    good = {5: comp(True, 0.01), 10: comp(True, 0.01), 20: comp(False, -0.004)}
    check(cmp.decide(good)["decision"] == "adopt_dice", "2 improved epochs, the third above -0.005: adopt")
    check(cmp.decide(good)["s5_19_base_loss"] == "ce_dice", "adoption sets the S5-19 base loss to ce_dice")
    check(cmp.decide({**good, 20: comp(False, -0.005)})["decision"] == "keep_ce", "the third at exactly -0.005: keep CE")
    check(cmp.decide({**good, 10: comp(False, 0.02)})["decision"] == "keep_ce", "1 improved epoch: keep CE")
    check(cmp.decide({**good, 20: comp(False, 0.0, tp0_ok=False)})["decision"] == "keep_ce",
          "TP0 increased at any epoch: keep CE")
    check(cmp.decide({**good, 5: comp(True, 0.01, geometry="deteriorated")})["decision"] == "keep_ce",
          "geometry deteriorated at an improved epoch: keep CE")
    undetermined = cmp.decide({**good, 20: comp(False, None, undefined=["pooled AP"])})
    check(undetermined["decision"] == "undetermined_keep_ce" and undetermined["s5_19_base_loss"] == "cross_entropy",
          "an undefined required metric: undetermined, CE kept")

    ga = {"presence": {"tp": 80, "fp": 20, "fn": 20, "tn": 0}, "abs_error": {"v0": 0.10, "v1": 0.20, "v2": None}}
    gb = {"presence": {"tp": 80, "fp": 20, "fn": 20, "tn": 0}, "abs_error": {"v0": 0.15, "v1": 0.25, "v2": 0.9}}
    r = cmp.geometry_non_deterioration(ga, gb)
    check(r["status"] == "not_deteriorated" and r["n_common_defined"] == 2,
          "median increase 0.05 exactly on the common set: not deteriorated (B-only video ignored)")
    r = cmp.geometry_non_deterioration(ga, {**gb, "abs_error": {"v0": 0.17, "v1": 0.25, "v2": None}})
    check(r["status"] == "deteriorated", "median increase 0.06: deteriorated")
    r = cmp.geometry_non_deterioration(ga, {**gb, "abs_error": {"v0": 0.10, "v1": None, "v2": None}})
    check(r["status"] == "deteriorated" and r["n_lost_in_b"] == 1, "a video defined in A, undefined in B: deteriorated")
    r = cmp.geometry_non_deterioration({**ga, "abs_error": {"v0": None}}, {**gb, "abs_error": {"v0": None}})
    check(r["status"] == "undetermined", "no common defined video: undetermined, not 0")
    r = cmp.geometry_non_deterioration(ga, {**gb, "presence": {"tp": 80, "fp": 25, "fn": 20, "tn": 0}})
    check(r["status"] == "deteriorated", "presence precision drop > 0.02: deteriorated")


# ---- [2] end to end ---------------------------------------------------------------------------------------


def prediction(arrays, seed: int, degraded: bool) -> dict:
    """base.prediction with the same 0.5 labels in both arms; only where the false positives rank differs.

    The degraded arm puts its false positives at the top (0.99, above every GT point), the other just above
    0.5 (below every GT point), so the other arm's AP is higher while the labels -- and therefore P0 geometry
    and TP0 -- are identical.
    """
    pred = base.prediction(arrays, seed)
    prob = pred["prob_femur"].astype(np.float32)
    false_positive = pred["pred_label"].astype(bool) & (arrays["point_label"] == 0)
    prob[false_positive] = np.float32(0.99 if degraded else 0.51)
    pred["prob_femur"] = prob
    return pred


def write_evaluation(world, directory: Path, checkpoint: Path, epoch: int, *, degraded: bool) -> None:
    rows, window_rows = [], []
    for split, ids in (("train_sanity", base.SANITY_IDS), ("validation", base.VAL_IDS)):
        for k, identity in enumerate(ids):
            pred = prediction(world.arrays, 700 + 10 * epoch + k, degraded)
            target = directory / "predictions" / split / f"{identity}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **pred)
            counts = gi.confusion_counts(world.arrays["point_label"].astype(np.int64), world.arrays["valid_mask"],
                                         pred["pred_label"].astype(bool))
            rows.append({"checkpoint": checkpoint.stem, "split": split, "video_name": identity,
                         "h5_path": str(world.teacher[identity]), **counts})
            window_rows.append({"checkpoint": checkpoint.stem, "split": split, "video_name": identity, **counts})
    (directory / "summary.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "checkpoint_epoch": epoch,
        "selected_train_files": [str(world.teacher[i]) for i in base.SANITY_IDS],
        "validation_files": [str(world.teacher[i]) for i in base.VAL_IDS],
        "window_size_frames": 16, "window_stride_frames": 8, "include_tail_window": True}), encoding="utf-8")
    for name, table in (("h5_metrics.csv", rows), ("window_metrics.csv", window_rows)):
        with (directory / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    manifest = world.pins.parent / "manifest.json"
    prov.write_evaluation_records(
        directory, checkpoint_epoch=epoch, checkpoint_sha256=file_sha256(checkpoint),
        checkpoint_file_name=checkpoint.name, run_provenance_sha256="1" * 64, split_manifest="synthetic",
        manifest_sha256=file_sha256(manifest),
        train_core_identity_sha256=list_identity_sha256([world.teacher[i] for i in base.TRAIN_IDS]),
        validation_identity_sha256=list_identity_sha256([world.teacher[i] for i in base.VAL_IDS]),
        val_ids=base.VAL_IDS, sanity_ids=base.SANITY_IDS, sanity_list_sha256=file_sha256(world.sanity_list),
        window=(16, 8, True), git={"head": "synthetic", "dirty": False}, producer="synthetic S5-18 evaluator")


def build_arms(world, root: Path) -> dict:
    layout = {}
    for arm, degraded in (("a", True), ("b", False)):
        run_dir = root / f"run_{arm}"
        run_dir.mkdir(parents=True)
        record = prov.build_run_provenance(split_manifest="synthetic", manifest_sha256="1" * 64,
                                           train_identity_sha256="2" * 64, val_identity_sha256="3" * 64,
                                           init_checkpoint_sha256=None, config={}, loss_spec={"loss": arm},
                                           git={"head": "x", "dirty": False})
        for epoch in sorted({*cmp.FIXED_EPOCHS, OTHER_BEST_EPOCH}):
            path = run_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            path.write_bytes(f"arm {arm} epoch {epoch}".encode())
            prov.record_checkpoint(record, path, epoch=epoch)
        prov.write_private_json(run_dir / prov.RUN_PROVENANCE_NAME, record)
        (run_dir / "aux_best_selection.json").write_text(json.dumps({"status": "selected", "epoch": BEST_EPOCH,
                                                                     "ap": 0.1}), encoding="utf-8")
        eval_root = root / f"eval_{arm}"
        geometry_private = root / f"geometry_{arm}"
        labels = {f"{arm}_e{e:02d}": e for e in cmp.FIXED_EPOCHS}
        labels[f"{arm}_e{OTHER_BEST_EPOCH:02d}_best"] = OTHER_BEST_EPOCH   # used only in [4]
        for label, epoch in labels.items():
            directory = eval_root / label
            directory.mkdir(parents=True)
            checkpoint = run_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            write_evaluation(world, directory, checkpoint, epoch, degraded=degraded)
            if label.endswith("_best"):
                continue
            code = geo_cli.main(["diagnose", *world.common(), "--intermediate_root", str(world.root / "inter"),
                                 "--intermediate_suffix", base.INTER_SUFFIX, "--evaluation_dir", str(directory),
                                 "--checkpoint_label", label, "--expected_epoch", str(epoch),
                                 "--expected_checkpoint_sha256", file_sha256(checkpoint), "--coordinate_mode", "pixel",
                                 "--private_out_dir", str(geometry_private),
                                 "--shared_json", str(root / "geometry_shared" / f"{label}.json"),
                                 "--min_validation_evaluable", "1"])
            check(code == 0, f"geometry diagnose for {label} completes")
        layout[arm] = {"run": run_dir, "eval": eval_root, "geometry": geometry_private}
    return layout


def compare_args(world, layout, root: Path, name: str) -> list[str]:
    return [*world.common(), "--run_a", str(layout["a"]["run"]), "--run_b", str(layout["b"]["run"]),
            "--evaluation_root_a", str(layout["a"]["eval"]), "--evaluation_root_b", str(layout["b"]["eval"]),
            "--geometry_private_a", str(layout["a"]["geometry"]), "--geometry_private_b", str(layout["b"]["geometry"]),
            "--private_out_dir", str(root / f"private_{name}"), "--shared_json", str(root / f"{name}.json")]


def test_end_to_end(world, root: Path) -> dict:
    print("[2] end to end")
    layout = build_arms(world, root)
    code = cmp.main(compare_args(world, layout, root, "comparison"))
    check(code == 0, "the comparison completes")
    shared_path = root / "comparison.json"
    if not shared_path.is_file():
        return layout
    text = shared_path.read_text(encoding="utf-8")
    shared = json.loads(text)
    check(not contains_video_identity(text) and str(world.root) not in text and str(root) not in text,
          "the shared JSON carries no identity and no path")
    check(set(shared["labels"]) == {"a_e05", "a_e10", "a_e20", "b_e05", "b_e10", "b_e20",
                                    f"a_e{BEST_EPOCH:02d}_best", f"b_e{BEST_EPOCH:02d}_best"}, "every label compared")
    check("per_video" not in text, "no per-video table in the shared JSON")
    for epoch in cmp.FIXED_EPOCHS:
        c = shared["fixed_epochs"][str(epoch)]
        va, vb = shared["labels"][f"a_e{epoch:02d}"]["groups"]["validation"], shared["labels"][f"b_e{epoch:02d}"]["groups"]["validation"]
        check(abs(c["ap_diff"] - (vb["ap"] - va["ap"])) < 1e-15, f"epoch {epoch}: AP difference = B - A")
        check(c["geometry"]["status"] == "not_deteriorated" and c["geometry"]["n_lost_in_b"] == 0,
              f"epoch {epoch}: same 0.5 labels -> geometry not deteriorated")
        check(c["tp0"]["a"] == c["tp0"]["b"], f"epoch {epoch}: same labels -> same TP0")
        check(vb["ap"] > va["ap"], f"epoch {epoch}: the better-ranked arm has the higher AP")
    recomputed = cmp.decide({int(e): c for e, c in shared["fixed_epochs"].items()})
    check(recomputed["decision"] == shared["decision"]["decision"], "the recorded decision equals the rule")
    check(shared["auxiliary_best"]["status"] == "compared" and shared["auxiliary_best"]["ap_diff"] is not None,
          "the auxiliary best is compared beside the decision")
    for arm in ("a", "b"):
        best = shared["labels"][f"{arm}_e{BEST_EPOCH:02d}_best"]
        fixed = shared["labels"][f"{arm}_e{BEST_EPOCH:02d}"]
        check(not (layout[arm]["eval"] / f"{arm}_e{BEST_EPOCH:02d}_best").exists()
              and best["evaluation_label"] == f"{arm}_e{BEST_EPOCH:02d}" and best["groups"] == fixed["groups"]
              and best["provenance"] == fixed["provenance"],
              f"arm {arm}: the auxiliary best at fixed epoch {BEST_EPOCH} is reported under its own label, "
              "from the fixed evaluation (no separate directory)")
    private = root / "private_comparison" / "s5_18_comparison_DO_NOT_SHARE.json"
    check(private.is_file() and stat.S_IMODE(os.stat(private).st_mode) == 0o600, "private record written 0600")
    return layout


def test_refusals(world, layout, root: Path) -> None:
    print("[3] refusals")

    def refused(label: str, mutate, restore) -> None:
        mutate()
        try:
            code = cmp.main(compare_args(world, layout, root, f"refused_{label.replace(' ', '_')}"))
        finally:
            restore()
        check(code == 2, f"refused: {label}")
        check(not (root / f"refused_{label.replace(' ', '_')}.json").exists(), f"{label}: nothing shared")

    metrics = layout["b"]["eval"] / "b_e10" / "h5_metrics.csv"
    original = metrics.read_bytes()
    refused("a changed artifact", lambda: metrics.write_bytes(original + b"\n"), lambda: metrics.write_bytes(original))
    coverage = layout["a"]["geometry"] / geo_cli.geometry_coverage_name("a_e05")
    moved = coverage.with_suffix(".moved")
    refused("a missing geometry coverage", lambda: coverage.rename(moved), lambda: moved.rename(coverage))
    record = layout["a"]["geometry"] / "geometry_diagnosis_a_e20_DO_NOT_SHARE.json"
    kept = record.read_bytes()
    refused("a geometry record changed after generation", lambda: record.write_bytes(kept + b" "),
            lambda: record.write_bytes(kept))
    label_dir = layout["a"]["eval"] / "a_e05"
    hidden = label_dir.with_name("hidden_a_e05")
    refused("a missing label", lambda: label_dir.rename(hidden), lambda: hidden.rename(label_dir))


def test_target_resolution(world, layout, root: Path) -> None:
    print("[4] target resolution")
    check(cmp.resolve_targets({"status": "selected", "epoch": 20}, "a")["a_e20_best"] == (20, "a_e20"),
          "resolve: an auxiliary best at a fixed epoch maps to the fixed directory")
    check(cmp.resolve_targets({"status": "selected", "epoch": 7}, "b")["b_e07_best"] == (7, "b_e07_best"),
          "resolve: an auxiliary best at another epoch keeps its own directory")
    check(set(cmp.resolve_targets({"status": "not_selected"}, "a")) == {"a_e05", "a_e10", "a_e20"},
          "resolve: no auxiliary best when none was selected")
    kept = {arm: (layout[arm]["run"] / "aux_best_selection.json").read_bytes() for arm in ("a", "b")}
    try:
        for arm in ("a", "b"):
            (layout[arm]["run"] / "aux_best_selection.json").write_text(json.dumps({
                "status": "selected", "epoch": OTHER_BEST_EPOCH, "ap": 0.1}), encoding="utf-8")
        code = cmp.main(compare_args(world, layout, root, "other_best"))
        shared = json.loads((root / "other_best.json").read_text(encoding="utf-8")) if code == 0 else {}
        labels = shared.get("labels", {})
        check(code == 0 and all(labels.get(f"{arm}_e{OTHER_BEST_EPOCH:02d}_best", {}).get("evaluation_label")
                                == f"{arm}_e{OTHER_BEST_EPOCH:02d}_best" for arm in ("a", "b")),
              "an auxiliary best at a non-fixed epoch is read from its own directory")
        hidden_from = layout["b"]["eval"] / f"b_e{OTHER_BEST_EPOCH:02d}_best"
        hidden_to = hidden_from.with_name("hidden_best")
        hidden_from.rename(hidden_to)
        try:
            code = cmp.main(compare_args(world, layout, root, "other_best_missing"))
        finally:
            hidden_to.rename(hidden_from)
        check(code == 2 and not (root / "other_best_missing.json").exists(),
              "refused: the non-fixed auxiliary best's own directory missing (nothing shared)")
    finally:
        for arm in ("a", "b"):
            (layout[arm]["run"] / "aux_best_selection.json").write_bytes(kept[arm])


def main() -> int:
    test_decision_functions()
    with tempfile.TemporaryDirectory(prefix="s5_18_compare_") as tmp:
        root = Path(tmp)
        world = base.World(root / "world")
        layout = test_end_to_end(world, root)
        if layout:
            test_refusals(world, layout, root)
            test_target_resolution(world, layout, root)
    checks = CHECKS + base.CHECKS
    failures = FAILURES + base.FAILURES
    print(f"checks: {checks}, failures: {len(failures)}")
    if failures:
        return 1
    print("All S5-18 comparison checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
