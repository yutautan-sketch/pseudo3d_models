from __future__ import annotations

import csv
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import compare_stage5_s5_18_arms as cmp  # noqa: E402
import evaluate_stage5_geometry as geo  # noqa: E402
from checks.dummy import check_dummy_geometry_cli_guard as base  # noqa: E402  (synthetic world builders only)
from checks.real_h5 import check_stage5_s5_18_val_agreement as ag  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.utils import geometry_inputs as gi  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18: the T-plan agreement check of one run (report 14.23.2 / 14.25).
#
#   [1] the judgement on hand-made values: agreement, |AP diff| exactly 1e-4
#       (passes) and the next float above (fails), TP0 sets with the same count
#       but different members, a difference on a GT-negative video only
#       (ignored), an undefined AP, GT-positive status that differs, missing
#       TP0 information;
#   [2] end to end on the S5-17 synthetic world: one run's records, history
#       and evaluation directories; the check passes, the shared JSON is
#       aggregate-only, and no sanity3 teacher H5 or prediction NPZ is opened
#       (the comparison's default still opens them: positive control);
#   [3] stops and failures: val_files.txt reordered between two videos of the
#       same TP0 status (the metrics alone would agree), the same with
#       run_provenance.json rewritten to match, run_provenance.json changed
#       after the evaluations, per_video_tp indices missing / out of range,
#       checkpoint hash / epoch, wrong arm, the evaluation's validation
#       identity, a missing epoch in history, an AP difference above 1e-4, a
#       TP0 set difference, an undefined AP, the auxiliary best not selected
#       (exit 2) and not selected with a fixed-epoch failure (exit 1), a
#       missing aux_best_selection.json;
#   [4] report 14.28: a per_video_tp index duplicated in the raw JSON text (a
#       plain json.loads would keep the last value and pass every key check)
#       stops before any comparison; an auxiliary best at a fixed epoch reuses
#       that epoch's evaluation, is still reported and judged under its own
#       label, and fails with it.
#
# numpy/h5py and git (the S5-17 synthetic world). No torch, no real data.
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
ARM = "a"
BEST_EPOCH = 7                            # the auxiliary best at a non-fixed epoch: its own _best directory
FIXED_BEST_EPOCH = 10                     # [4]: an auxiliary best at a fixed epoch reuses a_e10
TP0_VIDEO = base.VAL_IDS[0]               # no TP at 0.5 in every epoch; the other two videos have TPs


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


# ---- [1] judgement on hand-made values -------------------------------------------------------------------


def stub_ctx() -> SimpleNamespace:
    ids = ["v0", "v1", "v2", "v3"]
    return SimpleNamespace(alias_of={i: f"alias_{i}" for i in ids}, allow={geo.PURPOSE_PRED: set(ids)})


def official(ap, rows: dict[str, tuple[int, bool]]) -> dict:
    per_video = {f"alias_{i}": {"gt_positive_points": g, "tp0": t, "tp": 0 if t else 5} for i, (g, t) in rows.items()}
    return {"groups": {"validation": {"ap": ap, "n_videos_with_gt": sum(1 for g, _ in rows.values() if g > 0)}},
            "per_video": {"validation": per_video}}


def training(ap, rows: dict[str, tuple[int, bool]], tp_override: dict[str, int] | None = None) -> dict:
    per_video = {i: {"gt_positive_points": g, "tp0": t, "tp": (tp_override or {}).get(i, 0 if t else 5)}
                 for i, (g, t) in rows.items()}
    return {"ap": ap, "n_videos_with_gt": sum(1 for g, _ in rows.values() if g > 0), "per_video": per_video}


def stops(fn, label: str) -> None:
    try:
        fn()
    except ag.AgreementStop:
        check(True, label)
        return
    check(False, label)


def test_judgement() -> None:
    print("[1] judgement")
    ctx = stub_ctx()
    rows = {"v0": (10, True), "v1": (10, False), "v2": (10, False), "v3": (0, False)}
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.5, rows), training(0.5, rows))
    check(shared["passed"] and shared["ap_diff"] == 0.0 and shared["tp0_sets_equal"], "identical values agree")
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.0, rows), training(1e-4, rows))
    check(shared["passed"] and shared["ap_diff"] == 1e-4, "|AP diff| exactly 1e-4 passes (<=, unrounded)")
    above = float(np.nextafter(1e-4, 1.0))
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.0, rows), training(above, rows))
    check(not shared["passed"] and not shared["ap_within_tolerance"], "the next float above 1e-4 fails")
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.5, rows), training(0.5 + 2e-4, rows))
    check(not shared["passed"], "AP training above official by 2e-4 fails")
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.5 + 2e-4, rows), training(0.5, rows))
    check(not shared["passed"], "AP official above training by 2e-4 fails (absolute difference)")
    moved = {**rows, "v0": (10, False), "v1": (10, True)}
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.5, rows), training(0.5, moved))
    check(not shared["passed"] and not shared["tp0_sets_equal"]
          and shared["tp0_videos_training"] == shared["tp0_videos_official"] == 1,
          "same TP0 count, different videos: the sets differ and the label fails")
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.5, rows), training(0.5, rows, tp_override={"v3": 7}))
    check(shared["passed"] and shared["n_videos_with_gt"] == 3,
          "a difference on a GT-negative video only is outside the TP0 comparison")
    shared, _ = ag.compare_label(ctx, "x", 5, official(None, rows), training(0.5, rows))
    check(not shared["passed"] and not shared["ap_defined"] and shared["ap_diff"] is None,
          "an undefined official AP fails, never passes")
    shared, _ = ag.compare_label(ctx, "x", 5, official(0.5, rows), training(float("nan"), rows))
    check(not shared["passed"] and not shared["ap_defined"], "a non-finite training AP fails")
    stops(lambda: ag.compare_label(ctx, "x", 5, official(0.5, rows), training(0.5, {**rows, "v3": (4, False)})),
          "GT-positive status that differs between the sides stops")
    broken = training(0.5, rows)
    broken["per_video"]["v2"]["tp0"] = None
    stops(lambda: ag.compare_label(ctx, "x", 5, official(0.5, rows), broken), "missing training TP0 information stops")
    broken_official = official(0.5, rows)
    broken_official["per_video"]["validation"]["alias_v2"]["tp0"] = None
    stops(lambda: ag.compare_label(ctx, "x", 5, broken_official, training(0.5, rows)),
          "missing official TP0 information stops")
    lacking = training(0.5, rows)
    del lacking["per_video"]["v1"]
    stops(lambda: ag.compare_label(ctx, "x", 5, official(0.5, rows), lacking), "a video missing on one side stops")


# ---- [2] the synthetic run --------------------------------------------------------------------------------


def prediction(arrays, seed: int, tp0: bool) -> dict:
    pred = base.prediction(arrays, seed)
    if tp0:
        gt = arrays["point_label"] == 1
        pred["pred_label"] = np.where(gt, 0, pred["pred_label"]).astype(np.uint8)
        pred["prob_femur"] = np.where(gt, np.float32(0.3), pred["prob_femur"]).astype(np.float32)
    return pred


def write_evaluation(world, directory: Path, checkpoint: Path, epoch: int, run_provenance_sha256: str) -> None:
    rows, window_rows = [], []
    for split, ids in (("train_sanity", base.SANITY_IDS), ("validation", base.VAL_IDS)):
        for k, identity in enumerate(ids):
            pred = prediction(world.arrays, 900 + 10 * epoch + k, tp0=(identity == TP0_VIDEO))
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
        checkpoint_file_name=checkpoint.name, run_provenance_sha256=run_provenance_sha256, split_manifest="synthetic",
        manifest_sha256=file_sha256(manifest),
        train_core_identity_sha256=list_identity_sha256([world.teacher[i] for i in base.TRAIN_IDS]),
        validation_identity_sha256=list_identity_sha256([world.teacher[i] for i in base.VAL_IDS]),
        val_ids=base.VAL_IDS, sanity_ids=base.SANITY_IDS, sanity_list_sha256=file_sha256(world.sanity_list),
        window=(16, 8, True), git={"head": "synthetic", "dirty": False}, producer="synthetic S5-18 evaluator")


def context(world):
    args = SimpleNamespace(split_manifest="synthetic", split_contract_pins=str(world.pins),
                           train_core_list=str(world.train_list), validation_list=str(world.val_list),
                           train_sanity_list=str(world.sanity_list))
    return geo.load_context(args, coverage_path=None), args


def build_run(world, root: Path) -> dict:
    run_dir = root / "run_a"
    run_dir.mkdir(parents=True)
    val_paths = [world.teacher[i] for i in base.VAL_IDS]
    (run_dir / ag.VAL_FILES_NAME).write_text("".join(f"{p}\n" for p in val_paths), encoding="utf-8")
    manifest = world.pins.parent / "manifest.json"
    record = prov.build_run_provenance(split_manifest="synthetic", manifest_sha256=file_sha256(manifest),
                                       train_identity_sha256=list_identity_sha256([world.teacher[i] for i in base.TRAIN_IDS]),
                                       val_identity_sha256=list_identity_sha256(val_paths), init_checkpoint_sha256=None,
                                       config={}, loss_spec={"loss": "cross_entropy"}, git={"head": "x", "dirty": False})
    epochs = sorted(set(cmp.FIXED_EPOCHS) | {BEST_EPOCH})
    for epoch in range(1, 21):
        path = run_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        path.write_bytes(f"arm a epoch {epoch}".encode())
        prov.record_checkpoint(record, path, epoch=epoch)
    best_sha = prov.checkpoint_entry(record, BEST_EPOCH)["sha256"]
    (run_dir / "aux_best_selection.json").write_text(json.dumps({
        "status": "selected", "epoch": BEST_EPOCH, "ap": 0.9, "checkpoint_sha256": best_sha}), encoding="utf-8")
    provenance_path = run_dir / prov.RUN_PROVENANCE_NAME
    prov.write_private_json(provenance_path, record)
    run_sha = file_sha256(provenance_path)

    eval_root = root / "eval_a"
    labels = {f"{ARM}_e{e:02d}": e for e in cmp.FIXED_EPOCHS}
    labels[f"{ARM}_e{BEST_EPOCH:02d}_best"] = BEST_EPOCH
    for label, epoch in labels.items():
        directory = eval_root / label
        directory.mkdir(parents=True)
        write_evaluation(world, directory, run_dir / f"checkpoint_epoch_{epoch:04d}.pt", epoch, run_sha)

    # history: the training-side aggregation, made equal to the official values (keyed by h5_index).
    ctx, args = context(world)
    identity_of_alias = {a: i for i, a in ctx.alias_of.items()}
    history = []
    for epoch in range(1, 21):
        aggregated = None
        if epoch in epochs:
            sha = prov.checkpoint_entry(record, epoch)["sha256"]
            label = f"{ARM}_e{epoch:02d}" if epoch in cmp.FIXED_EPOCHS else f"{ARM}_e{epoch:02d}_best"
            off = cmp.evaluate_label(ctx, args, label, eval_root / label, epoch, sha, groups=ag.VALIDATION_ONLY)
            by_identity = {identity_of_alias[a]: r for a, r in off["per_video"]["validation"].items()}
            aggregated = {
                "n_videos": len(base.VAL_IDS), "n_windows": 6,
                "n_videos_with_gt": off["groups"]["validation"]["n_videos_with_gt"],
                "tp0_videos": off["groups"]["validation"]["tp0_videos"], "ap": off["groups"]["validation"]["ap"],
                "per_video_tp": {str(k): {"gt_positive_points": by_identity[i]["gt_positive_points"],
                                          "tp": by_identity[i]["tp"], "tp0": by_identity[i]["tp0"]}
                                 for k, i in enumerate(base.VAL_IDS)},
            }
        history.append({"epoch": epoch, "train": {}, "val": {"aggregated": aggregated} if aggregated else {}})
    (run_dir / ag.HISTORY_NAME).write_text(json.dumps(history), encoding="utf-8")
    return {"run": run_dir, "eval": eval_root, "ctx": ctx, "args": args}


def agreement_args(world, layout, root: Path, name: str, arm: str = ARM) -> list[str]:
    return [*world.common(), "--arm", arm, "--run_dir", str(layout["run"]), "--evaluation_root", str(layout["eval"]),
            "--private_out_dir", str(root / f"private_{name}"), "--shared_json", str(root / f"{name}.json")]


class ReadMonitor:
    """Records the teacher H5 and prediction NPZ reads of the comparison module."""

    def __init__(self, world) -> None:
        self.world = world
        self.teacher_paths: list[str] = []
        self.prediction_splits: list[str] = []

    def __enter__(self):
        self._arrays, self._attrs, self._pred = cmp.read_teacher_arrays, cmp.read_teacher_attrs, geo.load_prediction

        def arrays(path, *a, **k):
            self.teacher_paths.append(str(path))
            return self._arrays(path, *a, **k)

        def attrs(path, *a, **k):
            self.teacher_paths.append(str(path))
            return self._attrs(path, *a, **k)

        def pred(lctx, run, video, split, purpose):
            self.prediction_splits.append(split)
            return self._pred(lctx, run, video, split, purpose)

        cmp.read_teacher_arrays, cmp.read_teacher_attrs, geo.load_prediction = arrays, attrs, pred
        return self

    def __exit__(self, *exc) -> None:
        cmp.read_teacher_arrays, cmp.read_teacher_attrs, geo.load_prediction = self._arrays, self._attrs, self._pred

    def sanity_read(self) -> bool:
        sanity = {str(self.world.teacher[i]) for i in base.SANITY_IDS}
        return bool(sanity & set(self.teacher_paths)) or "train_sanity" in self.prediction_splits


def test_end_to_end(world, root: Path) -> dict:
    print("[2] end to end")
    layout = build_run(world, root)
    with ReadMonitor(world) as monitor:
        code = ag.main(agreement_args(world, layout, root, "agreement"))
    check(code == 0, "the agreement check passes on agreeing values")
    check(not monitor.sanity_read() and monitor.teacher_paths and set(monitor.prediction_splits) == {"validation"},
          "only validation teacher H5 and predictions were opened (no sanity3)")
    with ReadMonitor(world) as control:
        label = f"{ARM}_e05"
        cmp.evaluate_label(layout["ctx"], layout["args"], label, layout["eval"] / label, 5,
                           prov.checkpoint_entry(prov.load_run_provenance(layout["run"] / prov.RUN_PROVENANCE_NAME),
                                                 5)["sha256"])
    check(control.sanity_read(), "positive control: the comparison's default still opens sanity3")
    shared_path = root / "agreement.json"
    if not shared_path.is_file():
        check(False, "the shared JSON is written")
        return layout
    text = shared_path.read_text(encoding="utf-8")
    shared = json.loads(text)
    check(not contains_video_identity(text) and str(world.root) not in text and str(root) not in text,
          "the shared JSON carries no identity and no path")
    check("alias" not in text and "per_video" not in text, "no per-video values or aliases in the shared JSON")
    check([r["label"] for r in shared["labels"]] == ["a_e05", "a_e10", "a_e20", f"a_e{BEST_EPOCH:02d}_best"],
          "the fixed epochs and the auxiliary best are all checked")
    check(shared["all_targets_checked"] and shared["aux_best_check"] == "performed" and shared["passed"],
          "every target checked and agreeing")
    check(all(r["tp0_videos_training"] == r["tp0_videos_official"] == 1 for r in shared["labels"]),
          "the synthetic TP0 video is seen on both sides")
    private = root / "private_agreement" / f"s5_18_val_agreement_{ARM}_DO_NOT_SHARE.json"
    check(private.is_file() and stat.S_IMODE(os.stat(private).st_mode) == 0o600, "private record written 0600")
    return layout


# ---- [3] stops and failures ------------------------------------------------------------------------------


def run_case(world, layout, root: Path, name: str, mutate, restore, *, arm: str = ARM) -> tuple[int, dict | None]:
    mutate()
    try:
        code = ag.main(agreement_args(world, layout, root, name, arm))
    finally:
        restore()
    path = root / f"{name}.json"
    return code, (json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None)


def file_swap(path: Path, new: bytes):
    kept = path.read_bytes()
    return (lambda: path.write_bytes(new)), (lambda: path.write_bytes(kept))


def history_edit(layout, edit):
    path = layout["run"] / ag.HISTORY_NAME
    rows = json.loads(path.read_text(encoding="utf-8"))
    edit({r["epoch"]: r for r in rows})
    return file_swap(path, json.dumps(rows).encode())


def stopped(world, layout, root, name, mutate, restore, label, **kw) -> None:
    code, shared = run_case(world, layout, root, name, mutate, restore, **kw)
    check(code == 1 and shared is None, f"stopped, nothing shared: {label}")


def test_stops_and_failures(world, layout, root: Path) -> None:
    print("[3] stops and failures")
    run_dir = layout["run"]
    val_files = run_dir / ag.VAL_FILES_NAME
    lines = val_files.read_text(encoding="utf-8").splitlines()
    swapped = [lines[0], lines[2], lines[1]]                    # two non-TP0 videos change places
    swapped_paths = [Path(p) for p in swapped]

    # The metrics alone would not notice the swap: both videos have TP0 False and AP is pooled.
    record = prov.load_run_provenance(run_dir / prov.RUN_PROVENANCE_NAME)
    history = ag.load_history(run_dir)
    swapped_order = [geo.single_identity(p.name, what="x") for p in swapped_paths]
    epoch = cmp.FIXED_EPOCHS[0]
    official = cmp.evaluate_label(layout["ctx"], layout["args"], f"{ARM}_e{epoch:02d}", layout["eval"] / f"{ARM}_e{epoch:02d}",
                                  epoch, prov.checkpoint_entry(record, epoch)["sha256"], groups=ag.VALIDATION_ONLY)
    shared_row, _ = ag.compare_label(layout["ctx"], "x", epoch, official,
                                     ag.training_values(history, epoch, swapped_order))
    check(shared_row["passed"], "precondition: with the swapped order the metric comparison alone would agree")
    mutate, restore = file_swap(val_files, ("\n".join(swapped) + "\n").encode())
    stopped(world, layout, root, "swap", mutate, restore, "val_files.txt reordered (same TP0 status)")

    provenance_path = run_dir / prov.RUN_PROVENANCE_NAME
    rewritten = dict(record, val_identity_sha256=list_identity_sha256(swapped_paths))
    m1, r1 = file_swap(val_files, ("\n".join(swapped) + "\n").encode())
    m2, r2 = file_swap(provenance_path, (json.dumps(rewritten, indent=2) + "\n").encode())
    stopped(world, layout, root, "swap_and_rewrite", lambda: (m1(), m2()), lambda: (r1(), r2()),
            "val_files.txt reordered and run_provenance.json rewritten to match")
    benign = dict(record, created_utc="2000-01-01T00:00:00Z")
    mutate, restore = file_swap(provenance_path, (json.dumps(benign, indent=2) + "\n").encode())
    stopped(world, layout, root, "provenance_changed", mutate, restore,
            "run_provenance.json changed after the evaluations (run_provenance_sha256 differs)")
    # The evaluation of epoch 20 bound to something else: each field changed alone in its own record.
    evaluation_record = layout["eval"] / f"{ARM}_e20" / prov.EVALUATION_PROVENANCE_NAME

    def evaluation_edit(edit):
        payload = json.loads(evaluation_record.read_text(encoding="utf-8"))
        edit(payload)
        return file_swap(evaluation_record, json.dumps(payload).encode())

    for name, edit, label in (
        ("checkpoint_sha", lambda p: p["checkpoint"].update(sha256="0" * 64), "a checkpoint SHA-256 that differs"),
        ("checkpoint_epoch", lambda p: p["checkpoint"].update(epoch=19), "a checkpoint epoch that differs"),
        ("other_run", lambda p: p.update(run_provenance_sha256="0" * 64),
         "an evaluation of another run (run_provenance_sha256 differs)"),
        ("eval_validation", lambda p: p["roles"]["validation"].update(identity_sha256="f" * 64),
         "the evaluation's validation identity differs"),
    ):
        mutate, restore = evaluation_edit(edit)
        stopped(world, layout, root, name, mutate, restore, label)
    missing = json.loads(json.dumps(record))
    missing["checkpoints"] = [e for e in missing["checkpoints"] if e["epoch"] != 20]
    mutate, restore = file_swap(provenance_path, (json.dumps(missing, indent=2) + "\n").encode())
    stopped(world, layout, root, "checkpoint_unrecorded", mutate, restore, "a fixed epoch missing from the checkpoint record")
    stopped(world, layout, root, "wrong_arm", lambda: None, lambda: None, "the run's loss is not the named arm's",
            arm="b")

    def drop_index(rows):
        del rows[5]["val"]["aggregated"]["per_video_tp"]["2"]

    def out_of_range(rows):
        table = rows[5]["val"]["aggregated"]["per_video_tp"]
        table["3"] = table.pop("2")

    def no_aggregate(rows):
        rows[20]["val"] = {}

    for name, edit, label in (("index_missing", drop_index, "a per_video_tp index missing"),
                              ("index_range", out_of_range, "a per_video_tp index out of range"),
                              ("no_aggregate", no_aggregate, "an evaluated epoch without val.aggregated")):
        mutate, restore = history_edit(layout, edit)
        stopped(world, layout, root, name, mutate, restore, label)

    def ap_off(rows):
        rows[20]["val"]["aggregated"]["ap"] += 2e-4

    code, shared = run_case(world, layout, root, "ap_off", *history_edit(layout, ap_off))
    bad = [r["label"] for r in (shared or {}).get("labels", []) if not r["passed"]]
    check(code == 1 and shared is not None and bad == ["a_e20"] and not shared["passed"],
          "an AP difference of 2e-4 fails that label (exit 1, the result is shared)")

    first, second = (str(k) for k in (0, 1))

    def tp0_moved(rows):
        table = rows[5]["val"]["aggregated"]["per_video_tp"]
        table[first]["tp0"], table[second]["tp0"] = table[second]["tp0"], table[first]["tp0"]

    code, shared = run_case(world, layout, root, "tp0_moved", *history_edit(layout, tp0_moved))
    row = next((r for r in (shared or {}).get("labels", []) if r["label"] == "a_e05"), {})
    check(code == 1 and row.get("tp0_sets_equal") is False and row.get("tp0_videos_training") == row.get("tp0_videos_official"),
          "TP0 moved to another video (same count): the sets differ and the check fails")

    def ap_undefined(rows):
        rows[BEST_EPOCH]["val"]["aggregated"]["ap"] = None

    code, shared = run_case(world, layout, root, "ap_undefined", *history_edit(layout, ap_undefined))
    rows = {r["label"]: r for r in (shared or {}).get("labels", [])}
    check(code == 1 and rows.get(f"a_e{BEST_EPOCH:02d}_best", {}).get("ap_defined") is False
          and all(rows.get(f"a_e{e:02d}", {}).get("passed") for e in cmp.FIXED_EPOCHS),
          "an undefined training AP fails that label, never passes")

    aux_path = run_dir / "aux_best_selection.json"
    not_selected = json.dumps({"status": "not_selected", "reason": "AP undefined or missing for epoch(s) [7]"}).encode()
    code, shared = run_case(world, layout, root, "aux_not_selected", *file_swap(aux_path, not_selected))
    check(code == 2 and shared is not None and shared["all_targets_checked"] is False
          and shared["aux_best_check"] == "not_performed" and shared["passed"]
          and [r["label"] for r in shared["labels"]] == ["a_e05", "a_e10", "a_e20"],
          "auxiliary best not selected: fixed epochs checked, aux not performed, exit 2")
    m1, r1 = file_swap(aux_path, not_selected)
    m2, r2 = history_edit(layout, ap_off)
    code, shared = run_case(world, layout, root, "aux_not_selected_fail", lambda: (m1(), m2()), lambda: (r1(), r2()))
    check(code == 1 and shared is not None and not shared["passed"] and shared["aux_best_check"] == "not_performed",
          "auxiliary best not selected and a fixed epoch failing: exit 1, not hidden behind exit 2")
    aux_kept = aux_path.read_bytes()
    stopped(world, layout, root, "aux_missing", lambda: aux_path.unlink(), lambda: aux_path.write_bytes(aux_kept),
            "aux_best_selection.json missing")
    wrong_aux = json.loads(aux_kept)
    wrong_aux["checkpoint_sha256"] = "0" * 64
    mutate, restore = file_swap(aux_path, json.dumps(wrong_aux).encode())
    stopped(world, layout, root, "aux_sha", mutate, restore, "the auxiliary best's checkpoint hash differs")

    code = ag.main(agreement_args(world, layout, root, "after_restore"))
    check(code == 0, "after every restore the check passes again (the cases did not leak)")


def test_report_14_28(world, layout, root: Path) -> None:
    print("[4] duplicated JSON keys and the auxiliary best at a fixed epoch")
    run_dir = layout["run"]
    history_path = run_dir / ag.HISTORY_NAME
    rows = json.loads(history_path.read_text(encoding="utf-8"))
    target = next(r for r in rows if r["epoch"] == cmp.FIXED_EPOCHS[0])
    table = target["val"]["aggregated"]["per_video_tp"]
    entries = [f'"{k}": {json.dumps(v)}' for k, v in table.items()]
    raw_table = "{" + ", ".join([entries[0], entries[1], entries[1].replace('"tp0": false', '"tp0": true'),
                                 *entries[2:]]) + "}"
    target["val"]["aggregated"]["per_video_tp"] = "__RAW__"
    raw = json.dumps(rows).replace('"__RAW__"', raw_table, 1)
    plain = json.loads(raw)
    plain_keys = next(r for r in plain if r["epoch"] == cmp.FIXED_EPOCHS[0])["val"]["aggregated"]["per_video_tp"]
    check(raw_table.count(entries[1].split(":")[0] + ":") == 2 and sorted(plain_keys) == ["0", "1", "2"],
          "precondition: the raw text repeats an index and a plain json.loads hides it (keys 0..2 complete)")
    code, shared = run_case(world, layout, root, "duplicate_key", *file_swap(history_path, raw.encode()))
    check(code == 1 and shared is None, "a duplicated per_video_tp index in the raw JSON stops, nothing shared")
    aux_path = run_dir / "aux_best_selection.json"
    duplicated_aux = (b'{"status": "selected", "epoch": 7, "epoch": 20, "ap": 0.9, "checkpoint_sha256": "'
                      + prov.checkpoint_entry(prov.load_run_provenance(run_dir / prov.RUN_PROVENANCE_NAME), 20)[
                          "sha256"].encode() + b'"}')
    code, shared = run_case(world, layout, root, "duplicate_aux", *file_swap(aux_path, duplicated_aux))
    check(code == 1 and shared is None, "a duplicated key in aux_best_selection.json stops, nothing shared")

    record = prov.load_run_provenance(run_dir / prov.RUN_PROVENANCE_NAME)
    at_fixed = json.dumps({"status": "selected", "epoch": FIXED_BEST_EPOCH, "ap": 0.9,
                           "checkpoint_sha256": prov.checkpoint_entry(record, FIXED_BEST_EPOCH)["sha256"]}).encode()
    label = f"{ARM}_e{FIXED_BEST_EPOCH:02d}_best"
    check(not (layout["eval"] / label).exists(), f"precondition: no separate {label} directory exists")
    code, shared = run_case(world, layout, root, "fixed_best", *file_swap(aux_path, at_fixed))
    rows_by_label = {r["label"]: r for r in (shared or {}).get("labels", [])}
    best, fixed = rows_by_label.get(label, {}), rows_by_label.get(f"{ARM}_e{FIXED_BEST_EPOCH:02d}", {})
    check(code == 0 and shared["all_targets_checked"] and best.get("role") == "aux_best"
          and best.get("evaluation_label") == f"{ARM}_e{FIXED_BEST_EPOCH:02d}" and best.get("passed")
          and best.get("ap_diff") == fixed.get("ap_diff"),
          "an auxiliary best at a fixed epoch reuses that evaluation and is reported under its own label")
    check(rows_by_label.get(f"{ARM}_e{BEST_EPOCH:02d}_best") is None,
          "the earlier non-fixed best is not checked once the selection moved")

    def undefined_at_fixed_best(rows):
        rows[FIXED_BEST_EPOCH]["val"]["aggregated"]["ap"] = None

    m1, r1 = file_swap(aux_path, at_fixed)
    m2, r2 = history_edit(layout, undefined_at_fixed_best)
    code, shared = run_case(world, layout, root, "fixed_best_fail", lambda: (m1(), m2()), lambda: (r1(), r2()))
    failed = sorted(r["label"] for r in (shared or {}).get("labels", []) if not r["passed"])
    check(code == 1 and failed == sorted([f"{ARM}_e{FIXED_BEST_EPOCH:02d}", label]),
          "a failure at that epoch fails both the fixed label and the auxiliary best that reuses it")
    check(ag.main(agreement_args(world, layout, root, "after_14_28")) == 0, "after every restore the check passes again")


def main() -> int:
    test_judgement()
    with tempfile.TemporaryDirectory(prefix="s5_18_val_agreement_") as tmp:
        root = Path(tmp)
        world = base.World(root / "world")
        layout = test_end_to_end(world, root)
        if layout:
            test_stops_and_failures(world, layout, root)
            test_report_14_28(world, layout, root)
    checks = CHECKS + base.CHECKS
    failures = FAILURES + base.FAILURES
    print(f"checks: {checks}, failures: {len(failures)}")
    if failures:
        return 1
    print("All S5-18 T-plan agreement checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
