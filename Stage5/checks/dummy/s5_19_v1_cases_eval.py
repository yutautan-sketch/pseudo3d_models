"""S5-19 S19-4e-2: V1 cases for inference, evaluation, region diagnostics and the stop codes (matrix 3.8 V-INF-3/4/5,
3.10 V-STOP-1). CPU only; hand-computable synthetic inputs, FX-STUB for the forward passes."""

from __future__ import annotations

import copy
import hashlib
import json
import statistics
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import s5_19_v1_fixtures as fx
import s5_19_verify_common as vc
from s5_19_v1_support import Registry, close, combine, from_comparator, raises, result, stop_code, stops, verdict

REGISTRY = Registry()
case = REGISTRY.case
CPU = torch.device("cpu")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synthetic_checkpoint(preset: str, *, nonzero_fusion: bool = True):
    """An S5-19 checkpoint (model + s519 record) of a fresh build; not a trained one."""
    from stage5.s519.config import SCHEMA_VERSION, active_record, build_training_contract, requested_record

    model = fx.build(preset)
    if nonzero_fusion:
        fx.set_nonzero_fusion(model)
    model.eval()
    active = active_record(model.spec, model)
    contract = build_training_contract(run_seed=42, split_manifest="synthetic_s5_19_v1",
                                       split_manifest_sha256=_sha("m"), train_identity_sha256=_sha("t"),
                                       validation_identity_sha256=_sha("v"), base_index_fingerprint=_sha("f"),
                                       recompute="m1")
    record = {"schema": SCHEMA_VERSION, "requested": requested_record(preset=preset, run_seed=42, recompute="m1"),
              "active": active["active"], "active_sha256": active["active_sha256"],
              "parameter_counts": active["parameter_counts"], "training_contract": contract["training_contract"],
              "training_contract_sha256": contract["training_contract_sha256"]}
    return model, {"schema": SCHEMA_VERSION, "model": model.state_dict(), "s519": record}


# ---- V-INF-3 -----------------------------------------------------------------------------------------------


def _inf3_setup():
    from stage5.utils.split_identity import file_sha256

    fx.install_stub_backbone()
    root = fx.work_dir("inf3")
    paths = fx.write_videos(root / "videos", [(24, "mixed"), (8, "mixed")], first=201)
    shared = {"root": root, "dataset": fx.dataset(paths), "checkpoints": {}}
    for preset in vc.CONTEXT:
        model, payload = synthetic_checkpoint(preset)
        path = root / f"{preset}.pt"
        torch.save(payload, path)
        shared["checkpoints"][preset] = (model, path, file_sha256(path))
    return shared


def _loaded(shared, preset):
    from stage5.s519.inference import load_s519_checkpoint

    model, path, sha = shared["checkpoints"][preset]
    return model, path, load_s519_checkpoint(path, expected_sha256=sha)


@case("V-INF-3", setup=_inf3_setup)
def inf_3(shared, condition):
    from stage5.evaluation.provenance import canonical_sha256
    from stage5.s519.evaluation import predict_split
    from stage5.s519.inference import (check_dataset_window, check_requested_window, infer_split,
                                       load_s519_checkpoint, model_for_inference)
    from stage5.s519.video_data import VideoIndex

    data = shared["dataset"]
    if condition in vc.CONTEXT:
        model, path, checkpoint = _loaded(shared, condition)
        inferred = infer_split(checkpoint, data, CPU)
        direct = predict_split(model, data, VideoIndex(data), CPU)
        parts = {"rebuilt_preset": verdict({"saved_preset_used": model_for_inference(checkpoint, CPU).preset
                                            == condition,
                                            "recorded_hash_checked": stop_code(load_s519_checkpoint, path,
                                                                               expected_sha256="0" * 64)
                                            == "checkpoint_hash_mismatch"})}
        for a, b in zip(inferred.videos, direct.videos):
            parts[f"video{a.h5_index}"] = combine({
                "votes": verdict({"votes_equal": np.array_equal(a.vote_count, b.vote_count)}),
                "labels": from_comparator("L", vc.compare_labels(a.prob_femur, b.prob_femur, a.pred_label,
                                                                 b.pred_label))})
        return combine(parts)
    _model, _path, checkpoint = _loaded(shared, "C1-1")
    window = check_requested_window(checkpoint, None)
    if condition == "saved_window_mismatch":
        changed = copy.deepcopy(checkpoint)
        changed["s519"]["training_contract"]["window"]["stride_frames"] = 4
        changed["s519"]["training_contract_sha256"] = canonical_sha256(changed["s519"]["training_contract"])
        return stops({"saved_stride_4": (lambda: infer_split(changed, data, CPU), "inference_window_mismatch"),
                      "requested_stride_4": (lambda: infer_split(checkpoint, data, CPU,
                                                                 requested_window={"stride_frames": 4}),
                                             "inference_window_mismatch"),
                      "requested_unknown_key": (lambda: check_requested_window(checkpoint, {"padding_frames": 0}),
                                                "inference_window_mismatch")})
    if condition == "dataset_window_types":
        def fake(**changes):
            values = dict(window_size_frames=16, window_stride_frames=8, include_tail_window=True,
                          window_mode="overlap")
            values.update(changes)
            return lambda: check_dataset_window(SimpleNamespace(**values), window)
        outcome = stops({"size_float": (fake(window_size_frames=16.0), "inference_window_mismatch"),
                         "size_bool": (fake(window_size_frames=True), "inference_window_mismatch"),
                         "tail_int": (fake(include_tail_window=1), "inference_window_mismatch"),
                         "mode_none": (fake(window_mode="none"), "inference_window_mismatch")})
        control = stop_code(check_dataset_window, data, window)
        outcome["values"]["control"] = control
        return outcome if control is None else result("error", ["real_dataset_refused"], control=control)
    if condition == "legacy_loader_refuses":
        from stage5.models.model_factory import S519CheckpointRefused, _extract_state_dict, load_stage5_checkpoint

        model, path, _checkpoint = _loaded(shared, "C1-1")
        return verdict({"extract_refuses": raises(_extract_state_dict, S519CheckpointRefused, checkpoint) is None,
                        "loader_refuses": raises(load_stage5_checkpoint, S519CheckpointRefused, model, path) is None})
    raise KeyError(condition)


# ---- V-INF-4 -----------------------------------------------------------------------------------------------


def vp(h5_index, labels, probs, *, num_windows=1, votes=None, wmin=None, wmax=None, wpos=None, wneg=None,
       supervised=None):
    """A VideoPrediction built by hand (the aggregation itself is checked in existing_aggregator_parity)."""
    from stage5.s519.evaluation import VideoPrediction

    labels = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float32)
    pred = np.argmax(np.stack([1 - p, p], axis=1), axis=1).astype(np.uint8)
    n = p.size
    return VideoPrediction(
        h5_index=h5_index, num_windows=num_windows, prob_femur=p, pred_label=pred,
        vote_count=np.ones(n, dtype=np.int32) if votes is None else np.asarray(votes, dtype=np.int32),
        labels=labels, supervised=(labels != -1) if supervised is None else np.asarray(supervised, dtype=bool),
        window_min=p.copy() if wmin is None else np.asarray(wmin, dtype=np.float32),
        window_max=p.copy() if wmax is None else np.asarray(wmax, dtype=np.float32),
        window_pos=(pred == 1) if wpos is None else np.asarray(wpos, dtype=bool),
        window_neg=(pred == 0) if wneg is None else np.asarray(wneg, dtype=bool))


def _spread(high, low) -> float:
    """max - min window p_femur as video_disagreement computes it: float32 subtraction, then float64."""
    return float(np.float32(high) - np.float32(low))


V1_LABELS, V1_SCORES = [1, 0, 1, 0], [0.9, 0.9, 0.5, 0.1]   # AP 7/12 (tie at 0.9 grouped)
V2_LABELS, V2_SCORES = [1, 0], [0.3, 0.6]                   # AP 1/2


def _fp_world():
    """Three frames: F0 a GT line (30 points, 2 px apart) with one near and one far FP and one predicted ignore point;
    F1 no GT, one FP (GT-absent frame); F2 GT points without a geometry, one FP (scale undefined)."""
    xy, frames, labels, pred = [], [], [], []

    def add(x, y, frame, label, predicted):
        xy.append((x, y))
        frames.append(frame)
        labels.append(label)
        pred.append(predicted)

    for i in range(30):
        add(100 + 2 * i, 100, 0, 1, True)
    add(130, 103, 0, 0, True)      # near: 3 px from the line, line length about 58 px, factor 0.1
    add(400, 400, 0, 0, True)      # far
    add(500, 500, 0, -1, True)     # predicted ignore point: not an FP
    for i in range(10):
        add(50 + 3 * i, 50, 1, 0, i == 0)
    for i in range(6):
        add(300 + 2 * i, 300, 2, 1, True)
    add(310, 320, 2, 0, True)
    return (np.asarray(xy, dtype=np.float64), np.asarray(frames, dtype=np.int64), np.asarray(labels, dtype=np.int64),
            np.asarray(pred, dtype=bool))


def _fp_classes(pred_override=None):
    from stage5.geometry.frame_geometry import video_frame_geometries
    from stage5.geometry.metrics import fp_spatial_classes
    from stage5.geometry.types import CoordSpace, Points2D

    xy, frames, labels, pred = _fp_world()
    if pred_override is not None:
        pred = pred_override(labels)
    valid = np.ones_like(pred)
    gt = (labels == 1) & (frames != 2)   # frame 2 is left without a geometry on purpose
    geometries = video_frame_geometries(frames, Points2D(xy, CoordSpace.LOCAL_CROP_PX),
                                        Points2D(xy, CoordSpace.RAW_FRAME_PX), gt, frame_universe=(0, 1))
    return fp_spatial_classes(pred_mask=pred, point_label=labels, valid_mask=valid, frame_order=frames,
                              raw_points=Points2D(xy, CoordSpace.RAW_FRAME_PX), gt_frames=geometries)


def _inventory_case():
    """diagnose-s519 over a synthetic S5-19 evaluation directory: the inventory partitions the fixed validation set
    into analysed / empty (M = 0) / input failure (report 37.1-R2)."""
    import evaluate_stage5_geometry as geo
    from checks.dummy import check_dummy_geometry_cli_guard as base
    from stage5.s519.evaluation import SplitPrediction, VideoPrediction
    from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory
    from stage5.utils.file_list_mode import list_identity_sha256
    from stage5.utils.split_identity import file_sha256

    root = fx.work_dir("inventory")
    (root / "world").mkdir()
    world = base.World(root / "world")
    labels = world.arrays["point_label"].astype(np.int64)
    supervised = world.arrays["valid_mask"].astype(bool) & (labels != -1)

    def prediction(seed, h5_index):
        pred = base.prediction(world.arrays, seed=seed)
        p = pred["prob_femur"]
        return VideoPrediction(h5_index=h5_index, num_windows=1, prob_femur=p, pred_label=pred["pred_label"],
                               vote_count=pred["vote_count"], labels=labels, supervised=supervised, window_min=p,
                               window_max=p, window_pos=pred["pred_label"] == 1, window_neg=pred["pred_label"] == 0)

    val_paths = [world.teacher[i] for i in base.VAL_IDS]
    sanity_paths = [world.teacher[i] for i in base.SANITY_IDS]
    sanity = SplitPrediction(videos=[prediction(500 + k, k) for k in range(len(sanity_paths))])
    validation = SplitPrediction(videos=[prediction(600, 0), prediction(601, 1)], empty_videos=1,
                                 empty_h5_indices=[2])
    checkpoint = root / "run" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic S5-19 checkpoint epoch 5")
    sha = file_sha256(checkpoint)
    run = RunIdentity("s519_C0_seed42", "a001", "C0", 42, _sha("active"), _sha("contract"), "synthetic",
                      file_sha256(world.pins.parent / "manifest.json"),
                      list_identity_sha256([world.teacher[i] for i in base.TRAIN_IDS]), list_identity_sha256(val_paths))
    evaluation = root / "evaluation"
    write_evaluation_directory(
        evaluation, label="C0_s042_e05", epoch=5, checkpoint_path=checkpoint, checkpoint_sha256=sha, run=run,
        splits=[SplitInput("train_sanity", sanity, sanity_paths), SplitInput("validation", validation, val_paths)],
        sanity_list_sha256=file_sha256(world.sanity_list), window={"size_frames": 16, "stride_frames": 8,
                                                                    "include_tail": True},
        git={"head": "synthetic", "dirty": False}, generation="training_retained")
    shared_json, private = root / "shared.json", root / "private"
    argv = ["diagnose-s519", *world.common(), "--intermediate_root", str(root / "world" / "inter"),
            "--intermediate_suffix", base.INTER_SUFFIX, "--evaluation_dir", str(evaluation),
            "--checkpoint_label", "C0_s042_e05", "--expected_epoch", "5", "--expected_checkpoint_sha256", sha,
            "--coordinate_mode", "pixel", "--private_out_dir", str(private), "--shared_json", str(shared_json),
            "--min_validation_evaluable", "1"]
    code = geo.main(argv)
    record = json.loads((private / "geometry_diagnosis_C0_s042_e05_DO_NOT_SHARE.json").read_text(encoding="utf-8"))
    alias = {entry["identity"]: name for name, entry in record["alias_map"].items()}
    inventory = record["inventory"]["validation"]
    tables = json.loads(shared_json.read_text(encoding="utf-8"))["tables"]["validation"]["videos"]
    return verdict({
        "exit_0": code == 0,
        "listed_is_fixed_validation": inventory["listed"] == [alias[i] for i in base.VAL_IDS],
        "empty_recorded": inventory["empty_no_window"] == [alias[base.VAL_IDS[2]]],
        "analysed_are_the_rest": inventory["analysed"] == sorted(alias[i] for i in base.VAL_IDS[:2]),
        "no_input_failure": inventory["input_failure"] == {},
        "shared_counts": tables == {"listed": 3, "empty_no_window": 1, "input_failure": 0, "analysed": 2},
    }, shared_counts=tables)


@case("V-INF-4", setup=lambda: (fx.install_stub_backbone(), {})[1])
def inf_4(_shared, condition):
    from stage5.evaluation import threshold_free as tf
    from stage5.s519.evaluation import (SplitPrediction, hard_metrics, split_metrics, video_disagreement,
                                        window_disagreement)

    if condition == "ap_tied_scores":
        value = tf.ap_value(np.array(V1_LABELS), np.array(V1_SCORES))["value"]
        return verdict({"ap_7_over_12": close(value, float(Fraction(7, 12)))}, ap=value)
    if condition == "recall_at_fpr_all_negative_point":
        none = tf.recall_at_fpr(np.array([1, 0]), np.array([0.2, 0.9]), 0.01)
        some = tf.recall_at_fpr(np.array([1, 1, 0]), np.array([0.9, 0.8, 0.1]), 0.01)
        return verdict({"all_negative_point": none == {"value": 0.0, "operating_point": "all_negative",
                                                       "threshold": None, "fpr": 0.0},
                        "observed_point": some["value"] == 1.0 and some["operating_point"] == "observed_threshold"
                        and close(some["threshold"], 0.8) and some["fpr"] == 0.0}, none=none, some=some)
    if condition == "dice_precision_recall_undefined":
        empty = hard_metrics({"tp": 0, "fp": 0, "fn": 0, "tn": 5})
        only_fp = hard_metrics({"tp": 0, "fp": 2, "fn": 0, "tn": 3})
        return verdict({
            "no_gt_no_prediction": empty["dice"] == {"value": None, "undefined_reason": "no_gt_and_no_prediction"}
            and empty["precision"]["value"] is None and empty["recall"]["value"] is None,
            "fp_only": only_fp["dice"] == {"value": 0.0} and only_fp["precision"] == {"value": 0.0}
            and only_fp["recall"] == {"value": None, "undefined_reason": "no_gt_positive"}})
    split = SplitPrediction(videos=[vp(0, V1_LABELS, V1_SCORES), vp(1, V2_LABELS, V2_SCORES)])
    if condition == "pooled_vs_per_video":
        metrics = split_metrics(split)
        pooled = metrics["overall"]["pooled"]["ap"]["value"]
        macro = metrics["overall"]["macro"]["ap"]
        return verdict({"pooled_8_over_15": close(pooled, float(Fraction(8, 15))),
                        "macro_13_over_24": close(macro["mean"], float(Fraction(13, 24))),
                        "per_video": [v["ap"]["value"] for v in metrics["per_video"]] == [
                            tf.ap_value(np.array(V1_LABELS), np.array(V1_SCORES))["value"],
                            tf.ap_value(np.array(V2_LABELS), np.array(V2_SCORES))["value"]]},
                       pooled=pooled, macro=macro["mean"])
    if condition == "macro_counts":
        split.videos.append(vp(2, [0, 0], [0.2, 0.4]))
        macro = split_metrics(split)["overall"]["macro"]
        return verdict({"undefined_counted_not_zero_filled": macro["ap"]["defined"] == 2
                        and macro["ap"]["undefined"] == 1 and macro["ap"]["undefined_reasons"] == {"no_positive": 1}
                        and close(macro["ap"]["mean"], float(Fraction(13, 24))),
                        "dice_undefined_counted": macro["dice"]["undefined"] == 1})
    if condition == "window_disagreement_per_video":
        video = vp(0, [1, 0, 1, 0], [0.45, 0.62, 0.5, 0.5], votes=[2, 2, 1, 3], wmin=[0.2, 0.6, 0.5, 0.1],
                   wmax=[0.7, 0.65, 0.5, 0.9], wpos=[True, True, False, True], wneg=[True, False, True, True])
        out = video_disagreement(video)
        spreads = [_spread(0.7, 0.2), _spread(0.65, 0.6), _spread(0.9, 0.1)]
        negative = [spreads[1], spreads[2]]
        return verdict({
            "all": out["all"]["points"] == 3 and close(out["all"]["spread_mean"], statistics.fmean(spreads))
            and close(out["all"]["spread_median"], statistics.median(spreads)) and close(out["all"]["mixed_rate"], 2 / 3),
            "gt_positive": out["gt_positive"]["points"] == 1 and close(out["gt_positive"]["spread_mean"], spreads[0])
            and out["gt_positive"]["mixed_rate"] == 1.0,
            "gt_negative": out["gt_negative"]["points"] == 2 and close(out["gt_negative"]["spread_mean"],
                                                                        statistics.fmean(negative))
            and close(out["gt_negative"]["mixed_rate"], 0.5)}, breakdown=out)
    if condition == "video_spread_mean_median":
        videos = [vp(i, [1, 0], [0.5, 0.5], votes=[2, 2], wmin=[0.1, 0.1], wmax=[0.1 + s, 0.1 + 2 * s])
                  for i, s in enumerate((0.1, 0.2, 0.6))]
        means = [statistics.fmean([_spread(0.1 + s, 0.1), _spread(0.1 + 2 * s, 0.1)]) for s in (0.1, 0.2, 0.6)]
        out = window_disagreement(videos)["all"]["all"]
        return verdict({"mean_of_video_means": close(out["video_spread_mean_mean"], statistics.fmean(means)),
                        "median_of_video_means": close(out["video_spread_mean_median"], statistics.median(means)),
                        "videos": out["videos"] == 3})
    if condition == "no_point_with_two_votes":
        video = vp(0, [1, 0], [0.7, 0.2])
        per_video = video_disagreement(video)
        aggregate = window_disagreement([video])["all"]["all"]
        return verdict({"per_video_undefined": per_video["all"]["undefined_reason"] == "no_point_with_two_or_more_votes"
                        and per_video["all"]["spread_mean"] is None,
                        "aggregate_undefined": aggregate["undefined_reason"] == "no_point_with_two_or_more_votes"
                        and aggregate["points"] == 0})
    if condition == "strata_empty":
        strata = split_metrics(split)["strata"]
        return verdict({"m2plus_empty": strata["M2plus"] == {"videos": 0, "undefined_reason": "empty_stratum"},
                        "m1_defined": strata["M1"]["videos"] == 2})
    if condition == "strata_unsupervised":
        mixed = SplitPrediction(videos=[vp(0, V1_LABELS, V1_SCORES),
                                        vp(1, [-1, -1, -1], [0.3, 0.6, 0.2], num_windows=2)])
        strata = split_metrics(mixed)["strata"]
        return verdict({"m2plus_no_supervised": strata["M2plus"] == {"videos": 1,
                                                                     "undefined_reason": "no_supervised_point"}})
    if condition == "single_class_video_recall":
        metrics = split_metrics(SplitPrediction(videos=[vp(0, [0, 0, 0], [0.1, 0.6, 0.2]), vp(1, [1, 1], [0.7, 0.8])]))
        negative, positive = metrics["per_video"]
        return verdict({
            "negative_only": all(v == {"value": None, "undefined_reason": "no_positive"}
                                 for v in negative["recall_at_fpr"].values())
            and negative["ap"]["undefined_reason"] == "no_positive"
            and negative["recall"]["undefined_reason"] == "no_gt_positive",
            "positive_only": all(v == {"value": None, "undefined_reason": "no_negative"}
                                 for v in positive["recall_at_fpr"].values()),
            "pooled_defined": metrics["overall"]["pooled"]["ap"]["value"] is not None})
    if condition == "existing_aggregator_parity":
        import evaluate_stage5 as legacy
        from stage5.s519.evaluation import predict_split
        from stage5.s519.video_data import VideoIndex
        from stage5.utils.h5_io import load_stage5_pointcloud_h5

        root = fx.work_dir("parity")
        path = fx.write_videos(root, [(24, "mixed")], first=301)[0]
        model = fx.build("C0")
        model.eval()
        data = fx.dataset([path])
        ours = predict_split(model, data, VideoIndex(data), CPU).videos[0]
        prob, pred, votes, rows = legacy.predict_h5(
            model=model, data=load_stage5_pointcloud_h5(path), features=("intensity", "confidence"),
            normalize_points=True, device=CPU, window_size_frames=16, window_stride_frames=8, include_tail_window=True,
            ignore_index=-1, metadata={"h5_path": str(path)})
        windows_ours = [(r["window_id"], r["window_start"], r["window_end"]) for r in ours.window_rows]
        windows_legacy = [(r["window_id"], r["window_start"], r["window_end"]) for r in rows]
        return combine({"windows_and_votes": verdict({"window_composition": windows_ours == windows_legacy,
                                                      "votes": np.array_equal(ours.vote_count, votes)}),
                        "labels": from_comparator("L", vc.compare_labels(ours.prob_femur, prob, ours.pred_label, pred))})
    if condition == "empty_video_record":
        import csv

        from stage5.evaluation import provenance as prov
        from stage5.s519.evaluation_records import verify_evaluation_directory
        from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory
        from stage5.utils.split_identity import file_sha256

        root = fx.work_dir("emptyrecord")
        paths = fx.write_videos(root / "videos", [(8, "mixed"), (0, "mixed")], first=401)
        prediction = SplitPrediction(videos=[vp(0, [1, 0] * 400, [0.7, 0.2] * 400)], empty_videos=1,
                                     empty_h5_indices=[1])
        checkpoint = root / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic")
        sha = file_sha256(checkpoint)
        run = RunIdentity("s519_C0_seed42", "a001", "C0", 42, _sha("a"), _sha("c"), "synthetic", _sha("m"), _sha("t"),
                          _sha("v"))
        directory = root / "evaluation"
        record = write_evaluation_directory(directory, label="C0_s042_e07_best", epoch=7, checkpoint_path=checkpoint,
                                            checkpoint_sha256=sha, run=run,
                                            splits=[SplitInput("validation", prediction, paths)],
                                            sanity_list_sha256=None,
                                            window={"size_frames": 16, "stride_frames": 8, "include_tail": True},
                                            git={"head": "synthetic", "dirty": False}, generation="training_retained")
        with (directory / "h5_metrics.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        empty_name = fx.identity(402)
        empty_row = next(r for r in rows if r["video_name"] == empty_name)
        coverage = directory / prov.EVALUATION_COVERAGE_NAME
        return verdict({
            "row_marked_empty": empty_row["video_status"] == "empty_no_window" and empty_row["num_windows"] == "0"
            and empty_row["total_point_count"] == "0",
            "no_prediction_file": not any(empty_name in p.name for p in (directory / "predictions").rglob("*.npz")),
            "counts_recorded": record["videos"]["validation"] == {"listed": 2, "predicted": 1, "empty": 1,
                                                                   "empty_video_names": [empty_name]},
            "coverage_lists_empty_video": empty_name in coverage.read_text(encoding="utf-8"),
            "directory_verifies": stop_code(verify_evaluation_directory, directory, label="C0_s042_e07_best",
                                            expected_epoch=7, expected_checkpoint_sha256=sha) is None})
    if condition == "remote_fp_classes":
        from stage5.s519.comparison import REMOTE_FP_CLASSES

        classes = _fp_classes()
        counts = {k: classes[k] for k in ("n_gt_near", "n_gt_frame_far", "n_gt_absent_frame", "n_gt_scale_undefined")}
        return verdict({"four_classes": counts == {"n_gt_near": 1, "n_gt_frame_far": 1, "n_gt_absent_frame": 1,
                                                   "n_gt_scale_undefined": 1},
                        "remote_is_far_plus_absent": sum(classes[k] for k in REMOTE_FP_CLASSES) == 2
                        and tuple(REMOTE_FP_CLASSES) == ("n_gt_frame_far", "n_gt_absent_frame")}, counts=counts)
    if condition == "fp_class_sum":
        classes = _fp_classes()
        shares = [classes[f"{c}_share_of_fp"] for c in ("gt_near", "gt_frame_far", "gt_absent_frame",
                                                        "gt_scale_undefined")]
        return verdict({"sum_is_n_fp": classes["n_gt_near"] + classes["n_gt_frame_far"] + classes["n_gt_absent_frame"]
                        + classes["n_gt_scale_undefined"] == classes["n_fp"] == 4,
                        "shares_sum_to_one": close(sum(shares), 1.0),
                        "ignore_prediction_not_fp": classes["n_pred_ignore"] == 1})
    if condition == "unclassifiable_rate_zero_fp":
        with_fp = _fp_classes()
        without_fp = _fp_classes(lambda labels: labels == 1)
        return verdict({"rate_with_fp": close(with_fp["gt_scale_undefined_share_of_fp"], 0.25),
                        "rate_undefined_without_fp": without_fp["n_fp"] == 0
                        and without_fp["gt_scale_undefined_share_of_fp"] is None})
    if condition == "diagnose_s519_labels":
        from stage5.s519.evaluation_records import S519RecordError, parse_label

        fixed = parse_label("C0_s042_e05")
        best = parse_label("C2-4_s200_e07_best")
        refused = {label: raises(parse_label, S519RecordError, label) is None
                   for label in ("C0_s042_e07", "C0_s042_e21_best", "C1-5_s042_e05", "C0_s043_e05", "C0_s042_e5")}
        return verdict({"fixed_label": fixed == {"preset": "C0", "run_seed": 42, "epoch": 5, "best": False,
                                                 "collection": "validation+train_sanity"},
                        "best_label": best == {"preset": "C2-4", "run_seed": 200, "epoch": 7, "best": True,
                                               "collection": "validation"},
                        **{f"refused_{k}": v for k, v in refused.items()}})
    if condition == "diagnose_s519_alias_refused":
        from stage5.s519.evaluation_records import S519RecordError, parse_label

        try:
            parse_label("C1-3_s042_e05_best")
            message = None
        except S519RecordError as error:
            message = str(error)
        return verdict({"alias_refused": message is not None and "alias" in message
                        and "C1-3_s042_e05" in message}, message=message)
    if condition == "diagnose_s519_inventory":
        return _inventory_case()
    raise KeyError(condition)


# ---- V-INF-5 -----------------------------------------------------------------------------------------------


@case("V-INF-5", fixture=False)
def inf_5(_shared, condition):
    from stage5.s519.evaluation import _VideoAccumulator

    below = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
    pairs = {"tie_0_5_background": ([0.5, 0.5], 0), "femur_slightly_larger": ([below, 0.5], 1),
             "background_slightly_larger": ([0.5, below], 0)}
    probabilities, expected = pairs[condition]
    accumulator = _VideoAccumulator(1, 2)
    accumulator.add(np.asarray([probabilities], dtype=np.float32), np.array([0]), np.array([0]), np.array([True]))
    out = accumulator.finish(0, 1)
    single_column = int(float(out.prob_femur[0]) > 0.5)
    checks = {"two_column_argmax": int(out.pred_label[0]) == expected,
              "float32_value_as_specified": below == 0.4999999701976776}
    if condition == "femur_slightly_larger":
        checks["differs_from_single_column_rule"] = single_column != expected
    return verdict(checks, label=int(out.pred_label[0]), single_column_rule=single_column)


# ---- V-STOP-1 ----------------------------------------------------------------------------------------------


def _stop_setup():
    fx.install_stub_backbone()
    return {"root": fx.work_dir("stop")}


@case("V-STOP-1", setup=_stop_setup)
def stop_1(shared, condition):
    from stage5.s519.adapter import check_position, check_window_input, check_window_points
    from stage5.s519.errors import ERROR_CODES

    if condition == "construction_invalid":
        from stage5.s519.adapter import check_construction
        from stage5.s519.config import active_record

        with_dropout = fx.build("C0")
        with_dropout.pointnext.add_module("extra_dropout", nn.Dropout(0.1))
        with_bn = fx.build("C0")
        with_bn.pointnext.add_module("extra_bn", nn.BatchNorm1d(4))
        attention = fx.build("C2-1")
        attention.s519_context.block.attn.dropout = 0.1
        return stops({"dropout": (lambda: check_construction(with_dropout), "construction_invalid"),
                      "batchnorm": (lambda: check_construction(with_bn), "construction_invalid"),
                      "attention_dropout": (lambda: active_record(attention.spec, attention), "construction_invalid")})
    if condition == "small_window_codes":
        empty = {"points": torch.zeros(1, 0, 3), "features": torch.zeros(1, 0, 2)}
        return stops({"zero": (lambda: check_window_points(0), "window_empty"),
                      "zero_tensor": (lambda: check_window_input(empty["points"], empty["features"], feature_dim=2),
                                      "window_empty"),
                      "n255": (lambda: check_window_points(255), "window_internal_stage_empty"),
                      "n767": (lambda: check_window_points(767), "window_too_few_fp_neighbors"),
                      "shape": (lambda: check_window_input(torch.zeros(1, 800, 2), torch.zeros(1, 800, 2),
                                                           feature_dim=2), "window_shape_invalid"),
                      "float64": (lambda: check_window_input(torch.zeros(1, 800, 3, dtype=torch.float64),
                                                             torch.zeros(1, 800, 2), feature_dim=2),
                                  "window_shape_invalid")})
    if condition == "position_invalid":
        model = fx.build("C1-3")
        pos, x = model.adapter.prepare(fx.window_batch(800, seed=1))
        before = fx.stub_calls()
        outcome = stops({"bool": (lambda: check_position(True), "position_invalid"),
                         "five": (lambda: check_position(5), "position_invalid"),
                         "float": (lambda: check_position(1.0), "position_invalid"),
                         "string": (lambda: check_position("1"), "position_invalid"),
                         "region_a_zero": (lambda: model.adapter.region_a(0, pos, x), "position_invalid")})
        outcome["values"]["before_encoder"] = fx.stub_calls() == before
        return outcome if fx.stub_calls() == before else result("fail", ["encoder_ran_before_check"])
    if condition == "region_state_invalid":
        model = fx.build("C1-2")
        t = torch.zeros(1, 512, 4)
        return stops({"short_tuple": (lambda: model.adapter.split_region_a(3, (t, t)), "region_state_invalid"),
                      "list_not_tuple": (lambda: model.adapter.split_region_a(1, [t]), "region_state_invalid"),
                      "resume_state": (lambda: model.adapter.resume(2, t, torch.zeros(1, 1024, 3), ()),
                                       "region_state_invalid"),
                      "decoder_stage": (lambda: model.adapter.fp_stage(0, [], []), "resume_stage_invalid")})
    if condition == "config_codes":
        from stage5.s519.presets import check_run_seed, experimental_spec, initial_spec, spec_from_mapping

        return stops({"unknown_preset": (lambda: initial_spec("X"), "config_unknown_preset"),
                      "override": (lambda: initial_spec("C0", overrides={"x": 1}), "config_override_refused"),
                      "seed": (lambda: check_run_seed(7), "config_invalid_seed"),
                      "heads": (lambda: experimental_spec("C2-2", token_dim=30, num_heads=4, ffn_dim=128,
                                                          residual=True, layer_norm=True, ffn=True), "config_invalid"),
                      "record_fields": (lambda: spec_from_mapping({}), "config_invalid")})
    if condition == "init_artifact_codes":
        root = shared["root"]
        good, sha = fx.write_init_artifact(root / "good.pt")
        payload = torch.load(good, map_location="cpu", weights_only=True)
        state = payload["model"]
        first = next(k for k, v in state.items() if v.is_floating_point() and v.ndim >= 2)

        def variant(name, value):
            from stage5.utils.split_identity import file_sha256
            path = root / f"{name}.pt"
            torch.save(value, path)
            return path, file_sha256(path)

        nan = state[first].clone()
        nan.view(-1)[0] = float("nan")
        variants = {"format": ({"state": state}, "init_artifact_format_invalid"),
                    "keys": ({"model": dict(list(state.items())[1:])}, "init_artifact_keys_mismatch"),
                    "tensor": ({"model": {**state, first: state[first].reshape(-1)}}, "init_artifact_tensor_mismatch"),
                    "non_finite": ({"model": {**state, first: nan}}, "init_artifact_non_finite")}
        model = fx.build("C0")
        calls = {"missing": (lambda: fx.load_artifact(model, root / "absent.pt", sha), "init_artifact_missing"),
                 "hash": (lambda: fx.load_artifact(model, good, "0" * 64), "init_artifact_hash_mismatch")}
        for name, (value, code) in variants.items():
            path, digest = variant(name, value)
            calls[name] = ((lambda p=path, d=digest: fx.load_artifact(model, p, d)), code)
        return stops(calls)
    if condition == "resume_codes":
        from stage5.evaluation.provenance import canonical_sha256
        from stage5.s519.run_state import check_epoch_consistency
        from stage5.s519.runtime import restore_rng
        from stage5.s519.state import check_resume_request, check_resume_settings

        _model, checkpoint = synthetic_checkpoint("C0", nonzero_fusion=False)
        record = checkpoint["s519"]
        contract = record["training_contract"]
        other = copy.deepcopy(contract)
        other["optimizer"]["lr"] = 5e-4
        saved_changed = copy.deepcopy(record)
        saved_changed["training_contract"]["epochs"] = 10
        saved_changed["training_contract_sha256"] = canonical_sha256(saved_changed["training_contract"])
        mismatched = {"epoch": 1, "s519": {"epoch_complete": True, "completed_epoch": 2, "history": [{}, {"epoch": 2}],
                                           "epoch_record": {"epoch": 2}, "next_epoch": 3, "sampler": {"next_epoch": 3}}}
        return stops({
            "structure": (lambda: check_resume_request(record, requested_active_sha256="0" * 64,
                                                       requested_training_contract=contract),
                          "resume_structure_mismatch"),
            "contract": (lambda: check_resume_request(record, requested_active_sha256=record["active_sha256"],
                                                      requested_training_contract=other), "resume_contract_mismatch"),
            "saved_fixed_value": (lambda: check_resume_request(saved_changed,
                                                               requested_active_sha256=record["active_sha256"],
                                                               requested_training_contract=saved_changed[
                                                                   "training_contract"]),
                                  "resume_contract_mismatch"),
            "setting": (lambda: check_resume_settings({"output_dir": "a"}, {"output_dir": "a", "num_workers": 2}),
                        "resume_change_refused"),
            "boundary": (lambda: check_epoch_consistency({"s519": {"epoch_complete": False}}, {}),
                         "resume_not_epoch_boundary"),
            "epoch": (lambda: check_epoch_consistency(mismatched, {"epoch": 2}), "resume_epoch_mismatch"),
            "rng": (lambda: restore_rng({}), "resume_state_invalid")})
    if condition == "record_codes":
        from stage5.s519.run_state import RunDirectory, _write_json_new
        from stage5.s519.runtime import check_weights_only_payload

        root = shared["root"] / "records"
        existing = root / "exists.json"
        _write_json_new(existing, {"a": 1})
        gap = RunDirectory(root / "gap")
        (gap.root / "manifests").mkdir(parents=True)
        gap.manifest_path(2).write_text("{}", encoding="utf-8")
        synthetic = fx.SyntheticRun(shared["root"] / "cli_inputs")
        return stops({"record_exists": (lambda: _write_json_new(existing, {"a": 2}), "record_exists"),
                      "record_invalid": (lambda: check_weights_only_payload({"x": {1, 2}}), "record_invalid"),
                      "run_record_broken": (gap.completed_epochs, "run_record_broken"),
                      "run_identity_mismatch": (lambda: synthetic.main("C0", 42, "resume", 2, root / "no_run"),
                                                "run_identity_mismatch")})
    if condition == "resource_stops":
        import train_stage5_s5_19 as cli
        from stage5.s519.runtime import check_resources

        low_ram = check_resources({"ram_total_bytes": 100, "ram_available_bytes": 10, "disk_free_bytes": 10 ** 12},
                                  remaining_bytes=0)
        low_disk = check_resources({"ram_total_bytes": 100, "ram_available_bytes": 50, "disk_free_bytes": 100},
                                   remaining_bytes=100)
        fine = check_resources({"ram_total_bytes": 100, "ram_available_bytes": 50, "disk_free_bytes": 10 ** 12},
                               remaining_bytes=100)
        synthetic = fx.SyntheticRun(shared["root"] / "resource_inputs")
        out = shared["root"] / "resource_run"
        with fx.patched(cli, "check_resources", lambda snapshot, *, remaining_bytes: ["resource_disk_low"]):
            code = synthetic.main("C0", 42, "new", 3, out)
        run = fx.run_dir(out, "C0", 42)
        ledger = [json.loads(line) for line in run.ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
        held = [e for e in ledger if e.get("status") == "held_for_resources"]
        return verdict({"ram_low": low_ram == ["resource_ram_low"], "disk_low": low_disk == ["resource_disk_low"],
                        "no_stop_when_fine": fine == [],
                        "codes_registered": {"resource_ram_low", "resource_disk_low"} <= ERROR_CODES,
                        "cli_holds_at_epoch_boundary": code == 3 and len(held) == 1
                        and held[0]["last_complete_epoch"] == 1 and run.completed_epochs() == [1]})
    if condition == "legacy_guard_markers":
        from stage5.models.model_factory import S519CheckpointRefused, _extract_state_dict, _is_s519_checkpoint

        t = torch.zeros(1)
        markers = {"schema": {"schema": "s519-state-v1", "model": {"pointnext.w": t}},
                   "s519_record": {"s519": {}, "model": {"pointnext.w": t}},
                   "config_s519": {"config": {"s519": {}}, "model": {"pointnext.w": t}},
                   "context_key": {"model": {"s519_context.tokenizer.proj.weight": t}}}
        plain = {"model": {"pointnext.w": t}}
        checks = {f"{name}_detected": _is_s519_checkpoint(value) for name, value in markers.items()}
        checks.update({f"{name}_refused": raises(_extract_state_dict, S519CheckpointRefused, value) is None
                       for name, value in markers.items()})
        checks["plain_checkpoint_loads"] = not _is_s519_checkpoint(plain) and _extract_state_dict(plain) is plain["model"]
        return verdict(checks)
    raise KeyError(condition)


CASES = REGISTRY.cases
