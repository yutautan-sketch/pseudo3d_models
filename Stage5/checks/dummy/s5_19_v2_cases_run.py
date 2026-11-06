"""S5-19 S19-4e-3: V2 cases that save / resume, infer and measure capacity on the GPU with the real PointNeXt-S
(matrix 3.7 V-SR-2, 3.8 V-INF-1 / V-INF-3, 3.9 V-CAP-1 / V-CAP-2). Synthetic inputs only.

V-SR-2 is measured by the G targets (s5_19_v2_g_path); its cases are fixed from the saved records (matrix 7.1a)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

import s5_19_v1_fixtures as fx
import s5_19_v2_fixtures as gx
import s5_19_v2_g_path as gp
import s5_19_verify_common as vc
from s5_19_v1_support import Registry, combine, from_comparator, result, verdict
from s5_19_v2_g_path import _raw_rng, _same_raw_rng, _saved_matches_raw  # noqa: F401  (for the frozen record script)

REGISTRY = Registry()
case = REGISTRY.case
SEED = gp.SR2_SEED


def _gpu_setup() -> dict[str, Any]:
    return {"device": gx.require_cuda()}


# ---- V-SR-2 ------------------------------------------------------------------------------------------------










@case("V-SR-2")
def sr_2(_shared, condition):
    return gp.finalize_case("V-SR-2", condition)


# ---- V-INF-1 / V-INF-3 -------------------------------------------------------------------------------------


@case("V-INF-1", setup=_gpu_setup)
def inf_1(shared, _condition):
    import evaluate_stage5 as legacy_eval
    import infer_stage5 as legacy_infer
    from stage5.s519.evaluation import predict_split
    from stage5.s519.video_data import VideoIndex
    from stage5.utils.feature_normalization import normalize_xyz
    from stage5.utils.h5_io import load_stage5_pointcloud_h5

    from stage5.s519 import evaluation as s519_evaluation
    from stage5.s519.video_data import load_video

    device = shared["device"]
    root = fx.work_dir("v2_inf1")
    path = fx.write_h5(root / f"{fx.identity(501)}_s519_v1.h5", frames=24, seed=501, points_per_frame=1000)
    model = gx.build_gpu("C0", device).eval()
    data = fx.dataset([path])
    raw = load_stage5_pointcloud_h5(path)
    # Report 51.2-R3: the original point indices of every window, written out independently (24 frames, 16 / 8 /
    # tail: [0-15] and [8-23]), against what each path actually used -- the S5-19 window inputs, the indices the
    # S5-19 aggregation scattered into, and the indices of both existing paths.
    frame_order = np.asarray(raw["frame_order"])
    expected_ranges = [(0, 15), (8, 23)]
    expected = [np.flatnonzero((frame_order >= a) & (frame_order <= b)) for a, b in expected_ranges]
    logs: dict[str, list[np.ndarray]] = {"aggregation": [], "frame_windows": [], "predict_h5": []}
    original_add = s519_evaluation._VideoAccumulator.add

    def logged_add(self, probabilities, indices, labels, valid):
        logs["aggregation"].append(np.asarray(indices).copy())
        return original_add(self, probabilities, indices, labels, valid)

    def logging(name, original):
        def wrapped(order, window):
            indices = original(order, window)
            logs[name].append(np.asarray(indices).copy())
            return indices
        return wrapped

    with fx.patched(s519_evaluation._VideoAccumulator, "add", logged_add):
        ours = predict_split(model, data, VideoIndex(data), device).videos[0]
    window_inputs = [w.batch["point_indices"][0].numpy() for w in load_video(data, VideoIndex(data).videos[0]).windows]
    with fx.patched(legacy_eval, "point_indices_for_window", logging("predict_h5", legacy_eval.point_indices_for_window)):
        prob_h5, pred_h5, votes_h5, rows_h5 = legacy_eval.predict_h5(
            model=model, data=raw, features=("intensity", "confidence"), normalize_points=True, device=device,
            window_size_frames=16, window_stride_frames=8, include_tail_window=True, ignore_index=-1,
            metadata={"h5_path": str(path)})
    with fx.patched(legacy_infer, "point_indices_for_window",
                    logging("frame_windows", legacy_infer.point_indices_for_window)):
        _logits, _prob_class, prob_fw, pred_fw, votes_fw, summary = legacy_infer.predict_frame_windows(
            model=model, points=normalize_xyz(raw["points"].astype(np.float32)),
            features=legacy_infer.build_features(raw, ("intensity", "confidence")), frame_order=raw["frame_order"],
            window_size_frames=16, window_stride_frames=8, include_tail_window=True, device=device, num_classes=2,
            save_logits=False)

    def same_indices(observed) -> bool:
        return len(observed) == len(expected) and all(np.array_equal(a, b) for a, b in zip(observed, expected))
    ours_windows = [(r["window_id"], r["window_start"], r["window_end"], r["num_points"]) for r in ours.window_rows]
    fw_windows = [(int(w["window_id"]), int(w["start_frame"]), int(w["end_frame"]), int(w["num_points"]))
                  for w in summary if int(w["num_points"]) > 0]
    h5_windows = [(r["window_id"], r["window_start"], r["window_end"]) for r in rows_h5]
    return combine({
        "windows_points_votes_E": verdict({
            "window_composition_frame_windows": ours_windows == fw_windows,
            "window_composition_predict_h5": [w[:3] for w in ours_windows] == h5_windows,
            "window_ranges_expected": [w[1:3] for w in ours_windows] == expected_ranges,
            "s519_window_inputs_indices": same_indices(window_inputs),
            "s519_aggregation_indices": same_indices(logs["aggregation"]),
            # predict_frame_windows asks for each window's indices twice (prediction loop, then its summary)
            "frame_windows_indices": same_indices(logs["frame_windows"][:len(expected)])
            and same_indices(logs["frame_windows"][len(expected):]),
            "predict_h5_indices": same_indices(logs["predict_h5"]),
            "arrays_in_h5_point_order": ours.prob_femur.shape == prob_fw.shape == prob_h5.shape
            == (frame_order.size,),
            "votes_frame_windows": np.array_equal(ours.vote_count, votes_fw),
            "votes_predict_h5": np.array_equal(ours.vote_count, votes_h5)}, windows=ours_windows),
        "labels_L_frame_windows": from_comparator("L", vc.compare_labels(ours.prob_femur, prob_fw, ours.pred_label,
                                                                         pred_fw)),
        "labels_L_predict_h5": from_comparator("L", vc.compare_labels(ours.prob_femur, prob_h5, ours.pred_label,
                                                                      pred_h5))})


def _inf3_setup():
    shared = _gpu_setup()
    root = fx.work_dir("v2_inf3")
    paths = fx.write_videos(root / "videos", [(24, "mixed"), (8, "mixed")], first=601)
    shared.update(root=root, dataset=fx.dataset(paths))
    return shared


@case("V-INF-3", setup=_inf3_setup)
def inf_3(shared, preset):
    from s5_19_v1_cases_eval import synthetic_checkpoint
    from stage5.s519.evaluation import predict_split
    from stage5.s519.inference import infer_split, load_s519_checkpoint, model_for_inference
    from stage5.s519.video_data import VideoIndex
    from stage5.utils.split_identity import file_sha256

    device, data = shared["device"], shared["dataset"]
    model, payload = synthetic_checkpoint(preset)
    path = shared["root"] / f"{preset}.pt"
    torch.save(payload, path)
    checkpoint = load_s519_checkpoint(path, expected_sha256=file_sha256(path))
    inferred = infer_split(checkpoint, data, device)
    model.to(device).eval()
    direct = predict_split(model, data, VideoIndex(data), device)
    parts = {"rebuilt_preset": verdict({"saved_preset_used": model_for_inference(checkpoint, device).preset == preset})}
    for a, b in zip(inferred.videos, direct.videos):
        parts[f"video{a.h5_index}"] = combine({
            "votes": verdict({"votes_equal": np.array_equal(a.vote_count, b.vote_count)}),
            "labels": from_comparator("L", vc.compare_labels(a.prob_femur, b.prob_femur, a.pred_label, b.pred_label))})
    return combine(parts)


# ---- V-CAP-1 / V-CAP-2 (FX-GPU-L) --------------------------------------------------------------------------


def _cap_setup():
    shared = _gpu_setup()
    shared["videos"] = [gx.video_arrays(gx.L_VIDEO, seed) for seed in gx.L_SEEDS]
    return shared


def _group(model, optimizer, videos, device, boundaries) -> dict[str, Any]:
    """One K = 2 update group with the trainer's update procedure (S19-4a), for the capacity / time checks only
    (Q4e3-1: this is not a verification of train_epoch). Each video in one graph with M-1 checkpointing, its
    backward releasing the graph, one division by Z_G, one clip to 10 whose norm must be finite (the trainer's
    non_finite_gradient stop), one AdamW step. The two videos go to the GPU one at a time; only the gradient
    buffers stay between them. Returns what actually happened, so that a group that did not update is never
    counted as a measured group."""
    from stage5.s519.loss import video_loss

    optimizer.zero_grad(set_to_none=True)
    total_z, windows, visits = 0.0, 0, 0
    for video in videos:
        batches = [gx.to_device(w, device) for w in video]
        logits = model.forward_video(batches, use_checkpoint=True)
        loss = video_loss(logits, batches)
        if loss.z_v > 0:
            loss.s_v.backward()
        total_z += loss.z_v
        windows += len(batches)
        visits += 1
        del logits, loss, batches
        boundaries.append(gx.memory_boundary(device))
    record: dict[str, Any] = {"visits": visits, "windows": windows, "sum_z": total_z, "updated": False,
                              "grad_norm_before_clip": None}
    if total_z > 0:
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(total_z)
        norm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()), 10.0))
        record["grad_norm_before_clip"] = norm if math.isfinite(norm) else None
        if math.isfinite(norm):
            optimizer.step()
            record["updated"] = True
        else:
            record["non_finite_gradient"] = True  # the trainer stops here; no step
    optimizer.zero_grad(set_to_none=True)
    boundaries.append(gx.memory_boundary(device))
    return record


def _valid_group(record: dict[str, Any]) -> bool:
    """A K = 2 update group of the full L fixture that really updated (report 51.2-R5)."""
    return record["visits"] == 2 and record["windows"] == 2 * len(gx.L_VIDEO) and record["sum_z"] > 0 \
        and record["updated"] and record["grad_norm_before_clip"] is not None


def _fresh(preset, device):
    torch.cuda.empty_cache()
    model = gx.build_gpu(preset, device).train()
    return model, fx.make_optimizer(model)


def _release(*objects) -> None:
    del objects
    torch.cuda.empty_cache()


@case("V-CAP-1", setup=_cap_setup)
def cap_1(shared, preset):
    """C (matrix 3.9, R-3 plan 8): one reserve group and three measured groups of L (K = 2), M-1; the peak reserved
    over all four, the boundary-sampled use outside the allocator; margin_effective >= 10 % of the total."""
    device = shared["device"]
    model, optimizer = _fresh(preset, device)
    boundaries = [gx.memory_boundary(device)]
    torch.cuda.reset_peak_memory_stats(device)
    try:
        groups = [_group(model, optimizer, shared["videos"], device, boundaries) for _ in range(4)]
    except torch.cuda.OutOfMemoryError as error:
        peak = int(torch.cuda.max_memory_reserved(device))
        _release(model, optimizer)
        return result("fail", ["oom"], message=str(error)[:300], peak_reserved_before_oom=peak)
    peak = int(torch.cuda.max_memory_reserved(device))
    outside = max(b["non_allocator"] for b in boundaries)
    _release(model, optimizer)
    if not all(_valid_group(g) for g in groups):
        return result("fail", ["update_group_not_valid"], groups=groups, peak_reserved_max=peak,
                      note="memory alone is never a capacity pass")
    margin = vc.capacity_margin(total_bytes=boundaries[0]["total"], peak_reserved_max=peak,
                                outside_allocator_bytes=outside)
    return from_comparator("C", margin, peak_reserved_max=peak, non_allocator_used_max=outside,
                           total_bytes=boundaries[0]["total"], groups=groups, boundaries=len(boundaries),
                           checkpoint="M-1", scope="capacity with the trainer's update procedure (not train_epoch)")


@case("V-CAP-2", setup=_cap_setup)
def cap_2(shared, preset):
    """Record only (matrix 3.9): seconds per window of one timed L group after one reserve group. Synthetic point
    clouds differ from real data in layout and density; this is not a real-data time."""
    device = shared["device"]
    model, optimizer = _fresh(preset, device)
    try:
        reserve = _group(model, optimizer, shared["videos"], device, [])
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        timed = _group(model, optimizer, shared["videos"], device, [])
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
    except torch.cuda.OutOfMemoryError as error:
        _release(model, optimizer)
        return result("error", ["oom_time_not_measured"], message=str(error)[:300])
    _release(model, optimizer)
    if not (_valid_group(reserve) and _valid_group(timed)):
        return result("error", ["time_not_measured_on_a_valid_update_group"], groups=[reserve, timed])
    return result("pass", [], record_only=True, seconds_per_group=seconds, windows=timed["windows"],
                  seconds_per_window=seconds / timed["windows"], groups=[reserve, timed], checkpoint="M-1",
                  scope="time with the trainer's update procedure (not train_epoch)",
                  note="synthetic L; not a real-data time (matrix 3.9 V-CAP-2)")


CASES = REGISTRY.cases
