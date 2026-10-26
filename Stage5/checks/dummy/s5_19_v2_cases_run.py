"""S5-19 S19-4e-3: V2 cases that save / resume, infer and measure capacity on the GPU with the real PointNeXt-S
(matrix 3.7 V-SR-2, 3.8 V-INF-1 / V-INF-3, 3.9 V-CAP-1 / V-CAP-2). Synthetic inputs only."""

from __future__ import annotations

import json
import math
import random
import time
from typing import Any

import numpy as np
import torch

import s5_19_v1_fixtures as fx
import s5_19_v2_fixtures as gx
import s5_19_verify_common as vc
from s5_19_v1_support import Registry, combine, from_comparator, g_compare, result, verdict

REGISTRY = Registry()
case = REGISTRY.case
SEED = 42


def _gpu_setup() -> dict[str, Any]:
    return {"device": gx.require_cuda()}


# ---- V-SR-2 ------------------------------------------------------------------------------------------------


def _sr2_setup():
    shared = _gpu_setup()
    root = fx.work_dir("v2_sr2")
    shared.update(root=root, run=gx.GpuRun(root / "inputs"))
    return shared


def _raw_rng() -> dict[str, Any]:
    """The live global RNG states (Python, NumPy, torch CPU / CUDA), not their saved form."""
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": [s.clone() for s in torch.cuda.get_rng_state_all()]}


def _same_raw_rng(a, b) -> dict[str, bool]:
    return {"python": a["python"] == b["python"],
            "numpy": a["numpy"][0] == b["numpy"][0] and np.array_equal(a["numpy"][1], b["numpy"][1])
            and tuple(a["numpy"][2:]) == tuple(b["numpy"][2:]),
            "torch_cpu": torch.equal(a["torch_cpu"], b["torch_cpu"]),
            "torch_cuda": len(a["torch_cuda"]) == len(b["torch_cuda"])
            and all(torch.equal(x, y) for x, y in zip(a["torch_cuda"], b["torch_cuda"]))}


def _saved_matches_raw(saved, raw) -> dict[str, bool]:
    """stage5.s519.runtime.capture_rng's record against the live states it was taken from."""
    version, internal, gauss = raw["python"]
    name, keys, pos, has_gauss, cached = raw["numpy"]
    return {"python": saved["python"]["version"] == version and list(saved["python"]["internal"]) == list(internal)
            and saved["python"]["gauss"] == gauss,
            "numpy": saved["numpy"]["name"] == name and saved["numpy"]["pos"] == pos
            and saved["numpy"]["has_gauss"] == has_gauss and saved["numpy"]["cached_gaussian"] == cached
            and np.array_equal(saved["numpy"]["keys"].numpy().astype(np.uint32), keys),
            "torch_cpu": torch.equal(saved["torch_cpu"], raw["torch_cpu"]),
            "torch_cuda": len(saved["torch_cuda"]) == len(raw["torch_cuda"])
            and all(torch.equal(x, y) for x, y in zip(saved["torch_cuda"], raw["torch_cuda"]))}


@case("V-SR-2", setup=_sr2_setup)
def sr_2(shared, preset):
    """Save at the epoch-1 boundary (training CLI on the GPU), resume, and compare with the model that was NOT saved
    (its state captured when the checkpoint payload was built): (a) state E, (b) forward F, (c) next backward G
    (L-1 from three checkpoint-free repeats on the unsaved model). Parameter differences after several updates are
    not part of the criterion (matrix K3)."""
    import train_stage5_s5_19 as cli
    from stage5.s519.run_state import resume_run

    device, srun = shared["device"], shared["run"]
    out = shared["root"] / preset
    captured: dict[str, Any] = {}
    original_payload, original_record = cli.checkpoint_payload, cli.s519_epoch_record

    def capture_record(**kwargs):
        # The live states at the save boundary (report 51.2-R2): RNG right before it is recorded, the sampler object.
        captured["raw_rng"] = _raw_rng()
        record = original_record(**kwargs)
        sampler, epoch = kwargs["sampler"], kwargs["epoch"]
        captured["sampler_state"] = sampler.state_dict(next_epoch=epoch + 1)
        captured["epoch_record"] = sampler.epoch_record(epoch)
        captured["next_order"] = sampler.order(epoch + 1)
        return record

    def capture_payload(**kwargs):
        payload = original_payload(**kwargs)
        captured["model"] = {k: v.detach().to("cpu").clone() for k, v in kwargs["model"].state_dict().items()}
        captured["optimizer"] = gx.deep_state(kwargs["optimizer"].state_dict())
        captured["saved_rng"] = gx.deep_state(payload["s519"]["rng"])
        captured["saved_sampler"] = dict(payload["s519"]["sampler"])
        captured["counters"] = dict(payload["s519"]["counters"])
        return payload

    with fx.patched(cli, "s519_epoch_record", capture_record), fx.patched(cli, "checkpoint_payload", capture_payload):
        code = srun.main(preset, SEED, "new", 1, out)
    if code != 0 or "model" not in captured or "raw_rng" not in captured:
        return result("error", ["fixture_run_failed"], exit_code=code)
    run = fx.run_dir(out, preset, SEED)
    checkpoint = fx.load_checkpoint(run.epoch_dir(1) / "checkpoint.pt")
    info = json.loads(run.run_json.read_text(encoding="utf-8"))
    resumed = resume_run(run=run, identity=srun.identity(preset, SEED, out),
                         requested_active_sha256=info["active_sha256"],
                         requested_contract=checkpoint["s519"]["training_contract"],
                         requested_settings=info["settings"], make_optimizer=fx.make_optimizer, num_videos=2,
                         index_fingerprint=srun.inputs()["base_index_fingerprint"], device=device)
    # (a) immediately after the resume (the RNG is restored last): nothing else has run yet.
    after_resume = _raw_rng()
    saved_vs_live = _saved_matches_raw(captured["saved_rng"], captured["raw_rng"])
    resumed_vs_live = _same_raw_rng(after_resume, captured["raw_rng"])
    state_checks = {
        "model": fx.states_equal({k: v.detach().to("cpu") for k, v in resumed.model.state_dict().items()},
                                 captured["model"]),
        "optimizer": fx.states_equal(gx.to_cpu(resumed.optimizer.state_dict()), captured["optimizer"]),
        "counters": resumed.counters == captured["counters"],
        "sampler_saved_equals_live": captured["saved_sampler"] == captured["sampler_state"],
        "sampler_state": resumed.next_epoch == 2
        and resumed.sampler.state_dict(next_epoch=resumed.next_epoch) == captured["sampler_state"],
        "sampler_epoch_record": resumed.sampler.epoch_record(1) == captured["epoch_record"],
        "sampler_next_order": resumed.sampler.order(2) == captured["next_order"],
        **{f"rng_saved_equals_live_{k}": v for k, v in saved_vs_live.items()},
        **{f"rng_resumed_equals_live_{k}": v for k, v in resumed_vs_live.items()},
    }
    unsaved = gx.build_gpu(preset, device)
    unsaved.load_state_dict({k: v.to(device) for k, v in captured["model"].items()}, strict=True)
    unsaved.train()
    resumed.model.train()
    batch = gx.gpu_video((6000, 5000), gx.S_INPUT + 15, device)
    with torch.no_grad():
        a = gx.video_pass(unsaved, batch, use_checkpoint=False, backward=False)
        b = gx.video_pass(resumed.model, batch, use_checkpoint=False, backward=False)
    snap = gx.snapshot(unsaved)
    repeats = [gx.restored_pass(unsaved, snap, batch, use_checkpoint=False) for _ in range(3)]
    after = gx.video_pass(resumed.model, batch, use_checkpoint=True)
    return combine({"a_state_E": verdict(state_checks),
                    "b_forward_F": from_comparator("forward", vc.compare_forward(a["logits"], b["logits"], a["s"],
                                                                                 b["s"])),
                    "c_next_backward_G": g_compare(repeats[0]["grads"], after["grads"],
                                                   [r["grads"] for r in repeats],
                                                   comparison_path="resumed model, checkpoint (M-1) vs the unsaved "
                                                                   "model checkpoint-free")})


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
