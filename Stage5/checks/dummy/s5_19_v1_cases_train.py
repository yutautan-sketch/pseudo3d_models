"""S5-19 S19-4e-2: V1 cases for the video loss and update boundaries, the sampler, save / resume and provenance
(matrix 3.5, 3.6, 3.7 V-SR-1 / V-SR-3, 3.10 V-PROV-1). CPU only, FX-STUB, synthetic videos and runs."""

from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

import s5_19_v1_fixtures as fx
import s5_19_verify_common as vc
from s5_19_v1_support import (Registry, combine, from_comparator, g_compare, raises, result, stop_code, stops,
                              verdict)

REGISTRY = Registry()
case = REGISTRY.case
CPU = torch.device("cpu")
SEED = 42


def _stub_setup():
    fx.install_stub_backbone()
    return {}


def _named_grads(model) -> "OrderedDict[str, torch.Tensor | None]":
    return OrderedDict((n, None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters())


def _video_z(path: Path) -> float:
    """Z of a single-window video straight from its H5 labels (Policy 3.2: sum of class weights)."""
    import h5py

    from stage5.s519.config import CLASS_WEIGHT

    with h5py.File(path, "r") as handle:
        labels = handle["annotation/point_label"][:].astype(np.int64)
        valid = handle["annotation/valid_mask"][:].astype(bool)
    supervised = valid & (labels != -1)
    return float(np.sum(supervised & (labels == 0)) * CLASS_WEIGHT[0] + np.sum(supervised & (labels == 1)) * CLASS_WEIGHT[1])


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else abs(a - b)


def _specs_by_order(n: int, unsupervised_positions, *, frames: int = 8, epoch: int = 1) -> tuple[list, list[int]]:
    """Labels assigned so that the given positions of the epoch order are unsupervised (groups are controlled)."""
    order = fx.epoch_order(SEED, n, epoch)
    unsupervised = {order[i] for i in unsupervised_positions}
    return [(frames, "unsupervised" if i in unsupervised else "mixed") for i in range(n)], order


def _instrumented_epoch(setup, *, epoch: int = 1, capture_clips: bool = False, capture_steps: bool = False):
    """train_epoch with an event log (visit / forward / clip / step) and optional gradient snapshots."""
    import stage5.s519.trainer as trainer

    model, optimizer = setup["model"], setup["optimizer"]
    log: list[tuple] = []
    clips: list[Any] = []
    steps: list[dict[str, Any]] = []
    original_load, original_forward = trainer.load_video, model.forward_video
    original_clip, original_step = torch.nn.utils.clip_grad_norm_, optimizer.step

    def load(dataset, entry):
        log.append(("visit", entry.h5_index))
        return original_load(dataset, entry)

    def forward(windows, *, use_checkpoint):
        log.append(("forward", len(windows)))
        return original_forward(windows, use_checkpoint=use_checkpoint)

    def clip(parameters, max_norm, *args, **kwargs):
        parameters = list(parameters)
        if capture_clips:
            clips.append(_named_grads(model))
        norm = original_clip(parameters, max_norm, *args, **kwargs)
        log.append(("clip", float(norm)))
        return norm

    def step(*args, **kwargs):
        if capture_steps:
            steps.append({"grads": _named_grads(model), "state": fx.state_items(model)})
        log.append(("step",))
        return original_step(*args, **kwargs)

    model.forward_video, optimizer.step = forward, step
    try:
        with fx.patched(trainer, "load_video", load), fx.patched(torch.nn.utils, "clip_grad_norm_", clip):
            epoch_result = trainer.train_epoch(model=model, optimizer=optimizer, dataset=setup["dataset"],
                                               index=setup["index"], sampler=setup["sampler"], epoch=epoch,
                                               device=CPU)
    finally:
        del model.forward_video
        optimizer.step = original_step
    return epoch_result, log, clips, steps


def _reference_group_grads(preset, state, setup, videos, *, use_checkpoint, clip_norm=None):
    """Gradient of S_G / Z_G for the given videos from `state`, optionally clipped like the trainer (coefficient
    max_norm / (norm + 1e-6), clamped to 1). use_checkpoint is explicit: the L-1 noise repeats run without it."""
    from stage5.s519.loss import video_loss
    from stage5.s519.video_data import load_video

    model = fx.build(preset)
    model.load_state_dict(state)
    model.zero_grad(set_to_none=True)
    total_s, total_z = None, 0.0
    for h5_index in videos:
        video = load_video(setup["dataset"], setup["index"].videos[h5_index])
        batches = [w.batch for w in video.windows]
        loss = video_loss(model.forward_video(batches, use_checkpoint=use_checkpoint), batches)
        if loss.z_v > 0:
            total_s = loss.s_v if total_s is None else total_s + loss.s_v
        total_z += loss.z_v
    (total_s / total_z).backward()
    grads = _named_grads(model)
    if clip_norm is not None:
        coefficient = min(1.0, 10.0 / (clip_norm + 1e-6))
        grads = OrderedDict((k, None if g is None else g * coefficient) for k, g in grads.items())
    return grads


# ---- V-LOSS-1 ----------------------------------------------------------------------------------------------


class _Float64Dataset:
    """Dataset proxy: points / features as float64 (V-LOSS-1 compares the aggregation in float64)."""

    def __init__(self, base) -> None:
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, index):
        sample = dict(self._base[index])
        sample["points"], sample["features"] = sample["points"].double(), sample["features"].double()
        return sample


class _CaptureOptimizer:
    """Records the gradients the trainer hands to step(); performs no update."""

    def __init__(self, model) -> None:
        self.model = model
        self.captured: list[Any] = []
        self.param_groups = [{"params": list(model.parameters()), "lr": 0.0}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.model.zero_grad(set_to_none=True)

    def step(self) -> None:
        self.captured.append(_named_grads(self.model))


@case("V-LOSS-1", setup=_stub_setup)
def loss_1(_shared, condition):
    import stage5.s519.adapter as adapter_module
    import stage5.s519.model as model_module
    from stage5.s519.loss import video_loss
    from stage5.s519.trainer import train_epoch
    from stage5.s519.video_data import VideoIndex, load_video

    preset = condition.split("_")[0]
    model = fx.build(preset).double()
    fx.set_nonzero_fusion(model)
    base = fx.training_setup(preset, [(24, "mixed"), (8, "mixed")], model=model)
    data = _Float64Dataset(base["dataset"])
    index = VideoIndex(data)
    original_check = adapter_module.check_window_input

    def check_float64(points, features, *, feature_dim):
        # Test-only: the float32 contract check is applied to a float32 copy, the forward runs in float64.
        return original_check(points.float(), features.float(), feature_dim=feature_dim)

    capture = _CaptureOptimizer(model)
    with fx.patched(adapter_module, "check_window_input", check_float64), \
            fx.patched(model_module, "check_window_input", check_float64):
        epoch = train_epoch(model=model, optimizer=capture, dataset=data, index=index, sampler=base["sampler"],
                            epoch=1, device=CPU)
        group = epoch.group_records[0]
        model.zero_grad(set_to_none=True)
        total_s, total_z = None, 0.0
        for h5_index in group.videos:
            video = load_video(data, index.videos[h5_index])
            batches = [w.batch for w in video.windows]
            loss = video_loss(model.forward_video(batches, use_checkpoint=False), batches)
            total_s = loss.s_v if total_s is None else total_s + loss.s_v
            total_z += loss.z_v
        (total_s / total_z).backward()
    norm = group.grad_norm_before_clip
    coefficient = min(1.0, 10.0 / (norm + 1e-6))
    reference = OrderedDict((k, None if g is None else g * coefficient) for k, g in _named_grads(model).items())
    if len(capture.captured) != 1 or epoch.groups != 1:
        return result("error", ["fixture_not_one_group"], groups=epoch.groups)
    comparison = vc.loss_equivalence(reference, capture.captured[0])
    return from_comparator("loss_equivalence", comparison, grad_norm_before_clip=norm,
                           clip_coefficient=coefficient, videos=list(group.videos))


# ---- V-LOSS-2 (Policy 3.4 items 1-10) ----------------------------------------------------------------------


def _kinds(log) -> list[str]:
    return [entry[0] for entry in log]


@case("V-LOSS-2", setup=_stub_setup)
def loss_2(_shared, condition):
    from stage5.s519.trainer import train_epoch

    item = int(condition[len("item"):])
    if item in (1, 7):
        n, unsupervised = (4, (0, 1)) if item == 1 else (6, (2, 3))
        specs, order = _specs_by_order(n, unsupervised)
        setup = fx.training_setup("C0", specs)
        epoch, log, _clips, _steps = _instrumented_epoch(setup)
        records = epoch.group_records
        if item == 1:
            first_step = _kinds(log).index("step") if "step" in _kinds(log) else -1
            fourth_visit = [i for i, e in enumerate(log) if e[0] == "visit"][3]
            return verdict({
                "skip_recorded": epoch.zero_denominator_skips == 1 and not records[0].updated
                and records[0].grad_norm_before_clip is None and records[0].sum_z == 0.0,
                "update_count_not_advanced": epoch.updates == 1 and _kinds(log).count("step") == 1,
                "no_step_in_skipped_group": first_step > fourth_visit,
                "other_group_updated": records[1].updated,
            }, groups=[r.videos for r in records])
        expected = ["clip", "step", "clip", "step"]
        clip_norms = [e[1] for e in log if e[0] == "clip"]
        return verdict({
            "one_clip_per_update_then_step": [k for k in _kinds(log) if k in ("clip", "step")] == expected,
            "no_clip_in_skipped_group": not records[1].updated and records[1].grad_norm_before_clip is None,
            "clip_norms_recorded": clip_norms == [records[0].grad_norm_before_clip, records[2].grad_norm_before_clip],
        }, events=[k for k in _kinds(log) if k != "forward"])
    if item == 2:
        specs, order = _specs_by_order(2, (1,))
        setup = fx.training_setup("C0", specs)
        epoch, log, _c, _s = _instrumented_epoch(setup)
        record = epoch.group_records[0]
        z_supervised = _video_z(setup["paths"][order[0]])
        return verdict({"group_kept_and_updated": record.updated and record.visits == 2,
                        "unsupervised_video_forwarded": _kinds(log).count("forward") == 2 and epoch.windows == 2,
                        "only_supervised_backward": record.supervised_videos == 1,
                        "z_of_supervised_video_only": _rel(record.sum_z, z_supervised) <= 1e-6},
                       sum_z=record.sum_z, expected_z=z_supervised)
    if item == 3:
        specs, order = _specs_by_order(5, (2, 3))
        setup = fx.training_setup("C0", specs)
        epoch, _log, _c, _s = _instrumented_epoch(setup)
        records = epoch.group_records
        return verdict({"groups_are_order_chunks": [r.videos for r in records] == [order[0:2], order[2:4], order[4:]],
                        "unsupervised_visits_counted": [r.visits for r in records] == [2, 2, 1],
                        "not_extended_or_regrouped": not records[1].updated and epoch.groups == 3})
    if item in (4, 5, 6):
        specs, order = _specs_by_order(3, ())
        setup = fx.training_setup("C0", specs)
        epoch, log, _c, steps = _instrumented_epoch(setup, capture_steps=(item == 5))
        records = epoch.group_records
        if item == 4:
            visits = Counter(e[1] for e in log if e[0] == "visit")
            z_last = _video_z(setup["paths"][order[2]])
            return verdict({"real_video_count": epoch.visits == 3 and [r.visits for r in records] == [2, 1],
                            "each_video_once_no_repeat": visits == Counter({0: 1, 1: 1, 2: 1}),
                            "no_padding_in_denominator": _rel(records[-1].sum_z, z_last) <= 1e-6})
        if item == 5:
            last = records[-1]
            repeats = [_reference_group_grads("C0", steps[-1]["state"], setup, last.videos, use_checkpoint=False,
                                              clip_norm=last.grad_norm_before_clip) for _ in range(3)]
            return combine({"record": verdict({"remainder_group_updated_once": last.remainder and last.updated
                                               and epoch.remainder_groups == 1 and len(steps) == 2}),
                            "own_S_over_Z": g_compare(repeats[0], steps[-1]["grads"], repeats,
                                                      comparison_path="trainer step gradients (M-1) vs "
                                                                      "checkpoint-free S/Z reference")})
        return verdict({"no_gradient_left": all(p.grad is None for p in setup["model"].parameters()),
                        "every_group_finished": epoch.groups == 2 and epoch.updates + epoch.zero_denominator_skips == 2,
                        "last_event_is_step": _kinds(log)[-1] == "step"})
    if item == 8:
        specs, _order = _specs_by_order(4, ())
        setup = fx.training_setup("C0", specs)
        lr_before = setup["optimizer"].param_groups[0]["lr"]
        epoch, log, _c, _s = _instrumented_epoch(setup)
        return verdict({"lr_constant": lr_before == setup["optimizer"].param_groups[0]["lr"] == 1e-3,
                        "real_update_counter": epoch.updates == _kinds(log).count("step") == 2})
    if item == 9:
        setup = fx.training_setup("C0", [(8, "unsupervised"), (8, "mixed")], nan_video=0)
        code = stop_code(train_epoch, model=setup["model"], optimizer=setup["optimizer"], dataset=setup["dataset"],
                         index=setup["index"], sampler=setup["sampler"], epoch=1, device=CPU)
        return verdict({"non_finite_stops_not_skips": code == "non_finite_input"}, observed=code)
    if item == 10:
        setup = fx.training_setup("C0", [(8, "unsupervised"), (8, "unsupervised")])
        code = stop_code(train_epoch, model=setup["model"], optimizer=setup["optimizer"], dataset=setup["dataset"],
                         index=setup["index"], sampler=setup["sampler"], epoch=1, device=CPU)
        return verdict({"epoch_zero_supervision_stops": code == "epoch_zero_supervision"}, observed=code)
    raise KeyError(condition)


# ---- V-LOSS-3 / V-LOSS-4 -----------------------------------------------------------------------------------


@case("V-LOSS-3", setup=_stub_setup)
def loss_3(_shared, condition):
    from stage5.s519.config import CLASS_WEIGHT
    from stage5.s519.loss import video_loss, window_loss_terms
    from stage5.s519.video_data import load_video

    weight = torch.tensor(CLASS_WEIGHT, dtype=torch.float32)
    if condition == "overlap_occurrences":
        setup = fx.training_setup("C0", [(24, "mixed")])
        video = load_video(setup["dataset"], setup["index"].videos[0])
        batches = [w.batch for w in video.windows]
        with torch.no_grad():
            logits = setup["model"].forward_video(batches, use_checkpoint=False)
            loss = video_loss(logits, batches)
        z_manual = s_manual = 0.0
        seen: dict[int, float] = {}
        for window_logits, batch in zip(logits, batches):
            labels, valid = batch["labels"][0], batch["valid_mask"][0]
            supervised = valid & (labels != -1)
            w = torch.tensor(CLASS_WEIGHT, dtype=torch.float64)[labels[supervised]]
            log_p = torch.log_softmax(window_logits[0].double(), dim=-1)[supervised]
            z_manual += float(w.sum())
            s_manual += float((-w * log_p.gather(1, labels[supervised].unsqueeze(1)).squeeze(1)).sum())
            for point, value in zip(batch["point_indices"][0][supervised].tolist(), w.tolist()):
                seen[point] = value
        z_dedup = math.fsum(seen.values())
        # 24 frames, size 16 / stride 8 / tail: [0-15] and [8-23] (the window that reaches the last frame is the last
        # one), 1600 points each, frames 8-15 (800 points) in both. Written out here, not taken from the generator.
        ranges = [(w.start_frame, w.end_frame) for w in video.windows]
        occurrences = Counter(p for b in batches for p in b["point_indices"][0].tolist())
        overlap_points = sum(1 for count in occurrences.values() if count >= 2)
        return verdict({"z_counts_every_occurrence": _rel(loss.z_v, z_manual) <= 1e-6,
                        "s_counts_every_occurrence": _rel(loss.s_value, s_manual) <= 1e-5,
                        "windows_16_8_tail": ranges == [(0, 15), (8, 23)]
                        and [w.num_points for w in video.windows] == [1600, 1600],
                        "overlap_800_points_twice": overlap_points == 800 and max(occurrences.values()) == 2,
                        "occurrences_exceed_deduplicated": z_manual > z_dedup * (1 + 1e-6)},
                       windows=ranges, points=[w.num_points for w in video.windows], overlap_points=overlap_points,
                       z_v=loss.z_v, z_manual=z_manual, z_deduplicated=z_dedup)
    if condition == "unsupervised_window_zero_in_graph":
        model = fx.build("C1-1")
        fx.set_nonzero_fusion(model)
        supervised, unsupervised = fx.window_batch(800, seed=1), fx.window_batch(900, seed=2, labels="unsupervised")
        logits = model.forward_video([supervised, unsupervised], use_checkpoint=False)
        s_w, z_w, count = window_loss_terms(logits[1], unsupervised, weight)
        changed = dict(unsupervised)
        changed["features"] = unsupervised["features"] + 0.5
        with torch.no_grad():
            other = model.forward_video([supervised, changed], use_checkpoint=False)
        context_kept = vc.compare_forward([logits[0].detach()], [other[0]])["status"] == "fail"
        return verdict({"zero_term_in_graph": float(s_w) == 0.0 and s_w.requires_grad,
                        "no_supervision": float(z_w) == 0.0 and count == 0,
                        "window_still_in_context": context_kept})
    if condition == "large_logits_zero_term":
        unsupervised = fx.window_batch(900, seed=3, labels="unsupervised")
        logits = torch.empty(1, 900, 2)
        logits[..., 0], logits[..., 1] = 1e38, -1e38
        s_w, z_w, count = window_loss_terms(logits, unsupervised, weight)
        loss = video_loss([logits], [unsupervised])
        return verdict({"zero_and_finite": float(s_w) == 0.0 and math.isfinite(float(s_w)),
                        "video_sum_zero": loss.s_value == 0.0 and loss.z_v == 0.0})
    if condition == "labels_shape_refused":
        batch = fx.window_batch(800, seed=4)
        logits = torch.zeros(1, 800, 2)
        column = dict(batch, labels=batch["labels"].reshape(800, 1), valid_mask=batch["valid_mask"].reshape(800, 1))
        flat = dict(batch, labels=batch["labels"].reshape(800), valid_mask=batch["valid_mask"].reshape(800))
        return stops({"labels_N_by_1": (lambda: window_loss_terms(logits, column, weight), "window_shape_invalid"),
                      "labels_flat": (lambda: window_loss_terms(logits, flat, weight), "window_shape_invalid")})
    raise KeyError(condition)


@case("V-LOSS-4", setup=_stub_setup)
def loss_4(_shared, condition):
    specs, order = _specs_by_order(4, ())
    setup = fx.training_setup("C0", specs)
    initial = fx.state_items(setup["model"])
    epoch, log, clips, _steps = _instrumented_epoch(setup, capture_clips=(condition == "clip_once_after_division"))
    if condition == "no_step_inside_group":
        per_group = ["visit", "forward", "visit", "forward", "clip", "step"]
        return verdict({"step_only_after_whole_group": _kinds(log) == per_group * 2,
                        "one_step_per_group": epoch.updates == 2})
    if condition == "clip_once_after_division":
        repeats = [_reference_group_grads("C0", initial, setup, epoch.group_records[0].videos, use_checkpoint=False)
                   for _ in range(3)]
        return combine({"once": verdict({"one_clip_per_update": len(clips) == epoch.updates == 2}),
                        "divided_before_clip": g_compare(repeats[0], clips[0], repeats,
                                                         comparison_path="trainer gradients at the clip call (M-1) "
                                                                         "vs checkpoint-free S_G/Z_G reference")})
    raise KeyError(condition)


# ---- V-SMP -------------------------------------------------------------------------------------------------


@case("V-SMP-1", setup=_stub_setup)
def smp_1(_shared, condition):
    if condition == "same_seed_all_presets":
        root = fx.work_dir("smp1")
        paths = fx.write_videos(root, [(8, "mixed")] * 5)
        observed = {}
        for preset in vc.PRESETS:
            setup = _setup_on(preset, paths)
            orders = []
            for epoch in (1, 2):
                result_epoch, log, _c, _s = _instrumented_epoch(setup, epoch=epoch)
                orders.append(([e[1] for e in log if e[0] == "visit"], [r.videos for r in result_epoch.group_records]))
            observed[preset] = orders
        expected = [fx.epoch_order(SEED, 5, e) for e in (1, 2)]
        reference = observed["C0"]
        return verdict({"same_order_every_preset": all(v == reference for v in observed.values()),
                        "order_is_sampler_order": [o[0] for o in reference] == expected,
                        "groups_are_k2_chunks": all(o[1] == [o[0][i:i + 2] for i in range(0, 5, 2)] for o in reference)})
    if condition == "seeds_differ":
        sequences = {seed: [fx.epoch_order(seed, 8, e) for e in (1, 2, 3)] for seed in (42, 100, 200)}
        return verdict({"pairwise_different": len({json.dumps(v) for v in sequences.values()}) == 3,
                        "epochs_differ_within_seed": all(len({json.dumps(o) for o in v}) > 1 for v in sequences.values())})
    if condition == "independent_of_module_rng":
        before = [fx.epoch_order(SEED, 8, e) for e in (1, 2)]
        torch.rand(1000)
        np.random.rand(100)
        random.random()
        fx.build("C2-4")
        after = [fx.epoch_order(SEED, 8, e) for e in (1, 2)]
        return verdict({"order_unchanged": before == after})
    raise KeyError(condition)


def _setup_on(preset, paths):
    """training_setup over existing videos (the same files for every preset)."""
    from stage5.evaluation import roles
    from stage5.s519.video_data import VideoEpochSampler, VideoIndex, ordered_index_fingerprint

    data = fx.dataset(paths)
    index = VideoIndex(data)
    model = fx.build(preset, SEED)
    sampler = VideoEpochSampler(run_seed=SEED, num_videos=len(index), index_fingerprint=ordered_index_fingerprint(
        roles.list_identities(paths, label="train_core")))
    return {"model": model, "optimizer": fx.make_optimizer(model), "dataset": data, "index": index,
            "sampler": sampler, "paths": paths}


@case("V-SMP-2", setup=_stub_setup)
def smp_2(_shared, _condition):
    n = 7
    permutations = all(sorted(fx.epoch_order(SEED, n, e)) == list(range(n)) for e in range(1, 21))
    setup = fx.training_setup("C0", [(8, "mixed")] * n)
    epoch, log, _c, _s = _instrumented_epoch(setup)
    visits = Counter(e[1] for e in log if e[0] == "visit")
    return verdict({"every_epoch_a_permutation": permutations,
                    "each_video_once": visits == Counter({i: 1 for i in range(n)}),
                    "no_window_dropped": epoch.windows == len(setup["dataset"].samples)})


# ---- run helpers (synthetic CLI runs) ----------------------------------------------------------------------

DROP_KEYS = ("seconds", "attempt_id", "utc", "created_utc")


def _strip(value):
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in DROP_KEYS}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def _checkpoint(root: Path, preset: str, epoch: int):
    return fx.load_checkpoint(fx.run_dir(root, preset, SEED).epoch_dir(epoch) / "checkpoint.pt")


def _same_training_state(a, b) -> dict[str, bool]:
    sa, sb = a["s519"], b["s519"]
    return {
        "model": fx.states_equal(a["model"], b["model"]),
        "optimizer": fx.states_equal(a["optimizer"], b["optimizer"]),
        "counters": sa["counters"] == sb["counters"],
        "history": _strip(sa["history"]) == _strip(sb["history"]),
        "best": sa["best"] == sb["best"] and a["best_score"] == b["best_score"],
        "sampler_and_epoch_record": sa["sampler"] == sb["sampler"] and sa["epoch_record"] == sb["epoch_record"],
        "rng": fx.states_equal(sa["rng"], sb["rng"]),
        "data_order_and_groups": _strip(a["train_metrics"]) == _strip(b["train_metrics"]),
        "validation": _strip(a["val_metrics"]) == _strip(b["val_metrics"]),
    }


def _ledger(run) -> list[dict[str, Any]]:
    return [json.loads(line) for line in run.ledger.read_text(encoding="utf-8").splitlines() if line.strip()]


def _start_changes(run) -> list[Any]:
    """changed_settings of each attempt_start (Policy 7.2.5, report 185 V0-R3)."""
    return [e.get("changed_settings") for e in _ledger(run) if e.get("event") == "attempt_start"]


def _number_or_none(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0)


def _memory_form(memory) -> bool:
    """Report 195.3 (D-15): VmRSS / VmHWM of the main process in bytes, None only when unreadable; HWM >= RSS."""
    if not isinstance(memory, dict) or not {"rss_bytes", "rss_high_water_bytes"} <= set(memory):
        return False
    rss, hwm = memory["rss_bytes"], memory["rss_high_water_bytes"]
    if not (_number_or_none(rss) and _number_or_none(hwm)):
        return False
    return rss is None or hwm is None or hwm >= rss


def _startup_and_memory(run) -> dict[str, bool]:
    """Report 195.3 (D-14/15): every attempt_start carries the start-up record, every attempt_end and epoch_complete
    the main-process memory. Values are only checked for form: one CPU process runs many mains (HWM carries them)."""
    ledger = _ledger(run)
    starts = [e for e in ledger if e.get("event") == "attempt_start"]
    ends = [e for e in ledger if e.get("event") == "attempt_end"]
    epochs = [e for e in ledger if e.get("event") == "epoch_complete"]
    keys = {"main_entry_utc", "clock", "main_entry_to_attempt_start_seconds"}

    def startup_ok(entry) -> bool:
        s = entry.get("startup")
        return (isinstance(s, dict) and set(s) == keys and s["clock"] == "time.monotonic"
                and isinstance(s["main_entry_utc"], str) and s["main_entry_utc"] <= entry["utc"]
                and isinstance(s["main_entry_to_attempt_start_seconds"], float)
                and s["main_entry_to_attempt_start_seconds"] >= 0)

    return {"startup_at_every_attempt_start": bool(starts) and all(startup_ok(e) for e in starts),
            "memory_at_every_attempt_end": bool(ends) and all(_memory_form(e.get("process_memory")) for e in ends),
            "high_water_at_every_epoch": bool(epochs) and all(_memory_form(e.get("resources")) for e in epochs)}


def _once(exception_message: str):
    """A wrapper factory: the first call raises RuntimeError, later calls run the original."""
    def factory(original):
        state = {"raised": False}

        def wrapped(*args, **kwargs):
            if not state["raised"]:
                state["raised"] = True
                raise RuntimeError(exception_message)
            return original(*args, **kwargs)
        return wrapped
    return factory


def _sr1_setup():
    fx.install_stub_backbone()
    root = fx.work_dir("sr1")
    return {"root": root, "run": fx.SyntheticRun(root / "inputs"), "cache": {}}


def _finalize_base(shared):
    """A C0 run stopped after epoch 19, and the reference: its copy completed normally (epoch 20 + finalisation)."""
    cache = shared["cache"]
    if "base" not in cache:
        srun, root = shared["run"], shared["root"]
        base = root / "base19"
        srun.main("C0", SEED, "new", 19, base)
        reference = root / "reference"
        fx.copy_run(fx.run_dir(base, "C0", SEED).root, fx.run_dir(reference, "C0", SEED).root)
        srun.main("C0", SEED, "resume", 20, reference)
        cache["base"], cache["reference"] = base, reference
    return cache["base"], cache["reference"]


def _aux_without_manifest_hash(run) -> dict[str, Any]:
    aux = json.loads((run.root / "aux_best.json").read_text(encoding="utf-8"))
    return {k: v for k, v in aux.items() if k != "manifest_sha256"}


def _finalize_case(shared, name, patch_owner, patch_name, factory):
    from stage5.s519.run_state import run_is_complete, verify_run
    from stage5.utils.split_identity import file_sha256

    base, reference = _finalize_base(shared)
    srun = shared["run"]
    target = shared["root"] / name
    fx.copy_run(fx.run_dir(base, "C0", SEED).root, fx.run_dir(target, "C0", SEED).root)
    with fx.patched(patch_owner, patch_name, factory(getattr(patch_owner, patch_name))):
        failed = raises(srun.main, RuntimeError, "C0", SEED, "resume", 20, target)
    run = fx.run_dir(target, "C0", SEED)
    complete_after_failure = run_is_complete(run)
    # Report 189 V0-R4: the refusal is tried on a copy of THIS state -- all 20 epochs complete, the run not finalised --
    # so that the launch reaches the finalize_only branch. A copy of base19 would stop in resume_run instead.
    other_root = shared["root"] / f"{name}_other_setting"
    fx.copy_run(run.root, fx.run_dir(other_root, "C0", SEED).root)
    other = fx.run_dir(other_root, "C0", SEED)
    reaches_finalize_only = (verify_run(other, srun.identity("C0", SEED, other_root)) == list(range(1, 21))
                             and not run_is_complete(other))
    other_info = json.loads(other.run_json.read_text(encoding="utf-8"))
    other_info["settings"]["num_workers"] = 4
    other.run_json.write_text(json.dumps(other_info), encoding="utf-8")

    def snapshot() -> dict[str, str]:
        return {str(p.relative_to(other.root)): file_sha256(p) for p in sorted(other.root.rglob("*")) if p.is_file()}

    before_refusal = snapshot()
    refused = stop_code(srun.main, "C0", SEED, "resume", 20, other_root)
    unchanged_by_refusal = snapshot() == before_refusal and not run_is_complete(other)
    recovered = srun.main("C0", SEED, "resume", 20, target)
    saved_dir = json.loads(run.run_json.read_text(encoding="utf-8"))["settings"]["output_dir"]
    copied = {"output_dir": {"saved": saved_dir, "requested": str(target.resolve())}}
    ref = fx.run_dir(reference, "C0", SEED)
    aux = json.loads((run.root / "aux_best.json").read_text(encoding="utf-8"))
    ledger = _ledger(run)
    pointers = {p: json.loads(run.pointer(p).read_text(encoding="utf-8"))["epoch"] for p in ("latest", "best")}
    ref_pointers = {p: json.loads(ref.pointer(p).read_text(encoding="utf-8"))["epoch"] for p in ("latest", "best")}
    # The base stopped at epoch 19: the first resume trains epoch 20 and fails in its finalisation, the recovery is finalize_only.
    modes = [e.get("mode") for e in ledger if e.get("event") == "attempt_start"]
    return verdict({
        "attempt_modes": modes == ["new", "resume", "finalize_only"],
        "changes_recorded_at_each_attempt": _start_changes(run) == [{}, copied, copied],
        "refusal_fixture_reaches_finalize_only": reaches_finalize_only,
        "other_setting_refused_at_finalize": refused == "resume_change_refused",
        "refusal_leaves_the_run_unchanged": unchanged_by_refusal,
        "injected_failure_raised": failed is None and not complete_after_failure,
        "recovery_completes": recovered == 0 and run_is_complete(run),
        "epochs_not_retrained": verify_run(run, srun.identity("C0", SEED, target)) == list(range(1, 21))
        and sum(1 for e in ledger if e.get("event") == "epoch_complete") == 20,
        "aux_equals_uninterrupted": _aux_without_manifest_hash(run) == _aux_without_manifest_hash(ref),
        "aux_names_own_manifest": aux.get("status") != "selected"
        or aux["manifest_sha256"] == file_sha256(run.manifest_path(aux["epoch"])),
        "pointers_equal": pointers == ref_pointers,
        "single_run_complete": sum(1 for e in ledger if e.get("event") == "run_complete") == 1,
        "failure_recorded": any(e.get("status") == "technical_failure" for e in ledger),
        **_startup_and_memory(run),
    })


@case("V-SR-1", setup=_sr1_setup)
def sr_1(shared, condition):
    import train_stage5_s5_19 as cli
    from stage5.s519 import run_state

    srun, root = shared["run"], shared["root"]
    if condition in ("C0_continuation", "C2-4_continuation"):
        preset = condition.split("_")[0]
        straight, interrupted = root / f"{preset}_straight", root / f"{preset}_interrupted"
        srun.main(preset, SEED, "new", 4, straight)
        srun.main(preset, SEED, "new", 2, interrupted)
        srun.main(preset, SEED, "resume", 4, interrupted)
        checks = {}
        for epoch in (3, 4):
            same = _same_training_state(_checkpoint(straight, preset, epoch), _checkpoint(interrupted, preset, epoch))
            checks.update({f"epoch{epoch}_{k}": v for k, v in same.items()})
        return verdict(checks)
    if condition == "restart_before_first_epoch":
        reference, restarted = root / "restart_reference", root / "restarted"
        srun.main("C0", SEED, "new", 2, reference)
        with fx.patched(cli, "predict_split", _once("injected failure before epoch 1 completed")(cli.predict_split)):
            failed = raises(srun.main, RuntimeError, "C0", SEED, "new", 2, restarted)
        recovered = srun.main("C0", SEED, "resume", 2, restarted, verbosity="normal")
        run = fx.run_dir(restarted, "C0", SEED)
        ledger = _ledger(run)
        same = _same_training_state(_checkpoint(reference, "C0", 2), _checkpoint(restarted, "C0", 2))
        return verdict({
            "first_attempt_failed": failed is None and any(e.get("status") == "technical_failure" for e in ledger),
            "restarted_mode": any(e.get("mode") == "restart_before_first_epoch" for e in ledger),
            "changes_recorded_at_restart": _start_changes(run)
            == [{}, {"verbosity": {"saved": "quiet", "requested": "normal"}}],
            "incomplete_epoch_kept_aside": any(p.name.startswith("epoch_0001.incomplete_before_")
                                               for p in (run.root / "epochs").iterdir()),
            "recovered": recovered == 0,
            **_startup_and_memory(run),
            **{f"equals_uninterrupted_{k}": v for k, v in same.items()},
        })
    if condition == "finalize_after_manifest":
        return _finalize_case(shared, condition, cli, "_finalize", _once("injected failure after the manifest"))
    if condition == "finalize_after_pointer_update":
        return _finalize_case(shared, condition, cli, "_expected_aux", _once("injected failure after the pointers"))
    if condition == "finalize_after_aux":
        def factory(original):
            state = {"raised": False}

            def event(self, payload):
                if payload.get("event") == "run_complete" and not state["raised"]:
                    state["raised"] = True
                    raise RuntimeError("injected failure after aux_best.json")
                return original(self, payload)
            return event
        return _finalize_case(shared, condition, run_state.RunDirectory, "event", factory)
    if condition == "run_complete_then_attempt_end_missing":
        _base, reference = _finalize_base(shared)
        target = root / condition
        fx.copy_run(fx.run_dir(reference, "C0", SEED).root, fx.run_dir(target, "C0", SEED).root)
        run = fx.run_dir(target, "C0", SEED)
        lines = run.ledger.read_text(encoding="utf-8").splitlines()
        last = json.loads(lines[-1])
        if last.get("event") != "attempt_end":
            return result("error", ["fixture_ledger_does_not_end_with_attempt_end"])
        run.ledger.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        return verdict({"still_complete": run_state.run_is_complete(run),
                        "records_verify": run_state.verify_run(run, srun.identity("C0", SEED, target))
                        == list(range(1, 21)),
                        "resume_refused_as_complete": stop_code(srun.main, "C0", SEED, "resume", 20, target)
                        == "config_invalid"})
    raise KeyError(condition)


# ---- V-SR-3 ------------------------------------------------------------------------------------------------


def _sr3_setup():
    from stage5.s519.run_state import load_manifest, resume_run

    fx.install_stub_backbone()
    root = fx.work_dir("sr3")
    srun = fx.SyntheticRun(root / "inputs")
    short = root / "short"
    srun.main("C0", SEED, "new", 3, short)
    run = fx.run_dir(short, "C0", SEED)
    info = json.loads(run.run_json.read_text(encoding="utf-8"))
    shared = {"root": root, "run": srun, "short": short, "identity": srun.identity("C0", SEED, short),
              "settings": info["settings"], "fingerprint": srun.inputs()["base_index_fingerprint"],
              "ck2": _checkpoint(short, "C0", 2), "ck3": _checkpoint(short, "C0", 3),
              "manifest3": load_manifest(run, 3), "count": 0, "full": None}
    shared["contract"] = shared["ck3"]["s519"]["training_contract"]
    control = _copy_short(shared)
    resume_run(**_resume_kwargs(shared, control))  # positive control: an unchanged request resumes
    return shared


def _copy_short(shared):
    shared["count"] += 1
    target = shared["root"] / f"copy{shared['count']:02d}"
    fx.copy_run(fx.run_dir(shared["short"], "C0", SEED).root, fx.run_dir(target, "C0", SEED).root)
    return fx.run_dir(target, "C0", SEED)


def _resume_kwargs(shared, run, **changes):
    kwargs = {"run": run, "identity": shared["identity"], "requested_active_sha256": shared["identity"]["active_sha256"],
              "requested_contract": copy.deepcopy(shared["contract"]), "requested_settings": dict(shared["settings"]),
              "make_optimizer": fx.make_optimizer, "num_videos": 2, "index_fingerprint": shared["fingerprint"],
              "device": CPU}
    kwargs.update(changes)
    return kwargs


def _resume_code(shared, **changes):
    from stage5.s519.run_state import resume_run

    run = _copy_short(shared)
    return stop_code(resume_run, **_resume_kwargs(shared, run, **changes))


def _contract_with(shared, edit):
    contract = copy.deepcopy(shared["contract"])
    edit(contract)
    return contract


def _edit_json(path: Path, edit) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    edit(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class _patched_item:
    def __init__(self, mapping, key, value) -> None:
        self.mapping, self.key, self.value = mapping, key, value

    def __enter__(self):
        self.old = self.mapping[self.key]
        self.mapping[self.key] = self.value

    def __exit__(self, *exc):
        self.mapping[self.key] = self.old


def _full_run(shared):
    if shared["full"] is None:
        full = shared["root"] / "full"
        shared["run"].main("C0", SEED, "new", 20, full)
        shared["full"] = full
    return shared["full"]


def _rehash_active(checkpoint):
    from stage5.evaluation.provenance import canonical_sha256

    checkpoint["s519"]["active_sha256"] = canonical_sha256(checkpoint["s519"]["active"])
    return checkpoint


@case("V-SR-3", setup=_sr3_setup)
def sr_3(shared, condition):
    from stage5.evaluation.provenance import canonical_sha256
    from stage5.s519 import model as model_module
    from stage5.s519.config import active_record, build_training_contract, fixed_training_contract
    from stage5.s519.presets import experimental_spec
    from stage5.s519.run_state import check_epoch_consistency, load_manifest, save_checkpoint, verify_run
    from stage5.s519.runtime import check_weights_only_payload
    from stage5.s519.state import (build_model_from_checkpoint, check_optimizer, check_resume_settings,
                                   spec_from_record)
    from stage5.s519.video_data import VideoEpochSampler, order_sha256

    ck2, ck3, contract = shared["ck2"], shared["ck3"], shared["contract"]
    identity = shared["identity"]

    def contract_case(edit):
        return verdict({"stops": _resume_code(shared, requested_contract=_contract_with(shared, edit))
                        == "resume_contract_mismatch"})

    def broken(edit_run):
        run = _copy_short(shared)
        edit_run(run)
        code = stop_code(verify_run, run, identity)
        return verdict({"run_record_broken": code == "run_record_broken"}, observed=code)

    def optimizer_with(edit):
        model = build_model_from_checkpoint(ck3)
        optimizer = fx.make_optimizer(model)
        state = copy.deepcopy(ck3["optimizer"])
        edit(state)
        optimizer.load_state_dict(state)
        return stop_code(check_optimizer, optimizer, model, contract)

    if condition == "structure_hash":
        other = fx.build("C1-1")
        return verdict({"stops": _resume_code(shared, requested_active_sha256=active_record(other.spec, other)[
            "active_sha256"]) == "resume_structure_mismatch"})
    if condition == "radius_nsample_same_shape":
        model = fx.build("C0")
        grouper = next(m for m in model.pointnext.modules() if hasattr(m, "radius") and hasattr(m, "nsample"))
        grouper.radius = float(grouper.radius) * 2
        requested = active_record(model.spec, model)["active_sha256"]
        observed = {"requested_radius": _resume_code(shared, requested_active_sha256=requested)}
        for key, value in (("radius", 0.2), ("nsample", 16)):
            with _patched_item(model_module.BACKBONE_KWARGS, key, value):
                observed[f"rebuilt_{key}"] = stop_code(build_model_from_checkpoint, ck3)
        return verdict({"requested_radius_stops": observed["requested_radius"] == "resume_structure_mismatch",
                        "rebuilt_radius_stops": observed["rebuilt_radius"] == "checkpoint_structure_mismatch",
                        "rebuilt_nsample_stops": observed["rebuilt_nsample"] == "checkpoint_structure_mismatch"},
                       observed=observed)
    if condition == "contract_class_weight":
        return contract_case(lambda c: c["loss"].__setitem__("class_weight", [0.1, 1.9]))
    if condition == "contract_k":
        return contract_case(lambda c: c["batch"].__setitem__("visits_per_group", 3))
    if condition == "contract_lr":
        return contract_case(lambda c: c["optimizer"].__setitem__("lr", 2e-3))
    if condition == "contract_seed":
        return contract_case(lambda c: c.__setitem__("run_seed", 100))
    if condition == "contract_split_identity":
        return contract_case(lambda c: c["split"].__setitem__("validation_identity_sha256", "1" * 64))
    if condition == "num_workers_changed":
        return contract_case(lambda c: c.__setitem__("num_workers", 2))
    if condition == "optimizer_settings":
        observed = {"lr": optimizer_with(lambda s: s["param_groups"][0].__setitem__("lr", 2e-3)),
                    "weight_decay": optimizer_with(lambda s: s["param_groups"][0].__setitem__("weight_decay", 0.0))}
        return verdict({k: v == "resume_contract_mismatch" for k, v in observed.items()}, observed=observed)
    if condition == "optimizer_maximize":
        code = optimizer_with(lambda s: s["param_groups"][0].__setitem__("maximize", True))
        return verdict({"stops": code == "resume_contract_mismatch"}, observed=code)
    if condition == "optimizer_loaded_state":
        model = build_model_from_checkpoint(ck3)
        optimizer = fx.make_optimizer(model)
        optimizer.load_state_dict(copy.deepcopy(ck3["optimizer"]))
        control = stop_code(check_optimizer, optimizer, model, contract)
        unknown = optimizer_with(lambda s: s["param_groups"][0].__setitem__("unknown_option", 1))
        return verdict({"control_passes": control is None,
                        "state_restored": fx.states_equal(optimizer.state_dict()["state"], ck3["optimizer"]["state"]),
                        "unknown_option_stops": unknown == "resume_contract_mismatch"}, control=control, unknown=unknown)
    if condition == "not_epoch_boundary":
        checkpoint = copy.deepcopy(ck3)
        checkpoint["s519"]["epoch_complete"] = False
        run = _copy_short(shared)
        for path in sorted((run.root / "manifests").glob("*.json")):
            path.unlink()
        from stage5.s519.run_state import resume_run
        return stops({"checkpoint_flag": (lambda: check_epoch_consistency(checkpoint, shared["manifest3"]),
                                          "resume_not_epoch_boundary"),
                      "no_complete_manifest": (lambda: resume_run(**_resume_kwargs(shared, run)),
                                               "resume_not_epoch_boundary")})
    if condition == "epoch_record_swapped":
        checkpoint = copy.deepcopy(ck3)
        checkpoint["s519"]["epoch_record"] = copy.deepcopy(ck2["s519"]["epoch_record"])
        sampler = VideoEpochSampler(run_seed=SEED, num_videos=2, index_fingerprint=shared["fingerprint"])
        forged = dict(ck3["s519"]["epoch_record"], order_sha256=order_sha256(list(reversed(sampler.order(3)))))
        return stops({"other_epochs_record": (lambda: check_epoch_consistency(checkpoint, shared["manifest3"]),
                                              "resume_epoch_mismatch"),
                      "order_not_reproduced": (lambda: sampler.verify_epoch_record(forged), "sampler_state_mismatch")})
    if condition == "output_dir_allowed":
        run = _copy_short(shared)
        code = shared["run"].main("C0", SEED, "resume", 4, run.root.parent)
        saved_dir = json.loads(run.run_json.read_text(encoding="utf-8"))["settings"]["output_dir"]
        return verdict({"function_allows": check_resume_settings({"output_dir": "a", "verbosity": "quiet"},
                                                                 {"output_dir": "b", "verbosity": "quiet"})
                        == ["output_dir"],
                        "recorded_at_quiet": saved_dir != str(run.root.parent.resolve()) and _start_changes(run)[-1]
                        == {"output_dir": {"saved": saved_dir, "requested": str(run.root.parent.resolve())}},
                        "cli_resume_elsewhere": code == 0 and run.manifest_path(4).is_file()})
    if condition == "verbosity_allowed":
        run = _copy_short(shared)
        code = shared["run"].main("C0", SEED, "resume", 4, run.root.parent, verbosity="normal")
        return verdict({"function_allows": check_resume_settings({"output_dir": "a", "verbosity": "quiet"},
                                                                 {"output_dir": "a", "verbosity": "normal"})
                        == ["verbosity"],
                        "recorded": _start_changes(run)[-1]["verbosity"] == {"saved": "quiet", "requested": "normal"},
                        "cli_resume_verbose": code == 0 and run.manifest_path(4).is_file()})
    if condition == "sampler_state_types":
        def variant(**changes):
            state = dict(ck3["s519"]["sampler"], **changes)
            return lambda: VideoEpochSampler.from_state_dict(state, run_seed=SEED, num_videos=2,
                                                             index_fingerprint=shared["fingerprint"])
        return stops({"next_epoch_str": (variant(next_epoch="4"), "sampler_invalid_state"),
                      "run_seed_float": (variant(run_seed=42.0), "sampler_invalid_state"),
                      "num_videos_bool": (variant(num_videos=True), "sampler_invalid_state"),
                      "fingerprint_upper": (variant(index_fingerprint=shared["fingerprint"].upper()),
                                            "sampler_invalid_state")})
    if condition == "requested_seed_float":
        record = copy.deepcopy(ck3["s519"])
        record["requested"]["run_seed"] = 42.0
        return stops({"requested_42_0": (lambda: spec_from_record(record), "checkpoint_spec_invalid")})
    if condition == "spec_unknown_field":
        checkpoint = copy.deepcopy(ck3)
        checkpoint["s519"]["active"]["spec"]["extra_field"] = 1
        _rehash_active(checkpoint)
        return stops({"unknown_field": (lambda: build_model_from_checkpoint(checkpoint), "checkpoint_spec_invalid")})
    if condition == "experimental_refused":
        checkpoint = copy.deepcopy(ck3)
        checkpoint["s519"]["active"]["spec"] = experimental_spec(
            "C0", token_dim=32, num_heads=4, ffn_dim=128, residual=True, layer_norm=True, ffn=True).to_record()
        _rehash_active(checkpoint)
        return stops({"experimental": (lambda: build_model_from_checkpoint(checkpoint),
                                       "checkpoint_experimental_refused")})
    if condition in ("checkpoint_tensor_dtype", "checkpoint_tensor_nan"):
        checkpoint = copy.deepcopy(ck3)
        key = next(k for k, v in checkpoint["model"].items() if v.is_floating_point() and v.numel() > 1)
        if condition == "checkpoint_tensor_dtype":
            checkpoint["model"][key] = checkpoint["model"][key].double()
            expected = "checkpoint_tensor_mismatch"
        else:
            value = checkpoint["model"][key].clone()
            value.view(-1)[0] = float("nan")
            checkpoint["model"][key] = value
            expected = "checkpoint_non_finite"
        return stops({key: (lambda: build_model_from_checkpoint(checkpoint), expected)})
    if condition == "payload_weights_only_roundtrip":
        path = shared["root"] / "roundtrip" / "checkpoint.pt"
        control = stop_code(check_weights_only_payload, ck3)
        save_checkpoint(path, ck3)
        again = fx.load_checkpoint(path)
        return verdict({"payload_check_passes": control is None, "reloaded_equal": fx.states_equal(again, ck3)},
                       control=control)
    if condition == "payload_type_refusals":
        class _DictSubclass(dict):
            pass

        values = {"numpy_float": np.float64(1.0), "numpy_int": np.int64(3), "torch_version": torch.__version__,
                  "path": Path("x"), "set": {1, 2}, "dict_subclass": _DictSubclass(a=1), "tuple_key": {(1, 2): 0}}
        observed = {name: stop_code(check_weights_only_payload, {"x": value}) for name, value in values.items()}
        metadata = OrderedDict(weight=torch.zeros(1))
        metadata._metadata = {"": {"version": 1}}
        allowed = stop_code(check_weights_only_payload, {"model": metadata})
        return verdict({**{name: code == "record_invalid" for name, code in observed.items()},
                        "state_dict_metadata_allowed": allowed is None}, observed=observed)
    if condition == "manifest_chain_broken":
        return broken(lambda run: _edit_json(run.manifest_path(2),
                                             lambda m: m.__setitem__("previous_manifest_sha256", "0" * 64)))
    if condition == "pruning_record_invalid":
        def append(run):
            with run.retention.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"utc": "x", "epoch": 1, "unexpected": True}) + "\n")
        return broken(append)
    if condition == "current_best_pruned":
        from stage5.utils.split_identity import file_sha256

        run = _copy_short(shared)
        manifests = {e: load_manifest(run, e) for e in (1, 2, 3)}
        best = max(e for e, m in manifests.items() if m["best_update"])
        record = {"utc": "x", "attempt_id": "a001", "epoch": best, "reason": "superseded_provisional_best",
                  "superseded_by_epoch": best, "superseded_by_manifest_sha256": file_sha256(run.manifest_path(best)),
                  "files": manifests[best]["files"]["prunable"]}
        with run.retention.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        code = stop_code(verify_run, run, identity)
        kept = all((run.root / rel).is_file() for rel in manifests[best]["files"]["prunable"])
        return verdict({"run_record_broken": code == "run_record_broken", "current_best_files_kept": kept},
                       best_epoch=best, observed=code)
    if condition == "best_update_altered":
        return broken(lambda run: _edit_json(run.manifest_path(3), lambda m: m.__setitem__(
            "best_update", not m["best_update"])))
    if condition == "file_bytes_invalid":
        def size(edit):
            def apply(run):
                def change(m):
                    first = sorted(m["file_bytes"])[0]
                    m["file_bytes"][first] = edit(m["file_bytes"][first])
                _edit_json(run.manifest_path(1), change)
            return broken(apply)
        return combine({"negative": size(lambda v: -1), "bool": size(lambda v: True), "differs": size(lambda v: v + 1)})
    if condition == "already_complete_refused":
        full = _full_run(shared)
        return stops({"resume_complete": (lambda: shared["run"].main("C0", SEED, "resume", 20, full), "config_invalid"),
                      "new_over_records": (lambda: shared["run"].main("C0", SEED, "new", 20, full), "record_exists")})
    if condition == "aux_mismatch_stops":
        full = _full_run(shared)
        target = shared["root"] / "aux_mismatch"
        fx.copy_run(fx.run_dir(full, "C0", SEED).root, fx.run_dir(target, "C0", SEED).root)
        run = fx.run_dir(target, "C0", SEED)
        _edit_json(run.root / "aux_best.json", lambda a: a.__setitem__("tampered", True))
        lines = [line for line in run.ledger.read_text(encoding="utf-8").splitlines()
                 if line.strip() and json.loads(line).get("event") != "run_complete"]
        run.ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return stops({"finalize_refuses": (lambda: shared["run"].main("C0", SEED, "resume", 20, target),
                                           "run_record_broken")})
    if condition == "fixed_contract_deep_copy":
        first = fixed_training_contract()
        first["loss"]["class_weight"][0] = 9.0
        first["optimizer"]["betas"].append(0.5)
        second = fixed_training_contract()
        kwargs = dict(run_seed=42, split_manifest="m", split_manifest_sha256="a" * 64, train_identity_sha256="b" * 64,
                      validation_identity_sha256="c" * 64, base_index_fingerprint="d" * 64, recompute="m1")
        one, two = build_training_contract(**kwargs), build_training_contract(**kwargs)
        one["training_contract"]["window"]["size_frames"] = 32
        return verdict({"fixed_part_unchanged": second["loss"]["class_weight"][0] != 9.0
                        and second["optimizer"]["betas"] == [0.9, 0.999],
                        "contracts_independent": two["training_contract"]["window"]["size_frames"] == 16
                        and canonical_sha256(two["training_contract"]) == two["training_contract_sha256"]})
    raise KeyError(condition)


# ---- V-PROV-1 ----------------------------------------------------------------------------------------------


def _prov_setup():
    fx.install_stub_backbone()
    root = fx.work_dir("prov")
    return {"root": root, "run": fx.SyntheticRun(root / "inputs"), "out": root / "out", "done": 0}


def _advance(shared, epoch: int) -> None:
    if shared["done"] >= epoch:
        return
    mode = "new" if shared["done"] == 0 else "resume"
    shared["run"].main("C0", SEED, mode, epoch, shared["out"])
    shared["done"] = epoch


@case("V-PROV-1", setup=_prov_setup)
def prov_1(shared, condition):
    from stage5.evaluation.provenance import canonical_sha256
    from stage5.s519.evaluation_records import verify_evaluation_directory
    from stage5.s519.run_state import load_manifest
    from stage5.utils.split_identity import file_sha256

    out = shared["out"]
    run = fx.run_dir(out, "C0", SEED)
    if condition == "new_start":
        _advance(shared, 1)
        info = json.loads(run.run_json.read_text(encoding="utf-8"))
        record = _checkpoint(out, "C0", 1)["s519"]
        checkpoint = _checkpoint(out, "C0", 1)
        hashes = record["initial_state_hashes"]
        starts = [e for e in _ledger(run) if e.get("event") == "attempt_start"]
        return verdict({
            "run_json_identity": info["active_sha256"] == record["active_sha256"]
            and info["training_contract_sha256"] == record["training_contract_sha256"],
            "requested_record": record["requested"] == {"schema": "s519-state-v1", "preset": "C0", "run_seed": SEED,
                                                        "recompute": "m1", "overrides": {}}
            == info["base"]["requested"]
            and record["training_contract"]["recompute"] == {"mode": "m1", "memo_version": None},
            "active_hash_recomputes": canonical_sha256(record["active"]) == record["active_sha256"],
            "contract_hash_recomputes": canonical_sha256(record["training_contract"])
            == record["training_contract_sha256"],
            "init_spec_version": record["active"]["init_spec_version"] == "s519-init-v1"
            and record["training_contract"]["seed_derivation"] == "s519-init-v1",
            "initial_state_hashes": hashes.get("method") == "s519-state-hash-v1" and "torch_version" in hashes
            and "pointnext" in hashes and "model" in hashes and hashes == info["base"]["initial_state_hashes"],
            "init_artifact_hash": record["init_artifact"]["artifact_sha256"] == shared["run"].artifact_sha256,
            "code_version": "head" in record["code"]["git"] and "dirty" in record["code"]["git"]
            and "stage5/s519/model.py" in record["code"]["source_sha256"],
            "runtime_version": all(k in record["runtime"] for k in ("python", "torch", "numpy", "device")),
            "checkpoint_config": checkpoint["config"]["s519"] == {"preset": "C0", "run_seed": SEED,
                                                                  "logical_run_id": "s519_C0_seed42"},
            "ledger_attempt": len(starts) == 1 and starts[0]["mode"] == "new" and "git" in starts[0],
            "new_start_records_no_change": starts[0]["changed_settings"] == {},
        }, note="S5-19 keeps the run configuration in run.json and the checkpoint `config`; there is no config.json")
    if condition == "resume":
        _advance(shared, 1)
        before = file_sha256(run.run_json)
        _advance(shared, 2)
        first, second = _checkpoint(out, "C0", 1)["s519"], _checkpoint(out, "C0", 2)["s519"]
        modes = [e.get("mode") for e in _ledger(run) if e.get("event") == "attempt_start"]
        return verdict({"run_json_unchanged": file_sha256(run.run_json) == before,
                        "original_code_runtime_kept": second["code"] == first["code"]
                        and second["runtime"] == first["runtime"],
                        "resumed_code_runtime_recorded": "resumed_code" in second and "resumed_runtime" in second,
                        "identity_hashes_kept": second["active_sha256"] == first["active_sha256"]
                        and second["training_contract_sha256"] == first["training_contract_sha256"],
                        "ledger_modes": modes == ["new", "resume"],
                        "plain_resume_records_no_change": _start_changes(run) == [{}, {}]})
    if condition == "evaluation_generation":
        _advance(shared, 5)
        manifest = load_manifest(run, 5)
        directory = run.epoch_dir(5) / "evaluation"
        record = json.loads((directory / "evaluation_provenance.json").read_text(encoding="utf-8"))
        checkpoint_sha = file_sha256(run.epoch_dir(5) / "checkpoint.pt")
        identity = shared["run"].identity("C0", SEED, out)
        verified = stop_code(verify_evaluation_directory, directory, label="C0_s042_e05", expected_epoch=5,
                             expected_checkpoint_sha256=checkpoint_sha)
        return verdict({
            "generation_and_producer": record["generation"] == "training_retained"
            and record["producer"] == "train_stage5_s5_19",
            "checkpoint_hash_chain": record["checkpoint"]["sha256"] == checkpoint_sha == manifest["checkpoint"]["sha256"],
            "run_hashes": record["run"]["active_sha256"] == identity["active_sha256"]
            and record["run"]["training_contract_sha256"] == identity["training_contract_sha256"],
            "split_manifest": record["split_manifest_sha256"] == identity["split_manifest_sha256"],
            "window": record["window"] == {"size": 16, "stride": 8, "include_tail": True},
            "collection": record["collection"] == "validation+train_sanity",
            "git_recorded": "head" in record["git"],
            "directory_verifies": verified is None,
        }, verify=verified)
    raise KeyError(condition)


CASES = REGISTRY.cases
