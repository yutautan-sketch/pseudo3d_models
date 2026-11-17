from __future__ import annotations

import contextlib
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import nn

from . import geometry_memo as memo
from .config import CLASS_WEIGHT
from .errors import S519Error
from .loss import video_loss
from .video_data import VISITS_PER_GROUP, VideoEpochSampler, VideoIndex, load_video, order_sha256, visit_groups

# ----------------------------------------------------------------------------
# S5-19 S19-4: one training epoch (Policy 3.1-3.5, 7.1 I-5/I-6/I-7).
#
# For each update group of K = 2 visits (one video each, in the epoch order of
# the sampler):
#   * every video: all non-empty windows forwarded in one graph (forward_video
#     with M-1 checkpointing), S_v and Z_v formed; if Z_v > 0, S_v.backward()
#     releases that video's graph. Windows are never backpropagated separately.
#   * group end: if Z_G = sum Z_v > 0, every gradient is divided ONCE by Z_G,
#     clipped ONCE to global norm 10, then one AdamW step; otherwise the group
#     is skipped (no division, backward, clip or step; no update counted).
#   * the gradients and group state are cleared before the next group.
# Policy 3.4 items: visits with Z_v = 0 still count towards K (no refill, no
# regrouping by GT); the last group keeps its real size (remainder group,
# updated with its own S_G / Z_G); all groups finish before validation; no
# scheduler; non-finite inputs / logits / loss / gradient norm stop; an epoch
# whose total Z is 0 stops. A video with M = 0 is visited and recorded.
#
# Global RNG (Python, NumPy, torch CPU/CUDA) is seeded with the run seed by
# seed_global_rng AFTER the model is built and the initial artifact is loaded
# (the OpenPoints construction draws from it; those values are overwritten by
# the strict load, and the new modules use dedicated generators), so the
# recorded global state is the same for every preset of a seed.
# ----------------------------------------------------------------------------

GRAD_CLIP_NORM = 10.0


def seed_global_rng(run_seed: int) -> None:
    """New start only (after model construction and the initial artifact load). Resume restores instead."""
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)


@dataclass
class GroupRecord:
    index: int
    videos: list[int]
    visits: int
    sum_z: float
    sum_s: float
    supervised_videos: int
    empty_videos: int
    updated: bool
    remainder: bool
    grad_norm_before_clip: float | None


@dataclass
class TrainEpochResult:
    epoch: int
    order_sha256: str
    visits: int = 0
    empty_videos: int = 0
    supervised_videos: int = 0
    windows: int = 0
    groups: int = 0
    updates: int = 0
    zero_denominator_skips: int = 0
    remainder_groups: int = 0
    sum_s: float = 0.0
    sum_z: float = 0.0
    seconds: float = 0.0
    group_records: list[GroupRecord] = field(default_factory=list)

    @property
    def loss(self) -> float:
        """Training loss Sum S / Sum Z (not a mean of group means)."""
        return self.sum_s / self.sum_z

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["loss"] = self.loss
        return record


def move_window_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: (value.to(device, non_blocking=True) if torch.is_tensor(value) else value)
            for key, value in batch.items()}


def _gradient_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.grad is not None]


def train_epoch(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataset: Any,
    index: VideoIndex,
    sampler: VideoEpochSampler,
    epoch: int,
    device: torch.device,
    use_checkpoint: bool = True,
    geometry_memo: bool = False,
    on_group_end: Callable[[GroupRecord], None] | None = None,
) -> TrainEpochResult:
    """One epoch over every train_core video in the sampler's order for `epoch`.

    geometry_memo (Policy I-7a, `m1_geometry_memo`): the geometry entry points are replaced for this epoch only
    and restored afterwards; each video gets its own GeometryMemoSession, finalized right after its backward (or
    when it has none) and therefore before the group's Z_G division, clip and optimizer step."""
    if not isinstance(use_checkpoint, bool):
        raise TypeError("use_checkpoint must be a bool")
    if not isinstance(geometry_memo, bool):
        raise TypeError("geometry_memo must be a bool")
    if geometry_memo and not use_checkpoint:
        raise S519Error("config_invalid", "geometry_memo needs use_checkpoint=True")
    start = time.perf_counter()
    model.train()
    class_weight = torch.tensor(CLASS_WEIGHT, dtype=torch.float32, device=device)
    order = sampler.order(epoch)
    if len(order) != len(index):
        raise S519Error("video_index_inconsistent", "the sampler order does not cover the video index")
    groups = visit_groups(order)
    result = TrainEpochResult(epoch=epoch, order_sha256=order_sha256(order))
    installation = memo.installed(model) if geometry_memo else contextlib.nullcontext()
    with installation:
        optimizer.zero_grad(set_to_none=True)
        for group_index, group in enumerate(groups):
            record = GroupRecord(group_index, list(group), 0, 0.0, 0.0, 0, 0, False,
                                 remainder=len(group) < VISITS_PER_GROUP,
                                 grad_norm_before_clip=None)
            for h5_index in group:
                record.visits += 1
                video = load_video(dataset, index.videos[h5_index])
                if video.num_windows == 0:
                    record.empty_videos += 1
                    continue
                batches = [move_window_batch(window.batch, device) for window in video.windows]
                session = memo.GeometryMemoSession() if geometry_memo else None
                try:
                    if session is None:
                        logits = model.forward_video(batches, use_checkpoint=use_checkpoint)
                    else:
                        logits = model.forward_video(batches, use_checkpoint=use_checkpoint, geometry_memo=session)
                    loss = video_loss(logits, batches, class_weight=class_weight)
                    if loss.z_v > 0:
                        record.supervised_videos += 1
                        loss.s_v.backward()  # releases this video's graph (I-6)
                    if session is not None:
                        session.finalize()  # value checks read here: before any division, clip or step
                except BaseException as error:
                    if session is not None:
                        session.release()
                        session.reraise(error)
                    raise
                record.sum_z += loss.z_v
                record.sum_s += loss.s_value
                result.windows += loss.windows
                del logits, loss, batches
            if record.sum_z > 0:
                parameters = _gradient_parameters(model)
                for parameter in parameters:
                    parameter.grad.div_(record.sum_z)  # Z_G division, once per group
                total_norm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()), GRAD_CLIP_NORM))
                if not math.isfinite(total_norm):
                    raise S519Error("non_finite_gradient", "the clipped gradient norm is not finite",
                                    epoch=epoch, group=group_index)
                record.grad_norm_before_clip = total_norm
                optimizer.step()
                record.updated = True
                result.updates += 1
            else:
                # Z_G = 0: no division, clip or step; the update count does not advance (Policy 3.4 item 1).
                if _gradient_parameters(model):
                    raise S519Error("group_state_invalid", "a zero-denominator group left gradients behind",
                                    epoch=epoch, group=group_index)
                result.zero_denominator_skips += 1
            optimizer.zero_grad(set_to_none=True)
            result.groups += 1
            result.visits += record.visits
            result.empty_videos += record.empty_videos
            result.supervised_videos += record.supervised_videos
            result.remainder_groups += int(record.remainder)
            result.sum_s += record.sum_s
            result.sum_z += record.sum_z
            result.group_records.append(record)
            if on_group_end is not None:
                on_group_end(record)
    if result.sum_z <= 0:
        raise S519Error("epoch_zero_supervision", "the epoch has no supervised point (total Z = 0)", epoch=epoch)
    if result.visits != len(index):
        raise S519Error("video_index_inconsistent", "not every video was visited exactly once", epoch=epoch)
    result.seconds = time.perf_counter() - start
    return result
