from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F

from stage5.training.losses import prepare_segmentation_targets

from .config import CLASS_WEIGHT
from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 S19-4: the video loss (Policy 3.1-3.2, I-6).
#
#   S_w = sum over the window's supervised points of alpha_y * CE      (reduction "sum")
#   Z_w = sum over the same points of alpha_y
#   S_v = sum_w S_w,  Z_v = sum_w Z_w   over ALL non-empty windows of the video
#
# Every overlap occurrence of an original point is a separate term (no dedup).
# Supervised = labels != -1 and valid_mask (the label policy is applied by the
# Dataset). Label smoothing 0. The same weighted CE as the existing
# CrossEntropySegmentationLoss, written as a sum so that S and Z come from one
# expression. Z_v is returned as a Python float (float64 accumulation of the
# per-window weight sums); S_v stays a tensor in the video graph.
# ----------------------------------------------------------------------------

IGNORE_INDEX = -1


@dataclass
class VideoLoss:
    s_v: torch.Tensor | None      # None for M = 0 (no window, nothing to backpropagate)
    z_v: float
    s_value: float                # detached S_v for the record
    supervised_points: int
    windows: int


def window_loss_terms(logits: torch.Tensor, batch: Mapping[str, Any],
                      class_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """(S_w, Z_w, supervised point count) of one window; logits [1, N, 2]."""
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[-1] != class_weight.numel():
        raise S519Error("window_shape_invalid", f"logits must be [1, N, {class_weight.numel()}]")
    if not bool(torch.isfinite(logits).all()):
        raise S519Error("non_finite_logits", "logits contain NaN or Inf")
    labels = batch["labels"].to(logits.device)
    valid_mask = batch["valid_mask"].to(logits.device)
    # Shapes before flattening: a [N, 1] or transposed label tensor with the right element count is refused.
    if tuple(labels.shape) != tuple(logits.shape[:2]) or tuple(valid_mask.shape) != tuple(logits.shape[:2]):
        raise S519Error("window_shape_invalid", f"labels / valid_mask must be {tuple(logits.shape[:2])}")
    targets = prepare_segmentation_targets(labels, valid_mask, ignore_index=IGNORE_INDEX).reshape(-1)
    weight = class_weight.to(device=logits.device, dtype=logits.dtype)
    flat = logits.reshape(-1, logits.shape[-1])
    supervised = targets != IGNORE_INDEX
    count = int(supervised.sum())
    if count == 0:
        # Kept in the graph with value 0: an unsupervised window still feeds the video's context. Zeroed
        # before summing, so large finite logits cannot overflow the sum into Inf / NaN.
        return (flat * 0.0).sum(), flat.new_zeros(()), 0
    s_w = F.cross_entropy(flat, targets, weight=weight, ignore_index=IGNORE_INDEX, reduction="sum",
                          label_smoothing=0.0)
    z_w = weight[targets[supervised]].sum()
    return s_w, z_w, count


def video_loss(logits: Sequence[torch.Tensor], batches: Sequence[Mapping[str, Any]], *,
               class_weight: torch.Tensor | None = None) -> VideoLoss:
    """S_v and Z_v over every non-empty window of one video (window order as forwarded)."""
    if len(logits) != len(batches):
        raise S519Error("window_shape_invalid", "one logits tensor per window is required")
    if not logits:
        return VideoLoss(None, 0.0, 0.0, 0, 0)
    weight = class_weight if class_weight is not None else torch.tensor(CLASS_WEIGHT, dtype=torch.float32)
    s_terms: list[torch.Tensor] = []
    z_total = 0.0
    supervised = 0
    for window_logits, batch in zip(logits, batches):
        s_w, z_w, count = window_loss_terms(window_logits, batch, weight)
        s_terms.append(s_w)
        z_total += float(z_w.detach())
        supervised += count
    s_v = torch.stack(s_terms).sum()
    s_value = float(s_v.detach())
    if not math.isfinite(s_value):
        raise S519Error("non_finite_loss", "the video loss sum is not finite")
    return VideoLoss(s_v, z_total, s_value, supervised, len(logits))
