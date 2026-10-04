from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn


LABEL_IGNORE = -1


def prepare_segmentation_targets(
    labels: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    ignore_index: int = LABEL_IGNORE,
) -> torch.Tensor:
    """Return labels with invalid points set to ignore_index."""
    if labels.ndim != 2:
        raise ValueError(f"labels must have shape [B, N], got {tuple(labels.shape)}")

    targets = labels.long()
    if valid_mask is not None:
        if valid_mask.shape != labels.shape:
            raise ValueError(
                f"valid_mask must have shape {tuple(labels.shape)}, got {tuple(valid_mask.shape)}"
            )
        targets = targets.masked_fill(~valid_mask.bool(), int(ignore_index))
    return targets


def flatten_logits_and_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape [B, N, C], got {tuple(logits.shape)}")
    if targets.ndim != 2:
        raise ValueError(f"targets must have shape [B, N], got {tuple(targets.shape)}")
    if logits.shape[:2] != targets.shape:
        raise ValueError(
            f"logits and targets must share [B, N], got {tuple(logits.shape[:2])} "
            f"and {tuple(targets.shape)}"
        )
    return logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)


class BaseSegmentationLoss(nn.Module, ABC):
    """Base class for Stage 5 segmentation losses."""

    def __init__(self, *, ignore_index: int = LABEL_IGNORE) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)

    @abstractmethod
    def forward(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        """Compute loss and return a dictionary containing at least ``loss``."""

    def _get_logits_and_targets(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "logits" not in output:
            raise KeyError("Model output must contain 'logits'")
        if "labels" not in batch:
            raise KeyError("Batch must contain 'labels'")
        logits = output["logits"]
        labels = batch["labels"]
        valid_mask = batch.get("valid_mask")
        targets = prepare_segmentation_targets(
            labels,
            valid_mask,
            ignore_index=self.ignore_index,
        )
        return logits, targets


class CrossEntropySegmentationLoss(BaseSegmentationLoss):
    """Cross entropy for point-wise binary/multi-class segmentation."""

    def __init__(
        self,
        *,
        ignore_index: int = LABEL_IGNORE,
        class_weight: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(ignore_index=ignore_index)
        if class_weight is None:
            self.register_buffer("class_weight", None)
        else:
            weight = torch.as_tensor(class_weight, dtype=torch.float32)
            self.register_buffer("class_weight", weight)
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        logits, targets = self._get_logits_and_targets(output, batch)
        flat_logits, flat_targets = flatten_logits_and_targets(logits, targets)

        valid_count = (flat_targets != self.ignore_index).sum()
        if valid_count.item() == 0:
            loss = flat_logits.sum() * 0.0
            loss_normalizer = flat_logits.new_zeros(())
        else:
            weight = self.class_weight
            if weight is not None:
                weight = weight.to(device=flat_logits.device, dtype=flat_logits.dtype)
            loss = F.cross_entropy(
                flat_logits,
                flat_targets,
                weight=weight,
                ignore_index=self.ignore_index,
                label_smoothing=self.label_smoothing,
            )
            valid_targets = flat_targets[flat_targets != self.ignore_index]
            if weight is None:
                loss_normalizer = valid_count.to(dtype=flat_logits.dtype)
            else:
                # This matches CrossEntropyLoss mean reduction for hard targets.
                loss_normalizer = weight[valid_targets].sum()

        loss_sum = loss * loss_normalizer

        return {
            "loss": loss,
            "loss_sum": loss_sum,
            "loss_normalizer": loss_normalizer.detach(),
            "ce_loss": loss.detach(),
            "valid_point_count": valid_count.detach(),
        }


# ----------------------------------------------------------------------------
# S5-18 S18-2: weighted CE + lambda x positive soft Dice (D-042; S5-18
# management document 5.1-5.4).
#
# Per window (microbatch sample) w with valid points V_w:
#   L_dice,w = 1 - (2 * sum p g + eps) / (sum p + sum g + eps)      (linear form)
# with p the positive softmax probability and g in {0, 1}; ignore and
# valid_mask=False points are excluded. Dice carries NO class weight.
#
# Which windows the Dice term is defined on:
#   "exclude" (D0, the S5-18 rule): windows with >= 1 valid GT-positive point.
#             The unit is the window: negative frames inside such a window are
#             still in the Dice sums.
#   "smooth"  (D1, synthetic comparison only): every window with >= 1 valid point.
# All-ignore windows are never defined.
#
# The CE part is computed by CrossEntropySegmentationLoss itself, so the CE
# values, loss_sum and loss_normalizer are exactly the CE-only ones. How the
# two terms are combined over an accumulation group is the trainer's job
# (train_stage5.accumulate_group): Dice is a window mean over the group, CE the
# point-weighted mean, and prefetch_normalizer() gives the group's CE
# normalizer before the forward pass (N_pre) from the same expression the CE
# uses after it (N_obs).
# ----------------------------------------------------------------------------

DICE_NEGATIVE_ONLY_MODES = ("exclude", "smooth")


def soft_dice_terms(
    prob_positive: torch.Tensor,
    targets: torch.Tensor,
    *,
    epsilon: float,
    ignore_index: int = LABEL_IGNORE,
) -> dict[str, torch.Tensor]:
    """Per-sample soft Dice on [B, N] probabilities; `targets` already carry ignore_index for invalid points."""
    if prob_positive.shape != targets.shape or prob_positive.ndim != 2:
        raise ValueError("prob_positive and targets must share shape [B, N]")
    valid = targets != int(ignore_index)
    g = (targets == 1) & valid
    p = prob_positive * valid.to(prob_positive.dtype)
    g_f = g.to(prob_positive.dtype)
    intersection = (p * g_f).sum(dim=1)
    p_sum = p.sum(dim=1)
    g_sum = g_f.sum(dim=1)
    loss = 1.0 - (2.0 * intersection + epsilon) / (p_sum + g_sum + epsilon)
    return {
        "loss": loss,
        "n_valid": valid.sum(dim=1),
        "n_positive": g.sum(dim=1),
    }


def dice_window_flags(n_valid: torch.Tensor, n_positive: torch.Tensor, *, negative_only: str) -> dict[str, torch.Tensor]:
    all_ignore = n_valid == 0
    negative_only_window = (n_valid > 0) & (n_positive == 0)
    if negative_only == "exclude":
        defined = n_positive > 0
    elif negative_only == "smooth":
        defined = n_valid > 0
    else:
        raise ValueError(f"dice negative-only mode must be one of {DICE_NEGATIVE_ONLY_MODES}")
    return {"defined": defined, "negative_only": negative_only_window, "all_ignore": all_ignore}


class CompositeCEDiceLoss(BaseSegmentationLoss):
    """weighted CE (unchanged) + per-window positive soft Dice terms for the trainer to combine."""

    is_composite = True

    def __init__(
        self,
        *,
        ignore_index: int = LABEL_IGNORE,
        class_weight: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        dice_lambda: float | None = None,
        dice_epsilon: float | None = None,
        dice_negative_only: str | None = None,
    ) -> None:
        super().__init__(ignore_index=ignore_index)
        if dice_lambda is None or dice_epsilon is None or dice_negative_only is None:
            raise ValueError("ce_dice needs dice_lambda, dice_epsilon and dice_negative_only; there are no defaults")
        if not (float(dice_lambda) >= 0.0 and float(dice_epsilon) > 0.0):
            raise ValueError("dice_lambda must be >= 0 and dice_epsilon > 0")
        if dice_negative_only not in DICE_NEGATIVE_ONLY_MODES:
            raise ValueError(f"dice_negative_only must be one of {DICE_NEGATIVE_ONLY_MODES}")
        self.ce = CrossEntropySegmentationLoss(
            ignore_index=ignore_index,
            class_weight=class_weight,
            label_smoothing=label_smoothing,
        )
        self.dice_lambda = float(dice_lambda)
        self.dice_epsilon = float(dice_epsilon)
        self.dice_negative_only = str(dice_negative_only)

    def spec(self) -> dict[str, Any]:
        return {
            "loss": "ce_dice",
            "dice_lambda": self.dice_lambda,
            "dice_epsilon": self.dice_epsilon,
            "dice_negative_only": self.dice_negative_only,
            "dice_form": "1 - (2*sum(p*g) + eps) / (sum(p) + sum(g) + eps), valid points, no class weight",
            "reduction": "CE point-weighted over the accumulation group; Dice mean over defined windows of the group",
        }

    def forward(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        result = self.ce(output, batch)
        logits, targets = self._get_logits_and_targets(output, batch)
        prob_positive = torch.softmax(logits, dim=-1)[..., 1]
        terms = soft_dice_terms(prob_positive, targets, epsilon=self.dice_epsilon, ignore_index=self.ignore_index)
        flags = dice_window_flags(terms["n_valid"], terms["n_positive"], negative_only=self.dice_negative_only)
        defined = flags["defined"]
        result.update(
            {
                "dice_loss_windows": terms["loss"],
                "dice_sum": (terms["loss"] * defined.to(terms["loss"].dtype)).sum(),
                "dice_defined_count": defined.sum().detach(),
                "dice_negative_only_count": flags["negative_only"].sum().detach(),
                "dice_all_ignore_count": flags["all_ignore"].sum().detach(),
            }
        )
        return result

    @torch.no_grad()
    def prefetch_normalizer(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> dict[str, Any]:
        """N_pre for one microbatch from labels alone, by the CE normalizer's own expression.

        Must be called with tensors on the training device and the dtype the logits will have,
        so that the value equals the loss_normalizer the CE returns after the forward pass.
        """
        targets = prepare_segmentation_targets(labels, valid_mask, ignore_index=self.ignore_index)
        flat_targets = targets.reshape(-1)
        valid_count = (flat_targets != self.ignore_index).sum()
        if valid_count.item() == 0:
            normalizer = 0.0
        else:
            weight = self.ce.class_weight
            if weight is None:
                normalizer = float(valid_count.to(dtype=dtype).item())
            else:
                weight = weight.to(device=flat_targets.device, dtype=dtype)
                valid_targets = flat_targets[flat_targets != self.ignore_index]
                normalizer = float(weight[valid_targets].sum().item())
        valid = targets != self.ignore_index
        flags = dice_window_flags(
            valid.sum(dim=1), ((targets == 1) & valid).sum(dim=1), negative_only=self.dice_negative_only
        )
        return {
            "normalizer": normalizer,
            "dice_defined_count": int(flags["defined"].sum().item()),
        }


LossBuilder = Callable[..., BaseSegmentationLoss]


_LOSS_BUILDERS: dict[str, LossBuilder] = {
    "cross_entropy": CrossEntropySegmentationLoss,
    "ce": CrossEntropySegmentationLoss,
    "ce_dice": CompositeCEDiceLoss,
}


def list_losses() -> list[str]:
    return sorted(_LOSS_BUILDERS.keys())


def build_loss(name: str = "cross_entropy", **kwargs: Any) -> BaseSegmentationLoss:
    key = name.lower()
    if key not in _LOSS_BUILDERS:
        available = ", ".join(list_losses())
        raise ValueError(f"Unknown Stage5 loss '{name}'. Available losses: {available}")
    return _LOSS_BUILDERS[key](**kwargs)
