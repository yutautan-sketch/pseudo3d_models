from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch.utils.checkpoint import checkpoint

from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor

from .adapter import PointNeXtSAdapter, check_construction, check_window_input
from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 S19-1: the parent module of every preset (Policy 2.1, 3, 7.1 I-1/I-2/I-7).
#
# It IS the existing PointNeXtSSegmentor, built with the inherited S5-18
# backbone values written out explicitly (the wrapper/CLI defaults dropout=0.1
# and nsample=16 are never used). Its `pointnext.*` state keys are therefore
# unchanged. From S19-2 the context modules are registered next to it as
# `s519_context`; C0 never has that attribute (no new parameter at all).
#
# C0 (I-1): each window runs the EXISTING forward, independently, inside the
# video loop. M-1 (I-7) for C0: when use_checkpoint is True the whole window
# path input -> logits is one non-reentrant checkpoint region. Loss, video sums
# and backward belong to the trainer (S19-4).
# ----------------------------------------------------------------------------

BACKBONE_KWARGS: dict[str, Any] = {
    "num_classes": 2,
    "feature_dim": 2,            # intensity, confidence
    "width": 32,
    "expansion": 4,
    "dropout": 0.0,
    "radius": 0.1,
    "nsample": 32,
    "sa_layers": 2,
    "sa_use_res": True,
    "pointnext_norm": "groupnorm",
    "pointnext_norm_groups": 8,
}
PRESETS: tuple[str, ...] = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
IMPLEMENTED_PRESETS: tuple[str, ...] = ("C0",)  # C1 from S19-2, C2 from S19-3


class S519Segmentor(PointNeXtSSegmentor):
    """Shared PointNeXt-S backbone + (from S19-2) `s519_context`; one model per preset."""

    def __init__(self, preset: str) -> None:
        if preset not in IMPLEMENTED_PRESETS:
            if preset in PRESETS:
                raise S519Error("preset_not_implemented", f"preset {preset!r} is not implemented yet")
            raise S519Error("preset_not_implemented", f"unknown preset {preset!r}")
        super().__init__(**BACKBONE_KWARGS)
        self.preset = preset
        check_construction(self)
        unexpected = [name for name in self.state_dict() if not name.startswith("pointnext.")]
        if unexpected:
            raise S519Error("construction_invalid", f"C0 must hold only pointnext.* state, found {unexpected[:5]}")
        # Plain attribute (not an nn.Module): references the backbone without registering it again.
        self.adapter = PointNeXtSAdapter(self)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config["s519_preset"] = self.preset
        return config

    def _c0_window(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # The existing wrapper forward, unchanged (I-1). Returns [1, N, 2].
        return PointNeXtSSegmentor.forward(self, {"points": points, "features": features})["logits"]

    def forward_video(self, windows: Sequence[Mapping[str, Any]], *, use_checkpoint: bool) -> list[torch.Tensor]:
        """Logits of every window of ONE video, in the given (window_id) order.

        `windows` are single-window batches with `points` [1, N, 3] and `features` [1, N, 2] already on the
        model's device. M = 0 returns an empty list (no context, no forward). use_checkpoint is the M-1 switch
        and is passed explicitly by the caller (True for training; False for inference and reference runs)."""
        if not isinstance(use_checkpoint, bool):
            raise TypeError("use_checkpoint must be given explicitly as a bool")
        logits: list[torch.Tensor] = []
        for window in windows:
            points, features = window["points"], window["features"]
            # Small-window, shape, dtype and finiteness checks run before any sampling / custom op (I-4).
            check_window_input(points, features, feature_dim=self.feature_dim)
            if use_checkpoint:
                out = checkpoint(self._c0_window, points, features, use_reentrant=False)
            else:
                out = self._c0_window(points, features)
            if tuple(out.shape) != (1, points.shape[1], self.num_classes):
                raise S519Error("window_shape_invalid", f"logits shape {tuple(out.shape)} for N={points.shape[1]}")
            logits.append(out)
        return logits
