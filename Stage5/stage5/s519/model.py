from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch.utils.checkpoint import checkpoint

from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor

from .adapter import POSITION_CHANNELS, PointNeXtSAdapter, check_construction, check_window_input, exists_mask
from .context import S519Context
from .errors import S519Error
from .presets import ContextSpec, check_run_seed, initial_spec, theoretical_parameter_counts, validate_spec

# ----------------------------------------------------------------------------
# S5-19: the parent module of every preset (Policy 2.1, 3, 4, 5.4, 7.1 I-1/I-2/I-7).
#
# It IS the existing PointNeXtSSegmentor, built with the inherited S5-18
# backbone values written out explicitly (the wrapper/CLI defaults dropout=0.1
# and nsample=16 are never used). Its `pointnext.*` state keys are therefore
# unchanged. Context presets register `s519_context` next to it; C0 has no such
# attribute (no new parameter at all).
#
# C0 (I-1, S19-1): each window runs the EXISTING forward, independently, inside
# the video loop. M-1 for C0: with use_checkpoint the whole window path
# input -> logits is one non-reentrant checkpoint region.
#
# C1 (S19-2): per window, region A (input -> source and target, checkpointed
# with use_checkpoint) -> token from the source over its shape-derived
# existence mask; when every window of the video has its token, the
# self-inclusive mean context; then per window the residual fusion into the
# target and the remaining decoder / head (region B, not checkpointed). The
# whole video stays one graph: nothing is detached. M = 1 runs the same
# arithmetic.
#
# C2 (S19-3): the same flow with the C2 block over the video's tokens instead of
# the mean (self-inclusive standard MHA, post-norm, FFN; Policy 5.1).
#
# The model is built from a ContextSpec (stage5.s519.presets). The initial
# runs use build_initial_model(preset, run_seed), which accepts no override.
#
# Loss, video sums and backward belong to the trainer (S19-4).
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


def build_initial_model(preset: str, run_seed: int, *, overrides: Mapping[str, Any] | None = None
                        ) -> "S519Segmentor":
    """The initial-experiment entry: preset name and seed (42/100/200) only; any override stops (Policy 7.2.1)."""
    spec = initial_spec(preset, overrides=overrides)
    return S519Segmentor(spec, run_seed=check_run_seed(run_seed))


class S519Segmentor(PointNeXtSSegmentor):
    """Shared PointNeXt-S backbone + `s519_context` (context presets only); one model per preset."""

    def __init__(self, spec: ContextSpec, *, run_seed: int) -> None:
        spec = validate_spec(spec)  # exact types and consistency with its preset (initial or experimental)
        if isinstance(run_seed, bool) or not isinstance(run_seed, int):
            raise S519Error("rng_invalid_seed", f"run_seed must be an int, got {run_seed!r}")
        super().__init__(**BACKBONE_KWARGS)
        self.spec = spec
        self.preset = spec.preset
        self.method = spec.method
        self.position = spec.position
        self.run_seed = run_seed
        allowed: tuple[str, ...] = ("pointnext.",)
        if spec.method != "none":
            if (spec.source_channels, spec.target_channels) != POSITION_CHANNELS[spec.position]:
                raise S519Error("config_invalid", f"{spec.preset}: Ds/Dt differ from position {spec.position}")
            # Built with skip_init and initialised from dedicated generators: no global RNG draw.
            self.s519_context = S519Context(spec, run_seed=run_seed)
            allowed += ("s519_context.tokenizer.", "s519_context.fusion.")
            if spec.method == "attention":
                allowed += ("s519_context.block.",)
        check_construction(self)
        unexpected = [name for name in self.state_dict() if not name.startswith(allowed)]
        if unexpected:
            raise S519Error("construction_invalid", f"{spec.preset}: unexpected state keys {unexpected[:5]}")
        new_parameters = sum(p.numel() for name, p in self.named_parameters() if name.startswith("s519_context."))
        expected_new = theoretical_parameter_counts(spec)["total"]
        if new_parameters != expected_new:
            raise S519Error(
                "construction_invalid",
                f"{spec.preset}: {new_parameters} new parameters, Policy 5.5 gives {expected_new}",
            )
        # Plain attribute (not an nn.Module): references the backbone without registering it again.
        self.adapter = PointNeXtSAdapter(self)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config["s519_preset"] = self.preset
        return config

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The existing per-window forward. Only C0 may use it: a context preset run window by window would
        silently drop the context, so it stops and points to forward_video."""
        if self.method != "none":
            raise S519Error("video_forward_required", f"{self.preset} needs forward_video (all windows of a video)")
        return super().forward(batch)

    def _c0_window(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # The existing wrapper forward, unchanged (I-1). Returns [1, N, 2].
        return PointNeXtSSegmentor.forward(self, {"points": points, "features": features})["logits"]

    def forward_video(self, windows: Sequence[Mapping[str, Any]], *, use_checkpoint: bool,
                      geometry_memo: Any = None) -> list[torch.Tensor]:
        """Logits of every window of ONE video, in the given (window_id) order.

        `windows` are single-window batches with `points` [1, N, 3] and `features` [1, N, 2] already on the
        model's device. M = 0 returns an empty list (no context, no forward). use_checkpoint is the M-1 switch
        and is passed explicitly by the caller (True for training; False for inference and reference runs):
        C0 checkpoints the whole window path, C1/C2 region A only.

        geometry_memo (Policy I-7a, `m1_geometry_memo`): None (M-1 as before) or a GeometryMemoSession of this
        video, only with use_checkpoint=True. It is passed to the same checkpoint regions as `context_fn`; the
        caller finalizes it after the backward (trainer)."""
        if not isinstance(use_checkpoint, bool):
            raise TypeError("use_checkpoint must be given explicitly as a bool")
        if geometry_memo is not None:
            from .geometry_memo import GeometryMemoSession

            if not isinstance(geometry_memo, GeometryMemoSession) or not use_checkpoint:
                raise S519Error("config_invalid", "geometry_memo needs a GeometryMemoSession and use_checkpoint=True")
        if self.method == "none":
            logits = self._forward_video_c0(windows, use_checkpoint, geometry_memo)
        else:
            logits = self._forward_video_context(windows, use_checkpoint, geometry_memo)
        for window, out in zip(windows, logits):
            n_points = window["points"].shape[1]
            if tuple(out.shape) != (1, n_points, self.num_classes):
                raise S519Error("window_shape_invalid", f"logits shape {tuple(out.shape)} for N={n_points}")
        return logits

    def _forward_video_c0(self, windows: Sequence[Mapping[str, Any]], use_checkpoint: bool,
                          geometry_memo: Any = None) -> list[torch.Tensor]:
        logits: list[torch.Tensor] = []
        for window_index, window in enumerate(windows):
            points, features = window["points"], window["features"]
            # Small-window, shape, dtype and finiteness checks run before any sampling / custom op (I-4).
            check_window_input(points, features, feature_dim=self.feature_dim)
            if use_checkpoint and geometry_memo is not None:
                logits.append(checkpoint(self._c0_window, points, features, use_reentrant=False,
                                         context_fn=geometry_memo.context_fn(window_index, "full")))
            elif use_checkpoint:
                logits.append(checkpoint(self._c0_window, points, features, use_reentrant=False))
            else:
                logits.append(self._c0_window(points, features))
        return logits

    def _forward_video_context(self, windows: Sequence[Mapping[str, Any]], use_checkpoint: bool,
                               geometry_memo: Any = None) -> list[torch.Tensor]:
        position = self.position
        context_modules = self.s519_context
        tokens: list[torch.Tensor] = []
        states: list[tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]] = []
        # Phase 1: every window to its source / target; the graph of each window is kept (no detach).
        for window_index, window in enumerate(windows):
            pos, x = self.adapter.prepare(window)  # window checks run here, before any custom op
            if use_checkpoint and geometry_memo is not None:
                outputs = checkpoint(self.adapter.region_a, position, pos, x, use_reentrant=False,
                                     context_fn=geometry_memo.context_fn(window_index, "A"))
            elif use_checkpoint:
                outputs = checkpoint(self.adapter.region_a, position, pos, x, use_reentrant=False)
            else:
                outputs = self.adapter.region_a(position, pos, x)
            source, target, rest = self.adapter.split_region_a(position, outputs)
            tokens.append(context_modules.tokenizer(source, exists_mask(source)))
            states.append((pos, target, rest))
        if not states:
            return []  # M = 0: no token, no softmax / mean, nothing to fuse
        # Phase 2: context over all non-empty windows of this video only (self included).
        context = context_modules.mix(torch.stack(tokens, dim=0))
        # Phase 3: fuse into each window's target and resume the rest of the network.
        logits: list[torch.Tensor] = []
        for index, (pos, target, rest) in enumerate(states):
            fused = context_modules.fusion(target, context[index])
            logits.append(self.adapter.resume(position, fused, pos, rest))
        return logits
