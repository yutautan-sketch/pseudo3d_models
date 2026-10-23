from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 S19-1: PointNeXt-S feature adapter (Policy 7.1 I-1, I-3, I-4, I-9).
#
# Not an nn.Module: it only references segmentor.pointnext, so no backbone
# parameter is registered twice and the state keys stay `pointnext.*`.
#
# OpenPoints layout (static audit; Stage5 6cb39dc / OpenPoints c237b59):
#   encoder.forward_seg_feat -> p, f lists of length 6
#     index 0 input | 1 stem (32, N) | 2 SA1 (64, N//4) | 3 SA2 (128, N//16)
#           4 SA3 (256, N//64) | 5 SA4 (512, N//256)
#   PointNextDecoder.forward runs FP1..FP4 as i = -1..-4 and WRITES f[i-1]:
#     FP1 overwrites the SA3 slot (index 4) ... FP4 overwrites the stem slot.
#   Each decoder stage is one FeaturePropogation; decoder.decoder[i][1:] is empty.
# Therefore the adapter works on a COPY of the lists and takes SA3 before FP1.
# C0 does not use the staged path: it calls the existing forward (I-1).
# ----------------------------------------------------------------------------

MIN_POINTS_INTERNAL = 256      # N_w // 256 >= 1: SA4 keeps at least one point
MIN_POINTS_FP_NEIGHBORS = 768  # N_w // 256 >= 3: FP1 interpolates from 3 SA4 neighbours
NUM_ENCODER_STAGES = 5
NUM_DECODER_STAGES = 4
SLOT_STEM, SLOT_SA1, SLOT_SA2, SLOT_SA3, SLOT_SA4 = 1, 2, 3, 4, 5
STAGE_CHANNELS = {SLOT_STEM: 32, SLOT_SA1: 64, SLOT_SA2: 128, SLOT_SA3: 256, SLOT_SA4: 512}
NORM_GROUPS = 8


def stage_point_counts(n_points: int) -> list[int]:
    """Points per list slot [input, stem, SA1, SA2, SA3, SA4]; FPS keeps N // 4 at every SA (I-4)."""
    counts = [n_points, n_points]
    for _ in range(NUM_ENCODER_STAGES - 1):
        counts.append(counts[-1] // 4)
    return counts


def check_window_points(n_points: int) -> None:
    """I-4: stop BEFORE any sampling / custom op, telling the two small-window cases apart."""
    if n_points <= 0:
        raise S519Error("window_empty", "an empty window reached the model", n_points=n_points)
    if n_points < MIN_POINTS_INTERNAL:
        raise S519Error(
            "window_internal_stage_empty",
            f"N_w={n_points} < {MIN_POINTS_INTERNAL}: an internal stage would have 0 points",
            n_points=n_points,
        )
    if n_points < MIN_POINTS_FP_NEIGHBORS:
        raise S519Error(
            "window_too_few_fp_neighbors",
            f"N_w={n_points} < {MIN_POINTS_FP_NEIGHBORS}: SA4 would have fewer than 3 points for FP1",
            n_points=n_points,
        )


def check_window_input(points: torch.Tensor, features: torch.Tensor, *, feature_dim: int) -> int:
    """Shape, dtype and finiteness of one window ([1, N, 3] / [1, N, C]); returns N. Runs before any custom op."""
    if points.ndim != 3 or points.shape[0] != 1 or points.shape[-1] != 3:
        raise S519Error("window_shape_invalid", f"points must be [1, N, 3], got {tuple(points.shape)}")
    if features.ndim != 3 or tuple(features.shape[:2]) != tuple(points.shape[:2]) or features.shape[-1] != feature_dim:
        raise S519Error("window_shape_invalid", f"features must be [1, N, {feature_dim}], got {tuple(features.shape)}")
    if points.dtype != torch.float32 or features.dtype != torch.float32:
        raise S519Error("window_shape_invalid", "points and features must be float32 (no AMP)")
    n_points = int(points.shape[1])
    check_window_points(n_points)
    if not bool(torch.isfinite(points).all()) or not bool(torch.isfinite(features).all()):
        raise S519Error("non_finite_input", "a window input contains NaN or Inf")
    return n_points


def exists_mask(feature: torch.Tensor) -> torch.Tensor:
    """I-3: the [1, N_s] existence mask from the stage tensor's SHAPE only (never labels/valid_mask/point_indices).

    With b_w = 1 and no padding every point exists."""
    if feature.ndim != 3 or feature.shape[0] != 1:
        raise S519Error("window_shape_invalid", f"stage feature must be [1, C, N_s], got {tuple(feature.shape)}")
    if feature.shape[-1] < 1:
        raise S519Error("window_internal_stage_empty", "a stage has 0 points")
    return torch.ones((1, feature.shape[-1]), dtype=torch.bool, device=feature.device)


class PointNeXtSAdapter:
    """Staged calls into the existing PointNeXt-S modules (I-1)."""

    def __init__(self, segmentor: nn.Module) -> None:
        self.segmentor = segmentor
        self.base = segmentor.pointnext
        self.stages = self.base.decoder.decoder
        if len(self.stages) != NUM_DECODER_STAGES:
            raise S519Error("construction_invalid", f"expected {NUM_DECODER_STAGES} decoder stages")

    def prepare(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """The existing wrapper's input preparation (pos [1, N, 3], x [1, C, N]), after the window checks."""
        check_window_input(batch["points"], batch["features"], feature_dim=int(self.segmentor.feature_dim))
        prepared = self.segmentor._prepare_openpoints_batch(dict(batch))
        return prepared["pos"], prepared["x"]

    def encode(self, pos: torch.Tensor, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encoder lists as NEW lists owned by the caller (the decoder never sees the encoder's own lists)."""
        p, f = self.base.encoder.forward_seg_feat({"pos": pos, "x": x})
        if len(p) != NUM_ENCODER_STAGES + 1 or len(f) != NUM_ENCODER_STAGES + 1:
            raise S519Error("construction_invalid", "unexpected encoder output length")
        return list(p), list(f)

    def fp_stage(self, stage: int, p: list[torch.Tensor], f: list[torch.Tensor]) -> torch.Tensor:
        """FP<stage> (1 = deepest) exactly as PointNextDecoder.forward computes it; does not write into f."""
        if isinstance(stage, bool) or not isinstance(stage, int) or not 1 <= stage <= NUM_DECODER_STAGES:
            raise S519Error("resume_stage_invalid", f"FP stage must be an int in 1..{NUM_DECODER_STAGES}, got {stage!r}")
        i = -stage
        return self.stages[i][0]([p[i - 1], f[i - 1]], [p[i], f[i]])

    def decode_from(self, p: list[torch.Tensor], f: list[torch.Tensor], first_stage: int = 1) -> torch.Tensor:
        """FP<first_stage>..FP4 on a COPY of f; returns the decoder's final feature [1, 32, N].

        first_stage is the first FP still to run: 1 (from the encoder lists) to 4 (only FP4 left). The input
        state must hold, in the slot FP<first_stage> reads as its coarse feature, the output of the previous FP
        stage (or the encoder output for 1). "Everything already decoded" is not a resume point: a caller that
        already has the final feature goes to head_logits directly. Any other value (including bool / float)
        stops with resume_stage_invalid."""
        if isinstance(first_stage, bool) or not isinstance(first_stage, int) \
                or not 1 <= first_stage <= NUM_DECODER_STAGES:
            raise S519Error(
                "resume_stage_invalid",
                f"first_stage must be an int in 1..{NUM_DECODER_STAGES}, got {first_stage!r}",
            )
        if len(p) != NUM_ENCODER_STAGES + 1 or len(f) != NUM_ENCODER_STAGES + 1:
            raise S519Error("resume_stage_invalid", "the resume state must hold the 6 encoder list slots")
        f = list(f)
        for stage in range(first_stage, NUM_DECODER_STAGES + 1):
            i = -stage
            f[i - 1] = self.fp_stage(stage, p, f)
        return f[-NUM_DECODER_STAGES - 1]

    def head_logits(self, feature: torch.Tensor) -> torch.Tensor:
        """Existing SegHead; returns [1, N, num_classes] like the wrapper's forward."""
        return self.base.head(feature).transpose(1, 2).contiguous()

    def run_staged(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Full staged pass with the named features of the four positions (for shape/parity checks).

        sa3 is read from the encoder list before FP1 runs; fp1 is computed into a separate tensor."""
        pos, x = self.prepare(batch)
        p, f = self.encode(pos, x)
        sa3, sa4 = f[SLOT_SA3], f[SLOT_SA4]
        fp1 = self.fp_stage(1, p, f)
        resumed = list(f)
        resumed[SLOT_SA3] = fp1
        final = self.decode_from(p, resumed, first_stage=2)
        return {"sa3": sa3, "sa4": sa4, "fp1": fp1, "final": final, "logits": self.head_logits(final)}

    # --- context positions 1..4 (Policy 4.1 / 5.2; M-1 region A = input -> source and target) ---------------
    #
    # region_a(position, pos, x) returns a tuple of TENSORS only (so it can be one non-reentrant checkpoint
    # region): the source feature, the target feature (position 4: separate; otherwise the same tensor once),
    # and the resume state the remaining decoder needs. Every call builds its own lists from the encoder, so a
    # recomputation never reads a list that the decoder rewrote (I-1, I-7). The stem keeps the input
    # positions (p[1] is p[0]); resume() therefore takes `pos` from outside instead of a region output.
    #
    #   1  decoder final -> decoder final : region A = encoder + FP1..FP4      ; resume = head
    #   2  SA4 -> SA4                     : region A = encoder                 ; resume = FP1..FP4 + head
    #   3  FP1 -> FP1                     : region A = encoder + FP1           ; resume = FP2..FP4 + head
    #   4  SA3 -> FP1                     : region A = encoder + FP1, SA3 read ; resume = FP2..FP4 + head
    #      before FP1 runs (the SA3 slot is never overwritten here: fp_stage writes nothing)

    def _encode_checked(self, pos: torch.Tensor, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        p, f = self.encode(pos, x)
        if p[SLOT_STEM] is not p[0]:
            raise S519Error("construction_invalid", "the stem is expected to keep the input positions")
        return p, f

    def region_a(self, position: int, pos: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        check_position(position)  # before the encoder runs
        p, f = self._encode_checked(pos, x)
        if position == 1:
            return (self.decode_from(p, f, first_stage=1),)
        if position == 2:
            return (f[SLOT_SA4], p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3], p[SLOT_SA4],
                    f[SLOT_STEM], f[SLOT_SA1], f[SLOT_SA2], f[SLOT_SA3])
        if position in (3, 4):
            sa3 = f[SLOT_SA3]                      # taken before FP1
            fp1 = self.fp_stage(1, p, f)           # FP1 output as a separate tensor
            rest = (p[SLOT_SA1], p[SLOT_SA2], p[SLOT_SA3], f[SLOT_STEM], f[SLOT_SA1], f[SLOT_SA2])
            return ((fp1,) if position == 3 else (sa3, fp1)) + rest
        raise S519Error("position_invalid", f"position must be 1..4, got {position!r}")

    def split_region_a(
        self, position: int, outputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """(source, target, resume state) with the tuple length and the channel widths of Policy 4.1 checked."""
        check_position(position)
        if not isinstance(outputs, tuple) or len(outputs) != REGION_A_LENGTH[position] \
                or not all(torch.is_tensor(item) for item in outputs):
            raise S519Error(
                "region_state_invalid",
                f"position {position}: region A must return {REGION_A_LENGTH[position]} tensors",
            )
        if position == 1:
            source = target = outputs[0]
            rest: tuple[torch.Tensor, ...] = ()
        elif position == 2:
            source = target = outputs[0]
            rest = outputs[1:]
        elif position == 3:
            source = target = outputs[0]
            rest = outputs[1:]
        elif position == 4:
            source, target = outputs[0], outputs[1]
            rest = outputs[2:]
        else:
            raise S519Error("position_invalid", f"position must be 1..4, got {position!r}")
        source_channels, target_channels = POSITION_CHANNELS[position]
        if source.ndim != 3 or source.shape[1] != source_channels or target.ndim != 3 \
                or target.shape[1] != target_channels:
            raise S519Error("window_shape_invalid", f"position {position}: unexpected source/target widths")
        return source, target, rest

    def resume(self, position: int, fused: torch.Tensor, pos: torch.Tensor,
               rest: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Remaining decoder stages and the head after fusion; returns [1, N, num_classes]."""
        check_position(position)
        if not isinstance(rest, tuple) or len(rest) != RESUME_STATE_LENGTH[position] \
                or not all(torch.is_tensor(item) for item in rest):
            raise S519Error(
                "region_state_invalid",
                f"position {position}: the resume state must hold {RESUME_STATE_LENGTH[position]} tensors",
            )
        if position == 1:
            return self.head_logits(fused)
        if position == 2:
            p_sa1, p_sa2, p_sa3, p_sa4, f_stem, f_sa1, f_sa2, f_sa3 = rest
            p = [pos, pos, p_sa1, p_sa2, p_sa3, p_sa4]
            f = [None, f_stem, f_sa1, f_sa2, f_sa3, fused]  # f[0] (raw input) is never read by the decoder
            return self.head_logits(self.decode_from(p, f, first_stage=1))
        if position in (3, 4):
            p_sa1, p_sa2, p_sa3, f_stem, f_sa1, f_sa2 = rest
            p = [pos, pos, p_sa1, p_sa2, p_sa3, None]       # slot 5 (SA4) is not read after FP1
            f = [None, f_stem, f_sa1, f_sa2, fused, None]   # fused FP1 output in the SA3 slot, as the decoder has it
            return self.head_logits(self.decode_from(p, f, first_stage=2))
        raise S519Error("position_invalid", f"position must be 1..4, got {position!r}")


# Source / target channel widths per position (Policy 4.1): Ds, Dt.
POSITION_CHANNELS: dict[int, tuple[int, int]] = {1: (32, 32), 2: (512, 512), 3: (256, 256), 4: (256, 256)}
# Tuple lengths of region A's output and of the resume state per position.
REGION_A_LENGTH: dict[int, int] = {1: 1, 2: 9, 3: 7, 4: 8}
RESUME_STATE_LENGTH: dict[int, int] = {1: 0, 2: 8, 3: 6, 4: 6}


def check_position(position: object) -> int:
    """A context position is an int 1..4 (True / 1.0 / "1" are refused), checked before any computation."""
    if isinstance(position, bool) or not isinstance(position, int) or position not in POSITION_CHANNELS:
        raise S519Error("position_invalid", f"position must be an int in 1..4, got {position!r}")
    return position


def check_construction(segmentor: nn.Module) -> None:
    """I-9: stop on a construction that differs from the fixed experiment; nothing is corrected silently."""
    from openpoints.models.backbone.pointnext import FeaturePropogation

    from stage5.models.norm_layers import Stage5GroupNorm

    problems: list[str] = []
    for name, module in segmentor.named_modules():
        if isinstance(module, nn.modules.dropout._DropoutNd):
            problems.append(f"{name}: dropout module present (dropout must be 0)")
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            problems.append(f"{name}: BatchNorm present (GroupNorm 8 required)")
        if isinstance(module, nn.GroupNorm) and (
            not isinstance(module, Stage5GroupNorm) or module.num_groups != NORM_GROUPS or not module.affine
        ):
            problems.append(f"{name}: GroupNorm is not Stage5GroupNorm with {NORM_GROUPS} affine groups")
    norms = [m for m in segmentor.modules() if isinstance(m, Stage5GroupNorm)]
    if not norms:
        problems.append("no Stage5GroupNorm found")

    stages = segmentor.pointnext.decoder.decoder
    if len(stages) != NUM_DECODER_STAGES:
        problems.append(f"decoder has {len(stages)} stages, expected {NUM_DECODER_STAGES}")
    for index, stage in enumerate(stages):
        if len(stage) != 1 or not isinstance(stage[0], FeaturePropogation):
            problems.append(f"decoder stage {index} is not a single FeaturePropogation")
    if len(segmentor.pointnext.encoder.encoder) != NUM_ENCODER_STAGES:
        problems.append("encoder does not have 5 stages")

    for name, parameter in segmentor.named_parameters():
        if parameter.dtype != torch.float32:
            problems.append(f"{name}: parameter dtype {parameter.dtype} (float32 required)")
    if problems:
        raise S519Error("construction_invalid", "; ".join(problems))
