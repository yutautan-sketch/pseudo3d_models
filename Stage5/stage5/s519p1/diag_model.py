from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from stage5.s519.adapter import SLOT_SA2, SLOT_SA4, SLOT_STEM, exists_mask
from stage5.s519.trainer import move_window_batch

from .diag import DiagError

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-3: the torch side of D2 / D3 (diagnostic plan v5 §13.3-§15.2). Eval mode, no gradient.
#
# D2 (C0): the staged path of the existing adapter (encoder -> FP1..FP4 -> SegHead), which is the S5-19 I-1
#   staged equivalent of the wrapper's forward; the identity check against the saved predictions (§13.5) is
#   what makes it count. FPS indices are recorded by wrapping each SetAbstraction's `sample_fn` (an instance
#   attribute) with a function that calls the original and keeps its return value; the output is unchanged.
# D3 (C1-1, position 1): the model's own tokenizer / mean / fusion / head, with the context replaced per
#   condition: (a) normal, (b) normal recomputed from scratch, (c) own window token only, (d) another video's
#   context (fixed cyclic shift).
# ----------------------------------------------------------------------------

STAGES = ("sa1", "sa2", "sa3", "sa4")


class FpsRecorder:
    """Install on a segmentor; `take()` returns this forward's FPS indices per SA stage (window-local)."""

    def __init__(self, segmentor: torch.nn.Module) -> None:
        modules = [m for m in segmentor.pointnext.encoder.modules() if hasattr(m, "sample_fn")]
        if len(modules) != len(STAGES):
            raise DiagError(f"expected {len(STAGES)} sampling modules, found {len(modules)}")
        self._calls: list[torch.Tensor] = []
        self._originals = []
        for module in modules:
            original = module.sample_fn
            self._originals.append((module, original))

            def wrapped(p, n, _original=original):
                idx = _original(p, n)
                self._calls.append(idx.detach().clone())
                return idx

            module.sample_fn = wrapped

    def take(self) -> dict[str, np.ndarray]:
        if len(self._calls) != len(STAGES):
            raise DiagError(f"{len(self._calls)} FPS calls in one forward, expected {len(STAGES)}")
        out = {name: call[0].long().cpu().numpy() for name, call in zip(STAGES, self._calls)}
        self._calls = []
        return out

    def remove(self) -> None:
        for module, original in self._originals:
            module.sample_fn = original
        self._originals = []


def compose_fps(fps: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Window-local point indices of the SA2 and SA4 points (each stage indexes the previous one)."""
    sa1 = fps["sa1"]
    sa2 = sa1[fps["sa2"]]
    sa3 = sa2[fps["sa3"]]
    return {"sa2": sa2, "sa4": sa3[fps["sa4"]]}


@torch.no_grad()
def c0_window_features(model: torch.nn.Module, batch: Mapping[str, Any], recorder: FpsRecorder
                       ) -> dict[str, np.ndarray]:
    """stem [N,32], sa2 [N/16,128], sa4 [N/256,512], decoder_final [N,32], logits [N,2] (float32), fps."""
    adapter = model.adapter
    pos, x = adapter.prepare(batch)
    p, f = adapter.encode(pos, x)
    final = adapter.decode_from(p, f, first_stage=1)
    logits = adapter.head_logits(final)
    fps = recorder.take()

    def points_major(t: torch.Tensor) -> np.ndarray:  # [1, C, n] -> [n, C]
        return t[0].transpose(0, 1).float().cpu().numpy()

    return {"stem": points_major(f[SLOT_STEM]), "sa2": points_major(f[SLOT_SA2]), "sa4": points_major(f[SLOT_SA4]),
            "decoder_final": points_major(final), "logits": logits[0].float().cpu().numpy(),
            "prob": torch.softmax(logits[0].float(), dim=-1).cpu().numpy().astype(np.float32), "fps": fps}


@torch.no_grad()
def c1_video_tokens(model: torch.nn.Module, windows: Sequence[Mapping[str, Any]]
                    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Phase 1 of the C1 forward (position 1): per window the decoder-final target and its token."""
    if model.method != "mean" or model.position != 1:
        raise DiagError("D3 needs the C1-1 mean context at position 1")
    targets, tokens = [], []
    for window in windows:
        pos, x = model.adapter.prepare(window)
        outputs = model.adapter.region_a(1, pos, x)
        source, target, _rest = model.adapter.split_region_a(1, outputs)
        tokens.append(model.s519_context.tokenizer(source, exists_mask(source)))
        targets.append(target)
    return targets, tokens


@torch.no_grad()
def c1_logits(model: torch.nn.Module, targets: Sequence[torch.Tensor], contexts: Sequence[torch.Tensor]
              ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fusion with the given per-window context, then the head: (logits float32 [N, 2], the evaluation's
    on-device float32 softmax [N, 2]) per window."""
    out = []
    for target, context in zip(targets, contexts):
        logits = model.adapter.head_logits(model.s519_context.fusion(target, context))[0].float()
        out.append((logits.cpu().numpy(), torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)))
    return out


def mean_context(model: torch.nn.Module, tokens: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    mixed = model.s519_context.mix(torch.stack(list(tokens), dim=0))
    return [mixed[i] for i in range(mixed.shape[0])]


def to_device(windows: Sequence[Any], device: torch.device) -> list[dict[str, Any]]:
    return [move_window_batch(w.batch, device) for w in windows]


def seeded_random_c0(run_seed: int, device: torch.device) -> torch.nn.Module:
    """The same C0 structure with a fresh OpenPoints initialization from a fixed global seed (the D2
    architecture control; NOT the training start, which was the S3DIS-transfer artifact)."""
    from stage5.s519.model import build_initial_model

    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    model = build_initial_model("C0", run_seed)
    return model.to(device).eval()


def logit_margin(logits: np.ndarray) -> np.ndarray:
    """z = logit(femur) - logit(background), float64."""
    logits = np.asarray(logits, dtype=np.float64)
    return logits[:, 1] - logits[:, 0]


def check_eval(model: torch.nn.Module) -> None:
    if model.training:
        raise DiagError("the model must be in eval mode")


Callback = Callable[..., None]
