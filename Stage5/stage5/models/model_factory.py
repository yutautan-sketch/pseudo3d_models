from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from .base_segmentor import BasePointSegmentor
from .mlp_baseline_segmentor import MLPBaselineSegmentor, mlp_baseline
from .pointnext_s_segmentor import PointNeXtSSegmentor, pointnext_s


ModelBuilder = Callable[..., BasePointSegmentor]


_MODEL_BUILDERS: dict[str, ModelBuilder] = {
    "mlp_baseline": mlp_baseline,
    "pointnext_s": pointnext_s,
}


def list_stage5_models() -> list[str]:
    return sorted(_MODEL_BUILDERS.keys())


class S519CheckpointRefused(ValueError):
    """An S5-19 checkpoint reached a legacy loader; it must be read through stage5.s519.state."""


def _is_s519_checkpoint(checkpoint: Any) -> bool:
    """Any one S5-19 marker suffices (S5-19 report 9.4): schema, `s519` record, `config.s519`, or a context key.

    C0 has no context key, so the metadata markers are what identify it."""
    if not isinstance(checkpoint, dict):
        return False
    schema = checkpoint.get("schema")
    if isinstance(schema, str) and schema.startswith("s519-state-"):
        return True
    if "s519" in checkpoint:
        return True
    config = checkpoint.get("config")
    if isinstance(config, dict) and "s519" in config:
        return True
    candidates = [checkpoint] + [checkpoint.get(key) for key in ("model", "model_state_dict", "state_dict")]
    return any(
        isinstance(state, dict) and any(isinstance(key, str) and key.startswith("s519_context.") for key in state)
        for state in candidates
    )


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    # Every legacy weight load (evaluate_stage5, infer_stage5, load_stage5_checkpoint and the checks built on
    # them) passes here, so an S5-19 checkpoint is refused once, before any key is read or dropped.
    if _is_s519_checkpoint(checkpoint):
        raise S519CheckpointRefused(
            "This is an S5-19 checkpoint; load it with stage5.s519.state.build_model_from_checkpoint "
            "(the legacy loaders would drop or ignore its context modules)."
        )
    if isinstance(checkpoint, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        if all(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint
    raise ValueError("Checkpoint does not contain a recognizable model state dict")


def load_stage5_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    strict: bool = False,
    map_location: str | torch.device = "cpu",
) -> tuple[list[str], list[str]]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = _extract_state_dict(checkpoint)
    load_result = model.load_state_dict(state_dict, strict=strict)
    return list(load_result.missing_keys), list(load_result.unexpected_keys)


def build_stage5_model(
    name: str = "mlp_baseline",
    *,
    num_classes: int = 2,
    feature_dim: int = 2,
    checkpoint: str | Path | None = None,
    strict_checkpoint: bool = False,
    **kwargs: Any,
) -> BasePointSegmentor:
    key = name.lower()
    if key not in _MODEL_BUILDERS:
        available = ", ".join(list_stage5_models())
        raise ValueError(f"Unknown Stage5 model '{name}'. Available models: {available}")

    model = _MODEL_BUILDERS[key](
        num_classes=num_classes,
        feature_dim=feature_dim,
        **kwargs,
    )

    if checkpoint is not None:
        load_stage5_checkpoint(
            model,
            checkpoint,
            strict=strict_checkpoint,
        )

    return model


__all__ = [
    "MLPBaselineSegmentor",
    "PointNeXtSSegmentor",
    "build_stage5_model",
    "list_stage5_models",
    "load_stage5_checkpoint",
]
