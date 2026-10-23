from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from stage5.utils.split_identity import file_sha256

from .config import fixed_training_contract
from .errors import S519Error
from .evaluation import SplitPrediction, predict_split
from .state import build_model_from_checkpoint, s519_record
from .video_data import VideoIndex

# ----------------------------------------------------------------------------
# S5-19 S19-4b: inference from a saved S5-19 checkpoint (Policy 7.2.4, V-INF-3).
#
# The model is rebuilt from the SAVED preset and loaded whole with strict=True
# (stage5.s519.state). The window settings come from the saved training
# contract; a requested setting that differs stops instead of being used.
# Inputs are a Dataset built by the caller (the CLI applies the split /
# seal contract before any H5 is opened). The legacy loaders refuse these
# checkpoints (model_factory guard).
# ----------------------------------------------------------------------------


def load_s519_checkpoint(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """torch.load(weights_only=True) after an optional file-hash check (the expected hash comes from the run
    record, never from the file itself)."""
    path = Path(path)
    if not path.is_file():
        raise S519Error("checkpoint_format_invalid", "the checkpoint file is missing")
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise S519Error("checkpoint_hash_mismatch", "the checkpoint SHA-256 differs from the recorded value")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise S519Error("checkpoint_format_invalid", "the checkpoint is not a mapping")
    return payload


def saved_window(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The window contract recorded at training; it must still be the fixed one."""
    record = s519_record(checkpoint)
    window = record["training_contract"].get("window")
    if window != fixed_training_contract()["window"]:
        raise S519Error("inference_window_mismatch", "the saved window contract is not the fixed 16/8/tail")
    return dict(window)


def check_requested_window(checkpoint: Mapping[str, Any], requested: Mapping[str, Any] | None) -> dict[str, Any]:
    """None means "use the saved settings"; any requested value must equal the saved one."""
    window = saved_window(checkpoint)
    for key, value in (requested or {}).items():
        if key not in window or window[key] != value:
            raise S519Error("inference_window_mismatch",
                            f"requested window {key}={value!r} differs from the saved {window.get(key)!r}")
    return window


def check_dataset_window(dataset: Any, window: Mapping[str, Any]) -> None:
    # Types are checked before values: 16.9 or True is never read as the integer 16 / 1.
    size, stride, tail = dataset.window_size_frames, dataset.window_stride_frames, dataset.include_tail_window
    if isinstance(size, bool) or not isinstance(size, int) or isinstance(stride, bool) \
            or not isinstance(stride, int) or not isinstance(tail, bool):
        raise S519Error("inference_window_mismatch", "the Dataset window settings have unexpected types")
    observed = (size, stride, tail)
    if observed != (window["size_frames"], window["stride_frames"], window["include_tail"]) \
            or getattr(dataset, "window_mode", None) != "overlap":
        raise S519Error("inference_window_mismatch", f"the Dataset window {observed} differs from the checkpoint")


def model_for_inference(checkpoint: Mapping[str, Any], device: torch.device) -> nn.Module:
    model = build_model_from_checkpoint(checkpoint)  # initial entry: experimental specs refused
    model.to(device)
    model.eval()
    return model


def infer_split(checkpoint: Mapping[str, Any], dataset: Any, device: torch.device, *,
                requested_window: Mapping[str, Any] | None = None) -> SplitPrediction:
    """Aggregated predictions of every video of `dataset` with the checkpoint's own preset and window."""
    window = check_requested_window(checkpoint, requested_window)
    check_dataset_window(dataset, window)
    model = model_for_inference(checkpoint, device)
    return predict_split(model, dataset, VideoIndex(dataset), device)
