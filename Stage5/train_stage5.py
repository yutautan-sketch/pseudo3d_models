from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from stage5.datasets import Pseudo3DPointCloudDataset, pad_point_window_collate
from stage5.evaluation import provenance as prov
from stage5.evaluation import roles
from stage5.models import build_stage5_model
from stage5.models.norm_layers import SUPPORTED_POINTNEXT_NORMS
from stage5.training import SegmentationMetricAccumulator, build_loss
from stage5.utils.class_weights import (
    compute_class_counts_from_h5,
    pointnext_class_weights_from_counts,
)
from stage5.utils.split_contract import resolve_active_contract
from stage5.utils.split_identity import file_sha256
from stage5.utils.h5_io import load_stage5_pointcloud_h5
from stage5.utils.label_policy import DEFAULT_LABEL_POLICY, SUPPORTED_LABEL_POLICIES, summarize_label_policy_for_arrays
from stage5.utils.rotation_augmentation import (
    DEFAULT_MAX_ABS_DEGREES,
    MODE_NONE,
    SUPPORTED_AUGMENTATION_MODES,
    AugmentationConfig,
)
from stage5.training.losses import DICE_NEGATIVE_ONLY_MODES
from stage5.training.val_aggregation import AggregationError, ValidationAggregator


# ----------------------------------------------------------------------------
# S5-18 S18-2 (management document 3.2 / 4.1 / 5.3 / 5.4 / 6).
#
# --run_profile legacy (default) keeps every historical behaviour. The s5_18
# profile adds, around an unchanged CE computation:
#   * role allow-lists (train = train_core, val = validation, full identity
#     SHA-256) before any H5 is opened;
#   * run_provenance.json, with each epoch checkpoint's SHA-256 appended as it
#     is written; no best.pt (the auxiliary best is chosen later, by AP);
#   * stops on non-finite loss terms or gradient norm, on an epoch whose CE
#     normalizer is 0 or (train) that made no optimizer update;
#   * history: loss_ce / loss_objective_mean / counts, null when undefined.
# The composite loss (ce_dice) exists only in this profile. Its accumulation
# group is prefetched on the CPU; N_pre (the group's CE normalizer from labels,
# before the forward) scales the Dice term and N_obs (the CE's own
# loss_normalizer, accumulated as before) divides the gradient. The two must
# agree within NORMALIZER_REL_TOL or the run stops before the optimizer step.
# ----------------------------------------------------------------------------

RUN_PROFILE_LEGACY = "legacy"
RUN_PROFILE_S5_18 = "s5_18"
NORMALIZER_REL_TOL = 1e-6
DICE_ARG_NAMES = ("dice_lambda", "dice_epsilon", "dice_negative_only")
TRAINING_STOP_NAME = "training_stop_DO_NOT_SHARE.json"
AUX_BEST_NAME = "aux_best_selection.json"
PREFLIGHT_REPORT_NAME = "preflight_report_DO_NOT_SHARE.json"
TP0_STOP_FROM_EPOCH = 3
S5_18_LABEL_POLICY = "bbox_noncontour_ignore"


class TrainingStop(RuntimeError):
    """An S5-18 stop condition. Carries only positions and numbers, never paths or video IDs."""

    def __init__(self, reason: str, message: str, **details: Any) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.details = details


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def _gradient_norm(model: torch.nn.Module) -> float:
    norms = [p.grad.detach().norm(2) for p in model.parameters() if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms), 2).item())


def parse_feature_list(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_class_weight(value: str | None) -> list[float] | None:
    if value is None or value.strip() == "":
        return None
    if is_auto_class_weight(value):
        return None
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def is_auto_class_weight(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"auto", "pointnext_auto"}


def resolve_class_weight(
    args: argparse.Namespace,
    train_paths: Iterable[Path],
) -> tuple[list[float] | None, dict[str, Any]]:
    requested = args.class_weight
    if not is_auto_class_weight(requested):
        manual_weight = parse_class_weight(requested)
        return manual_weight, {
            "mode": "manual" if manual_weight is not None else "none",
            "requested": requested,
            "counts": None,
            "epsilon": None,
            "normalize": None,
            "resolved": manual_weight,
        }

    counts = compute_class_counts_from_h5(
        train_paths,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
    )
    resolved = pointnext_class_weights_from_counts(
        counts,
        epsilon=args.auto_class_weight_epsilon,
        normalize=args.normalize_auto_class_weight,
    )
    return resolved, {
        "mode": "auto",
        "requested": requested,
        "counts": [int(item) for item in counts.tolist()],
        "epsilon": float(args.auto_class_weight_epsilon),
        "normalize": bool(args.normalize_auto_class_weight),
        "resolved": resolved,
    }


def write_label_policy_diagnostics_csv(path: Path, *, split: str, per_file: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not per_file:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = ["split", *[key for key in per_file[0].keys()]]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_file:
            writer.writerow({"split": split, **row})


def compute_label_policy_diagnostics(h5_paths: Iterable[Path], *, policy: str) -> dict[str, Any]:
    """Aggregate source/effective label counts and BBox non-contour conversion
    stats across a split, for config.json / startup logging (S5-12). Reads each
    H5 independently of the training Dataset (mirrors resolve_class_weight's
    existing separate-scan style)."""
    totals: dict[str, int] = {}
    per_file: list[dict[str, Any]] = []
    for h5_path in h5_paths:
        data = load_stage5_pointcloud_h5(h5_path)
        stats = summarize_label_policy_for_arrays(
            policy,
            source_point_label=data["point_label"],
            source_valid_mask=data["valid_mask"],
            frame_order=data.get("frame_order"),
            pixel_xy=data.get("pixel_xy"),
            bbox_frame_order=data.get("bbox_frame_order"),
            bbox_local_xyxy=data.get("bbox_local_xyxy"),
            context=f"label_policy={policy!r} for {h5_path}",
        )
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + value
        per_file.append({"h5_path": str(h5_path), **stats})
    return {"policy": policy, "totals": totals, "num_files": len(per_file), "per_file": per_file}


def collect_h5_paths_from_dir(
    directory: str | Path,
    *,
    pattern: str,
    max_files: int = 0,
) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"H5 directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"H5 path is not a directory: {directory}")

    paths = sorted(path for path in directory.glob(pattern) if path.is_file())
    if max_files > 0:
        paths = paths[: int(max_files)]
    if not paths:
        raise FileNotFoundError(f"No H5 files matched {pattern!r} in {directory}")
    return paths


def read_list_paths(path: str | Path) -> list[Path]:
    list_path = Path(path)
    base_dir = list_path.parent
    paths: list[Path] = []
    with list_path.open("r", encoding="utf-8") as f:
        for line in f:
            token = line.strip()
            if not token or token.startswith("#"):
                continue
            h5_path = Path(token)
            if not h5_path.is_absolute():
                h5_path = base_dir / h5_path
            paths.append(h5_path)
    if not paths:
        raise ValueError(f"H5 list is empty: {list_path}")
    return paths


def split_train_val_paths(
    paths: list[Path],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    val_fraction = float(val_fraction)
    if val_fraction <= 0:
        return paths, []
    if val_fraction >= 1:
        raise ValueError("--val_fraction must be less than 1.0")
    if len(paths) < 2:
        raise ValueError("--val_fraction requires at least 2 H5 files")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(paths))
    rng.shuffle(indices)
    num_val = max(1, int(round(len(paths) * val_fraction)))
    num_val = min(num_val, len(paths) - 1)
    val_indices = set(indices[:num_val].tolist())
    train_paths = [path for i, path in enumerate(paths) if i not in val_indices]
    val_paths = [path for i, path in enumerate(paths) if i in val_indices]
    return train_paths, val_paths


def write_resolved_path_list(path: Path, h5_paths: Iterable[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for h5_path in h5_paths:
            f.write(f"{h5_path}\n")


def resolve_train_val_paths(args: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    if args.train_list is not None and args.train_dir is not None:
        raise ValueError("Specify only one of --train_list or --train_dir")
    if args.train_list is None and args.train_dir is None:
        raise ValueError("Specify either --train_list or --train_dir")

    if args.train_list is not None:
        train_paths = read_list_paths(args.train_list)
    else:
        train_paths = collect_h5_paths_from_dir(
            args.train_dir,
            pattern=args.h5_pattern,
            max_files=args.max_train_files,
        )

    if args.val_list is not None and args.val_dir is not None:
        raise ValueError("Specify only one of --val_list or --val_dir")
    if args.val_list is not None:
        val_paths = read_list_paths(args.val_list)
    elif args.val_dir is not None:
        val_paths = collect_h5_paths_from_dir(
            args.val_dir,
            pattern=args.h5_pattern,
            max_files=args.max_val_files,
        )
    else:
        train_paths, val_paths = split_train_val_paths(
            train_paths,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )

    if args.max_train_files > 0 and args.train_list is not None:
        train_paths = train_paths[: args.max_train_files]
    if args.max_val_files > 0 and args.val_list is not None:
        val_paths = val_paths[: args.max_val_files]

    return train_paths, val_paths


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            moved[key] = move_batch_to_device(value, device)
        else:
            moved[key] = value
    return moved


def make_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, tuple):
        return [make_jsonable(item) for item in value]
    if isinstance(value, list):
        return [make_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): make_jsonable(item) for key, item in value.items()}
    return value


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any] | None,
    best_score: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "best_score": float(best_score),
        },
        path,
    )


def make_dataset(
    h5_paths: str | Path | Iterable[str | Path],
    *,
    args: argparse.Namespace,
    seed: int,
    cache_data: bool,
    augmentation_mode: str = MODE_NONE,
) -> Pseudo3DPointCloudDataset:
    num_points = None if args.window_mode == "overlap" else args.num_points
    return Pseudo3DPointCloudDataset(
        h5_paths,
        num_points=num_points,
        features=parse_feature_list(args.features),
        normalize_points=not args.no_normalize_points,
        sampling_mode=args.sampling_mode,
        exclude_ignore_in_sampling=args.exclude_ignore_in_sampling,
        positive_oversample_ratio=args.positive_oversample_ratio,
        frame_window_size=args.frame_window_size,
        window_mode=args.window_mode,
        window_size_frames=args.window_size_frames,
        window_stride_frames=args.window_stride_frames,
        include_tail_window=args.include_tail_window,
        seed=seed,
        cache_data=cache_data,
        label_policy=args.label_policy,
        augmentation_mode=augmentation_mode,
        augmentation_rotation_degrees=args.augmentation_rotation_degrees,
        augmentation_seed=args.augmentation_seed,
    )


def make_loader(
    dataset: Pseudo3DPointCloudDataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    window_mode: str,
) -> DataLoader:
    collate_fn = pad_point_window_collate if window_mode == "overlap" else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_fn,
    )


def write_window_summary(
    path: Path,
    *,
    split: str,
    dataset: Pseudo3DPointCloudDataset,
) -> None:
    rows = dataset.get_window_summaries()
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "h5_index",
        "h5_path",
        "window_id",
        "start_frame",
        "end_frame",
        "num_points",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "split": split,
                    "h5_index": row["h5_index"],
                    "h5_path": row["h5_path"],
                    "window_id": row["window_id"],
                    "start_frame": row["start_frame"],
                    "end_frame": row["end_frame"],
                    "num_points": row["num_points"],
                }
            )


class TrainingDebugAccumulator:
    """Collect epoch-level diagnostics without changing the training objective."""

    def __init__(self, *, ignore_index: int = -1, positive_label: int = 1) -> None:
        self.ignore_index = int(ignore_index)
        self.positive_label = int(positive_label)
        self.total_points = 0
        self.valid_points = 0
        self.ignore_points = 0
        self.unpadded_points = 0
        self.padded_points = 0
        self.num_samples = 0
        self.empty_valid_samples = 0
        self.label_background = 0
        self.label_positive = 0
        self.pred_background = 0
        self.pred_positive = 0
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0
        self.valid_points_per_sample: list[int] = []
        self.num_points_per_sample: list[int] = []
        self.logit_background_sum = 0.0
        self.logit_positive_sum = 0.0
        self.prob_positive_sum = 0.0
        self.prob_positive_on_gt_background_sum = 0.0
        self.prob_positive_on_gt_positive_sum = 0.0
        self.logit_valid_count = 0
        self.gt_background_count_for_prob = 0
        self.gt_positive_count_for_prob = 0

    @staticmethod
    def _ratio(numerator: float, denominator: float) -> float:
        if denominator <= 0:
            return 0.0
        return float(numerator) / float(denominator)

    @torch.no_grad()
    def update(self, output: dict[str, torch.Tensor], batch: dict[str, Any]) -> None:
        logits = output["logits"].detach()
        labels = batch["labels"].detach()
        valid_mask = batch.get("valid_mask")
        if valid_mask is None:
            valid_mask = torch.ones_like(labels, dtype=torch.bool)
        else:
            valid_mask = valid_mask.detach().bool()

        metric_mask = valid_mask & (labels != self.ignore_index)
        predictions = torch.argmax(logits, dim=-1)

        total = int(labels.numel())
        valid = int(metric_mask.sum().item())
        self.total_points += total
        self.valid_points += valid
        self.ignore_points += total - valid

        if "num_points" in batch:
            num_points = batch["num_points"].detach().long()
        else:
            num_points = torch.full(
                (labels.shape[0],),
                labels.shape[1],
                dtype=torch.long,
                device=labels.device,
            )
        unpadded = int(num_points.sum().item())
        self.unpadded_points += unpadded
        self.padded_points += max(0, total - unpadded)
        self.num_samples += int(labels.shape[0])
        self.num_points_per_sample.extend(int(item) for item in num_points.detach().cpu().tolist())

        per_sample_valid = metric_mask.sum(dim=1).detach().cpu().tolist()
        self.valid_points_per_sample.extend(int(item) for item in per_sample_valid)
        self.empty_valid_samples += sum(1 for item in per_sample_valid if int(item) == 0)

        if valid == 0:
            return

        valid_labels = labels[metric_mask]
        valid_predictions = predictions[metric_mask]
        positive_label = int(self.positive_label)
        background_label = 0

        label_positive_mask = valid_labels == positive_label
        label_background_mask = valid_labels == background_label
        pred_positive_mask = valid_predictions == positive_label
        pred_background_mask = valid_predictions == background_label

        self.label_positive += int(label_positive_mask.sum().item())
        self.label_background += int(label_background_mask.sum().item())
        self.pred_positive += int(pred_positive_mask.sum().item())
        self.pred_background += int(pred_background_mask.sum().item())
        self.tp += int((pred_positive_mask & label_positive_mask).sum().item())
        self.fp += int((pred_positive_mask & label_background_mask).sum().item())
        self.tn += int((pred_background_mask & label_background_mask).sum().item())
        self.fn += int((pred_background_mask & label_positive_mask).sum().item())

        valid_logits = logits[metric_mask]
        if valid_logits.shape[-1] >= 2:
            probabilities = torch.softmax(valid_logits.float(), dim=-1)
            prob_positive = probabilities[:, positive_label]
            self.logit_background_sum += float(valid_logits[:, background_label].float().sum().item())
            self.logit_positive_sum += float(valid_logits[:, positive_label].float().sum().item())
            self.prob_positive_sum += float(prob_positive.sum().item())
            self.logit_valid_count += int(valid_logits.shape[0])

            if label_background_mask.any():
                self.prob_positive_on_gt_background_sum += float(
                    prob_positive[label_background_mask].sum().item()
                )
                self.gt_background_count_for_prob += int(label_background_mask.sum().item())
            if label_positive_mask.any():
                self.prob_positive_on_gt_positive_sum += float(
                    prob_positive[label_positive_mask].sum().item()
                )
                self.gt_positive_count_for_prob += int(label_positive_mask.sum().item())

    def compute(self) -> dict[str, float]:
        valid_array = np.asarray(self.valid_points_per_sample, dtype=np.float64)
        points_array = np.asarray(self.num_points_per_sample, dtype=np.float64)
        if valid_array.size == 0:
            valid_array = np.asarray([0.0], dtype=np.float64)
        if points_array.size == 0:
            points_array = np.asarray([0.0], dtype=np.float64)

        return {
            "debug_total_point_count": float(self.total_points),
            "debug_valid_point_count": float(self.valid_points),
            "debug_ignore_point_count": float(self.ignore_points),
            "debug_ignore_ratio": self._ratio(self.ignore_points, self.total_points),
            "debug_unpadded_point_count": float(self.unpadded_points),
            "debug_padded_point_count": float(self.padded_points),
            "debug_padding_ratio": self._ratio(self.padded_points, self.total_points),
            "debug_num_samples": float(self.num_samples),
            "debug_empty_valid_sample_count": float(self.empty_valid_samples),
            "debug_empty_valid_sample_ratio": self._ratio(self.empty_valid_samples, self.num_samples),
            "debug_min_valid_points_per_sample": float(valid_array.min()),
            "debug_mean_valid_points_per_sample": float(valid_array.mean()),
            "debug_max_valid_points_per_sample": float(valid_array.max()),
            "debug_min_num_points_per_sample": float(points_array.min()),
            "debug_mean_num_points_per_sample": float(points_array.mean()),
            "debug_max_num_points_per_sample": float(points_array.max()),
            "debug_label_background_count": float(self.label_background),
            "debug_label_positive_count": float(self.label_positive),
            "debug_label_positive_ratio": self._ratio(self.label_positive, self.valid_points),
            "debug_pred_background_count": float(self.pred_background),
            "debug_pred_positive_count": float(self.pred_positive),
            "debug_pred_positive_ratio": self._ratio(self.pred_positive, self.valid_points),
            "debug_tp": float(self.tp),
            "debug_fp": float(self.fp),
            "debug_tn": float(self.tn),
            "debug_fn": float(self.fn),
            "debug_mean_logit_background": self._ratio(self.logit_background_sum, self.logit_valid_count),
            "debug_mean_logit_positive": self._ratio(self.logit_positive_sum, self.logit_valid_count),
            "debug_mean_logit_margin_positive_minus_background": self._ratio(
                self.logit_positive_sum - self.logit_background_sum,
                self.logit_valid_count,
            ),
            "debug_mean_prob_positive": self._ratio(self.prob_positive_sum, self.logit_valid_count),
            "debug_mean_prob_positive_on_gt_background": self._ratio(
                self.prob_positive_on_gt_background_sum,
                self.gt_background_count_for_prob,
            ),
            "debug_mean_prob_positive_on_gt_positive": self._ratio(
                self.prob_positive_on_gt_positive_sum,
                self.gt_positive_count_for_prob,
            ),
        }


def add_class_weight_debug(
    metrics: dict[str, Any],
    *,
    class_weight_info: dict[str, Any] | None,
    label_smoothing: float,
) -> None:
    if class_weight_info is None:
        return
    resolved = class_weight_info.get("resolved")
    counts = class_weight_info.get("counts")
    metrics["debug_class_weight_mode"] = class_weight_info.get("mode")
    metrics["debug_class_weight"] = resolved
    metrics["debug_class_counts"] = counts
    metrics["debug_auto_class_weight_epsilon"] = class_weight_info.get("epsilon")
    metrics["debug_auto_class_weight_normalize"] = class_weight_info.get("normalize")
    metrics["debug_label_smoothing"] = float(label_smoothing)
    if isinstance(resolved, list):
        for index, value in enumerate(resolved):
            metrics[f"debug_class_weight_{index}"] = float(value)
    if isinstance(counts, list):
        for index, value in enumerate(counts):
            metrics[f"debug_class_count_{index}"] = float(value)


def run_one_epoch(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    epoch: int,
    desc: str,
    grad_clip_norm: float | None = None,
    ignore_index: int = -1,
    class_weight_info: dict[str, Any] | None = None,
    label_smoothing: float = 0.0,
    gradient_accumulation_steps: int = 1,
    run_profile: str = RUN_PROFILE_LEGACY,
    val_aggregator: ValidationAggregator | None = None,
) -> tuple[float, dict[str, Any]]:
    if val_aggregator is not None and optimizer is not None:
        raise ValueError("the validation aggregator is for the validation pass only")
    if getattr(loss_fn, "is_composite", False):
        if run_profile != RUN_PROFILE_S5_18:
            raise ValueError("the composite loss runs only in the s5_18 profile")
        return run_one_epoch_composite(
            model=model, loader=loader, loss_fn=loss_fn, optimizer=optimizer, device=device, epoch=epoch,
            desc=desc, grad_clip_norm=grad_clip_norm, ignore_index=ignore_index,
            class_weight_info=class_weight_info, label_smoothing=label_smoothing,
            gradient_accumulation_steps=gradient_accumulation_steps, val_aggregator=val_aggregator,
        )
    strict = run_profile == RUN_PROFILE_S5_18
    is_train = optimizer is not None
    gradient_accumulation_steps = int(gradient_accumulation_steps)
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    model.train(is_train)
    metric_acc = SegmentationMetricAccumulator(device=device, ignore_index=ignore_index)
    debug_acc = TrainingDebugAccumulator(ignore_index=ignore_index)
    total_loss_sum = 0.0
    total_loss_normalizer = 0.0
    total_batches = 0
    optimizer_steps = 0
    accumulated_microbatches = 0
    accumulated_normalizer = 0.0
    # s5_18 bookkeeping only (read-only: nothing here feeds the computation).
    group_ce_sum = 0.0
    objective_values: list[float] = []
    all_ignore_windows = 0

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    iterator = tqdm(loader, desc=f"{desc} epoch {epoch}", leave=False)
    for batch_index, batch in enumerate(iterator):
        batch = move_batch_to_device(batch, device)

        with torch.set_grad_enabled(is_train):
            output = model(batch)
            loss_dict = loss_fn(output, batch)
            loss = loss_dict["loss"]
            if strict and not _finite(loss.detach().item()):
                raise TrainingStop("non_finite", "the CE loss is not finite", epoch=epoch, microbatch=batch_index)
            if is_train:
                loss_sum = loss_dict.get("loss_sum")
                loss_normalizer_tensor = loss_dict.get("loss_normalizer")
                if loss_sum is None or loss_normalizer_tensor is None:
                    loss_sum = loss
                    loss_normalizer = 1.0
                else:
                    loss_normalizer = float(loss_normalizer_tensor.detach().item())
                if loss_normalizer > 0:
                    loss_sum.backward()
                accumulated_microbatches += 1
                accumulated_normalizer += loss_normalizer
                if strict:
                    group_ce_sum += float(loss.detach().item()) * loss_normalizer

                should_step = (
                    accumulated_microbatches >= gradient_accumulation_steps
                    or batch_index + 1 == len(loader)
                )
                if should_step:
                    if accumulated_normalizer > 0:
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.div_(accumulated_normalizer)
                        if grad_clip_norm is not None and grad_clip_norm > 0:
                            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                            if strict and not _finite(float(total_norm)):
                                raise TrainingStop("non_finite", "the gradient norm is not finite",
                                                   epoch=epoch, microbatch=batch_index)
                        elif strict and not _finite(_gradient_norm(model)):
                            raise TrainingStop("non_finite", "the gradient norm is not finite",
                                               epoch=epoch, microbatch=batch_index)
                        optimizer.step()
                        optimizer_steps += 1
                        if strict:
                            objective_values.append(group_ce_sum / accumulated_normalizer)
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_microbatches = 0
                    accumulated_normalizer = 0.0
                    group_ce_sum = 0.0

        metric_acc.update(output, batch)
        debug_acc.update(output, batch)
        if val_aggregator is not None:
            val_aggregator.update(output, batch)
        loss_normalizer_tensor = loss_dict.get("loss_normalizer")
        if loss_normalizer_tensor is None:
            batch_loss_normalizer = 1.0
        else:
            batch_loss_normalizer = float(loss_normalizer_tensor.detach().item())
        if strict and batch_loss_normalizer == 0:
            all_ignore_windows += 1
        total_loss_sum += float(loss.detach().item()) * batch_loss_normalizer
        total_loss_normalizer += batch_loss_normalizer
        total_batches += 1
        iterator.set_postfix(loss=total_loss_sum / max(total_loss_normalizer, 1.0))

    metrics = metric_acc.compute()
    metrics.update(debug_acc.compute())
    add_class_weight_debug(
        metrics,
        class_weight_info=class_weight_info,
        label_smoothing=label_smoothing,
    )
    avg_loss = total_loss_sum / max(total_loss_normalizer, 1.0)
    metrics["loss"] = avg_loss
    metrics["debug_microbatch_count"] = float(total_batches)
    metrics["debug_optimizer_step_count"] = float(optimizer_steps if is_train else 0)
    metrics["debug_gradient_accumulation_steps"] = float(
        gradient_accumulation_steps if is_train else 1
    )
    loader_batch_size = int(loader.batch_size) if loader.batch_size is not None else 1
    metrics["debug_effective_batch_size_samples"] = float(
        loader_batch_size * (gradient_accumulation_steps if is_train else 1)
    )
    metrics["debug_loss_normalizer"] = float(total_loss_normalizer)
    if strict:
        metrics.update(
            _s5_18_history(
                is_train=is_train, epoch=epoch, ce_sum=total_loss_sum, ce_normalizer=total_loss_normalizer,
                objective_values=objective_values, optimizer_steps=optimizer_steps,
                all_ignore_windows=all_ignore_windows,
            )
        )
    return avg_loss, metrics


def _s5_18_history(
    *,
    is_train: bool,
    epoch: int,
    ce_sum: float,
    ce_normalizer: float,
    objective_values: list[float],
    optimizer_steps: int,
    all_ignore_windows: int,
) -> dict[str, Any]:
    """S5-18 history keys (management 5.4): undefined is None (JSON null), counts are integers."""
    if ce_normalizer <= 0:
        raise TrainingStop("empty_epoch", "the epoch's CE normalizer is 0 (every window is all-ignore)",
                           epoch=epoch, phase="train" if is_train else "val")
    if is_train and optimizer_steps == 0:
        raise TrainingStop("empty_epoch", "the training epoch made no optimizer update", epoch=epoch)
    return {
        "loss_ce": ce_sum / ce_normalizer,
        "loss_objective_mean": (sum(objective_values) / len(objective_values)) if (is_train and objective_values)
        else None,
        "optimizer_steps": int(optimizer_steps) if is_train else 0,
        "all_ignore_windows": int(all_ignore_windows),
    }


@dataclass
class GroupStats:
    """One accumulation group of the composite loss (train)."""

    n_pre: float = 0.0
    n_obs: float = 0.0
    dice_defined_pre: int = 0
    dice_defined: int = 0
    dice_sum: float = 0.0
    ce_sum: float = 0.0
    negative_only_windows: int = 0
    all_ignore_windows: int = 0
    microbatches: int = 0
    rel_diff: float | None = None
    # per microbatch, in order: (CE loss * normalizer, normalizer) -- the epoch totals are summed from these in
    # the same order as the CE-only trainer, so loss_ce is bit-identical to it.
    ce_terms: list[tuple[float, float]] = field(default_factory=list)
    outputs: list[tuple[dict[str, torch.Tensor], dict[str, Any]]] = field(default_factory=list)


def accumulate_group(
    *,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    group: list[dict[str, Any]],
    device: torch.device,
    keep_outputs: bool = False,
) -> GroupStats:
    """Forward/backward one prefetched accumulation group; no optimizer step, no gradient division.

    Each microbatch backpropagates CE_sum_w + lambda * (N_pre / |U_D|) * sum_defined L_dice,w, so that
    after dividing by N_obs the gradient is that of
        J_U = sum CE_sum_w / N_obs + lambda * (N_pre / N_obs) * mean_{U_D} L_dice,w.
    """
    dtype = next(model.parameters()).dtype
    stats = GroupStats()
    for batch in group:
        labels = batch["labels"].to(device)
        valid_mask = batch.get("valid_mask")
        valid_mask = valid_mask.to(device) if valid_mask is not None else None
        pre = loss_fn.prefetch_normalizer(labels, valid_mask, dtype=dtype)
        stats.n_pre += pre["normalizer"]
        stats.dice_defined_pre += pre["dice_defined_count"]
    coefficient = (loss_fn.dice_lambda * stats.n_pre / stats.dice_defined_pre) if stats.dice_defined_pre else 0.0

    for batch in group:
        batch = move_batch_to_device(batch, device)
        output = model(batch)
        if output["logits"].dtype != dtype:
            raise TrainingStop("normalizer_mismatch", "the logits dtype differs from the prefetch dtype")
        loss_dict = loss_fn(output, batch)
        ce = float(loss_dict["loss"].detach().item())
        if not _finite(ce):
            raise TrainingStop("non_finite", "the CE loss is not finite")
        if not bool(torch.isfinite(loss_dict["dice_loss_windows"].detach()).all()):
            raise TrainingStop("non_finite", "a Dice term is not finite")
        normalizer = float(loss_dict["loss_normalizer"].detach().item())
        defined = int(loss_dict["dice_defined_count"].item())
        if normalizer > 0:
            total = loss_dict["loss_sum"]
            if defined:
                total = total + coefficient * loss_dict["dice_sum"]
            total.backward()
        stats.n_obs += normalizer
        stats.ce_sum += ce * normalizer
        stats.ce_terms.append((ce * normalizer, normalizer))
        stats.dice_defined += defined
        stats.dice_sum += float(loss_dict["dice_sum"].detach().item())
        stats.negative_only_windows += int(loss_dict["dice_negative_only_count"].item())
        stats.all_ignore_windows += int(loss_dict["dice_all_ignore_count"].item())
        stats.microbatches += 1
        if keep_outputs:
            stats.outputs.append(({key: value.detach() for key, value in output.items() if torch.is_tensor(value)},
                                  batch))
    if stats.dice_defined != stats.dice_defined_pre:
        raise TrainingStop("normalizer_mismatch", "the Dice window count differs between prefetch and forward")
    if stats.n_obs > 0:
        stats.rel_diff = abs(stats.n_pre - stats.n_obs) / stats.n_obs
    return stats


def run_one_epoch_composite(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    epoch: int,
    desc: str,
    grad_clip_norm: float | None = None,
    ignore_index: int = -1,
    class_weight_info: dict[str, Any] | None = None,
    label_smoothing: float = 0.0,
    gradient_accumulation_steps: int = 1,
    val_aggregator: ValidationAggregator | None = None,
) -> tuple[float, dict[str, Any]]:
    is_train = optimizer is not None
    gradient_accumulation_steps = int(gradient_accumulation_steps)
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    model.train(is_train)
    metric_acc = SegmentationMetricAccumulator(device=device, ignore_index=ignore_index)
    debug_acc = TrainingDebugAccumulator(ignore_index=ignore_index)
    lam = float(loss_fn.dice_lambda)
    ce_sum = ce_normalizer = dice_sum = 0.0
    dice_defined = negative_only = all_ignore = microbatches = optimizer_steps = updates_without_dice = 0
    objective_values: list[float] = []
    rel_diff_max = 0.0
    groups_exact = groups_within_tolerance = 0

    def record(output: dict[str, torch.Tensor], batch: dict[str, Any]) -> None:
        metric_acc.update(output, batch)
        debug_acc.update(output, batch)

    iterator = tqdm(loader, desc=f"{desc} epoch {epoch}", leave=False)
    if is_train:
        optimizer.zero_grad(set_to_none=True)
        group: list[dict[str, Any]] = []
        group_index = 0
        for batch_index, batch in enumerate(iterator):
            group.append(batch)
            if len(group) < gradient_accumulation_steps and batch_index + 1 != len(loader):
                continue
            try:
                stats = accumulate_group(model=model, loss_fn=loss_fn, group=group, device=device, keep_outputs=True)
            except TrainingStop as stop:
                stop.details.setdefault("epoch", epoch)
                stop.details.setdefault("group", group_index)
                raise
            if stats.n_obs > 0:
                if stats.rel_diff is None or stats.rel_diff > NORMALIZER_REL_TOL:
                    raise TrainingStop("normalizer_mismatch", "N_pre and N_obs differ beyond the tolerance",
                                       epoch=epoch, group=group_index, rel_diff=stats.rel_diff,
                                       tolerance=NORMALIZER_REL_TOL)
                rel_diff_max = max(rel_diff_max, stats.rel_diff)
                if stats.n_pre == stats.n_obs:
                    groups_exact += 1
                else:
                    groups_within_tolerance += 1
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(stats.n_obs)
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm))
                else:
                    total_norm = _gradient_norm(model)
                if not _finite(total_norm):
                    raise TrainingStop("non_finite", "the gradient norm is not finite", epoch=epoch, group=group_index)
                optimizer.step()
                optimizer_steps += 1
                dice_mean = stats.dice_sum / stats.dice_defined if stats.dice_defined else 0.0
                objective_values.append(stats.ce_sum / stats.n_obs + lam * dice_mean)
                updates_without_dice += int(stats.dice_defined == 0)
            optimizer.zero_grad(set_to_none=True)
            for output, moved in stats.outputs:
                record(output, moved)
            for term, normalizer in stats.ce_terms:
                ce_sum += term
                ce_normalizer += normalizer
            dice_sum += stats.dice_sum
            dice_defined += stats.dice_defined
            negative_only += stats.negative_only_windows
            all_ignore += stats.all_ignore_windows
            microbatches += stats.microbatches
            group = []
            group_index += 1
    else:
        with torch.no_grad():
            for batch in iterator:
                batch = move_batch_to_device(batch, device)
                output = model(batch)
                loss_dict = loss_fn(output, batch)
                ce = float(loss_dict["loss"].detach().item())
                if not _finite(ce) or not bool(torch.isfinite(loss_dict["dice_loss_windows"]).all()):
                    raise TrainingStop("non_finite", "a validation loss term is not finite", epoch=epoch)
                normalizer = float(loss_dict["loss_normalizer"].item())
                ce_sum += ce * normalizer
                ce_normalizer += normalizer
                dice_sum += float(loss_dict["dice_sum"].item())
                dice_defined += int(loss_dict["dice_defined_count"].item())
                negative_only += int(loss_dict["dice_negative_only_count"].item())
                all_ignore += int(loss_dict["dice_all_ignore_count"].item())
                microbatches += 1
                record(output, batch)
                if val_aggregator is not None:
                    val_aggregator.update(output, batch)

    metrics = metric_acc.compute()
    metrics.update(debug_acc.compute())
    add_class_weight_debug(metrics, class_weight_info=class_weight_info, label_smoothing=label_smoothing)
    metrics.update(
        _s5_18_history(
            is_train=is_train, epoch=epoch, ce_sum=ce_sum, ce_normalizer=ce_normalizer,
            objective_values=objective_values, optimizer_steps=optimizer_steps, all_ignore_windows=all_ignore,
        )
    )
    loss_dice = dice_sum / dice_defined if dice_defined else None
    metrics["loss_dice"] = loss_dice
    metrics["dice_lambda"] = lam
    metrics["loss"] = metrics["loss_ce"] + (lam * loss_dice if loss_dice is not None else 0.0)
    metrics["dice_defined_windows"] = int(dice_defined)
    metrics["dice_excluded_negative_only_windows"] = int(negative_only) if loss_fn.dice_negative_only == "exclude" else 0
    metrics["negative_only_windows"] = int(negative_only)
    metrics["updates_without_dice"] = int(updates_without_dice) if is_train else 0
    if is_train:
        metrics["normalizer_rel_diff_max"] = rel_diff_max
        metrics["normalizer_groups_exact"] = int(groups_exact)
        metrics["normalizer_groups_within_tolerance"] = int(groups_within_tolerance)
    metrics["debug_microbatch_count"] = float(microbatches)
    metrics["debug_optimizer_step_count"] = float(optimizer_steps if is_train else 0)
    metrics["debug_gradient_accumulation_steps"] = float(gradient_accumulation_steps if is_train else 1)
    loader_batch_size = int(loader.batch_size) if loader.batch_size is not None else 1
    metrics["debug_effective_batch_size_samples"] = float(
        loader_batch_size * (gradient_accumulation_steps if is_train else 1)
    )
    metrics["debug_loss_normalizer"] = float(ce_normalizer)
    return float(metrics["loss"]), metrics


def build_config(
    args: argparse.Namespace,
    *,
    feature_dim: int,
    class_weight_info: dict[str, Any],
    augmentation: AugmentationConfig,
) -> dict[str, Any]:
    config = vars(args).copy()
    if not is_composite_loss(args):
        # S5-18 arm schema: a CE run carries no Dice keys at all (not even as null).
        for name in DICE_ARG_NAMES:
            config.pop(name, None)
    else:
        config["loss_history_definition"] = (
            "loss = loss_ce + dice_lambda * loss_dice (epoch level; loss_dice over Dice-defined windows, "
            "loss_ce point-weighted); loss_objective_mean = mean over updates of the optimised group objective"
        )
    config["feature_names"] = parse_feature_list(args.features)
    config["feature_dim"] = int(feature_dim)
    config["class_weight"] = class_weight_info["resolved"]
    config["class_weight_info"] = class_weight_info
    # The resolved augmentation, not the raw CLI values: --augmentation_seed may
    # be None on the command line but the run must record the concrete seed it
    # actually used, plus how that seed was obtained.
    config["augmentation_info"] = augmentation.to_config_dict()
    return make_jsonable(config)


def build_model_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs = {
        "width": args.width,
        "depth": args.depth,
        "expansion": args.expansion,
        "dropout": args.dropout,
        "use_global_context": not args.no_global_context,
    }
    if args.model.lower() == "pointnext_s":
        kwargs.update(
            {
                "pointnext_radius": args.pointnext_radius,
                "pointnext_nsample": args.pointnext_nsample,
                "pointnext_sa_layers": args.pointnext_sa_layers,
                "pointnext_sa_use_res": args.pointnext_sa_use_res,
                "pointnext_norm": args.pointnext_norm,
                "pointnext_norm_groups": args.pointnext_norm_groups,
            }
        )
    return kwargs


def validate_args(args: argparse.Namespace) -> None:
    if args.val_every <= 0:
        raise ValueError("--val_every must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient_accumulation_steps must be positive")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be non-negative")
    if args.max_train_files < 0:
        raise ValueError("--max_train_files must be non-negative")
    if args.max_val_files < 0:
        raise ValueError("--max_val_files must be non-negative")
    if args.sampling_mode == "frame_window" and args.frame_window_size is None:
        raise ValueError("--frame_window_size is required when --sampling_mode frame_window")
    if args.window_mode not in {"none", "overlap"}:
        raise ValueError("--window_mode must be one of: none, overlap")
    if args.window_size_frames <= 0:
        raise ValueError("--window_size_frames must be positive")
    if args.window_stride_frames <= 0:
        raise ValueError("--window_stride_frames must be positive")
    if args.pointnext_radius <= 0:
        raise ValueError("--pointnext_radius must be positive")
    if args.pointnext_nsample <= 0:
        raise ValueError("--pointnext_nsample must be positive")
    if args.pointnext_sa_layers <= 0:
        raise ValueError("--pointnext_sa_layers must be positive")
    if args.pointnext_norm_groups <= 0:
        raise ValueError("--pointnext_norm_groups must be positive")
    if args.save_every < 0:
        raise ValueError("--save_every must be non-negative")
    if (
        args.window_mode == "none"
        and args.num_points is not None
        and args.num_points <= 0
        and args.batch_size > 1
    ):
        raise ValueError("--num_points <= 0 returns variable-size samples; use --batch_size 1")

    validate_profile_args(args)

    if is_auto_class_weight(args.class_weight):
        if args.auto_class_weight_epsilon <= 0:
            raise ValueError("--auto_class_weight_epsilon must be positive")
        return

    class_weight = parse_class_weight(args.class_weight)
    if class_weight is not None and len(class_weight) != args.num_classes:
        raise ValueError(
            f"--class_weight length must match --num_classes: {len(class_weight)} vs {args.num_classes}"
        )


def is_composite_loss(args: argparse.Namespace) -> bool:
    # A namespace without `loss` (callers that build one by hand, as the S5-15 tests do) means the CLI
    # default, cross_entropy -- the behaviour build_config had before S5-18.
    return str(getattr(args, "loss", "cross_entropy")).lower() == "ce_dice"


def validate_profile_args(args: argparse.Namespace) -> None:
    dice_given = [name for name in DICE_ARG_NAMES if getattr(args, name, None) is not None]
    if is_composite_loss(args):
        missing = [name for name in DICE_ARG_NAMES if getattr(args, name, None) is None]
        if missing:
            raise ValueError(f"--loss ce_dice requires {', '.join('--' + m for m in missing)} (no defaults)")
        if args.run_profile != RUN_PROFILE_S5_18:
            raise ValueError("--loss ce_dice is allowed only with --run_profile s5_18 (D-042)")
    elif dice_given:
        raise ValueError(f"Dice arguments are given without --loss ce_dice: {dice_given}")
    if getattr(args, "preflight_updates", 0):
        if args.preflight_updates < 0:
            raise ValueError("--preflight_updates must be non-negative")
        if args.run_profile != RUN_PROFILE_S5_18:
            raise ValueError("--preflight_updates is available only with --run_profile s5_18")
    if args.run_profile == RUN_PROFILE_S5_18:
        problems = []
        if args.train_list is None or args.val_list is None:
            problems.append("explicit --train_list and --val_list")
        if args.train_dir is not None or args.val_dir is not None or args.val_fraction > 0:
            problems.append("no directory scan or val_fraction split")
        if args.max_train_files or args.max_val_files:
            problems.append("no list truncation")
        if args.save_every != 1:
            problems.append("--save_every 1 (every epoch is kept)")
        if args.val_every != 1:
            problems.append("--val_every 1")
        if is_auto_class_weight(args.class_weight) or parse_class_weight(args.class_weight) is None:
            problems.append("an explicit fixed --class_weight")
        if args.label_policy != S5_18_LABEL_POLICY:
            # The in-training aggregation uses the batch labels, which equal the H5 labels the official
            # evaluation reads only under this no-op policy.
            problems.append(f"--label_policy {S5_18_LABEL_POLICY}")
        if problems:
            raise ValueError("--run_profile s5_18 requires: " + "; ".join(problems))


def loss_spec_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if is_composite_loss(args):
        return {"loss": "ce_dice", "dice_lambda": float(args.dice_lambda), "dice_epsilon": float(args.dice_epsilon),
                "dice_negative_only": str(args.dice_negative_only)}
    return {"loss": str(args.loss)}


def _write_training_stop(output_dir: Path, stop: TrainingStop) -> None:
    payload = {"reason": stop.reason, "message": str(stop), "details": stop.details, "created_utc": prov.utc_now()}
    prov.write_private_json(output_dir / TRAINING_STOP_NAME, payload, allow_overwrite=True)


def select_aux_best(ap_by_epoch: dict[int, float | None], *, epochs: int,
                    run_provenance: dict[str, Any]) -> dict[str, Any]:
    """Auxiliary best (management 6): max pooled validation AP after mean aggregation, ties -> earliest epoch.

    Selected only when every epoch 1..epochs has a finite AP; otherwise nothing is selected and the reason is
    recorded (no fallback to loss or another metric).
    """
    rule = "max pooled validation AP after mean aggregation; exact ties -> earliest epoch; every epoch finite"
    record: dict[str, Any] = {"rule": rule, "ap_by_epoch": {str(e): ap_by_epoch.get(e) for e in range(1, epochs + 1)}}
    missing = [e for e in range(1, epochs + 1) if ap_by_epoch.get(e) is None or not _finite(ap_by_epoch[e])]
    if missing:
        record.update({"status": "not_selected", "reason": f"AP undefined or missing for epoch(s) {missing}"})
        return record
    best_ap = max(ap_by_epoch[e] for e in range(1, epochs + 1))
    best_epoch = min(e for e in range(1, epochs + 1) if ap_by_epoch[e] == best_ap)
    entry = prov.checkpoint_entry(run_provenance, best_epoch)
    record.update({"status": "selected", "epoch": best_epoch, "ap": best_ap, "checkpoint_file": entry["file_name"],
                   "checkpoint_sha256": entry["sha256"]})
    return record


def _aggregated_summary(aggregator: ValidationAggregator, epoch: int) -> dict[str, Any]:
    try:
        return aggregator.summary()
    except AggregationError as error:
        raise TrainingStop("aggregation", str(error), epoch=epoch) from error


def _check_tp0_stop(summary: dict[str, Any], epoch: int) -> None:
    """Stop when, from epoch 3 on, every validation video with GT has no TP at the 0.5 argmax (management 6)."""
    if epoch >= TP0_STOP_FROM_EPOCH and summary["n_videos_with_gt"] > 0 \
            and summary["tp0_videos"] == summary["n_videos_with_gt"]:
        raise TrainingStop("tp0_all_videos", "every validation video with GT has TP0", epoch=epoch,
                           tp0_videos=summary["tp0_videos"], n_videos_with_gt=summary["n_videos_with_gt"])


def training_window_composition(train_dataset: Pseudo3DPointCloudDataset) -> dict[str, int]:
    """Counts of training windows by Dice relevance (report 8.2: the D0 scope, aggregate only, train_core only).

    with_gt: >= 1 valid GT-positive point (Dice is defined under D0); negative_only: valid points but no GT
    positive (Dice excluded under D0); all_ignore: no valid point. Uses the effective (label-policy) labels the
    loss sees; each H5 is loaded once.
    """
    from stage5.utils.frame_windows import point_indices_for_window

    counts = {"with_gt": 0, "negative_only": 0, "all_ignore": 0}
    by_video: dict[int, list] = {}
    for sample in train_dataset.samples:
        by_video.setdefault(int(sample["h5_index"]), []).append(sample["window"])
    for h5_index, windows in by_video.items():
        data = train_dataset._load(h5_index)
        labels = np.asarray(data["point_label"])
        valid = np.asarray(data["valid_mask"], dtype=bool) & (labels != -1)
        for window in windows:
            idx = point_indices_for_window(data["frame_order"], window)
            if not valid[idx].any():
                counts["all_ignore"] += 1
            elif (labels[idx][valid[idx]] == 1).any():
                counts["with_gt"] += 1
            else:
                counts["negative_only"] += 1
    return counts


def run_preflight(
    *,
    args: argparse.Namespace,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_dataset: Pseudo3DPointCloudDataset,
    val_dataset: Pseudo3DPointCloudDataset | None,
    device: torch.device,
    output_dir: Path,
    class_weight_info: dict[str, Any],
) -> dict[str, Any]:
    """GPU preflight (management 8): N updates on the largest training windows, no checkpoint, no history.

    Measures what the real run needs: window counts and updates per epoch, peak memory, time per update, the
    N_pre / N_obs agreement on this device (composite), and one validation forward of the largest window.
    """
    import math as _math
    import time

    from torch.utils.data import Subset

    group = int(args.gradient_accumulation_steps)
    rows = [r for r in train_dataset.get_window_summaries() if int(r["num_points"]) > 0]
    if len(rows) != len(train_dataset):
        raise RuntimeError("window summaries do not align with the training samples")
    wanted = min(len(rows), int(args.preflight_updates) * group)
    order = sorted(range(len(rows)), key=lambda i: (-int(rows[i]["num_points"]), i))[:wanted]
    subset_loader = DataLoader(Subset(train_dataset, order), batch_size=1, shuffle=False, num_workers=0,
                               collate_fn=pad_point_window_collate)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    _, metrics = run_one_epoch(
        model=model, loader=subset_loader, loss_fn=loss_fn, optimizer=optimizer, device=device, epoch=1,
        desc="preflight", grad_clip_norm=args.grad_clip_norm, ignore_index=args.ignore_index,
        class_weight_info=class_weight_info, label_smoothing=args.label_smoothing,
        gradient_accumulation_steps=group, run_profile=args.run_profile,
    )
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    train_peak = int(torch.cuda.max_memory_allocated(device)) if cuda else None
    val_peak = None
    val_points = None
    if val_dataset is not None and len(val_dataset):
        val_rows = [r for r in val_dataset.get_window_summaries() if int(r["num_points"]) > 0]
        if len(val_rows) != len(val_dataset):
            raise RuntimeError("window summaries do not align with the validation samples")
        largest = max(range(len(val_rows)), key=lambda i: (int(val_rows[i]["num_points"]), -i))
        val_points = int(val_rows[largest]["num_points"])
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        model.eval()
        with torch.no_grad():
            model(move_batch_to_device(pad_point_window_collate([val_dataset[largest]]), device))
        val_peak = int(torch.cuda.max_memory_allocated(device)) if cuda else None
    steps = int(metrics.get("optimizer_steps", 0))
    report = {
        "train_windows": len(train_dataset),
        "val_windows": len(val_dataset) if val_dataset is not None else 0,
        "gradient_accumulation_steps": group,
        "updates_per_epoch": _math.ceil(len(train_dataset) / group),
        "preflight_windows": wanted,
        "preflight_updates_done": steps,
        "largest_train_window_points": int(rows[order[0]]["num_points"]) if order else None,
        "largest_val_window_points": val_points,
        "device": str(device),
        "peak_memory_bytes_train": train_peak,
        "peak_memory_bytes_val_forward": val_peak,
        "seconds_per_update": (elapsed / steps) if steps else None,
        "loss": args.loss,
        "normalizer_rel_diff_max": metrics.get("normalizer_rel_diff_max"),
        "normalizer_groups_exact": metrics.get("normalizer_groups_exact"),
        "normalizer_groups_within_tolerance": metrics.get("normalizer_groups_within_tolerance"),
        "checkpoints_written": False,
        "train_window_composition": training_window_composition(train_dataset),
    }
    composition = report["train_window_composition"]
    report["train_negative_only_window_rate"] = (composition["negative_only"] / len(train_dataset)
                                                 if len(train_dataset) else None)
    prov.write_private_json(output_dir / PREFLIGHT_REPORT_NAME, report)
    print("preflight: " + ", ".join(f"{k}={v}" for k, v in report.items()))
    return report


def run_training(args: argparse.Namespace) -> None:
    """CLI entry: an S5-18 stop leaves a private record of its reason and position before propagating."""
    try:
        train(args)
    except TrainingStop as stop:
        _write_training_stop(Path(args.output_dir), stop)
        raise


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl_path = output_dir / "metrics.jsonl"
    metrics_jsonl_path.write_text("", encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")

    train_paths, val_paths = resolve_train_val_paths(args)

    # S5-16 Step 0: the seal contract decides before anything is opened. This
    # sits after path resolution and before the datasets and the class-weight
    # count, both of which read the H5 files. A directory scan is refused
    # outright rather than checked, because a glob has no ordered contract to
    # check against and would pick up whatever is in the directory.
    contract = resolve_active_contract(
        manifest_key=args.split_manifest,
        pins_path=args.split_contract_pins,
        coverage_path=args.artifact_coverage,
    )
    contract.assert_new_training_allowed()
    if args.train_dir is not None or args.val_dir is not None:
        contract.assert_directory_mode_allowed()
    contract.assert_paths_allowed(train_paths, purpose="training inputs")
    contract.assert_paths_allowed(val_paths, purpose="validation inputs")
    s5_18 = args.run_profile == RUN_PROFILE_S5_18
    if s5_18:
        # Role allow-lists by full identity SHA-256, still before any H5 is opened.
        roles.assert_training_roles(contract, train_paths=train_paths, val_paths=val_paths)

    write_resolved_path_list(output_dir / "train_files.txt", train_paths)
    if val_paths:
        write_resolved_path_list(output_dir / "val_files.txt", val_paths)

    train_dataset = make_dataset(
        train_paths,
        args=args,
        seed=args.seed,
        cache_data=args.cache_data,
        augmentation_mode=args.augmentation,
    )
    val_dataset = None
    if val_paths:
        # augmentation_mode is deliberately not forwarded: validation and
        # train-sanity evaluation are always unaugmented (S5-15 P2 contract).
        val_dataset = make_dataset(
            val_paths,
            args=args,
            seed=args.seed + 100000,
            cache_data=args.cache_data,
        )

    train_loader = make_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        window_mode=args.window_mode,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = make_loader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            window_mode=args.window_mode,
        )

    class_weight, class_weight_info = resolve_class_weight(args, train_paths)

    train_label_policy_diagnostics = compute_label_policy_diagnostics(train_paths, policy=args.label_policy)
    val_label_policy_diagnostics = (
        compute_label_policy_diagnostics(val_paths, policy=args.label_policy) if val_paths else None
    )
    write_label_policy_diagnostics_csv(
        output_dir / "label_policy_diagnostics.csv",
        split="train",
        per_file=train_label_policy_diagnostics["per_file"],
    )
    if val_label_policy_diagnostics is not None:
        with (output_dir / "label_policy_diagnostics.csv").open("a", encoding="utf-8", newline="") as f:
            if val_label_policy_diagnostics["per_file"]:
                writer = csv.DictWriter(
                    f, fieldnames=["split", *val_label_policy_diagnostics["per_file"][0].keys()]
                )
                for row in val_label_policy_diagnostics["per_file"]:
                    writer.writerow({"split": "val", **row})

    feature_dim = train_dataset.num_feature_channels
    config = build_config(
        args,
        feature_dim=feature_dim,
        class_weight_info=class_weight_info,
        augmentation=train_dataset.augmentation,
    )
    config["num_train_files"] = len(train_paths)
    config["num_val_files"] = len(val_paths)
    config["num_train_samples"] = len(train_dataset)
    config["num_val_samples"] = len(val_dataset) if val_dataset is not None else 0
    config["label_policy_diagnostics"] = {
        "train": {
            "policy": train_label_policy_diagnostics["policy"],
            "num_files": train_label_policy_diagnostics["num_files"],
            "totals": train_label_policy_diagnostics["totals"],
        },
        "val": (
            {
                "policy": val_label_policy_diagnostics["policy"],
                "num_files": val_label_policy_diagnostics["num_files"],
                "totals": val_label_policy_diagnostics["totals"],
            }
            if val_label_policy_diagnostics is not None
            else None
        ),
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    run_provenance: dict[str, Any] | None = None
    run_provenance_path = output_dir / prov.RUN_PROVENANCE_NAME
    if s5_18:
        run_provenance = prov.build_run_provenance(
            split_manifest=contract.manifest.name if args.split_manifest is None else args.split_manifest,
            manifest_sha256=contract.manifest.sha256,
            train_identity_sha256=roles.manifest_identity(contract, "train_core"),
            val_identity_sha256=roles.manifest_identity(contract, "validation"),
            init_checkpoint_sha256=file_sha256(args.checkpoint) if args.checkpoint else None,
            # The hash is of the config exactly as written to config.json (after a JSON round trip).
            config=json.loads((output_dir / "config.json").read_text(encoding="utf-8")),
            loss_spec=loss_spec_from_args(args),
            git=prov.git_state(REPO_ROOT),
        )
        prov.write_private_json(run_provenance_path, run_provenance)

    if args.window_mode == "overlap":
        write_window_summary(output_dir / "train_window_summary.csv", split="train", dataset=train_dataset)
        if val_dataset is not None:
            write_window_summary(output_dir / "val_window_summary.csv", split="val", dataset=val_dataset)

    model = build_stage5_model(
        args.model,
        num_classes=args.num_classes,
        feature_dim=feature_dim,
        checkpoint=args.checkpoint,
        strict_checkpoint=args.strict_checkpoint,
        **build_model_kwargs(args),
    ).to(device)

    loss_kwargs: dict[str, Any] = {}
    if is_composite_loss(args):
        loss_kwargs = {name: getattr(args, name) for name in DICE_ARG_NAMES}
    loss_fn = build_loss(
        args.loss,
        ignore_index=args.ignore_index,
        class_weight=class_weight,
        label_smoothing=args.label_smoothing,
        **loss_kwargs,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if getattr(args, "preflight_updates", 0):
        run_preflight(args=args, model=model, loss_fn=loss_fn, optimizer=optimizer, train_dataset=train_dataset,
                      val_dataset=val_dataset, device=device, output_dir=output_dir,
                      class_weight_info=class_weight_info)
        return

    best_score = float("-inf")
    history: list[dict[str, Any]] = []
    ap_by_epoch: dict[int, float | None] = {}

    print(f"Training Stage5 model on {device}")
    print(f"train files: {len(train_paths)}")
    print(f"train samples: {len(train_dataset)}")
    if val_dataset is not None:
        print(f"val files: {len(val_paths)}")
        print(f"val samples: {len(val_dataset)}")
    print(f"feature_dim: {feature_dim}")
    print(f"label_policy: {args.label_policy}")
    augmentation_info = train_dataset.augmentation
    print(
        f"augmentation (train only): {augmentation_info.mode}"
        + (
            f" +-{augmentation_info.max_abs_degrees} deg, base_seed={augmentation_info.base_seed} "
            f"({augmentation_info.seed_source})"
            if augmentation_info.enabled
            else ""
        )
    )
    train_converted = train_label_policy_diagnostics["totals"].get("converted_point_count", 0)
    print(f"label_policy train converted points (-1 -> 0): {train_converted}")
    if val_label_policy_diagnostics is not None:
        val_converted = val_label_policy_diagnostics["totals"].get("converted_point_count", 0)
        print(f"label_policy val converted points (-1 -> 0): {val_converted}")
    print(f"physical batch size: {args.batch_size}")
    print(f"gradient accumulation steps: {args.gradient_accumulation_steps}")
    print(
        "effective batch size (samples): "
        f"{args.batch_size * args.gradient_accumulation_steps}"
    )
    if class_weight is not None:
        print(f"class weight: {class_weight}")
        if class_weight_info["mode"] == "auto":
            print(f"class counts: {class_weight_info['counts']}")
    if args.window_mode == "overlap":
        print(
            "frame windows: "
            f"size={args.window_size_frames} stride={args.window_stride_frames} "
            f"include_tail={args.include_tail_window}"
        )

    for epoch in range(1, args.epochs + 1):
        # Publish the epoch before the loader spawns/reuses workers for it, so
        # augmentation angles advance even with persistent workers. The
        # validation dataset is never augmented and needs no epoch.
        train_dataset.set_epoch(epoch)
        train_loss, train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            desc="train",
            grad_clip_norm=args.grad_clip_norm,
            ignore_index=args.ignore_index,
            class_weight_info=class_weight_info,
            label_smoothing=args.label_smoothing,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            run_profile=args.run_profile,
        )

        val_metrics = None
        score = train_metrics.get(args.best_metric, -train_loss)
        aggregated = None
        if val_loader is not None and epoch % args.val_every == 0:
            aggregator = ValidationAggregator() if s5_18 else None
            with torch.no_grad():
                _, val_metrics = run_one_epoch(
                    model=model,
                    loader=val_loader,
                    loss_fn=loss_fn,
                    optimizer=None,
                    device=device,
                    epoch=epoch,
                    desc="val",
                    ignore_index=args.ignore_index,
                    class_weight_info=class_weight_info,
                    label_smoothing=args.label_smoothing,
                    run_profile=args.run_profile,
                    val_aggregator=aggregator,
                )
            score = val_metrics.get(args.best_metric, -val_metrics["loss"])
            if aggregator is not None:
                # T plan (management 6): the official evaluation's mean aggregation, computed in training.
                aggregated = _aggregated_summary(aggregator, epoch)
                val_metrics["aggregated"] = aggregated
                ap_by_epoch[epoch] = aggregated["ap"]

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)
        with metrics_jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        save_checkpoint(
            output_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=config,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            best_score=max(best_score, score),
        )
        # S5-18: no best.pt -- the auxiliary best is chosen afterwards by validation AP (management 6).
        if not s5_18 and score >= best_score:
            best_score = score
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=config,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                best_score=best_score,
            )
        if args.save_every > 0 and epoch % args.save_every == 0:
            epoch_checkpoint = output_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            save_checkpoint(
                epoch_checkpoint,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=config,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                best_score=best_score,
            )
            if run_provenance is not None:
                # The producer records each checkpoint's SHA-256 as it writes it (management 4.1).
                prov.record_checkpoint(run_provenance, epoch_checkpoint, epoch=epoch)
                prov.write_private_json(run_provenance_path, run_provenance, allow_overwrite=True)
        if aggregated is not None:
            # After the epoch is recorded and its checkpoint kept, so the stopped state can be examined.
            _check_tp0_stop(aggregated, epoch)

        train_summary = (
            f"loss={train_metrics['loss']:.4f} "
            f"f1={train_metrics['f1']:.4f} "
            f"iou={train_metrics['iou_femur']:.4f} "
            f"fp={int(train_metrics['false_positive_count'])} "
            f"fn={int(train_metrics['false_negative_count'])}"
        )
        if val_metrics is None:
            print(f"epoch {epoch:03d}: train {train_summary}")
        else:
            val_summary = (
                f"loss={val_metrics['loss']:.4f} "
                f"f1={val_metrics['f1']:.4f} "
                f"iou={val_metrics['iou_femur']:.4f} "
                f"fp={int(val_metrics['false_positive_count'])} "
                f"fn={int(val_metrics['false_negative_count'])}"
            )
            print(f"epoch {epoch:03d}: train {train_summary} | val {val_summary}")

    with (output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    if run_provenance is not None:
        # Only a run that completed every epoch reaches here; a stopped run selects nothing (management 6).
        aux_best = select_aux_best(ap_by_epoch, epochs=args.epochs, run_provenance=run_provenance)
        prov.write_private_json(output_dir / AUX_BEST_NAME, aux_best)
        run_provenance["aux_best"] = {k: aux_best.get(k) for k in ("status", "epoch", "ap", "checkpoint_sha256")}
        prov.write_private_json(run_provenance_path, run_provenance, allow_overwrite=True)
        print(f"auxiliary best: {aux_best['status']}" + (f", epoch {aux_best['epoch']}" if aux_best.get("epoch") else ""))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 5 pseudo-3D femur point-cloud segmentor")

    parser.add_argument(
        "--split_manifest",
        default=None,
        help="Name of an APPROVED pin in stage5/config/split_contract_pins.json (not a path). "
        "Falls back to $STAGE5_SPLIT_MANIFEST; absent or unapproved stops the run.",
    )
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument(
        "--artifact_coverage",
        default=None,
        help="Coverage JSON tying artifacts without a video ID in their name to their videos",
    )
    parser.add_argument("--train_list", default=None, help="Text file containing annotated H5 paths")
    parser.add_argument("--train_dir", default=None, help="Directory containing annotated H5 files")
    parser.add_argument("--val_list", default=None, help="Optional text file containing validation H5 paths")
    parser.add_argument("--val_dir", default=None, help="Optional directory containing validation H5 files")
    parser.add_argument("--h5_pattern", default="*_annotated_grid.h5", help="Pattern used with --train_dir/--val_dir")
    parser.add_argument("--val_fraction", type=float, default=0.0, help="Validation split fraction when no val source is provided")
    parser.add_argument("--max_train_files", type=int, default=0, help="Limit train files after sorting/list loading; 0 means all")
    parser.add_argument("--max_val_files", type=int, default=0, help="Limit val files after sorting/list loading; 0 means all")
    parser.add_argument("--output_dir", required=True, help="Directory for config, logs, and checkpoints")

    parser.add_argument("--model", default="mlp_baseline")
    parser.add_argument("--checkpoint", default=None, help="Optional Stage5 checkpoint to initialize from")
    parser.add_argument("--strict_checkpoint", action="store_true")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--expansion", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no_global_context", action="store_true")
    parser.add_argument("--pointnext_radius", type=float, default=0.1)
    parser.add_argument("--pointnext_nsample", type=int, default=16)
    parser.add_argument("--pointnext_sa_layers", type=int, default=2)
    parser.add_argument(
        "--no_pointnext_sa_use_res",
        dest="pointnext_sa_use_res",
        action="store_false",
        help="Disable residual set-abstraction blocks in the PointNeXt-S wrapper",
    )
    parser.set_defaults(pointnext_sa_use_res=True)
    parser.add_argument(
        "--pointnext_norm",
        choices=sorted(SUPPORTED_POINTNEXT_NORMS),
        default="batchnorm",
        help="Normalization used throughout the PointNeXt-S encoder/decoder/head (S5-11)",
    )
    parser.add_argument("--pointnext_norm_groups", type=int, default=8)

    parser.add_argument("--features", default="intensity,confidence")
    parser.add_argument("--num_points", type=int, default=8192)
    parser.add_argument("--sampling_mode", default="video", choices=["video", "frame_window"])
    parser.add_argument("--frame_window_size", type=int, default=None)
    parser.add_argument("--exclude_ignore_in_sampling", action="store_true")
    parser.add_argument("--positive_oversample_ratio", type=float, default=0.0)
    parser.add_argument(
        "--label_policy",
        choices=sorted(SUPPORTED_LABEL_POLICIES),
        default=DEFAULT_LABEL_POLICY,
        help=(
            "Effective training label for BBox non-contour points (S5-12). "
            "'bbox_noncontour_ignore' is the historical default (no-op). "
            "'bbox_noncontour_background' converts audited BBox non-contour "
            "ignore points to background."
        ),
    )
    parser.add_argument(
        "--augmentation",
        choices=sorted(SUPPORTED_AUGMENTATION_MODES),
        default=MODE_NONE,
        help=(
            "Training-only input augmentation (S5-15). 'none' is the default and the production "
            "setting. 'random_z_rotation' rotates each training video about its centroid by one "
            "angle per epoch; validation, train-sanity evaluation and inference are never augmented."
        ),
    )
    parser.add_argument(
        "--augmentation_rotation_degrees",
        type=float,
        default=DEFAULT_MAX_ABS_DEGREES,
        help="Half-width of the uniform Z-rotation range in degrees (S5-15 uses 15.0)",
    )
    parser.add_argument(
        "--augmentation_seed",
        type=int,
        default=None,
        help="Base seed for augmentation angles. Unset derives it as --seed + 500000, kept "
        "separate from the shuffling and model-init streams.",
    )
    parser.add_argument("--window_mode", default="none", choices=["none", "overlap"])
    parser.add_argument("--window_size_frames", type=int, default=12)
    parser.add_argument("--window_stride_frames", type=int, default=6)
    parser.add_argument(
        "--no_include_tail_window",
        dest="include_tail_window",
        action="store_false",
        help="Disable the final shorter frame-order window in --window_mode overlap",
    )
    parser.set_defaults(include_tail_window=True)
    parser.add_argument("--no_normalize_points", action="store_true")
    parser.add_argument("--cache_data", action="store_true")

    parser.add_argument("--loss", default="cross_entropy", choices=["cross_entropy", "ce", "ce_dice"])
    parser.add_argument(
        "--run_profile",
        choices=(RUN_PROFILE_LEGACY, RUN_PROFILE_S5_18),
        default=RUN_PROFILE_LEGACY,
        help="'s5_18' adds role allow-lists, run_provenance.json, stop conditions and S5-18 history keys, and "
        "omits best.pt (S5-18 management 3.2/4.1/5/6). 'ce_dice' requires it.",
    )
    parser.add_argument(
        "--preflight_updates",
        type=int,
        default=0,
        help="s5_18 only: GPU preflight -- run this many optimizer updates on the largest training windows, "
        "write a private report, save no checkpoint (management 8). 0 = a normal run.",
    )
    parser.add_argument("--dice_lambda", type=float, default=None, help="ce_dice only; no default")
    parser.add_argument("--dice_epsilon", type=float, default=None, help="ce_dice only; no default")
    parser.add_argument("--dice_negative_only", choices=DICE_NEGATIVE_ONLY_MODES, default=None,
                        help="ce_dice only: 'exclude' (D0, S5-18) or 'smooth' (D1, synthetic comparison); no default")
    parser.add_argument("--ignore_index", type=int, default=-1)
    parser.add_argument(
        "--class_weight",
        default=None,
        help="Comma-separated class weights, e.g. '1.0,4.0', or 'auto' for PointNeXt-style frequency weights",
    )
    parser.add_argument("--auto_class_weight_epsilon", type=float, default=0.02)
    parser.add_argument(
        "--no_normalize_auto_class_weight",
        dest="normalize_auto_class_weight",
        action="store_false",
        help="Disable PointNeXt-style normalization of auto class weights to mean 1",
    )
    parser.set_defaults(normalize_auto_class_weight=True)
    parser.add_argument("--label_smoothing", type=float, default=0.0)

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Accumulate point-weighted microbatch gradients before each optimizer step",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_every", type=int, default=1)
    parser.add_argument("--best_metric", default="iou_femur")
    parser.add_argument("--save_every", type=int, default=0, help="Save checkpoint_epoch_XXXX.pt every N epochs; 0 disables periodic checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
