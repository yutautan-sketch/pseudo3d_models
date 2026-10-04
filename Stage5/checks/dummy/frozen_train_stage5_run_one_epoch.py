from __future__ import annotations

# ----------------------------------------------------------------------------
# FROZEN reference for the S5-18 CE-only parity test (management document 5.3 / 10).
#
# A verbatim copy of run_one_epoch from train_stage5.py at commit 74a24be (before
# S5-18), renamed frozen_run_one_epoch. The helpers it calls have not changed.
# check_dummy_s5_18_trainer.py compares the current trainer against it. Do not edit.
# ----------------------------------------------------------------------------

from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from stage5.training import SegmentationMetricAccumulator
from train_stage5 import TrainingDebugAccumulator, add_class_weight_debug, move_batch_to_device


def frozen_run_one_epoch(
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
) -> tuple[float, dict[str, Any]]:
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

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    iterator = tqdm(loader, desc=f"{desc} epoch {epoch}", leave=False)
    for batch_index, batch in enumerate(iterator):
        batch = move_batch_to_device(batch, device)

        with torch.set_grad_enabled(is_train):
            output = model(batch)
            loss_dict = loss_fn(output, batch)
            loss = loss_dict["loss"]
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
                            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                        optimizer.step()
                        optimizer_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_microbatches = 0
                    accumulated_normalizer = 0.0

        metric_acc.update(output, batch)
        debug_acc.update(output, batch)
        loss_normalizer_tensor = loss_dict.get("loss_normalizer")
        if loss_normalizer_tensor is None:
            batch_loss_normalizer = 1.0
        else:
            batch_loss_normalizer = float(loss_normalizer_tensor.detach().item())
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
    return avg_loss, metrics
