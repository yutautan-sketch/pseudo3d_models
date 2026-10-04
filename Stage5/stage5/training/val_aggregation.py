from __future__ import annotations

from typing import Any

import numpy as np
import torch

from stage5.evaluation import threshold_free as tf

# ----------------------------------------------------------------------------
# S5-18 S18-3: validation mean aggregation during training ("T plan",
# management document 6).
#
# Every validation window's softmax probabilities are added back to the video's
# original points (meta.h5_index + point_indices) exactly as
# evaluate_stage5.predict_h5 does it: float32 window probabilities, summed and
# averaged in float64, stored as float32, then a 2-class argmax with ties going
# to background (np.argmax takes the first maximum). The validation loader is
# not shuffled, so windows arrive in the same order as predict_h5 visits them.
#
# Metrics on the aggregated result: pooled AP / AUROC / recall at FPR 1/5/10 %
# over the valid points of all videos, and per video the TP count at the 0.5
# argmax (TP0 = a video with >= 1 valid GT positive and no TP). A point that
# received no window is a coverage error and stops, as in predict_h5.
#
# The labels are the batch's effective labels. Under the S5-18 label policy
# (bbox_noncontour_ignore, a strict no-op) they equal the H5 labels the official
# evaluation reads; the trainer requires that policy before using this class.
# ----------------------------------------------------------------------------


class AggregationError(RuntimeError):
    """Inconsistent or incomplete aggregation input (never silently repaired)."""


class ValidationAggregator:
    def __init__(self) -> None:
        self._sum: dict[int, np.ndarray] = {}
        self._votes: dict[int, np.ndarray] = {}
        self._labels: dict[int, np.ndarray] = {}
        self._valid: dict[int, np.ndarray] = {}
        self.windows = 0

    def _video(self, h5_index: int, n_points: int, num_classes: int) -> None:
        if h5_index not in self._sum:
            self._sum[h5_index] = np.zeros((n_points, num_classes), dtype=np.float64)
            self._votes[h5_index] = np.zeros((n_points,), dtype=np.int32)
            self._labels[h5_index] = np.full((n_points,), np.iinfo(np.int64).min, dtype=np.int64)
            self._valid[h5_index] = np.zeros((n_points,), dtype=bool)
        elif self._sum[h5_index].shape != (n_points, num_classes):
            raise AggregationError("a video's point count changed between windows")

    @torch.no_grad()
    def update(self, output: dict[str, torch.Tensor], batch: dict[str, Any]) -> None:
        logits = output["logits"]
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
        num_points = batch["num_points"].cpu().numpy()
        indices = batch["point_indices"].cpu().numpy()
        labels = batch["labels"].cpu().numpy()
        valid_mask = batch["valid_mask"].cpu().numpy().astype(bool)
        for b, meta in enumerate(batch["meta"]):
            n = int(num_points[b])
            h5_index = int(meta["h5_index"])
            self._video(h5_index, int(meta["num_source_points"]), probabilities.shape[-1])
            idx = indices[b, :n]
            if np.unique(idx).size != idx.size:
                raise AggregationError("a window repeats a point index")
            self._sum[h5_index][idx] += probabilities[b, :n].astype(np.float64)
            self._votes[h5_index][idx] += 1
            seen = self._labels[h5_index][idx]
            new = labels[b, :n].astype(np.int64)
            first = seen == np.iinfo(np.int64).min
            if np.any(~first & (seen != new)) or np.any(~first & (self._valid[h5_index][idx] != valid_mask[b, :n])):
                raise AggregationError("a point's label or valid flag differs between windows")
            self._labels[h5_index][idx] = new
            self._valid[h5_index][idx] = valid_mask[b, :n]
            self.windows += 1

    def aggregated(self) -> dict[int, dict[str, np.ndarray]]:
        """Per video: prob_femur (float32), pred_label (uint8), vote_count, labels, valid -- as predict_h5 returns."""
        out = {}
        for h5_index in sorted(self._sum):
            votes = self._votes[h5_index]
            if np.any(votes == 0):
                raise AggregationError(f"{int(np.sum(votes == 0))} points received no prediction")
            probability = (self._sum[h5_index] / votes[:, None].astype(np.float64)).astype(np.float32)
            out[h5_index] = {
                "prob_femur": probability[:, 1],
                "pred_label": np.argmax(probability, axis=1).astype(np.uint8),
                "vote_count": votes.copy(),
                "labels": self._labels[h5_index],
                "valid": self._valid[h5_index] & (self._labels[h5_index] != -1),
            }
        return out

    def summary(self) -> dict[str, Any]:
        """Pooled threshold-free metrics and per-video TP at the 0.5 argmax, with explicit undefined values."""
        videos = self.aggregated()
        pooled_y, pooled_p = [], []
        per_video = {}
        for h5_index, v in videos.items():
            valid = v["valid"]
            y = (v["labels"][valid] == 1).astype(np.int64)
            pooled_y.append(y)
            pooled_p.append(v["prob_femur"][valid].astype(np.float64))
            positives = int(y.sum())
            tp = int(np.sum(valid & (v["labels"] == 1) & (v["pred_label"] == 1)))
            per_video[h5_index] = {"gt_positive_points": positives, "tp": tp, "tp0": positives > 0 and tp == 0}
        y_all = np.concatenate(pooled_y) if pooled_y else np.zeros(0, dtype=np.int64)
        p_all = np.concatenate(pooled_p) if pooled_p else np.zeros(0, dtype=np.float64)
        if y_all.size == 0:
            raise AggregationError("no valid validation point was aggregated")
        curve = tf.curve_summary(y_all, p_all)
        with_gt = [h for h, r in per_video.items() if r["gt_positive_points"] > 0]
        return {
            "n_videos": len(videos),
            "n_windows": int(self.windows),
            "n_videos_with_gt": len(with_gt),
            "tp0_videos": int(sum(1 for h in with_gt if per_video[h]["tp0"])),
            "ap": curve["ap"]["value"],
            "ap_undefined_reason": curve["ap"].get("undefined_reason"),
            "auroc": curve["auroc"]["value"],
            "recall_at_fpr": {k: v["value"] for k, v in curve["recall_at_fpr"].items()},
            "n_points": curve["n_points"],
            "n_positive": curve["n_positive"],
            "per_video_tp": {str(h): r for h, r in per_video.items()},
        }
