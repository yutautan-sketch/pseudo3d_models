from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from stage5.evaluation import provenance as prov
from stage5.evaluation import roles
from stage5.utils.split_identity import file_sha256

from .errors import S519Error
from .evaluation import SplitPrediction, VideoPrediction

# ----------------------------------------------------------------------------
# S5-19 S19-4c: evaluation directories written by the trainer (Q1, report
# sections 9.2, 11.1, 11.2). One directory per retained label: a fixed epoch
# (5 / 10 / 20; validation + train_sanity) or a provisional best that is not a
# fixed epoch (validation only). Layout and NPZ keys follow evaluate_stage5
# (summary.json, h5_metrics.csv, window_metrics.csv,
# predictions/<split>/<video>.npz with point_indices = arange(N), prob_femur,
# pred_label, vote_count), so the geometry tools can read them.
#
# Hash references point one way only (report 11.2): artifacts -> checkpoint
# (already written) -> coverage -> evaluation_provenance.json. The provenance
# names the Step 0 split manifest as `split_manifest_sha256` and never the
# epoch-complete manifest, which is written later and lists these files.
# Video identities and paths stay in these private files.
# ----------------------------------------------------------------------------

EVALUATION_SCHEMA = "stage5_s5_19_evaluation_provenance_v1"
# Who wrote the directory and how (report 31.1-R6): predictions kept by the trainer during validation, or a
# separately approved re-inference from a recorded checkpoint.
GENERATIONS: dict[str, str] = {"training_retained": "train_stage5_s5_19",
                               "approved_reinference": "infer_stage5_s5_19"}
VIDEO_PREDICTED = "predicted"
VIDEO_EMPTY = "empty_no_window"  # visited, M = 0: no point, so no NPZ (not a missing prediction)
COLLECTION_VALIDATION = "validation"
COLLECTION_WITH_SANITY = "validation+train_sanity"
NPZ_KEYS = ("point_indices", "prob_femur", "pred_label", "vote_count")
H5_COLUMNS = ("checkpoint", "split", "video_name", "h5_path", "video_status", "num_windows", "total_point_count",
              "valid_point_count", "valid_positive_count", "true_positive_count", "false_positive_count",
              "true_negative_count", "false_negative_count", "ignore_point_count", "ignore_predicted_positive_count")
WINDOW_COLUMNS = ("checkpoint", "split", "video_name", "h5_path", "window_id", "window_start", "window_end",
                  "num_points", "true_positive_count", "false_positive_count", "true_negative_count",
                  "false_negative_count")


@dataclass(frozen=True)
class RunIdentity:
    logical_run_id: str
    attempt_id: str
    preset: str
    run_seed: int
    active_sha256: str
    training_contract_sha256: str
    split_manifest: str
    split_manifest_sha256: str
    train_core_identity_sha256: str
    validation_identity_sha256: str


@dataclass(frozen=True)
class SplitInput:
    """One split's predictions with the Dataset's h5_paths (prediction.h5_index indexes them)."""

    split: str                 # "validation" or "train_sanity"
    prediction: SplitPrediction
    h5_paths: Sequence[Path]


def video_name_of(path: Path) -> str:
    """evaluate_stage5.path_video_name: the H5 root attribute `video_name`, else the timestamp in the name."""
    import h5py

    with h5py.File(path, "r") as handle:
        value = handle.attrs.get("video_name", "")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    value = str(value).strip()
    if value:
        return value
    match = re.search(r"\d{8}_\d{6}_\d+", Path(path).name)
    return match.group(0) if match else Path(path).stem


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in columns})


def _empty_row(label: str, split: str, name: str, path: Path) -> dict[str, Any]:
    return {"checkpoint": label, "split": split, "video_name": name, "h5_path": str(path),
            "video_status": VIDEO_EMPTY, **{key: 0 for key in H5_COLUMNS[5:]}}


def _h5_row(label: str, split: str, name: str, path: Path, prediction: VideoPrediction) -> dict[str, Any]:
    s = prediction.supervised
    gt = prediction.labels == 1
    pred = prediction.pred_label == 1
    return {
        "checkpoint": label, "split": split, "video_name": name, "h5_path": str(path),
        "video_status": VIDEO_PREDICTED, "num_windows": prediction.num_windows,
        "total_point_count": int(prediction.labels.size),
        "valid_point_count": int(s.sum()),
        "valid_positive_count": int(np.sum(s & gt)),
        "true_positive_count": int(np.sum(s & gt & pred)),
        "false_positive_count": int(np.sum(s & ~gt & pred)),
        "true_negative_count": int(np.sum(s & ~gt & ~pred)),
        "false_negative_count": int(np.sum(s & gt & ~pred)),
        "ignore_point_count": int(np.sum(~s)),
        "ignore_predicted_positive_count": int(np.sum(~s & pred)),
    }


def write_evaluation_directory(
    directory: Path,
    *,
    label: str,
    epoch: int,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    run: RunIdentity,
    splits: Sequence[SplitInput],
    sanity_list_sha256: str | None,
    window: dict[str, Any],
    git: dict[str, Any],
    generation: str,
) -> dict[str, Any]:
    """Write one evaluation directory (new only) and return its provenance record."""
    if generation not in GENERATIONS:
        raise S519Error("record_invalid", f"generation must be one of {sorted(GENERATIONS)}")
    producer = GENERATIONS[generation]
    directory = Path(directory)
    if directory.exists():
        raise S519Error("record_exists", f"{directory.name} already exists; evaluation records are never rewritten")
    names = [s.split for s in splits]
    if names not in (["validation"], ["train_sanity", "validation"]):
        raise S519Error("record_invalid", f"an evaluation holds validation, optionally with train_sanity: {names}")
    collection = COLLECTION_VALIDATION if names == ["validation"] else COLLECTION_WITH_SANITY
    if collection == COLLECTION_WITH_SANITY and not sanity_list_sha256:
        raise S519Error("record_invalid", "train_sanity predictions need the Step 0 sanity-list hash")
    if Path(checkpoint_path).is_file() and file_sha256(checkpoint_path) != checkpoint_sha256:
        raise S519Error("record_invalid", "the checkpoint changed after it was hashed")
    directory.mkdir(parents=True)

    h5_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    predictions_sha256: dict[str, str] = {}
    files: dict[str, list[str]] = {}
    identities: dict[str, list[str]] = {}
    video_counts: dict[str, dict[str, Any]] = {}
    for split in splits:
        paths = [Path(p) for p in split.h5_paths]
        identities[split.split] = roles.list_identities(paths, label=split.split)
        files[split.split] = [str(p) for p in paths]
        predicted = [v.h5_index for v in split.prediction.videos]
        empty = list(split.prediction.empty_h5_indices)
        # Every listed video is visited exactly once: predicted, or empty (M = 0). A video in neither is missing.
        if set(predicted) & set(empty) or sorted(predicted + empty) != list(range(len(paths))) \
                or split.prediction.empty_videos != len(empty):
            raise S519Error("record_invalid",
                            f"{split.split}: predicted + empty videos do not cover the list exactly once")
        video_counts[split.split] = {"listed": len(paths), "predicted": len(predicted), "empty": len(empty),
                                     "empty_video_names": sorted(video_name_of(paths[i]) for i in empty)}
        for index in empty:
            h5_rows.append(_empty_row(label, split.split, video_name_of(paths[index]), paths[index]))
        for video in split.prediction.videos:
            path = paths[video.h5_index]
            name = video_name_of(path)
            out = directory / "predictions" / split.split / f"{safe_name(name)}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                raise S519Error("record_invalid", f"two videos map to the prediction name {out.name}")
            np.savez_compressed(
                out,
                point_indices=np.arange(video.pred_label.size, dtype=np.int64),
                prob_femur=video.prob_femur.astype(np.float32),
                pred_label=video.pred_label.astype(np.uint8),
                vote_count=video.vote_count.astype(np.int32),
            )
            predictions_sha256[str(out.relative_to(directory))] = file_sha256(out)
            h5_rows.append(_h5_row(label, split.split, name, path, video))
            for row in video.window_rows:
                window_rows.append({"checkpoint": label, "split": split.split, "video_name": name,
                                    "h5_path": str(path), **row})
    _write_csv(directory / "h5_metrics.csv", H5_COLUMNS, h5_rows)
    _write_csv(directory / "window_metrics.csv", WINDOW_COLUMNS, window_rows)
    summary = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_epoch": int(epoch),
        "features": ["intensity", "confidence"],
        "normalize_points": True,
        "ignore_index": -1,
        "aggregation": prov.AGGREGATION_NOTE,
        "window_size_frames": window["size_frames"],
        "window_stride_frames": window["stride_frames"],
        "include_tail_window": window["include_tail"],
        "selected_train_files": files.get("train_sanity", []),
        "validation_files": files["validation"],
        "s519": {"label": label, "collection": collection, "preset": run.preset, "run_seed": run.run_seed,
                 "generation": generation, "videos": video_counts},
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
                                            + "\n", encoding="utf-8")

    coverage_path = directory / prov.EVALUATION_COVERAGE_NAME
    all_ids = [*identities.get("train_sanity", []), *identities["validation"]]
    artifacts = prov.write_generation_coverage(
        coverage_path, [directory / name for name in prov.EVALUATION_ARTIFACTS], all_ids,
        producer=producer, git=git)
    record = {
        "schema": EVALUATION_SCHEMA,
        "created_utc": prov.utc_now(),
        "producer": producer,
        "generation": generation,
        "label": label,
        # predicted vs empty (M = 0) per split; the empty videos are in the coverage like every visited video
        "videos": video_counts,
        "collection": collection,
        "checkpoint": {"epoch": int(epoch), "sha256": checkpoint_sha256, "file_name": Path(checkpoint_path).name},
        "run": {"logical_run_id": run.logical_run_id, "attempt_id": run.attempt_id, "preset": run.preset,
                "run_seed": run.run_seed, "active_sha256": run.active_sha256,
                "training_contract_sha256": run.training_contract_sha256},
        "split_manifest": run.split_manifest,
        "split_manifest_sha256": run.split_manifest_sha256,  # the Step 0 split manifest, never the epoch manifest
        "roles": {
            "train_core": {"identity_sha256": run.train_core_identity_sha256},
            "validation": {"identity_sha256": run.validation_identity_sha256, "n_videos": len(identities["validation"])},
            "train_sanity": (
                {"list_file_sha256": sanity_list_sha256,
                 "identity_set_fingerprint": prov.identity_set_fingerprint(identities["train_sanity"]),
                 "n_videos": len(identities["train_sanity"])}
                if "train_sanity" in identities else None),
        },
        "window": {"size": window["size_frames"], "stride": window["stride_frames"],
                   "include_tail": window["include_tail"]},
        "aggregation": prov.AGGREGATION_NOTE,
        "artifacts_sha256": artifacts,
        "predictions_sha256": predictions_sha256,
        "coverage_sha256": file_sha256(coverage_path),
        "git": git,
    }
    prov.write_private_json(directory / prov.EVALUATION_PROVENANCE_NAME, record)
    return record
