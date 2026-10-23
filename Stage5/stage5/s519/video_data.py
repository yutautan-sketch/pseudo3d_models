from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .errors import S519Error
from .rng import derive_seed, make_generator

# ----------------------------------------------------------------------------
# S5-19 S19-1: video-level input over the existing Pseudo3DPointCloudDataset
# (Policy 3.5, 6.1, 7.1 I-5, 7.2.3). The Dataset is not changed.
#
# * The visiting population is every video of dataset.h5_paths, not the
#   non-empty window samples. A video without a non-empty window (M = 0) stays
#   in the order and in its visit group as an empty window list.
# * One video's windows are its samples in window_id order. Each window is
#   collated alone with the existing pad_point_window_collate, so no window is
#   padded (checked, not assumed).
# * The video order of an epoch is a permutation of the Dataset's index order
#   from a fresh CPU generator seeded with derive_seed(run_seed, "sampler",
#   [epoch]) -- sampler method "s519-sampler-v1". Nothing carries over from the
#   previous epoch's generator, and no global RNG is consumed.
# * K = 2 visits form an update group; a remainder group keeps its real size.
# ----------------------------------------------------------------------------

WINDOW_SIZE_FRAMES = 16
WINDOW_STRIDE_FRAMES = 8
INCLUDE_TAIL_WINDOW = True
SAMPLER_VERSION = "s519-sampler-v1"
VIDEOS_PER_VISIT = 1
VISITS_PER_GROUP = 2


@dataclass(frozen=True)
class VideoEntry:
    """One video of the index: its Dataset sample indices and window ids, both in window_id order."""

    h5_index: int
    sample_indices: tuple[int, ...]
    window_ids: tuple[int, ...]

    @property
    def num_windows(self) -> int:
        return len(self.sample_indices)


class VideoIndex:
    """All videos of a frame-window Dataset, each with its non-empty windows (possibly none)."""

    def __init__(self, dataset: Any) -> None:
        if getattr(dataset, "window_mode", None) != "overlap":
            raise S519Error("video_dataset_not_overlap", "the Dataset must be built with window_mode='overlap'")
        settings = (
            int(dataset.window_size_frames),
            int(dataset.window_stride_frames),
            bool(dataset.include_tail_window),
        )
        expected = (WINDOW_SIZE_FRAMES, WINDOW_STRIDE_FRAMES, INCLUDE_TAIL_WINDOW)
        if settings != expected:
            raise S519Error(
                "video_window_settings_mismatch",
                f"window size/stride/tail {settings} differ from the fixed {expected}",
            )

        num_videos = len(dataset.h5_paths)
        per_video: list[list[tuple[int, int]]] = [[] for _ in range(num_videos)]
        for sample_index, info in enumerate(dataset.samples):
            h5_index = int(info["h5_index"])
            window = info["window"]
            if window is None or not 0 <= h5_index < num_videos:
                raise S519Error("video_index_inconsistent", f"sample {sample_index} is not a window of a listed video")
            per_video[h5_index].append((int(window.window_id), sample_index))

        videos: list[VideoEntry] = []
        seen = 0
        for h5_index, rows in enumerate(per_video):
            rows.sort()
            window_ids = tuple(window_id for window_id, _ in rows)
            if len(set(window_ids)) != len(window_ids):
                raise S519Error("video_index_inconsistent", f"video {h5_index} repeats a window id")
            videos.append(VideoEntry(h5_index, tuple(index for _, index in rows), window_ids))
            seen += len(rows)
        # Every non-empty window sample appears exactly once (no window dropped or duplicated).
        if seen != len(dataset.samples):
            raise S519Error("video_index_inconsistent", "the video index does not cover every window sample once")
        if not any(video.num_windows for video in videos):
            # The Dataset already refuses this at construction; kept so the wrapper never runs on it.
            raise S519Error("video_all_empty", "no video has a non-empty window")
        self.videos: tuple[VideoEntry, ...] = tuple(videos)

    def __len__(self) -> int:
        return len(self.videos)

    @property
    def empty_videos(self) -> int:
        return sum(1 for video in self.videos if video.num_windows == 0)


def ordered_index_fingerprint(identities: Sequence[str]) -> str:
    """SHA-256 of the Dataset's video identities IN INDEX ORDER (order matters, unlike a set fingerprint).

    It names the base order the sampler permutes; only the hash is recorded, never the identities.
    """
    values = [str(value) for value in identities]
    if not values or any(not value or "\n" in value for value in values) or len(set(values)) != len(values):
        raise S519Error("sampler_invalid_state", "identities must be non-empty, unique and free of newlines")
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def order_sha256(order: Sequence[int]) -> str:
    """Hash of one epoch's video order, for the run record."""
    return hashlib.sha256(json.dumps([int(i) for i in order], separators=(",", ":")).encode("utf-8")).hexdigest()


_HEX = frozenset("0123456789abcdef")


def _require_strict_int(value: Any, *, what: str, minimum: int) -> int:
    """int (bool, float and str rejected) with a lower bound; a format error, not a contract mismatch."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise S519Error("sampler_invalid_state", f"{what} must be an int >= {minimum}, got {value!r}")
    return value


def _require_sha256_hex(value: Any, *, what: str) -> str:
    """A lowercase SHA-256 hex digest (as hashlib.hexdigest() writes it)."""
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= _HEX:
        raise S519Error("sampler_invalid_state", f"{what} must be a lowercase 64-character SHA-256 hex digest")
    return value


class VideoEpochSampler:
    """s519-sampler-v1: per-epoch permutation of range(num_videos) from a dedicated generator.

    Saved state (`state_dict`) holds only what is needed to regenerate the next order: method version, run
    seed, video count, base-order fingerprint and the next epoch. No generator state is saved or restored.
    The completed epoch and the hash of its order are produced by `epoch_record` and stored by the epoch
    checkpoint / run provenance (S19-4); on resume `verify_epoch_record` regenerates that order and must
    reproduce the hash before the next epoch is generated.
    """

    def __init__(self, *, run_seed: int, num_videos: int, index_fingerprint: str) -> None:
        if isinstance(run_seed, bool) or not isinstance(run_seed, int):
            raise S519Error("sampler_invalid_state", f"run_seed must be an int, got {run_seed!r}")
        derive_seed(run_seed, "sampler", [1])  # same seed rules as every derivation
        self.run_seed = run_seed
        self.num_videos = _require_strict_int(num_videos, what="num_videos", minimum=1)
        self.index_fingerprint = _require_sha256_hex(index_fingerprint, what="index_fingerprint")

    def order(self, epoch: int) -> list[int]:
        import torch

        _require_strict_int(epoch, what="epoch", minimum=1)
        generator = make_generator(derive_seed(self.run_seed, "sampler", [epoch]))
        return [int(i) for i in torch.randperm(self.num_videos, generator=generator).tolist()]

    def state_dict(self, *, next_epoch: int) -> dict[str, Any]:
        return {
            "version": SAMPLER_VERSION,
            "run_seed": self.run_seed,
            "num_videos": self.num_videos,
            "index_fingerprint": self.index_fingerprint,
            "next_epoch": _require_strict_int(next_epoch, what="next_epoch", minimum=1),
        }

    def epoch_record(self, epoch: int) -> dict[str, Any]:
        """Record of a completed epoch's order (stored by the S19-4 checkpoint / provenance, not here)."""
        return {"version": SAMPLER_VERSION, "epoch": epoch, "order_sha256": order_sha256(self.order(epoch))}

    def verify_epoch_record(self, record: Mapping[str, Any]) -> None:
        """Resume check: the saved record of the last completed epoch must be reproduced exactly."""
        if not isinstance(record, Mapping) or set(record) != {"version", "epoch", "order_sha256"}:
            raise S519Error("sampler_invalid_state", "the epoch record has missing or unknown fields")
        if not isinstance(record["version"], str):
            raise S519Error("sampler_invalid_state", "the epoch record version must be a string")
        epoch = _require_strict_int(record["epoch"], what="epoch", minimum=1)
        saved = _require_sha256_hex(record["order_sha256"], what="order_sha256")
        if record["version"] != SAMPLER_VERSION:
            raise S519Error("sampler_state_mismatch", f"epoch record version {record['version']!r} != {SAMPLER_VERSION!r}")
        if order_sha256(self.order(epoch)) != saved:
            raise S519Error("sampler_state_mismatch", f"the order of epoch {epoch} is not reproduced")

    @classmethod
    def from_state_dict(
        cls, state: Mapping[str, Any], *, run_seed: int, num_videos: int, index_fingerprint: str
    ) -> tuple["VideoEpochSampler", int]:
        """Rebuild for resume. Field types/formats are checked first (sampler_invalid_state), then every
        recorded value must equal the current run (sampler_state_mismatch), so e.g. a saved 42.0 never
        matches a requested 42. The next epoch's order is regenerated from its own derived seed."""
        sampler = cls(run_seed=run_seed, num_videos=num_videos, index_fingerprint=index_fingerprint)
        fields = {"version", "run_seed", "num_videos", "index_fingerprint", "next_epoch"}
        if not isinstance(state, Mapping) or set(state) != fields:
            raise S519Error("sampler_invalid_state", "the sampler state has missing or unknown fields")
        if not isinstance(state["version"], str):
            raise S519Error("sampler_invalid_state", "version must be a string")
        if isinstance(state["run_seed"], bool) or not isinstance(state["run_seed"], int):
            raise S519Error("sampler_invalid_state", f"run_seed must be an int, got {state['run_seed']!r}")
        _require_strict_int(state["num_videos"], what="num_videos", minimum=1)
        _require_sha256_hex(state["index_fingerprint"], what="index_fingerprint")
        next_epoch = _require_strict_int(state["next_epoch"], what="next_epoch", minimum=1)
        expected = {
            "version": SAMPLER_VERSION,
            "run_seed": sampler.run_seed,
            "num_videos": sampler.num_videos,
            "index_fingerprint": sampler.index_fingerprint,
        }
        mismatched = sorted(key for key, value in expected.items() if state[key] != value)
        if mismatched:
            raise S519Error("sampler_state_mismatch", f"sampler state differs in {mismatched}")
        return sampler, next_epoch


def visit_groups(order: Sequence[int], *, visits_per_group: int = VISITS_PER_GROUP) -> list[list[int]]:
    """Update groups of K visits (one video each) in order; the last group keeps its real size."""
    if isinstance(visits_per_group, bool) or not isinstance(visits_per_group, int) or visits_per_group <= 0:
        raise S519Error("visit_group_invalid", "visits_per_group must be a positive int")
    items = [int(i) for i in order]
    if len(set(items)) != len(items):
        raise S519Error("visit_group_invalid", "a video appears twice in one epoch order")
    return [items[start:start + visits_per_group] for start in range(0, len(items), visits_per_group)]


@dataclass
class WindowInput:
    """One window collated alone (B = 1, no padding) plus its identity within the video."""

    batch: dict[str, Any]
    h5_index: int
    window_id: int
    ordinal: int
    num_points: int
    start_frame: int
    end_frame: int


@dataclass
class VideoInput:
    h5_index: int
    windows: list[WindowInput]

    @property
    def num_windows(self) -> int:
        return len(self.windows)


def load_video(dataset: Any, entry: VideoEntry) -> VideoInput:
    """Read one video's windows through the unchanged Dataset and collate each window alone.

    A video with M = 0 returns an empty window list (it is still visited)."""
    from stage5.datasets.collate import pad_point_window_collate

    windows: list[WindowInput] = []
    for ordinal, (sample_index, window_id) in enumerate(zip(entry.sample_indices, entry.window_ids)):
        sample = dataset[sample_index]
        meta = sample["meta"]
        if int(meta["h5_index"]) != entry.h5_index or int(meta["window_id"]) != window_id:
            raise S519Error(
                "video_window_metadata_mismatch",
                f"sample {sample_index} does not belong to video {entry.h5_index} window {window_id}",
            )
        n = int(sample["points"].shape[0])
        if n <= 0:
            raise S519Error("video_index_inconsistent", f"window {window_id} of video {entry.h5_index} is empty")
        batch = pad_point_window_collate([sample])
        # A single-sample collate pads to its own size; verify that no padding entered anyway.
        if tuple(batch["points"].shape) != (1, n, 3) or int(batch["num_points"][0]) != n \
                or tuple(batch["point_indices"].shape) != (1, n):
            raise S519Error("video_window_padded", f"window {window_id} of video {entry.h5_index} was padded")
        windows.append(
            WindowInput(
                batch=batch,
                h5_index=entry.h5_index,
                window_id=window_id,
                ordinal=ordinal,
                num_points=n,
                start_frame=int(sample["window_start"]),
                end_frame=int(sample["window_end"]),
            )
        )
    return VideoInput(h5_index=entry.h5_index, windows=windows)


def make_s519_dataset(h5_paths: Sequence[Any]) -> Any:
    """The existing Dataset with the fixed S5-19 input contract (training contract `window`, `features`,
    `label_policy`, `normalize_points`, `augmentation`, `cache_data`). Nothing here is configurable."""
    from stage5.datasets.pseudo3d_pointcloud_dataset import Pseudo3DPointCloudDataset

    return Pseudo3DPointCloudDataset(
        list(h5_paths),
        num_points=None,
        features=("intensity", "confidence"),
        normalize_points=True,
        window_mode="overlap",
        window_size_frames=WINDOW_SIZE_FRAMES,
        window_stride_frames=WINDOW_STRIDE_FRAMES,
        include_tail_window=INCLUDE_TAIL_WINDOW,
        seed=None,
        cache_data=False,
        label_policy="bbox_noncontour_ignore",
        augmentation_mode="none",
    )
