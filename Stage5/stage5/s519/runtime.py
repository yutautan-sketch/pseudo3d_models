from __future__ import annotations

import hashlib
import os
import platform
import random
import shutil
from collections import OrderedDict
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from stage5.evaluation.provenance import git_state

from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 S19-4c: runtime state that goes into checkpoints and run records.
#
# * RNG states are converted to tensors / ints / lists so that a checkpoint
#   loads with torch.load(weights_only=True) (S19-4b inference contract).
#   Restore is the LAST step of resume (Policy 7.2.5).
# * Resource snapshots (Policy 7.4.3): process RSS, system available / total
#   RAM, GPU peak reserved / allocated and device free / total, disk free.
#   The thresholds (RAM available >= 20 % of total; disk free >= 1.25 x the
#   remaining need) are checked at epoch boundaries only; a shortfall stops
#   the run there so it can resume from the completed epoch.
# * Provenance: git head / dirty, source SHA-256 of the S5-19 package and the
#   backbone files it builds on, and the Python / torch / CUDA / cuDNN / GPU
#   runtime.
# ----------------------------------------------------------------------------

RAM_AVAILABLE_MIN_FRACTION = 0.20
DISK_RESERVE_FACTOR = 1.25
STAGE5_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES: tuple[str, ...] = (
    "train_stage5_s5_19.py",
    "train_stage5_s5_19.sh",
    "infer_stage5_s5_19.py",
    "stage5/models/pointnext_s_segmentor.py",
    "stage5/models/pointnext_decoder_patch.py",
    "stage5/models/norm_layers.py",
    "stage5/models/model_factory.py",
    "stage5/datasets/pseudo3d_pointcloud_dataset.py",
    "stage5/datasets/collate.py",
    "stage5/utils/frame_windows.py",
    "stage5/evaluation/threshold_free.py",
    "external/PointNeXt/openpoints/models/backbone/pointnext.py",
    "external/PointNeXt/openpoints/models/segmentation/base_seg.py",
)


# ---- RNG -------------------------------------------------------------------------------------------------------


def check_weights_only_payload(value: Any, path: str = "checkpoint") -> None:
    """Every value must be a builtin container / scalar or a tensor, so torch.load(weights_only=True) reads the
    checkpoint (report 31.1-R4). Dict keys must be str or int. Anything else stops before saving."""
    # Exact types: TorchVersion (a str subclass) and NumPy scalars (float / int subclasses) are refused.
    if type(value) in (type(None), bool, int, float, str) or torch.is_tensor(value):
        return
    if type(value) in (list, tuple):
        for index, item in enumerate(value):
            check_weights_only_payload(item, f"{path}[{index}]")
        return
    # dict, and exactly collections.OrderedDict (what nn.Module.state_dict() returns; torch.load(weights_only=True)
    # reads it). Other dict subclasses are refused, so the original problem (non-builtin types) does not return.
    if type(value) in (dict, OrderedDict):
        for key, item in value.items():
            if type(key) not in (str, int):
                raise S519Error("record_invalid", f"{path}: key {key!r} is not str / int")
            check_weights_only_payload(item, f"{path}.{key}")
        # state_dict's module version metadata is kept as it is and checked like any other value.
        metadata = getattr(value, "_metadata", None)
        if metadata is not None:
            if type(value) is not OrderedDict:
                raise S519Error("record_invalid", f"{path}: _metadata on a plain dict")
            check_weights_only_payload(metadata, f"{path}._metadata")
        return
    raise S519Error("record_invalid", f"{path}: {type(value).__name__} is not loadable with weights_only=True")


def capture_rng() -> dict[str, Any]:
    version, internal, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state: dict[str, Any] = {
        "python": {"version": int(version), "internal": [int(v) for v in internal],
                   "gauss": None if gauss is None else float(gauss)},
        "numpy": {"name": str(name), "keys": torch.from_numpy(np.asarray(keys, dtype=np.int64)), "pos": int(pos),
                  "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [s for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }
    return state


def restore_rng(state: dict[str, Any]) -> None:
    try:
        python = state["python"]
        random.setstate((python["version"], tuple(python["internal"]), python["gauss"]))
        numpy_state = state["numpy"]
        keys = numpy_state["keys"].numpy().astype(np.uint32)
        np.random.set_state((numpy_state["name"], keys, numpy_state["pos"], numpy_state["has_gauss"],
                             numpy_state["cached_gaussian"]))
        torch.set_rng_state(state["torch_cpu"])
        cuda = state["torch_cuda"]
    except (KeyError, TypeError, ValueError) as error:
        raise S519Error("resume_state_invalid", f"the saved RNG state is malformed: {error}") from error
    if cuda:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(cuda):
            raise S519Error("resume_state_invalid", "the saved CUDA RNG states do not match the visible devices")
        torch.cuda.set_rng_state_all(cuda)
    elif torch.cuda.is_available():
        raise S519Error("resume_state_invalid", "a CUDA device is visible but the checkpoint holds no CUDA RNG state")


# ---- resources -------------------------------------------------------------------------------------------------


def _meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key, rest = line.split(":", 1)
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(rest.split()[0]) * 1024
    except OSError:
        pass
    return values


def _status_bytes(key: str) -> int | None:
    """A kB line of /proc/self/status in bytes; None when it cannot be read (no /proc, other OS)."""
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _rss_bytes() -> int | None:
    return _status_bytes("VmRSS")


def process_memory() -> dict[str, int | None]:
    """Report 195.3 (D-15): the main process only, never its children. rss_bytes is VmRSS now; rss_high_water_bytes
    is VmHWM, the largest RSS of this process from its start to now (not a per-epoch peak: a CPU check that calls
    main several times in one process also carries the earlier calls). kB of /proc x 1024; None when unreadable."""
    return {"rss_bytes": _rss_bytes(), "rss_high_water_bytes": _status_bytes("VmHWM")}


def resource_snapshot(output_dir: Path, device: torch.device) -> dict[str, Any]:
    meminfo = _meminfo()
    disk = shutil.disk_usage(output_dir)
    snapshot: dict[str, Any] = {
        **process_memory(),
        "ram_total_bytes": meminfo.get("MemTotal"),
        "ram_available_bytes": meminfo.get("MemAvailable"),
        "disk_free_bytes": disk.free,
        "disk_total_bytes": disk.total,
    }
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        snapshot.update(
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            gpu_free_bytes=free,
            gpu_total_bytes=total,
        )
    return snapshot


def check_resources(snapshot: dict[str, Any], *, remaining_bytes: int) -> list[str]:
    """Epoch-boundary checks; returns the stop reasons (empty when the run may continue)."""
    reasons: list[str] = []
    total, available = snapshot.get("ram_total_bytes"), snapshot.get("ram_available_bytes")
    if total and available is not None and available / total < RAM_AVAILABLE_MIN_FRACTION:
        reasons.append("resource_ram_low")
    if snapshot["disk_free_bytes"] < DISK_RESERVE_FACTOR * max(0, remaining_bytes):
        reasons.append("resource_disk_low")
    return reasons


# ---- provenance ------------------------------------------------------------------------------------------------


def source_hashes() -> dict[str, str]:
    files = sorted(str(p.relative_to(STAGE5_ROOT)) for p in (STAGE5_ROOT / "stage5" / "s519").glob("*.py"))
    files += list(SOURCE_FILES)
    out: dict[str, str] = {}
    for name in files:
        path = STAGE5_ROOT / name
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    return out


def runtime_record(device: torch.device) -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "numpy": str(np.__version__),
        "device": str(device),
        "pid": os.getpid(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        record.update(gpu_name=str(props.name), gpu_total_memory_bytes=int(props.total_memory))
    return record


def code_record() -> dict[str, Any]:
    return {"git": git_state(STAGE5_ROOT.parent), "source_sha256": source_hashes()}
