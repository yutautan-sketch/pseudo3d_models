"""S5-19-0 R-1: video-level window scale statistics (aggregate only).

Phase 1 (metadata only, no H5 opened): resolve the pinned split contract
(pins -> seal registry -> manifest `s5_16_bprime`), read the fixed train_core /
validation lists, refuse sealed videos, and require each list to be exactly the
manifest's role list (full identity SHA-256) with no video in both.

Phase 2 (only after every phase-1 check passed): read `point_cloud/frame_order`
of each listed H5 -- no other dataset -- validate it, and rebuild the
16-frame / stride-8 / tail windows with the Dataset's own functions.

Output: one JSON document on stdout with aggregate statistics, a status and
provenance. No file names, paths, video identities, per-video rows or
per-point values are emitted, including on failure: failures carry a fixed
error code and the split only. Nothing is written to disk. Setting
S5_19_R1_PRIVATE_DIAGNOSTIC=1 additionally prints the raw exception to stderr
for on-machine diagnosis; that stderr output must not be shared.

Exit codes: 0 = ok, 2 = error (nothing usable), 3 = needs_review (aggregates
printed but flagged, not to be used for resource planning until reviewed).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_VERSION = "3"
CHECK_NAME = "s5_19_0_r1_video_scale"

# Fixed inputs (same split and pin as checks/real_h5/run_stage5_s5_18_arm.sh). Not overridable.
SPLIT_MANIFEST_PIN = "s5_16_bprime"
# The repo-tracked pins file, passed explicitly so that STAGE5_SPLIT_CONTRACT_PINS
# cannot redirect the contract; the same file is hashed into the provenance.
PINS_REL_PATH = "stage5/config/split_contract_pins.json"
PINS_PATH = REPO_ROOT / PINS_REL_PATH
SPLIT_DIR = Path("/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime")
SPLITS = {
    # name: (list file, manifest role, expected video count)
    "train_core": (SPLIT_DIR / "train_core_144.txt", "train_core", 144),
    "validation": (SPLIT_DIR / "validation_18.txt", "validation", 18),
}
# S5-18 S18-4 measurement of non-empty windows. A mismatch is not judged to be bad
# data; it means the comparison provenance must be checked, so the run is not "ok".
EXPECTED_NONEMPTY_WINDOWS = {"train_core": 630, "validation": 87}

WINDOW_SIZE_FRAMES = 16
WINDOW_STRIDE_FRAMES = 8
INCLUDE_TAIL_WINDOW = True
MAX_WINDOWS_PER_POINT = 2  # follows from size 16 / stride 8
# Internal stage point counts reach 0 below 4/16/64/256; FP1 has < 3 neighbours below 768.
SMALL_WINDOW_THRESHOLDS = (4, 16, 64, 256, 768)
QUANTILES = {"min": 0.0, "p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90, "max": 1.0}
# Repo-relative source files whose content defines this result (hashed into the provenance).
HASHED_SOURCES = (
    "checks/real_h5/check_stage5_s5_19_video_scale.py",
    "stage5/utils/frame_windows.py",
    "stage5/utils/h5_io.py",
    "stage5/utils/split_contract.py",
    "stage5/utils/split_identity.py",
    "stage5/utils/file_list_mode.py",
    "stage5/evaluation/roles.py",
    PINS_REL_PATH,
)


class R1Error(Exception):
    """A failure reported by fixed code only; the cause stays on the machine."""

    def __init__(self, code: str, *, split: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.split = split


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance() -> dict[str, Any]:
    """Every listed source must exist and be readable; otherwise stop before any H5 is opened."""
    sources: dict[str, str] = {}
    try:
        for rel in HASHED_SOURCES:
            sources[rel] = _sha256(REPO_ROOT / rel)
    except Exception:
        _private_diagnostic()
        raise R1Error("provenance_unavailable") from None
    return {
        "script_version": SCRIPT_VERSION,
        "source_sha256": sources,
        "pins_path_repo_relative": PINS_REL_PATH,
        "python": platform.python_version(),
    }


def _private_diagnostic() -> None:
    if os.environ.get("S5_19_R1_PRIVATE_DIAGNOSTIC") == "1":
        print("[PRIVATE DIAGNOSTIC - DO NOT SHARE]", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)


# ---------------------------------------------------------------------------
# phase 1: contract and roles, metadata only
# ---------------------------------------------------------------------------


def verify_inputs() -> tuple[dict[str, list[Path]], dict[str, Any]]:
    """Every check here runs before any H5 is opened. Nothing is regenerated on failure."""
    from stage5.evaluation import roles
    from stage5.utils.h5_io import read_path_list
    from stage5.utils.split_contract import resolve_active_contract

    try:
        contract = resolve_active_contract(manifest_key=SPLIT_MANIFEST_PIN, pins_path=PINS_PATH)
    except Exception:
        _private_diagnostic()
        raise R1Error("contract_unresolved") from None

    paths: dict[str, list[Path]] = {}
    for name, (list_path, role, expected_count) in SPLITS.items():
        try:
            listed = read_path_list(list_path)
        except Exception:
            _private_diagnostic()
            raise R1Error("list_unreadable", split=name) from None
        if len(listed) != expected_count:
            raise R1Error("list_count_mismatch", split=name)
        try:
            contract.assert_paths_allowed(listed, purpose=f"R-1 {name}")
        except Exception:
            _private_diagnostic()
            raise R1Error("sealed_or_unidentified_input", split=name) from None
        try:
            roles.assert_list_is_role(contract, listed, role, label=f"R-1 {name}")
        except Exception:
            _private_diagnostic()
            raise R1Error("role_identity_mismatch", split=name) from None
        paths[name] = listed

    try:
        ids = {name: set(roles.list_identities(p, label=name)) for name, p in paths.items()}
    except Exception:
        _private_diagnostic()
        raise R1Error("role_identity_mismatch") from None
    if ids["train_core"] & ids["validation"]:
        raise R1Error("splits_overlap")

    contract_record = {
        "manifest_pin": SPLIT_MANIFEST_PIN,
        "pins_path_repo_relative": PINS_REL_PATH,
        "pins_and_registry_verified": True,
        "seal_deny_checked": True,
        "role_identity_verified": {name: True for name in SPLITS},
        "splits_disjoint": True,
        "h5_opened_before_verification": False,
    }
    return paths, contract_record


# ---------------------------------------------------------------------------
# phase 2: frame_order only
# ---------------------------------------------------------------------------


def read_frame_order(path: Path, *, split: str):
    import h5py
    import numpy as np

    try:
        with h5py.File(path, "r") as f:
            if "point_cloud" not in f or "frame_order" not in f["point_cloud"]:
                raise R1Error("frame_order_missing", split=split)
            values = np.asarray(f["point_cloud/frame_order"][:])
    except R1Error:
        raise
    except Exception:
        _private_diagnostic()
        raise R1Error("h5_unreadable", split=split) from None

    # Validate without converting: an integer dtype is required, never coerced.
    if values.ndim != 1:
        raise R1Error("frame_order_not_1d", split=split)
    if values.dtype.kind not in ("i", "u"):
        raise R1Error("frame_order_not_integer_dtype", split=split)
    if values.size and int(values.min()) < 0:
        raise R1Error("frame_order_negative", split=split)
    return values


def video_stats(frame_order) -> dict[str, Any]:
    import numpy as np

    from stage5.utils.frame_windows import generate_frame_order_windows, point_indices_for_window

    n_video = int(frame_order.size)
    if n_video == 0:
        # An empty video is an M=0 visit; it is kept and counted, never dropped or replaced.
        return {"n_video": 0, "windows_total": 0, "m_nonempty": 0, "window_points": [],
                "sum_window_points": 0, "max_coverage": 0, "uncovered_points": 0}
    windows = generate_frame_order_windows(
        frame_order,
        window_size_frames=WINDOW_SIZE_FRAMES,
        window_stride_frames=WINDOW_STRIDE_FRAMES,
        include_tail_window=INCLUDE_TAIL_WINDOW,
    )
    coverage = np.zeros((n_video,), dtype=np.int32)
    window_points: list[int] = []
    for window in windows:
        indices = point_indices_for_window(frame_order, window)
        if indices.size == 0:
            continue
        coverage[indices] += 1
        window_points.append(int(indices.size))
    return {
        "n_video": n_video,
        "windows_total": len(windows),
        "m_nonempty": len(window_points),
        "window_points": window_points,
        "sum_window_points": int(sum(window_points)),
        "max_coverage": int(coverage.max()),
        "uncovered_points": int(np.count_nonzero(coverage == 0)),
    }


def summarize(values: list[float], *, integer: bool) -> dict[str, Any]:
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    out: dict[str, Any] = {"count": int(array.size)}
    for name, q in QUANTILES.items():
        value = float(np.quantile(array, q))
        # Interpolated quantiles of integer data are reported as floats; min/max stay exact.
        out[name] = int(value) if integer and name in ("min", "max") else round(value, 4)
    out["mean"] = round(float(array.mean()), 4)
    return out


def split_report(name: str, paths: list[Path]) -> tuple[dict[str, Any], list[str]]:
    rows = [video_stats(read_frame_order(path, split=name)) for path in paths]

    all_window_points = [n for row in rows for n in row["window_points"]]
    sums = [row["sum_window_points"] for row in rows]
    nonempty_total = sum(row["m_nonempty"] for row in rows)
    over_covered = sum(1 for row in rows if row["max_coverage"] > MAX_WINDOWS_PER_POINT)
    uncovered = sum(1 for row in rows if row["uncovered_points"] > 0)

    review_flags: list[str] = []
    if nonempty_total != EXPECTED_NONEMPTY_WINDOWS[name]:
        review_flags.append(f"{name}:nonempty_windows_differ_from_s5_18_record")
    if over_covered:
        review_flags.append(f"{name}:point_in_more_than_{MAX_WINDOWS_PER_POINT}_windows")
    if uncovered:
        review_flags.append(f"{name}:points_without_window")

    # The largest-sum video's two values come from a single extreme video; no identity is attached.
    largest = max(range(len(rows)), key=lambda i: sums[i]) if rows else None
    report = {
        "videos": len(rows),
        "videos_empty_frame_order": sum(1 for row in rows if row["n_video"] == 0),
        "videos_with_zero_nonempty_windows": sum(1 for row in rows if row["m_nonempty"] == 0),
        "windows_total": sum(row["windows_total"] for row in rows),
        "windows_nonempty": nonempty_total,
        "windows_empty": sum(row["windows_total"] - row["m_nonempty"] for row in rows),
        "s5_18_recorded_nonempty_windows": EXPECTED_NONEMPTY_WINDOWS[name],
        "M_v_nonempty_windows": summarize([row["m_nonempty"] for row in rows], integer=True),
        "N_video_points": summarize([row["n_video"] for row in rows], integer=True),
        "sum_w_N_w_per_video": summarize(sums, integer=True),
        "sum_w_N_w_over_N_video": summarize(
            [row["sum_window_points"] / row["n_video"] for row in rows if row["n_video"]], integer=False
        ),
        "N_w_window_points": summarize(all_window_points, integer=True),
        "largest_sum_video_single_extreme": None if largest is None else {
            "M_v": rows[largest]["m_nonempty"],
            "max_N_w": max(rows[largest]["window_points"], default=0),
        },
        "windows_below_threshold": {
            f"N_w<{t}": int(sum(1 for n in all_window_points if n < t)) for t in SMALL_WINDOW_THRESHOLDS
        },
        "videos_with_point_in_more_than_2_windows": over_covered,
        "videos_with_uncovered_points": uncovered,
    }
    return report, review_flags


def main() -> int:
    # Minimal report first, with nothing that can fail; provenance is taken inside the try.
    report: dict[str, Any] = {
        "check": CHECK_NAME,
        "script_version": SCRIPT_VERSION,
        "status": "error",
        "run_started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "window": {
            "size_frames": WINDOW_SIZE_FRAMES,
            "stride_frames": WINDOW_STRIDE_FRAMES,
            "include_tail": INCLUDE_TAIL_WINDOW,
        },
        "read_keys": ["point_cloud/frame_order"],
    }
    exit_code = 2
    try:
        report["provenance"] = provenance()
        paths, report["contract"] = verify_inputs()
        splits: dict[str, Any] = {}
        flags: list[str] = []
        for name in SPLITS:
            splits[name], split_flags = split_report(name, paths[name])
            flags.extend(split_flags)
        report["splits"] = splits
        report["review_flags"] = flags
        report["status"] = "needs_review" if flags else "ok"
        report["usable_for_resource_planning"] = not flags
        exit_code = 3 if flags else 0
    except R1Error as error:
        report["error_code"] = error.code
        report["error_split"] = error.split
    except Exception:
        _private_diagnostic()
        report["error_code"] = "unexpected_failure"
    report["run_finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
