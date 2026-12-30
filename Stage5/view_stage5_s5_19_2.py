#!/usr/bin/env python3
"""S5-19.2 local viewer of intermediate features on the extracted points (display plan v3).

Standalone: Python standard library + numpy; pyvista only for the window. No Stage5 import, no network module.
Copy this file to the viewing machine together with the private view directory made by
`prepare_stage5_s5_19_2_view.py prepare` (never through the container, the chat or an external service).

    python view_stage5_s5_19_2.py --make_synthetic <new view dir>         # synthetic data, prints its manifest hash
    python view_stage5_s5_19_2.py --view_dir <view dir> --manifest_sha256 <hash> --log_dir <private log dir>
    python view_stage5_s5_19_2.py ... --status                            # progress and viewing time, no window
    python view_stage5_s5_19_2.py ... --supplement_minutes WINDOW=MIN     # known active minutes of a lost window
    python view_stage5_s5_19_2.py ... --accept_estimate WINDOW            # keep the estimate of a lost window
    python view_stage5_s5_19_2.py ... --recover_tail                      # a cut-off last log line (original kept)

Use ONE log directory for the synthetic operation check and the real display: the 120-minute viewing cap is their sum.
Texts in the window are ASCII (the VTK font has no Japanese glyphs); the questions are asked in the terminal.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

MANIFEST_SCHEMA = "stage5_s5_19_2_view_manifest_v1"
LOG_SCHEMA = "stage5_s5_19_2_view_log_v1"
MANIFEST_NAME = "manifest.json"
LOG_NAME = "view_log.jsonl"
N_VIDEOS = 3

LAYER_ORDER = ("decoder_final", "sa2", "sa4", "stem")                    # viewing order (plan 6.3)
LAYER_SET = {"decoder_final": "e", "stem": "e", "sa2": "e_sa2", "sa4": "e_sa4"}
SET_LAYERS = {"e": ("decoder_final", "stem"), "e_sa2": ("sa2",), "e_sa4": ("sa4",)}
PCS = ("pc1", "pc2", "pc3")
FEATURE_MODES = ("norm", *PCS, "intensity", "confidence")
LEFT_MODES = ("probability", "gt", "judgement")
STATUSES = ("shown", "near_tie", "undefined")
REASONS = (None, "no_variance", "low_variance", "tied_eigenvalues", "rank_limit")
COMMON_ARRAYS = {"xyz": ("<f4", (3,)), "gt": ("|u1", ()), "gt_frame": ("|u1", ()), "window": ("<i2", ()),
                 "prob": ("<f4", ()), "intensity": ("<f4", ()), "confidence": ("<f4", ())}

CAP_SECONDS = 120 * 60                    # U4: viewing cap, synthetic check + real display
WARN_SECONDS = 105 * 60
LOST_END_SECONDS = 5 * 60                 # estimate added to a window whose end was not recorded
TICK_SECONDS = 60
TIMER_MS = 15_000

QUESTIONS = {
    "o1": "GT点の付近で、特徴の色が周囲と違って見えるか",
    "o2": "FP点の付近の色は、GT点の付近の色と似て見えるか",
    "o3": "FN点の付近の色は、周囲の背景と似て見えるか",
    "o4": "特徴の模様は、intensityまたはconfidenceの模様と見分けにくいか",
}
ANSWERS = {"y": "yes", "p": "partly", "n": "no", "u": "undecidable"}
UNDECIDABLE_REASONS = {"1": "no_points", "2": "constant", "3": "overlap", "4": "other"}
SUPPORT_ANSWERS = {"s": "same", "d": "different", "u": "undecidable"}
SUPPORT_MODES = ("norm", "pc2", "pc3")
WINDOW_KINDS = ("state", "tick", "pause", "resume", "cap_reached", "window_close")
LOG_KINDS = ("window_open", *WINDOW_KINDS, "answer", "exploration_note", "supplement", "accept_estimate")


class ViewerStop(RuntimeError):
    """The view data, the log or the budget does not allow to go on."""


# ----------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def private_dir(path: Path, *, new: bool = False) -> Path:
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=not new)
    os.chmod(path, 0o700)
    return path


def write_exclusive(path: Path, data: bytes) -> str:
    """A new 0600 file, fsync'ed; an existing file is never overwritten."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return sha256_bytes(data)


def npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# view data: layout, writing, verification
# ----------------------------------------------------------------------------


def expected_arrays(set_name: str, layers: Mapping[str, Any]) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Common columns + per layer the norm and the defined components; an undefined component has no array."""
    out = dict(COMMON_ARRAYS)
    for layer in SET_LAYERS[set_name]:
        out[f"{layer}__norm"] = ("<f4", ())
        for pc in PCS:
            if layers[layer][pc]["status"] != "undefined":
                out[f"{layer}__{pc}"] = ("<f4", ())
    return out


def check_layers(layers: Any) -> None:
    if not isinstance(layers, dict) or set(layers) != set(LAYER_ORDER):
        raise ViewerStop("the manifest layers differ from the plan")
    for layer, modes in layers.items():
        if set(modes) != set(FEATURE_MODES):
            raise ViewerStop("the manifest modes differ from the plan")
        for mode, meta in modes.items():
            if set(meta) != {"status", "reason", "ratio", "flat", "lo", "hi"} or meta["status"] not in STATUSES \
                    or meta["reason"] not in REASONS or (mode not in PCS and meta["status"] != "shown"):
                raise ViewerStop("a mode record of the manifest is malformed")
            if (meta["status"] == "undefined") != (meta["reason"] is not None):
                raise ViewerStop("an undefined mode needs a reason, and only an undefined one")
            if meta["status"] != "undefined" and not (np.isfinite(meta["lo"]) and np.isfinite(meta["hi"])
                                                      and meta["lo"] <= meta["hi"]):
                raise ViewerStop("a colour range of the manifest is malformed")
    if layers["stem"]["pc3"]["status"] != "undefined":
        raise ViewerStop("stem PC3 must not be displayed")


def check_arrays(arrays: Mapping[str, np.ndarray], set_name: str, layers: Mapping[str, Any], points: int,
                 windows: int) -> None:
    expected = expected_arrays(set_name, layers)
    if set(arrays) != set(expected):
        raise ViewerStop("the arrays of a view file differ from the manifest layout")
    for name, (dtype, tail) in expected.items():
        a = arrays[name]
        if a.dtype != np.dtype(dtype) or a.shape != (points, *tail):
            raise ViewerStop("an array has another dtype or shape")
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise ViewerStop("an array has a non-finite value")
    if np.any(arrays["gt"] > 1) or np.any(arrays["gt_frame"] > 1):
        raise ViewerStop("a flag is not 0 / 1")
    if points and (arrays["prob"].min() < 0 or arrays["prob"].max() > 1):
        raise ViewerStop("a probability is outside [0, 1]")
    w = arrays["window"]
    if set_name == "e_sa4":
        if np.any(w != -1):
            raise ViewerStop("the windows of SA4 are unknown and must be -1")
    elif not np.array_equal(np.unique(w), np.arange(windows)):
        raise ViewerStop("the window numbers are not 0 .. n-1")


def build_view(videos: Sequence[Mapping[str, Any]], layers: Mapping[str, Any], *, synthetic: bool
               ) -> dict[str, bytes]:
    """All files of a view directory in memory (name -> bytes), so that the size is known before writing."""
    check_layers(layers)
    files: dict[str, bytes] = {}
    entries = []
    for video in videos:
        sets = {}
        for set_name in SET_LAYERS:
            arrays = video["sets"][set_name]
            points = int(arrays["gt"].size)
            check_arrays(arrays, set_name, layers, points, video["windows"])
            name = f"{video['display_id']}_{set_name}.npz"
            files[name] = npz_bytes(arrays)
            sets[set_name] = {"file": name, "sha256": sha256_bytes(files[name]), "bytes": len(files[name]),
                              "points": points,
                              "arrays": {k: [a.dtype.str, list(a.shape)] for k, a in sorted(arrays.items())}}
        entries.append({"display_id": video["display_id"], "windows": int(video["windows"]),
                        "primary_window": int(video["primary_window"]), "sets": sets})
    manifest = {"schema": MANIFEST_SCHEMA, "synthetic": bool(synthetic), "videos": entries, "layers": layers}
    files[MANIFEST_NAME] = (json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    return files


def write_view(view_dir: Path, files: Mapping[str, bytes]) -> str:
    """Write into a new directory, the manifest last; returns the manifest hash."""
    view_dir = private_dir(view_dir, new=True)
    for name in sorted(files, key=lambda n: (n == MANIFEST_NAME, n)):
        write_exclusive(view_dir / name, files[name])
    return sha256_bytes(files[MANIFEST_NAME])


def verify_view(view_dir: Path, manifest_sha256: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(manifest, {display_id: {set: arrays}}); every file is hashed and checked before anything is drawn."""
    view_dir = Path(view_dir)
    try:
        raw = (view_dir / MANIFEST_NAME).read_bytes()
    except OSError as error:
        raise ViewerStop("the view manifest cannot be read") from error
    if sha256_bytes(raw) != manifest_sha256:
        raise ViewerStop("the view manifest differs from the given SHA-256")
    manifest = json.loads(raw)
    if set(manifest) != {"schema", "synthetic", "videos", "layers"} or manifest["schema"] != MANIFEST_SCHEMA:
        raise ViewerStop("the view manifest has another schema")
    check_layers(manifest["layers"])
    if [v["display_id"] for v in manifest["videos"]] != [f"v{i}" for i in range(1, N_VIDEOS + 1)]:
        raise ViewerStop("the display IDs differ from the plan")
    names = {MANIFEST_NAME} | {s["file"] for v in manifest["videos"] for s in v["sets"].values()}
    present = {p.name for p in view_dir.iterdir() if p.name != ".DS_Store" and not p.name.startswith("._")}
    if present != names:
        raise ViewerStop("the view directory has a missing or an unknown file")
    data: dict[str, dict[str, Any]] = {}
    for video in manifest["videos"]:
        if set(video) != {"display_id", "windows", "primary_window", "sets"} or set(video["sets"]) != set(SET_LAYERS) \
                or not 0 <= video["primary_window"] < video["windows"]:
            raise ViewerStop("a video record of the manifest is malformed")
        data[video["display_id"]] = {}
        for set_name, entry in video["sets"].items():
            if entry["file"] != f"{video['display_id']}_{set_name}.npz":
                raise ViewerStop("a file name differs from the plan")
            blob = (view_dir / entry["file"]).read_bytes()
            if len(blob) != entry["bytes"] or sha256_bytes(blob) != entry["sha256"]:
                raise ViewerStop("a view file differs from the manifest")
            with np.load(io.BytesIO(blob), allow_pickle=False) as payload:
                arrays = {k: payload[k] for k in payload.files}
            check_arrays(arrays, set_name, manifest["layers"], entry["points"], video["windows"])
            data[video["display_id"]][set_name] = arrays
    return manifest, data


# ----------------------------------------------------------------------------
# log and viewing time
# ----------------------------------------------------------------------------


class Clock:
    """wall: across processes. mono: inside one process (it does not run while the machine sleeps)."""

    def wall(self) -> float:
        return time.time()

    def mono(self) -> float:
        return time.monotonic()


def parse_log(raw: bytes) -> list[dict[str, Any]]:
    if raw and not raw.endswith(b"\n"):
        raise ViewerStop("the last log line is cut off (--recover_tail)")
    records = []
    for i, line in enumerate(raw.splitlines()):
        try:
            r = json.loads(line)
        except ValueError as error:
            raise ViewerStop(f"log line {i + 1} cannot be read") from error
        if not isinstance(r, dict) or r.get("schema") != LOG_SCHEMA or r.get("seq") != i or r.get("kind") not in LOG_KINDS:
            raise ViewerStop(f"log line {i + 1} is not the expected record")
        records.append(r)
    return records


class ViewLog:
    """Append-only JSONL, one fsync per record, one process at a time (the lock ends with the process)."""

    def __init__(self, log_dir: Path, clock: Clock | None = None) -> None:
        self.path = private_dir(log_dir) / LOG_NAME
        self.clock = clock or Clock()
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        os.fchmod(self.fd, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(self.fd)
            raise ViewerStop("another viewer uses this log") from error
        try:
            self.records = parse_log(self.path.read_bytes())
        except ViewerStop:
            self.close()
            raise

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        wall = self.clock.wall()
        record = {"schema": LOG_SCHEMA, "seq": len(self.records), "kind": kind, "wall": wall, "mono": self.clock.mono(),
                  "utc": datetime.datetime.fromtimestamp(wall, datetime.timezone.utc).isoformat(timespec="seconds"),
                  **fields}
        data = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if os.write(self.fd, data) != len(data):
            raise ViewerStop("a log record was not written completely")
        os.fsync(self.fd)
        self.records.append(record)
        return record

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def recover_tail(log_dir: Path) -> int:
    path = Path(log_dir) / LOG_NAME
    fd = os.open(path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ViewerStop("another viewer uses this log") from error
        raw = path.read_bytes()
        keep = raw.rfind(b"\n") + 1
        if keep == len(raw):
            raise ViewerStop("the last log line is complete; nothing to recover")
        parse_log(raw[:keep])
        write_exclusive(path.with_name(f"{LOG_NAME}.original-{sha256_bytes(raw)[:12]}"), raw)
        os.ftruncate(fd, keep)
        os.fsync(fd)
        return len(raw) - keep
    finally:
        os.close(fd)


def segments(records: Iterable[Mapping[str, Any]], live_mono: float | None = None) -> list[dict[str, Any]]:
    """Active seconds of every opened window. A window without a recorded end (plan 6.4) is `lost`: it gets the
    last record + 5 minutes at most (never beyond the next window), or ends at the pause when it was paused; the
    estimate, a supplement of the user and the adopted value are kept apart."""
    out: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    fixes: dict[int, float | None] = {}

    def finish(lost: bool, extra: float = 0.0) -> None:
        nonlocal cur
        out.append({"window": cur["window"], "recorded": cur["active"], "lost": lost,
                    "estimate": cur["active"] + extra})
        cur = None

    def lose(next_wall: float | None) -> None:
        extra = 0.0
        if not cur["paused"]:
            cur["active"] += max(0.0, cur["last_mono"] - cur["since"])
            extra = LOST_END_SECONDS if next_wall is None else min(LOST_END_SECONDS,
                                                                   max(0.0, next_wall - cur["last_wall"]))
        finish(True, extra)

    for r in records:
        kind = r["kind"]
        if kind == "window_open":
            if cur is not None:
                lose(r["wall"])
            cur = {"window": r["window"], "active": 0.0, "since": r["mono"], "paused": False,
                   "last_mono": r["mono"], "last_wall": r["wall"]}
        elif kind == "supplement":
            fixes[r["window"]] = float(r["seconds"])
        elif kind == "accept_estimate":
            fixes[r["window"]] = None
        elif kind in WINDOW_KINDS and cur is not None:
            cur["last_mono"], cur["last_wall"] = r["mono"], r["wall"]
            if kind == "resume" and cur["paused"]:
                cur["since"], cur["paused"] = r["mono"], False
            elif kind in ("pause", "window_close", "cap_reached"):
                if not cur["paused"]:
                    cur["active"] += max(0.0, r["mono"] - cur["since"])
                cur["paused"] = True
                if kind != "pause":
                    finish(False)
    if cur is not None:
        if live_mono is None:
            lose(None)
        else:
            if not cur["paused"]:
                cur["active"] += max(0.0, live_mono - cur["since"])
            finish(False)
    for s in out:
        s["supplement"] = fixes.get(s["window"]) if s["lost"] else None
        s["resolved"] = not s["lost"] or s["window"] in fixes
        # a supplement never goes below what the log itself recorded
        s["adopted"] = s["estimate"] if s["supplement"] is None else max(s["supplement"], s["recorded"])
    return out


def viewing_summary(records: Sequence[Mapping[str, Any]], live_mono: float | None = None) -> dict[str, Any]:
    parts = segments(records, live_mono)
    return {"seconds": float(sum(s["adopted"] for s in parts)), "windows": len(parts),
            "estimated": sum(1 for s in parts if s["lost"] and s["supplement"] is None),
            "supplemented": sum(1 for s in parts if s["supplement"] is not None),
            "unresolved": [s["window"] for s in parts if not s["resolved"]]}


def require_viewing_budget(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary = viewing_summary(records)
    if summary["unresolved"]:
        raise ViewerStop("the end of window(s) " + ", ".join(map(str, summary["unresolved"])) + " was not recorded; "
                         "give --supplement_minutes WINDOW=MIN or --accept_estimate WINDOW before viewing again")
    if summary["seconds"] >= CAP_SECONDS:
        raise ViewerStop("the viewing cap (120 min) is reached; the remaining cells stay 'not done'")
    return summary


def fix_lost_window(log: ViewLog, window: int, minutes: float | None) -> None:
    lost = {s["window"]: s for s in segments(log.records) if s["lost"]}
    if window not in lost:
        raise ViewerStop("this window has a recorded end; nothing to supplement")
    if minutes is None:
        log.append("accept_estimate", window=window, estimate_seconds=lost[window]["estimate"])
        return
    if not (np.isfinite(minutes) and 0 <= minutes <= 24 * 60):
        raise ViewerStop("the supplement must be 0 .. 1440 minutes")
    log.append("supplement", window=window, seconds=60.0 * minutes, estimate_seconds=lost[window]["estimate"])


# ----------------------------------------------------------------------------
# display state and drawing data (numpy only)
# ----------------------------------------------------------------------------

SEQUENTIAL = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=np.float64)
DIVERGING = np.array([[33, 102, 172], [146, 197, 222], [225, 225, 225], [244, 165, 130], [178, 24, 43]],
                     dtype=np.float64)
GRAY = (0.70, 0.70, 0.70)
JUDGEMENT = {"TP": (0.0, 0.62, 0.45), "FP": (0.84, 0.37, 0.0), "FN": (0.0, 0.45, 0.70), "TN": GRAY}
GT_COLOR = (0.25, 0.41, 0.88)
POINT_SIZE = {"feature": 5, "positive": 7, "rest": 4, "background": 3}


def colour(values: np.ndarray, lo: float, hi: float, table: np.ndarray, flat: bool) -> np.ndarray:
    """uint8 RGB; values outside the range take the end colours; a flat range is one middle colour."""
    v = np.asarray(values, dtype=np.float64)
    t = np.full(v.shape, 0.5) if flat else np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    x = t * (len(table) - 1)
    grid = np.arange(len(table))
    return np.stack([np.interp(x, grid, table[:, c]) for c in range(3)], axis=-1).round().astype(np.uint8)


def judge(prob: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """Per extracted point and window: positive iff prob > 0.5 (0.5 itself is negative)."""
    p, g = np.asarray(prob) > 0.5, np.asarray(gt).astype(bool)
    return {"TP": p & g, "FP": p & ~g, "FN": ~p & g, "TN": ~p & ~g}


def main_mode(layers: Mapping[str, Any], layer: str) -> str:
    return "pc1" if layers[layer]["pc1"]["status"] != "undefined" else "norm"


class Display:
    """What is shown; every change is logged. `cell_layer` is the layer of the planned cell."""

    def __init__(self, video: Mapping[str, Any], data: Mapping[str, Any], layers: Mapping[str, Any], cell_layer: str
                 ) -> None:
        self.video, self.data, self.layers, self.cell_layer = video, data, layers, cell_layer
        self.layer = cell_layer
        self.window: int | None = None if cell_layer == "sa4" else video["primary_window"]   # None: all windows
        self.left, self.mode = "probability", "norm"
        self.background = True
        self.paused = self.blocked = self.failed = False      # blocked: nothing is drawn any more

    @property
    def set_name(self) -> str:
        return LAYER_SET[self.layer]

    @property
    def deviates(self) -> bool:
        """Outside the planned procedure: another layer, or not the primary window (SA4 has only 'all')."""
        return self.layer != self.cell_layer or (self.layer != "sa4" and self.window != self.video["primary_window"])

    def modes(self) -> list[str]:
        return [m for m in FEATURE_MODES if self.layers[self.layer][m]["status"] != "undefined"]

    def step_mode(self, step: int) -> None:
        modes = self.modes()
        self.mode = modes[(modes.index(self.mode) + step) % len(modes)]

    def step_window(self, step: int) -> None:
        if self.layer != "sa4":
            current = self.video["primary_window"] - step if self.window is None else self.window
            self.window = (current + step) % self.video["windows"]

    def toggle_all(self) -> None:
        if self.layer != "sa4":
            self.window = self.video["primary_window"] if self.window is None else None

    def set_layer(self, layer: str) -> None:
        self.layer = layer
        if layer == "sa4":
            self.window = None
        elif self.window is None:
            self.window = self.video["primary_window"]
        if self.mode not in self.modes():
            self.mode = "norm"

    def next_left(self) -> None:
        self.left = LEFT_MODES[(LEFT_MODES.index(self.left) + 1) % len(LEFT_MODES)]

    def describe(self) -> dict[str, Any]:
        meta = self.layers[self.layer][self.mode]
        return {"layer": self.layer, "shown_window": self.window, "left": self.left, "mode": self.mode,
                "range": [meta["lo"], meta["hi"]], "background": self.background, "deviates": self.deviates}

    def rows(self, set_name: str | None = None) -> np.ndarray:
        arrays = self.data[set_name or self.set_name]
        return np.ones(arrays["gt"].size, bool) if self.window is None else arrays["window"] == self.window

    def actors(self) -> list[dict[str, Any]]:
        """Nothing is drawn while paused or after the cap, so that unseen time is really unseen."""
        if self.paused or self.blocked:
            return []
        a, keep = self.data[self.set_name], self.rows()
        out: list[dict[str, Any]] = []

        def add(panel: int, name: str, mask: np.ndarray, size: str, *, rgb=None, color=None, opacity=1.0, xyz=None):
            if mask.any():
                out.append({"panel": panel, "name": f"{name}_{panel}", "xyz": (a["xyz"] if xyz is None else xyz)[mask],
                            "rgb": None if rgb is None else rgb[mask], "color": color, "opacity": opacity,
                            "size": POINT_SIZE[size]})

        if self.background and self.set_name != "e":
            for panel in (0, 1):
                add(panel, "background", self.rows("e"), "background", color=GRAY, opacity=0.12,
                    xyz=self.data["e"]["xyz"])
        gt = a["gt"].astype(bool)
        if self.left == "probability":
            add(0, "probability", keep, "feature", rgb=colour(a["prob"], 0.0, 1.0, SEQUENTIAL, False))
        elif self.left == "gt":
            add(0, "gt_rest", keep & ~gt, "rest", color=GRAY)
            add(0, "gt_positive", keep & gt, "positive", color=GT_COLOR)
        else:
            for name, mask in judge(a["prob"], gt).items():
                add(0, f"judgement_{name}", keep & mask, "rest" if name == "TN" else "positive", color=JUDGEMENT[name])
        meta = self.layers[self.layer][self.mode]
        values = a[self.mode] if self.mode in ("intensity", "confidence") else a[f"{self.layer}__{self.mode}"]
        add(1, "feature", keep, "feature", rgb=colour(values, meta["lo"], meta["hi"],
                                                     DIVERGING if self.mode in PCS else SEQUENTIAL, meta["flat"]))
        return out

    def texts(self) -> tuple[str, str, str]:
        """(left header, right header, note), ASCII."""
        if self.failed:
            return "STOPPED BY AN ERROR", "see the terminal", "press q; answered cells are saved"
        if self.blocked:
            return "VIEWING CAP REACHED (120 min)", "observation stopped", "press q; answered cells are saved"
        if self.paused:
            return "PAUSED (time not counted)", "press o to resume", ""
        meta = self.layers[self.layer][self.mode]
        shown = "all windows" if self.window is None else f"window {self.window} of 0-{self.video['windows'] - 1}"
        if self.layer == "sa4":
            shown = "all (window unknown)"
        if self.window is None or self.window != self.video["primary_window"]:
            primary = ""
        else:
            primary = " (primary)"
        left_name = {"probability": "P(femur) in the window", "gt": "GT",
                     "judgement": "in-window judgement, P > 0.5 (not the official prediction)"}[self.left]
        left = (f"{self.video['display_id']}  {self.layer}  {shown}{primary}\n{left_name}\n"
                f"points {int(self.rows().sum())}")
        right = f"{self.layer}  {self.mode}"
        if meta["ratio"] is not None:
            right += f"  explained variance {100 * meta['ratio']:.2f}%"
        if meta["status"] == "near_tie":
            right += "\nnear tie: the direction of this axis is unstable"
        right += "\nno variation (one colour)" if meta["flat"] else f"\nrange {meta['lo']:.4g} .. {meta['hi']:.4g}, clipped"
        missing = [f"{pc}: {self.layers[self.layer][pc]['reason']}" for pc in PCS
                   if self.layers[self.layer][pc]["status"] == "undefined"]
        if missing:
            right += "\nundefined  " + ", ".join(missing)
        notes = ["normalized coordinates, not mm. Colour closeness is not bone understanding, importance or cause."]
        if self.window is None:
            notes.append("Overlapping windows: points share coordinates; the visible colour depends on the drawing "
                         "order and hides the others.")
        if self.layer == "stem":
            notes.append("stem = affine map of intensity and confidence only.")
        if self.layer in ("sa2", "sa4"):
            notes.append("Sparse because points were sampled; empty space means not extracted.")
        return left, right, "\n".join(notes)

    def legends(self) -> tuple[list[list[Any]], list[list[Any]]]:
        if self.paused or self.blocked:
            return [], []

        def bar(lo: float, hi: float, table: np.ndarray, flat: bool) -> list[list[Any]]:
            if flat:
                return [["no variation", tuple(table[len(table) // 2] / 255.0)]]
            values = np.linspace(hi, lo, len(table))
            return [[f"{v:.3g}", tuple(float(c) for c in rgb / 255.0)] for v, rgb in zip(values, table[::-1])]

        if self.left == "probability":
            left = bar(0.0, 1.0, SEQUENTIAL, False)
        elif self.left == "gt":
            left = [["GT femur", GT_COLOR], ["other", GRAY]]
        else:
            left = [[name, color] for name, color in JUDGEMENT.items()]
        meta = self.layers[self.layer][self.mode]
        return left, bar(meta["lo"], meta["hi"], DIVERGING if self.mode in PCS else SEQUENTIAL, meta["flat"])


# ----------------------------------------------------------------------------
# one opened window: log + time + display
# ----------------------------------------------------------------------------


class Session:
    """Actions of one opened window. Without a window system the same object is driven by the synthetic checks."""

    def __init__(self, log: ViewLog, display: Display, manifest_sha256: str) -> None:
        self.log, self.display = log, display
        self.error: Exception | None = None
        require_viewing_budget(log.records)
        self.window = 1 + max((r["window"] for r in log.records if r["kind"] == "window_open"), default=0)
        log.append("window_open", window=self.window, manifest_sha256=manifest_sha256,
                   display_id=display.video["display_id"], cell_layer=display.cell_layer, state=display.describe())
        self.closed = False
        self._last_tick = log.clock.mono()

    def seconds(self) -> float:
        return viewing_summary(self.log.records, self.log.clock.mono())["seconds"]

    def check_cap(self) -> bool:
        """True once the cap is reached: the display is emptied and only closing the window is left."""
        if not self.display.blocked and self.seconds() >= CAP_SECONDS:
            self.log.append("cap_reached", window=self.window)
            self.display.blocked = True
        return self.display.blocked

    def act(self, change: Callable[[], None], camera: Any = None) -> None:
        if self.check_cap() or self.display.paused:
            return
        change()
        self.log.append("state", window=self.window, state=self.display.describe(), camera=camera)

    def toggle_pause(self) -> None:
        if self.check_cap():
            return
        self.display.paused = not self.display.paused
        self.log.append("pause" if self.display.paused else "resume", window=self.window)

    def tick(self) -> None:
        if self.check_cap() or self.display.paused:
            return
        now = self.log.clock.mono()
        if now - self._last_tick >= TICK_SECONDS:
            self.log.append("tick", window=self.window)
            self._last_tick = now

    def close(self, camera: Any = None) -> None:
        if not self.closed:
            self.closed = True
            self.check_cap()
            self.log.append("window_close", window=self.window, camera=camera)

    def clock_text(self) -> str:
        used = self.seconds()
        text = f"viewing {used / 60:.0f} min of {CAP_SECONDS // 60}"
        return text + (f"  ** {max(0.0, CAP_SECONDS - used) / 60:.0f} min left **" if used >= WARN_SECONDS else "")


def camera_list(camera_position: Any) -> list[list[float]] | None:
    try:
        return [[round(float(x), 6) for x in part] for part in camera_position]
    except (TypeError, ValueError):
        return None


KEY_HELP = ("m/k feature  g left panel  n/h window  l all/primary  5 decoder 6 sa2 7 sa4 8 stem  u background\n"
            "o pause  r reset  x/y/z view  q close")


def build_plotter(pv, session: Session, *, camera=None, off_screen: bool = False):
    display = session.display
    plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 850), off_screen=off_screen,
                         title=f"S5-19.2 {display.video['display_id']}")
    plotter.set_background("white")
    for panel in (0, 1):                                   # depth peeling is a per-renderer setting
        plotter.subplot(0, panel)
        plotter.enable_depth_peeling()
    xyz = np.concatenate([display.data[s]["xyz"] for s in SET_LAYERS])
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    bounds = [float(v) for pair in zip(lo, hi) for v in pair]    # one frame for all layers, windows and modes
    names: set[str] = set()

    def draw() -> None:
        for name in list(names):
            plotter.remove_actor(name, render=False)
        names.clear()
        for item in display.actors():
            plotter.subplot(0, item["panel"])
            style = {"color": item["color"]} if item["rgb"] is None else {"scalars": item["rgb"], "rgb": True}
            plotter.add_mesh(pv.PolyData(item["xyz"]), opacity=item["opacity"], point_size=item["size"],
                             render_points_as_spheres=False, lighting=False, name=item["name"], reset_camera=False,
                             show_scalar_bar=False, **style)
            names.add(item["name"])
        left, right, note = display.texts()
        for panel, (text, legend) in enumerate(zip((left, right), display.legends())):
            plotter.subplot(0, panel)
            plotter.add_text(text, position="upper_left", font_size=9, color="black", name=f"header_{panel}")
            if legend:
                plotter.add_legend(labels=legend, loc="lower right", size=(0.2, 0.2), bcolor="white", face="circle",
                                   name=f"legend_{panel}")
                names.add(f"legend_{panel}")
        plotter.subplot(0, 0)
        plotter.add_text(KEY_HELP, position="lower_left", font_size=7, color="black", name="keys")
        plotter.add_text(session.clock_text(), position="upper_right", font_size=8, color="black", name="clock")
        plotter.subplot(0, 1)
        plotter.add_text(note or " ", position="lower_left", font_size=7, color="black", name="note")
        plotter.render()

    def guard(fn: Callable[[], None]) -> Callable[[], None]:
        """VTK swallows an exception of a callback: keep it, empty the display, and stop after the window."""
        def run() -> None:
            if session.error is not None:
                return
            try:
                fn()
            except Exception as error:  # noqa: BLE001
                session.error = error
                display.blocked = display.failed = True
            draw()
        return run

    def action(change: Callable[[], None]) -> Callable[[], None]:
        return guard(lambda: session.act(change, camera_list(plotter.camera_position)))

    def view(fn: Callable[[], Any] | None) -> Callable[[], None]:
        def run() -> None:
            if fn is not None:
                fn()
            plotter.reset_camera(bounds=bounds)
            plotter.render()
        return run

    draw()
    plotter.link_views()
    plotter.subplot(0, 0)
    if camera is None:
        plotter.reset_camera(bounds=bounds)
    else:
        plotter.camera_position = camera
    keys = {"m": lambda: display.step_mode(1), "k": lambda: display.step_mode(-1), "g": display.next_left,
            "n": lambda: display.step_window(1), "h": lambda: display.step_window(-1), "l": display.toggle_all,
            "u": lambda: setattr(display, "background", not display.background)}
    for key, layer in zip("5678", ("decoder_final", "sa2", "sa4", "stem")):
        keys[key] = (lambda name: lambda: display.set_layer(name))(layer)
    if plotter.iren is not None:
        for key, change in keys.items():
            plotter.add_key_event(key, action(change))
        plotter.add_key_event("o", guard(session.toggle_pause))
        plotter.add_key_event("r", view(None))
        for key, name in (("x", "view_yz"), ("y", "view_xz"), ("z", "view_xy")):
            plotter.add_key_event(key, view(getattr(plotter, name)))
    return plotter, names, guard, keys


def make_show(pv) -> Callable[..., Any]:
    def show(session: Session, camera: Any) -> Any:
        plotter, _names, guard, _keys = build_plotter(pv, session, camera=camera)
        on_time = guard(session.tick)
        plotter.iren.add_observer("TimerEvent", lambda *_args: on_time())
        plotter.iren.create_timer(TIMER_MS)
        return plotter.show(return_cpos=True)
    return show


# ----------------------------------------------------------------------------
# answers
# ----------------------------------------------------------------------------


def automatic_reasons(display: Display) -> dict[str, str | None]:
    """Questions that cannot be answered from the planned view: a one-colour main mode, or no such point."""
    a = display.data[LAYER_SET[display.cell_layer]]
    keep = np.ones(a["gt"].size, bool) if display.cell_layer == "sa4" else \
        a["window"] == display.video["primary_window"]
    counts = {k: int((m & keep).sum()) for k, m in judge(a["prob"], a["gt"]).items()}
    gt = counts["TP"] + counts["FN"]
    if display.layers[display.cell_layer][main_mode(display.layers, display.cell_layer)]["flat"]:
        return {q: "constant" for q in QUESTIONS}
    return {"o1": None if gt else "no_points", "o2": None if gt and counts["FP"] else "no_points",
            "o3": None if counts["FN"] else "no_points", "o4": None}


def ask_key(ask: Callable[[str], str], prompt: str, allowed: Mapping[str, Any] | Sequence[str]) -> str:
    while True:
        value = ask(prompt).strip().lower()
        if value in allowed:
            return value


def ask_reason(ask: Callable[[str], str]) -> str:
    return UNDECIDABLE_REASONS[ask_key(ask, "  理由 1:点なし 2:色が変動なし 3:重なり 4:その他 > ", UNDECIDABLE_REASONS)]


def ask_answers(ask: Callable[[str], str], display: Display) -> dict[str, Any]:
    layer = display.cell_layer
    main = main_mode(display.layers, layer)
    print(f"--- {display.video['display_id']} {layer}：主回答は {main} だけで答える")
    automatic = automatic_reasons(display)
    answers = {}
    for q, text in QUESTIONS.items():
        if automatic[q]:
            print(f"{q} {text}\n  → 判断不能（自動：{automatic[q]}）")
            answers[q] = {"answer": "undecidable", "reason": automatic[q]}
            continue
        value = ANSWERS[ask_key(ask, f"{q} {text}\n  y:はい p:一部 n:いいえ u:判断不能 > ", ANSWERS)]
        answers[q] = {"answer": value, "reason": ask_reason(ask) if value == "undecidable" else None}
    support = {}
    for mode in SUPPORT_MODES:
        meta = display.layers[layer][mode]
        if mode == main:
            support[mode] = {"answer": "not_applicable", "reason": "main_mode"}
        elif meta["status"] == "undefined":
            support[mode] = {"answer": "not_applicable", "reason": "undefined"}
        elif answers["o1"]["answer"] == "undecidable":
            support[mode] = {"answer": "undecidable", "reason": answers["o1"]["reason"]}
        elif meta["flat"]:
            support[mode] = {"answer": "undecidable", "reason": "constant"}
        else:
            value = SUPPORT_ANSWERS[ask_key(ask, f"補助 {mode}：o1の答えは {main} と s:同じ d:違う u:判断不能 > ",
                                            SUPPORT_ANSWERS)]
            support[mode] = {"answer": value, "reason": ask_reason(ask) if value == "undecidable" else None}
    return {"main_mode": main, "answers": answers, "support": support, "memo": ask("メモ（任意、private）> ").strip()}


def check_answer(record: Mapping[str, Any], layers: Mapping[str, Any]) -> None:
    """The stored answer follows the plan; used by the viewer before saving and by `summarize`."""
    layer = record["layer"]
    ok = layer in LAYER_ORDER and record["main_mode"] == main_mode(layers, layer) \
        and set(record["answers"]) == set(QUESTIONS) and set(record["support"]) == set(SUPPORT_MODES)
    reasons = set(UNDECIDABLE_REASONS.values())
    for a in record["answers"].values() if ok else ():
        ok &= a["answer"] in ANSWERS.values() and \
            (a["reason"] in reasons if a["answer"] == "undecidable" else a["reason"] is None)
    for mode, a in record["support"].items() if ok else ():
        excluded = "main_mode" if mode == record["main_mode"] else \
            "undefined" if layers[layer][mode]["status"] == "undefined" else None
        if excluded:
            ok &= a == {"answer": "not_applicable", "reason": excluded}
        else:
            ok &= a["answer"] in SUPPORT_ANSWERS.values() and \
                (a["reason"] in reasons if a["answer"] == "undecidable" else a["reason"] is None)
            if record["answers"]["o1"]["answer"] == "undecidable":
                ok &= a["answer"] == "undecidable"
    if not ok:
        raise ViewerStop("an answer record differs from the plan")


def answered_cells(records: Sequence[Mapping[str, Any]], manifest_sha256: str) -> dict[tuple[str, str], Any]:
    out: dict[tuple[str, str], Any] = {}
    for r in records:
        if r["kind"] == "answer" and r["manifest_sha256"] == manifest_sha256:
            key = (r["display_id"], r["layer"])
            if key in out:
                raise ViewerStop("a cell was answered twice")
            out[key] = r
    return out


def exploration_views(records: Sequence[Mapping[str, Any]], manifest_sha256: str) -> set[tuple[int, str, Any]]:
    """(opened window, layer, shown window) outside the planned procedure."""
    mine = {r["window"] for r in records if r["kind"] == "window_open" and r["manifest_sha256"] == manifest_sha256}
    return {(r["window"], r["state"]["layer"], r["state"]["shown_window"]) for r in records
            if r["kind"] == "state" and r["window"] in mine and r["state"]["deviates"]}


def run_cells(manifest: Mapping[str, Any], data: Mapping[str, Any], manifest_sha256: str, log: ViewLog, *,
              show: Callable[[Session, Any], Any], ask: Callable[[str], str]) -> int:
    """The 12 cells in the fixed order; answered cells are skipped, an unanswered one stays 'not done'."""
    done = answered_cells(log.records, manifest_sha256)
    for video in manifest["videos"]:
        camera = None
        for layer in LAYER_ORDER:
            if (video["display_id"], layer) in done:
                continue
            while True:
                display = Display(video, data[video["display_id"]], manifest["layers"], layer)
                session = Session(log, display, manifest_sha256)
                print(f"=== {video['display_id']} {layer}（窓 {session.window}）。見終えたら窓を q で閉じる")
                try:
                    camera = show(session, camera)
                finally:
                    session.close(camera_list(camera))
                if session.error is not None:
                    raise ViewerStop(f"the window stopped with {session.error.__class__.__name__}") from session.error
                explored = {v for v in exploration_views(log.records, manifest_sha256) if v[0] == session.window}
                if explored:
                    note = ask(f"手順にない表示が{len(explored)}件ある（例外探索）。理由（private）> ").strip()
                    log.append("exploration_note", window=session.window, manifest_sha256=manifest_sha256, note=note)
                if display.blocked:
                    raise ViewerStop("the viewing cap (120 min) is reached; this cell and the rest stay 'not done'")
                choice = ask_key(ask, "a:回答する v:もう一度見る e:終了（この組は未実施のまま） > ", "ave")
                if choice == "e":
                    return len(answered_cells(log.records, manifest_sha256))
                if choice == "v":
                    continue
                record = {"display_id": video["display_id"], "layer": layer, **ask_answers(ask, display)}
                check_answer(record, manifest["layers"])
                if ask_key(ask, "保存する？ y / n（nなら見直しから） > ", "yn") == "y":
                    log.append("answer", manifest_sha256=manifest_sha256, **record)
                    break
    return len(answered_cells(log.records, manifest_sha256))


# ----------------------------------------------------------------------------
# synthetic view data
# ----------------------------------------------------------------------------


def make_synthetic(view_dir: Path, *, windows: int = 10, per_window: int = 4096, seed: int = 1) -> str:
    """A made-up shaft in noise; no real data. One undefined, one near-tie and one flat mode are included."""
    rng = np.random.default_rng(seed)

    def mode(lo: float, hi: float, ratio=None, status="shown", reason=None, flat=False) -> dict[str, Any]:
        return {"status": status, "reason": reason, "ratio": ratio, "flat": flat, "lo": lo, "hi": hi}

    layers = {}
    for layer in LAYER_ORDER:
        layers[layer] = {"norm": mode(0.0, 4.0), "pc1": mode(-3.0, 3.0, 0.5), "pc2": mode(-3.0, 3.0, 0.2),
                         "pc3": mode(-3.0, 3.0, 0.1), "intensity": mode(0.0, 1.0), "confidence": mode(0.0, 1.0)}
    layers["stem"]["pc3"] = mode(0.0, 0.0, 0.0, "undefined", "rank_limit")
    layers["sa4"]["pc2"]["status"] = layers["sa4"]["pc3"]["status"] = "near_tie"
    layers["sa4"]["confidence"] = mode(0.5, 0.5, flat=True)
    videos = []
    for v in range(1, N_VIDEOS + 1):
        sets = {}
        for set_name in SET_LAYERS:
            n = 40 * windows if set_name == "e_sa4" else per_window * windows
            window = np.repeat(np.arange(windows), n // windows)
            xyz = rng.uniform(-0.6, 0.6, size=(n, 3))
            gt = rng.random(n) < 0.05
            xyz[gt] = np.stack([rng.uniform(-0.5, 0.5, gt.sum()), 0.1 * v + rng.normal(0, 0.02, gt.sum()),
                                rng.normal(0, 0.02, gt.sum())], axis=1)
            prob = np.clip(0.2 + 0.5 * gt + rng.normal(0, 0.15, n), 0, 1)
            arrays = {"xyz": xyz, "gt": gt, "gt_frame": np.ones(n, bool),
                      "window": np.full(n, -1) if set_name == "e_sa4" else window, "prob": prob,
                      "intensity": rng.random(n), "confidence": np.full(n, 0.5) if set_name == "e_sa4" else rng.random(n)}
            for layer in SET_LAYERS[set_name]:
                arrays[f"{layer}__norm"] = 2 + xyz[:, 0] + rng.normal(0, 0.3, n)
                for i, pc in enumerate(PCS):
                    if layers[layer][pc]["status"] != "undefined":
                        arrays[f"{layer}__{pc}"] = 3 * xyz[:, i] + (1.5 * gt if i == 0 else 0) + rng.normal(0, 0.3, n)
            sets[set_name] = {k: np.asarray(a).astype(expected_arrays(set_name, layers)[k][0])
                              for k, a in arrays.items()}
        videos.append({"display_id": f"v{v}", "windows": windows, "primary_window": 3, "sets": sets})
    return write_view(view_dir, build_view(videos, layers, synthetic=True))


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------


def print_status(log: ViewLog, manifest_sha256: str) -> None:
    s = viewing_summary(log.records)
    print(f"cells answered: {len(answered_cells(log.records, manifest_sha256))} of {N_VIDEOS * len(LAYER_ORDER)}")
    print(f"viewing time: {s['seconds'] / 60:.1f} min of {CAP_SECONDS // 60} "
          f"(estimated ends {s['estimated']}, supplemented {s['supplemented']}, to be resolved {s['unresolved'] or 'none'})")
    print(f"log sha256 {sha256_bytes(log.path.read_bytes())}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view_dir")
    parser.add_argument("--manifest_sha256")
    parser.add_argument("--log_dir")
    parser.add_argument("--make_synthetic", metavar="NEW_DIR")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--supplement_minutes", metavar="WINDOW=MIN")
    parser.add_argument("--accept_estimate", metavar="WINDOW", type=int)
    parser.add_argument("--recover_tail", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.make_synthetic:
        print(f"synthetic view data written; manifest sha256 {make_synthetic(Path(args.make_synthetic))}")
        return 0
    if not (args.view_dir and args.manifest_sha256 and args.log_dir):
        parser.error("--view_dir, --manifest_sha256 and --log_dir are required")
    log = None
    try:
        manifest, data = verify_view(Path(args.view_dir), args.manifest_sha256)
        print(f"view data verified: {len(manifest['videos'])} videos, synthetic {manifest['synthetic']}")
        if args.recover_tail:
            print(f"recovered: {recover_tail(Path(args.log_dir))} bytes of a cut-off line set aside")
            return 0
        log = ViewLog(Path(args.log_dir))
        if args.supplement_minutes is not None:
            window, _, minutes = args.supplement_minutes.partition("=")
            try:
                values = int(window), float(minutes)
            except ValueError as error:
                raise ViewerStop("--supplement_minutes takes WINDOW=MIN") from error
            fix_lost_window(log, *values)
        elif args.accept_estimate is not None:
            fix_lost_window(log, args.accept_estimate, None)
        elif not args.status:
            require_viewing_budget(log.records)
            import pyvista as pv
            print(f"pyvista {pv.__version__}, numpy {np.__version__}, pid {os.getpid()}")
            run_cells(manifest, data, args.manifest_sha256, log, show=make_show(pv), ask=input)
        print_status(log, args.manifest_sha256)
        return 0
    except ViewerStop as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("interrupted: saved answers are kept; the current cell stays 'not done'", file=sys.stderr)
        return 130
    finally:
        if log is not None:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
