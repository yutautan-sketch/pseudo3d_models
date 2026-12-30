#!/usr/bin/env python3
"""S5-19.2: display packages for browse_stage5_results.py (web viewer plan v3). CPU only; no inference, no GPU.

    python prepare_stage5_browse_data.py features    --npz <D2 NPZ>
    python prepare_stage5_browse_data.py predictions --run_root_m1 <dir> --run_root_memo <dir>

features      the saved D2 features of C0 / seed 42 / epoch 10 on the 18 validation videos. The rows of E are derived
              again from the teacher H5 (same windows, seed, split and purpose codes, order and preprocessing as
              d2-extract) and compared by value; the three videos of the earlier package must come out the same.
              Fixes the anonymous video numbers once and keeps the mapping in local_only.
predictions   the saved validation predictions of C0 / C1-1 x seed 42 / 100 / 200 x epoch 5 / 10 / 20, chained to the
              pins by hash. Needs the finished features package and uses its video numbers.

Everything is written under one fixed private directory (Inputs.root); each command has two attempts at most, the
second only with --second_attempt after the approval of plan 8.1. Only the files of plan 3.2 may be opened: the guard
below refuses any other file, and a checkpoint always. A checkpoint hash is compared between records only; whether the
checkpoint file itself is unchanged is not checked and not claimed. The console never shows a path, a name or a
traceback; the details of a failure are in <root>/logs.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import secrets
import signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

import analyze_stage5_s5_19_p1 as an
import browse_stage5_results as bw
import diagnose_stage5_s5_19_p1 as diag
import evaluate_stage5_geometry as geo
import prepare_stage5_s5_19_2_view as prep
import view_stage5_s5_19_2 as oldview
from stage5.evaluation import provenance as prov
from stage5.s519 import evaluation_records as er
from stage5.s519p1 import diag as dg
from stage5.utils import geometry_inputs as gi
from stage5.utils.feature_normalization import normalize_uint8_feature, normalize_xyz
from stage5.utils.frame_windows import generate_frame_order_windows, point_indices_for_window
from stage5.utils.h5_io import load_stage5_pointcloud_h5
from stage5.utils.label_policy import apply_bbox_noncontour_label_policy
from stage5.utils.split_contract import DEFAULT_PINS_PATH, Pins
from stage5.utils.split_identity import ArtifactCoverage

STAGE5_DIR = Path(__file__).resolve().parent
WORK = Path("/mnt/data/3d_projects")
COMMANDS = ("features", "predictions")
MAX_ATTEMPTS = 2
VIDEO_SEED = 20261230                      # anonymous numbers: one permutation of the validation order
WINDOW = {"window_size_frames": 16, "window_stride_frames": 8, "include_tail_window": True}

# Fixed before any real run (report 16.3 W2-B).
JOIN_TOLERANCE = 1e-6                      # xyz, intensity, confidence of the E rows
NEAREST_TOLERANCE = 2e-6                   # SA2 / SA4 rows: distance to the nearest point of the same video
RANGE_RELATIVE = 1e-6                      # colour ranges and explained ratios: 1e-6 * max(1, |old|)
VALUE_OF_RANGE = 1e-4                      # norm / PC: 1e-4 * colour range width ...
VALUE_RELATIVE = 1e-6                      # ... or 1e-6 * max(1, largest |old|) if that is larger (flat ranges)


class ConvertStop(RuntimeError):
    """A check failed; no package is kept. The message never holds a path or a name."""


class TimeUp(ConvertStop):
    """The wall limit of one conversion."""


@dataclass(frozen=True)
class Inputs:
    """The approved locations. The command line sets only the NPZ and the run roots; the checks build their own."""

    root: Path = WORK / "stage5_private_work/s5_19_2_web"
    split_manifest: str = geo.DEFAULT_MANIFEST
    split_contract_pins: str | None = None
    train_core_list: Path = WORK / "stage5_splits/s5_16_step0_bprime/train_core_144.txt"
    validation_list: Path = WORK / "stage5_splits/s5_16_step0_bprime/validation_18.txt"
    train_sanity_list: Path = WORK / ("stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed"
                                      "_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt")
    npz: Path | None = None
    contract: prep.Contract = field(default_factory=prep.Contract)
    extract_json: Path = prep.EXTRACT_JSON
    probe_json: Path = prep.PROBE_JSON
    old_run: Path = WORK / "stage5_private_work/s5_19_2/run_01"
    old_manifest_prefix: str = "8628918f7d50"
    pins: Path = STAGE5_DIR / "checks/real_h5/s5_19_p1_pins.json"
    pins_sha256: str = "6440ca53cad429198088ee4eaf3d296ea21a67e770a38edbaa864d1d29d61577"
    run_root_m1: Path | None = None
    run_root_memo: Path | None = None
    synthetic: bool = False
    package_limit: int = bw.PACKAGE_LIMIT             # both packages, manifests included
    root_limit: int = 1_500_000_000                   # everything under root: packages, logs, leftovers
    manifest_allowance: int = 1_000_000               # planned bytes of a manifest and the private records
    wall_seconds: float = 180.0


# ----------------------------------------------------------------------------
# read guard (plan 3.2)
# ----------------------------------------------------------------------------


class ReadGuard:
    """While active, Python's own `open` reaches only the programs, the private root and the listed inputs.

    HDF5 opens files in C and is not seen here; the only H5 calls below take a path of the validation list after
    `allow` and `h5` have checked it.
    """

    def __init__(self) -> None:
        self.active = False
        self.exempt: tuple[str, ...] = ()
        self.repository = ""
        self.allowed: set[str] = set()
        self.opened: set[str] = set()
        sys.addaudithook(self._hook)

    @staticmethod
    def _real(path: Any) -> str:
        return os.path.realpath(os.fsdecode(path))

    def start(self, root: Path) -> None:
        self.repository = self._real(STAGE5_DIR.parent) + "/"
        places = [sys.prefix, sys.base_prefix, "/usr", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev", root,
                  *(p for p in sys.path if p and os.path.isdir(p)
                    and not (self._real(p) + "/").startswith(self.repository))]
        self.exempt = tuple(p + "/" for p in {self._real(p) for p in places} if p != "/")
        self.allowed, self.opened, self.active = set(), set(), True

    def stop(self) -> None:
        self.active = False

    def allow(self, *paths: Any) -> None:
        self.allowed |= {self._real(p) for p in paths}

    def h5(self, path: Path) -> Path:
        if self._real(path) not in self.allowed:
            raise ConvertStop("an H5 outside the approved inputs was requested")
        self.opened.add(self._real(path))
        return path

    def _hook(self, event: str, args: tuple[Any, ...]) -> None:
        if event != "open" or not self.active or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = self._real(args[0])
        if path.endswith((".pt", ".pth")):
            raise ConvertStop("a checkpoint was about to be opened")
        if path in self.allowed:
            self.opened.add(path)
        elif not path.startswith(self.exempt) \
                and not (path.startswith(self.repository) and path.endswith((".py", ".pyc"))):
            raise ConvertStop("a file outside the approved inputs was about to be opened")


GUARD = ReadGuard()


# ----------------------------------------------------------------------------
# attempts, capacity, private files
# ----------------------------------------------------------------------------


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ledger(root: Path) -> list[dict[str, Any]]:
    path = root / "attempts.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def record(root: Path, **entry: Any) -> None:
    fd = os.open(root / "attempts.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write((json.dumps({**entry, "utc": utc()}) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())


def start_attempt(root: Path, command: str, second: bool) -> int:
    number = 1 + sum(1 for r in ledger(root) if r["command"] == command and r["event"] == "start")
    if number > MAX_ATTEMPTS:
        raise ConvertStop("both attempts of this command are used")
    if (number == 2) != second:
        raise ConvertStop("a second attempt needs --second_attempt, after the approval of plan 8.1" if number == 2
                          else "--second_attempt is given but there is no first attempt")
    record(root, command=command, attempt=number, event="start")
    return number


def used_bytes(root: Path) -> int:
    return sum(p.lstat().st_size for p in Path(root).rglob("*") if not p.is_dir() or p.is_symlink())


def check_capacity(inputs: Inputs, planned: int, packages: Sequence[Path] = ()) -> None:
    """Before writing: `packages` are the finished ones that go to the Mac together with the planned one."""
    planned += inputs.manifest_allowance
    if planned + sum(used_bytes(p) for p in packages) > inputs.package_limit:
        raise ConvertStop("the packages would exceed 1 GB")
    if used_bytes(inputs.root) + planned > inputs.root_limit:
        raise ConvertStop("the private directory would exceed 1.5 GB; nothing is deleted without the user")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------
# validation videos
# ----------------------------------------------------------------------------


def load_context(inputs: Inputs) -> geo.Context:
    GUARD.allow(inputs.split_contract_pins or DEFAULT_PINS_PATH)
    pins = Pins.load(inputs.split_contract_pins)
    GUARD.allow( pins.get("seal_registry").path, pins.get(inputs.split_manifest).path,
                inputs.train_core_list, inputs.validation_list, inputs.train_sanity_list)
    args = argparse.Namespace(split_manifest=inputs.split_manifest, split_contract_pins=inputs.split_contract_pins,
                              train_core_list=str(inputs.train_core_list), validation_list=str(inputs.validation_list),
                              train_sanity_list=str(inputs.train_sanity_list))
    ctx = geo.load_context(args, coverage_path=None)
    geo.guard(ctx, ctx.validation, geo.PURPOSE_PRED)              # seal and allow-list, before any H5 is opened
    if len(ctx.validation) != inputs.contract.videos:
        raise ConvertStop("the number of validation videos differs from the contract")
    GUARD.allow(*ctx.validation)
    return ctx


def point_state(label: np.ndarray, valid: np.ndarray) -> np.ndarray:
    supervised = valid & (label != -1)
    state = np.full(label.size, bw.STATE_IGNORE, dtype=np.uint8)
    state[supervised & (label == 1)] = bw.STATE_GT
    state[supervised & (label != 1)] = bw.STATE_BACKGROUND
    return state


def frame_u2(frame: np.ndarray) -> np.ndarray:
    if frame.size == 0 or frame.min() < 0 or frame.max() > np.iinfo(np.uint16).max:
        raise ConvertStop("a frame number does not fit into 16 bits")
    out = frame.astype("<u2")
    if not np.array_equal(out.astype(np.int64), frame.astype(np.int64)):
        raise ConvertStop("the frame numbers change in 16 bits")
    return out


def point_hashes(xyz: np.ndarray, frame: np.ndarray, state: np.ndarray) -> dict[str, str]:
    return {name: bw.sha256(np.ascontiguousarray(a).astype(dtype).tobytes())
            for name, a, dtype in (("xyz", xyz, "<f4"), ("frame", frame, "<u2"), ("state", state, "|u1"))}


def features_video(path: Path) -> dict[str, np.ndarray]:
    """What Pseudo3DPointCloudDataset (S5-19 settings) makes of one video before it cuts the windows."""
    data = load_stage5_pointcloud_h5(GUARD.h5(path))
    label, valid, _ = apply_bbox_noncontour_label_policy(
        "bbox_noncontour_ignore", point_label=data["point_label"], valid_mask=data["valid_mask"])
    return {"xyz": normalize_xyz(data["points"].astype(np.float32)), "label": label.astype(np.int64),
            "intensity": normalize_uint8_feature(data["intensity"]), "confidence": data["confidence"].astype(np.float32),
            "valid": valid.astype(bool), "frame": data["frame_order"].astype(np.int64)}


# ----------------------------------------------------------------------------
# features: the join by value (plan 4)
# ----------------------------------------------------------------------------


def derived_rows(video: Mapping[str, np.ndarray], h5_index: int, cap: int) -> list[np.ndarray]:
    """The E rows of d2-extract, one array of original point numbers per non-empty window, in window_id order."""
    supervised = video["valid"] & (video["label"] != -1)
    out = []
    for window in generate_frame_order_windows(video["frame"], **WINDOW):
        index = point_indices_for_window(video["frame"], window)
        if index.size == 0:
            continue                                              # skipped by the Dataset; window_id is not renumbered
        rng = dg.window_rng(dg.DIAG_SEED, diag.SPLIT_CODE["validation"], h5_index, window.window_id,
                            diag.PURPOSE_CODE["E"])
        out.append(index[dg.uniform_indices(np.flatnonzero(supervised[index]), cap, rng)])
    return out


def same_rows(video: Mapping[str, np.ndarray], rows: np.ndarray, gt_frames: np.ndarray, data: Mapping[str, np.ndarray],
              keep: np.ndarray) -> None:
    expected = np.concatenate([video["xyz"], video["intensity"][:, None], video["confidence"][:, None]], axis=1)[rows]
    saved = data["E__input"][keep]
    if saved.shape != expected.shape:
        raise ConvertStop("a video has another number of extracted points than its teacher data give")
    if np.max(np.abs(saved.astype(np.float64) - expected.astype(np.float64))) > JOIN_TOLERANCE:
        raise ConvertStop("the extracted points are not the points of this video (coordinates or inputs differ)")
    if not np.array_equal(data["E__positive"][keep], video["label"][rows] == 1) \
            or not np.array_equal(data["E__gt_frame"][keep], np.isin(video["frame"][rows], gt_frames)):
        raise ConvertStop("the GT of the extracted points differs from the teacher data")


def near_some_point(cloud: np.ndarray, points: np.ndarray) -> bool:
    from scipy.spatial import cKDTree

    distance, _ = cKDTree(cloud.astype(np.float64)).query(points.astype(np.float64), k=1)
    return bool(distance.max() <= NEAREST_TOLERANCE)


def join_videos(ctx: geo.Context, data: Mapping[str, np.ndarray], block_group: np.ndarray, contract: prep.Contract
                ) -> list[dict[str, Any]]:
    """Every row of E against the teacher H5, video by video; returns the private facts of each video."""
    facts = []
    for ordinal, path in enumerate(ctx.validation):
        video = features_video(path)
        rows = derived_rows(video, ordinal, contract.cap)
        if len(rows) != int((block_group == ordinal).sum()) or any(r.size != contract.cap for r in rows):
            raise ConvertStop("the windows of a video differ from the extracted ones")
        supervised = video["valid"] & (video["label"] != -1)
        gt_frames = np.unique(video["frame"][supervised & (video["label"] == 1)])
        same_rows(video, np.concatenate(rows), gt_frames, data, data["E__group"] == ordinal)
        for prefix in ("E_sa2", "E_sa4"):                          # auxiliary: same video and frame, no point numbers
            if not near_some_point(video["xyz"], data[f"{prefix}__input"][data[f"{prefix}__group"] == ordinal, :3]):
                raise ConvertStop("an SA2 / SA4 point has no point of its video at the same place")
        state, frame = point_state(video["label"], video["valid"]), frame_u2(video["frame"])
        facts.append({"ordinal": ordinal, "identity": ctx.identity_of[str(path)], "points": int(state.size),
                      "sha256": point_hashes(video["xyz"], frame, state)})
    return facts


def close(new: Any, old: Any, relative: float) -> bool:
    if new is None or old is None:
        return new is old
    return abs(new - old) <= relative * max(1.0, abs(old))


def compare_old(inputs: Inputs, videos: Sequence[Mapping[str, Any]], layers: Mapping[str, Any]) -> None:
    """The three videos of the earlier display package, found through its private mapping."""
    view, mapping_path = inputs.old_run / "transfer", inputs.old_run / "local_only" / "mapping.json"
    GUARD.allow(view / oldview.MANIFEST_NAME, mapping_path)
    digest = sha256_file(view / oldview.MANIFEST_NAME)
    if not digest.startswith(inputs.old_manifest_prefix):
        raise ConvertStop("the earlier package is not the recorded one")
    GUARD.allow(*(view / f"v{i}_{s}.npz" for i in range(1, oldview.N_VIDEOS + 1) for s in oldview.SET_LAYERS))
    manifest, old = oldview.verify_view(view, digest)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if mapping["npz_sha256"] != inputs.contract.npz_sha256:
        raise ConvertStop("the earlier package was made from another NPZ")
    for layer, modes in manifest["layers"].items():
        for mode, m in modes.items():
            n = layers[layer][mode]
            if any(n[k] != m[k] for k in ("status", "reason", "flat")) \
                    or not all(close(n[k], m[k], RANGE_RELATIVE) for k in ("lo", "hi", "ratio")):
                raise ConvertStop("a colour range or component differs from the earlier package")
    for display_id, sets in old.items():
        new = videos[mapping["display_ids"][display_id]["video_ordinal"]]["sets"]
        for set_name, arrays in sets.items():
            if set(arrays) != set(new[set_name]):
                raise ConvertStop("the columns differ from the earlier package")
            for name, a in arrays.items():
                b = new[set_name][name]
                if a.shape != b.shape:
                    raise ConvertStop("the number of points differs from the earlier package")
                layer, _, mode = name.partition("__")
                if not mode:                                      # xyz, gt, gt_frame, window, prob, intensity, confidence
                    same = np.array_equal(a, b)
                else:
                    m = manifest["layers"][layer][mode]
                    limit = max(VALUE_OF_RANGE * (m["hi"] - m["lo"]), VALUE_RELATIVE * max(1.0, float(np.abs(a).max())))
                    same = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) <= limit
                if not same:
                    raise ConvertStop("a value differs from the earlier package")


def video_numbers(count: int) -> list[str]:
    """ordinal in the validation list -> vNN."""
    order = np.random.default_rng(VIDEO_SEED).permutation(count)
    out = [""] * count
    for position, ordinal in enumerate(order):
        out[int(ordinal)] = f"v{position + 1:02d}"
    return out


def convert_features(inputs: Inputs) -> Path:
    contract, deadline = inputs.contract, prep.Deadline(inputs.wall_seconds)
    GUARD.allow(inputs.npz, inputs.extract_json, inputs.probe_json)
    extract = prep.load_reference(inputs.extract_json, contract.extract_sha256)
    probe = prep.load_reference(inputs.probe_json, contract.probe_sha256)
    ctx = load_context(inputs)
    data = prep.load_npz(inputs.npz, contract, deadline)
    prep.check_columns(data, contract)
    prep.check_references(data, extract, probe, contract)
    block_group, block_local = prep.window_structure(data, contract)
    prep.head_ap_check(data, probe, contract)
    facts = join_videos(ctx, data, block_group, contract)
    everything = prep.Selection(groups=tuple(range(contract.videos)), skipped=0, primary=(0,) * contract.videos,
                                windows=tuple(int((block_group == g).sum()) for g in range(contract.videos)))
    videos, layers, _private = prep.compute(data, block_group, block_local, everything, contract, deadline)
    del data
    compare_old(inputs, videos, layers)

    planned = sum(bw.row_bytes("features", s, layers) * int(v["sets"][s]["gt"].size)
                  for v in videos for s in bw.sets_of("features"))
    check_capacity(inputs, planned)
    numbers = video_numbers(contract.videos)
    mapping = {"salt": secrets.token_hex(32), "npz_sha256": contract.npz_sha256, "numpy": np.__version__,
               "videos": {numbers[f["ordinal"]]: f for f in facts}}
    blob = (json.dumps(mapping, indent=1, allow_nan=False) + "\n").encode()
    link = bw.sha256(blob)
    local = bw.private_dir(inputs.root / "local_only") / f"mapping_{link[:12]}.json"
    writer = bw.PackageWriter(inputs.root, "features", synthetic=inputs.synthetic, link=link, layers=layers)
    try:
        for ordinal, video in enumerate(videos):
            for set_name, arrays in video["sets"].items():
                layout = bw.expected_arrays("features", set_name, layers)
                named = {("state" if k == "gt" else k): a for k, a in arrays.items()}
                writer.add(numbers[ordinal], set_name, {k: a.astype(layout[k][0], copy=False) for k, a in named.items()},
                           windows=video["windows"])
        bw.write_exclusive(local, blob)
        return writer.finish()
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)                   # the clean-up itself is not interrupted
        writer.abort()
        local.unlink(missing_ok=True)
        raise


# ----------------------------------------------------------------------------
# predictions
# ----------------------------------------------------------------------------


@dataclass
class Condition:
    """One of the 18 fixed conditions after its records are verified."""

    id: str
    ctx: geo.Context                  # with this evaluation's generation coverage
    run: geo.EvaluationRun
    predictions: dict[str, str]       # file name -> SHA-256 listed in the epoch manifest


def checked(path: Path, digest: Any, what: str) -> Path:
    GUARD.allow(path)
    if not path.is_file() or sha256_file(path) != digest:
        raise ConvertStop(f"{what} is missing or differs from its recorded hash")
    return path


def verify_condition(inputs: Inputs, ctx: geo.Context, target: an.Target, run_dir: Path) -> Condition:
    """pins -> epoch manifest -> evaluation records, validation only. The checkpoint file is not opened."""
    path = run_dir / "manifests" / f"epoch_{target.epoch:04d}_complete.json"
    manifest = json.loads(checked(path, target.manifest_sha256, "an epoch manifest").read_text(encoding="utf-8"))
    if (manifest.get("checkpoint") or {}).get("sha256") != target.checkpoint_sha256:
        raise ConvertStop("an epoch manifest names another checkpoint than the pins")
    relative = f"epochs/epoch_{target.epoch:04d}/evaluation/"
    listed = {k[len(relative):]: v for k, v in ((manifest.get("files") or {}).get("permanent") or {}).items()
              if k.startswith(relative)}
    directory = run_dir / relative
    path = checked(directory / prov.EVALUATION_PROVENANCE_NAME, listed.get(prov.EVALUATION_PROVENANCE_NAME),
                   "an evaluation record")
    rec = json.loads(path.read_text(encoding="utf-8"))
    run, checkpoint = rec.get("run") or {}, rec.get("checkpoint") or {}
    if rec.get("schema") != er.EVALUATION_SCHEMA or rec.get("label") != target.label \
            or rec.get("collection") != er.COLLECTION_WITH_SANITY or rec.get("generation") != "training_retained" \
            or rec.get("producer") != er.GENERATIONS["training_retained"] or rec.get("window") != er.WINDOW \
            or (run.get("preset"), run.get("run_seed")) != (target.preset, target.seed) \
            or (checkpoint.get("epoch"), checkpoint.get("sha256")) != (target.epoch, target.checkpoint_sha256):
        raise ConvertStop("an evaluation record belongs to another label, run, epoch, checkpoint or window")
    geo._check_s519_record_roles(ctx, rec, er.COLLECTION_WITH_SANITY)
    coverage = checked(directory / prov.EVALUATION_COVERAGE_NAME, rec.get("coverage_sha256"), "a coverage record")
    files = []
    for name in ("summary.json", "h5_metrics.csv"):
        if (rec.get("artifacts_sha256") or {}).get(name) != listed.get(name):
            raise ConvertStop("the evaluation record and the epoch manifest list different files")
        files.append(checked(directory / name, listed.get(name), "an evaluation table"))
    lctx = dataclasses.replace(ctx, contract=dataclasses.replace(
        ctx.contract, coverage=ArtifactCoverage.from_json(coverage)))
    geo.guard(lctx, files, geo.PURPOSE_RUN_ARTIFACT)

    expected = ctx.allow[geo.PURPOSE_PRED]
    summary = gi.read_summary_json(files[0])
    names = [gi.single_identity(Path(p).name, what="a listed video") for p in summary["validation_files"]]
    window = (int(summary["window_size_frames"]), int(summary["window_stride_frames"]),
              bool(summary["include_tail_window"]))
    if len(set(names)) != len(names) or set(names) != expected or int(summary["checkpoint_epoch"]) != target.epoch \
            or Path(summary["checkpoint"]).name != checkpoint.get("file_name") or window != geo.EXPECTED_WINDOW:
        raise ConvertStop("an evaluation summary has other videos, another epoch, checkpoint or window")
    rows: dict[tuple[str, str], dict[str, str]] = {}
    for row in gi.read_h5_metrics_rows(files[1]):
        if row["split"] != "validation":
            continue                                              # train_sanity: neither used nor opened
        identity = gi.single_identity(Path(row["h5_path"]).name, what="a table row")
        if identity not in expected or ("validation", identity) in rows or row.get("video_status") != er.VIDEO_PREDICTED:
            raise ConvertStop("an evaluation table has an unknown, repeated or unpredicted video")
        rows[("validation", identity)] = row
    if {i for _s, i in rows} != expected:
        raise ConvertStop("an evaluation table lacks a validation video")
    prefix = "predictions/validation/"
    predictions = {k[len(prefix):]: v for k, v in (rec.get("predictions_sha256") or {}).items() if k.startswith(prefix)}
    if len(predictions) != len(expected) or any(listed.get(prefix + k) != v for k, v in predictions.items()):
        raise ConvertStop("the evaluation record and the epoch manifest list different predictions")
    evaluation = geo.EvaluationRun(target.label, directory, summary, rows, {"checkpoint": "not_read"})
    return Condition(target.label, lctx, evaluation, predictions)


def verified_conditions(inputs: Inputs, ctx: geo.Context) -> list[Condition]:
    checked(inputs.pins, inputs.pins_sha256, "the pins file")
    pins, targets = an.load_pins(inputs.pins)
    fixed = {t.label: t for t in targets if t.kind == "fixed"}
    if set(fixed) != {c["id"] for c in bw.CONDITIONS}:
        raise ConvertStop("the pins do not hold exactly the 18 approved conditions")
    args = argparse.Namespace(run_root_m1=str(inputs.run_root_m1), run_root_memo=str(inputs.run_root_memo))
    return [verify_condition(inputs, ctx, fixed[c["id"]], an.run_root(args, pins, fixed[c["id"]].run_name))
            for c in bw.CONDITIONS]


def finished_features(inputs: Inputs) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """(package, its manifest, the private mapping); the video numbers are taken from here, never assigned again."""
    done = any(r["command"] == "features" and r["event"] == "complete" for r in ledger(inputs.root))
    found = [p for p in inputs.root.iterdir() if (m := bw.PACKAGE_DIR.match(p.name)) and m.group(1) == "features"]
    if not done or len(found) != 1:
        raise ConvertStop("exactly one finished features package is needed first")
    manifest = bw.load_package(found[0], bw.PACKAGE_DIR.match(found[0].name).group(2))
    blob = bw.read_plain(inputs.root / "local_only" / f"mapping_{manifest['link'][:12]}.json")
    if bw.sha256(blob) != manifest["link"] or manifest["synthetic"] != inputs.synthetic:
        raise ConvertStop("the video mapping does not belong to the features package")
    mapping = json.loads(blob)
    if set(mapping["videos"]) != {c["video"] for c in manifest["clouds"]} or len(mapping["videos"]) != inputs.contract.videos:
        raise ConvertStop("the video mapping does not cover the validation videos")
    return found[0], manifest, mapping


def prediction_videos(ctx: geo.Context, mapping: Mapping[str, Any], conditions: Sequence[Condition]
                      ) -> Iterator[tuple[str, dict[str, np.ndarray]]]:
    for number, fact in sorted(mapping["videos"].items()):
        path = ctx.validation[fact["ordinal"]]
        identity = ctx.identity_of[str(path)]
        if identity != fact["identity"]:
            raise ConvertStop("the order of the validation videos differs from the mapping")
        attrs = gi.read_teacher_attrs(GUARD.h5(path))
        teacher = gi.read_teacher_arrays(GUARD.h5(path))
        video = geo.VideoInput(identity=identity, alias=number, video_name=attrs["video_name"], teacher=teacher)
        xyz = normalize_xyz(teacher.points.astype(np.float32))
        frame, state = frame_u2(teacher.frame_order), point_state(teacher.point_label, teacher.valid_mask)
        if teacher.n_points != fact["points"] or point_hashes(xyz, frame, state) != fact["sha256"]:
            raise ConvertStop("the points of a video differ from the ones checked for the features")
        arrays, labels = {"xyz": xyz.astype("<f4"), "frame": frame, "state": state}, []
        name = f"{geo.safe_name(video.video_name)}.npz"
        for c in conditions:
            checked(c.run.directory / "predictions" / "validation" / name, c.predictions.get(name), "a prediction file")
            saved = geo.load_prediction(c.ctx, c.run, video, "validation", geo.PURPOSE_PRED)
            prob = saved.prob_femur.astype("<f4")
            if not np.array_equal(prob.astype(np.float64), saved.prob_femur):
                raise ConvertStop("a saved probability is not a 32-bit value")
            arrays[f"prob_{c.id}"] = prob
            labels.append(saved.pred_label)
        arrays["labels"] = bw.pack_labels(labels).astype("<u4")
        if any(not np.array_equal(bw.unpack_label(arrays["labels"], k), label) for k, label in enumerate(labels)):
            raise ConvertStop("the packed labels do not give the saved labels back")
        for k, c in enumerate(conditions):
            row, counts = c.run.rows[("validation", identity)], bw.count_labels(state, labels[k])
            for key, column in (("tp", "true_positive_count"), ("fp", "false_positive_count"),
                                ("fn", "false_negative_count"), ("tn", "true_negative_count")):
                if counts[key] != int(float(row[column])):
                    raise ConvertStop("the displayed counts differ from the evaluation table")
        yield number, arrays


def convert_predictions(inputs: Inputs) -> Path:
    package, manifest, mapping = finished_features(inputs)
    if any((m := bw.PACKAGE_DIR.match(p.name)) and m.group(1) == "predictions" for p in inputs.root.iterdir()):
        raise ConvertStop("a predictions package exists; ask the user before it is made again")
    ctx = load_context(inputs)
    conditions = verified_conditions(inputs, ctx)
    planned = bw.row_bytes("predictions", "full") * sum(v["points"] for v in mapping["videos"].values())
    check_capacity(inputs, planned, [package])
    writer = bw.PackageWriter(inputs.root, "predictions", synthetic=inputs.synthetic, link=manifest["link"])
    try:
        for number, arrays in prediction_videos(ctx, mapping, conditions):
            writer.add(number, "full", arrays)
        return writer.finish()
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        writer.abort()
        raise


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------


def run(command: str, inputs: Inputs, *, second: bool = False) -> dict[str, Any]:
    """One attempt: recorded before any input is opened, stopped at the wall limit, never leaving a partial package."""
    root = Path(inputs.root)
    if root.resolve() == STAGE5_DIR.parent or STAGE5_DIR.parent in root.resolve().parents:
        raise ConvertStop("the private directory must be outside the Git work tree")
    if command == "features" and (inputs.npz is None or not Path(inputs.npz).is_file()):
        raise ConvertStop("the NPZ is not a file")
    if command == "predictions" and not all(p and Path(p).is_dir() for p in (inputs.run_root_m1, inputs.run_root_memo)):
        raise ConvertStop("the run roots are not directories")
    bw.private_dir(root)
    number = start_attempt(root, command, second)
    start = time.monotonic()

    def time_up(_signal: int, _frame: Any) -> None:
        raise TimeUp("the conversion exceeded its wall limit")

    previous = signal.signal(signal.SIGALRM, time_up)
    GUARD.start(root)
    try:
        signal.setitimer(signal.ITIMER_REAL, inputs.wall_seconds)
        package = (convert_features if command == "features" else convert_predictions)(inputs)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        GUARD.stop()
        log = bw.private_dir(root / "logs") / f"{utc()}_{command}_{number}.log"
        bw.write_exclusive(log, traceback.format_exc().encode("utf-8", "replace"))
        record(root, command=command, attempt=number, event=f"failed:{error.__class__.__name__}",
               seconds=round(time.monotonic() - start, 1))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        GUARD.stop()
    seconds = round(time.monotonic() - start, 1)
    digest = sha256_file(package / bw.MANIFEST_NAME)
    record(root, command=command, attempt=number, event="complete", manifest_sha256=digest, seconds=seconds)
    return {"package": package, "manifest_sha256": digest, "bytes": used_bytes(package), "seconds": seconds,
            "root_bytes": used_bytes(root), "opened": set(GUARD.opened),
            "all_seconds": round(sum(r.get("seconds", 0) for r in ledger(root)), 1)}


OWN_STOPS = (ConvertStop, bw.BrowseStop, prep.PrepareStop)        # their messages are fixed texts of this repository


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features")
    f.add_argument("--npz", required=True, type=Path)
    p = sub.add_parser("predictions")
    p.add_argument("--run_root_m1", required=True, type=Path)
    p.add_argument("--run_root_memo", required=True, type=Path)
    for s in (f, p):
        s.add_argument("--second_attempt", action="store_true", help="only after the approval of plan 8.1")
    args = vars(parser.parse_args(argv))
    command, second = args.pop("command"), args.pop("second_attempt")
    os.umask(0o077)
    try:
        r = run(command, Inputs(**args), second=second)
    except OWN_STOPS as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 -- the text may hold a path or a name; it is in the private log
        print(f"STOP: {error.__class__.__name__}; the details are in the private log", file=sys.stderr)
        return 3
    print(f"{command} complete: {r['package'].name}, {r['bytes'] / 1e6:.1f} MB, {r['seconds']} s "
          f"(all attempts {r['all_seconds']} s); private directory {r['root_bytes'] / 1e6:.1f} MB")
    print(f"manifest sha256 {r['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
