from __future__ import annotations

import contextlib
import dataclasses
import http.client
import io
import json
import os
import re
import shutil
import socket
import stat
import sys
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

import browse_stage5_results as bw  # noqa: E402
import diagnose_stage5_s5_19_p1 as diag  # noqa: E402
import prepare_stage5_browse_data as conv  # noqa: E402
import prepare_stage5_s5_19_2_view as prep  # noqa: E402
from checks.dummy import check_dummy_geometry_cli_guard as base  # noqa: E402  (synthetic world builders only)
from checks.dummy import check_dummy_s5_19_2 as d2  # noqa: E402  (seal)
from checks.dummy import check_dummy_s5_19_p1_cli as p1  # noqa: E402  (make_prediction)
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.s519.evaluation import SplitPrediction  # noqa: E402
from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory  # noqa: E402
from stage5.s519.video_data import load_video  # noqa: E402
from stage5.s519p1 import diag as dg  # noqa: E402
from stage5.utils.feature_normalization import normalize_xyz  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.2 web viewer: synthetic checks of the converter, the package format and the server (web viewer plan v3, 9.1).
# Synthetic data only, in a temporary directory that is removed; the converter's private root is a temporary one, so
# no real attempt is used. The E rows are cut by the real S5-19 Dataset (torch, CPU). The page itself is checked in the
# browser by its own buttons. Run on the real machine.
#
#   [1] features end to end   [2] predictions end to end   [3] the join by value   [4] provenance refusals
#   [5] attempts, capacity, time limit, clean-up   [6] console output   [7] storage   [8] read guard
#   [9] packages and server   [10] the page file
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
CAP = 64
FRAMES = (30, 22, 38)
STOPS = (*conv.OWN_STOPS, conv.geo.SplitContractError, conv.gi.InputContractError)


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def raises(fn, label: str, text: str = "") -> None:
    try:
        fn()
    except STOPS as error:
        check(text in str(error), f"{label} (stopped for another reason: {error})")
    except Exception as error:  # noqa: BLE001
        check(False, f"{label} (raised {error.__class__.__name__}: {error})")
    else:
        check(False, f"{label} (no stop)")


@contextlib.contextmanager
def patched(target, name: str, value):
    old = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, old)


# ----------------------------------------------------------------------------
# the synthetic world
# ----------------------------------------------------------------------------


def video_arrays(k: int) -> dict[str, np.ndarray]:
    with patched(base, "N_FRAMES", FRAMES[k]):
        a = base.teacher_arrays()
    rng = np.random.default_rng(100 + k)
    n = a["frame_order"].size
    a["points"] = a["points"] + rng.normal(0, 0.5, (n, 3))
    if k == 2:                                                    # a gap: some windows are empty, window_id has holes
        a["frame_order"] = np.where(a["frame_order"] >= 10, a["frame_order"] + 40, a["frame_order"])
        a["bbox_frame_order"] = np.where(a["bbox_frame_order"] >= 10, a["bbox_frame_order"] + 40, a["bbox_frame_order"])
    a["intensity"] = rng.integers(0, 256, n).astype(np.uint8)
    a["alpha"] = rng.integers(0, 256, n).astype(np.uint8)
    a["confidence"] = rng.random(n).astype(np.float32)
    return a


def d2_arrays(paths: list[Path]) -> tuple[dict[str, np.ndarray], list[int]]:
    """The 41 arrays; E is cut by the real Dataset with the calls of cmd_d2_extract."""
    rng = np.random.default_rng(0)
    dataset, index = diag.video_dataset(paths)
    rows: dict[str, list[np.ndarray]] = defaultdict(list)
    windows, holes = [], False
    for ordinal, entry in enumerate(index.videos):
        video = load_video(dataset, entry)
        arrays = [diag.window_arrays(w) for w in video.windows]
        gt_frames = diag.gt_frames_of(arrays)
        windows.append(video.num_windows)
        holes |= entry.window_ids != tuple(range(video.num_windows))
        for raw, w in zip(video.windows, arrays):
            inputs = np.concatenate([w["xyz"], w["features"]], axis=1)
            supervised = np.flatnonzero(w["supervised"])
            keys = (dg.DIAG_SEED, diag.SPLIT_CODE["validation"], entry.h5_index, raw.window_id, diag.PURPOSE_CODE["E"])
            for prefix, at in (("E", dg.uniform_indices(supervised, CAP, dg.window_rng(*keys))),
                               ("E_sa2", np.sort(rng.choice(supervised, CAP, replace=False))),
                               ("E_sa4", np.sort(rng.choice(supervised, 6, replace=False)))):
                rows[f"{prefix}__group"].append(np.full(at.size, ordinal, np.int16))
                rows[f"{prefix}__positive"].append(w["positive"][at])
                rows[f"{prefix}__input"].append(inputs[at])
                rows[f"{prefix}__gt_frame"].append(np.isin(w["frame"][at], gt_frames))
    check(holes, "world: one video has empty windows")
    data = {k: np.concatenate(v) for k, v in rows.items()}
    data["fps_all_equal"] = np.asarray(True)
    for prefix in ("T", "T_sa2", "T_sa4"):
        data.update({f"{prefix}__group": np.zeros(5, np.int16), f"{prefix}__positive": np.zeros(5, bool),
                     f"{prefix}__input": np.zeros((5, 5), np.float32)})
    for prefix in ("E", "E_sa2", "E_sa4", "T", "T_sa2", "T_sa4"):
        n = data[f"{prefix}__group"].size
        if prefix.startswith("E"):
            data[f"{prefix}__head"] = rng.random(n).astype(np.float32)
        for layer, dim in {"": (("stem", 32), ("decoder_final", 32)), "_sa2": (("sa2", 128),),
                           "_sa4": (("sa4", 512),)}[prefix[1:]]:
            for net in ("trained", "random"):
                latent = rng.normal(size=(n, 4)) * np.array([3.0, 2.0, 1.0, 0.5])
                x = latent @ rng.normal(size=(4, dim)) + rng.normal(0, 0.1, (n, dim))
                data[f"{prefix}__{net}_{layer}"] = x.astype(np.float16)
    return data, windows


class World:
    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "world").mkdir()
        self.base = base.World(root / "world")
        self.paths = [self.base.teacher[i] for i in base.VAL_IDS]
        self.videos = [video_arrays(k) for k in range(3)]
        for identity, path, a in zip(base.VAL_IDS, self.paths, self.videos):
            base.write_teacher(path, a, identity, root / "world" / "inter" / f"{identity}{base.INTER_SUFFIX}")
            with h5py.File(path, "a") as f:
                for key in ("intensity", "alpha", "confidence"):
                    f["point_cloud"][key] = a[key]
        self.data, self.windows = d2_arrays(self.paths)
        self.sealed = self.seal("d2", self.data)
        old = prep.run_prepare(**self.sealed)
        self.runs = {"m1": root / "runs_m1", "memo": root / "runs_memo"}
        self.pin_runs: dict[str, dict] = {}
        for preset in ("C0", "C1-1"):
            for seed in (42, 100, 200):
                self._run(preset, seed)
        for split_dir in (p for r in self.runs.values() for p in r.rglob("predictions/train_sanity")):
            for npz in split_dir.glob("*.npz"):
                npz.write_bytes(b"must not be read")              # any hash or read of these would stop the run
        for identity in base.TRAIN_IDS:
            self.base.teacher[identity].unlink()                  # nor may a training H5 or an intermediate H5
        shutil.rmtree(root / "world" / "inter")
        self.inputs = conv.Inputs(
            root=root / "unused", split_manifest="synthetic", split_contract_pins=str(self.base.pins),
            train_core_list=self.base.train_list, validation_list=self.base.val_list,
            train_sanity_list=self.base.sanity_list, npz=self.sealed["npz"], contract=self.sealed["contract"],
            extract_json=self.sealed["extract_json"], probe_json=self.sealed["probe_json"],
            old_run=old["transfer_dir"].parent, old_manifest_prefix=old["manifest_sha256"][:12],
            run_root_m1=self.runs["m1"], run_root_memo=self.runs["memo"], synthetic=True)
        self.inputs = dataclasses.replace(self.inputs, **self.write_pins("pins"))

    def seal(self, name: str, data: dict[str, np.ndarray]) -> dict:
        return d2.seal(self.root / name, data, windows=self.windows, videos=3, cap=CAP)

    def directory(self, preset: str, seed: int) -> Path:
        return self.runs["m1" if seed == 42 else "memo"] / f"s519_{preset}_seed{seed}"

    def evaluation(self, label: str) -> Path:
        preset, seed, epoch = re.match(r"(.+)_s(\d+)_e(\d+)$", label).groups()
        return self.directory(preset, int(seed)) / "epochs" / f"epoch_{int(epoch):04d}" / "evaluation"

    def _run(self, preset: str, seed: int) -> None:
        directory, name = self.directory(preset, seed), f"s519_{preset}_seed{seed}"
        identity = RunIdentity(name, "a001", preset, seed, p1.sha_text(name), p1.sha_text(f"c{seed}"), "synthetic",
                               file_sha256(self.base.pins.parent / "manifest.json"),
                               list_identity_sha256([self.base.teacher[i] for i in base.TRAIN_IDS]),
                               list_identity_sha256(self.paths))
        sanity_paths = [self.base.teacher[i] for i in base.SANITY_IDS]
        labels = []
        for epoch in (5, 10, 20):
            label = f"{preset}_s{seed:03d}_e{epoch:02d}"
            epoch_dir = directory / "epochs" / f"epoch_{epoch:04d}"
            epoch_dir.mkdir(parents=True)
            checkpoint = epoch_dir / "checkpoint.pt"
            checkpoint.write_bytes(f"synthetic {label}".encode())
            sanity = [p1.make_prediction(self.base.arrays, label, 50 + k, k) for k in range(3)]
            validation = [p1.make_prediction(a, label, k, k) for k, a in enumerate(self.videos)]
            write_evaluation_directory(
                epoch_dir / "evaluation", label=label, epoch=epoch, checkpoint_path=checkpoint,
                checkpoint_sha256=file_sha256(checkpoint), run=identity,
                splits=[SplitInput("train_sanity", SplitPrediction(videos=sanity), sanity_paths),
                        SplitInput("validation", SplitPrediction(videos=validation), self.paths)],
                sanity_list_sha256=file_sha256(self.base.sanity_list),
                window={"size_frames": 16, "stride_frames": 8, "include_tail": True},
                git={"head": "synthetic", "dirty": False}, generation="training_retained")
            labels.append({"label": label, "epoch": epoch, "kind": "fixed", "checkpoint_sha256": file_sha256(checkpoint),
                           "manifest_sha256": self.write_manifest(label, file_sha256(checkpoint))})
        labels.append({"label": f"{preset}_s{seed:03d}_e11_best", "epoch": 11, "kind": "aux_best",
                       "checkpoint_sha256": "1" * 64, "manifest_sha256": "2" * 64})      # its files do not exist
        self.pin_runs[name] = {"preset": preset, "run_seed": seed, "run_root_role": "m1" if seed == 42 else "memo",
                               "aux_best_sha256": "3" * 64, "labels": labels}

    def manifest_path(self, label: str) -> Path:
        directory = self.evaluation(label)
        return directory.parents[2] / "manifests" / f"{directory.parent.name}_complete.json"

    def write_manifest(self, label: str, checkpoint_sha256: str, edit=None) -> str:
        directory, path = self.evaluation(label), self.manifest_path(label)
        run_dir = directory.parents[2]
        files = {str(p.relative_to(run_dir)): file_sha256(p) for p in directory.rglob("*") if p.is_file()}
        payload = {"checkpoint": {"sha256": checkpoint_sha256}, "files": {"permanent": files}}
        if edit:
            edit(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return file_sha256(path)

    def write_pins(self, name: str, runs: dict | None = None) -> dict:
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({"schema": conv.an.PINS_SCHEMA, "presets": ["C0", "C1-1"], "seeds": [42, 100, 200],
                                    "fixed_epochs": [5, 10, 20], "runs": runs or self.pin_runs}), encoding="utf-8")
        return {"pins": path, "pins_sha256": file_sha256(path)}

    def at(self, name: str, **changes) -> conv.Inputs:
        return dataclasses.replace(self.inputs, root=self.root / name, **changes)


def outputs(root: Path) -> list[str]:
    """Everything in the private root that is not the ledger, a log or an empty directory."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != "attempts.jsonl"
                  and p.parent.name != "logs") + [p.name for p in root.iterdir() if p.name.startswith("partial_")]


def arrays_of(package: Path) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    m = json.loads((package / bw.MANIFEST_NAME).read_text())
    return {(c["video"], c["set"]): {n: np.fromfile(package / a["file"], dtype=a["dtype"]).reshape(
        (-1, a["width"]) if a["width"] > 1 else -1) for n, a in c["arrays"].items()} for c in m["clouds"]}


@contextlib.contextmanager
def h5_calls():
    seen: list[str] = []
    original = h5py.File

    def opened(path, *args, **kwargs):
        seen.append(os.path.realpath(path))
        return original(path, *args, **kwargs)
    with patched(h5py, "File", opened):
        yield seen


def real(*paths) -> set[str]:
    return {os.path.realpath(p) for p in paths}


# ----------------------------------------------------------------------------
# [1] [2] end to end
# ----------------------------------------------------------------------------


def test_features(w: World) -> Path:
    inputs = w.at("web")
    with h5_calls() as h5:
        r = conv.run("features", inputs)
    contract = json.loads(w.base.pins.read_text())["pins"]
    shared = real(w.base.pins, *(v["path"] for v in contract.values()), w.base.train_list, w.base.val_list,
                  w.base.sanity_list, *w.paths)
    old = inputs.old_run
    expected = shared | real(inputs.npz, inputs.extract_json, inputs.probe_json, old / "local_only" / "mapping.json",
                             *(old / "transfer").iterdir())
    check(r["opened"] == expected, "[1] exactly the inputs of plan 3.2 are opened")
    check(set(h5) == real(*w.paths), "[1] only the validation H5 files are opened")
    w.shared_inputs = shared

    manifest = bw.load_package(r["package"], r["manifest_sha256"], deep=True)
    clouds = arrays_of(r["package"])
    mapping = json.loads(next((inputs.root / "local_only").iterdir()).read_text())
    check(sorted(mapping["videos"]) == ["v01", "v02", "v03"]
          and sorted(v["ordinal"] for v in mapping["videos"].values()) == [0, 1, 2], "[1] each video has one number")
    for number, fact in mapping["videos"].items():
        for prefix, name in prep.SETS.items():
            keep, got = w.data[f"{prefix}__group"] == fact["ordinal"], clouds[(number, name)]
            x = w.data[f"{prefix}__input"][keep]
            same = np.array_equal(got["xyz"], x[:, :3]) and np.array_equal(got["prob"], w.data[f"{prefix}__head"][keep]) \
                and np.array_equal(got["state"] == bw.STATE_GT, w.data[f"{prefix}__positive"][keep]) \
                and np.array_equal(got["gt_frame"].astype(bool), w.data[f"{prefix}__gt_frame"][keep]) \
                and np.array_equal(got["intensity"], x[:, 3]) and np.array_equal(got["confidence"], x[:, 4])
            check(same, f"[1] {name}: the common columns are the rows of this video")
            for layer in (k for k, s in bw.LAYER_SET.items() if s == name):
                norm = np.linalg.norm(w.data[f"{prefix}__trained_{layer}"][keep].astype(np.float64), axis=1)
                check(np.allclose(got[f"{layer}__norm"], norm, rtol=1e-6), f"[1] {layer}: norm of the stored features")
    check(manifest["layers"]["stem"]["pc3"]["status"] == "undefined"
          and not any("stem__pc3" in c for c in clouds.values()), "[1] stem PC3 is not stored")
    planned = sum(bw.row_bytes("features", c["set"], manifest["layers"]) * c["points"] for c in manifest["clouds"])
    size = sum(p.stat().st_size for p in r["package"].glob("*.bin"))
    check(size == planned, "[1] the size follows the estimate")
    text = (r["package"] / bw.MANIFEST_NAME).read_text()
    check(not contains_video_identity(text) and not re.search(r"ordinal|salt|identity|npz|/", text),
          "[1] no name, ordinal or path in the manifest")
    modes = {stat.S_IMODE(p.stat().st_mode) for p in inputs.root.rglob("*") if p.is_file()}
    dirs = {stat.S_IMODE(p.stat().st_mode) for p in [inputs.root, *inputs.root.rglob("*")] if p.is_dir()}
    check(modes == {0o600} and dirs == {0o700}, "[1] private files 0600, directories 0700")
    return inputs.root


def test_predictions(w: World) -> None:
    inputs = w.at("web")
    with h5_calls() as h5:
        r = conv.run("predictions", inputs)
    expected = set(w.shared_inputs) | real(inputs.pins)
    for c in bw.CONDITIONS:
        d = w.evaluation(c["id"])
        expected |= real(w.manifest_path(c["id"]), d / prov.EVALUATION_PROVENANCE_NAME, d / prov.EVALUATION_COVERAGE_NAME,
                         d / "summary.json", d / "h5_metrics.csv",
                         *(d / "predictions" / "validation" / f"{i}.npz" for i in base.VAL_IDS))
    check(r["opened"] == expected, "[2] exactly the inputs of plan 3.2 are opened (no checkpoint, aux best, sanity)")
    check(set(h5) == real(*w.paths), "[2] only the validation H5 files are opened")
    clouds = arrays_of(r["package"])
    manifest = bw.load_package(r["package"], r["manifest_sha256"], deep=True)
    mapping = json.loads(next((inputs.root / "local_only").iterdir()).read_text())
    for number, fact in mapping["videos"].items():
        a, got = w.videos[fact["ordinal"]], clouds[(number, "full")]
        label = a["point_label"].astype(int)
        check(np.array_equal(got["xyz"], normalize_xyz(a["points"].astype(np.float32)))
              and np.array_equal(got["frame"], a["frame_order"])
              and np.array_equal(got["state"], np.where(label == -1, 2, label)), f"[2] {number}: points, frames, GT, ignore")
        for k, c in enumerate(bw.CONDITIONS):
            with np.load(w.evaluation(c["id"]) / "predictions" / "validation" / f"{fact['identity']}.npz") as saved:
                same = got[f"prob_{c['id']}"].tobytes() == saved["prob_femur"].astype("<f4").tobytes() \
                    and np.array_equal(bw.unpack_label(got["labels"], k), saved["pred_label"] == 1)
                keep = label != -1
                tp = int(np.sum(keep & (label == 1) & (saved["pred_label"] == 1)))
            counts = next(x for x in manifest["clouds"] if x["video"] == number)["counts"][c["id"]]
            check(same and counts["tp"] == tp and counts["ignore"] == int(np.sum(~keep)),
                  f"[2] {number} {c['id']}: probability bits, label bits, counts")
    size = sum(p.stat().st_size for p in r["package"].glob("*.bin"))
    check(size == bw.row_bytes("predictions", "full") * sum(v["points"] for v in mapping["videos"].values())
          and bw.row_bytes("predictions", "full") == 91, "[2] 91 bytes per point")
    catalogue = bw.Catalogue(inputs.root)
    check([p["kind"] for p in catalogue.packages] == ["features", "predictions"], "[2] both packages open together")
    raises(lambda: conv.run("predictions", inputs, second=True), "[5] a finished package is not made again silently",
           "predictions package exists")


# ----------------------------------------------------------------------------
# [3] the join by value
# ----------------------------------------------------------------------------


def stops_clean(w: World, command: str, inputs: conv.Inputs, label: str, text: str, before: list[str] | None = None) -> None:
    raises(lambda: conv.run(command, inputs), label, text)
    check(outputs(inputs.root) == (before or []), f"{label}: nothing is left")
    last = conv.ledger(inputs.root)[-1]
    check(last["event"].startswith("failed:") and any((inputs.root / "logs").iterdir()), f"{label}: recorded")


def test_join(w: World) -> None:
    n = 0

    def case(label: str, text: str, change) -> None:
        nonlocal n
        n += 1
        data = {k: v.copy() for k, v in w.data.items()}
        change(data)
        s = w.seal(f"join{n}", data)
        inputs = w.at(f"join{n}_web", npz=s["npz"], contract=s["contract"], extract_json=s["extract_json"],
                      probe_json=s["probe_json"])
        stops_clean(w, "features", inputs, f"[3] {label}", text)

    second = int(np.flatnonzero(w.data["E__group"] == 1)[0])

    def swap_videos(d):                                           # one whole window block of videos 0 and 1
        a, b = d["E__input"][:CAP].copy(), d["E__input"][second:second + CAP].copy()
        d["E__input"][:CAP], d["E__input"][second:second + CAP] = b, a

    def swap_rows(d):
        d["E__input"][[3, 4]] = d["E__input"][[4, 3]]

    def rescale(d):
        d["E__input"][:, :3] *= np.float32(1.0001)

    def other_gt(d):
        i = int(np.flatnonzero(~d["E__positive"] & d["E__gt_frame"])[0])
        d["E__positive"][i] = True

    def other_frame(d):
        i = int(np.flatnonzero(~d["E__gt_frame"])[0])
        d["E__gt_frame"][i] = True

    def far_sa4(d):
        d["E_sa4__input"][2, 0] += 0.5

    case("swapped videos", "not the points of this video", swap_videos)
    case("swapped rows", "not the points of this video", swap_rows)
    case("another normalisation", "not the points of this video", rescale)
    case("another intensity", "not the points of this video", lambda d: d["E__input"].__setitem__((7, 3), 0.123))
    case("another GT", "GT of the extracted points", other_gt)
    case("another GT frame", "GT of the extracted points", other_frame)
    case("an SA4 point away from its video", "SA2 / SA4", far_sa4)
    for name, codes in (("SPLIT_CODE", {"validation": 1}), ("PURPOSE_CODE", {"E": 2})):
        with patched(diag, name, codes):
            stops_clean(w, "features", w.at(f"code_{name}"), f"[3] another {name}", "not the points of this video")

    # the earlier package
    stops_clean(w, "features", w.at("old1", old_manifest_prefix="0" * 12), "[3] another earlier package", "recorded one")
    original = prep.compute

    def shifted(edit):
        def compute(*args):
            videos, layers, private = original(*args)
            edit(videos, layers)
            return videos, layers, private
        return compute

    def move_norm(videos, layers, part):                          # part of the fixed tolerance
        width = layers["sa2"]["norm"]["hi"] - layers["sa2"]["norm"]["lo"]
        for v in videos:
            v["sets"]["e_sa2"]["sa2__norm"] += np.float32(part * conv.VALUE_OF_RANGE * width)

    def norm(videos, layers):
        move_norm(videos, layers, 3)

    def tiny(videos, layers):
        move_norm(videos, layers, 0.3)

    def ratio(_videos, layers):
        layers["sa4"]["pc1"]["ratio"] += 1e-4

    def status(_videos, layers):
        layers["sa4"]["pc1"]["status"] = "near_tie" if layers["sa4"]["pc1"]["status"] == "shown" else "shown"

    def probability(videos, _layers):
        for v in videos:
            v["sets"]["e"]["prob"][0] = np.nextafter(v["sets"]["e"]["prob"][0], np.float32(2))

    for name, edit, text in (("norm", norm, "a value differs"), ("ratio", ratio, "colour range"),
                             ("status", status, "colour range"), ("probability", probability, "a value differs")):
        with patched(prep, "compute", shifted(edit)):
            stops_clean(w, "features", w.at(f"old_{name}"), f"[3] earlier package: {name}", text)
    with patched(prep, "compute", shifted(tiny)):
        check(conv.run("features", w.at("old_tiny"))["package"].is_dir(), "[3] rounding below the fixed tolerance passes")
    check(conv.close(None, None, 1e-6) and not conv.close(None, 0.0, 1e-6) and conv.close(5e-7, 0.0, 1e-6)
          and not conv.close(1000.01, 1000.0, 1e-6), "[3] the tolerance of ranges and ratios")


# ----------------------------------------------------------------------------
# [4] provenance refusals
# ----------------------------------------------------------------------------


def test_provenance(w: World, features_root: Path) -> None:
    """`features_root`: the state after `features` only. Every case works on a copy and restores the run files."""
    label, n = "C1-1_s100_e10", 0
    directory, manifest = w.evaluation(label), w.manifest_path(label)
    sha = next(x["checkpoint_sha256"] for x in w.pin_runs["s519_C1-1_seed100"]["labels"] if x["label"] == label)
    npz = directory / "predictions" / "validation" / f"{base.VAL_IDS[1]}.npz"
    provenance, coverage = directory / prov.EVALUATION_PROVENANCE_NAME, directory / prov.EVALUATION_COVERAGE_NAME

    def rewrite(path: Path, edit) -> None:
        payload = json.loads(path.read_text())
        edit(payload)
        path.write_text(json.dumps(payload))

    def chain(edit_manifest=None) -> dict:
        """Every hash made consistent again, so that the changed content itself must be noticed."""
        def tables(p):
            for e in p["entries"]:
                e["sha256"] = file_sha256(directory / e["artifact_name"])
        rewrite(coverage, tables)

        def hashes(p):
            p["coverage_sha256"] = file_sha256(coverage)
            p["artifacts_sha256"] = {k: file_sha256(directory / k) for k in p["artifacts_sha256"]}
            p["predictions_sha256"] = {k: file_sha256(directory / k) for k in p["predictions_sha256"]}
        rewrite(provenance, hashes)
        digest = w.write_manifest(label, sha, edit_manifest)
        runs = json.loads(json.dumps(w.pin_runs))
        next(x for x in runs["s519_C1-1_seed100"]["labels"] if x["label"] == label)["manifest_sha256"] = digest
        return w.write_pins(f"pins{n}", runs)

    def case(name: str, text: str, change, *, chained: bool = True, edit_manifest=None, **extra) -> None:
        nonlocal n
        n += 1
        backup = w.root / f"backup{n}"
        shutil.copytree(directory, backup)
        saved = manifest.read_bytes()
        root = w.root / f"prov{n}"
        shutil.copytree(features_root, root)
        before = outputs(root)
        try:
            change()
            pins = chain(edit_manifest) if chained else {}
            stops_clean(w, "predictions", w.at(f"prov{n}", **{**pins, **extra}), f"[4] {name}", text, before)
        finally:
            shutil.rmtree(directory)
            shutil.move(backup, directory)
            manifest.write_bytes(saved)

    def change_npz(**changes):
        def change():
            with np.load(npz) as saved:
                arrays = {k: saved[k] for k in saved.files}
            for key, fn in changes.items():
                arrays[key] = fn(arrays[key].copy())
            np.savez_compressed(npz, **arrays)
        return change

    def put(index, value):
        def fn(a):
            a[index] = value
            return a
        return fn

    def append(path: Path):
        return lambda: path.write_bytes(path.read_bytes() + b" ")

    def table_count():
        text = (directory / "h5_metrics.csv").read_text().splitlines()
        columns, at = text[0].split(","), next(i for i, r in enumerate(text) if ",validation," in r)
        row = text[at].split(",")
        k = columns.index("true_positive_count")
        row[k] = str(int(row[k]) + 1)
        text[at] = ",".join(row)
        (directory / "h5_metrics.csv").write_text("\n".join(text) + "\n")

    nothing = lambda: None  # noqa: E731
    case("pins hash", "pins file", nothing, chained=False, pins_sha256="0" * 64)
    case("epoch manifest", "epoch manifest", append(manifest), chained=False)
    case("evaluation record", "evaluation record", append(provenance), chained=False)
    case("coverage record", "coverage record", append(coverage), chained=False)
    case("summary", "evaluation table", append(directory / "summary.json"), chained=False)
    case("prediction file", "prediction file", append(npz), chained=False)
    case("missing prediction", "prediction file", npz.unlink, chained=False)
    case("another label", "another label", lambda: rewrite(provenance, lambda p: p.__setitem__("label", "C1-1_s100_e05")))
    case("another epoch", "another label", lambda: rewrite(provenance, lambda p: p["checkpoint"].__setitem__("epoch", 5)))
    case("another seed", "another label", lambda: rewrite(provenance, lambda p: p["run"].__setitem__("run_seed", 200)))
    case("another checkpoint", "another checkpoint", nothing,
         edit_manifest=lambda p: p["checkpoint"].__setitem__("sha256", "0" * 64))
    case("a prediction missing in the manifest", "different predictions", nothing,
         edit_manifest=lambda p: p["files"]["permanent"].pop(str(npz.relative_to(directory.parents[2]))))
    case("summary epoch", "evaluation summary", lambda: rewrite(directory / "summary.json",
                                                              lambda p: p.__setitem__("checkpoint_epoch", 5)))
    case("a missing video in the summary", "evaluation summary",
         lambda: rewrite(directory / "summary.json", lambda p: p["validation_files"].pop()))
    case("confusion counts", "confusion counts", table_count)
    case("vote count", "vote_count", change_npz(vote_count=put(0, 7)))
    case("point order", "arange", change_npz(point_indices=put([0, 1], [1, 0])))
    case("number of points", "shape", change_npz(**{k: lambda a: a[:-1] for k in
                                                   ("vote_count", "point_indices", "prob_femur", "pred_label")}))
    case("label against probability", "disagrees", change_npz(prob_femur=put(slice(None), np.float32(0.9))))
    case("a non-finite probability", "non-finite", change_npz(prob_femur=put(0, np.nan)))
    case("64-bit probabilities", "32-bit", change_npz(prob_femur=lambda a: a.astype(np.float64) * (1 - 1e-12)))

    raises(lambda: conv.run("predictions", w.at("no_features")), "[4] predictions before features", "features package")
    root = w.root / "mapping"
    shutil.copytree(features_root, root)
    path = next((root / "local_only").iterdir())
    path.write_bytes(path.read_bytes() + b" ")
    stops_clean(w, "predictions", w.at("mapping"), "[4] a changed mapping", "video mapping", outputs(root))


# ----------------------------------------------------------------------------
# [5] attempts, capacity, time; [6] console
# ----------------------------------------------------------------------------


def test_attempts(w: World, features_root: Path) -> None:
    inputs = w.at("attempts", package_limit=10)
    stops_clean(w, "features", inputs, "[5] over 1 GB", "exceed 1 GB")
    raises(lambda: conv.run("features", inputs), "[5] a second attempt needs its flag", "--second_attempt")
    raises(lambda: conv.run("features", inputs, second=True), "[5] the second attempt", "exceed 1 GB")
    raises(lambda: conv.run("features", inputs, second=True), "[5] a third attempt is refused", "both attempts")
    check(len([r for r in conv.ledger(inputs.root) if r["event"] == "start"]) == 2, "[5] refused calls are not attempts")
    raises(lambda: conv.run("features", w.at("flag"), second=True), "[5] the flag without a first attempt", "no first")

    root = w.root / "leftover"
    root.mkdir()
    (root / "partial_old").mkdir()
    (root / "partial_old" / "x").write_bytes(b"x" * 1000)
    inputs = w.at("leftover", root_limit=1_000_500)
    raises(lambda: conv.run("features", inputs), "[5] leftovers count for 1.5 GB", "1.5 GB")
    check((root / "partial_old" / "x").is_file(), "[5] an existing file is never deleted")

    root = w.root / "both"
    shutil.copytree(features_root, root)
    size = bw.row_bytes("predictions", "full") * sum(a["frame_order"].size for a in w.videos)
    limit = size + 1_000_000 + 10                                 # enough for the predictions alone
    stops_clean(w, "predictions", w.at("both", package_limit=limit), "[5] both packages count for 1 GB", "exceed 1 GB",
                outputs(root))

    stops_clean(w, "features", w.at("slow", wall_seconds=0.02), "[5] the time limit", "wall limit")
    original = bw.PackageWriter.add
    calls = []

    def failing(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise bw.BrowseStop("synthetic")
        return original(self, *args, **kwargs)
    with patched(bw.PackageWriter, "add", failing):
        stops_clean(w, "features", w.at("midway"), "[5] a failure while writing", "synthetic")
    finish = bw.PackageWriter.finish

    def late(self):
        finish(self)
        raise conv.TimeUp("late")
    with patched(bw.PackageWriter, "finish", late):
        stops_clean(w, "features", w.at("late"), "[5] a failure after the rename", "late")
    raises(lambda: conv.run("features", dataclasses.replace(w.inputs, root=REPO_ROOT / "x")),
           "[5] a root in the work tree", "work tree")
    check(not (REPO_ROOT / "x").exists(), "[5] nothing is made in the work tree")


def test_console(w: World) -> None:
    def call(name: str, *argv: str, **changes) -> tuple[int, str]:
        out = io.StringIO()
        with patched(conv, "Inputs", lambda **k: dataclasses.replace(w.at(name, **changes), **k)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = conv.main(list(argv))
        return code, out.getvalue()

    def broken(_inputs):
        raise KeyError(f"{w.root}/{base.VAL_IDS[0]}")

    npz = ("features", "--npz", str(w.inputs.npz))
    runs = ("predictions", "--run_root_m1", str(w.runs["m1"]), "--run_root_memo", str(w.runs["memo"]))
    results = [call("console", *npz), call("console", *runs), call("console_stop", *npz, old_manifest_prefix="0" * 12)]
    with patched(conv, "load_context", broken):
        results.append(call("console_error", *npz))
    check([code for code, _ in results] == [0, 0, 2, 3], "[6] exit codes")
    text = "".join(t for _, t in results)
    check(not contains_video_identity(text) and str(w.root) not in text and "Traceback" not in text
          and not re.search(r"identity|ordinal", text), "[6] no path, name or traceback on the console")
    log = next((w.root / "console_error" / "logs").iterdir())
    check(base.VAL_IDS[0] in log.read_text() and stat.S_IMODE(log.stat().st_mode) == 0o600, "[6] the details are private")


# ----------------------------------------------------------------------------
# [7] storage, [8] read guard
# ----------------------------------------------------------------------------


def test_storage() -> None:
    raises(lambda: conv.frame_u2(np.array([0, 65536])), "[7] a frame number above 16 bits", "16 bits")
    raises(lambda: conv.frame_u2(np.array([-1, 5])), "[7] a negative frame number", "16 bits")
    check(np.array_equal(conv.frame_u2(np.array([0, 65535])), [0, 65535]), "[7] the ends of 16 bits")
    rng = np.random.default_rng(1)
    labels = [rng.random(500) < 0.5 for _ in bw.CONDITIONS]
    packed = bw.pack_labels(labels)
    check(all(np.array_equal(bw.unpack_label(packed, k), v) for k, v in enumerate(labels)) and packed.max() < 1 << 18,
          "[7] 18 labels there and back")
    label, valid = np.array([1, 0, -1, 1, 0]), np.array([1, 1, 0, 0, 0], bool)
    check(np.array_equal(conv.point_state(label, valid), [1, 0, 2, 2, 2]), "[7] invalid points are ignore")
    counts = bw.count_labels(np.array([1, 1, 0, 0, 2, 2]), np.array([1, 0, 1, 0, 1, 0]))
    check(counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 1, "ignore": 2}, "[7] ignore is not a true negative")
    arrays = {"state": np.zeros(2, np.uint8), "labels": np.array([0, 1 << 18], np.uint32)}
    raises(lambda: bw.check_values("predictions", "full", arrays, None), "[7] a bit above the conditions", "label bit")
    order = conv.video_numbers(18)
    check(sorted(order) == [f"v{i:02d}" for i in range(1, 19)] and order != sorted(order) and order == conv.video_numbers(18),
          "[7] fixed, shuffled video numbers")


def test_guard(tmp: Path) -> None:
    files = {name: tmp / name for name in ("listed.json", "other.json", "listed.pt")}
    for f in files.values():
        f.write_text("x")
    (tmp / "private").mkdir()
    (tmp / "private" / "a").write_text("x")
    (tmp / "link.json").symlink_to(files["other.json"])
    conv.GUARD.start(tmp / "private")
    try:
        conv.GUARD.allow(files["listed.json"], files["listed.pt"])
        files["listed.json"].read_text()
        (tmp / "private" / "a").read_text()
        raises(files["other.json"].read_text, "[8] an unlisted file", "outside the approved")
        raises((tmp / "link.json").read_text, "[8] a link to an unlisted file", "outside the approved")
        raises(files["listed.pt"].read_bytes, "[8] a checkpoint, even if listed", "checkpoint")
        raises((REPO_ROOT / "conda_list.txt").read_text, "[8] another file of the repository", "outside the approved")
        raises(lambda: conv.GUARD.h5(files["other.json"]), "[8] an unlisted H5", "H5 outside")
        check(conv.GUARD.opened == real(files["listed.json"]), "[8] opened inputs are recorded")
    finally:
        conv.GUARD.stop()
    check(files["other.json"].read_text() == "x", "[8] the guard ends with the conversion")


# ----------------------------------------------------------------------------
# [9] packages and server
# ----------------------------------------------------------------------------


def reseal(package: Path, edit) -> Path:
    path = package / bw.MANIFEST_NAME
    m = json.loads(path.read_text())
    edit(m)
    path.write_text(json.dumps(m))
    final = package.with_name(f"browse_{m['kind']}_{file_sha256(path)[:12]}")
    package.rename(final)
    return final


def test_packages(w: World, tmp: Path) -> Path:
    n = 0
    source = tmp / "synthetic"
    bw.make_synthetic(source, videos=2, large=500, small=300, per_window=64)

    def fresh() -> tuple[Path, Path, Path]:
        nonlocal n
        n += 1
        parent = tmp / f"p{n}"
        shutil.copytree(source, parent)
        found = {bw.PACKAGE_DIR.match(p.name).group(1): p for p in parent.iterdir()}
        return parent, found["features"], found["predictions"]

    def refuse(label: str, text: str, change) -> None:
        parent, f, p = fresh()
        change(parent, f, p)
        raises(lambda: bw.Catalogue(parent), f"[9] {label}", text)

    parent, f, _ = fresh()
    (f / ".DS_Store").write_bytes(b"x")
    (parent / "partial_features_0").mkdir()
    check(len(bw.Catalogue(parent).packages) == 2, "[9] Finder files and partial directories are ignored")

    def flip(_parent, _f, p):
        path = p / "v01_full_labels.bin"
        raw = bytearray(path.read_bytes())
        raw[5] ^= 1
        path.write_bytes(raw)

    def link(_parent, f, _p):
        path = f / "v01_e_xyz.bin"
        path.rename(f.parent / "moved.bin")
        path.symlink_to(f.parent / "moved.bin")

    def linked_package(parent, f, _p):
        f.rename(parent / "real")
        f.symlink_to(parent / "real")

    def twice(parent, f, _p):
        copy = parent / "copy"
        shutil.copytree(f, copy)
        reseal(copy, lambda m: m.__setitem__("created_utc", "2026-01-01T00:00:00Z"))

    refuse("a changed array", "differs from the manifest", flip)
    refuse("a symlinked array", "symlink", link)
    refuse("a symlinked package", "plain directory", linked_package)
    refuse("an unknown file", "unknown file", lambda _d, f, _p: (f / "x.txt").write_text("x"))
    refuse("a missing file", "unknown file", lambda _d, f, _p: (f / "v01_e_xyz.bin").unlink())
    refuse("a changed manifest", "its hash", lambda _d, f, _p: (f / bw.MANIFEST_NAME).write_text("{}"))
    refuse("two packages of one kind", "one kind", twice)
    refuse("synthetic with real", "not shown together", lambda _d, f, _p: reseal(f, lambda m: m.update(synthetic=False)))
    refuse("another video numbering", "numbering", lambda _d, f, _p: reseal(f, lambda m: m.update(link="0" * 64)))
    refuse("an array outside the layout", "keys differ", lambda _d, f, _p: reseal(
        f, lambda m: m["clouds"][0]["arrays"].update(x=m["clouds"][0]["arrays"]["xyz"])))
    refuse("a path as file name", "array record", lambda _d, f, _p: reseal(
        f, lambda m: m["clouds"][0]["arrays"]["xyz"].update(file="../x")))
    refuse("another condition", "conditions differ", lambda _d, _f, p: reseal(p, lambda m: m["conditions"].pop()))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = bw.main(["--list", str(source)])
    check(code == 0 and "features" in out.getvalue() and "predictions" in out.getvalue()
          and str(tmp) not in out.getvalue(), "[9] --list names what is kept, without a path")
    return source


def test_server(tmp: Path, source: Path) -> None:
    parent = tmp / "served"
    shutil.copytree(source, parent)
    log = io.StringIO()
    server = bw.Server(bw.Catalogue(parent))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    replies = []

    def ask(path: str, method: str = "GET", token: str | None = server.token, host: str | None = None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", host or server.host)
        if token is not None:
            connection.putheader("X-Browse-Token", token)
        for name, value in headers.items():
            connection.putheader(name.replace("_", "-"), value)
        connection.endheaders()
        r = connection.getresponse()
        body = r.read()
        replies.append((r.status, dict(r.getheaders()), body))
        connection.close()
        return r.status, dict(r.getheaders()), body

    with contextlib.redirect_stderr(log), contextlib.redirect_stdout(log):
        thread.start()
        try:
            check(server.server_address[0] == "127.0.0.1", "[9] this machine only")
            status, headers, body = ask("/", token=None)
            check(status == 200 and body == bw.PAGE.read_bytes(), "[9] the page needs no token and holds no data")
            check("default-src 'none'" in headers["Content-Security-Policy"]
                  and "unsafe" not in headers["Content-Security-Policy"], "[9] the content policy")
            status, _, body = ask("/api/catalogue")
            public = json.loads(body)
            check(status == 200 and len(public["packages"]) == 2 and not re.search(r"\.bin|sha256|browse_", body.decode())
                  and str(tmp) not in body.decode(), "[9] the catalogue names no file")
            for p, package in enumerate(public["packages"]):
                directory = next(d for d in parent.iterdir() if f"_{package['kind']}_" in d.name)
                c = package["clouds"][0]
                same = all(ask(f"/api/array/{p}/0/{name}")[2]
                           == (directory / f"{c['video']}_{c['set']}_{name}.bin").read_bytes() for name in c["arrays"])
                check(same, f"[9] {package['kind']}: the arrays arrive unchanged")
            good = "/api/array/0/0/xyz"
            for label, status, args in (
                    ("no token", 403, dict(token=None)), ("another token", 403, dict(token="x")),
                    ("a non-ASCII token", 403, dict(token="\u00e9")), ("localhost as host", 403, dict(host=f"localhost:{port}")),
                    ("another host", 403, dict(host="example.invalid")), ("a foreign origin", 403, dict(Origin="http://example.invalid")),
                    ("a null origin", 403, dict(Origin="null")), ("a cross-site request", 403, dict(Sec_Fetch_Site="cross-site")),
                    ("a same-site request", 403, dict(Sec_Fetch_Site="same-site")),
                    ("its own origin", 200, dict(Origin=f"http://{server.host}", Sec_Fetch_Site="same-origin"))):
                check(ask(good, **args)[0] == status, f"[9] {label}: {status}")
            check(ask("/", token=None, host="example.invalid")[0] == 403, "[9] the page: another host")
            check(ask("/api/catalogue", token=None)[0] == 403, "[9] the catalogue needs the token")
            for method in ("HEAD", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"):
                check(ask(good, method=method)[0] == 405, f"[9] {method} is refused")
            check(ask(good, method="BREW")[0] == 501, "[9] an unknown method is refused")
            for path in ("/api/array/0/0/nothing", "/api/array/9/0/xyz", "/api/array/0/0/../0/xyz", "/api/array/0/0/xyz?x=1",
                         "/api/array/0/0/%78yz", "/etc/passwd", "/../browse_stage5_results.py", "/manifest.json", "/?x"):
                check(ask(path)[0] == 404, "[9] an unknown address is refused")
            with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
                raw.sendall(b"nonsense /secret-path\r\n\r\n")
                answer = raw.recv(4096)
            check(b"secret" not in answer, "[9] a malformed request is not echoed")
            directory = next(d for d in parent.iterdir() if "_features_" in d.name)
            c = public["packages"][0]["clouds"][0]
            path = directory / f"{c['video']}_{c['set']}_xyz.bin"
            blob = path.read_bytes()
            path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
            check(ask(good)[0] == 409, "[9] a file changed after the start is not sent")
            path.unlink()
            path.symlink_to(directory / f"{c['video']}_{c['set']}_prob.bin")
            check(ask(good)[0] == 409, "[9] a file replaced by a symlink is not sent")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
    check(all(h.get("Cache-Control") == "no-store" and not any(k.lower().startswith("access-control") for k in h)
              for _, h, _ in replies), "[9] no-store everywhere, no CORS header anywhere")
    check(all(b == b"refused\n" or not b for s, _, b in replies if s != 200), "[9] refusals say nothing else")
    check(log.getvalue() == "", "[9] nothing is logged")


# ----------------------------------------------------------------------------
# [10] the page file
# ----------------------------------------------------------------------------


def test_page() -> None:
    text = bw.PAGE.read_text(encoding="utf-8")
    check(not re.search(r"https?://|//cdn|\bsrc=|@import|url\(", text), "[10] no outside resource")
    check(not re.search(r"localStorage|sessionStorage|indexedDB|document\.cookie|caches\.|serviceWorker|toDataURL|toBlob|"
                        r"createObjectURL|sendBeacon|WebSocket|EventSource|XMLHttpRequest|RTCPeer|clipboard|window\.open|eval\(",
                        text), "[10] no storage, export or other connection")
    check(len(re.findall(r"\bfetch\(", text)) == 1, "[10] one place that loads data")
    markup = re.sub(r"<(script|style)>.*?</\1>", "", text, flags=re.S)
    check(not re.search(r"\sstyle=|\son[a-z]+=", markup), "[10] no inline style or handler (the policy would drop them)")
    page, policy = bw.page_and_policy()
    check(page == bw.PAGE.read_bytes() and policy.count("sha256-") == 2, "[10] one script and one style block")
    check(f"'{bw.FEATURE_CONDITION}'" in text and all(f"{k}: '{v}'" in text for k, v in bw.LAYER_SET.items()),
          "[10] the page and the package name the same condition and sets")


def main() -> int:
    os.umask(0o077)
    fixed = conv.Inputs().root
    before = file_sha256(fixed / "attempts.jsonl") if (fixed / "attempts.jsonl").is_file() else None
    with tempfile.TemporaryDirectory(prefix="s5_19_2_web_") as name:
        tmp = Path(name).resolve()
        world: list[World] = []
        features_only = tmp / "features_only"

        def build() -> None:
            world.append(World(tmp))

        def features() -> None:
            shutil.copytree(test_features(world[0]), features_only)

        def packages() -> None:
            test_server(tmp, test_packages(world[0], tmp))

        for title, test in (("world", build), ("features", features), ("predictions", lambda: test_predictions(world[0])),
                            ("join", lambda: test_join(world[0])),
                            ("provenance", lambda: test_provenance(world[0], features_only)),
                            ("attempts", lambda: test_attempts(world[0], features_only)),
                            ("console", lambda: test_console(world[0])), ("storage", test_storage),
                            ("read guard", lambda: test_guard(tmp)), ("packages and server", packages),
                            ("page", test_page)):
            print(f"- {title}", flush=True)
            try:
                test()
            except Exception as error:  # noqa: BLE001 -- one broken group is a failure, not the end of the run
                import traceback
                traceback.print_exc()
                check(False, f"{title}: raised {error.__class__.__name__}")
    after = file_sha256(fixed / "attempts.jsonl") if (fixed / "attempts.jsonl").is_file() else None
    check(before == after, "[5] the real attempt record is untouched")
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    for label in FAILURES:
        print(f"  FAILED: {label}")
    if not FAILURES:
        print("All S5-19.2 web viewer synthetic checks passed.")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
