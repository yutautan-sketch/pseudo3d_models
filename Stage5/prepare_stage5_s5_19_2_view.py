#!/usr/bin/env python3
"""S5-19.2: private display data from the saved D2 features, and the shared counts (display plan v3). CPU only.

    python prepare_stage5_s5_19_2_view.py prepare   --npz <D2 NPZ> --private_dir <new private root> --shared_dir <dir>
    python prepare_stage5_s5_19_2_view.py summarize --view_dir <transfer dir> --manifest_sha256 <hash> \
        --log <returned view_log.jsonl> --log_sha256 <hash printed by the viewer> --shared_dir <dir>

prepare   checks the pinned NPZ (plan 5.1), expands only the trained features and common columns of E / E_sa2 / E_sa4,
          fits one label-free PCA per layer on all 18 videos, and writes
            <private_dir>/run_NN/transfer/     the only part that may go to the viewing machine
            <private_dir>/run_NN/local_only/   display ID <-> video ordinal, PCA fit (never transferred)
            <private_dir>/attempts.jsonl       every attempt, failures included (2 at most; plan 7.3)
          Nothing but the attempt record is written unless every check passes.
No teacher H5, checkpoint, T set, random-init feature or GPU is read.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import view_stage5_s5_19_2 as viewer
from stage5.s519p1 import diag as dg

REPO_ROOT = Path(__file__).resolve().parents[1]
S519P1_SHARED = REPO_ROOT / "research/stage5/s5-19.1/shared"
EXTRACT_JSON = S519P1_SHARED / "20261228T150851Z_d2-extract.json"
PROBE_JSON = S519P1_SHARED / "20261228T151832Z_d2-probe.json"

LAYERS = {"decoder_final": ("E", 32), "stem": ("E", 32), "sa2": ("E_sa2", 128), "sa4": ("E_sa4", 512)}
SETS = {"E": "e", "E_sa2": "e_sa2", "E_sa4": "e_sa4"}                    # NPZ prefix -> view set
AP_POSITION = {"E": "decoder_final", "E_sa2": "sa2", "E_sa4": "sa4"}     # where d2-probe records the head AP
COMMON = {"group": (np.int16, ()), "input": (np.float32, (5,)), "positive": (np.bool_, ()),
          "gt_frame": (np.bool_, ()), "head": (np.float32, ())}

N_SELECT = viewer.N_VIDEOS
SELECT_SEED = 20261229
MAX_WINDOWS = 40
MAX_ATTEMPTS = 2
CHUNK = 16_384
AP_TOLERANCE = 1e-9
WALL_LIMIT = 300.0
PRIVATE_LIMIT = 100_000_000
TRANSFER_LIMIT = 50_000_000
SHARED_LIMIT = 50_000

RATIO_MIN = 1e-4            # plan 4.3: fixed display rules, not a significance or stability criterion
TIE_UNDEFINED = 1e-8
TIE_NOTE = 1e-2
NEGATIVE_TOLERANCE = 1e-10
SIGN_TOLERANCE = 1e-9
FLAT_TOLERANCE = 1e-12


class PrepareStop(RuntimeError):
    """A check failed; no display data is written."""


@dataclass(frozen=True)
class Contract:
    """The pinned inputs. The command line cannot change it; the synthetic checks build their own."""

    npz_sha256: str = "45f06e12938fb7bf7bbc13b35fbfa9e1003a7b0c371d3edb0587d49a5083e1e1"
    npz_bytes: int = 509_892_231
    extract_sha256: str = "2c5a253a32b0635a76550bde893c37a1b6d9d2f3d0d846874b434b4c396ade96"
    probe_sha256: str = "c9b24563ed3c36fc95547a6319255d3691c437fd2ed86eaa4751bc1fbc456ed9"
    videos: int = 18
    windows: int = 87
    cap: int = 4096
    fps_windows: int = 226
    # rows, positives, rows in frames with GT
    counts: Mapping[str, tuple[int, int, int]] = field(default_factory=lambda: {
        "E": (356_352, 4_036, 146_961), "E_sa2": (356_352, 2_586, 143_495), "E_sa4": (48_191, 297, 19_830)})


class Deadline:
    def __init__(self, seconds: float = WALL_LIMIT) -> None:
        self.start, self.limit = time.monotonic(), seconds

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def check(self) -> None:
        if self.elapsed() > self.limit:
            raise PrepareStop(f"prepare exceeded its wall limit ({self.limit:.0f} s)")


# ----------------------------------------------------------------------------
# input checks (plan 5.1)
# ----------------------------------------------------------------------------


def array_names() -> set[str]:
    """The 41 arrays written by d2-extract."""
    base = ("group", "positive", "input")
    names = {"fps_all_equal"}
    for prefix in ("E", "T"):
        extra = ("head", "gt_frame") if prefix == "E" else ()
        for suffix, layers in (("", ("stem", "decoder_final")), ("_sa2", ("sa2",)), ("_sa4", ("sa4",))):
            columns = (*base, *extra, *(f"{net}_{layer}" for net in ("trained", "random") for layer in layers))
            names |= {f"{prefix}{suffix}__{c}" for c in columns}
    return names


def expanded_columns(contract: Contract) -> dict[str, tuple[Any, tuple[int, ...]]]:
    """The 20 arrays that are expanded, with dtype and shape."""
    out: dict[str, tuple[Any, tuple[int, ...]]] = {"fps_all_equal": (np.bool_, ())}
    for prefix, (rows, _pos, _gt) in contract.counts.items():
        for name, (dtype, tail) in COMMON.items():
            out[f"{prefix}__{name}"] = (dtype, (rows, *tail))
    for layer, (prefix, dim) in LAYERS.items():
        out[f"{prefix}__trained_{layer}"] = (np.float16, (contract.counts[prefix][0], dim))
    return out


def load_reference(path: Path, sha256: str) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise PrepareStop("a shared S5-19.1 JSON differs from its pinned SHA-256")
    return json.loads(raw)


def load_npz(path: Path, contract: Contract, deadline: Deadline) -> dict[str, np.ndarray]:
    """Hash the whole file, then expand only the planned arrays from the same open file."""
    with open(path, "rb") as handle:
        if os.fstat(handle.fileno()).st_size != contract.npz_bytes:
            raise PrepareStop("the NPZ size differs from the pinned one")
        digest = hashlib.sha256()
        while block := handle.read(1 << 22):
            digest.update(block)
        if digest.hexdigest() != contract.npz_sha256:
            raise PrepareStop("the NPZ differs from its pinned SHA-256")
        deadline.check()
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as payload:
            if len(payload.files) != len(array_names()) or set(payload.files) != array_names():
                raise PrepareStop("the NPZ columns differ from the d2-extract contract")
            data = {}
            for name in expanded_columns(contract):
                data[name] = payload[name]
                deadline.check()
    return data


def check_columns(data: Mapping[str, np.ndarray], contract: Contract) -> None:
    for name, (dtype, shape) in expanded_columns(contract).items():
        a = data[name]
        if a.dtype != np.dtype(dtype) or a.shape != shape:
            raise PrepareStop("a column has another dtype or shape")
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise PrepareStop("a column has a non-finite value")


def check_references(data: Mapping[str, np.ndarray], extract: Mapping[str, Any], probe: Mapping[str, Any],
                     contract: Contract) -> None:
    fps = extract["fps"]
    if extract["npz_sha256"] != contract.npz_sha256 or probe["npz_sha256"] != contract.npz_sha256:
        raise PrepareStop("a shared JSON refers to another NPZ")
    if not (fps["all_equal"] is True and fps["windows"] == fps["equal"] == contract.fps_windows
            and probe["fps_all_equal"] is True and bool(data["fps_all_equal"])):
        raise PrepareStop("the FPS record is not 'all windows equal'")
    for prefix, (rows, positives, gt_rows) in contract.counts.items():
        gt, frame, head = (data[f"{prefix}__{c}"] for c in ("positive", "gt_frame", "head"))
        if (extract["points"][prefix.lower()], extract["positives"][prefix.lower()]) != (rows, positives) \
                or int(gt.sum()) != positives or int(frame.sum()) != gt_rows:
            raise PrepareStop("row, positive or GT-frame counts differ from the records")
        if np.any(gt & ~frame):
            raise PrepareStop("a positive row is outside the frames with GT")
        if head.min() < 0 or head.max() > 1:
            raise PrepareStop("a head probability is outside [0, 1]")


def window_structure(data: Mapping[str, np.ndarray], contract: Contract) -> tuple[np.ndarray, np.ndarray]:
    """(video ordinal of each window in extraction order, window number inside its video)."""
    videos = np.arange(contract.videos)
    for prefix in SETS:
        g = data[f"{prefix}__group"]
        if np.any(np.diff(g.astype(np.int64)) < 0) or not np.array_equal(np.unique(g), videos):
            raise PrepareStop("a set does not hold all videos in order")
    blocks = {}
    for prefix in ("E", "E_sa2"):
        g = data[f"{prefix}__group"]
        if g.size != contract.cap * contract.windows:
            raise PrepareStop("the rows are not windows x cap")
        b = g.reshape(contract.windows, contract.cap)
        if np.any(b != b[:, :1]):
            raise PrepareStop("the video changes inside a window block")
        blocks[prefix] = b[:, 0].astype(np.int64)
    if not np.array_equal(blocks["E"], blocks["E_sa2"]):
        raise PrepareStop("the window blocks of E and E_sa2 belong to different videos")
    first = np.searchsorted(blocks["E"], blocks["E"], side="left")
    return blocks["E"], np.arange(contract.windows) - first


def head_ap_check(data: Mapping[str, np.ndarray], probe: Mapping[str, Any], contract: Contract) -> None:
    """Auxiliary only: an equal AP does not prove the row order or the point correspondence."""
    ones = np.ones(contract.videos)
    for prefix, position in AP_POSITION.items():
        head, gt, group, frame = (data[f"{prefix}__{c}"] for c in ("head", "positive", "group", "gt_frame"))
        for name, keep in (("all_frames", np.ones(gt.size, bool)), ("gt_frames", frame)):
            ap = dg.weighted_ap(dg.rank(head[keep], gt[keep], group[keep]), ones)
            if ap is None or abs(ap - probe["point"][position][name]["head"]["ap"]) > AP_TOLERANCE:
                raise PrepareStop("the head AP differs from d2-probe")


# ----------------------------------------------------------------------------
# selection (plan 3)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Selection:
    groups: tuple[int, ...]
    skipped: int
    primary: tuple[int, ...]          # window number inside the video
    windows: tuple[int, ...]


def select(positive_e: np.ndarray, block_group: np.ndarray, contract: Contract) -> Selection:
    per_window = positive_e.reshape(contract.windows, contract.cap).sum(axis=1)
    per_video = np.bincount(block_group, weights=per_window, minlength=contract.videos)
    order = [int(g) for g in np.random.default_rng(SELECT_SEED).permutation(contract.videos)]
    eligible = [g for g in order if per_video[g] >= 1]
    if len(eligible) < N_SELECT:
        raise PrepareStop("fewer than three videos have a GT positive in E; no smaller sample is drawn")
    groups = tuple(eligible[:N_SELECT])
    windows = tuple(int((block_group == g).sum()) for g in groups)
    if sum(windows) > MAX_WINDOWS:
        raise PrepareStop("the selected videos exceed 40 windows; no other sample is drawn")
    primary = tuple(int(np.argmax(per_window[block_group == g])) for g in groups)      # ties: the first window
    return Selection(groups, order.index(groups[-1]) + 1 - N_SELECT, primary, windows)


# ----------------------------------------------------------------------------
# PCA and colour ranges (plan 4.3)
# ----------------------------------------------------------------------------


def chunks(n: int, size: int = CHUNK):
    return (slice(i, min(i + size, n)) for i in range(0, n, size))


def component_status(values: np.ndarray, k: int, total: float, layer: str) -> tuple[str, str | None, float | None]:
    """(status, reason, explained ratio) of component k; `values`: eigenvalues of the active channels, descending."""
    if total <= 0:
        return "undefined", "no_variance", None
    ratio = min(1.0, float(values[k] / total)) if k < values.size else 0.0
    if layer == "stem" and k == 2:                         # an affine map of two inputs has rank <= 2
        return "undefined", "rank_limit", ratio
    if ratio < RATIO_MIN:
        return "undefined", "low_variance", ratio
    gaps = [abs(float(values[k] - values[j])) / float(values[0]) for j in (k - 1, k + 1) if 0 <= j < values.size]
    if gaps and min(gaps) < TIE_UNDEFINED:
        return "undefined", "tied_eigenvalues", ratio
    return ("near_tie" if gaps and min(gaps) < TIE_NOTE else "shown"), None, ratio


def fix_sign(vector: np.ndarray) -> np.ndarray:
    size = np.abs(vector)
    lead = int(np.flatnonzero(size >= size.max() * (1 - SIGN_TOLERANCE))[0])
    return -vector if vector[lead] < 0 else vector


def clean_eigenvalues(values: np.ndarray, total: float) -> np.ndarray:
    if values.size and values.min() < -NEGATIVE_TOLERANCE * total:
        raise PrepareStop("an eigenvalue is clearly negative")
    return np.maximum(values, 0.0)


def fit_pca(x: np.ndarray, layer: str, *, chunk: int = CHUNK) -> dict[str, Any]:
    """Standardised PCA over all rows, float64. Channels whose stored values are all equal count as zero."""
    n, dim = x.shape
    active = x.min(axis=0) != x.max(axis=0)
    mean = sum((x[s].astype(np.float64).sum(axis=0) for s in chunks(n, chunk)), np.zeros(dim)) / n
    square = np.zeros(dim)
    for s in chunks(n, chunk):
        square += np.square(x[s].astype(np.float64) - mean).sum(axis=0)
    std = np.sqrt(square / n)
    m = int(active.sum())
    corr = np.zeros((m, m))
    for s in chunks(n, chunk):
        z = (x[s][:, active].astype(np.float64) - mean[active]) / std[active]
        corr += z.T @ z
    corr = (corr + corr.T) / (2 * n)
    total = float(np.trace(corr))
    values, vectors = np.linalg.eigh(corr) if m else (np.zeros(0), np.zeros((0, 0)))
    values, vectors = clean_eigenvalues(values[::-1], total), vectors[:, ::-1]
    components = {}
    coefficients = np.zeros((dim, len(viewer.PCS)))
    for k, pc in enumerate(viewer.PCS):
        status, reason, ratio = component_status(values, k, total, layer)
        components[pc] = {"status": status, "reason": reason, "ratio": ratio}
        if status != "undefined":
            coefficients[active, k] = fix_sign(vectors[:, k])
    return {"mean": mean, "std": std, "active": active, "eigenvalues": values, "coefficients": coefficients,
            "components": components, "zero_variance_channels": dim - m}


def project(x: np.ndarray, fit: Mapping[str, Any], *, chunk: int = CHUNK) -> dict[str, np.ndarray]:
    """norm of the stored features, and the defined components only (float64)."""
    n, active = x.shape[0], fit["active"]
    norm, scores = np.empty(n), np.empty((n, len(viewer.PCS)))
    for s in chunks(n, chunk):
        v = x[s].astype(np.float64)
        norm[s] = np.sqrt(np.square(v).sum(axis=1))
        scores[s] = ((v[:, active] - fit["mean"][active]) / fit["std"][active]) @ fit["coefficients"][active]
    return {"norm": norm, **{pc: scores[:, k] for k, pc in enumerate(viewer.PCS)
                             if fit["components"][pc]["status"] != "undefined"}}


def colour_range(values: np.ndarray, *, centred: bool) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    lo, hi = (float(p) for p in np.percentile(v, [1, 99], method="linear"))
    if centred:
        hi = max(abs(lo), abs(hi))
        lo = -hi
    flat = hi - lo <= FLAT_TOLERANCE * max(1.0, abs(lo), abs(hi))
    outside = None if flat else float(np.mean((v < lo) | (v > hi)))
    return {"lo": lo, "hi": hi, "flat": bool(flat), "outside": outside}


def excess_rows(xyz: np.ndarray, group: np.ndarray) -> int:
    """Rows minus distinct xyz triples inside each video, summed over the videos. Videos are never compared."""
    total = 0
    for g in np.unique(group):
        points = xyz[group == g] + np.float32(0)             # -0.0 and 0.0 are one coordinate
        total += len(points) - len(np.unique(points, axis=0))
    return int(total)


# ----------------------------------------------------------------------------
# shared output (plan 5.4): exact keys, no list, no free text
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Leaf:
    kind: str                       # int, num, bool, enum, sha
    lo: float = 0
    hi: float = 1
    allowed: tuple[Any, ...] = ()
    null: bool = False


def check_shared(value: Any, spec: Any, where: str = "shared") -> None:
    if isinstance(spec, dict):
        if not isinstance(value, dict) or set(value) != set(spec):
            raise PrepareStop(f"{where}: the keys differ from the schema")
        for key, sub in spec.items():
            check_shared(value[key], sub, f"{where}.{key}")
        return
    if value is None and spec.null:
        return
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    ok = {"int": number and isinstance(value, int) and spec.lo <= value <= spec.hi,
          "num": number and math.isfinite(value) and spec.lo <= value <= spec.hi,
          "bool": isinstance(value, bool),
          "enum": isinstance(value, str) and value in spec.allowed,
          "sha": isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")}[spec.kind]
    if not ok:
        raise PrepareStop(f"{where}: the value does not fit the schema")


CHECKS = ("reference_json", "npz_sha256", "columns", "counts_fps_probability", "window_structure", "head_ap",
          "selection", "capacity")
PREPARE_SCHEMA = "stage5_s5_19_2_prepare_v1"
FINDINGS_SCHEMA = "stage5_s5_19_2_findings_v1"


def prepare_spec() -> dict[str, Any]:
    ratio, rows = Leaf("num", null=True), Leaf("int", 0, 10_000_000)
    return {
        "schema": Leaf("enum", allowed=(PREPARE_SCHEMA,)),
        "inputs": {k: Leaf("sha") for k in ("npz_sha256", "extract_json_sha256", "probe_json_sha256")},
        "checks": {k: Leaf("enum", allowed=("passed",)) for k in CHECKS},
        "videos": Leaf("int", 1, 1000), "windows": Leaf("int", 1, 100_000),
        "explained_variance": {layer: {pc: {"ratio": ratio, "status": Leaf("enum", allowed=viewer.STATUSES)}
                                       for pc in viewer.PCS} for layer in LAYERS},
        "zero_variance_channels": {layer: Leaf("int", 0, 512) for layer in LAYERS},
        "outside_colour_range": {layer: {m: ratio for m in viewer.FEATURE_MODES} for layer in LAYERS},
        "same_coordinate": {s: {"excess_rows": rows, "rows": rows} for s in SETS.values()},
        "wall_seconds": Leaf("num", 0, 3600),
    }


def findings_spec() -> dict[str, Any]:
    n = Leaf("int", 0, N_SELECT)
    reasons = {r: n for r in viewer.UNDECIDABLE_REASONS.values()}
    return {
        "schema": Leaf("enum", allowed=(FINDINGS_SCHEMA,)), "complete": Leaf("bool"),
        "layers": {layer: {
            "videos_planned": Leaf("int", N_SELECT, N_SELECT), "videos_done": n, "videos_not_done": n,
            "main_mode": Leaf("enum", allowed=("pc1", "norm")),
            "questions": {q: {**{a: n for a in viewer.ANSWERS.values()}, "undecidable_reasons": reasons}
                          for q in viewer.QUESTIONS},
            "support": {m: {**{a: n for a in viewer.SUPPORT_ANSWERS.values()}, "not_applicable": n, "compared": n,
                            "undecidable_reasons": reasons} for m in viewer.SUPPORT_MODES},
        } for layer in LAYERS},
        "exploration_views": Leaf("int", 0, 100_000),
        "viewing": {"minutes": Leaf("num", 0, 100_000), "windows": Leaf("int", 0, 100_000),
                    "estimated_ends": Leaf("int", 0, 100_000), "supplemented_ends": Leaf("int", 0, 100_000)},
    }


def check_findings(payload: Mapping[str, Any]) -> None:
    check_shared(payload, findings_spec())
    for layer in payload["layers"].values():
        done = layer["videos_done"]
        ok = done + layer["videos_not_done"] == N_SELECT
        for q in layer["questions"].values():
            ok &= sum(q[a] for a in viewer.ANSWERS.values()) == done
            ok &= sum(q["undecidable_reasons"].values()) == q["undecidable"]
        for m in layer["support"].values():
            ok &= sum(m[a] for a in viewer.SUPPORT_ANSWERS.values()) + m["not_applicable"] == done
            ok &= m["compared"] == m["same"] + m["different"]
            ok &= sum(m["undecidable_reasons"].values()) == m["undecidable"]
        if not ok:
            raise PrepareStop("the finding counts do not add up")
    if payload["complete"] != all(v["videos_not_done"] == 0 for v in payload["layers"].values()):
        raise PrepareStop("'complete' differs from the counts")


def write_shared(shared_dir: Path, name: str, payload: Mapping[str, Any]) -> Path:
    shared_dir = Path(shared_dir)
    data = (json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    used = sum(p.stat().st_size for p in shared_dir.glob("*.json")) if shared_dir.is_dir() else 0
    if used + len(data) > SHARED_LIMIT:
        raise PrepareStop("the shared files would exceed 50 KB")
    shared_dir.mkdir(parents=True, exist_ok=True)
    while True:                                              # one name per second; an existing file is kept
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = shared_dir / f"{stamp}_{name}.json"
        if not path.exists():
            break
        time.sleep(0.2)
    viewer.write_exclusive(path, data)
    os.chmod(shared_dir, 0o755)                              # shared by design; the private umask does not apply
    os.chmod(path, 0o644)
    return path


# ----------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------


def used_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file())


def compute(data: Mapping[str, np.ndarray], block_group: np.ndarray, block_local: np.ndarray, chosen: Selection,
            contract: Contract, deadline: Deadline) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """(view videos, manifest layers, private fit / shared numbers)."""
    layers: dict[str, Any] = {}
    projected: dict[str, dict[str, np.ndarray]] = {}
    numbers: dict[str, Any] = {"explained_variance": {}, "zero_variance_channels": {}, "outside_colour_range": {}}
    fits = {}
    for layer, (prefix, _dim) in LAYERS.items():
        x = data[f"{prefix}__trained_{layer}"]
        fit = fits[layer] = fit_pca(x, layer)
        deadline.check()
        projected[layer] = project(x, fit)
        deadline.check()
        inputs = data[f"{prefix}__input"]
        meta, outside = {}, {}
        for mode in viewer.FEATURE_MODES:
            c = fit["components"].get(mode, {"status": "shown", "reason": None, "ratio": None})
            if c["status"] == "undefined":
                r = {"lo": None, "hi": None, "flat": False, "outside": None}
            elif mode in ("intensity", "confidence"):
                r = colour_range(inputs[:, 3 if mode == "intensity" else 4], centred=False)
            else:
                r = colour_range(projected[layer][mode], centred=mode in viewer.PCS)
            outside[mode] = r.pop("outside")
            meta[mode] = {**c, **r}
        layers[layer] = meta
        numbers["explained_variance"][layer] = {pc: {"ratio": meta[pc]["ratio"], "status": meta[pc]["status"]}
                                                for pc in viewer.PCS}
        numbers["zero_variance_channels"][layer] = fit["zero_variance_channels"]
        numbers["outside_colour_range"][layer] = outside
        deadline.check()
    numbers["same_coordinate"] = {
        name: {"excess_rows": excess_rows(data[f"{p}__input"][:, :3], data[f"{p}__group"]),
               "rows": contract.counts[p][0]} for p, name in SETS.items()}
    deadline.check()
    row_window = np.repeat(block_local, contract.cap)
    videos = []
    for i, g in enumerate(chosen.groups):
        sets = {}
        for prefix, set_name in SETS.items():
            keep = data[f"{prefix}__group"] == g
            inputs = data[f"{prefix}__input"][keep]
            arrays = {"xyz": inputs[:, :3], "gt": data[f"{prefix}__positive"][keep],
                      "gt_frame": data[f"{prefix}__gt_frame"][keep], "prob": data[f"{prefix}__head"][keep],
                      "window": np.full(int(keep.sum()), -1) if prefix == "E_sa4" else row_window[keep],
                      "intensity": inputs[:, 3], "confidence": inputs[:, 4]}
            for layer in viewer.SET_LAYERS[set_name]:
                arrays.update({f"{layer}__{m}": v[keep] for m, v in projected[layer].items()})
            layout = viewer.expected_arrays(set_name, layers)
            sets[set_name] = {k: np.ascontiguousarray(a).astype(layout[k][0]) for k, a in arrays.items()}
        videos.append({"display_id": f"v{i + 1}", "windows": chosen.windows[i], "primary_window": chosen.primary[i],
                       "sets": sets})
    return videos, layers, {"fits": fits, "numbers": numbers}


def fit_bytes(fits: Mapping[str, Any]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **{f"{layer}__{k}": fit[k] for layer, fit in fits.items()
                        for k in ("mean", "std", "active", "eigenvalues", "coefficients")})
    return buffer.getvalue()


def start_attempt(root: Path, second: bool) -> int:
    path = viewer.private_dir(root) / "attempts.jsonl"
    done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    number = 1 + sum(1 for r in done if r["event"] == "start")
    if number > MAX_ATTEMPTS:
        raise PrepareStop("both prepare attempts are used")
    if (number == 2) != second:
        raise PrepareStop("a second attempt needs --second_attempt, after the approval of plan 7.3" if number == 2
                          else "--second_attempt is given but there is no first attempt")
    record_attempt(root, number, "start")
    return number


def record_attempt(root: Path, number: int, event: str) -> None:
    fd = os.open(Path(root) / "attempts.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "wb") as handle:
        utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        handle.write((json.dumps({"attempt": number, "event": event, "utc": utc}) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())


def run_prepare(npz: Path, private_root: Path, shared_dir: Path, *, contract: Contract, extract_json: Path,
                probe_json: Path, second: bool = False, synthetic: bool = False) -> dict[str, Any]:
    npz, private_root = Path(npz), Path(private_root)
    if not npz.is_file():
        raise PrepareStop("the NPZ is not a file")
    number = start_attempt(private_root, second)
    try:
        result = _prepare(npz, private_root, shared_dir, number, contract, extract_json, probe_json, synthetic)
    except BaseException as error:
        record_attempt(private_root, number, f"failed:{error.__class__.__name__}")
        raise
    record_attempt(private_root, number, "complete")
    return result


def _prepare(npz: Path, root: Path, shared_dir: Path, number: int, contract: Contract, extract_json: Path,
             probe_json: Path, synthetic: bool) -> dict[str, Any]:
    deadline = Deadline()
    extract = load_reference(extract_json, contract.extract_sha256)
    probe = load_reference(probe_json, contract.probe_sha256)
    data = load_npz(npz, contract, deadline)
    check_columns(data, contract)
    check_references(data, extract, probe, contract)
    block_group, block_local = window_structure(data, contract)
    head_ap_check(data, probe, contract)
    chosen = select(data["E__positive"], block_group, contract)
    deadline.check()
    videos, layers, private = compute(data, block_group, block_local, chosen, contract, deadline)
    files = viewer.build_view(videos, layers, synthetic=synthetic)
    mapping = {"display_ids": {f"v{i + 1}": {"video_ordinal": g,
                                             "first_window": int(np.flatnonzero(block_group == g)[0])}
                               for i, g in enumerate(chosen.groups)},
               "skipped_videos": chosen.skipped, "numpy": np.__version__, "npz_sha256": contract.npz_sha256,
               "layers": layers}
    local = {"mapping.json": (json.dumps(mapping, indent=1, allow_nan=False) + "\n").encode(),
             "pca_fit.npz": fit_bytes(private["fits"])}
    transfer = sum(map(len, files.values()))
    if transfer > TRANSFER_LIMIT or used_bytes(root) + transfer + sum(map(len, local.values())) > PRIVATE_LIMIT:
        raise PrepareStop("the output would exceed the capacity limit")
    shared = {"schema": PREPARE_SCHEMA,
              "inputs": {"npz_sha256": contract.npz_sha256, "extract_json_sha256": contract.extract_sha256,
                         "probe_json_sha256": contract.probe_sha256},
              "checks": {k: "passed" for k in CHECKS}, "videos": contract.videos, "windows": contract.windows,
              **private["numbers"], "wall_seconds": round(deadline.elapsed(), 1)}
    check_shared(shared, prepare_spec())
    deadline.check()
    run = viewer.private_dir(root / f"run_{number:02d}", new=True)
    viewer.private_dir(run / "local_only", new=True)
    for name, blob in local.items():
        viewer.write_exclusive(run / "local_only" / name, blob)
    manifest_sha = viewer.write_view(run / "transfer", files)
    viewer.verify_view(run / "transfer", manifest_sha)
    path = write_shared(shared_dir, "prepare", shared)
    return {"transfer_dir": run / "transfer", "manifest_sha256": manifest_sha, "transfer_bytes": transfer,
            "shared": path}


# ----------------------------------------------------------------------------
# summarize
# ----------------------------------------------------------------------------


def findings(records: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any], manifest_sha256: str
             ) -> dict[str, Any]:
    """Counts per layer over the three videos; a cell that was not done is counted as such, never filled in."""
    cells = viewer.answered_cells(records, manifest_sha256)
    ids = {v["display_id"] for v in manifest["videos"]}
    for (display_id, _layer), record in cells.items():
        if display_id not in ids:
            raise PrepareStop("an answer refers to an unknown display ID")
        viewer.check_answer(record, manifest["layers"])

    def count(items: Sequence[Mapping[str, Any]], answers: Sequence[str]) -> dict[str, Any]:
        return {**{a: sum(1 for i in items if i["answer"] == a) for a in answers},
                "undecidable_reasons": {r: sum(1 for i in items if i["answer"] == "undecidable" and i["reason"] == r)
                                        for r in viewer.UNDECIDABLE_REASONS.values()}}

    layers = {}
    for layer in LAYERS:
        done = [r for (_id, name), r in cells.items() if name == layer]
        support = {}
        for mode in viewer.SUPPORT_MODES:
            c = count([r["support"][mode] for r in done], (*viewer.SUPPORT_ANSWERS.values(), "not_applicable"))
            support[mode] = {**c, "compared": c["same"] + c["different"]}
        layers[layer] = {"videos_planned": N_SELECT, "videos_done": len(done), "videos_not_done": N_SELECT - len(done),
                         "main_mode": viewer.main_mode(manifest["layers"], layer),
                         "questions": {q: count([r["answers"][q] for r in done], tuple(viewer.ANSWERS.values()))
                                       for q in viewer.QUESTIONS}, "support": support}
    viewing = viewer.viewing_summary(records)
    if viewing["unresolved"]:
        raise PrepareStop("a window without a recorded end is neither supplemented nor accepted as an estimate")
    payload = {"schema": FINDINGS_SCHEMA, "complete": all(v["videos_not_done"] == 0 for v in layers.values()),
               "layers": layers, "exploration_views": len(viewer.exploration_views(records, manifest_sha256)),
               "viewing": {"minutes": round(viewing["seconds"] / 60, 1), "windows": viewing["windows"],
                           "estimated_ends": viewing["estimated"], "supplemented_ends": viewing["supplemented"]}}
    check_findings(payload)
    return payload


def run_summarize(view_dir: Path, manifest_sha256: str, log: Path, log_sha256: str, shared_dir: Path, *,
                  allow_synthetic: bool = False) -> tuple[Path, dict[str, Any]]:
    manifest, _data = viewer.verify_view(view_dir, manifest_sha256)
    if manifest["synthetic"] and not allow_synthetic:
        raise PrepareStop("this is synthetic view data; its answers are not findings")
    raw = Path(log).read_bytes()
    if viewer.sha256_bytes(raw) != log_sha256:
        raise PrepareStop("the returned log differs from the hash printed on the viewing machine")
    payload = findings(viewer.parse_log(raw), manifest, manifest_sha256)
    return write_shared(shared_dir, "findings", payload), payload


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--npz", required=True)
    p.add_argument("--private_dir", required=True)
    p.add_argument("--shared_dir", required=True)
    p.add_argument("--second_attempt", action="store_true", help="only after the approval of plan 7.3")
    s = sub.add_parser("summarize")
    s.add_argument("--view_dir", required=True)
    s.add_argument("--manifest_sha256", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--log_sha256", required=True)
    s.add_argument("--shared_dir", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "prepare":
            root = Path(args.private_dir).resolve()
            if root == REPO_ROOT or REPO_ROOT in root.parents:
                raise PrepareStop("the private directory must be outside the Git work tree")
            r = run_prepare(Path(args.npz), root, Path(args.shared_dir), contract=Contract(),
                            extract_json=EXTRACT_JSON, probe_json=PROBE_JSON, second=args.second_attempt)
            print(f"prepare complete; transfer only: {r['transfer_dir']} ({r['transfer_bytes'] / 1e6:.1f} MB)")
            print(f"manifest sha256 {r['manifest_sha256']}")
            print(f"shared {r['shared']}")
        else:
            path, payload = run_summarize(Path(args.view_dir), args.manifest_sha256, Path(args.log), args.log_sha256,
                                          Path(args.shared_dir))
            print(f"findings complete {payload['complete']}; shared {path}")
        return 0
    except (PrepareStop, viewer.ViewerStop) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
