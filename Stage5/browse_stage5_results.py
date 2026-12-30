#!/usr/bin/env python3
"""S5-19.2: free browsing of saved Stage 5 results in a local web page (web viewer plan v3). numpy + stdlib only.

    python browse_stage5_results.py --data <parent dir>            verify every package, then serve on 127.0.0.1
    python browse_stage5_results.py --list <parent dir>            what is kept here (kind, date, size, manifest hash)
    python browse_stage5_results.py --make_synthetic <new dir>     made-up packages of realistic size, no real data

<parent dir> holds the package directories browse_<kind>_<first 12 digits of the manifest hash>. A package is a
manifest.json and one little-endian file per array. Nothing is asked, logged or written while browsing.

Serving: GET only; the page itself holds no data; every other request needs the token of this start in a header, the
exact Host, and no foreign Origin. Arrays are named by numbers of the verified catalogue, never by a path, and are
hashed again each time they are sent.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "stage5_browse_package_v1"
MANIFEST_NAME = "manifest.json"
PAGE = Path(__file__).resolve().with_name("browse_stage5_results.html")
PACKAGE_DIR = re.compile(r"^browse_(features|predictions)_([0-9a-f]{12})$")
VIDEO_ID = re.compile(r"^v\d{2}$")
CONDITION_ID = re.compile(r"^(C0|C1-1)_s(042|100|200)_e(05|10|20)$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")

CONDITIONS = tuple({"id": f"{p}_s{s:03d}_e{e:02d}", "preset": p, "seed": s, "epoch": e}
                   for p in ("C0", "C1-1") for s in (42, 100, 200) for e in (5, 10, 20))
FEATURE_CONDITION = "C0_s042_e10"
LAYER_SET = {"decoder_final": "e", "stem": "e", "sa2": "e_sa2", "sa4": "e_sa4"}
PCS = ("pc1", "pc2", "pc3")
MODES = ("norm", *PCS, "intensity", "confidence")
STATUSES = ("shown", "near_tie", "undefined")
REASONS = (None, "no_variance", "low_variance", "tied_eigenvalues", "rank_limit")
STATE_BACKGROUND, STATE_GT, STATE_IGNORE = 0, 1, 2
COUNT_KEYS = ("tp", "fp", "fn", "tn", "ignore")
PACKAGE_LIMIT = 1_000_000_000              # everything that goes to the Mac (plan 5.3), manifests included
CHUNK = 1 << 22


class BrowseStop(RuntimeError):
    """The data or the request is not what the plan allows. The message never holds a path, a name or a token."""


# ----------------------------------------------------------------------------
# layout: which arrays a point set holds
# ----------------------------------------------------------------------------


def expected_arrays(kind: str, set_name: str, layers: Mapping[str, Any] | None) -> dict[str, tuple[str, int]]:
    """name -> (dtype, values per point)."""
    if kind == "predictions":
        return {"xyz": ("<f4", 3), "frame": ("<u2", 1), "state": ("|u1", 1), "labels": ("<u4", 1),
                **{f"prob_{c['id']}": ("<f4", 1) for c in CONDITIONS}}
    out = {"xyz": ("<f4", 3), "state": ("|u1", 1), "gt_frame": ("|u1", 1), "window": ("<i2", 1), "prob": ("<f4", 1),
           "intensity": ("<f4", 1), "confidence": ("<f4", 1)}
    for layer, name in LAYER_SET.items():
        if name == set_name:
            out[f"{layer}__norm"] = ("<f4", 1)
            out.update({f"{layer}__{pc}": ("<f4", 1) for pc in PCS if layers[layer][pc]["status"] != "undefined"})
    return out


def sets_of(kind: str) -> tuple[str, ...]:
    return ("full",) if kind == "predictions" else ("e", "e_sa2", "e_sa4")


def row_bytes(kind: str, set_name: str, layers: Mapping[str, Any] | None = None) -> int:
    return sum(np.dtype(d).itemsize * k for d, k in expected_arrays(kind, set_name, layers).values())


def pack_labels(labels: Sequence[np.ndarray]) -> np.ndarray:
    """Bit k is the saved label of CONDITIONS[k]; the bits above stay 0."""
    if len(labels) != len(CONDITIONS):
        raise BrowseStop("the labels of every condition are needed")
    out = np.zeros(labels[0].size, dtype=np.uint32)
    for k, label in enumerate(labels):
        out |= np.asarray(label, dtype=bool).astype(np.uint32) << np.uint32(k)
    return out


def unpack_label(packed: np.ndarray, k: int) -> np.ndarray:
    return ((packed >> np.uint32(k)) & np.uint32(1)).astype(bool)


def count_labels(state: np.ndarray, label: np.ndarray) -> dict[str, int]:
    """TP / FP / FN / TN over the valid points only; ignore points are counted apart."""
    gt, background, label = state == STATE_GT, state == STATE_BACKGROUND, np.asarray(label, dtype=bool)
    return {"tp": int(np.sum(gt & label)), "fp": int(np.sum(background & label)), "fn": int(np.sum(gt & ~label)),
            "tn": int(np.sum(background & ~label)), "ignore": int(np.sum(state == STATE_IGNORE))}


def cloud_counts(kind: str, arrays: Mapping[str, np.ndarray]) -> dict[str, dict[str, int]]:
    if kind == "predictions":
        return {c["id"]: count_labels(arrays["state"], unpack_label(arrays["labels"], k))
                for k, c in enumerate(CONDITIONS)}
    return {FEATURE_CONDITION: count_labels(arrays["state"], arrays["prob"] > 0.5)}


def check_values(kind: str, set_name: str, arrays: Mapping[str, np.ndarray], windows: int | None) -> None:
    for a in arrays.values():
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise BrowseStop("an array has a non-finite value")
    if np.any(arrays["state"] > STATE_IGNORE):
        raise BrowseStop("a point state is unknown")
    for name, a in arrays.items():
        if name.startswith("prob") and a.size and (a.min() < 0 or a.max() > 1):
            raise BrowseStop("a probability is outside [0, 1]")
    if kind == "predictions":
        if np.any(arrays["labels"] >> np.uint32(len(CONDITIONS))):
            raise BrowseStop("a label bit above the last condition is set")
        return
    if np.any(arrays["state"] == STATE_IGNORE) or np.any(arrays["gt_frame"] > 1):
        raise BrowseStop("a feature point is marked ignore, or a flag is not 0 / 1")
    w = arrays["window"]
    if set_name == "e_sa4":
        if np.any(w != -1):
            raise BrowseStop("the windows of SA4 are unknown and must be -1")
    elif not np.array_equal(np.unique(w), np.arange(windows)):
        raise BrowseStop("the window numbers are not 0 .. n-1")


# ----------------------------------------------------------------------------
# manifest
# ----------------------------------------------------------------------------


def _keys(value: Any, keys: set[str], what: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise BrowseStop(f"{what}: the keys differ from the schema")


def _count(value: Any, low: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= low


def check_layers(layers: Any) -> None:
    _keys(layers, set(LAYER_SET), "layers")
    for layer, modes in layers.items():
        _keys(modes, set(MODES), "layer modes")
        for mode, m in modes.items():
            _keys(m, {"status", "reason", "ratio", "flat", "lo", "hi"}, "mode")
            if m["status"] not in STATUSES or m["reason"] not in REASONS or not isinstance(m["flat"], bool) \
                    or (m["status"] == "undefined") != (m["reason"] is not None) \
                    or (mode not in PCS and m["status"] != "shown"):
                raise BrowseStop("a mode record is malformed")
            if m["status"] != "undefined" and not (np.isfinite(m["lo"]) and np.isfinite(m["hi"]) and m["lo"] <= m["hi"]):
                raise BrowseStop("a colour range is malformed")
    if layers["stem"]["pc3"]["status"] != "undefined":
        raise BrowseStop("stem PC3 must not be displayed")


def check_manifest(m: Any, kind: str) -> None:
    _keys(m, {"schema", "kind", "synthetic", "created_utc", "link", "conditions", "layers", "clouds"}, "manifest")
    if m["schema"] != SCHEMA or m["kind"] != kind or not isinstance(m["synthetic"], bool) \
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(m["created_utc"])) \
            or not HEX64.match(str(m["link"])):
        raise BrowseStop("the manifest head is malformed")
    wanted = list(CONDITIONS) if kind == "predictions" else [c for c in CONDITIONS if c["id"] == FEATURE_CONDITION]
    if m["conditions"] != wanted:
        raise BrowseStop("the conditions differ from the approved ones")
    if kind == "features":
        check_layers(m["layers"])
    elif m["layers"] is not None:
        raise BrowseStop("a prediction package has no layers")
    if not isinstance(m["clouds"], list) or not m["clouds"]:
        raise BrowseStop("the package holds no points")
    seen = set()
    for c in m["clouds"]:
        _keys(c, {"video", "set", "points", "windows", "frames", "counts", "arrays"}, "point set")
        key = (c["video"], c["set"])
        if not VIDEO_ID.match(str(c["video"])) or c["set"] not in sets_of(kind) or key in seen \
                or not _count(c["points"], 1):
            raise BrowseStop("a point set is malformed or repeated")
        seen.add(key)
        if kind == "features" and not (_count(c["windows"], 1) and c["frames"] is None):
            raise BrowseStop("a feature point set needs its window count and has no frame numbers")
        if kind == "predictions" and not (c["windows"] is None and isinstance(c["frames"], list)
                                          and len(c["frames"]) == 2 and all(_count(f) for f in c["frames"])):
            raise BrowseStop("a prediction point set needs its frame range and has no window")
        _keys(c["counts"], {x["id"] for x in wanted}, "counts")
        for v in c["counts"].values():
            _keys(v, set(COUNT_KEYS), "counts")
            if not all(_count(n) for n in v.values()) or sum(v.values()) != c["points"]:
                raise BrowseStop("the counts do not add up to the points")
        layout = expected_arrays(kind, c["set"], m["layers"])
        _keys(c["arrays"], set(layout), "arrays")
        for name, a in c["arrays"].items():
            _keys(a, {"file", "dtype", "width", "bytes", "sha256"}, "array")
            dtype, width = layout[name]
            if a["file"] != f"{c['video']}_{c['set']}_{name}.bin" or (a["dtype"], a["width"]) != (dtype, width) \
                    or a["bytes"] != c["points"] * width * np.dtype(dtype).itemsize or not HEX64.match(str(a["sha256"])):
                raise BrowseStop("an array record is malformed")
    videos = {v for v, _ in seen}
    if len(seen) != len(videos) * len(sets_of(kind)):
        raise BrowseStop("a video lacks one of its point sets")


# ----------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------


def private_dir(path: Path, *, new: bool = False) -> Path:
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=not new)
    os.chmod(path, 0o700)
    return path


def write_exclusive(path: Path, data: Any) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def read_plain(path: Path) -> bytes:
    """A regular file, never through a symlink."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as error:
        raise BrowseStop("a package file is missing, unreadable or a symlink") from error
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise BrowseStop("a package entry is not a regular file")
        return handle.read()


def sha256(data: Any) -> str:
    return hashlib.sha256(data).hexdigest()


def junk(name: str) -> bool:
    return name == ".DS_Store" or name.startswith("._")          # Finder files; never read or served


class PackageWriter:
    """Writes one package into a partial directory; `finish` verifies it and gives it its final name."""

    def __init__(self, parent: Path, kind: str, *, synthetic: bool, link: str, layers: Mapping[str, Any] | None = None
                 ) -> None:
        self.parent, self.kind, self.layers = Path(parent), kind, layers
        self.head = {"schema": SCHEMA, "kind": kind, "synthetic": bool(synthetic), "link": link,
                     "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.clouds: list[dict[str, Any]] = []
        self.written: list[str] = []
        self.dir = private_dir(self.parent / f"partial_{kind}_{secrets.token_hex(4)}", new=True)
        self.final: Path | None = None

    def _write(self, name: str, data: Any) -> str:
        self.written.append(name)                                 # before the write, so that abort() finds it
        write_exclusive(self.dir / name, data)
        return sha256(data)

    def add(self, video: str, set_name: str, arrays: Mapping[str, np.ndarray], *, windows: int | None = None) -> None:
        layout = expected_arrays(self.kind, set_name, self.layers)
        if set(arrays) != set(layout):
            raise BrowseStop("the arrays of a point set differ from the layout")
        points = int(arrays["state"].size)
        records = {}
        check_values(self.kind, set_name, arrays, windows)
        for name, (dtype, width) in layout.items():
            a = np.ascontiguousarray(arrays[name])
            if a.dtype != np.dtype(dtype) or a.shape != ((points, width) if width > 1 else (points,)):
                raise BrowseStop("an array has another dtype or shape")
            file = f"{video}_{set_name}_{name}.bin"
            digest = self._write(file, memoryview(a).cast("B"))
            records[name] = {"file": file, "dtype": dtype, "width": width, "bytes": int(a.nbytes), "sha256": digest}
        frames = [int(arrays["frame"].min()), int(arrays["frame"].max())] if self.kind == "predictions" else None
        self.clouds.append({"video": video, "set": set_name, "points": points, "windows": windows, "frames": frames,
                            "counts": cloud_counts(self.kind, arrays), "arrays": records})

    def manifest(self) -> bytes:
        conditions = [c for c in CONDITIONS if self.kind == "predictions" or c["id"] == FEATURE_CONDITION]
        payload = {**self.head, "conditions": conditions, "layers": self.layers,
                   "clouds": sorted(self.clouds, key=lambda c: (c["video"], c["set"]))}
        return (json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()

    def finish(self) -> Path:
        digest = self._write(MANIFEST_NAME, self.manifest())
        load_package(self.dir, digest, deep=True)                 # read back from the disk, counts included
        final = self.parent / f"browse_{self.kind}_{digest[:12]}"
        if final.exists():
            raise BrowseStop("a package of this name exists; it is not overwritten")
        self.final = final                                        # from here on abort() looks there as well
        os.rename(self.dir, final)
        return final

    def abort(self) -> None:
        """Removes only what this writer made."""
        for directory in (self.dir, self.final):
            if directory is not None and directory.is_dir():
                for name in self.written:
                    (directory / name).unlink(missing_ok=True)
                directory.rmdir()


def load_package(directory: Path, digest: str, *, deep: bool = False) -> dict[str, Any]:
    """Every file is hashed and its values are checked. `digest`: the manifest hash or its first 12 digits."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise BrowseStop("a package is not a plain directory")
    raw = read_plain(directory / MANIFEST_NAME)
    if len(digest) < 12 or not sha256(raw).startswith(digest):
        raise BrowseStop("the manifest differs from its hash")
    try:
        manifest = json.loads(raw)
    except ValueError as error:
        raise BrowseStop("the manifest is not JSON") from error
    kind = manifest.get("kind") if isinstance(manifest, dict) else None
    if kind not in ("features", "predictions"):
        raise BrowseStop("the package kind is unknown")
    check_manifest(manifest, kind)
    names = {MANIFEST_NAME} | {a["file"] for c in manifest["clouds"] for a in c["arrays"].values()}
    if {p.name for p in directory.iterdir() if not junk(p.name)} != names:
        raise BrowseStop("the package has a missing or an unknown file")
    for c in manifest["clouds"]:
        arrays = {}
        for name, a in c["arrays"].items():
            blob = read_plain(directory / a["file"])
            if len(blob) != a["bytes"] or sha256(blob) != a["sha256"]:
                raise BrowseStop("a package file differs from the manifest")
            arrays[name] = np.frombuffer(blob, dtype=a["dtype"]).reshape((-1, a["width"]) if a["width"] > 1 else -1)
        check_values(kind, c["set"], arrays, c["windows"])
        if deep and cloud_counts(kind, arrays) != c["counts"]:
            raise BrowseStop("the counts differ from the points")
    return manifest


# ----------------------------------------------------------------------------
# catalogue
# ----------------------------------------------------------------------------


def package_dirs(parent: Path) -> list[tuple[Path, str]]:
    parent = Path(parent)
    if parent.is_symlink() or not parent.is_dir():
        raise BrowseStop("the data directory is not a plain directory")
    found = []
    for p in sorted(parent.iterdir()):
        match = PACKAGE_DIR.match(p.name)
        if match:
            found.append((p, match.group(2)))
    if not found:
        raise BrowseStop("the data directory holds no package")
    return found


class Catalogue:
    """The verified packages; the only way from a request to a file is through `files`."""

    def __init__(self, parent: Path) -> None:
        start = time.monotonic()
        self.packages: list[dict[str, Any]] = []
        self.files: dict[tuple[int, int, str], tuple[Path, int, str]] = {}
        self.bytes = 0
        for directory, digest in package_dirs(parent):
            m = load_package(directory, digest)
            p = len(self.packages)
            clouds = []
            for i, c in enumerate(m["clouds"]):
                for name, a in c["arrays"].items():
                    self.files[(p, i, name)] = (directory / a["file"], a["bytes"], a["sha256"])
                    self.bytes += a["bytes"]
                clouds.append({**{k: c[k] for k in ("video", "set", "points", "windows", "frames", "counts")},
                               "arrays": {n: {"dtype": a["dtype"], "width": a["width"]} for n, a in c["arrays"].items()}})
            self.packages.append({**{k: m[k] for k in ("kind", "synthetic", "link", "conditions", "layers")},
                                  "clouds": clouds})
        kinds = [p["kind"] for p in self.packages]
        if len(set(kinds)) != len(kinds):
            raise BrowseStop("two packages of one kind; keep one of them in this directory")
        if len({p["synthetic"] for p in self.packages}) != 1:
            raise BrowseStop("synthetic and real packages are not shown together")
        if len({p["link"] for p in self.packages}) != 1:
            raise BrowseStop("the packages do not share their video numbering")
        self.verify_seconds = time.monotonic() - start

    def public(self) -> bytes:
        return json.dumps({"packages": self.packages, "all_conditions": list(CONDITIONS), "bytes": self.bytes,
                           "synthetic": self.packages[0]["synthetic"],
                           "verify_seconds": round(self.verify_seconds, 2)}, allow_nan=False).encode()

    def array(self, key: tuple[int, int, str]) -> bytes:
        path, size, digest = self.files[key]
        blob = read_plain(path)
        if len(blob) != size or sha256(blob) != digest:
            raise BrowseStop("a package file changed after the start")
        return blob


# ----------------------------------------------------------------------------
# server
# ----------------------------------------------------------------------------


def page_and_policy() -> tuple[bytes, str]:
    """The page and a CSP that allows its own script and style by hash, and connections to this server only."""
    page = PAGE.read_bytes()
    hashes = {}
    for tag in ("script", "style"):
        blocks = re.findall(rb"<%s>(.*?)</%s>" % (tag.encode(), tag.encode()), page, re.S)
        if len(blocks) != 1:
            raise BrowseStop("the page must hold exactly one script and one style block")
        hashes[tag] = base64.b64encode(hashlib.sha256(blocks[0]).digest()).decode()
    policy = (f"default-src 'none'; script-src 'sha256-{hashes['script']}'; style-src 'sha256-{hashes['style']}'; "
              "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
    return page, policy


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, catalogue: Catalogue, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.catalogue = catalogue
        self.token = secrets.token_urlsafe(32)
        self.host = f"127.0.0.1:{self.server_address[1]}"
        self.page, self.policy = page_and_policy()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """No traceback: it could hold a path."""
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            print("a request failed", file=sys.stderr)


ARRAY_URL = re.compile(r"^/api/array/(\d{1,3})/(\d{1,4})/([A-Za-z0-9_-]{1,40})$")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "local", ""
    timeout = 60
    server: Server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """No access log."""

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Also reached for malformed requests and unknown methods; the request is never echoed."""
        self.refuse(code)

    def answer(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        for name, value in (("Content-Type", content_type), ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store"), ("Content-Security-Policy", self.server.policy),
                            ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                            ("Cross-Origin-Resource-Policy", "same-origin"),
                            ("Cross-Origin-Opener-Policy", "same-origin")):
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if getattr(self, "command", None) != "HEAD":
            self.wfile.write(body)

    def refuse(self, code: int) -> None:
        self.close_connection = True                              # a request body, if any, is not read
        self.answer(code, b"refused\n", "text/plain; charset=utf-8")

    def not_get(self) -> None:
        self.refuse(405)

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_TRACE = do_CONNECT = not_get

    def allowed(self, *, token: bool) -> bool:
        hosts, origins = self.headers.get_all("Host") or [], self.headers.get_all("Origin") or []
        if hosts != [self.server.host] or any(o != f"http://{self.server.host}" for o in origins):
            return False
        if (self.headers.get("Sec-Fetch-Site") or "none") not in ("same-origin", "none"):
            return False
        given = self.headers.get("X-Browse-Token") or ""
        return not token or secrets.compare_digest(given.encode("utf-8", "replace"), self.server.token.encode())

    def do_GET(self) -> None:
        if self.path == "/":
            if not self.allowed(token=False):
                return self.refuse(403)
            return self.answer(200, self.server.page, "text/html; charset=utf-8")
        if not self.allowed(token=True):
            return self.refuse(403)
        if self.path == "/api/catalogue":
            return self.answer(200, self.server.catalogue.public(), "application/json")
        match = ARRAY_URL.match(self.path)
        key = (int(match.group(1)), int(match.group(2)), match.group(3)) if match else None
        if key not in self.server.catalogue.files:
            return self.refuse(404)
        try:
            blob = self.server.catalogue.array(key)
        except BrowseStop:
            return self.refuse(409)
        return self.answer(200, blob, "application/octet-stream")


# ----------------------------------------------------------------------------
# synthetic packages
# ----------------------------------------------------------------------------


def synthetic_layers() -> dict[str, Any]:
    def mode(lo: Any, hi: Any, ratio=None, status="shown", reason=None, flat=False) -> dict[str, Any]:
        return {"status": status, "reason": reason, "ratio": ratio, "flat": flat, "lo": lo, "hi": hi}

    layers = {layer: {"norm": mode(0.0, 4.0), "pc1": mode(-3.0, 3.0, 0.5), "pc2": mode(-3.0, 3.0, 0.2),
                      "pc3": mode(-3.0, 3.0, 0.1), "intensity": mode(0.0, 1.0), "confidence": mode(0.0, 1.0)}
              for layer in LAYER_SET}
    layers["stem"]["pc3"] = mode(None, None, 0.0, "undefined", "rank_limit")
    layers["sa4"]["pc2"]["status"] = layers["sa4"]["pc3"]["status"] = "near_tie"
    layers["sa4"]["confidence"] = mode(0.5, 0.5, flat=True)
    return layers


def synthetic_cloud(rng: np.random.Generator, n: int, video: int) -> tuple[np.ndarray, np.ndarray]:
    """A made-up shaft in noise inside the unit sphere: (xyz, is shaft)."""
    shaft = rng.random(n) < 0.02
    xyz = rng.uniform(-0.55, 0.55, size=(n, 3)).astype(np.float32)
    k = int(shaft.sum())
    xyz[shaft] = np.stack([rng.uniform(-0.5, 0.5, k), 0.03 * (video - 9) + rng.normal(0, 0.02, k),
                           rng.normal(0, 0.02, k)], axis=1)
    return xyz, shaft


def make_synthetic(parent: Path, *, videos: int = 18, large: int = 1_000_000, small: int = 325_000,
                   per_window: int = 4096, seed: int = 1) -> list[Path]:
    """v01 and v02 hold `large` points, the others `small`; about 0.7 GB with the default sizes."""
    parent = private_dir(parent, new=True)
    rng = np.random.default_rng(seed)
    link, layers, out = sha256(b"synthetic"), synthetic_layers(), []
    writer = PackageWriter(parent, "features", synthetic=True, link=link, layers=layers)
    for v in range(1, videos + 1):
        windows = 3 + v % 5
        for set_name in sets_of("features"):
            n = windows * (540 if set_name == "e_sa4" else per_window)
            xyz, gt = synthetic_cloud(rng, n, v)
            arrays = {"xyz": xyz, "state": gt.astype(np.uint8), "gt_frame": np.ones(n, np.uint8),
                      "window": np.full(n, -1, "<i2") if set_name == "e_sa4"
                      else np.repeat(np.arange(windows), per_window).astype("<i2"),
                      "prob": np.clip(0.25 + 0.4 * gt + rng.normal(0, 0.15, n), 0, 1).astype("<f4"),
                      "intensity": rng.random(n, dtype=np.float32),
                      "confidence": np.full(n, 0.5, "<f4") if set_name == "e_sa4" else rng.random(n, dtype=np.float32)}
            for layer, name in LAYER_SET.items():
                if name == set_name:
                    arrays[f"{layer}__norm"] = (2 + xyz[:, 0] + rng.normal(0, 0.3, n)).astype("<f4")
                    for i, pc in enumerate(PCS):
                        if layers[layer][pc]["status"] != "undefined":
                            arrays[f"{layer}__{pc}"] = (3 * xyz[:, i] + (1.5 * gt if i == 0 else 0)
                                                        + rng.normal(0, 0.3, n)).astype("<f4")
            writer.add(f"v{v:02d}", set_name, arrays, windows=windows)
    out.append(writer.finish())
    writer = PackageWriter(parent, "predictions", synthetic=True, link=link)
    for v in range(1, videos + 1):
        n = large if v <= 2 else small
        xyz, gt = synthetic_cloud(rng, n, v)
        state = gt.astype(np.uint8)
        state[rng.random(n) < 0.003] = STATE_IGNORE
        probs = {}
        for k, c in enumerate(CONDITIONS):
            noise = rng.normal(0, 0.12 + 0.005 * k, n).astype(np.float32)
            probs[c["id"]] = np.clip(0.2 + (0.25 + 0.01 * k) * gt + noise, 0, 1).astype("<f4")
        writer.add(f"v{v:02d}", "full", {
            "xyz": xyz, "frame": np.sort(rng.integers(0, 60, n)).astype("<u2"), "state": state,
            "labels": pack_labels([probs[c["id"]] > 0.5 for c in CONDITIONS]),
            **{f"prob_{name}": p for name, p in probs.items()}})
    out.append(writer.finish())
    return out


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------


def print_list(parent: Path) -> None:
    """What is kept here. The arrays are not read; use --data to verify them."""
    total = 0
    for directory, digest in package_dirs(parent):
        raw = read_plain(directory / MANIFEST_NAME)
        if not sha256(raw).startswith(digest):
            raise BrowseStop("the manifest differs from its hash")
        m = json.loads(raw)
        check_manifest(m, PACKAGE_DIR.match(directory.name).group(1))
        size = sum(p.lstat().st_size for p in directory.iterdir())
        total += size
        print(f"{m['kind']:<12} manifest {digest}  created {m['created_utc']}  {size / 1e6:8.1f} MB  "
              f"videos {len({c['video'] for c in m['clouds']})}  synthetic {m['synthetic']}")
    print(f"total {total / 1e6:.1f} MB")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", metavar="DIR")
    group.add_argument("--list", metavar="DIR")
    group.add_argument("--make_synthetic", metavar="NEW_DIR")
    parser.add_argument("--port", type=int, default=0, help="default: a free port")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.make_synthetic:
            for path in make_synthetic(Path(args.make_synthetic)):
                print(f"synthetic package {path.name}")
            return 0
        if args.list:
            print_list(Path(args.list))
            return 0
        catalogue = Catalogue(Path(args.data))
        server = Server(catalogue, args.port)
    except BrowseStop as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2
    except OSError as error:                                      # e.g. the port is in use; no path is printed
        print(f"STOP: {error.__class__.__name__}", file=sys.stderr)
        return 2
    print(f"verified {', '.join(p['kind'] for p in catalogue.packages)}; synthetic {catalogue.packages[0]['synthetic']}; "
          f"{catalogue.bytes / 1e6:.1f} MB in {catalogue.verify_seconds:.1f} s; python {sys.version.split()[0]}, "
          f"numpy {np.__version__}")
    print("open this address in the browser (valid until this program ends; Ctrl-C ends it):")
    print(f"  http://{server.host}/#t={server.token}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nended")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
