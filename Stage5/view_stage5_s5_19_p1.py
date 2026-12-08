#!/usr/bin/env python3
"""S5-19.1 3D viewer for the blinded A/B visual review (viewer spec v2; report 17, 19).

Standalone: Python standard library + numpy; pyvista only for the window. No Stage5 import, no torch, no network
module. Copy this one file to the viewing machine together with the private `view/` directory made by
`analyze_stage5_s5_19_p1.py prepare-view` (U5: Ubuntu <-> Mac only, never through the container or the chat).

    python view_stage5_s5_19_p1.py --view_dir <view dir> --log_dir <private dir for the log>
    python view_stage5_s5_19_p1.py --view_dir ... --log_dir ... --status          # progress only, no window
    python view_stage5_s5_19_p1.py --view_dir ... --log_dir ... --break_lock      # after checking no viewer runs
    python view_stage5_s5_19_p1.py --view_dir ... --log_dir ... --recover_tail    # a cut-off last line (kept aside)
    python view_stage5_s5_19_p1.py --make_synthetic <new dir> [--synthetic_pairs 4 --synthetic_points 150000]
        synthetic view data for the operation check and the time estimate (viewer spec 9.3); no real data

Per pair (display order of the plan), two stages:
  stage 1  GT not shown: A | B and the faint background only (no GT, no annotation-dependent layer). Close the
           window, then answer q1, a_localizable, b_localizable. The record is appended and fsync'ed BEFORE GT is
           unlocked; a `gt_reveal` record follows (fsync'ed) and only then the window opens with GT.
  stage 2  GT shown: GT | A | B, GT overlay on A / B (checkbox). Close the window, then answer q2-q5, gt_doubt, note,
           and an optional correction of q1 (kept as a separate record; the stage-1 answer is never replaced).
Resume never goes back to stage 1 once stage 1 of a pair was saved. The state is re-derived from the log at every
start (no state file). Nothing is printed except display ids, stage, progress and hashes.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

VIEWER_VERSION = "s5_19_1_viewer_v1"
SCORING_SCHEMA = "s5_19_1_scoring_v1"
VIEW_DATA_VERSION = "s5_19_1_view_data_v1"
MANIFEST_SCHEMA = "s5_19_1_view_manifest_v1"
MANIFEST_NAME = "view_manifest.json"
LOG_NAME = "findings_log.jsonl"
LOCK_NAME = "findings_log.lock"
GENESIS = "0" * 64

PAIR_ARRAYS = {               # name -> (dtype, trailing shape)
    "xyz": ("float32", (3,)),
    "frame": ("int32", ()),
    "gt": ("uint8", ()),
    "valid": ("uint8", ()),
    "a": ("uint8", ()),
    "b": ("uint8", ()),
}
BYTES_PER_POINT = sum(np.dtype(d).itemsize * int(np.prod(s or (1,))) for d, s in PAIR_ARRAYS.values())   # 20

CHOICE = ("A", "B", "same", "undecidable")
LOCALIZABLE = ("possible", "difficult", "undecidable")
GT_DOUBT = ("yes", "no", "undecidable")
STAGE1_FIELDS = {"q1_presence_position": CHOICE, "a_localizable": LOCALIZABLE, "b_localizable": LOCALIZABLE}
STAGE2_FIELDS = {"q2_gt_agreement": CHOICE, "q3_distractors": CHOICE, "q4_frame_gaps": CHOICE,
                 "q5_overall": CHOICE, "gt_doubt": GT_DOUBT}
QUESTIONS = {
    "q1_presence_position": "q1 presence and rough position readable (which is better)",
    "a_localizable": "A: femur localizable",
    "b_localizable": "B: femur localizable",
    "q2_gt_agreement": "q2 agreement with the GT region",
    "q3_distractors": "q3 fewer misleading remote FP / other clusters",
    "q4_frame_gaps": "q4 fewer frame gaps hindering the judgement",
    "q5_overall": "q5 overall for presence and position",
    "gt_doubt": "GT itself doubtful",
}
PAIR_KINDS = ("stage1", "gt_reveal", "stage2", "q1_correction")
SESSION_KINDS = ("session_start", "session_end", "window_open", "window_close", "lock_broken", "recovery")
RECORD_KEYS = {"kind", "display_id", "answers", "utc", "session", "viewer_version", "scoring_schema",
               "plan_sha256", "manifest_sha256", "prev_sha256", "detail"}


class ViewerStop(RuntimeError):
    """A check failed; the viewer stops without writing further records."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ----------------------------------------------------------------------------
# view data: manifest and pair files (verified before any drawing)
# ----------------------------------------------------------------------------


def load_manifest(view_dir: Path) -> tuple[dict[str, Any], str]:
    path = Path(view_dir) / MANIFEST_NAME
    if not path.is_file():
        raise ViewerStop("the view manifest is missing")
    digest = sha256_file(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("view_data_version") != VIEW_DATA_VERSION:
        raise ViewerStop("the view manifest has another schema or data version")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != manifest.get("n_pairs") or not pairs:
        raise ViewerStop("the view manifest pair list is inconsistent")
    ids = [p.get("display_id") for p in pairs]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise ViewerStop("the view manifest display ids repeat or are not in display order")
    for pair in pairs:
        if set(pair) != {"display_id", "file", "sha256", "n_points"} or pair["file"] != f"{pair['display_id']}.npz":
            raise ViewerStop("a view manifest entry has unexpected keys or file name")
    return manifest, digest


def verify_pair_arrays(arrays: dict[str, np.ndarray], n_points: int) -> None:
    if set(arrays) != set(PAIR_ARRAYS):
        raise ViewerStop("a pair file has unexpected or missing arrays")
    for name, (dtype, tail) in PAIR_ARRAYS.items():
        array = arrays[name]
        if array.dtype != np.dtype(dtype) or array.shape != (n_points, *tail):
            raise ViewerStop(f"pair array {name}: dtype or shape differs from the manifest")
    if not np.all(np.isfinite(arrays["xyz"])):
        raise ViewerStop("pair array xyz: non-finite coordinate")
    for name in ("gt", "valid", "a", "b"):
        if np.any(arrays[name] > 1):
            raise ViewerStop(f"pair array {name}: not a 0/1 mask")
    if np.any(arrays["frame"] < 0):
        raise ViewerStop("pair array frame: negative frame")
    if np.any(arrays["gt"].astype(bool) & ~arrays["valid"].astype(bool)):
        raise ViewerStop("pair array gt: a GT point outside the valid points")


def load_pair(view_dir: Path, entry: dict[str, Any]) -> dict[str, np.ndarray]:
    """The pair file of one manifest entry: hash, then dtypes / shapes / finiteness, before anything is drawn."""
    path = Path(view_dir) / entry["file"]
    if not path.is_file() or sha256_file(path) != entry["sha256"]:
        raise ViewerStop(f"{entry['display_id']}: the pair file is missing or differs from the manifest hash")
    with np.load(path, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    verify_pair_arrays(arrays, int(entry["n_points"]))
    return arrays


def manifest_bytes(plan_sha256: str, entries: Sequence[dict[str, Any]]) -> bytes:
    payload = {"schema": MANIFEST_SCHEMA, "view_data_version": VIEW_DATA_VERSION, "plan_sha256": plan_sha256,
               "n_pairs": len(entries), "bytes_per_point_uncompressed": BYTES_PER_POINT,
               "pairs": sorted((dict(e) for e in entries), key=lambda e: e["display_id"])}
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


SYNTHETIC_PLAN = hashlib.sha256(b"s5_19_1 synthetic view data (not a plan)").hexdigest()


def make_synthetic(view_dir: Path, n_pairs: int, n_points: int, seed: int = 20261208) -> str:
    """A bent tube over frames with GT, two noisy predictions and ignore points; written like prepare-view."""
    view_dir = Path(view_dir)
    view_dir.mkdir(mode=0o700, parents=True)
    rng = np.random.default_rng(seed)
    entries = []
    for k in range(1, n_pairs + 1):
        frames = np.sort(rng.integers(0, 300, size=n_points)).astype(np.int32)
        t = frames / 299.0
        bone = rng.random(n_points) < 0.08
        angle = rng.uniform(0, 2 * np.pi, n_points)
        centre = np.c_[0.3 * np.sin(np.pi * t + k), 0.2 * t, t]
        tube = centre + 0.04 * np.c_[np.cos(angle), np.sin(angle), np.zeros(n_points)]
        cloud = np.c_[rng.uniform(-0.5, 0.5, (n_points, 2)), t]
        xyz = np.where(bone[:, None], tube, cloud).astype(np.float32)
        valid = rng.random(n_points) > 0.05
        gt = bone & valid
        a = (gt & (rng.random(n_points) > 0.25)) | (rng.random(n_points) < 0.005)
        b = (gt & (rng.random(n_points) > 0.10)) | ((frames > 200) & (rng.random(n_points) < 0.01))
        arrays = {"xyz": xyz, "frame": frames, "gt": gt.astype(np.uint8), "valid": valid.astype(np.uint8),
                  "a": a.astype(np.uint8), "b": b.astype(np.uint8)}
        verify_pair_arrays(arrays, n_points)
        display_id = f"pair_{k:03d}"
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        path = view_dir / f"{display_id}.npz"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(buffer.getvalue())
        entries.append({"display_id": display_id, "file": path.name, "sha256": sha256_file(path),
                        "n_points": n_points})
    path = view_dir / MANIFEST_NAME
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(manifest_bytes(SYNTHETIC_PLAN, entries))
    return sha256_file(path)


def verify_view_dir(view_dir: Path) -> tuple[dict[str, Any], str]:
    """Every pair file against the manifest (used once at start, so a damaged copy stops before any scoring)."""
    manifest, digest = load_manifest(view_dir)
    for entry in manifest["pairs"]:
        load_pair(view_dir, entry)
    return manifest, digest


# ----------------------------------------------------------------------------
# the findings log: append-only JSON lines, hash-chained, fsync'ed per record
# ----------------------------------------------------------------------------


def line_sha256(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def parse_log(path: Path) -> tuple[list[dict[str, Any]], str, int]:
    """(records, sha of the last line, byte offset of a cut-off tail or -1). A broken chain or a malformed complete
    line stops; a last line without its newline is reported (never dropped silently)."""
    if not path.exists():
        return [], GENESIS, -1
    data = path.read_bytes()
    records: list[dict[str, Any]] = []
    prev = GENESIS
    offset = 0
    while offset < len(data):
        end = data.find(b"\n", offset)
        if end == -1:
            return records, prev, offset
        line = data[offset:end]
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ViewerStop(f"findings log line {len(records) + 1} is not JSON") from error
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            raise ViewerStop(f"findings log line {len(records) + 1} has unexpected keys")
        if record["prev_sha256"] != prev:
            raise ViewerStop(f"findings log line {len(records) + 1}: the hash chain is broken")
        canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if canonical != line:
            raise ViewerStop(f"findings log line {len(records) + 1} is not in canonical form")
        records.append(record)
        prev = line_sha256(line)
        offset = end + 1
    return records, prev, -1


class FindingsLog:
    def __init__(self, log_dir: Path, *, plan_sha256: str, manifest_sha256: str):
        self.dir = Path(log_dir)
        self.path = self.dir / LOG_NAME
        self.plan_sha256 = plan_sha256
        self.manifest_sha256 = manifest_sha256
        records, prev, tail = parse_log(self.path)
        if tail >= 0:
            raise ViewerStop("the findings log ends with a cut-off line; run --recover_tail (the original is kept)")
        check_bindings(records, plan_sha256=plan_sha256, manifest_sha256=manifest_sha256)
        self.records = records
        self.prev = prev
        self.session = max((r["session"] for r in records), default=0) + 1   # this run's session number

    def append(self, kind: str, display_id: str | None, answers: dict[str, Any] | None = None,
               detail: dict[str, Any] | None = None) -> dict[str, Any]:
        record = {"kind": kind, "display_id": display_id, "answers": answers, "utc": utc_now(),
                  "session": self.session, "viewer_version": VIEWER_VERSION, "scoring_schema": SCORING_SCHEMA,
                  "plan_sha256": self.plan_sha256, "manifest_sha256": self.manifest_sha256,
                  "prev_sha256": self.prev, "detail": detail}
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.fchmod(fd, 0o600)
            written = os.write(fd, line + b"\n")
            if written != len(line) + 1:
                raise ViewerStop("the findings log write was short; stop (the log is kept as it is)")
            os.fsync(fd)                  # an OSError here stops the viewer before GT can be unlocked
        finally:
            os.close(fd)
        self.records.append(record)
        self.prev = line_sha256(line)
        return record


def check_bindings(records: Sequence[dict[str, Any]], *, plan_sha256: str, manifest_sha256: str) -> None:
    for number, record in enumerate(records, 1):
        if record["viewer_version"] != VIEWER_VERSION or record["scoring_schema"] != SCORING_SCHEMA:
            raise ViewerStop(f"findings log line {number}: another viewer or scoring schema version")
        if record["plan_sha256"] != plan_sha256 or record["manifest_sha256"] != manifest_sha256:
            raise ViewerStop(f"findings log line {number}: another plan or view manifest")


def pair_states(records: Sequence[dict[str, Any]], display_ids: Sequence[str]) -> dict[str, str]:
    """display_id -> todo | stage1_saved | gt_revealed | done. Stops on a duplicate, a missing step or a wrong order.
    Also checks every record's kind, display id and answers (the same rule as findings)."""
    known = set(display_ids)
    state = {d: "todo" for d in display_ids}
    corrected: set[str] = set()
    sessions = 0
    for number, record in enumerate(records, 1):
        kind, display_id = record["kind"], record["display_id"]
        where = f"findings log line {number}"
        if kind in SESSION_KINDS:
            if display_id is not None:
                raise ViewerStop(f"{where}: a session record carries a display id")
            if kind == "session_start":
                if record["session"] != sessions + 1:
                    raise ViewerStop(f"{where}: session numbers are not consecutive")
                sessions = record["session"]
            elif record["session"] != sessions:
                raise ViewerStop(f"{where}: a record outside its session")
            continue
        if kind not in PAIR_KINDS:
            raise ViewerStop(f"{where}: unknown record kind")
        if display_id not in known:
            raise ViewerStop(f"{where}: a display id outside the plan")
        if record["session"] != sessions:
            raise ViewerStop(f"{where}: a record outside its session")
        current = state[display_id]
        expected = {"stage1": "todo", "gt_reveal": "stage1_saved", "stage2": "gt_revealed",
                    "q1_correction": "done"}[kind]
        if current != expected or (kind == "q1_correction" and display_id in corrected):
            raise ViewerStop(f"{where}: {kind} out of order or repeated for {display_id}")
        check_answers(kind, record["answers"], where)
        state[display_id] = {"stage1": "stage1_saved", "gt_reveal": "gt_revealed", "stage2": "done",
                             "q1_correction": "done"}[kind]
        if kind == "q1_correction":
            corrected.add(display_id)
    return state


def check_answers(kind: str, answers: Any, where: str) -> None:
    if kind == "gt_reveal":
        if answers is not None:
            raise ViewerStop(f"{where}: gt_reveal carries answers")
        return
    fields: dict[str, Sequence[str] | None]
    if kind == "stage1":
        fields = dict(STAGE1_FIELDS)
    elif kind == "stage2":
        fields = {**STAGE2_FIELDS, "note": None}
    else:
        fields = {"q1_corrected": CHOICE, "q1_correction_reason": None}
    if not isinstance(answers, dict) or set(answers) != set(fields):
        raise ViewerStop(f"{where}: {kind} answers have unexpected or missing fields")
    for key, allowed in fields.items():
        value = answers[key]
        if allowed is None:
            if not isinstance(value, str) or (key == "q1_correction_reason" and not value.strip()):
                raise ViewerStop(f"{where}: {key} is not text (a correction needs a reason)")
        elif value not in allowed:
            raise ViewerStop(f"{where}: {key} is not an allowed choice (blank is not 'undecidable')")


# ----------------------------------------------------------------------------
# lock (one writer) and recovery of a cut-off tail (the original is kept)
# ----------------------------------------------------------------------------


def acquire_lock(log_dir: Path) -> Path:
    path = Path(log_dir) / LOCK_NAME
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ViewerStop("another viewer holds the lock (or one ended abnormally): check, then --break_lock") \
            from error
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()} {utc_now()}\n")
    return path


def recover_tail(log_dir: Path) -> dict[str, Any]:
    """A last line without its newline (a cut-off write) is moved aside with the whole original; the complete lines
    are kept as the log. Only a cut-off tail is handled; anything else stops."""
    path = Path(log_dir) / LOG_NAME
    records, _prev, tail = parse_log(path)
    if tail < 0:
        raise ViewerStop("the findings log has no cut-off tail; nothing to recover")
    data = path.read_bytes()
    kept = Path(log_dir) / f"findings_log.broken_{_dt.datetime.now(_dt.timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"
    fd = os.open(kept, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temporary = Path(log_dir) / (LOG_NAME + ".recovering")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data[:tail])
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {"complete_lines": len(records), "dropped_bytes": len(data) - tail, "original_sha256": line_sha256(data),
            "kept_as": kept.name}


# ----------------------------------------------------------------------------
# scoring flow (rendering and input are injected, so the flow is testable without a window)
# ----------------------------------------------------------------------------


def ask_choice(ask: Callable[[str], str], key: str, allowed: Sequence[str]) -> str:
    while True:
        answer = ask(f"{QUESTIONS[key]} [{' / '.join(allowed)}]: ").strip()
        if answer in allowed:
            return answer


def run_pairs(view_dir: Path, log: FindingsLog, manifest: dict[str, Any], *, show: Callable[..., None],
              ask: Callable[[str], str], say: Callable[[str], None] = print, max_pairs: int | None = None) -> int:
    """Score the pairs in display order from where the log stands. `show(arrays, stage=1|2, title, camera)` opens
    and blocks until the window is closed; it returns the last camera. Returns the number of pairs completed now."""
    ids = [p["display_id"] for p in manifest["pairs"]]
    entries = {p["display_id"]: p for p in manifest["pairs"]}
    state = pair_states(log.records, ids)
    done_now = 0
    for position, display_id in enumerate(ids, 1):
        if state[display_id] == "done":
            continue
        if max_pairs is not None and done_now >= max_pairs:
            break
        arrays = load_pair(view_dir, entries[display_id])
        title = f"{display_id} ({position}/{len(ids)})"
        camera = None
        if state[display_id] == "todo":
            say(f"{title}: stage 1 (GT not shown)")
            log.append("window_open", None, detail={"display_id": display_id, "stage": 1})
            camera = show(arrays, stage=1, title=f"{title}  stage 1: GT not shown", camera=None)
            log.append("window_close", None, detail={"display_id": display_id, "stage": 1})
            answers = {key: ask_choice(ask, key, allowed) for key, allowed in STAGE1_FIELDS.items()}
            log.append("stage1", display_id, answers)            # fsync'ed before GT is unlocked
            state[display_id] = "stage1_saved"
        if state[display_id] == "stage1_saved":
            log.append("gt_reveal", display_id)                  # persisted before the GT window opens
            state[display_id] = "gt_revealed"
        say(f"{title}: stage 2 (GT shown)")
        log.append("window_open", None, detail={"display_id": display_id, "stage": 2})
        show(arrays, stage=2, title=f"{title}  stage 2: GT shown", camera=camera)
        log.append("window_close", None, detail={"display_id": display_id, "stage": 2})
        answers = {key: ask_choice(ask, key, allowed) for key, allowed in STAGE2_FIELDS.items()}
        answers["note"] = ask("note (optional, private; Enter for none): ").strip()
        log.append("stage2", display_id, answers)
        state[display_id] = "done"
        correction = ask("correct q1 after seeing GT? [no / A / B / same / undecidable]: ").strip()
        while correction not in ("no", *CHOICE):
            correction = ask("correct q1? [no / A / B / same / undecidable]: ").strip()
        if correction != "no":
            reason = ""
            while not reason:
                reason = ask("reason for the q1 correction (private): ").strip()
            log.append("q1_correction", display_id, {"q1_corrected": correction, "q1_correction_reason": reason})
        done_now += 1
    return done_now


def _seconds(a: str, b: str) -> float:
    parse = lambda v: _dt.datetime.strptime(v, "%Y-%m-%dT%H:%M:%S.%fZ")  # noqa: E731
    return (parse(b) - parse(a)).total_seconds()


def timing(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Seconds per completed pair, from its first window_open to its stage2 record (answers included). Shareable:
    numbers only, no display id."""
    opened: dict[str, str] = {}
    per_pair: list[float] = []
    for record in records:
        if record["kind"] == "window_open" and (record["detail"] or {}).get("display_id") not in opened:
            opened[record["detail"]["display_id"]] = record["utc"]
        elif record["kind"] == "stage2" and record["display_id"] in opened:
            per_pair.append(_seconds(opened[record["display_id"]], record["utc"]))
    per_pair.sort()
    n = len(per_pair)
    median = (per_pair[n // 2] if n % 2 else (per_pair[n // 2 - 1] + per_pair[n // 2]) / 2) if n else None
    return {"pairs_timed": n, "median_seconds": median, "max_seconds": per_pair[-1] if n else None,
            "total_seconds": sum(per_pair)}


def progress(records: Sequence[dict[str, Any]], ids: Sequence[str]) -> dict[str, int]:
    state = pair_states(records, ids)
    return {s: sum(1 for v in state.values() if v == s) for s in ("todo", "stage1_saved", "gt_revealed", "done")}


# ----------------------------------------------------------------------------
# rendering (pyvista; imported only here)
# ----------------------------------------------------------------------------

STYLE = {                      # one style for A and B (viewer spec 4); GT overlay has its own fixed style
    "background": {"color": "lightgray", "opacity": 0.12, "point_size": 3},
    "prediction": {"color": "orangered", "opacity": 1.0, "point_size": 5},
    "prediction_ignore": {"color": "gold", "opacity": 1.0, "point_size": 5},
    "gt": {"color": "royalblue", "opacity": 1.0, "point_size": 5},
    "gt_overlay": {"color": "royalblue", "opacity": 0.35, "point_size": 5},
}


def layer_masks(arrays: dict[str, np.ndarray], stage: int, lo: int, hi: int, flags: dict[str, bool]
                ) -> list[tuple[int, str, str, np.ndarray]]:
    """(panel, actor name, style, mask). Stage 1 has no layer that depends on the annotation (no GT, no valid /
    ignore split): predictions over all points, the background over all points."""
    keep = (arrays["frame"] >= lo) & (arrays["frame"] <= hi)
    gt = arrays["gt"].astype(bool)
    valid = arrays["valid"].astype(bool)
    out: list[tuple[int, str, str, np.ndarray]] = []
    for panel in range(3):
        if flags.get("background", True):
            out.append((panel, f"background_{panel}", "background", keep))
    if stage == 2:
        out.append((0, "gt_0", "gt", keep & gt))
    for panel, key in ((1, "a"), (2, "b")):
        pred = arrays[key].astype(bool)
        if stage == 1:
            out.append((panel, f"prediction_{panel}", "prediction", keep & pred))
            continue
        out.append((panel, f"prediction_{panel}", "prediction", keep & pred & valid))
        if flags.get("ignore", False):
            out.append((panel, f"prediction_ignore_{panel}", "prediction_ignore", keep & pred & ~valid))
        if flags.get("gt_overlay", False):
            out.append((panel, f"gt_overlay_{panel}", "gt_overlay", keep & gt))
    return out


def common_bounds(xyz: np.ndarray) -> list[float]:
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    return [float(v) for pair in zip(lo, hi) for v in pair]


def build_plotter(pv, arrays: dict[str, np.ndarray], *, stage: int, title: str, camera=None, off_screen=False):
    xyz = arrays["xyz"]
    frames = arrays["frame"]
    f_lo, f_hi = int(frames.min()), int(frames.max())
    bounds = common_bounds(xyz)
    plotter = pv.Plotter(shape=(1, 3), window_size=(1600, 700), off_screen=off_screen, title=title)
    for panel in range(3):                             # depth peeling is a per-renderer setting
        plotter.subplot(0, panel)
        plotter.enable_depth_peeling()
    flags = {"background": True, "gt_overlay": False, "ignore": False}
    state = {"lo": f_lo, "hi": f_hi}
    names: set[str] = set()
    headers = ("GT" if stage == 2 else "GT (hidden in stage 1)", "A", "B")

    def draw() -> None:
        wanted = layer_masks(arrays, stage, state["lo"], state["hi"], flags)
        for name in list(names):
            plotter.remove_actor(name, render=False)
        names.clear()
        for panel, name, style, mask in wanted:
            if not mask.any():
                continue
            plotter.subplot(0, panel)
            s = STYLE[style]
            plotter.add_mesh(pv.PolyData(xyz[mask]), color=s["color"], opacity=s["opacity"],
                             point_size=s["point_size"], render_points_as_spheres=False, name=name,
                             reset_camera=False)
            names.add(name)
        for panel in range(3):
            plotter.subplot(0, panel)
            plotter.add_text(f"{headers[panel]}   frames {state['lo']}-{state['hi']}", font_size=10,
                             name=f"header_{panel}")
        plotter.render()

    def toggle(flag: str):
        def callback(value: bool) -> None:
            flags[flag] = bool(value)
            draw()
        return callback

    def frame_range(which: str):
        def callback(value: float) -> None:
            state[which] = int(round(value))
            if state["lo"] > state["hi"]:
                state["lo" if which == "hi" else "hi"] = state[which]
            draw()
        return callback

    draw()
    plotter.link_views()
    plotter.subplot(0, 0)                              # all boxes in panel 0, as in the environment check
    plotter.add_checkbox_button_widget(toggle("background"), value=True, position=(10, 10), size=26)
    legend = "boxes: background"
    if stage == 2:
        plotter.add_checkbox_button_widget(toggle("gt_overlay"), value=False, position=(50, 10), size=26)
        plotter.add_checkbox_button_widget(toggle("ignore"), value=False, position=(90, 10), size=26)
        legend += " | GT overlay on A, B | predictions on ignore points"
    plotter.add_text(legend + "   keys: r reset, x / y / z views, q close", position="lower_right", font_size=8,
                     name="legend")
    if f_hi > f_lo:
        plotter.subplot(0, 1)
        plotter.add_slider_widget(frame_range("lo"), rng=[f_lo, f_hi], value=f_lo, title="frame min",
                                  pointa=(0.1, 0.92), pointb=(0.9, 0.92), fmt="%.0f")
        plotter.subplot(0, 2)
        plotter.add_slider_widget(frame_range("hi"), rng=[f_lo, f_hi], value=f_hi, title="frame max",
                                  pointa=(0.1, 0.92), pointb=(0.9, 0.92), fmt="%.0f")

    def reset() -> None:
        plotter.reset_camera(bounds=bounds)          # the common bounds of all points, never one layer's
        plotter.render()

    plotter.add_key_event("r", reset)
    plotter.add_key_event("x", lambda: (plotter.view_yz(), plotter.render()))
    plotter.add_key_event("y", lambda: (plotter.view_xz(), plotter.render()))
    plotter.add_key_event("z", lambda: (plotter.view_xy(), plotter.render()))
    if camera is not None:
        plotter.camera_position = camera              # carried over from stage 1 (no auto fit)
    else:
        reset()
    return plotter, names


def make_show(pv):
    def show(arrays, *, stage: int, title: str, camera=None):
        plotter, _names = build_plotter(pv, arrays, stage=stage, title=title, camera=camera)
        return plotter.show(return_cpos=True)          # the camera when the window was closed
    return show


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------


def private_log_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19.1 blinded 3D viewer")
    parser.add_argument("--view_dir")
    parser.add_argument("--log_dir")
    parser.add_argument("--make_synthetic", default=None, help="write synthetic view data to this new directory")
    parser.add_argument("--synthetic_pairs", type=int, default=4)
    parser.add_argument("--synthetic_points", type=int, default=150000)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--break_lock", action="store_true")
    parser.add_argument("--recover_tail", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=None, help="stop after this many pairs (resume later)")
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.make_synthetic:
        digest = make_synthetic(Path(args.make_synthetic), args.synthetic_pairs, args.synthetic_points)
        print(f"synthetic view data: pairs {args.synthetic_pairs}, points {args.synthetic_points}; manifest {digest}")
        return 0
    if not args.view_dir or not args.log_dir:
        parser.error("--view_dir and --log_dir are required")
    try:
        log_dir = private_log_dir(Path(args.log_dir))
        manifest, manifest_sha = verify_view_dir(Path(args.view_dir))
        ids = [p["display_id"] for p in manifest["pairs"]]
        print(f"view manifest sha256 {manifest_sha}; pairs {len(ids)}; all pair files verified")
        if args.recover_tail:
            if (log_dir / LOCK_NAME).exists():
                raise ViewerStop("a viewer holds the lock; recover only when no viewer runs (then --break_lock)")
            result = recover_tail(log_dir)
            log = FindingsLog(log_dir, plan_sha256=manifest["plan_sha256"], manifest_sha256=manifest_sha)
            log.append("session_start", None, detail={"reason": "recovery"})
            log.append("recovery", None, detail=result)
            log.append("session_end", None)
            print(f"recovered: complete lines {result['complete_lines']}, dropped bytes {result['dropped_bytes']}; "
                  f"original kept ({result['original_sha256'][:16]})")
            return 0
        if args.break_lock:
            lock = log_dir / LOCK_NAME
            if not lock.exists():
                raise ViewerStop("there is no lock to break")
            lock.unlink()
            log = FindingsLog(log_dir, plan_sha256=manifest["plan_sha256"], manifest_sha256=manifest_sha)
            log.append("session_start", None, detail={"reason": "break_lock"})
            log.append("lock_broken", None)
            log.append("session_end", None)
            print("lock removed and recorded")
            return 0
        log = FindingsLog(log_dir, plan_sha256=manifest["plan_sha256"], manifest_sha256=manifest_sha)
        counts = progress(log.records, ids)
        print(f"progress: done {counts['done']}/{len(ids)}, stage-1 saved {counts['stage1_saved'] + counts['gt_revealed']}")
        if args.status:
            if log.path.exists():
                t = timing(log.records)
                print(f"timing: pairs {t['pairs_timed']}, median {t['median_seconds']} s, max {t['max_seconds']} s, "
                      f"total {t['total_seconds']:.0f} s")
                print(f"findings log sha256 {sha256_file(log.path)}")
            return 0
        import pyvista as pv
        lock = acquire_lock(log_dir)
        try:
            log.append("session_start", None)
            completed = run_pairs(Path(args.view_dir), log, manifest, show=make_show(pv), ask=input,
                                  max_pairs=args.max_pairs)
            log.append("session_end", None, detail={"pairs_completed": completed})
        finally:
            lock.unlink()
        counts = progress(log.records, ids)
        print(f"session ended: done {counts['done']}/{len(ids)}")
        print(f"findings log sha256 {sha256_file(log.path)}")
        return 0
    except ViewerStop as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("interrupted: complete records are kept; a pair is resumed from its last saved stage", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
