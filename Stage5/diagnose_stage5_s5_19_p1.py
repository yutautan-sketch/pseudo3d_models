from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import analyze_stage5_s5_19_p1 as an  # noqa: E402
import evaluate_stage5_geometry as geo  # noqa: E402
from stage5.s519p1 import diag as dg  # noqa: E402
from stage5.s519p1 import diag_schema as dsch  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-3: the limited diagnosis D1-D3 (docs/stage5/s5-19.1/stage5_s5_19_1_3_diagnostic_plan.md v5;
# §15 > §14 > §13 > §8-§12; Policy v10, the S19.1-3 row). No training, no loss, no other checkpoint.
#
#   d1          CPU, no model. Validation 18 videos through the unchanged S5-19 Dataset (its normalization).
#               SA1 ball query as OpenPoints does it (first 32 by index) on stratified query points of the GT
#               frames; GT cross-section per frame; intensity / confidence as scores (pooled AP / AUROC on the
#               valid original points).
#   d2-extract  GPU. C0 s42 e10 (pinned checkpoint) and the seeded random-init C0 (architecture control). FPS
#               indices recorded by wrapping sample_fn; the staged path's per-window head probabilities are
#               aggregated with the evaluation's own accumulator and compared with the saved predictions BEFORE
#               anything is written (argmax >= 99.9 %, max |prob diff| <= 1e-4, else STOP). FPS index equality
#               of the two nets per window and stage. E / E_k on validation, T on the first 24 train_core videos.
#               M of those 24 videos is counted. Features are kept private (float16), probabilities float32.
#   d2-probe    CPU. Linear probes on T, evaluated on E / E_k; families A (trained - max controls, inside each
#               replicate) and B (trained - head); video bootstrap 10,000, Bonferroni 8.
#   d3          GPU. C1-1 s42 e5 / e10 / e20: conditions (a) normal, (b) recomputed, (c) own window token,
#               (d) the next video's context (cyclic). (a) passes the same identity check as D2.
#
# Private outputs: 0600 records and NPZ in the session directory, never overwritten; the size of each write is
# checked against the remaining new 1 GB S19.1-3 budget before it is made. Shared JSON: aggregates only. Raw arrays
# are refused before any conversion, then the command's exact shape (stage5/s519p1/diag_schema.py: keys, types,
# levels; lists only for the limit strings), diag.check_shareable (closed strings, finite numbers),
# geo.assert_shareable (identity, path) and the alias check (report 38.2 DIAG-R1). In d2-extract / d3 the shared
# shape is checked before the NPZ is written; d2-probe records empty / one-class sets, redraw limits and failed
# probes as not_computable with a reason and keeps the other comparisons (DIAG-R2 / R3).
# stdout carries counts, hashes and pass / fail flags only.
# ----------------------------------------------------------------------------

SCHEMA = {name: f"stage5_s5_19_1_{name}_v1" for name in ("d1", "d2_extract", "d2_probe", "d3")}
PRIVATE_NAME = {name: f"s5_19_p1_{name}_DO_NOT_SHARE.json" for name in SCHEMA}
NPZ_NAME = {"d2_extract": "s5_19_p1_d2_features_DO_NOT_SHARE.npz", "d3": "s5_19_p1_d3_logits_DO_NOT_SHARE.npz"}
DIAG_BUDGET_BYTES = 10 ** 9                 # Policy v10: new private 1 GB for S19.1-3, retries included
D2_LABEL = "C0_s042_e10"
D3_LABELS = ("C1-1_s042_e05", "C1-1_s042_e10", "C1-1_s042_e20")
TRAIN_VIDEOS = 24
IDENTITY_ARGMAX = 0.999
IDENTITY_PROB = 1e-4
D3_REPEAT_STOP = 1e-5                       # plan §9.3: (b) differs from (a) by more than this -> STOP
SPLIT_CODE = {"validation": 0, "train24": 1}
PURPOSE_CODE = {"E": 1, "E_sa2": 2, "T": 3, "T_sa2": 4, "T_sa4": 5, "D1": 6}
POSITIONS = {"stem": ("E", "T"), "decoder_final": ("E", "T"), "sa2": ("E_sa2", "T_sa2"), "sa4": ("E_sa4", "T_sa4")}
FPS_DEPENDENT = ("decoder_final", "sa2", "sa4")
RANGES = ("all_frames", "gt_frames")
F_REASON = {1: "not_saturated", 2: "single_frame"}
S_REASON = {1: "not_saturated", 3: "same_position"}
LIMITS = ("s5_19_1_diagnostic_exploratory", "s5_19_1_validation_development_set_18_videos",
          "s5_19_1_single_seed_42_m1_path", "s5_19_1_linear_probe_only")


class DiagStop(ValueError):
    """An S19.1-3 command check failed; the command stops."""


# ----------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------


def verified_context(args: argparse.Namespace):
    ctx = geo.load_context(args, coverage_path=None)
    geo.guard(ctx, ctx.validation, geo.PURPOSE_PRED)
    return ctx


def train24(ctx) -> list[Path]:
    """The first 24 train_core videos in manifest order (the list order equals the manifest's, checked by
    load_context through the list identity hash)."""
    paths = list(ctx.train_core[:TRAIN_VIDEOS])
    if len(paths) != TRAIN_VIDEOS:
        raise DiagStop("train_core has fewer than 24 videos")
    geo.guard(ctx, paths, geo.PURPOSE_GT)
    return paths


def verified_labels(args: argparse.Namespace, ctx, names: Sequence[str]) -> dict[str, Any]:
    """Pins -> run -> epoch manifest -> evaluation directory, for the named labels only (all seed 42, M-1 root)."""
    pins, targets = an.load_pins(Path(args.pins))
    out: dict[str, Any] = {}
    for name in names:
        target = next((t for t in targets if t.label == name), None)
        if target is None or target.kind != "fixed" or target.seed != 42:
            raise DiagStop(f"{name} is not a pinned fixed seed-42 label")
        if pins["runs"][target.run_name]["run_root_role"] != "m1":
            raise DiagStop(f"{name}: the pinned run is not on the M-1 root")
        directory = Path(args.run_root_m1) / target.run_name
        if not directory.is_dir():
            raise DiagStop(f"{name}: the run directory is not under the named M-1 root")
        run_targets = [t for t in targets if t.run_name == target.run_name]
        run = an.verify_run(directory, target.run_name, pins["runs"][target.run_name], run_targets)
        label = an.verify_label(ctx, target, directory, run["labels"][name]["metrics_path"])
        manifest = directory / "manifests" / f"epoch_{target.epoch:04d}_complete.json"
        checkpoint = (json.loads(manifest.read_text(encoding="utf-8")).get("checkpoint") or {})
        expected_relative = str(Path("epochs") / f"epoch_{target.epoch:04d}" / "checkpoint.pt")
        if checkpoint.get("path") != expected_relative or checkpoint.get("sha256") != target.checkpoint_sha256:
            raise DiagStop(f"{name}: the manifest checkpoint entry is not the pinned one")
        out[name] = {"label": label, "checkpoint": directory / expected_relative, "target": target,
                     "pins_sha256": file_sha256(Path(args.pins))}
    return out


def load_model(entry: Mapping[str, Any], device):
    from stage5.s519.inference import load_s519_checkpoint, model_for_inference, saved_window

    checkpoint = load_s519_checkpoint(entry["checkpoint"], expected_sha256=entry["target"].checkpoint_sha256)
    window = saved_window(checkpoint)
    model = model_for_inference(checkpoint, device)
    if model.preset != entry["target"].preset or model.run_seed != entry["target"].seed:
        raise DiagStop("the checkpoint holds another preset or seed than the pins")
    del checkpoint
    return model, window


def video_dataset(paths: Sequence[Path], window: Mapping[str, Any] | None = None):
    from stage5.s519.inference import check_dataset_window
    from stage5.s519.video_data import VideoIndex, make_s519_dataset

    dataset = make_s519_dataset([str(p) for p in paths])
    if window is not None:
        check_dataset_window(dataset, window)
    return dataset, VideoIndex(dataset)


def cuda_device():
    import torch

    if not torch.cuda.is_available():
        raise DiagStop("CUDA is not available (the OpenPoints FPS / ball query need it)")
    return torch.device("cuda")


def window_arrays(window) -> dict[str, np.ndarray]:
    b = window.batch
    labels = b["labels"][0].numpy().astype(np.int64)
    valid = b["valid_mask"][0].numpy().astype(bool)
    return {"xyz": b["points"][0].numpy().astype(np.float32), "features": b["features"][0].numpy().astype(np.float32),
            "labels": labels, "supervised": valid & (labels != -1), "positive": labels == 1,
            "frame": b["frame_order"][0].numpy().astype(np.int64), "index": b["point_indices"][0].numpy(),
            "valid": valid, "n_source": int(b["meta"][0]["num_source_points"])}


def gt_frames_of(windows: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
    frames = [w["frame"][w["supervised"] & w["positive"]] for w in windows]
    return np.unique(np.concatenate(frames)) if frames else np.zeros(0, dtype=np.int64)


# ----------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------


def used_bytes(root: Path) -> int:
    total = 0
    for base, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


def check_capacity(args: argparse.Namespace, planned: int) -> dict[str, int]:
    """Plan §14.4 R10: stop BEFORE writing when the new S19.1-3 private budget would be exceeded."""
    used = used_bytes(Path(args.diag_private_root))
    if used + planned > int(args.private_budget_bytes):
        raise DiagStop(f"the write ({planned} bytes) would exceed the S19.1-3 private budget "
                       f"({used} used of {args.private_budget_bytes}); nothing was written")
    return {"used_before": used, "planned": planned, "budget": int(args.private_budget_bytes)}


def npz_buffer(arrays: Mapping[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def write_npz(directory: Path, name: str, data: bytes | Mapping[str, np.ndarray]) -> Path:
    """Exclusive create, 0600 from creation; `data` is the NPZ bytes (or the arrays)."""
    if not isinstance(data, (bytes, bytearray)):
        data = npz_buffer(data)
    target = geo.private_dir(Path(directory)) / name
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise DiagStop(f"{name} exists; private files are not overwritten") from error
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return target


def sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def precheck_shared(command: str, shared: Mapping[str, Any]) -> None:
    """The shared shape BEFORE any private file of the command is written (a refusal costs no retry of the
    GPU part beyond this run, and leaves no orphan file)."""
    dsch.reject_raw(shared)
    dsch.validate(shared_schemas()[command], an._jsonable(shared))


def shared_schemas() -> dict[str, Any]:
    return dsch.build(SCHEMA, LIMITS, tuple(POSITIONS), RANGES, tuple(f"e{t:02d}" for t in (5, 10, 20)))


def write_shared(path: Path, payload: dict[str, Any], command: str) -> str:
    """Report 38.2 DIAG-R1: (1) raw arrays refused before any conversion, (2) the command's exact shape (keys,
    types, levels; lists only for the limit strings), (3) closed strings / finite numbers, (4) no identity or
    path, (5) no alias; only then is the file created (never overwritten)."""
    dsch.reject_raw(payload)
    payload = an._jsonable(payload)
    dsch.validate(shared_schemas()[command], payload)
    dg.check_shareable(payload)
    text = geo.assert_shareable(payload)
    an.assert_no_alias(text)
    if len(text.encode("utf-8")) > 200_000:
        raise DiagStop("the shared JSON is larger than 200 kB; nothing was written")
    path = Path(path)
    if path.exists():
        raise DiagStop("the shared JSON exists; it is not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return file_sha256(path)


def finish(args: argparse.Namespace, command: str, private: dict[str, Any], shared: dict[str, Any]) -> int:
    # the shared shape is checked BEFORE the private record is written, so a refusal leaves nothing behind
    precheck_shared(command, shared)
    check_capacity(args, len(json.dumps(an._jsonable(private))) + 4096)
    record = an.write_private(Path(args.private_out_dir), PRIVATE_NAME[command], an._jsonable(private))
    digest = write_shared(Path(args.shared_json), shared, command)
    print(f"private_record_sha256 {file_sha256(record)}")
    print(f"shared_json_sha256 {digest}")
    return 0


# ----------------------------------------------------------------------------
# identity check (plan §13.5 / §15.1)
# ----------------------------------------------------------------------------


class IdentityCheck:
    """Per-window float32 probabilities -> the evaluation's own accumulator -> saved prob_femur / pred_label."""

    def __init__(self) -> None:
        self.points = 0
        self.agree = 0
        self.max_diff = 0.0

    def video(self, ctx, label, identity: str, args: argparse.Namespace, n_points: int,
              windows: Sequence[Mapping[str, np.ndarray]], probabilities: Sequence[np.ndarray]) -> None:
        from stage5.s519.evaluation import _VideoAccumulator

        accumulator = _VideoAccumulator(n_points, 2)
        for w, prob in zip(windows, probabilities):
            accumulator.add(np.asarray(prob, dtype=np.float32), w["index"], w["labels"], w["valid"])
        mine = accumulator.finish(0, len(windows))
        video = geo.load_video(ctx, identity, geo.PURPOSE_PRED, args)
        if video.teacher is None or video.teacher.n_points != n_points:
            raise DiagStop("the teacher arrays do not match the Dataset's point count")
        saved = geo.load_prediction(label.ctx, label.run, video, "validation", geo.PURPOSE_PRED)
        s = mine.supervised
        self.points += int(s.sum())
        # stage5.utils.geometry_inputs.PredictionArrays: pred_label [N] bool, prob_femur [N] float64 (from float32)
        self.agree += int(np.sum(saved.pred_label[s] == (mine.pred_label[s] == 1)))
        diff = np.abs(saved.prob_femur[s] - mine.prob_femur[s].astype(np.float64))
        self.max_diff = max(self.max_diff, float(diff.max(initial=0.0)))

    def result(self) -> dict[str, Any]:
        rate = self.agree / self.points if self.points else 0.0
        passed = bool(self.points and rate >= IDENTITY_ARGMAX and self.max_diff <= IDENTITY_PROB)
        return {"points": self.points, "argmax_agreement": rate, "max_abs_prob_diff": self.max_diff,
                "argmax_threshold": IDENTITY_ARGMAX, "prob_threshold": IDENTITY_PROB, "passed": passed}


# ----------------------------------------------------------------------------
# d1
# ----------------------------------------------------------------------------


def cmd_d1(args: argparse.Namespace) -> int:
    from scipy.spatial import cKDTree

    out_dir = geo.private_dir(Path(args.private_out_dir))
    ctx = verified_context(args)
    dataset, index = video_dataset(ctx.validation)
    from stage5.s519.video_data import load_video

    queries = {"positive": [], "background": []}
    extents, undefined = [], {"fewer_than_two": 0, "single_position": 0}
    feat_score = {"intensity": [], "confidence": []}
    feat_pos, feat_group = [], []
    m_values, n_windows = [], 0
    per_video: dict[str, Any] = {}
    for entry in index.videos:
        video = load_video(dataset, entry)
        m_values.append(video.num_windows)
        if video.num_windows == 0:
            continue
        windows = [window_arrays(w) for w in video.windows]
        n_windows += len(windows)
        gt_frames = gt_frames_of(windows)
        n_source = windows[0]["n_source"]
        xyz = np.full((n_source, 3), np.nan, dtype=np.float32)
        feats = np.full((n_source, 2), np.nan, dtype=np.float32)
        supervised = np.zeros(n_source, dtype=bool)
        positive = np.zeros(n_source, dtype=bool)
        frame = np.full(n_source, -1, dtype=np.int64)
        for w, raw in zip(windows, video.windows):
            seen = ~np.isnan(xyz[w["index"], 0])
            if np.any(seen & np.any(xyz[w["index"]] != w["xyz"], axis=1)):
                raise DiagStop("a point has different normalized coordinates in two windows")
            xyz[w["index"]], feats[w["index"]] = w["xyz"], w["features"]
            supervised[w["index"]], positive[w["index"]], frame[w["index"]] = w["supervised"], w["positive"], w["frame"]
            rng = dg.window_rng(dg.DIAG_SEED, SPLIT_CODE["validation"], entry.h5_index, raw.window_id,
                                PURPOSE_CODE["D1"])
            in_gt = np.isin(w["frame"], gt_frames) & w["supervised"]
            q = dg.stratified_indices(w["labels"], in_gt, dg.D1_QUERY_PER_CLASS, rng)
            if q.size == 0:
                continue
            tree = cKDTree(w["xyz"].astype(np.float64))
            res = dg.ball_first_k(w["xyz"], w["frame"], q, tree=tree)
            pos_q = w["positive"][q]
            for name, mask in (("positive", pos_q), ("background", ~pos_q)):
                queries[name].append({k: v[mask] for k, v in res.items()})
        covered = ~np.isnan(xyz[:, 0])
        if not covered.all():
            raise DiagStop("a point of a video is in no window")
        ext = dg.gt_extent_per_frame(xyz, frame, supervised & positive)
        extents.append(ext["values"])
        for k, v in ext["undefined"].items():
            undefined[k] += v
        feat_score["intensity"].append(feats[supervised, 0])
        feat_score["confidence"].append(feats[supervised, 1])
        feat_pos.append(positive[supervised])
        feat_group.append(np.full(int(supervised.sum()), len(feat_group), dtype=np.int64))
        per_video[geo_alias(ctx, entry.h5_index)] = {"windows": len(windows), "gt_frames": int(gt_frames.size),
                                                     "supervised_points": int(supervised.sum())}

    shared = d1_shared(videos=len(index.videos), windows=n_windows, m_values=m_values, queries=queries,
                       extents=extents, undefined=undefined, feat_score=feat_score, feat_pos=feat_pos,
                       feat_group=feat_group)
    private = {"per_video": per_video, "shared": shared}
    print(f"d1 complete: videos {len(index.videos)}, windows {n_windows}, queries "
          f"{shared['queries']['positive']['n']} + {shared['queries']['background']['n']}")
    return finish(args, "d1", private, shared)


def d1_shared(*, videos: int, windows: int, m_values: Sequence[int], queries: Mapping[str, Sequence[Any]],
              extents: Sequence[np.ndarray], undefined: Mapping[str, int], feat_score: Mapping[str, Sequence[np.ndarray]],
              feat_pos: Sequence[np.ndarray], feat_group: Sequence[np.ndarray]) -> dict[str, Any]:
    ext_all = np.concatenate(list(extents)) if len(extents) else np.zeros(0)
    pos = np.concatenate(list(feat_pos)) if len(feat_pos) else np.zeros(0, bool)
    group = np.concatenate(list(feat_group)) if len(feat_group) else np.zeros(0, np.int64)
    features = {}
    ones = np.ones(max(len(feat_pos), 1))
    for name in ("intensity", "confidence"):
        parts = list(feat_score[name])
        r = dg.rank(np.concatenate(parts) if parts else np.zeros(0), pos, group)
        features[name] = {"ap": dg.weighted_ap(r, ones), "auroc": dg.weighted_auroc(r, ones)}
    return {
        "schema": SCHEMA["d1"], "videos": int(videos), "windows": int(windows),
        "m_min": int(min(m_values)) if len(m_values) else 0, "m_equal_one": int(sum(1 for m in m_values if m == 1)),
        "radius": dg.SA1_RADIUS, "nsample": dg.NSAMPLE, "query_per_class": dg.D1_QUERY_PER_CLASS,
        "seed": dg.DIAG_SEED, "queries": {k: query_summary(queries[k]) for k in ("positive", "background")},
        "gt_extent": dg.quantile_summary(ext_all, undefined),
        "radius_over_gt_extent": dg.quantile_summary(dg.SA1_RADIUS / ext_all[ext_all > 0], undefined),
        "input_features": {"points": int(pos.size), "positive_rate": float(pos.mean()) if pos.size else None,
                           **features},
        "limits": list(LIMITS[:2]),
    }


_BALL_KEYS = ("n_in", "self_selected", "f_cov", "s_cov", "f_reason", "s_reason")


def query_summary(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """D1 aggregate of the ball_first_k results of one query class; the same shape when there is no query."""
    cat = {k: (np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)) for k in _BALL_KEYS}
    n_in = cat["n_in"].astype(np.float64)
    sat = n_in >= dg.NSAMPLE
    self_sel = cat["self_selected"].astype(bool)
    f_und = {F_REASON[c]: int(np.sum(cat["f_reason"] == c)) for c in F_REASON}
    s_und = {S_REASON[c]: int(np.sum(cat["s_reason"] == c)) for c in S_REASON}
    f_q = dg.quantile_summary(cat["f_cov"], f_und)
    finite_f = cat["f_cov"][np.isfinite(cat["f_cov"])]
    f_med = float(np.median(finite_f)) if finite_f.size else None
    rule = {"saturated_majority": bool(sat.size and sat.mean() > 0.5),
            "f_cov_median_below_half": bool(f_med is not None and f_med < 0.5)}
    rule["met"] = all(rule.values())
    return {"n": int(sat.size), "saturated": int(sat.sum()),
            "saturated_rate": float(sat.mean()) if sat.size else None,
            "self_selected_rate": float(self_sel.mean()) if self_sel.size else None,
            "self_selected_rate_saturated": float(self_sel[sat].mean()) if sat.any() else None,
            "n_in": dg.quantile_summary(n_in), "f_cov": f_q, "s_cov": dg.quantile_summary(cat["s_cov"], s_und),
            "exploratory_rule": rule}


def geo_alias(ctx, h5_index: int) -> str:
    return ctx.alias_of[ctx.identity_of[str(ctx.validation[h5_index])]]


# ----------------------------------------------------------------------------
# d2-extract
# ----------------------------------------------------------------------------


class SetBuffer:
    """Rows of one point set (E, E_sa2, E_sa4, T, T_sa2, T_sa4): labels, video ordinal and named columns."""

    def __init__(self) -> None:
        self.columns: dict[str, list[np.ndarray]] = {}

    def add(self, **columns: np.ndarray) -> None:
        for key, value in columns.items():
            self.columns.setdefault(key, []).append(np.asarray(value))

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {f"{prefix}__{k}": np.concatenate(v) for k, v in self.columns.items()}


def _features_at(features: Mapping[str, np.ndarray], layer: str, rows: np.ndarray) -> np.ndarray:
    return features[layer][rows].astype(np.float16)


def cmd_d2_extract(args: argparse.Namespace) -> int:
    import torch

    from stage5.s519.trainer import move_window_batch
    from stage5.s519.video_data import load_video
    from stage5.s519p1 import diag_model as dm

    out_dir = geo.private_dir(Path(args.private_out_dir))
    device = cuda_device()
    ctx = verified_context(args)
    train_paths = train24(ctx)
    entry = verified_labels(args, ctx, [D2_LABEL])[D2_LABEL]
    label = entry["label"]
    trained, window = load_model(entry, device)
    random_net = dm.seeded_random_c0(entry["target"].seed, device)
    rec_t, rec_r = dm.FpsRecorder(trained), dm.FpsRecorder(random_net)
    identity = IdentityCheck()
    fps_stats = {"windows": 0, "equal": 0, "by_stage_unequal": {s: 0 for s in dm.STAGES}}
    buffers = {name: SetBuffer() for name in ("E", "E_sa2", "E_sa4", "T", "T_sa2", "T_sa4")}
    m_train: list[int] = []
    t0 = time.time()

    def run_split(paths: Sequence[Path], split: str) -> None:
        dataset, index = video_dataset(paths, window)
        for ordinal, video_entry in enumerate(index.videos):
            video = load_video(dataset, video_entry)
            if split == "train24":
                m_train.append(video.num_windows)
            if video.num_windows == 0:
                if split == "validation":
                    raise DiagStop("a validation video has no window")
                continue
            arrays = [window_arrays(w) for w in video.windows]
            gt_frames = gt_frames_of(arrays)
            probs = []
            for raw, w in zip(video.windows, arrays):
                batch = move_window_batch(raw.batch, device)
                ft = dm.c0_window_features(trained, batch, rec_t)
                fr = dm.c0_window_features(random_net, batch, rec_r)
                probs.append(ft["prob"])
                fps_stats["windows"] += 1
                same = {s: np.array_equal(ft["fps"][s], fr["fps"][s]) for s in dm.STAGES}
                fps_stats["equal"] += int(all(same.values()))
                for s, ok in same.items():
                    fps_stats["by_stage_unequal"][s] += int(not ok)
                local = dm.compose_fps(ft["fps"])
                inputs = np.concatenate([w["xyz"], w["features"]], axis=1)
                gt_flag = np.isin(w["frame"], gt_frames)
                keys = (dg.DIAG_SEED, SPLIT_CODE[split], video_entry.h5_index, raw.window_id)
                full = {"stem": ft["stem"], "decoder_final": ft["decoder_final"]}
                full_r = {"stem": fr["stem"], "decoder_final": fr["decoder_final"]}
                for name, layer, positions in (("sa2", "sa2", local["sa2"]), ("sa4", "sa4", local["sa4"])):
                    sup = w["supervised"][positions]
                    if split == "validation":
                        cap = dg.EVAL_CAP if name == "sa2" else len(positions)
                        rows = dg.uniform_indices(np.flatnonzero(sup), cap,
                                                  dg.window_rng(*keys, PURPOSE_CODE["E_sa2"]))
                    else:
                        rows = dg.stratified_indices(w["labels"][positions], sup, dg.PER_CLASS_TRAIN,
                                                     dg.window_rng(*keys, PURPOSE_CODE[f"T_{name}"]))
                    pts = positions[rows]
                    columns = {"group": np.full(rows.size, ordinal, dtype=np.int16),
                               "positive": w["positive"][pts], "input": inputs[pts],
                               f"trained_{layer}": ft[layer][rows].astype(np.float16),
                               f"random_{layer}": fr[layer][rows].astype(np.float16)}
                    if split == "validation":
                        columns.update(head=ft["prob"][pts, 1], gt_frame=gt_flag[pts])
                    buffers[("E_" if split == "validation" else "T_") + name].add(**columns)
                if split == "validation":
                    rows = dg.uniform_indices(np.flatnonzero(w["supervised"]), dg.EVAL_CAP,
                                              dg.window_rng(*keys, PURPOSE_CODE["E"]))
                else:
                    rows = dg.stratified_indices(w["labels"], w["supervised"], dg.PER_CLASS_TRAIN,
                                                 dg.window_rng(*keys, PURPOSE_CODE["T"]))
                columns = {"group": np.full(rows.size, ordinal, dtype=np.int16), "positive": w["positive"][rows],
                           "input": inputs[rows]}
                for layer in full:
                    columns[f"trained_{layer}"] = _features_at(full, layer, rows)
                    columns[f"random_{layer}"] = _features_at(full_r, layer, rows)
                if split == "validation":
                    columns.update(head=ft["prob"][rows, 1], gt_frame=gt_flag[rows])
                buffers["E" if split == "validation" else "T"].add(**columns)
            if split == "validation":
                ident = ctx.identity_of[str(paths[video_entry.h5_index])]
                if ident in label.empty:
                    raise DiagStop("a video with windows is empty in the evaluation record")
                identity.video(ctx, label, ident, args, arrays[0]["n_source"], arrays, probs)
            torch.cuda.empty_cache()

    run_split(ctx.validation, "validation")
    check = identity.result()
    print(f"d2 identity: points {check['points']}, argmax {check['argmax_agreement']:.6f}, "
          f"max |dprob| {check['max_abs_prob_diff']:.3e}, passed {check['passed']}")
    if not check["passed"]:
        raise DiagStop("the trained net failed the identity check against the saved predictions (D2 stops)")
    run_split(train_paths, "train24")
    rec_t.remove()
    rec_r.remove()
    gpu_seconds = time.time() - t0
    arrays: dict[str, np.ndarray] = {}
    for name, buffer in buffers.items():
        arrays.update(buffer.arrays(name))
    fps_equal = fps_stats["equal"] == fps_stats["windows"]
    arrays["fps_all_equal"] = np.asarray(fps_equal)
    data = npz_buffer(arrays)
    npz_sha = sha256_bytes(data)
    capacity = check_capacity(args, len(data) + 64 * 1024)
    counts = {name.lower(): int(arrays[f"{name}__group"].size) for name in buffers}
    positives = {name.lower(): int(arrays[f"{name}__positive"].sum()) for name in buffers}
    m = np.asarray(m_train)
    shared = d2_extract_shared(checkpoint_sha256=entry["target"].checkpoint_sha256, pins_sha256=entry["pins_sha256"],
                               identity=check, fps_stats=fps_stats, counts=counts, positives=positives,
                               m_train=m_train, run_seed=entry["target"].seed, npz_sha256=npz_sha,
                               npz_bytes=len(data), capacity=capacity, gpu_seconds=gpu_seconds)
    precheck_shared("d2_extract", shared)
    npz = write_npz(out_dir, NPZ_NAME["d2_extract"], data)
    if file_sha256(npz) != npz_sha:
        raise DiagStop("the written NPZ differs from the bytes that were hashed")
    private = {"npz": npz.name, "npz_sha256": npz_sha, "train24_m": m.tolist(), "shared": shared}
    print(f"d2-extract complete: windows {fps_stats['windows']}, fps equal {fps_equal}, points {counts}")
    print(f"npz_sha256 {npz_sha}")
    return finish(args, "d2_extract", private, shared)


def d2_extract_shared(*, checkpoint_sha256: str, pins_sha256: str, identity: Mapping[str, Any],
                      fps_stats: Mapping[str, Any], counts: Mapping[str, int], positives: Mapping[str, int],
                      m_train: Sequence[int], run_seed: int, npz_sha256: str, npz_bytes: int,
                      capacity: Mapping[str, int], gpu_seconds: float) -> dict[str, Any]:
    m = np.asarray(m_train, dtype=np.int64)
    return {
        "schema": SCHEMA["d2_extract"], "checkpoint_sha256": checkpoint_sha256, "pins_sha256": pins_sha256,
        "identity_check": dict(identity),
        "fps": {"windows": int(fps_stats["windows"]), "equal": int(fps_stats["equal"]),
                "all_equal": bool(fps_stats["equal"] == fps_stats["windows"]),
                "by_stage_unequal": dict(fps_stats["by_stage_unequal"])},
        "points": dict(counts), "positives": dict(positives),
        "train24_m": {"videos": int(m.size), "m_min": int(m.min()) if m.size else 0,
                      "m_equal_one": int(np.sum(m == 1)), "m_equal_zero": int(np.sum(m == 0)),
                      "windows": int(m.sum())},
        "random_init": {"run_seed": int(run_seed), "s3dis_start": False},
        "npz_sha256": npz_sha256, "npz_bytes": int(npz_bytes), "capacity": dict(capacity),
        "gpu_seconds": float(gpu_seconds), "limits": list(LIMITS),
    }


# ----------------------------------------------------------------------------
# d2-probe
# ----------------------------------------------------------------------------


def load_npz(path: Path, sha256: str) -> dict[str, np.ndarray]:
    if not path.is_file() or file_sha256(path) != sha256:
        raise DiagStop("the D2 feature NPZ is missing or differs from the given SHA-256")
    with np.load(path, allow_pickle=False) as payload:
        return {k: payload[k] for k in payload.files}


def _cv_key(c: float) -> str:
    return f"c_{c:g}".replace(".", "_")


def d2_probe_compute(data: Mapping[str, np.ndarray], *, replicates: int) -> dict[str, Any]:
    """Probes, point values, bootstrap and both families. Every (position, range) set ends in a recorded status:
    ok, or not_computable with its reason (empty set, one class, redraw limit, a probe that did not succeed),
    or stopped (FPS differs); one set never stops the others (report 38.2 DIAG-R2 / R3)."""
    fps_equal = bool(data["fps_all_equal"])
    n_groups = int(data["E__group"].max()) + 1 if data["E__group"].size else 0
    probes: dict[str, Any] = {}
    scores: dict[tuple[str, str], np.ndarray] = {}
    failed: set[tuple[str, str]] = set()

    def probe(name: str, eval_set: str, train_set: str, columns) -> None:
        if (eval_set, name) in scores or (eval_set, name) in failed:
            return
        fit = dg.fit_probe(columns(train_set), data[f"{train_set}__positive"].astype(np.int64),
                           data[f"{train_set}__group"])
        probes[f"{eval_set.lower()}__{name}"] = {
            "status": fit["status"], "c": fit["C"], "cv_ap": {_cv_key(c): v for c, v in fit["cv_ap"].items()},
            "folds_planned": fit["folds_planned"], "folds_used": fit["folds_used"],
            "fold_one_class": fit["fold_one_class"], "not_converged": fit["not_converged"]}
        if fit["status"] != "ok":
            failed.add((eval_set, name))
            return
        scores[(eval_set, name)] = dg.probe_score(fit, columns(eval_set)) if data[f"{eval_set}__group"].size \
            else np.zeros(0)

    for position, (eval_set, train_set) in POSITIONS.items():
        for net in ("trained", "random"):
            if net == "random" and position in FPS_DEPENDENT and not fps_equal:
                continue
            probe(f"{net}_{position}", eval_set, train_set,
                  lambda s, k=f"{net}_{position}": data[f"{s}__{k}"].astype(np.float64))
        probe("input_only", eval_set, train_set, lambda s: data[f"{s}__input"].astype(np.float64))
        probe("coord_only", eval_set, train_set, lambda s: data[f"{s}__input"][:, :3].astype(np.float64))
        scores[(eval_set, "head")] = data[f"{eval_set}__head"].astype(np.float64)

    point: dict[str, Any] = {p: {} for p in POSITIONS}
    families: dict[str, Any] = {"a": {p: {} for p in POSITIONS}, "b": {p: {} for p in POSITIONS}}
    redraws: dict[str, Any] = {p: {} for p in POSITIONS}
    cache: dict[tuple[str, str, str], np.ndarray] = {}
    for position, (eval_set, _train) in POSITIONS.items():
        positive = data[f"{eval_set}__positive"].astype(bool)
        group = data[f"{eval_set}__group"].astype(np.int64)
        trained, random_name = f"trained_{position}", f"random_{position}"
        controls_all = (random_name, "input_only", "coord_only")
        for range_name in RANGES:
            mask = np.ones(positive.size, bool) if range_name == "all_frames" \
                else data[f"{eval_set}__gt_frame"].astype(bool)
            pos, grp = positive[mask], group[mask]
            names = [n for n in (trained, *controls_all, "head") if (eval_set, n) in scores]
            set_reason = "empty" if pos.size == 0 else ("one_class" if pos.all() or not pos.any() else None)
            entry: dict[str, Any] = {"points": int(pos.size), "positives": int(pos.sum()),
                                     "status": "not_computable" if set_reason else "ok"}
            if set_reason:
                entry["reason"] = set_reason
            ranked: dict[str, Any] = {}
            values: dict[str, Any] = {}
            if not set_reason:
                ones = np.ones(n_groups)
                for n in names:
                    ranked[n] = dg.rank(scores[(eval_set, n)][mask], pos, grp)
                    values[n] = {"ap": dg.weighted_ap(ranked[n], ones), "auroc": dg.weighted_auroc(ranked[n], ones)}
                entry.update(values)
            point[position][range_name] = entry

            boot = None
            if set_reason:
                redraws[position][range_name] = {"status": "not_run", "redraws": 0, "reason": set_reason}
            else:
                p_per, n_per = dg.class_weights_per_group(pos, grp, n_groups)
                boot = dg.bootstrap_weights(n_groups, [p_per], [n_per], replicates=replicates)
                redraws[position][range_name] = {"status": boot["status"], "redraws": boot["redraws"]}
                if boot["status"] != "ok":
                    redraws[position][range_name]["reason"] = "redraw_limit"
            set_problem = set_reason or (None if boot and boot["status"] == "ok" else "redraw_limit")

            def reps(name: str) -> np.ndarray:
                key = (eval_set, range_name, name)
                if key not in cache:
                    cache[key] = dg.replicate_values(ranked[name], boot["weights"])
                return cache[key]

            def compare(target: str, others: Sequence[str]) -> dict[str, Any]:
                if set_problem:
                    return {"status": "not_computable", "reason": set_problem}
                if any(n not in ranked for n in (target, *others)):
                    return {"status": "not_computable", "reason": "probe_failed"}
                return {"status": "ok", **dg.paired_comparison(values[target]["ap"], [values[o]["ap"] for o in others],
                                                               reps(target), [reps(o) for o in others])}

            if position in FPS_DEPENDENT and not fps_equal:
                families["a"][position][range_name] = {"status": "stopped", "reason": "stopped"}
            else:
                families["a"][position][range_name] = compare(trained, controls_all)
            families["b"][position][range_name] = compare(trained, ("head",))
        print(f"d2-probe: {position} done")
    return {"schema": SCHEMA["d2_probe"], "fps_all_equal": fps_equal, "replicates": int(replicates),
            "seed": dg.DIAG_SEED, "comparisons_per_family": dg.FAMILY_COMPARISONS,
            "interval_level": 1 - (1 - dg.INTERVAL_LEVEL) / dg.FAMILY_COMPARISONS, "boundary_ap": dg.BOUNDARY_AP,
            "max_redraw": dg.MAX_REDRAW, "probes": probes, "point": point, "bootstrap": redraws,
            "family_a": families["a"], "family_b": families["b"], "limits": list(LIMITS)}


def cmd_d2_probe(args: argparse.Namespace) -> int:
    data = load_npz(Path(args.features_npz), args.features_npz_sha256)
    shared = {"npz_sha256": args.features_npz_sha256, **d2_probe_compute(data, replicates=args.replicates)}
    print("d2-probe complete")
    return finish(args, "d2_probe", {"shared": shared}, shared)


# ----------------------------------------------------------------------------
# d3
# ----------------------------------------------------------------------------


def cmd_d3(args: argparse.Namespace) -> int:
    import torch

    from stage5.s519.video_data import load_video
    from stage5.s519p1 import diag_model as dm

    out_dir = geo.private_dir(Path(args.private_out_dir))
    device = cuda_device()
    ctx = verified_context(args)
    entries = verified_labels(args, ctx, D3_LABELS)
    shared_ckpt: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    t0 = time.time()
    for name in D3_LABELS:
        entry = entries[name]
        model, window = load_model(entry, device)
        dataset, index = video_dataset(ctx.validation, window)
        videos = [v for v in index.videos if v.num_windows > 0]
        if len(videos) != len(index.videos):
            raise DiagStop("a validation video has no window")
        # pass 1: each video's normal (a) context vector, for condition (d)
        contexts = []
        for v in videos:
            raw = load_video(dataset, v)
            targets, tokens = dm.c1_video_tokens(model, dm.to_device(raw.windows, device))
            mixed = dm.mean_context(model, tokens)
            if any(not torch.equal(mixed[0], m) for m in mixed):
                raise DiagStop("the mean context differs between windows of one video")
            contexts.append(mixed[0].detach().clone())
            del targets, tokens, mixed
        identity = IdentityCheck()
        per_video, z_rows = [], {c: [] for c in ("a", "b", "c", "d")}
        e_pos, e_grp = [], []
        repeat_max = 0.0
        for k, v in enumerate(videos):
            raw = load_video(dataset, v)
            batches = dm.to_device(raw.windows, device)
            arrays_w = [window_arrays(w) for w in raw.windows]
            targets, tokens = dm.c1_video_tokens(model, batches)
            normal = dm.mean_context(model, tokens)
            out_a = dm.c1_logits(model, targets, normal)
            targets_b, tokens_b = dm.c1_video_tokens(model, batches)
            out_b = dm.c1_logits(model, targets_b, dm.mean_context(model, tokens_b))
            own = [dm.mean_context(model, [t])[0] for t in tokens]
            out_c = dm.c1_logits(model, targets, own)
            other = contexts[(k + 1) % len(videos)]
            out_d = dm.c1_logits(model, targets, [other] * len(targets))
            ident = ctx.identity_of[str(ctx.validation[v.h5_index])]
            identity.video(ctx, entry["label"], ident, args, arrays_w[0]["n_source"], arrays_w, [o[1] for o in out_a])
            z = {c: [] for c in z_rows}
            for wi, (raw_w, w) in enumerate(zip(raw.windows, arrays_w)):
                rows = dg.uniform_indices(np.flatnonzero(w["supervised"]), dg.EVAL_CAP,
                                          dg.window_rng(dg.DIAG_SEED, SPLIT_CODE["validation"], v.h5_index,
                                                        raw_w.window_id, PURPOSE_CODE["E"]))
                for c, out in (("a", out_a), ("b", out_b), ("c", out_c), ("d", out_d)):
                    z[c].append(dm.logit_margin(out[wi][0])[rows])
                e_pos.append(w["positive"][rows])
                e_grp.append(np.full(rows.size, k, dtype=np.int16))
            zc = {c: np.concatenate(parts) for c, parts in z.items()}
            eps = zc["b"] - zc["a"]
            repeat_max = max(repeat_max, float(np.abs(eps).max(initial=0.0)))
            per_video.append({c: dg.d3_video(zc[c] - zc["a"], eps) for c in ("c", "d")})
            for c in z_rows:
                z_rows[c].append(zc[c].astype(np.float32))
            del targets, tokens, targets_b, tokens_b
            torch.cuda.empty_cache()
        check = identity.result()
        print(f"d3 {name[-3:]} identity: argmax {check['argmax_agreement']:.6f}, "
              f"max |dprob| {check['max_abs_prob_diff']:.3e}, passed {check['passed']}, repeat max {repeat_max:.3e}")
        if not check["passed"]:
            raise DiagStop("condition (a) failed the identity check against the saved predictions (D3 stops)")
        if repeat_max > D3_REPEAT_STOP:
            raise DiagStop("condition (b) differs from (a) by more than 1e-5 (D3 stops)")
        pos = np.concatenate(e_pos)
        grp = np.concatenate(e_grp).astype(np.int64)
        z_all = {c: np.concatenate(z_rows[c]).astype(np.float64) for c in z_rows}
        key = f"e{entry['target'].epoch:02d}"
        shared_ckpt[key] = d3_checkpoint_shared(checkpoint_sha256=entry["target"].checkpoint_sha256,
                                                identity=check, repeat_max=repeat_max, z=z_all, positive=pos,
                                                group=grp, n_videos=len(videos), per_video=per_video)
        for c in z_rows:
            arrays[f"{key}__z_{c}"] = np.concatenate(z_rows[c])
        arrays[f"{key}__positive"], arrays[f"{key}__group"] = pos, grp.astype(np.int16)
        del model
        torch.cuda.empty_cache()
    data = npz_buffer(arrays)
    npz_sha = sha256_bytes(data)
    capacity = check_capacity(args, len(data) + 64 * 1024)
    shared = d3_shared(pins_sha256=entries[D3_LABELS[0]]["pins_sha256"], checkpoints=shared_ckpt,
                       npz_sha256=npz_sha, capacity=capacity, gpu_seconds=time.time() - t0)
    precheck_shared("d3", shared)
    npz = write_npz(out_dir, NPZ_NAME["d3"], data)
    if file_sha256(npz) != npz_sha:
        raise DiagStop("the written NPZ differs from the bytes that were hashed")
    private = {"npz": npz.name, "shared": shared}
    print("d3 complete")
    return finish(args, "d3", private, shared)


def d3_checkpoint_shared(*, checkpoint_sha256: str, identity: Mapping[str, Any], repeat_max: float,
                         z: Mapping[str, np.ndarray], positive: np.ndarray, group: np.ndarray, n_videos: int,
                         per_video: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ones = np.ones(n_videos)
    descriptive = {}
    for c in ("a", "b", "c", "d"):
        r = dg.rank(z[c], positive, group)
        descriptive[c] = {"ap": dg.weighted_ap(r, ones), "auroc": dg.weighted_auroc(r, ones),
                          "positive_predictions": int(np.sum(z[c] > 0))}
    return {"checkpoint_sha256": checkpoint_sha256, "identity_check": dict(identity),
            "repeat_max_abs": float(repeat_max), "points": int(positive.size), "positives": int(positive.sum()),
            "own_window": dg.d3_summary([p["c"] for p in per_video]),
            "other_video": dg.d3_summary([p["d"] for p in per_video]), "descriptive": descriptive}


def d3_shared(*, pins_sha256: str, checkpoints: Mapping[str, Any], npz_sha256: str, capacity: Mapping[str, int],
              gpu_seconds: float) -> dict[str, Any]:
    return {"schema": SCHEMA["d3"], "pins_sha256": pins_sha256,
            "rule": {"rms_factor": dg.D3_RMS_FACTOR, "rms_floor": dg.D3_RMS_FLOOR, "upper": dg.D3_UPPER,
                     "lower": dg.D3_LOWER, "repeat_stop": D3_REPEAT_STOP},
            "checkpoints": dict(checkpoints), "npz_sha256": npz_sha256, "capacity": dict(capacity),
            "gpu_seconds": float(gpu_seconds), "limits": list(LIMITS[:3])}


# ----------------------------------------------------------------------------
# arguments and entry point
# ----------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-19.1 S19.1-3: limited diagnosis D1-D3.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("d1", cmd_d1), ("d2-extract", cmd_d2_extract), ("d2-probe", cmd_d2_probe), ("d3", cmd_d3)):
        cmd = sub.add_parser(name)
        if name != "d2-probe":
            geo._common(cmd)
        if name in ("d2-extract", "d3"):
            cmd.add_argument("--pins", default=str(an.DEFAULT_PINS))
            cmd.add_argument("--run_root_m1", required=True, help="holds the seed-42 runs")
            cmd.add_argument("--intermediate_root", required=True)
            cmd.add_argument("--intermediate_suffix", default="_pseudo3d.h5")
        if name == "d2-probe":
            cmd.add_argument("--features_npz", required=True)
            cmd.add_argument("--features_npz_sha256", required=True)
            cmd.add_argument("--replicates", type=int, default=dg.BOOT_REPLICATES)
        cmd.add_argument("--diag_private_root", required=True, help="the S19.1-3 private work root (1 GB budget)")
        cmd.add_argument("--private_budget_bytes", type=int, default=DIAG_BUDGET_BYTES)
        cmd.add_argument("--private_out_dir", required=True)
        cmd.add_argument("--shared_json", required=True)
        cmd.set_defaults(func=func)
    return parser.parse_args(argv)


try:
    from stage5.s519.errors import S519Error as _S519Error
except ImportError:  # pragma: no cover
    _S519Error = DiagStop
STOPS = an.STOPS + (DiagStop, dg.DiagError, _S519Error)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return int(args.func(args))
    except STOPS as error:
        print(f"STOP ({error.__class__.__name__}): {geo.scrub(str(error))}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 -- the traceback may carry paths or names; keep it private
        import traceback

        where = "suppressed"
        try:
            target = geo.private_dir(Path(args.private_out_dir)) / "error_traceback_DO_NOT_SHARE.txt"
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(traceback.format_exc())
            where = "written to the private directory"
        except OSError:
            pass
        print(f"STOP (unexpected {error.__class__.__name__}); traceback {where}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
