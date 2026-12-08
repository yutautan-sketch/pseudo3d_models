from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import view_stage5_s5_19_p1 as viewer

from . import sampling as smp

# ----------------------------------------------------------------------------
# S5-19.1 visual review on the Ubuntu side (viewer spec v2 2, 3, 6.3, 7; report 17.3, 19.3). numpy only.
#
#   view data   one common transform per video (centre of the bounding box, one isotropic scale; a zero range gives
#               scale 1); per pair the transformed points (float32), frame (int32) and 0/1 masks gt / valid / a / b
#               in the teacher point order. A / B follow the plan's assignment; nothing else (no condition, seed,
#               epoch, alias, path) is written into a pair file or the manifest. The transform parameters stay in
#               the private prepare record on Ubuntu (equal centres would tell which pairs share a video).
#   findings    the returned log is re-checked with the viewer's own rules (hash chain, bindings, kinds, order,
#               answers); every plan pair must be done (stage1 -> gt_reveal -> stage2); then the final table.
#   unblind     the fixed table is re-derived from the fixed log and compared byte for byte; answers are mapped
#               to conditions through the plan; q1 counts use the stage-1 answer (corrections counted apart).
# ----------------------------------------------------------------------------

CSV_COLUMNS = ("display_id", "a_localizable", "b_localizable", "q1_presence_position", "q1_corrected",
               "q1_correction_reason", "q2_gt_agreement", "q3_distractors", "q4_frame_gaps", "q5_overall",
               "gt_doubt", "note", "stage1_utc", "stage2_utc", "stage1_session", "stage2_session")
META_SCHEMA = "s5_19_1_findings_meta_v1"
ITEMS = ("q1_presence_position", "q2_gt_agreement", "q3_distractors", "q4_frame_gaps", "q5_overall")
OUTCOMES = ("C1-1_better", "C0_better", "same", "undecidable")
EPOCH_GROUPS = {5: "epoch_05", 10: "epoch_10", 20: "epoch_20"}


class ReviewError(ValueError):
    """A review input or output check failed; nothing further is written."""


# ----------------------------------------------------------------------------
# view data
# ----------------------------------------------------------------------------


def video_transform(points: np.ndarray) -> dict[str, Any]:
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        raise ReviewError("teacher points are not a non-empty [N, 3] array")
    if not np.all(np.isfinite(xyz)):
        raise ReviewError("teacher points contain a non-finite coordinate")
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    span = float((hi - lo).max())
    return {"centre": [float(v) for v in (lo + hi) / 2.0], "scale": 1.0 / span if span > 0 else 1.0,
            "zero_range": not span > 0}


def pair_arrays(points: np.ndarray, frame_order: np.ndarray, gt: np.ndarray, valid: np.ndarray,
                pred_a: np.ndarray, pred_b: np.ndarray, transform: Mapping[str, Any]) -> dict[str, np.ndarray]:
    n = int(np.asarray(frame_order).shape[0])
    for name, array in (("gt", gt), ("valid", valid), ("a", pred_a), ("b", pred_b)):
        if np.asarray(array).shape != (n,):
            raise ReviewError(f"{name}: not one value per teacher point")
    xyz = ((np.asarray(points, dtype=np.float64) - np.asarray(transform["centre"])) * transform["scale"])
    out = {"xyz": xyz.astype(np.float32), "frame": np.asarray(frame_order).astype(np.int32),
           "gt": np.asarray(gt, dtype=bool).astype(np.uint8), "valid": np.asarray(valid, dtype=bool).astype(np.uint8),
           "a": np.asarray(pred_a, dtype=bool).astype(np.uint8), "b": np.asarray(pred_b, dtype=bool).astype(np.uint8)}
    if np.any(out["frame"].astype(np.int64) != np.asarray(frame_order)):
        raise ReviewError("frame numbers do not fit int32")
    viewer.verify_pair_arrays(out, n)
    return out


def write_exclusive(path: Path, data: bytes, mode: int = 0o600) -> str:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
        if mode != 0o600:
            os.fchmod(fd, mode)
    finally:
        os.close(fd)
    return viewer.sha256_file(path)


def write_pair(view_dir: Path, display_id: str, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{k: arrays[k] for k in viewer.PAIR_ARRAYS})
    name = f"{display_id}.npz"
    digest = write_exclusive(Path(view_dir) / name, buffer.getvalue())
    return {"display_id": display_id, "file": name, "sha256": digest, "n_points": int(arrays["frame"].shape[0])}


def manifest_bytes(plan_sha256: str, entries: Sequence[Mapping[str, Any]]) -> bytes:
    return viewer.manifest_bytes(plan_sha256, [dict(e) for e in entries])


def size_estimate(points_per_pair: Sequence[int], existing_bytes: int, budget_bytes: int, *, margin: float = 1.1
                  ) -> dict[str, Any]:
    """Uncompressed pair data (the compressed files are smaller), the manifest and logs are within the margin."""
    pairs = int(sum(points_per_pair)) * viewer.BYTES_PER_POINT
    total = existing_bytes + int(pairs * margin)
    tier = "over_budget" if total > budget_bytes else ("under_1gb" if total < 10 ** 9 else "1gb_to_budget")
    return {"pair_bytes_uncompressed": pairs, "existing_bytes": int(existing_bytes), "margin": margin,
            "total_with_margin": total, "budget_bytes": int(budget_bytes), "tier": tier,
            "largest_pair_points": int(max(points_per_pair, default=0)),
            "largest_pair_render_bytes_estimate": int(max(points_per_pair, default=0)) * 60}


def tree_bytes(root: Path) -> int:
    total = 0
    for directory, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(directory, name)).st_size
            except OSError:
                pass
    return total


def plan_checked(record: Mapping[str, Any], *, require_full: bool, expected_plan_sha256: str | None) -> dict:
    plan = record.get("plan") or {}
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if smp.canonical_sha256(body) != plan.get("plan_sha256"):
        raise ReviewError("the sample plan does not hash to its recorded plan_sha256")
    if expected_plan_sha256 is not None and plan["plan_sha256"] != expected_plan_sha256:
        raise ReviewError("the sample plan is not the fixed plan")
    if plan.get("assignment_rule") != smp.ASSIGNMENT_RULE:
        raise ReviewError("the sample plan does not use the current assignment rule")
    if require_full and plan["n_pairs"] != plan["expected_pairs"]:
        raise ReviewError("the sample plan has a shortfall")
    ids = [p["display_id"] for p in plan["pairs"]]
    if sorted(ids) != [f"pair_{i:03d}" for i in range(1, len(ids) + 1)]:
        raise ReviewError("the plan display ids are not pair_001 .. pair_N")
    return plan


# ----------------------------------------------------------------------------
# findings: verify the returned log, then the final table
# ----------------------------------------------------------------------------


def verified_records(log_path: Path, *, plan_sha256: str, manifest_sha256: str, ids: Sequence[str]
                     ) -> list[dict[str, Any]]:
    try:
        records, _prev, tail = viewer.parse_log(Path(log_path))
        if tail >= 0:
            raise ReviewError("the findings log ends with a cut-off line (recover it with the viewer first)")
        if not records:
            raise ReviewError("the findings log is empty")
        viewer.check_bindings(records, plan_sha256=plan_sha256, manifest_sha256=manifest_sha256)
        state = viewer.pair_states(records, ids)
    except viewer.ViewerStop as error:
        raise ReviewError(str(error)) from error
    missing = sum(1 for v in state.values() if v != "done")
    if missing:
        raise ReviewError(f"the findings are incomplete: {len(ids) - missing}/{len(ids)} pairs done; nothing fixed")
    return records


def table(records: Sequence[Mapping[str, Any]], ids: Sequence[str]) -> list[dict[str, str]]:
    rows = {d: {c: "" for c in CSV_COLUMNS} for d in ids}
    for record in records:
        display_id = record["display_id"]
        if display_id is None or record["kind"] == "gt_reveal":
            continue
        row = rows[display_id]
        row["display_id"] = display_id
        for key, value in record["answers"].items():
            row[key] = value
        if record["kind"] == "stage1":
            row["stage1_utc"], row["stage1_session"] = record["utc"], str(record["session"])
        elif record["kind"] == "stage2":
            row["stage2_utc"], row["stage2_session"] = record["utc"], str(record["session"])
    return [rows[d] for d in ids]


def table_bytes(rows: Sequence[Mapping[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def meta_bytes(*, plan_sha256: str, manifest_sha256: str, log_sha256: str, csv_sha256: str,
               records: Sequence[Mapping[str, Any]], n_pairs: int) -> bytes:
    payload = {"schema": META_SCHEMA, "plan_sha256": plan_sha256, "manifest_sha256": manifest_sha256,
               "viewer_version": viewer.VIEWER_VERSION, "scoring_schema": viewer.SCORING_SCHEMA,
               "log_sha256": log_sha256, "csv_sha256": csv_sha256, "columns": list(CSV_COLUMNS),
               "n_pairs": n_pairs, "n_q1_corrections": sum(1 for r in records if r["kind"] == "q1_correction"),
               "sessions": max(r["session"] for r in records)}
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


# ----------------------------------------------------------------------------
# unblind: answers -> conditions, aggregates only
# ----------------------------------------------------------------------------


def outcome(answer: str, pair: Mapping[str, Any]) -> str:
    if answer in ("same", "undecidable"):
        return answer
    condition = pair[answer]                       # "A" / "B" -> "C0" / "C1-1"
    return f"{condition}_better"


def aggregate(rows: Sequence[Mapping[str, str]], plan: Mapping[str, Any]) -> dict[str, Any]:
    pairs = {p["display_id"]: p for p in plan["pairs"]}
    if [r["display_id"] for r in rows] != sorted(pairs):
        raise ReviewError("the table does not list exactly the plan's pairs")
    zero = lambda keys: {k: 0 for k in keys}  # noqa: E731
    basic = {g: {q: {**zero(OUTCOMES), "n": 0} for q in ITEMS} for g in EPOCH_GROUPS.values()}
    by_position = {g: {pos: {q: {**zero(OUTCOMES), "n": 0} for q in ITEMS}
                       for pos in (smp.LOWER, smp.UPPER, smp.CENTER)} for g in EPOCH_GROUPS.values()}
    localizable = {g: {c: zero(viewer.LOCALIZABLE) for c in ("C0", "C1-1")} for g in EPOCH_GROUPS.values()}
    a_answers = {q: {**zero(viewer.CHOICE), "n": 0} for q in ITEMS}
    gt_doubt = zero(viewer.GT_DOUBT)
    corrections = 0
    for row in rows:
        pair = pairs[row["display_id"]]
        group = EPOCH_GROUPS[int(pair["epoch"])]
        for q in ITEMS:
            answer = row[q]                       # q1: the stage-1 answer, never the correction
            result = outcome(answer, pair)
            basic[group][q][result] += 1
            basic[group][q]["n"] += 1
            by_position[group][pair["position"]][q][result] += 1
            by_position[group][pair["position"]][q]["n"] += 1
            a_answers[q][answer] += 1
            a_answers[q]["n"] += 1
        localizable[group][pair["A"]][row["a_localizable"]] += 1
        localizable[group][pair["B"]][row["b_localizable"]] += 1
        gt_doubt[row["gt_doubt"]] += 1
        corrections += 1 if row["q1_corrected"] else 0
    return {"basic": basic, "by_position": by_position, "localizable": localizable, "a_answers": a_answers,
            "q1_corrections": corrections, "gt_doubt": gt_doubt}
