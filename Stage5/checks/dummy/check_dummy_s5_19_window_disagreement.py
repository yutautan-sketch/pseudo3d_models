"""S5-19 S19-11 window-disagreement report: self-check on synthetic metrics. DRAFT: not reviewed, never run.

Stdlib only: no torch, no H5, no real run. Every metrics.json is built here from a small table of points whose results are worked
out by hand below, in the format of stage5.s519.evaluation (a separate check on the real writer is not made here: the format is
read from that module, not exercised). Not part of the 43 IDs or of A-CMP.

    python checks/dummy/check_dummy_s5_19_window_disagreement.py; echo "exit=$?"

Hand table (delta = 0). A point is (votes, min, max, both a positive and a negative window prediction, label).
    video 0, M = 3: (1, .5, .5, no, 1) single window, out of every denominator
                    (2, .2, .6, yes, 1)  spread .4
                    (2, .7, .8, no, 1)   spread .1
                    (3, .1, .1, no, 0)   spread 0, a real zero
                    (2, .3, .9, yes, -1) spread .6, ignore: only in the group "all"
    video 1, M = 2: (2, .5, .7, yes, 0)  spread .2
                    (1, .4, .4, no, 1)   single window
    video 2, M = 1: (1, .9, .9, no, 1)   single window
Group "all", M >= 2 and all videos alike: 5 points, spreads .4 .1 0 .6 .2, mean .26, median .2, mixed 3/5 = .6;
per-video spread means .275 and .2, so mean and median .2375; video 2 has no target and is not averaged in as 0.
With the single-window points added as 0 the denominator would be 8 and the mean .1625.
Group "gt_positive": 2 points (.4, .1), one video. Group "gt_negative": 2 points (0, .2), two videos, mixed 1/2.

Input provenance (report 195.3, plan A): every case reads through a verified-runs record in the format of
compare_stage5_s5_19_runs.verified_runs_record, built here from the fixture as the comparison would have verified it (sealed() below;
completed_epochs is 1..the last fixture epoch, the fixture writing manifests for the fixed epochs only). Its SHA-256 is taken when
it is written and passed as the fixed expectation. The writer check feeds the comparison CLI's own function to the summary.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import statistics
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(STAGE5 / "checks" / "real_h5")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import summarize_stage5_s5_19_window_disagreement as wd  # noqa: E402

CASES: dict[str, Callable[[], dict[str, bool]]] = {}
VIDEOS = {0: (3, [(1, .5, .5, False, 1), (2, .2, .6, True, 1), (2, .7, .8, False, 1), (3, .1, .1, False, 0),
                  (2, .3, .9, True, -1)]),
          1: (2, [(2, .5, .7, True, 0), (1, .4, .4, False, 1)]),
          2: (1, [(1, .9, .9, False, 1)])}
GROUP_MEMBERS: dict[str, Callable[[int], bool]] = {"all": lambda _label: True, "gt_positive": lambda label: label == 1,
                                                   "gt_negative": lambda label: label == 0}
SPLIT_SHA256 = hashlib.sha256(b"synthetic split manifest").hexdigest()
RECORD_NAME = "verified_runs.json"
EMPTY = {"points": 0, "spread_mean": None, "spread_median": None, "mixed_rate": None,
         "undefined_reason": wd.UNDEFINED_NO_POINT}


def case(function: Callable[[], dict[str, bool]]) -> Callable[[], dict[str, bool]]:
    CASES[function.__name__] = function
    return function


def close(a: Any, b: float) -> bool:
    return a is not None and abs(a - b) < 1e-9


def targets(points: list[tuple], group: str, delta: float) -> tuple[list[float], int]:
    chosen = [p for p in points if p[0] >= 2 and GROUP_MEMBERS[group](p[4])]
    return [p[2] + delta - p[1] for p in chosen], sum(1 for p in chosen if p[3])


def video_entry(h5_index: int, delta: float) -> dict[str, Any]:
    windows, points = VIDEOS[h5_index]
    breakdown = {}
    for group in wd.GROUPS:
        spreads, mixed = targets(points, group, delta)
        breakdown[group] = dict(EMPTY) if not spreads else {
            "points": len(spreads), "spread_mean": statistics.fmean(spreads), "spread_median": statistics.median(spreads),
            "mixed_rate": mixed / len(spreads)}
    return {"h5_index": h5_index, "num_windows": windows, "stratum": "M1" if windows == 1 else "M2plus",
            "window_disagreement": breakdown}


def aggregate(indices: list[int], group: str, delta: float) -> dict[str, Any]:
    spreads, mixed, per_video = [], 0, []
    for h5_index in indices:
        values, video_mixed = targets(VIDEOS[h5_index][1], group, delta)
        if values:
            spreads += values
            mixed += video_mixed
            per_video.append(statistics.fmean(values))
    if not spreads:
        return {**EMPTY, "video_spread_mean_mean": None, "video_spread_mean_median": None, "videos": 0}
    return {"points": len(spreads), "spread_mean": statistics.fmean(spreads), "spread_median": statistics.median(spreads),
            "mixed_rate": mixed / len(spreads), "video_spread_mean_mean": statistics.fmean(per_video),
            "video_spread_mean_median": statistics.median(per_video), "videos": len(per_video)}


def split_metrics(indices: list[int], delta: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stratum in wd.STRATA:
        selected = [i for i in indices if stratum == "all" or ("M1" if VIDEOS[i][0] == 1 else "M2plus") == stratum]
        out[stratum] = {group: aggregate(selected, group, delta) for group in wd.GROUPS}
        out[stratum]["videos"] = len(selected)
    return {"per_video": [video_entry(i, delta) for i in indices], "window_disagreement": out}


def identity(preset: str, seed: int) -> dict[str, Any]:
    """run.json identity as the training CLI writes it: one structure per preset, one contract per seed, one split."""
    return {"logical_run_id": wd.run_directory_name(preset, seed), "preset": preset, "run_seed": seed,
            "active_sha256": hashlib.sha256(f"active {preset}".encode()).hexdigest(),
            "training_contract_sha256": hashlib.sha256(f"contract {seed}".encode()).hexdigest(),
            "split_manifest_sha256": SPLIT_SHA256}


def write_run(root: Path, preset: str, seed: int, delta: float, *, complete: bool = True,
              epochs: tuple[int, ...] = wd.FIXED_EPOCHS, sanity: bool = True) -> Path:
    run = root / wd.run_directory_name(preset, seed)
    (run / "manifests").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(identity(preset, seed)), encoding="utf-8")
    for epoch in epochs:
        directory = run / "epochs" / f"epoch_{epoch:04d}"
        directory.mkdir(parents=True)
        metrics = {"epoch": epoch, "validation": split_metrics([0, 1, 2], delta),
                   "train_sanity": split_metrics([0, 1], delta) if sanity else None}
        path = directory / "metrics.json"
        path.write_text(json.dumps(metrics), encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = f"epochs/epoch_{epoch:04d}/metrics.json"
        (run / "manifests" / f"epoch_{epoch:04d}_complete.json").write_text(
            json.dumps({"files": {"permanent": {relative: digest}}}), encoding="utf-8")
    if complete:
        aux = run / "aux_best.json"
        aux.write_text("{}\n", encoding="utf-8")
        (run / "ledger.jsonl").write_text(
            json.dumps({"event": "run_complete", "aux_best_sha256": hashlib.sha256(aux.read_bytes()).hexdigest()}) + "\n",
            encoding="utf-8")
    return run


def delta_of(preset: str) -> float:
    return .01 if preset.startswith("C2-") else 0.0  # C2-k minus C1-k is .01 in every spread with a target


def world(root: Path, *, leave_out: tuple[str, int] | None = None, **run_options: Any) -> None:
    for preset in wd.PRESETS:
        for seed in wd.SEEDS:
            if (preset, seed) != leave_out:
                write_run(root, preset, seed, delta_of(preset), **(run_options if (preset, seed) == ("C0", 42) else {}))


def verified_record(runs: Path) -> dict[str, Any]:
    """What the comparison would record after verifying these runs (compare_stage5_s5_19_runs.verified_runs_record)."""
    entries: dict[str, Any] = {}
    for preset in wd.PRESETS:
        for seed in wd.SEEDS:
            run = runs / wd.run_directory_name(preset, seed)
            entry: dict[str, Any] = {"preset": preset, "run_seed": seed}
            if not (run / "run.json").is_file():
                entry.update(status="missing", identity=None, run_complete=False, completed_epochs=[], fixed_epochs={})
            else:
                manifests = {e: run / "manifests" / f"epoch_{e:04d}_complete.json" for e in wd.FIXED_EPOCHS}
                present = [e for e, path in manifests.items() if path.is_file()]
                fixed = {}
                for epoch in present:
                    listed = json.loads(manifests[epoch].read_text(encoding="utf-8"))["files"]["permanent"]
                    fixed[str(epoch)] = {"manifest_sha256": hashlib.sha256(manifests[epoch].read_bytes()).hexdigest(),
                                         "metrics_sha256": listed[f"epochs/epoch_{epoch:04d}/metrics.json"]}
                entry.update(status="verified", identity=json.loads((run / "run.json").read_text(encoding="utf-8")),
                             run_complete=wd.run_is_complete(run), completed_epochs=list(range(1, max(present, default=0) + 1)),
                             fixed_epochs=fixed)
            entries[wd.run_directory_name(preset, seed)] = entry
    return {"schema": wd.VERIFIED_SCHEMA, "split_manifest_sha256": SPLIT_SHA256, "fixed_epochs": list(wd.FIXED_EPOCHS),
            "runs": entries, "meaning": "synthetic"}


def write_record(root: Path, record: dict[str, Any]) -> str:
    path = root / RECORD_NAME
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sealed(root: Path) -> str:
    """The verification of the runs as they are now; its SHA-256 is the fixed expectation of every later execute."""
    return write_record(root, verified_record(root / "runs"))


def execute(root: Path, *extra: str, expected: str | None = None) -> tuple[int, dict[str, Any] | None, Path, str]:
    """The summary over the runs. Without a sealed record, the runs are verified (sealed) as they are now."""
    if expected is None:
        expected = sealed(root) if not (root / RECORD_NAME).exists() else \
            hashlib.sha256((root / RECORD_NAME).read_bytes()).hexdigest()
    shared = root / "out" / "shared"
    private = root / "out" / "private"
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
        code = wd.main(["--run_root", str(root / "runs"), "--verified_runs", str(root / RECORD_NAME),
                        "--verified_runs_sha256", expected, "--shared_dir", str(shared), "--private_dir", str(private),
                        *extra], stamp=lambda: "20261106T000000Z")
    target = shared / wd.SHARED_NAME
    return code, json.loads(target.read_text(encoding="utf-8")) if target.is_file() else None, private, stderr.getvalue()


def row_of(report: dict[str, Any], split: str, preset: str, seed: int, epoch: int, stratum: str, group: str) -> dict[str, Any]:
    return next(r["row"] for r in report["run_rows"] if (r["split"], r["preset"], r["seed"], r["epoch"], r["stratum"], r["group"])
                == (split, preset, seed, epoch, stratum, group))


def in_world(function: Callable[[Path], dict[str, bool]], **world_options: Any) -> dict[str, bool]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        world(root / "runs", **world_options)
        return function(root)


def _mutate_metrics(root: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Change one metrics file and keep its manifest consistent, so only the check under test can refuse it."""
    run = root / "runs" / wd.run_directory_name("C0", 42)
    path = run / "epochs" / "epoch_0005" / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    change(metrics)
    path.write_text(json.dumps(metrics), encoding="utf-8")
    manifest = run / "manifests" / "epoch_0005_complete.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["files"]["permanent"]["epochs/epoch_0005/metrics.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(record), encoding="utf-8")


# ---- the denominator and the values --------------------------------------------------------------------------------


@case
def hand_values_group_all() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        code, report, _private, _text = execute(root)
        row = row_of(report, "validation", "C0", 42, 5, "M2plus", "all")
        return {"exit": code == 0, "points": row["points"] == 5, "mean": close(row["spread_mean"], .26),
                "median": close(row["spread_median"], .2), "mixed": close(row["mixed_rate"], .6),
                "video_mean": close(row["video_spread_mean_mean"], .2375),
                "video_median": close(row["video_spread_mean_median"], .2375),
                "video_points": close(row["video_points_mean"], 2.5), "videos": row["videos_with_target"] == 2}
    return in_world(run)


@case
def single_window_points_are_not_in_the_denominator() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        row = row_of(report, "validation", "C0", 42, 5, "all", "all")
        return {"five_not_eight": row["points"] == 5, "mean_is_not_diluted": not close(row["spread_mean"], .1625),
                "video_2_not_averaged": row["videos"] == 3 and row["videos_with_target"] == 2
                and row["videos_without_target"] == 1 and close(row["video_spread_mean_mean"], .2375)}
    return in_world(run)


@case
def gt_groups_are_separate_and_hold_supervised_points_only() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        positive = row_of(report, "validation", "C0", 42, 5, "all", "gt_positive")
        negative = row_of(report, "validation", "C0", 42, 5, "all", "gt_negative")
        return {"positive": positive["points"] == 2 and close(positive["spread_mean"], .25)
                and close(positive["mixed_rate"], .5) and positive["videos_with_target"] == 1,
                "negative": negative["points"] == 2 and close(negative["spread_mean"], .1)
                and close(negative["mixed_rate"], .5) and negative["videos_with_target"] == 2,
                "ignore_only_in_all": positive["points"] + negative["points"] < 5}
    return in_world(run)


@case
def stratum_m1_is_undefined_not_zero() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        row = row_of(report, "validation", "C0", 42, 5, "M1", "all")
        empty = row_of(report, "train_sanity", "C0", 42, 5, "M1", "all")  # no M = 1 video in this split
        return {"m1_has_a_video": row["videos"] == 1 and row["points"] == 0,
                "null_not_zero": row["spread_mean"] is None and row["mixed_rate"] is None,
                "reason": row["undefined_reason"] == wd.UNDEFINED_NO_POINT,
                "empty_stratum": empty["videos"] == 0 and empty["undefined_reason"] == wd.UNDEFINED_EMPTY}
    return in_world(run)


# ---- the tables -----------------------------------------------------------------------------------------------------


@case
def seed_summary_has_every_value_and_the_sample_sd() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        row = next(r for r in report["by_condition"]["validation"]
                   if (r["preset"], r["epoch"], r["stratum"], r["group"]) == ("C0", 5, "M2plus", "all"))
        summary = row["metrics"]["spread_mean"]
        return {"three_values": summary["n_defined"] == 3 and len(summary["values"]) == 3, "mean": close(summary["mean"], .26),
                "sd_zero_here": close(summary["sd"], 0.0)}
    return in_world(run)


@case
def four_same_position_pairs_are_always_there() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        rows = report["same_position"]["validation"]
        row = next(r for r in rows if (r["position"], r["epoch"], r["stratum"], r["group"]) == (3, 10, "all", "all"))
        return {"count": len(rows) == 4 * 3 * 3 * 3, "positions": {r["position"] for r in rows} == {1, 2, 3, 4},
                "diff": close(row["metrics"]["spread_mean"]["c2_minus_c1"]["mean"], .01),
                "same_mixed_rate": close(row["metrics"]["mixed_rate"]["c2_minus_c1"]["mean"], 0.0)}
    return in_world(run)


@case
def train_sanity_is_a_table_of_its_own() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        validation = row_of(report, "validation", "C0", 42, 5, "all", "all")
        sanity = row_of(report, "train_sanity", "C0", 42, 5, "all", "all")
        return {"separate": set(report["by_condition"]) == {"validation", "train_sanity"},
                "not_merged": validation["videos"] == 3 and sanity["videos"] == 2}
    return in_world(run)


@case
def only_fixed_epochs_are_read() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        (root / "runs" / wd.run_directory_name("C0", 42) / "manifests" / "epoch_0006_complete.json").write_text("not json")
        code, report, _private, _text = execute(root)
        return {"exit": code == 0, "epochs": {r["epoch"] for r in report["run_rows"]} == {5, 10, 20}}
    return in_world(run)


# ---- nothing is filled in, nothing is decided ------------------------------------------------------------------------


@case
def a_missing_run_is_shown_and_not_filled() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        code, report, _private, _text = execute(root)
        row = next(r for r in report["by_condition"]["validation"]
                   if (r["preset"], r["epoch"], r["stratum"], r["group"]) == ("C1-1", 5, "all", "all"))
        summary = row["metrics"]["spread_mean"]
        pair = next(r for r in report["same_position"]["validation"]
                    if (r["position"], r["epoch"], r["stratum"], r["group"]) == (1, 5, "all", "all"))
        return {"exit": code == 4, "incomplete": report["collection_complete"] is False and report["complete_runs"] == 26,
                "listed": {"preset": "C1-1", "seed": 100, "epoch": None, "split": None, "reason": "run_missing"} in report["missing"],
                "value_null": summary["values"][1] is None and summary["mean"] is None and summary["n_defined"] == 2,
                "pair_null": pair["metrics"]["spread_mean"]["c2_minus_c1"]["mean"] is None}
    return in_world(run, leave_out=("C1-1", 100))


@case
def a_filled_zero_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        def change(metrics: dict[str, Any]) -> None:
            metrics["validation"]["per_video"][2]["window_disagreement"]["all"]["spread_mean"] = 0.0

        _mutate_metrics(root, change)
        code, report, _private, text = execute(root)
        return {"exit": code == 2, "code": "zero_filled_value" in text, "no_report": report is None}
    return in_world(run)


@case
def a_single_window_point_in_the_denominator_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        def change(metrics: dict[str, Any]) -> None:
            metrics["validation"]["per_video"][2]["window_disagreement"]["all"] = {
                "points": 1, "spread_mean": 0.0, "spread_median": 0.0, "mixed_rate": 0.0}

        _mutate_metrics(root, change)
        code, _report, _private, text = execute(root)
        return {"exit": code == 2, "code": "single_window_point_counted" in text}
    return in_world(run)


@case
def an_aggregate_that_differs_from_the_videos_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        def change(metrics: dict[str, Any]) -> None:
            metrics["validation"]["window_disagreement"]["all"]["all"]["spread_mean"] = .5

        _mutate_metrics(root, change)
        code, _report, _private, text = execute(root)
        return {"exit": code == 2, "code": "aggregate_differs_from_per_video" in text}
    return in_world(run)


@case
def a_changed_metrics_file_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        path = root / "runs" / wd.run_directory_name("C0", 42) / "epochs" / "epoch_0005" / "metrics.json"
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        code, _report, _private, text = execute(root)
        return {"exit": code == 2, "code": "metrics_hash_mismatch" in text}
    return in_world(run)


@case
def an_unknown_directory_or_identity_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        (root / "runs" / "backup_of_a_run").mkdir()
        unknown, _r, _p, text = execute(root)
        (root / "runs" / "backup_of_a_run").rmdir()
        (root / "runs" / wd.run_directory_name("C0", 42) / "run.json").write_text(
            json.dumps({"preset": "C0", "run_seed": 100}), encoding="utf-8")
        identity, _r, _p, identity_text = execute(root)
        return {"unknown": unknown == 2 and "unknown_run_directory" in text,
                "identity": identity == 2 and "run_identity_mismatch" in identity_text}
    return in_world(run)


@case
def the_shared_report_holds_no_video_and_no_decision() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        code, report, private, _text = execute(root)
        text = json.dumps({key: value for key, value in report.items() if key != "meaning"})
        private_record = json.loads((private / wd.PRIVATE_NAME).read_text(encoding="utf-8"))

        def keys(value: Any) -> set[str]:
            if isinstance(value, dict):
                return set(value) | {k for v in value.values() for k in keys(v)}
            if isinstance(value, list):
                return {k for v in value for k in keys(v)}
            return set()

        names = keys(report)
        words = ("improv", "adopt", "pass", "fail", "select", "accept", "threshold")
        return {"exit": code == 0, "no_index": "h5_index" not in names and "per_video" not in names,
                "no_path": str(root) not in text and "/" not in text.replace("c2_minus_c1", ""),
                "no_decision_field": not [n for n in names if any(w in n for w in words)],
                "private_has_the_rows": private_record["per_video"]["validation/C0/42/5"][0]["h5_index"] == 0,
                "states_it_is_no_condition": "not an adoption condition" in report["meaning"]}
    return in_world(run)


@case
def the_schema_refuses_an_extra_field() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        _code, report, _private, _text = execute(root)
        with_row = json.loads(json.dumps(report))
        with_row["run_rows"][0]["row"]["h5_index"] = 3
        with_path = json.loads(json.dumps(report))
        with_path["path"] = "/mnt/data/x.h5"
        return {"as_written": wd.SHARED_SCHEMA(report), "row": not wd.SHARED_SCHEMA(with_row), "top": not wd.SHARED_SCHEMA(with_path)}
    return in_world(run)


@case
def an_existing_output_is_not_overwritten() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        first, _report, _private, _text = execute(root)
        second, _report, _private, text = execute(root)
        return {"first": first == 0, "second": second == 2 and "output_exists" in text}
    return in_world(run)


# ---- input provenance: only what the comparison verified (report 195.3, plan A) -------------------------------------


def _c0(root: Path) -> Path:
    return root / "runs" / wd.run_directory_name("C0", 42)


@case
def the_record_is_taken_only_under_its_fixed_hash() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        expected = sealed(root)
        other, _r, _p, other_text = execute(root, expected=hashlib.sha256(b"another record").hexdigest())
        invalid, _r, _p, invalid_text = execute(root, expected="not-a-hash")
        record = json.loads((root / RECORD_NAME).read_text(encoding="utf-8"))
        record["meaning"] = "edited after the comparison printed its hash"
        write_record(root, record)
        edited, _r, _p, edited_text = execute(root, expected=expected)   # the hash fixed before, not the edited file's
        (root / RECORD_NAME).unlink()
        absent, _r, _p, absent_text = execute(root, expected=expected)
        return {"other_hash": other == 2 and "verified_record_hash_mismatch" in other_text,
                "invalid_argument": invalid == 2 and "verified_hash_argument_invalid" in invalid_text,
                "edited_record": edited == 2 and "verified_record_hash_mismatch" in edited_text,
                "absent_record": absent == 2 and "verified_record_missing" in absent_text,
                "nothing_written": not (root / "out").exists()}
    return in_world(run)


@case
def the_record_must_name_the_27_runs_once() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        def refused(change: Callable[[dict[str, Any]], None]) -> bool:
            record = verified_record(root / "runs")
            change(record)
            code, _r, _p, text = execute(root, expected=write_record(root, record))
            return code == 2 and "verified_record_malformed" in text

        name = wd.run_directory_name("C0", 42)
        good = json.dumps(verified_record(root / "runs"), indent=2)
        entry = json.dumps(json.loads(good)["runs"][name])
        duplicated = good.replace(f'"{name}": ', f'"{name}": {entry}, "{name}": ', 1)
        (root / RECORD_NAME).write_text(duplicated, encoding="utf-8")
        duplicate, _r, _p, duplicate_text = execute(root, expected=hashlib.sha256(duplicated.encode()).hexdigest())
        return {"duplicated_run": duplicate == 2 and "verified_record_malformed" in duplicate_text,
                "run_left_out": refused(lambda r: r["runs"].pop(name)),
                "extra_run": refused(lambda r: r["runs"].__setitem__("s519_C9_seed1", r["runs"][name])),
                "extra_field": refused(lambda r: r["runs"][name].__setitem__("note", "x")),
                "other_schema": refused(lambda r: r.__setitem__("schema", "stage5_s5_19_verified_runs_v0")),
                "other_split": refused(lambda r: r["runs"][name]["identity"].__setitem__("split_manifest_sha256", "a" * 64)),
                "epoch_not_completed": refused(lambda r: r["runs"][name].__setitem__("completed_epochs", list(range(1, 11)))),
                "missing_with_values": refused(lambda r: r["runs"][name].__setitem__("status", "missing"))}
    return in_world(run)


@case
def another_run_or_contract_than_the_verified_one_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        sealed(root)
        results = {}
        for key, value in (("training_contract_sha256", "b" * 64), ("active_sha256", "c" * 64),
                           ("split_manifest_sha256", "d" * 64)):
            path = _c0(root) / "run.json"
            original = path.read_text(encoding="utf-8")
            data = json.loads(original)
            data[key] = value
            path.write_text(json.dumps(data), encoding="utf-8")
            code, _r, _p, text = execute(root)
            path.write_text(original, encoding="utf-8")
            results[key] = code == 2 and "run_identity_mismatch" in text
        control, _r, _p, _text = execute(root)
        return {**results, "control_after_restoring": control == 0}
    return in_world(run)


@case
def a_manifest_or_metrics_changed_after_verification_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        def after_sealing(change: Callable[[Path], None], code_expected: str) -> bool:
            with tempfile.TemporaryDirectory() as other:
                again = Path(other)
                world(again / "runs")
                sealed(again)
                change(again)
                code, _r, _p, text = execute(again)
                return code == 2 and code_expected in text

        def consistent_metrics(r: Path) -> None:   # metrics and manifest changed together: still not what was verified
            _mutate_metrics(r, lambda m: m["validation"]["window_disagreement"]["all"]["all"].__setitem__("spread_mean", .5))

        def manifest_only(r: Path) -> None:
            path = _c0(r) / "manifests" / "epoch_0010_complete.json"
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")

        def metrics_only(r: Path) -> None:
            path = _c0(r) / "epochs" / "epoch_0020" / "metrics.json"
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")

        return {"metrics_with_its_manifest": after_sealing(consistent_metrics, "manifest_changed"),
                "manifest": after_sealing(manifest_only, "manifest_changed"),
                "metrics": after_sealing(metrics_only, "metrics_hash_mismatch"),
                "control": execute(root)[0] == 0}
    return in_world(run)


@case
def a_run_or_epoch_outside_the_record_stops() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        def stopped(build: Callable[[Path], None], before: Callable[[Path], None], code_expected: str, **options: Any) -> bool:
            with tempfile.TemporaryDirectory() as other:
                again = Path(other)
                world(again / "runs", **options)
                before(again)
                sealed(again)
                build(again)
                code, _r, _p, text = execute(again)
                return code == 2 and code_expected in text

        nothing = lambda _r: None  # noqa: E731
        return {
            "run_added_after": stopped(lambda r: write_run(r / "runs", "C1-1", 100, 0.0), nothing,
                                       "run_not_in_verified_record", leave_out=("C1-1", 100)),
            "epoch_added_after": stopped(lambda r: _add_epoch(r, 20), nothing,
                                         "epoch_not_in_verified_record", epochs=(5, 10), complete=False),
            "verified_run_removed": stopped(lambda r: _remove_tree(_c0(r)), nothing, "verified_run_absent"),
            "completed_after": stopped(_complete, nothing, "run_state_changed", complete=False),
        }
    return in_world(run)


@case
def what_the_record_has_as_absent_is_shown_and_not_filled() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        code, report, _private, _text = execute(root)
        missing = report["missing"]
        row = next(r for r in report["by_condition"]["validation"]
                   if (r["preset"], r["epoch"], r["stratum"], r["group"]) == ("C0", 20, "all", "all"))
        return {"exit": code == 4, "partial_is_not_complete": report["collection_complete"] is False
                and report["complete_runs"] == 26,
                "run_not_complete": {"preset": "C0", "seed": 42, "epoch": None, "split": None,
                                     "reason": "run_not_complete"} in missing,
                "epoch_absent": {"preset": "C0", "seed": 42, "epoch": 20, "split": None, "reason": "epoch_not_complete"} in missing,
                "value_null": row["metrics"]["spread_mean"]["values"][0] is None and row["metrics"]["spread_mean"]["mean"] is None,
                "epoch_10_read": any(r["epoch"] == 10 and (r["preset"], r["seed"]) == ("C0", 42) for r in report["run_rows"])}
    return in_world(run, epochs=(5, 10), complete=False)


@case
def the_shared_side_has_one_hash_and_the_private_side_the_provenance() -> dict[str, bool]:
    def run(root: Path) -> dict[str, bool]:
        expected = sealed(root)
        code, report, private, _text = execute(root, expected=expected)
        record = json.loads((private / wd.PRIVATE_NAME).read_text(encoding="utf-8"))
        text = json.dumps(report)
        manifest = hashlib.sha256((_c0(root) / "manifests" / "epoch_0005_complete.json").read_bytes()).hexdigest()
        return {"exit": code == 0, "input_hash_shared": report["verified_runs_sha256"] == expected,
                "no_epoch_provenance_shared": manifest not in text and "manifest_sha256" not in text
                and "s519_C0_seed42" not in text,
                "private_provenance": record["provenance"]["verified_runs_sha256"] == expected
                and record["provenance"]["runs"]["s519_C0_seed42"]["5"]["manifest_sha256"] == manifest
                and len(record["provenance"]["runs"]) == 27}
    return in_world(run)


def _add_epoch(root: Path, epoch: int) -> None:
    """A fixed epoch completed after the verification, written as write_run writes one."""
    with tempfile.TemporaryDirectory() as other:
        source = write_run(Path(other), "C0", 42, 0.0, epochs=(epoch,), complete=False)
        target = _c0(root)
        relative = f"epochs/epoch_{epoch:04d}"
        (target / relative).mkdir(parents=True)
        (target / relative / "metrics.json").write_bytes((source / relative / "metrics.json").read_bytes())
        name = f"manifests/epoch_{epoch:04d}_complete.json"
        (target / name).write_bytes((source / name).read_bytes())


def _complete(root: Path) -> None:
    run = _c0(root)
    aux = run / "aux_best.json"
    aux.write_text("{}\n", encoding="utf-8")
    (run / "ledger.jsonl").write_text(json.dumps({"event": "run_complete",
                                                  "aux_best_sha256": hashlib.sha256(aux.read_bytes()).hexdigest()}) + "\n",
                                      encoding="utf-8")


def _remove_tree(path: Path) -> None:
    import shutil

    shutil.rmtree(path)


def main() -> int:
    failed = 0
    for name, function in CASES.items():
        try:
            verdicts = function()
            problems = sorted(key for key, value in verdicts.items() if value is not True)
        except BaseException:  # noqa: BLE001 - a broken case is a failed case
            problems = ["exception"]
            traceback.print_exc()
        failed += bool(problems)
        print(json.dumps({"case": name, "status": "fail" if problems else "pass", "failed": problems}))
    import s5_19_draft_sources

    sources = s5_19_draft_sources.loaded_sources()   # report 185.5 (1): what this result ran on
    print(json.dumps({"summary": "check_dummy_s5_19_window_disagreement", "cases": len(CASES), "failed": failed,
                      "source_count": len(sources), "source_sha256": sources}, sort_keys=True))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
