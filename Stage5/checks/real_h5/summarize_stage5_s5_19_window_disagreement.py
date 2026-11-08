"""S5-19 S19-11: the required window-disagreement report (Policy 6.5, report 170 K4). DRAFT: not reviewed, never run on real results.

A report, not a condition: nothing here reads a threshold or says improved / adopted / failed, and the comparison CLI does not
read this. A smaller disagreement is not an improvement, and a consistent wrong prediction is not one either (Policy 6.5).

Input: the fixed epochs 5 / 10 / 20 of the 27 runs, from `metrics.json` (written at validation, because the disagreement cannot
be recovered from the mean probability). Report 195.3 (plan A): only what the comparison CLI verified is read. Its private record
(s5_19_verified_runs_DO_NOT_SHARE.json) is a required input, with the SHA-256 the comparison printed given as an argument -- fixed
beforehand, never computed here from the record itself. Per run the identity in run.json and the completeness must be those of the
record; per fixed epoch the manifest and the metrics file must have the recorded hashes. A run or an epoch that is there but not in
the record stops; a run or an epoch the record has as absent is shown as missing, never filled. The manifest chain is verify_run's
job, done by the comparison CLI; this script stays stdlib-only and does not repeat it.

The denominator is what stage5.s519.evaluation counted: points predicted by >= 2 windows. A single-window point is not in it and
is not added here with 0. An undefined value stays null with its reason; a row or a video with no such point is counted as such
and never averaged in as 0. Per run, epoch, split, stratum (all, M = 1, M >= 2) and group (all, GT positive, GT negative):

    points            the denominator, over the videos of the row
    spread_mean / spread_median / mixed_rate
                      pooled over those points: bone probability max - min per point, and the share of points with both a
                      positive and a negative window prediction (as written by the evaluation)
    video_*           per-video mean and median of: spread mean, spread median, mixed rate, target points
                      (over the videos that have a target point only)
    videos, videos_with_target, videos_without_target

"all" holds every point with >= 2 votes, ignore points included; GT positive and GT negative hold supervised points only, so the
two do not add up to "all" (evaluation.DISAGREEMENT_GROUPS). M = 1 has no such point by definition. Then, per condition: the three
seed values with mean, sample SD and range; and the four same-position pairs C1-k / C2-k with same-seed differences, presented
whatever the adoption result is. validation and train_sanity are separate tables, never merged (Policy 6.2).

Output: one shared JSON (aggregates only, every field enumerated, no video row, identity, h5 index or path; sealed, never over an
existing directory) and optionally a private JSON with the per-video rows. Fixed codes only on the terminal.

    python checks/real_h5/summarize_stage5_s5_19_window_disagreement.py --run_root <root of the 27 runs> \
        --verified_runs <comparison --private_out_dir>/s5_19_verified_runs_DO_NOT_SHARE.json \
        --verified_runs_sha256 <the value the comparison printed> \
        --shared_dir ../.tmp/s5_19_verify/window_disagreement/<UTC> --private_dir <new directory in the private area>

    Exit 0 = every run complete and tabulated, 4 = tabulated but something is missing (shown, not filled in), 2 = stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_real_common as rc  # noqa: E402
from stage5.s519.comparison import FIXED_EPOCHS, PRESETS, SEEDS  # noqa: E402  (stdlib-only module)

SCHEMA = "s5_19_window_disagreement_v1"
VERIFIED_SCHEMA = "stage5_s5_19_verified_runs_v1"   # compare_stage5_s5_19_runs.VERIFIED_RUNS_SCHEMA
IDENTITY_KEYS = ("logical_run_id", "preset", "run_seed", "active_sha256", "training_contract_sha256", "split_manifest_sha256")
SHARED_NAME = "window_disagreement.json"
PRIVATE_NAME = "window_disagreement_per_video_DO_NOT_SHARE.json"
SHARED_BYTES = 8 * 1024 * 1024
SPLITS = ("validation", "train_sanity")
STRATA = ("all", "M1", "M2plus")
GROUPS = ("all", "gt_positive", "gt_negative")
POSITIONS = (1, 2, 3, 4)
UNDEFINED_NO_POINT = "no_point_with_two_or_more_votes"
UNDEFINED_EMPTY = "empty_stratum"
# Tolerance of the cross-check between the per-video rows and the split aggregate (same floats, other summation order).
RECONSTRUCTION_TOLERANCE = 1e-9
SPREAD_UPPER = 1.0 + 1e-6  # a difference of float32 probabilities
CONDITION_METRICS = ("spread_mean", "spread_median", "mixed_rate", "video_spread_mean_mean", "video_spread_mean_median",
                     "video_spread_median_mean", "video_spread_median_median", "video_mixed_rate_mean",
                     "video_mixed_rate_median")
PAIR_METRICS = ("spread_mean", "mixed_rate")
MEANING = ("Required report of Policy 6.5, not an adoption condition. Fewer disagreements are not an improvement; a consistent "
           "wrong prediction is not one either. Denominator: points predicted by two or more windows.")


class Stop(Exception):
    """A stop with a fixed code. The cause (which can name a run) is not printed."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# ---- reading one run -----------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_directory_name(preset: str, seed: int) -> str:
    """As stage5.s519.run_state.logical_run_id; that module imports torch, this script does not."""
    return f"s519_{preset}_seed{seed}"


def _read_json(path: Path, code: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Stop(code) from None


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise Stop("verified_record_malformed")   # a duplicated run or field is not resolved by taking one
        out[key] = value
    return out


def _check_verified_entry(name: str, preset: str, seed: int, entry: Any, split_sha256: str) -> None:
    keys = {"preset", "run_seed", "status", "identity", "run_complete", "completed_epochs", "fixed_epochs"}
    if not isinstance(entry, dict) or set(entry) != keys or entry["preset"] != preset or entry["run_seed"] != seed \
            or entry["status"] not in ("verified", "missing") or type(entry["run_complete"]) is not bool \
            or not isinstance(entry["completed_epochs"], list) or not isinstance(entry["fixed_epochs"], dict):
        raise Stop("verified_record_malformed")
    if entry["status"] == "missing":
        if entry["identity"] is not None or entry["run_complete"] or entry["completed_epochs"] or entry["fixed_epochs"]:
            raise Stop("verified_record_malformed")
        return
    identity, epochs = entry["identity"], entry["completed_epochs"]
    if not isinstance(identity, dict) or set(identity) != set(IDENTITY_KEYS) or identity["logical_run_id"] != name \
            or identity["preset"] != preset or identity["run_seed"] != seed or identity["split_manifest_sha256"] != split_sha256 \
            or not all(_is_sha256(identity[k]) for k in ("active_sha256", "training_contract_sha256")):
        raise Stop("verified_record_malformed")
    if any(type(e) is not int for e in epochs) or epochs != list(range(1, len(epochs) + 1)) or len(epochs) > max(FIXED_EPOCHS):
        raise Stop("verified_record_malformed")
    if set(entry["fixed_epochs"]) != {str(e) for e in FIXED_EPOCHS if e in epochs}:
        raise Stop("verified_record_malformed")
    for files in entry["fixed_epochs"].values():
        if not isinstance(files, dict) or set(files) != {"manifest_sha256", "metrics_sha256"} \
                or not all(_is_sha256(v) for v in files.values()):
            raise Stop("verified_record_malformed")


def load_verified_runs(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Report 195.3 (plan A): the comparison CLI's private record, accepted only under the hash fixed beforehand."""
    if not _is_sha256(expected_sha256):
        raise Stop("verified_hash_argument_invalid")
    try:
        data = path.read_bytes()
    except OSError:
        raise Stop("verified_record_missing") from None
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise Stop("verified_record_hash_mismatch")
    try:
        record = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeDecodeError, ValueError):
        raise Stop("verified_record_malformed") from None
    if not isinstance(record, dict) or set(record) != {"schema", "split_manifest_sha256", "fixed_epochs", "runs", "meaning"} \
            or record["schema"] != VERIFIED_SCHEMA or record["fixed_epochs"] != list(FIXED_EPOCHS) \
            or not _is_sha256(record["split_manifest_sha256"]) or not isinstance(record["runs"], dict):
        raise Stop("verified_record_malformed")
    expected = {run_directory_name(p, s): (p, s) for p in PRESETS for s in SEEDS}
    if set(record["runs"]) != set(expected):
        raise Stop("verified_record_malformed")   # 27 runs, each once: none left out, none extra
    for name, (preset, seed) in expected.items():
        _check_verified_entry(name, preset, seed, record["runs"][name], record["split_manifest_sha256"])
    return record


def check_run_root(run_root: Path) -> None:
    """Only the 27 logical runs may be there, as in the comparison CLI: an unknown one is not skipped quietly."""
    expected = {run_directory_name(p, s) for p in PRESETS for s in SEEDS}
    if not run_root.is_dir():
        raise Stop("run_root_missing")
    if any(p.is_dir() and p.name not in expected for p in run_root.iterdir()):
        raise Stop("unknown_run_directory")


def run_is_complete(run: Path) -> bool:
    """As run_state.run_is_complete: aux_best.json exists and a run_complete event names its current SHA-256."""
    aux = run / "aux_best.json"
    ledger = run / "ledger.jsonl"
    if not aux.is_file() or not ledger.is_file():
        return False
    digest = _sha256(aux)
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry.get("event") == "run_complete" and entry.get("aux_best_sha256") == digest:
                return True
    return False


def load_metrics(run: Path, epoch: int, verified: Mapping[str, str] | None) -> Mapping[str, Any] | None:
    """The epoch's metrics when the verified record has the epoch: its manifest and the metrics file it lists must have
    the recorded hashes. None when the record has no such epoch and the epoch is not there either."""
    manifest_path = run / "manifests" / f"epoch_{epoch:04d}_complete.json"
    if verified is None:
        if manifest_path.exists():
            raise Stop("epoch_not_in_verified_record")
        return None
    if not manifest_path.is_file() or _sha256(manifest_path) != verified["manifest_sha256"]:
        raise Stop("manifest_changed")
    manifest = _read_json(manifest_path, "manifest_unreadable")
    relative = f"epochs/epoch_{epoch:04d}/metrics.json"
    try:
        listed = manifest["files"]["permanent"][relative]
    except (KeyError, TypeError):
        raise Stop("metrics_not_in_manifest") from None
    path = run / relative
    if listed != verified["metrics_sha256"] or not path.is_file() or _sha256(path) != listed:
        raise Stop("metrics_hash_mismatch")
    metrics = _read_json(path, "metrics_unreadable")
    if not isinstance(metrics, dict) or metrics.get("epoch") != epoch:
        raise Stop("metrics_epoch_mismatch")
    return metrics


# ---- one video's breakdown, one table row ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_breakdown(entry: Any) -> None:
    """One video and group as evaluation.video_disagreement writes it. Zero points means no value: a 0 there would be a fill."""
    if not isinstance(entry, dict) or type(entry.get("points")) is not int or entry["points"] < 0:
        raise Stop("breakdown_malformed")
    values = (entry.get("spread_mean"), entry.get("spread_median"), entry.get("mixed_rate"))
    if entry["points"] == 0:
        if any(value is not None for value in values):
            raise Stop("zero_filled_value")
        return
    if not all(_is_number(value) for value in values):
        raise Stop("breakdown_malformed")
    if not (0.0 <= values[0] <= SPREAD_UPPER and 0.0 <= values[1] <= SPREAD_UPPER and 0.0 <= values[2] <= 1.0):
        raise Stop("value_out_of_range")


def _check_video(video: Any) -> None:
    if not isinstance(video, dict) or type(video.get("h5_index")) is not int or type(video.get("num_windows")) is not int \
            or not isinstance(video.get("window_disagreement"), dict):
        raise Stop("per_video_malformed")
    if video["num_windows"] < 1 or video.get("stratum") != ("M1" if video["num_windows"] == 1 else "M2plus"):
        raise Stop("stratum_mismatch")
    breakdown = video["window_disagreement"]
    if set(breakdown) != set(GROUPS):
        raise Stop("per_video_malformed")
    for group in GROUPS:
        _check_breakdown(breakdown[group])
    if breakdown["gt_positive"]["points"] + breakdown["gt_negative"]["points"] > breakdown["all"]["points"]:
        raise Stop("group_points_exceed_all")
    if video["num_windows"] == 1 and breakdown["all"]["points"] != 0:
        raise Stop("single_window_point_counted")


def _mean_median(values: Sequence[float]) -> tuple[float | None, float | None]:
    return (statistics.fmean(values), statistics.median(values)) if values else (None, None)


def table_row(members: Sequence[Mapping[str, Any]], group: str, aggregate: Any) -> dict[str, Any]:
    """One stratum and group of one run, epoch and split. The pooled values are the evaluation's (the pooled median cannot be
    rebuilt from per-video rows); the rest is rebuilt from the per-video rows and must agree with the aggregate."""
    with_target = [v["window_disagreement"][group] for v in members if v["window_disagreement"][group]["points"] > 0]
    points = sum(entry["points"] for entry in with_target)
    if not isinstance(aggregate, dict) or aggregate.get("points") != points or aggregate.get("videos") != len(with_target):
        raise Stop("aggregate_differs_from_per_video")
    means = [entry["spread_mean"] for entry in with_target]
    medians = [entry["spread_median"] for entry in with_target]
    rates = [entry["mixed_rate"] for entry in with_target]
    counts = [float(entry["points"]) for entry in with_target]
    pooled = {key: aggregate.get(key) for key in ("spread_mean", "spread_median", "mixed_rate")}
    if points == 0:
        if any(value is not None for value in pooled.values()):
            raise Stop("zero_filled_value")
    else:
        if not all(_is_number(value) for value in pooled.values()):
            raise Stop("aggregate_malformed")
        weighted_mean = math.fsum(m * n for m, n in zip(means, counts)) / points
        weighted_rate = math.fsum(r * n for r, n in zip(rates, counts)) / points
        mean_of_means, median_of_means = _mean_median(means)
        if not (math.isclose(weighted_mean, pooled["spread_mean"], abs_tol=RECONSTRUCTION_TOLERANCE)
                and math.isclose(weighted_rate, pooled["mixed_rate"], abs_tol=RECONSTRUCTION_TOLERANCE)
                and math.isclose(mean_of_means, aggregate.get("video_spread_mean_mean", math.nan), abs_tol=RECONSTRUCTION_TOLERANCE)
                and math.isclose(median_of_means, aggregate.get("video_spread_mean_median", math.nan),
                                 abs_tol=RECONSTRUCTION_TOLERANCE)):
            raise Stop("aggregate_differs_from_per_video")
    row: dict[str, Any] = {
        "videos": len(members), "videos_with_target": len(with_target),
        "videos_without_target": len(members) - len(with_target), "points": points, **pooled,
        "undefined_reason": None if points else (UNDEFINED_EMPTY if not members else UNDEFINED_NO_POINT)}
    for name, values in (("video_spread_mean", means), ("video_spread_median", medians), ("video_mixed_rate", rates),
                         ("video_points", counts)):
        row[f"{name}_mean"], row[f"{name}_median"] = _mean_median(values)
    return row


def split_table(split: Any) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """(stratum -> group -> row, the per-video rows for the private record)."""
    if not isinstance(split, dict) or not isinstance(split.get("per_video"), list) \
            or not isinstance(split.get("window_disagreement"), dict):
        raise Stop("split_malformed")
    videos = split["per_video"]
    for video in videos:
        _check_video(video)
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for stratum in STRATA:
        members = [v for v in videos if stratum == "all" or v["stratum"] == stratum]
        aggregates = split["window_disagreement"].get(stratum)
        if not isinstance(aggregates, dict) or aggregates.get("videos") != len(members):
            raise Stop("aggregate_differs_from_per_video")
        table[stratum] = {group: table_row(members, group, aggregates.get(group)) for group in GROUPS}
    private = [{"h5_index": v["h5_index"], "num_windows": v["num_windows"], "stratum": v["stratum"],
                "window_disagreement": v["window_disagreement"]} for v in videos]
    return table, private


# ---- across seeds, same-position pairs ------------------------------------------------------------------------------


def seed_summary(values: Sequence[float | None]) -> dict[str, Any]:
    """Every seed value; the mean, sample SD and range only when all three are defined (a missing seed is not left out)."""
    defined = [v for v in values if v is not None]
    if len(defined) != len(SEEDS):
        return {"values": list(values), "n_defined": len(defined), "mean": None, "sd": None, "min": None, "max": None}
    return {"values": list(values), "n_defined": len(defined), "mean": statistics.fmean(defined),
            "sd": statistics.stdev(defined), "min": min(defined), "max": max(defined)}


def _lookup(runs: Mapping[Any, Any], split: str, preset: str, seed: int, epoch: int, stratum: str, group: str,
            key: str) -> float | None:
    row = runs.get((split, preset, seed, epoch))
    return None if row is None else row[stratum][group][key]


def condition_table(runs: Mapping[Any, Any], split: str) -> list[dict[str, Any]]:
    out = []
    for preset in PRESETS:
        for epoch in FIXED_EPOCHS:
            for stratum in STRATA:
                for group in GROUPS:
                    out.append({"preset": preset, "epoch": epoch, "stratum": stratum, "group": group,
                                "metrics": {key: seed_summary([_lookup(runs, split, preset, seed, epoch, stratum, group, key)
                                                               for seed in SEEDS]) for key in CONDITION_METRICS}})
    return out


def same_position_table(runs: Mapping[Any, Any], split: str) -> list[dict[str, Any]]:
    """The four pairs, always: C1-k and C2-k per seed and their same-seed differences C2-k minus C1-k. Descriptive."""
    out = []
    for position in POSITIONS:
        c1, c2 = f"C1-{position}", f"C2-{position}"
        for epoch in FIXED_EPOCHS:
            for stratum in STRATA:
                for group in GROUPS:
                    metrics = {}
                    for key in PAIR_METRICS:
                        first = [_lookup(runs, split, c1, seed, epoch, stratum, group, key) for seed in SEEDS]
                        second = [_lookup(runs, split, c2, seed, epoch, stratum, group, key) for seed in SEEDS]
                        diffs = [None if a is None or b is None else b - a for a, b in zip(first, second)]
                        metrics[key] = {"c1": first, "c2": second, "c2_minus_c1": seed_summary(diffs)}
                    out.append({"position": position, "epoch": epoch, "stratum": stratum, "group": group,
                                "metrics": metrics})
    return out


# ---- what may reach the shared side ---------------------------------------------------------------------------------

_VALUE = rc.maybe(rc.number(-1e15, 1e15))
_ROW_KEYS = ("spread_mean", "spread_median", "mixed_rate", "video_spread_mean_mean", "video_spread_mean_median",
             "video_spread_median_mean", "video_spread_median_median", "video_mixed_rate_mean", "video_mixed_rate_median",
             "video_points_mean", "video_points_median")
_COUNT = rc.integer(0, 10**12)
ROW_SCHEMA = rc.fields({"videos": _COUNT, "videos_with_target": _COUNT, "videos_without_target": _COUNT, "points": _COUNT,
                        "undefined_reason": rc.maybe(rc.member(UNDEFINED_NO_POINT, UNDEFINED_EMPTY)),
                        **{key: _VALUE for key in _ROW_KEYS}})
_SEED_SUMMARY = rc.fields({"values": rc.list_of(_VALUE, max_items=len(SEEDS)), "n_defined": rc.integer(0, len(SEEDS)),
                           "mean": _VALUE, "sd": _VALUE, "min": _VALUE, "max": _VALUE})
_SELECTORS = {"epoch": rc.member(*FIXED_EPOCHS), "stratum": rc.member(*STRATA), "group": rc.member(*GROUPS)}
RUN_ROW_SCHEMA = rc.fields({"split": rc.member(*SPLITS), "preset": rc.member(*PRESETS), "seed": rc.member(*SEEDS),
                            "run_complete": rc.boolean, **_SELECTORS, "row": ROW_SCHEMA})
CONDITION_SCHEMA = rc.fields({"preset": rc.member(*PRESETS), **_SELECTORS,
                              "metrics": rc.fields({key: _SEED_SUMMARY for key in CONDITION_METRICS})})
_PAIR_METRIC = rc.fields({"c1": rc.list_of(_VALUE, max_items=len(SEEDS)), "c2": rc.list_of(_VALUE, max_items=len(SEEDS)),
                          "c2_minus_c1": _SEED_SUMMARY})
PAIR_SCHEMA = rc.fields({"position": rc.member(*POSITIONS), **_SELECTORS,
                         "metrics": rc.fields({key: _PAIR_METRIC for key in PAIR_METRICS})})
MISSING_SCHEMA = rc.fields({"preset": rc.member(*PRESETS), "seed": rc.member(*SEEDS), "epoch": rc.maybe(rc.member(*FIXED_EPOCHS)),
                            "split": rc.maybe(rc.member(*SPLITS)),
                            "reason": rc.member("run_missing", "run_not_complete", "epoch_not_complete", "split_absent")})
_MAX_ROWS = len(SPLITS) * len(PRESETS) * len(SEEDS) * len(FIXED_EPOCHS) * len(STRATA) * len(GROUPS)
SHARED_SCHEMA = rc.fields({
    "schema": rc.member(SCHEMA), "run_id": rc.UTC_RUN_ID, "meaning": rc.member(MEANING),
    "collection_complete": rc.boolean, "expected_runs": rc.integer(27, 27), "complete_runs": rc.integer(0, 27),
    "missing": rc.list_of(MISSING_SCHEMA, max_items=_MAX_ROWS), "script_sha256": rc.sha256_value,
    "verified_runs_sha256": rc.sha256_value,
    "run_rows": rc.list_of(RUN_ROW_SCHEMA, max_items=_MAX_ROWS),
    "by_condition": rc.mapping_of(SPLITS, rc.list_of(CONDITION_SCHEMA, max_items=_MAX_ROWS)),
    "same_position": rc.mapping_of(SPLITS, rc.list_of(PAIR_SCHEMA, max_items=_MAX_ROWS))})


# ---- the whole report -----------------------------------------------------------------------------------------------


def collect(run_root: Path, verified: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the shared body without run id and script hash, the private per-video rows). Stops on inconsistent input.
    `verified` is load_verified_runs' record: nothing outside it is read."""
    check_run_root(run_root)
    runs: dict[Any, Any] = {}
    run_rows: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    private: dict[str, Any] = {}
    video_sets: dict[str, set[tuple[int, ...]]] = {split: set() for split in SPLITS}
    complete_runs = 0
    for preset in PRESETS:
        for seed in SEEDS:
            run = run_root / run_directory_name(preset, seed)
            entry = verified["runs"][run_directory_name(preset, seed)]
            if entry["status"] == "missing":
                if run.exists():
                    raise Stop("run_not_in_verified_record")
                missing.append({"preset": preset, "seed": seed, "epoch": None, "split": None, "reason": "run_missing"})
                continue
            if not (run / "run.json").is_file():
                raise Stop("verified_run_absent")
            info = _read_json(run / "run.json", "run_record_unreadable")
            if not isinstance(info, dict) or any(info.get(k) != entry["identity"][k] for k in IDENTITY_KEYS):
                raise Stop("run_identity_mismatch")   # another run, another split or another contract than the verified one
            complete = run_is_complete(run)
            if complete != entry["run_complete"]:
                raise Stop("run_state_changed")
            complete_runs += int(complete)
            if not complete:
                missing.append({"preset": preset, "seed": seed, "epoch": None, "split": None, "reason": "run_not_complete"})
            for epoch in FIXED_EPOCHS:
                metrics = load_metrics(run, epoch, entry["fixed_epochs"].get(str(epoch)))
                if metrics is None:
                    missing.append({"preset": preset, "seed": seed, "epoch": epoch, "split": None,
                                    "reason": "epoch_not_complete"})
                    continue
                for split in SPLITS:
                    if metrics.get(split) is None:
                        missing.append({"preset": preset, "seed": seed, "epoch": epoch, "split": split,
                                        "reason": "split_absent"})
                        continue
                    table, videos = split_table(metrics[split])
                    runs[(split, preset, seed, epoch)] = table
                    video_sets[split].add(tuple(sorted(v["h5_index"] for v in videos)))
                    private[f"{split}/{preset}/{seed}/{epoch}"] = videos
                    for stratum in STRATA:
                        for group in GROUPS:
                            run_rows.append({"split": split, "preset": preset, "seed": seed, "epoch": epoch,
                                             "stratum": stratum, "group": group, "run_complete": complete,
                                             "row": table[stratum][group]})
    if any(len(sets) > 1 for sets in video_sets.values()):
        raise Stop("video_set_differs_between_runs")
    body = {"schema": SCHEMA, "meaning": MEANING, "expected_runs": len(PRESETS) * len(SEEDS), "complete_runs": complete_runs,
            "collection_complete": not missing, "missing": missing, "run_rows": run_rows,
            "by_condition": {split: condition_table(runs, split) for split in SPLITS},
            "same_position": {split: same_position_table(runs, split) for split in SPLITS}}
    return body, private


def main(argv: Sequence[str] | None = None, *, stamp: Callable[[], str] = rc.utc_stamp) -> int:
    parser = argparse.ArgumentParser(description="S5-19 window disagreement report (not an adoption condition)")
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--verified_runs", required=True, help="the comparison CLI's private s5_19_verified_runs record")
    parser.add_argument("--verified_runs_sha256", required=True, help="its SHA-256 as the comparison CLI printed it")
    parser.add_argument("--shared_dir", required=True, help="a new directory; only enumerated aggregates are written")
    parser.add_argument("--private_dir", default=None, help="a new directory in the private area, for the per-video rows")
    args = parser.parse_args(argv)
    try:
        for target in (args.shared_dir, args.private_dir):
            if target is not None and Path(target).exists():
                raise Stop("output_exists")
        verified = load_verified_runs(Path(args.verified_runs), args.verified_runs_sha256)
        body, private = collect(Path(args.run_root), verified)
        body.update(run_id=stamp(), script_sha256=_sha256(Path(__file__).resolve()),
                    verified_runs_sha256=args.verified_runs_sha256)
        shared = rc.SharedWriter(Path(args.shared_dir), SHARED_BYTES)
        if args.private_dir is not None:
            # Before the shared file: a failure here leaves nothing that claims a finished report.
            directory = Path(args.private_dir)
            directory.mkdir(parents=True, exist_ok=False, mode=0o700)
            with (directory / PRIVATE_NAME).open("x", encoding="utf-8") as handle:
                # The provenance per run and epoch stays here, not on the shared side (report 195.3).
                json.dump({"schema": f"{SCHEMA}_private", "per_video": private,
                           "provenance": {"verified_runs_sha256": args.verified_runs_sha256,
                                          "runs": {name: entry["fixed_epochs"] for name, entry in verified["runs"].items()
                                                   if entry["status"] == "verified"}}},
                          handle, sort_keys=True, allow_nan=False)
        shared.write_json(SHARED_NAME, body, SHARED_SCHEMA)
        shared.seal()
    except Stop as error:
        print(f"STOP {error.code}", file=sys.stderr)
        return 2
    except rc.RealCheckError as error:
        print(f"STOP {error.code}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - the text can hold a path
        print(f"STOP unexpected_{type(error).__name__}", file=sys.stderr)
        return 2
    complete = body["collection_complete"]
    print(f"window_disagreement: complete_runs={body['complete_runs']}/{body['expected_runs']} "
          f"collection_complete={str(complete).lower()}")
    return 0 if complete else 4


if __name__ == "__main__":
    raise SystemExit(main())
