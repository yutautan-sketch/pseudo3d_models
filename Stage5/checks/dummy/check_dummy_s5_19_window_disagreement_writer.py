"""S5-19 S19-11 window-disagreement report: does the summary read what the real writer writes? DRAFT: not reviewed, never run.

check_dummy_s5_19_window_disagreement.py builds its metrics by hand and stays stdlib-only, so it cannot show that its format is
the format of stage5.s519.evaluation. This one calls the real split_metrics on the same hand table, passes the result through JSON
as the trainer does, and gives it to the summary. Synthetic predictions only: no H5, no model, no GPU, no real run. Needs the Stage5
interpreter (evaluation imports torch). Not part of the 43 IDs or of A-CMP.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_window_disagreement_writer.py; echo "exit=$?"

Report 195.3 (plan A): one case writes the verified-runs record with the comparison CLI's own verified_runs_record and writer
(compare_stage5_s5_19_runs; the load_run results are built from the hand world, load_run itself is A-CMP's) and gives it to the
summary, so that the record format the summary accepts is the one the comparison writes.

Prints one JSON line per case and a summary line; exit 0 only when every case passed. Expected values: the docstring of
check_dummy_s5_19_window_disagreement.py. Probabilities pass through float32 here, so they are compared to 1e-6.
"""

from __future__ import annotations

import hashlib
import json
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

import numpy as np  # noqa: E402

import check_dummy_s5_19_window_disagreement as hand  # noqa: E402
import summarize_stage5_s5_19_window_disagreement as wd  # noqa: E402
from stage5.s519.evaluation import SplitPrediction, VideoPrediction, split_metrics  # noqa: E402

CASES: dict[str, Callable[[], dict[str, bool]]] = {}


def case(function: Callable[[], dict[str, bool]]) -> Callable[[], dict[str, bool]]:
    CASES[function.__name__] = function
    return function


def close(a: Any, b: float) -> bool:
    return a is not None and abs(a - b) < 1e-6


def prediction(h5_index: int) -> VideoPrediction:
    windows, points = hand.VIDEOS[h5_index]
    minimum = np.array([p[1] for p in points], dtype=np.float32)
    maximum = np.array([p[2] for p in points], dtype=np.float32)
    both = np.array([p[3] for p in points], dtype=bool)
    labels = np.array([p[4] for p in points], dtype=np.int64)
    probability = (minimum + maximum) / 2
    return VideoPrediction(h5_index=h5_index, num_windows=windows, prob_femur=probability,
                           pred_label=(probability > 0.5).astype(np.uint8),
                           vote_count=np.array([p[0] for p in points], dtype=np.int32), labels=labels,
                           supervised=labels != -1, window_min=minimum, window_max=maximum,
                           window_pos=both | (maximum > 0.5), window_neg=both | (maximum <= 0.5))


def written_metrics() -> dict[str, Any]:
    """What metrics.json holds for this split: _write_json_new refuses NaN, so the round trip does as well."""
    split = SplitPrediction(videos=[prediction(i) for i in sorted(hand.VIDEOS)], windows=6)
    return json.loads(json.dumps(split_metrics(split), allow_nan=False))


@case
def the_summary_accepts_the_real_writer_with_the_hand_values() -> dict[str, bool]:
    table, private = wd.split_table(written_metrics())
    row = table["all"]["all"]
    return {"points": row["points"] == 5, "mean": close(row["spread_mean"], .26), "median": close(row["spread_median"], .2),
            "mixed": close(row["mixed_rate"], .6), "video_mean": close(row["video_spread_mean_mean"], .2375),
            "videos": row["videos"] == 3 and row["videos_with_target"] == 2 and row["videos_without_target"] == 1,
            "rows_stay_private": {v["h5_index"] for v in private} == {0, 1, 2}}


@case
def the_groups_and_strata_agree_with_the_hand_values() -> dict[str, bool]:
    table, _private = wd.split_table(written_metrics())
    positive, negative = table["all"]["gt_positive"], table["all"]["gt_negative"]
    single, several = table["M1"]["all"], table["M2plus"]["all"]
    return {"positive": positive["points"] == 2 and close(positive["spread_mean"], .25),
            "negative": negative["points"] == 2 and close(negative["spread_mean"], .1),
            "m1_undefined_not_zero": single["videos"] == 1 and single["points"] == 0 and single["spread_mean"] is None
            and single["undefined_reason"] == wd.UNDEFINED_NO_POINT,
            "m2plus": several["points"] == 5 and several["videos"] == 2,
            "row_fits_the_shared_schema": wd.ROW_SCHEMA(table["all"]["all"]) and wd.ROW_SCHEMA(single)}


@case
def the_hand_format_is_the_format_of_the_writer() -> dict[str, bool]:
    """The keys the stdlib check builds by hand, against the real output, defined and undefined entries alike."""
    written = written_metrics()
    synthetic = hand.split_metrics(sorted(hand.VIDEOS), 0.0)
    video, video_hand = written["per_video"][0], synthetic["per_video"][0]
    aggregate, aggregate_hand = written["window_disagreement"]["all"]["all"], synthetic["window_disagreement"]["all"]["all"]
    empty = written["per_video"][2]["window_disagreement"]["all"]
    return {"defined_entry": set(video["window_disagreement"]["all"]) == set(video_hand["window_disagreement"]["all"]),
            "undefined_entry": set(empty) == set(synthetic["per_video"][2]["window_disagreement"]["all"]),
            "undefined_reason": empty["undefined_reason"] == wd.UNDEFINED_NO_POINT,
            "aggregate": set(aggregate) == set(aggregate_hand),
            "stratum_keys": set(written["window_disagreement"]["M1"]) == set(synthetic["window_disagreement"]["M1"]),
            "video_fields_read": {"h5_index", "num_windows", "stratum", "window_disagreement"} <= set(video)}


@case
def the_summary_reads_the_record_the_comparison_writes() -> dict[str, bool]:
    import compare_stage5_s5_19_runs as cli
    import evaluate_stage5_geometry as geo

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        hand.world(root / "runs", leave_out=("C1-1", 100))
        results: dict[str, Any] = {}
        for preset in wd.PRESETS:
            for seed in wd.SEEDS:
                run = root / "runs" / wd.run_directory_name(preset, seed)
                if not (run / "run.json").is_file():   # what load_run returns for an absent run
                    results.setdefault(preset, {})[seed] = {"complete": False, "notes": ["run directory missing"]}
                    continue
                fixed = {}
                for epoch in wd.FIXED_EPOCHS:
                    manifest = run / "manifests" / f"epoch_{epoch:04d}_complete.json"
                    listed = json.loads(manifest.read_text(encoding="utf-8"))["files"]["permanent"]
                    fixed[epoch] = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                    "metrics_sha256": listed[f"epochs/epoch_{epoch:04d}/metrics.json"]}
                results.setdefault(preset, {})[seed] = {
                    "identity": json.loads((run / "run.json").read_text(encoding="utf-8")), "complete": wd.run_is_complete(run),
                    "completed_epochs": list(range(1, 21)), "fixed_epoch_files": fixed}
        record = cli.verified_runs_record(results, hand.SPLIT_SHA256)
        path = geo.write_private_json(root / "comparison_private", cli.VERIFIED_RUNS_NAME, record)
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded = wd.load_verified_runs(path, expected)
        (root / hand.RECORD_NAME).write_bytes(path.read_bytes())
        code, report, _private, _text = hand.execute(root, expected=expected)
        return {"schema_is_the_summary_s": cli.VERIFIED_RUNS_SCHEMA == wd.VERIFIED_SCHEMA,
                "accepted": loaded["runs"]["s519_C0_seed42"]["status"] == "verified",
                "absent_run_recorded_as_missing": loaded["runs"]["s519_C1-1_seed100"]["status"] == "missing",
                "private_mode": (path.stat().st_mode & 0o777) == 0o600,
                "summary_runs": code == 4 and report is not None and report["complete_runs"] == 26
                and report["verified_runs_sha256"] == expected}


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
    print(json.dumps({"summary": "check_dummy_s5_19_window_disagreement_writer", "cases": len(CASES), "failed": failed,
                      "source_count": len(sources), "source_sha256": sources}, sort_keys=True))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
