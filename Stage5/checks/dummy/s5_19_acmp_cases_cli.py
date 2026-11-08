"""S5-19 S19-4e-5: A-CMP-12, the comparison CLI's input provenance and its output (plan 5).

Two paths, recorded per case in values["path"], and neither stands for the other:
  real_files     one synthetic C0 run made by the training CLI (FX-STUB, 20 epochs) and geometry records made by the real
                 diagnose-s519, read through the real load_run; the other 26 runs are absent.
  fixture_table  all 27 conditions from the hand-calculable table, with load_run replaced by that table. It checks the aggregation
                 and the outputs; it does not show that 27 real directories can be read.
Nothing reads real data. No GPU."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

import s5_19_acmp_fixtures as tb
import s5_19_v1_fixtures as fx
from s5_19_v1_support import Registry, close, stop_code, verdict

REGISTRY = Registry()
case = REGISTRY.case
PRESET, SEED = "C0", 42
FIXED = (5, 10, 20)


def _build() -> dict[str, Any]:
    import evaluate_stage5_geometry as geo
    from checks.dummy import check_dummy_geometry_cli_guard as base
    from stage5.s519.evaluation import SplitPrediction, VideoPrediction
    from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory
    from stage5.utils.file_list_mode import list_identity_sha256
    from stage5.utils.split_identity import file_sha256

    root = fx.work_dir("acmp12")
    (root / "world").mkdir()
    world = base.World(root / "world")
    manifest_sha = file_sha256(world.pins.parent / "manifest.json")

    class WorldRun(fx.SyntheticRun):
        """The training CLI under the world's manifest hash, so that the comparison's identity check can pass for real."""

        def inputs(self, _args=None) -> dict[str, Any]:
            return {**super().inputs(), "split_manifest_sha256": manifest_sha}

    runs = root / "runs"
    WorldRun(root / "cli").main(PRESET, SEED, "new", 20, runs)
    run = fx.run_dir(runs, PRESET, SEED)

    labels = world.arrays["point_label"].astype(np.int64)
    supervised = world.arrays["valid_mask"].astype(bool) & (labels != -1)

    def prediction(seed: int, h5_index: int) -> Any:
        pred = base.prediction(world.arrays, seed=seed)
        p = pred["prob_femur"]
        return VideoPrediction(h5_index=h5_index, num_windows=1, prob_femur=p, pred_label=pred["pred_label"],
                               vote_count=pred["vote_count"], labels=labels, supervised=supervised, window_min=p,
                               window_max=p, window_pos=pred["pred_label"] == 1, window_neg=pred["pred_label"] == 0)

    val_paths = [world.teacher[i] for i in base.VAL_IDS]
    sanity_paths = [world.teacher[i] for i in base.SANITY_IDS]
    geometry = root / "geometry"
    for epoch in FIXED:
        label = f"{PRESET}_s{SEED:03d}_e{epoch:02d}"
        checkpoint = run.epoch_dir(epoch) / "checkpoint.pt"
        sha = file_sha256(checkpoint)
        identity = RunIdentity(f"s519_{PRESET}_seed{SEED}", "a001", PRESET, SEED, "0" * 64, "0" * 64, "synthetic", manifest_sha,
                               list_identity_sha256([world.teacher[i] for i in base.TRAIN_IDS]), list_identity_sha256(val_paths))
        sanity = SplitPrediction(videos=[prediction(500 + k, k) for k in range(len(sanity_paths))])
        validation = SplitPrediction(videos=[prediction(600 + k, k) for k in range(len(val_paths))])
        evaluation = root / "evaluation" / label
        evaluation.parent.mkdir(exist_ok=True)
        write_evaluation_directory(
            evaluation, label=label, epoch=epoch, checkpoint_path=checkpoint, checkpoint_sha256=sha, run=identity,
            splits=[SplitInput("train_sanity", sanity, sanity_paths), SplitInput("validation", validation, val_paths)],
            sanity_list_sha256=file_sha256(world.sanity_list),
            window={"size_frames": 16, "stride_frames": 8, "include_tail": True},
            git={"head": "synthetic", "dirty": False}, generation="training_retained")
        code = geo.main(["diagnose-s519", *world.common(), "--intermediate_root", str(root / "world" / "inter"),
                         "--intermediate_suffix", base.INTER_SUFFIX, "--evaluation_dir", str(evaluation),
                         "--checkpoint_label", label, "--expected_epoch", str(epoch), "--expected_checkpoint_sha256", sha,
                         "--coordinate_mode", "pixel", "--private_out_dir", str(geometry),
                         "--shared_json", str(root / "evaluation" / f"{label}.json"), "--min_validation_evaluable", "1"])
        if code != 0:
            raise RuntimeError(f"diagnose-s519 exit {code} in the fixture")
    return {"root": root, "world": world, "base": base, "runs": runs, "geometry": geometry, "manifest_sha": manifest_sha,
            "counter": [0]}


def _setup() -> dict[str, Any]:
    fx.install_stub_backbone()
    return _build()


def _fresh(shared: dict[str, Any], name: str) -> Path:
    shared["counter"][0] += 1
    return shared["root"] / f"{name}_{shared['counter'][0]}"


def _argv(shared: dict[str, Any], runs: Path, geometry: Path, out: Path) -> list[str]:
    return [*shared["world"].common(), "--run_root", str(runs), "--geometry_private_dir", str(geometry),
            "--private_out_dir", str(out / "private"), "--shared_json", str(out / "shared.json")]


def _context(shared: dict[str, Any]) -> Any:
    import compare_stage5_s5_19_runs as cli
    import evaluate_stage5_geometry as geo

    args = cli.parse_args(_argv(shared, shared["runs"], shared["geometry"], shared["root"] / "unused"))
    return geo.load_context(args, coverage_path=None)


def _load(shared: dict[str, Any], runs: Path, geometry: Path | None = None) -> dict[str, Any]:
    import compare_stage5_s5_19_runs as cli

    return cli.load_run(_context(shared), runs, geometry or shared["geometry"], PRESET, SEED, shared["manifest_sha"])


def _copy_runs(shared: dict[str, Any]) -> tuple[Path, Any]:
    target = _fresh(shared, "runs")
    target.mkdir()
    name = f"s519_{PRESET}_seed{SEED}"
    fx.copy_run(shared["runs"] / name, target / name)
    return target, fx.run_dir(target, PRESET, SEED)


def _edit_json(path: Path, change: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _main(shared: dict[str, Any], runs: Path, *, geometry: Path | None = None) -> tuple[int, Path, str]:
    import compare_stage5_s5_19_runs as cli

    out = _fresh(shared, "out")
    stderr, stdout = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
        code = cli.main(_argv(shared, runs, geometry or shared["geometry"], out))
    return code, out, stderr.getvalue() + stdout.getvalue()


def _identity_mismatch(shared: dict[str, Any]) -> Any:
    import compare_stage5_s5_19_runs as cli

    def stops(key: str, value: Any) -> bool:
        runs, run = _copy_runs(shared)
        _edit_json(run.run_json, lambda data: data.__setitem__(key, value))
        try:
            _load(shared, runs)
        except cli.ComparisonStop:
            return True
        return False

    def run_root(extra: str | None, *, file_name: str | None = None) -> tuple[int, Path, str, Path]:
        runs, _run = _copy_runs(shared)
        if extra:
            (runs / extra).mkdir()
        if file_name:
            (runs / file_name).write_text("not a run", encoding="utf-8")
        code, out, text = _main(shared, runs)
        return code, out, text, runs

    unknown_code, unknown_out, unknown_text, _ = run_root("s519_C9_seed42")
    foreign_code, foreign_out, _, _ = run_root("backup_of_a_run")
    plain_code, _plain, _, _ = run_root(None, file_name="notes.txt")
    empty = _fresh(shared, "no_runs")
    empty.mkdir()
    missing_code, missing_out, _ = _main(shared, empty)
    summary = json.loads((missing_out / "shared.json").read_text(encoding="utf-8"))

    def table_with_identities() -> dict[str, Any]:
        """J-4: what load_run keeps. The contract depends on the seed, the structure on the preset."""
        results = tb.table()
        for preset, seeds in results.items():
            for seed, run in seeds.items():
                run["identity"] = {"training_contract_sha256": f"contract{seed}", "active_sha256": f"structure{preset}"}
                run["attempt_git"] = [{"head": "a" * 40, "dirty": False}]
                # What load_run now keeps for the verified-runs record too (report 195.3, plan A).
                run["completed_epochs"] = list(range(1, 21))
                run["fixed_epoch_files"] = {e: {"manifest_sha256": "0" * 64, "metrics_sha256": "0" * 64} for e in FIXED}
        return results

    def consistency(change: Any) -> tuple[int, Path]:
        results = table_with_identities()
        change(results)
        code, out, _text = _fixture_comparison(shared, results)
        return code, out

    def stopped(change: Any) -> bool:
        code, out = consistency(change)
        return code == 2 and not (out / "shared.json").exists()

    def other_revisions(results: dict[str, Any]) -> None:
        results["C1-1"][42]["attempt_git"] = [
            {"head": "b" * 40, "dirty": True},    # another revision, dirty
            {"head": None},                       # neither is known
            {"head": None, "dirty": True},        # dirty stated without a revision: still counted as dirty
            {"head": None, "dirty": False},       # git_state gives this when git failed: not a statement of clean
            {"head": "c" * 40}]                   # a revision without a dirty state

    consistent_code, consistent_out = consistency(lambda results: None)
    consistent = json.loads((consistent_out / "shared.json").read_text(encoding="utf-8"))["code_consistency"]
    revisions_exit, revisions_out = consistency(other_revisions)
    differing = json.loads((revisions_out / "shared.json").read_text(encoding="utf-8"))["code_consistency"]
    absent_exit, _absent = consistency(lambda results: results["C2-4"].__setitem__(42, tb.missing_run()))
    real_code, real_out, _real_text = _main(shared, shared["runs"])
    real = json.loads((real_out / "shared.json").read_text(encoding="utf-8"))["code_consistency"]
    return verdict({
        "consistent_runs_pass_and_contracts_may_differ_between_seeds": consistent_code == 0,
        "contract_differs_within_a_seed": stopped(lambda results: results["C2-1"][100]["identity"].__setitem__(
            "training_contract_sha256", "other")),
        "structure_differs_within_a_preset": stopped(lambda results: results["C1-3"][200]["identity"].__setitem__(
            "active_sha256", "other")),
        "a_missing_run_is_not_a_difference": absent_exit == 0,
        "same_code_counted": consistent["distinct_heads"] == 1 and consistent["attempts"] == 27
        and consistent["dirty_attempts"] == 0 and consistent["attempts_without_a_revision"] == 0
        and consistent["attempts_with_unknown_dirty"] == 0,
        "other_code_summarised_not_stopped": revisions_exit == 0 and differing["attempts"] == 31
        and differing["distinct_heads"] == 3 and differing["attempts_without_a_revision"] == 3,
        "dirty_counted_without_a_revision": differing["dirty_attempts"] == 2,
        "unknown_dirty_is_not_clean": differing["attempts_with_unknown_dirty"] == 3,
        "real_run_keeps_what_the_check_needs": real_code == 0 and real["attempts"] == 1 and real["distinct_heads"] == 1,
        "preset": stops("preset", "C1-1"), "seed": stops("run_seed", 100), "split": stops("split_manifest_sha256", "0" * 64),
        "unknown_directory_stops": unknown_code == 2 and "unknown run" in unknown_text and not (unknown_out / "shared.json").exists(),
        "any_other_directory_stops": foreign_code == 2 and not (foreign_out / "shared.json").exists(),
        "unknown_name_not_shown": "s519_C9_seed42" not in unknown_text,
        "a_plain_file_is_not_a_run": plain_code == 0,
        "missing_is_incomplete_not_a_stop": missing_code == 0 and summary["status"]["all_runs_complete"] is False
        and summary["final"]["status"] == "undetermined"}, path="real_files and fixture_table",
        replaced={"fixture_table": ["load_run"]}, not_shown="27 real directories at once")


def _checkpoint_binding(shared: dict[str, Any]) -> Any:
    from stage5.utils.split_identity import file_sha256

    def geometry_copy(change: Any, *, coverage_follows: bool = True) -> Path:
        """An edited record. The coverage binds the record's hash, so an edit alone stops at the guard; to reach the binding
        to the evaluation behind that guard, the coverage entry is made to agree. That is an operation of this synthetic fixture
        (recorded in the case's values), never a way to correct a provenance mismatch of real data."""
        import evaluate_stage5_geometry as geo

        target = _fresh(shared, "geometry")
        shutil.copytree(shared["geometry"], target)
        label = f"{PRESET}_s{SEED:03d}_e05"
        record = target / f"geometry_diagnosis_{label}_DO_NOT_SHARE.json"
        record.chmod(0o600)
        _edit_json(record, change)
        if coverage_follows:
            coverage = target / geo.geometry_coverage_name(label)
            coverage.chmod(0o600)

            def agree(data: dict[str, Any]) -> None:
                for entry in data["entries"]:
                    if entry["artifact_name"] == record.name:
                        entry["sha256"] = file_sha256(record)
            _edit_json(coverage, agree)
        return target

    def note_for(change: Any) -> tuple[bool, list[str]]:
        result = _load(shared, shared["runs"], geometry_copy(change))
        notes = result["notes"]
        return any("another evaluation" in n for n in notes) and 5 not in result["geometry"], notes

    def checkpoint_hash(record: dict[str, Any]) -> None:
        record["evaluation_provenance"]["checkpoint"]["sha256"] = "0" * 64

    other_hash, notes = note_for(checkpoint_hash)
    other_label, _ = note_for(lambda r: r["evaluation_provenance"].__setitem__("label", "C0_s042_e10"))
    other_generation, _ = note_for(lambda r: r["evaluation_provenance"].__setitem__("generation", "post_hoc"))
    code, out, _text = _main(shared, shared["runs"], geometry=geometry_copy(checkpoint_hash))
    summary = json.loads((out / "shared.json").read_text(encoding="utf-8"))
    stopped_code, stopped_out, stopped_text = _main(shared, shared["runs"], geometry=geometry_copy(checkpoint_hash, coverage_follows=False))
    _code, honest_out, _ = _main(shared, shared["runs"])
    honest_summary = json.loads((honest_out / "shared.json").read_text(encoding="utf-8"))
    name = f"{PRESET} seed {SEED}"

    runs, run = _copy_runs(shared)
    checkpoint = run.epoch_dir(10) / "checkpoint.pt"
    data = checkpoint.read_bytes()
    checkpoint.unlink()                     # the copy's checkpoints are hard links: never write through them
    checkpoint.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    altered = stop_code(_load, shared, runs)
    honest = _load(shared, shared["runs"])
    return verdict({"checkpoint_hash": other_hash, "label": other_label, "generation": other_generation,
                    "edited_record_stops_at_the_coverage": stopped_code == 2 and "STOP" in stopped_text
                    and not (stopped_out / "shared.json").exists(),
                    "that_run_is_incomplete_not_a_stop": code == 0 and any(
                        "another evaluation" in item for item in summary["incomplete_runs"].get(name, [])),
                    "control_run_is_complete": name not in honest_summary["incomplete_runs"],
                    "manifest_hash_stops": altered == "run_record_broken",
                    "control_all_three_read": sorted(honest["geometry"]) == [5, 10, 20] and honest["notes"] == []},
                   notes=notes[:3], altered=altered, path="real_files", replaced=[],
                   fixture_operations=["edited geometry record", "coverage entry made to agree, except in the stop check"])


def _run_complete_boundary(shared: dict[str, Any]) -> Any:
    def ledger(run: Any) -> list[dict[str, Any]]:
        return [json.loads(line) for line in run.ledger.read_text(encoding="utf-8").splitlines()]

    def written(run: Any, entries: list[dict[str, Any]]) -> None:
        run.ledger.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")

    no_end_runs, no_end = _copy_runs(shared)
    written(no_end, [e for e in ledger(no_end) if e.get("event") != "attempt_end" or e.get("status") != "completed"])
    failure_runs, failure = _copy_runs(shared)
    written(failure, [*ledger(failure), {"event": "attempt_end", "attempt_id": "a002", "status": "technical_failure"}])
    open_runs, open_run = _copy_runs(shared)
    written(open_run, [e for e in ledger(open_run) if e.get("event") != "run_complete"])
    return verdict({"control": _load(shared, shared["runs"])["complete"] is True,
                    "no_attempt_end_is_complete": _load(shared, no_end_runs)["complete"] is True,
                    "technical_failure_after_it_is_complete": _load(shared, failure_runs)["complete"] is True,
                    "without_run_complete_not_complete": _load(shared, open_runs)["complete"] is False},
                   path="real_files", replaced=[])


def _fixture_comparison(shared: dict[str, Any], results: dict[str, Any]) -> tuple[int, Path, str]:
    """run_comparison over the table: load_run is the one thing replaced."""
    import compare_stage5_s5_19_runs as cli

    def from_table(_ctx: Any, _root: Path, _geometry: Path, preset: str, seed: int, _sha: str) -> dict[str, Any]:
        return copy.deepcopy(results[preset][seed])

    with fx.patched(cli, "load_run", from_table):
        empty = _fresh(shared, "fixture_runs")
        empty.mkdir()
        return _main(shared, empty)


def _walk_keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [k for key, item in value.items() for k in (str(key), *_walk_keys(item))]
    if isinstance(value, list):
        return [k for item in value for k in _walk_keys(item)]
    return []


def _shared_no_private(shared: dict[str, Any]) -> Any:
    from stage5.utils.split_identity import contains_video_identity

    def clean(out: Path) -> dict[str, bool]:
        text = (out / "shared.json").read_text(encoding="utf-8")
        keys = _walk_keys(json.loads(text))
        return {"no_private_key": "private" not in keys, "no_video_rows": "per_video" not in keys and "common" not in keys,
                "no_identity": not contains_video_identity(text), "no_path": str(shared["root"]) not in text and "/tmp" not in text}

    real_code, real_out, real_text = _main(shared, shared["runs"])
    results = tb.table(C1_1=tb.good("C1-1"), C2_1=tb.good("C2-1", 0.02))
    table_code, table_out, table_text = _fixture_comparison(shared, results)
    checks = {f"real_{k}": v for k, v in clean(real_out).items()}
    checks.update({f"table_{k}": v for k, v in clean(table_out).items()})
    # Only judged candidates have private rows; in the real_files path every candidate lacks its runs.
    private_text = (table_out / "private" / "s5_19_comparison_DO_NOT_SHARE.json").read_text(encoding="utf-8")
    checks.update({"real_exit_0": real_code == 0, "table_exit_0": table_code == 0, "private_side_has_them": '"private"' in private_text,
                   "terminal_has_no_path": str(shared["root"]) not in real_text + table_text})
    checks.update(_verified_runs_record(shared, real_out, real_text))
    return verdict(checks, path="real_files and fixture_table", replaced={"fixture_table": ["load_run"]})


def _verified_runs_record(shared: dict[str, Any], out: Path, terminal: str) -> dict[str, bool]:
    """Report 195.3 (plan A): the private record of what was verified, read by the window-disagreement report. Real files path:
    the C0 run is verified, the other 26 are absent and recorded as missing; only its hash reaches the terminal."""
    import compare_stage5_s5_19_runs as cli
    from stage5.utils.split_identity import file_sha256

    path = out / "private" / cli.VERIFIED_RUNS_NAME
    if not path.is_file():
        return {"verified_record_written": False}
    record = json.loads(path.read_text(encoding="utf-8"))
    run = fx.run_dir(shared["runs"], PRESET, SEED)
    entry = record["runs"].get(f"s519_{PRESET}_seed{SEED}", {})
    files = {str(e): {"manifest_sha256": file_sha256(run.manifest_path(e)),
                      "metrics_sha256": file_sha256(run.epoch_dir(e) / "metrics.json")} for e in FIXED}
    printed = [line.split()[1] for line in terminal.splitlines() if line.startswith("verified_runs_sha256 ")]
    shared_text = (out / "shared.json").read_text(encoding="utf-8")
    return {"verified_record_written": (path.stat().st_mode & 0o777) == 0o600,
            "verified_record_schema": record["schema"] == cli.VERIFIED_RUNS_SCHEMA
            and record["split_manifest_sha256"] == shared["manifest_sha"] and record["fixed_epochs"] == list(FIXED),
            "verified_run_identity": entry.get("status") == "verified"
            and entry.get("identity") == {k: json.loads(run.run_json.read_text(encoding="utf-8"))[k] for k in (
                "logical_run_id", "preset", "run_seed", "active_sha256", "training_contract_sha256", "split_manifest_sha256")},
            "verified_run_complete": entry.get("run_complete") is True and entry.get("completed_epochs") == list(range(1, 21)),
            "verified_fixed_epoch_hashes": entry.get("fixed_epochs") == files,
            "absent_runs_recorded_as_missing": len(record["runs"]) == 27
            and sum(1 for e in record["runs"].values() if e["status"] == "missing") == 26,
            "record_hash_printed": printed == [file_sha256(path)],
            "record_not_shared": printed[0] not in shared_text if printed else False}


def _stats(shared: dict[str, Any]) -> Any:
    c = tb.good("C1-1")
    tb.set_ap(c, 5, (0.51, 0.52, 0.53))     # differences 0.01, 0.02, 0.03 from C0
    results = tb.table(C1_1=c)
    code, out, _text = _fixture_comparison(shared, results)
    summary = json.loads((out / "shared.json").read_text(encoding="utf-8"))
    against = summary["judgements"]["C1-1"]["against_c0"]
    at_five = against["improvement"]["5"]
    stats = at_five["ap_seed_stats"]
    paired = at_five["paired_video_ap"]
    tp0 = against["non_deterioration"]["5"]["values"]["tp0"]
    return verdict({
        "exit_0": code == 0, "values": all(close(x, y, 1e-9) for x, y in zip(stats["values"], (0.01, 0.02, 0.03))),
        "mean": close(stats["mean"], 0.02, 1e-9), "sample_sd": close(stats["sd"], 0.01, 1e-9),
        "range": close(stats["min"], 0.01, 1e-9) and close(stats["max"], 0.03, 1e-9), "n": stats["n"] == 3,
        "video_distribution": paired["distribution"]["n"] == 18 and paired["distribution"]["positive"] == 18
        and close(paired["distribution"]["median"], 0.01, 1e-9),
        "per_seed_distribution": set(paired["per_seed"]) == {"42", "100", "200"},
        "set_sizes": paired["n_common"] == 18 and paired["n_excluded"] == 0,
        "tp0_denominator_shared": tp0["denominators"]["candidate"] == [17, 17, 17]},
        path="fixture_table", replaced=["load_run"])


def _ranking_status(shared: dict[str, Any]) -> Any:
    def status(results: dict[str, Any]) -> dict[str, Any]:
        code, out, _text = _fixture_comparison(shared, results)
        if code != 0:
            raise RuntimeError(f"comparison exit {code} in the fixture")
        return json.loads((out / "shared.json").read_text(encoding="utf-8"))

    complete = status(tb.table(C1_1=tb.good("C1-1")))
    missing_results = tb.table(C1_1=tb.good("C1-1"))
    missing_results["C2-4"][42] = tb.missing_run()
    missing = status(missing_results)
    undefined_candidate = tb.good("C1-1")
    tb.set_epoch(undefined_candidate, 5, "dice", None)
    undefined = status(tb.table(C1_1=undefined_candidate))

    def fields(summary: dict[str, Any]) -> tuple[Any, ...]:
        s = summary["status"]
        return (s["q_computable"], s["all_runs_complete"], s["all_required_values_established"], s["formal_comparison_complete"],
                summary["q_ranking_status"])

    return verdict({"complete": fields(complete) == (True, True, True, True, "formal"),
                    "ranked": [r["rank"] for r in complete["q_ranking"]] == list(range(1, 10)),
                    "missing_run": fields(missing) == (False, False, False, False, "provisional_descriptive"),
                    "undefined_required_value": fields(undefined) == (True, True, False, False, "provisional_descriptive"),
                    "because": bool(missing["status"]["not_complete_because"]) and bool(undefined["status"]["not_complete_because"])},
                   path="fixture_table", replaced=["load_run"])


TABLE = {"identity_mismatch": _identity_mismatch, "checkpoint_hash_binding": _checkpoint_binding,
         "run_complete_boundary": _run_complete_boundary, "shared_has_no_private": _shared_no_private,
         "seed_stats_and_distributions": _stats, "ranking_status_fields": _ranking_status}


@case("A-CMP-12", setup=_setup)
def acmp_12(shared: dict[str, Any], condition: str) -> Any:
    return TABLE[condition](shared)


CASES = REGISTRY.cases
