#!/usr/bin/env python3
"""S5-19 S19-9 parallel pilot: synthetic checks of stage5_s5_19_s19_9_pilot_compare.py and
stage5_s5_19_s19_9_pilot_check.py (pilot plan v3; report 294, 298). Standard library only.

The comparison runs as a separate process on synthetic run directories (run.json with base.initial_state_hashes and
base.init_artifact, ledger.jsonl with the epoch-1 epoch_complete, epochs/epoch_0001/metrics.json with train.group_records)
in a temporary directory. The verdict and retry checks run in this process on synthetic shared sessions, with the
phase-1 run check of the checker replaced by a stub (test side only). No real record, no Stage5 code, no GPU.

    cd Stage5 && python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_9_pilot_check_test.py; echo "exit=$?"
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPARE = HERE / "stage5_s5_19_s19_9_pilot_compare.py"
_spec = importlib.util.spec_from_file_location("pilot_check", HERE / "stage5_s5_19_s19_9_pilot_check.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)
_spec = importlib.util.spec_from_file_location("pilot_compare", COMPARE)   # its helpers only (the warning values)
pcm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pcm)
RESULTS: list[tuple[str, bool, object]] = []
LOSS = 0.7321987654
PRESETS = ("C0", "C2-3")


def case(name: str, good: bool, detail: object = None) -> None:
    RESULTS.append((name, bool(good), None if good else detail))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def groups(n: int = 6) -> list[dict]:
    out = []
    for i in range(n):
        zero = i == 5   # the last group: no denominator, not updated, no norm (as trainer.py records it)
        out.append({"index": i, "videos": [2 * i, 2 * i + 1], "visits": 2, "sum_z": 0.0 if zero else 100.0 + i,
                    "sum_s": 0.0 if zero else 70.0 + i, "supervised_videos": 0 if zero else 2, "empty_videos": 2 if zero else 0,
                    "updated": not zero, "remainder": False, "grad_norm_before_clip": None if zero else 3.0 + 0.1 * i})
    return out


def build(root: Path, preset: str, *, start: str = "2026-11-11T01:00:00+00:00", seconds=None, metrics=None,
          meta_change=None) -> Path:
    run = root / f"s519_{preset}_seed42"
    meta = {"schema": "s519-run-v1", "logical_run_id": run.name, "preset": preset, "run_seed": 42,
            "active_sha256": "a" * 64, "training_contract_sha256": "b" * 64, "split_manifest_sha256": "d" * 64,
            "base": {"initial_state_hashes": {"model": "1" * 64, "adapter": "2" * 64},
                     "init_artifact": {"artifact_sha256": "3" * 64, "num_keys": 63}}}
    if meta_change:
        meta_change(meta)
    write_json(run / "run.json", meta)
    m = metrics or {"train": {"order_sha256": "4" * 64, "visits": 12, "windows": 40, "groups": 6, "updates": 5,
                              "zero_denominator_skips": 1, "remainder_groups": 0, "empty_videos": 2,
                              "supervised_videos": 10, "loss": LOSS, "group_records": groups()},
                    "validation": {"loss": 0.5, "overall": {"pooled": {"ap": {"value": 0.61}}}}}
    write_json(run / "epochs" / "epoch_0001" / "metrics.json", m)
    sec = seconds or {"train": 1400.0, "validation": 110.0, "save": 3.0, "epoch_total": 1520.0}
    (run / "ledger.jsonl").write_text(json.dumps({"event": "epoch_complete", "epoch": 1, "utc": start, "seconds": sec}) + "\n")
    return run


def compare_run(seq_change=None, par_change=None, **kw) -> tuple[int, dict, str]:
    base = Path(tempfile.mkdtemp(prefix="s19_9_pilot_cmp_"))
    try:
        for side in ("sequential", "parallel"):
            for p in PRESETS:
                build(base / side, p, **kw.get(f"{side}_{p}", {}))
        if seq_change:
            seq_change(base / "sequential")
        if par_change:
            par_change(base / "parallel")
        roots = (base / "sequential", base / kw.get("par_root", "parallel"))
        done = subprocess.run([sys.executable, "-I", str(COMPARE), "--sequential-root", str(roots[0]),
                               "--parallel-root", str(roots[1])], capture_output=True, text=True, check=False)
        text = done.stdout + done.stderr
        return done.returncode, (json.loads(done.stdout) if done.stdout.strip().startswith("{") else {}), text
    finally:
        shutil.rmtree(base)


def edit_metrics(preset: str, change):
    def alter(root: Path) -> None:
        path = root / f"s519_{preset}_seed42" / "epochs" / "epoch_0001" / "metrics.json"
        m = json.loads(path.read_text())
        change(m)
        path.write_text(json.dumps(m))
    return alter


def group(i: int, key: str, value):
    return lambda m: m["train"]["group_records"][i].__setitem__(key, value)


# ---- the comparison --------------------------------------------------------------------------------------------------

rc, out, text = compare_run()
c0 = out.get("conditions", {}).get("C0", {})
case("compare:same_records_valid", rc == 0 and c0.get("comparison_valid") is True and c0.get("warning_exceeded") is False
     and c0.get("invalid") == [], out)
case("compare:none_both_not_updated_left_out", c0.get("grad_norm", {}).get("left_out_none_both_not_updated") == 1
     and c0.get("grad_norm", {}).get("compared") == 5, c0)
case("compare:both_zero_absolute_branch", c0.get("sum_s", {}).get("absolute", {}).get("count") == 1
     and c0.get("sum_s", {}).get("relative", {}).get("count") == 5, c0)
case("compare:branch_stats_apart", set(c0.get("sum_s", {}).get("relative", {})) == {"count", "max", "median", "p95", "exceeded"}
     and set(c0.get("sum_s", {}).get("absolute", {})) == {"count", "max", "median", "p95", "exceeded"}
     and c0["sum_s"]["absolute"]["max"] == 0.0 and c0["sum_s"]["relative"]["exceeded"] == 0, c0)
case("compare:no_loss_no_ap_no_path", str(LOSS)[:6] not in text and "0.61" not in text and "/" not in text, text[-300:])
case("compare:independent", out.get("independent") is True, out)
ov = out.get("overlap", {})
case("compare:overlap_estimated_with_uncertain_saves", ov.get("estimated") is True
     and ov.get("pairs", {}).get("C0.train|C2-3.train") == 1400.0 and "C0.save|C2-3.save" in ov.get("uncertain", []), ov)

rc, out, _ = compare_run(par_change=edit_metrics("C0", lambda m: m["train"].__setitem__("loss", LOSS * (1 + 1e-5))))
case("compare:small_difference_below_the_warning", rc == 0 and out["conditions"]["C0"]["warning_exceeded"] is False
     and 0 < out["conditions"]["C0"]["train_loss"]["difference"] < 1e-4, out["conditions"]["C0"])
rc, out, _ = compare_run(par_change=edit_metrics("C2-3", group(2, "grad_norm_before_clip", 3.2 * 1.01)))
case("compare:group_norm_over_the_warning", out["conditions"]["C2-3"]["warning_exceeded"] is True, out["conditions"]["C2-3"])
rc, out, _ = compare_run(par_change=edit_metrics("C0", group(1, "sum_s", 71.0 * (1 + 2e-3))))
case("compare:group_sum_s_over_the_warning", out["conditions"]["C0"]["warning_exceeded"] is True
     and out["conditions"]["C0"]["sum_s"]["relative"]["max"] > 1e-3
     and out["conditions"]["C0"]["sum_s"]["relative"]["exceeded"] == 1, out["conditions"]["C0"])


def premise(name: str, alter, code: str) -> None:
    rc, out, _ = compare_run(par_change=alter)
    c = out.get("conditions", {}).get("C0", {})
    case(f"compare:premise_{name}", rc == 0 and c.get("comparison_valid") is False
         and any(code in m for m in c.get("mismatch", [])) and "train_loss" not in c, c)


def meta(change):
    def alter(root: Path) -> None:
        path = root / "s519_C0_seed42" / "run.json"
        m = json.loads(path.read_text())
        change(m)
        path.write_text(json.dumps(m))
    return alter


premise("initial_state", meta(lambda m: m["base"]["initial_state_hashes"].__setitem__("model", "9" * 64)),
        "base.initial_state_hashes")
premise("init_artifact_missing", meta(lambda m: m["base"].pop("init_artifact")), "base.init_artifact")
premise("seed_float", meta(lambda m: m.__setitem__("run_seed", 42.0)), "run_seed")
premise("input_order", edit_metrics("C0", lambda m: m["train"].__setitem__("order_sha256", "5" * 64)), "train.order_sha256")
premise("updates", edit_metrics("C0", lambda m: m["train"].__setitem__("updates", 4)), "train.updates")
premise("a_group_fewer", edit_metrics("C0", lambda m: m["train"]["group_records"].pop()), "train.group_records_count")
premise("group_denominator", edit_metrics("C0", group(3, "sum_z", 999.0)), "group_3:not_the_same_group")
premise("group_videos", edit_metrics("C0", group(0, "videos", [9, 9])), "group_0:not_the_same_group")
premise("group_key_missing", edit_metrics("C0", lambda m: m["train"]["group_records"][2].pop("remainder")), "group_2:keys")


def groups_seven(root: Path) -> None:   # train.groups says 7 on both sides, 6 records on both sides (report 298.4)
    for side_root in (root, root.parent / "sequential"):
        edit_metrics("C0", lambda m: m["train"].__setitem__("groups", 7))(side_root)
premise("groups_not_the_records", groups_seven, "train.group_records_count")


def same_group_missing(root: Path) -> None:   # the same record missing on both sides is not a success (report 298.4)
    for side_root in (root, root.parent / "sequential"):
        edit_metrics("C0", lambda m: m["train"]["group_records"].pop())(side_root)
premise("same_group_missing_both_sides", same_group_missing, "train.group_records_count")
premise("group_index_shifted", edit_metrics("C0", lambda m: [g.__setitem__("index", g["index"] + 1)
                                                             for g in m["train"]["group_records"]]), "not_the_same_group")


def invalid(name: str, alter, code: str) -> None:
    rc, out, text = compare_run(par_change=alter)
    c = out.get("conditions", {}).get("C0", {})
    case(f"compare:invalid_{name}", rc == 0 and c.get("comparison_valid") is True
         and any(code in m for m in c.get("invalid", [])) and "NaN" not in text, c)


invalid("norm_none_on_one_side", edit_metrics("C0", group(2, "grad_norm_before_clip", None)), "none_on_one_side")
invalid("norm_nan", edit_metrics("C0", group(2, "grad_norm_before_clip", float("nan"))), "not_finite")
invalid("sum_s_infinite", edit_metrics("C0", group(1, "sum_s", float("inf"))), "not_finite")
invalid("norm_a_bool", edit_metrics("C0", group(2, "grad_norm_before_clip", True)), "not_finite")
invalid("train_loss_nan", edit_metrics("C0", lambda m: m["train"].__setitem__("loss", float("nan"))), "train_loss_not_finite")
invalid("validation_loss_negative", edit_metrics("C0", lambda m: m["validation"].__setitem__("loss", -0.5)),
        "validation_loss_not_finite_or_negative")


def negative_both(root: Path) -> None:   # the same negative value on both sides is still invalid (report 298.4)
    for side_root in (root, root.parent / "sequential"):
        edit_metrics("C0", group(2, "grad_norm_before_clip", -3.0))(side_root)
        edit_metrics("C0", group(1, "sum_s", -71.0))(side_root)
rc, out, _ = compare_run(par_change=negative_both)
case("compare:invalid_negative_on_both_sides", {"group_2:grad_norm_before_clip_not_finite_or_negative",
                                                 "group_1:sum_s_not_finite_or_negative"}
     <= set(out["conditions"]["C0"].get("invalid", [])), out["conditions"]["C0"])


def none_updated(root: Path) -> None:   # both sides None for a group that was updated: not legitimate
    for side_root in (root, root.parent / "sequential"):
        edit_metrics("C0", group(1, "grad_norm_before_clip", None))(side_root)
rc, out, _ = compare_run(par_change=none_updated)
case("compare:invalid_norm_none_for_an_updated_group",
     any("none_for_an_updated_group" in m for m in out["conditions"]["C0"].get("invalid", [])), out["conditions"]["C0"])


def tiny(root: Path) -> None:   # values below 1e-12 on both sides: the absolute branch
    for side_root in (root, root.parent / "sequential"):
        edit_metrics("C0", group(0, "sum_s", 1e-13))(side_root)
    edit_metrics("C0", group(0, "sum_s", 2e-13))(root)
rc, out, _ = compare_run(par_change=tiny)
case("compare:tiny_values_absolute_branch", out["conditions"]["C0"]["sum_s"]["absolute"]["count"] == 2
     and out["conditions"]["C0"]["sum_s"]["absolute"]["exceeded"] == 0
     and out["conditions"]["C0"]["warning_exceeded"] is False, out["conditions"]["C0"])
case("compare:absolute_branch_exactly_1e-12_not_over", pcm.difference(-5e-13, 5e-13) == ("absolute", 1e-12)
     and not pcm.over(*pcm.difference(-5e-13, 5e-13)), pcm.difference(-5e-13, 5e-13))
case("compare:absolute_branch_over_1e-12", pcm.difference(-9e-13, 9e-13)[0] == "absolute"
     and pcm.over(*pcm.difference(-9e-13, 9e-13)) and pcm.summary([5e-13, 1.8e-12], 1e-12)["exceeded"] == 1,
     pcm.difference(-9e-13, 9e-13))
case("compare:relative_branch_boundary", not pcm.over("relative", 1e-3) and pcm.over("relative", 1.0001e-3)
     and not pcm.over("invalid", 1.0) and pcm.difference(-2.0, 2.0) == ("relative", 2.0), None)
case("compare:measured_negative_invalid_general_not", pcm.measured(-1.0, -1.0) == ("invalid", None)
     and pcm.measured(0.0, -1e-13) == ("invalid", None) and pcm.difference(-1.0, -1.0) == ("relative", 0.0), None)
rc, out, _ = compare_run(par_change=edit_metrics("C0", group(0, "sum_s", 0.0)))
case("compare:one_side_zero_relative_1", out["conditions"]["C0"]["sum_s"]["relative"]["max"] == 1.0
     and out["conditions"]["C0"]["warning_exceeded"] is True, out["conditions"]["C0"])


def boundary(root: Path) -> None:   # just under the warning value is not over it (a relative difference of 0.999e-3)
    edit_metrics("C0", group(0, "sum_s", 70.0 / (1 - 0.999e-3)))(root)
rc, out, _ = compare_run(par_change=boundary)
case("compare:just_under_the_warning_not_over", out["conditions"]["C0"]["warning_exceeded"] is False
     and abs(out["conditions"]["C0"]["sum_s"]["relative"]["max"] - 0.999e-3) < 1e-9, out["conditions"]["C0"])

rc, out, _ = compare_run(parallel_C0={"seconds": {"train": 1400.0, "validation": 110.0, "save": 30.0, "epoch_total": 1500.0}})
case("compare:negative_remainder_not_estimated", out.get("overlap") == {"estimated": False, "reason": "negative_remainder"},
     out.get("overlap"))
rc, out, _ = compare_run(**{"parallel_C2-3": {"start": "2026-11-11T01:30:00+00:00"}})   # 1800 s later: no train overlap
case("compare:later_start_no_train_overlap", out["overlap"]["pairs"]["C0.train|C2-3.train"] == 0.0
     and out["overlap"]["pairs"]["C0.remainder|C2-3.train"] == 0.0, out["overlap"])
rc, out, _ = compare_run(par_change=lambda root: (root / "s519_C0_seed100").mkdir())
case("compare:not_independent_extra_run", out.get("independent") is False, out)
rc, out, text = compare_run(par_root="sequential")
case("compare:same_roots_refused", rc == 4 and out.get("failure_code") == "roots_not_distinct" and "/" not in text, text)
rc, out, text = compare_run(par_change=lambda root: (root / "s519_C0_seed42" / "epochs" / "epoch_0001" / "metrics.json").unlink())
case("compare:missing_metrics_stops", rc == 4 and out.get("failure_code") == "path_missing" and "/" not in text, text)


# ---- the verdict -----------------------------------------------------------------------------------------------------

APPROVED, HEAD = "7" * 64, "c" * 40
GOOD_COMPARE = {"schema": "s5_19_pilot_compare_v2", "independent": True,
                "overlap": {"estimated": True, "pairs": {"C0.train|C2-3.train": 1400.0}, "uncertain": []},
                "conditions": {p: {"comparison_valid": True, "invalid": [], "warning_exceeded": False} for p in PRESETS}}


def sample(t: int, used: int = 15000, avail: int = 40_000_000, external: int = 0, procs: str = "101:101:7000,202:202:6500",
           apps: int | None = None, fails: int = 0) -> str:
    n = apps if apps is not None else (0 if procs == "-" else len(procs.split(",")))
    return (f"t={t} gpu_used_mib={used} gpu_total_mib=32607 gpu_util=99 ram_total_kib=64000000 ram_avail_kib={avail} "
            f"cpu_busy=1 cpu_total=2 disk_read_sectors=0 disk_write_sectors=0 disk_io_ms=0 disk_found=1 "
            f"owned_rss_kib=1 owned_read_bytes=0 owned_write_bytes=0 owned_read_failures={fails} apps={n} "
            f"external={external} procs={procs}")


OWNED = "11 sequential C0 1000 2600\n22 sequential C2-3 3000 4600\n101 parallel C0 6000 8300\n202 parallel C2-3 6001 8302\n"


def session(root: Path, name: str = "20261111T010000Z_pilot", *, seq=(1600, 1600), par=(2300, 2300), rc=(0, 0, 0, 0),
            compare=None, samples=None, stop: str | None = None, peak=(7_000_000_000, 7_000_000_000),
            parallel_extracts: bool = True, owned: str = OWNED) -> Path:
    d = root / name
    d.mkdir(parents=True)
    lines = [f"sequential C0 1000 {1000 + seq[0]} {rc[0]}", f"sequential C2-3 3000 {3000 + seq[1]} {rc[1]}",
             f"parallel C0 6000 {6000 + par[0]} {rc[2]}", f"parallel C2-3 6001 {6001 + par[1]} {rc[3]}"]
    (d / "launchers.txt").write_text("\n".join(lines) + "\n")
    (d / "head.txt").write_text(HEAD + "\n")
    (d / "owned_pgids.txt").write_text(owned)
    for p in PRESETS:
        (d / f"sequential_{p}.json").write_text("{}\n")
        if parallel_extracts:
            write_json(d / f"parallel_{p}.json", {"resources": {"gpu_peak_reserved_bytes": peak[PRESETS.index(p)],
                                                               "gpu_total_bytes": 33_600_000_000}})
    if compare is not False:
        write_json(d / "compare.json", compare if compare is not None else GOOD_COMPARE)
    (d / "monitor.txt").write_text("\n".join(samples if samples is not None else [sample(6000), sample(6005)]) + "\n")
    if stop:
        (d / "stop_reason.txt").write_text(stop + "\n")
    return d


RUN_OK = {"value": set()}   # extracts (by name) the stub refuses


def stub_phase1_run(ns) -> dict:
    return {"problems": ["refused"] if Path(ns.extract).name in RUN_OK["value"] else []}


pc.c9.cmd_phase1_run = stub_phase1_run


def verdict(d: Path, baseline: Path | None = None) -> dict:
    ns = argparse.Namespace(session=str(d), approved=APPROVED, head=HEAD, limit_seconds=5400,
                            baseline_session=str(baseline) if baseline else "")
    try:
        return pc.cmd_verdict(ns)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"verdict": "exception", "reasons": [type(exc).__name__]}


def v_case(name: str, want: str, must: str | None = None, refuse: tuple = (), **kw) -> dict:
    root = Path(tempfile.mkdtemp(prefix="s19_9_pilot_v_"))
    try:
        RUN_OK["value"] = set(refuse)
        r = verdict(session(root, **kw))
        good = r.get("verdict") == want and (must is None or any(must in x for x in r.get("reasons", [])))
        case(f"verdict:{name}", good, r)
        return r
    finally:
        RUN_OK["value"] = set()
        shutil.rmtree(root)


r = v_case("candidate", "candidate_for_additional_verification")
case("verdict:speedup_and_slowdown_from_launcher_intervals", r.get("speedup") == round(3200 / 2301, 4)
     and r.get("slowdown") == {"C0": round(2300 / 1600, 4), "C2-3": round(2300 / 1600, 4)}, r)
v_case("speedup_under_1.30", "return_to_sequential", "speedup_under_1.30", par=(2600, 2600))
v_case("slowdown_over_1.9", "return_to_sequential", "slowdown_over_1.9:C2-3", seq=(2600, 1000), par=(1900, 1920))
v_case("gpu_device_over_90", "return_to_sequential", "gpu_device_over_90", samples=[sample(6000, used=29400)])
v_case("gpu_device_exactly_90_passes", "candidate_for_additional_verification", samples=[sample(6000, used=29346)])
v_case("peak_sum_over_90", "return_to_sequential", "peak_reserved_sum_over_90", peak=(16_000_000_000, 15_000_000_000))
v_case("ram_under_20", "return_to_sequential", "ram_available_under_20", samples=[sample(6000, avail=12_000_000)])
v_case("not_independent", "return_to_sequential", "runs_not_independent", compare={**GOOD_COMPARE, "independent": False})
bad = copy.deepcopy(GOOD_COMPARE)
bad["conditions"]["C0"]["comparison_valid"] = False
v_case("premises_differ", "undetermined", "premises_differ:C0", compare=bad)
bad = copy.deepcopy(GOOD_COMPARE)
bad["conditions"]["C2-3"]["invalid"] = ["group_1:grad_norm_before_clip_none_on_one_side"]
v_case("values_not_comparable", "undetermined", "values_not_comparable:C2-3", compare=bad)
bad = copy.deepcopy(GOOD_COMPARE)
bad["conditions"]["C0"]["warning_exceeded"] = True
v_case("numeric_warning", "undetermined", "numeric_warning:C0", compare=bad)
bad = copy.deepcopy(GOOD_COMPARE)
bad["conditions"]["C0"]["warning_exceeded"] = True
v_case("speed_first_then_numeric", "return_to_sequential", "speedup_under_1.30", compare=bad, par=(2600, 2600))
r = v_case("stop_external_in_parallel", "invalid", "stopped:parallel:external_gpu_process",
           stop="parallel external_gpu_process", rc=(0, 0, 255, 255), parallel_extracts=False)
case("verdict:external_in_parallel_retry_eligible", r.get("retry_eligible") is True, r)
r = v_case("stop_monitor_failure_in_parallel", "invalid", "monitor_failure", stop="parallel monitor_failure",
           rc=(0, 0, 255, 255), parallel_extracts=False)
case("verdict:monitor_failure_retry_eligible", r.get("retry_eligible") is True, r)
r = v_case("stop_gpu_over_90_not_eligible", "invalid", "gpu_over_90", stop="parallel gpu_over_90", rc=(0, 0, 255, 255))
case("verdict:resource_stop_not_eligible", r.get("retry_eligible") is False, r)
r = v_case("stop_in_sequential_not_eligible", "invalid", "stopped:sequential", stop="sequential external_gpu_process",
           rc=(0, 255, 0, 0))
case("verdict:sequential_stop_not_eligible", r.get("retry_eligible") is False, r)
r = v_case("external_but_sequential_record_bad", "invalid", "record_not_ok:sequential:C0",
           stop="parallel external_gpu_process", rc=(0, 0, 255, 255), refuse=("sequential_C0.json",))
case("verdict:bad_sequential_not_eligible", r.get("retry_eligible") is False, r)
v_case("launcher_exit_1", "invalid", "launchers_not_all_exit_0", rc=(0, 0, 1, 0))
v_case("a_run_record_not_ok", "invalid", "record_not_ok:parallel:C2-3", refuse=("parallel_C2-3.json",))
v_case("no_comparison", "invalid", "comparison_not_made", compare=False)
v_case("external_in_samples", "invalid", "external_gpu_process_in_samples", samples=[sample(6000, external=1)])
v_case("no_samples", "invalid", "no_monitor_samples", samples=[])
v_case("malformed_sample", "exception", "ValueError", samples=["t=1 gpu_used_mib=x"])
r = v_case("process_max_per_run", "candidate_for_additional_verification",
           samples=[sample(6000, procs="101:101:7000,202:202:6500"), sample(6005, procs="101:101:7600,202:202:6400"),
                    sample(6010, procs="101:101:100,303:101:900,202:202:6000"), sample(6015, procs="-", fails=3)])
case("verdict:gpu_process_max_per_run", r.get("resources", {}).get("gpu_process_max_mib") == {"parallel_C0": 7600,
     "parallel_C2-3": 6500}, r.get("resources"))
case("verdict:owned_read_failures_counted", r.get("resources", {}).get("owned_read_failures")
     == {"samples_with_failures": 1, "total": 3}, r.get("resources"))
r = v_case("process_of_no_owned_group_reported", "invalid", "external_gpu_process_in_samples",
           samples=[sample(6000, procs="101:101:7000,909:909:500", external=1)])
case("verdict:unowned_process_named_external", r.get("resources", {}).get("gpu_process_max_mib", {}).get("external") == 500,
     r.get("resources"))
v_case("procs_malformed", "exception", "ValueError", samples=[sample(6000, procs="101:x:7000")])
v_case("procs_not_the_apps_count", "exception", "ValueError", samples=[sample(6000, apps=3)])
v_case("procs_missing", "exception", "ValueError", samples=[sample(6000).rsplit(" procs=", 1)[0]])
v_case("owned_record_malformed", "exception", "ValueError", owned="101 parallel C0\n")


def retry_verdict() -> None:   # the parallel retry uses the baseline's sequential intervals and extracts
    root = Path(tempfile.mkdtemp(prefix="s19_9_pilot_v_"))
    try:
        base = session(root, "20261111T010000Z_pilot", seq=(1600, 1600), stop="parallel external_gpu_process",
                       rc=(0, 0, 255, 255), parallel_extracts=False)
        retry = session(root, "20261111T020000Z_retry_parallel", seq=(9999, 9999), par=(2300, 2300))
        (retry / "launchers.txt").write_text("parallel C0 8000 10300 0\nparallel C2-3 8001 10301 0\n")
        r = verdict(retry, base)
        case("verdict:retry_against_the_baseline", r.get("verdict") == "candidate_for_additional_verification"
             and r.get("launcher_seconds", {}).get("sequential_sum") == 3200, r)
    finally:
        shutil.rmtree(root)
retry_verdict()


def retry_case(name: str, ok: bool, *, alter=None, now: int = 10000, head: str = HEAD) -> None:
    root = Path(tempfile.mkdtemp(prefix="s19_9_pilot_r_"))
    try:
        base = session(root, "20261111T010000Z_pilot", stop="parallel external_gpu_process", rc=(0, 0, 255, 255),
                       parallel_extracts=False)
        (base / "verdict.json").write_text(json.dumps(verdict(base)) + "\n")
        if alter:
            alter(root, base)
        r = pc.cmd_retry_allowed(argparse.Namespace(baseline_session=str(base), sessions_root=str(root), head=head,
                                                    now=now))
        case(f"retry_allowed:{name}", (not r["problems"]) is ok, r)
    finally:
        shutil.rmtree(root)


retry_case("eligible", True)
retry_case("another_head", False, head="d" * 40)
retry_case("too_old", False, now=4600 + 6 * 3600 + 1)
retry_case("just_in_time", True, now=4600 + 6 * 3600)


def already(root: Path, base: Path) -> None:
    other = root / "20261111T020000Z_retry_parallel"
    other.mkdir()
    (other / "baseline.txt").write_text(base.name + "\n")
retry_case("a_retry_already_exists", False, alter=already)


def not_eligible(root: Path, base: Path) -> None:
    (base / "stop_reason.txt").write_text("parallel gpu_over_90\n")
    (base / "verdict.json").write_text(json.dumps(verdict(base)) + "\n")
retry_case("baseline_stopped_by_resources", False, alter=not_eligible)


def main() -> int:
    failed = [r for r in RESULTS if not r[1]]
    for name, good, detail in RESULTS:
        print(json.dumps({"case": name, "pass": good, **({} if good else {"detail": str(detail)[:600]})}, sort_keys=True))
    print(json.dumps({"summary": "s19_9_pilot_check_test", "cases": len(RESULTS), "failed": len(failed)}))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
