#!/usr/bin/env python3
"""S5-19 S19-9: synthetic checks of stage5_s5_19_s19_9_extract.py and stage5_s5_19_s19_9_check.py (report 275).
Standard library only.

The extract is run on synthetic run directories in a temporary directory, written in the form of the training entry
(run.json, ledger.jsonl, the epoch-1 manifest, the checkpoint and the evaluation files it names, the pointers): a
complete epoch 1 that passes, and each alteration that must be refused or reported. Its output is then checked with
phase1_run. The accepted A-CMP and E4 runs are checked in their SHARED records as they are (run from Stage5/, read
only); a synthetic copy of each must be refused. No real private record, no Stage5 code, no GPU.

    cd Stage5 && python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_9_check_test.py; echo "exit=$?"
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTRACT = HERE / "stage5_s5_19_s19_9_extract.py"
CHECK = HERE / "stage5_s5_19_s19_9_check.py"
INIT = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
E4_RECORD = "d818730bd3f0b47050214baf657f0abed7f0449260414246d4e67e2748e70622"
E4_FP = "e7ea4b9f5d058f86539e86f7ec398df726d89a50a8c2291282514a2da8eea1b9"
APPROVED = hashlib.sha256(b"approved pins").hexdigest()
HEAD = "c" * 40
LEAK_AP, LEAK_LOSS, LEAK_PATH = 0.7341298765, 1.2345678912, "/mnt/data/3d_projects/pseudo3d_dataset/leak_video.h5"
RESULTS: list[tuple[str, bool, object]] = []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(name: str, good: bool, detail: object = None) -> None:
    RESULTS.append((name, bool(good), None if good else detail))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def build(root: Path, preset: str = "C0", *, best: bool = True) -> Path:
    """A run directory as the training entry leaves it after a passed MODE=new STOP_AFTER_EPOCH=1."""
    run_id = f"s519_{preset}_seed42"
    run = root / run_id
    write_json(run / "run.json", {"schema": "s519-run-v1", "logical_run_id": run_id, "preset": preset, "run_seed": 42,
                                  "active_sha256": "a" * 64, "training_contract_sha256": "b" * 64,
                                  "split_manifest_sha256": "d" * 64,
                                  "settings": {"output_dir": str(root.resolve()), "verbosity": "normal"},
                                  "base": {"init_artifact": {"artifact_sha256": INIT, "num_keys": 63}},
                                  "created_utc": "2026-11-10T00:00:00+00:00"})
    ep = run / "epochs" / "epoch_0001"
    ep.mkdir(parents=True)
    (ep / "checkpoint.pt").write_bytes(b"synthetic checkpoint " * 1000)
    write_json(ep / "metrics.json", {"epoch": 1, "train": {"loss": LEAK_LOSS}, "validation": {"ap": LEAK_AP}})
    permanent = {"epochs/epoch_0001/checkpoint.pt": sha(ep / "checkpoint.pt"),
                 "epochs/epoch_0001/metrics.json": sha(ep / "metrics.json")}
    prunable = {}
    if best:
        (ep / "evaluation").mkdir()
        (ep / "evaluation" / "validation_predictions.npz").write_bytes(b"synthetic predictions " * 3000)
        prunable = {"epochs/epoch_0001/evaluation/validation_predictions.npz":
                    sha(ep / "evaluation" / "validation_predictions.npz")}
    listed = {**permanent, **prunable}
    write_json(run / "manifests" / "epoch_0001_complete.json", {
        "schema": "s519-epoch-manifest-v1", "epoch": 1, "attempt_id": "a001", "logical_run_id": run_id,
        "preset": preset, "run_seed": 42, "active_sha256": "a" * 64, "training_contract_sha256": "b" * 64,
        "split_manifest_sha256": "d" * 64, "previous_manifest_sha256": None,
        "checkpoint": {"path": "epochs/epoch_0001/checkpoint.pt", "sha256": permanent["epochs/epoch_0001/checkpoint.pt"]},
        "files": {"permanent": permanent, "prunable": prunable},
        "file_bytes": {k: (run / k).stat().st_size for k in listed}, "evaluation": None, "validation_ap": LEAK_AP,
        "best_update": best, "created_utc": "2026-11-10T00:40:00+00:00"})
    msha = sha(run / "manifests" / "epoch_0001_complete.json")
    write_json(run / "pointers" / "latest.json", {"epoch": 1, "manifest_sha256": msha})
    if best:
        write_json(run / "pointers" / "best.json", {"epoch": 1, "ap": LEAK_AP, "manifest_sha256": msha,
                                                    "evaluation_label": f"{preset}_s042_e01_best"})
    resources = {"rss_bytes": 9_000_000_000, "rss_high_water_bytes": 11_000_000_000, "ram_total_bytes": 64_000_000_000,
                 "ram_available_bytes": 40_000_000_000, "disk_free_bytes": 900_000_000_000,
                 "disk_total_bytes": 2_000_000_000_000, "gpu_peak_reserved_bytes": 24_000_000_000,
                 "gpu_peak_allocated_bytes": 21_000_000_000, "gpu_free_bytes": 30_000_000_000,
                 "gpu_total_bytes": 33_600_000_000}
    events = [
        {"event": "attempt_start", "attempt_id": "a001", "mode": "new", "next_epoch": 1, "stop_after_epoch": 1,
         "resumed_from_epoch": None, "active_sha256": "a" * 64, "training_contract_sha256": "b" * 64,
         "changed_settings": {}, "startup": {"main_entry_utc": "x", "clock": "time.monotonic",
                                             "main_entry_to_attempt_start_seconds": 41.2},
         "input_check": {"record_sha256": E4_RECORD, "input_content_fingerprint": E4_FP, "pins_sha256": APPROVED,
                         "recompute_seconds": 1.1}, "git": {"head": HEAD, "dirty": False}},
        {"event": "epoch_complete", "attempt_id": "a001", "epoch": 1, "manifest_sha256": msha,
         "validation_ap": LEAK_AP, "new_best": best,
         "seconds": {"train": 1800.5, "validation": 120.25, "save": 9.5, "epoch_total": 1931.0},
         "resources": resources, "disk_need": {"remaining_bytes": 5_000_000_000, "already_saved_bytes": 1},
         "resource_stops": []},
        {"event": "attempt_end", "attempt_id": "a001", "status": "stopped_at_epoch_boundary", "last_complete_epoch": 1,
         "process_memory": {"rss_bytes": 1, "rss_high_water_bytes": 11_000_000_000}}]
    (run / "ledger.jsonl").write_text("".join(json.dumps({"utc": "2026-11-10T00:00:00+00:00", **e}) + "\n"
                                              for e in events))
    return run


def ledger(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "ledger.jsonl").read_text().splitlines() if l.strip()]


def set_ledger(run: Path, events: list[dict]) -> None:
    (run / "ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def extract(root: Path, preset: str = "C0", seed: str = "42") -> tuple[int, str]:
    done = subprocess.run([sys.executable, "-I", str(EXTRACT), "--run-root", str(root), "--preset", preset,
                           "--seed", seed], capture_output=True, text=True, check=False)
    return done.returncode, done.stdout + done.stderr


def check(*args: str, cwd: Path | None = None) -> dict:
    done = subprocess.run([sys.executable, "-I", str(CHECK), *args], capture_output=True, text=True, check=False,
                          cwd=cwd)
    try:
        out = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        out = {"ok": None, "problems": [f"no output: {done.stderr[-300:]}"]}
    out["_rc"] = done.returncode
    return out


def phase1(root: Path, text: str, preset: str = "C0", **kw) -> dict:
    path = root / f"extract_{preset}.json"
    path.write_text(text)
    return check("phase1_run", "--extract", str(path), "--preset", preset, "--approved", kw.get("approved", APPROVED),
                 "--head", kw.get("head", HEAD), "--limit-seconds", str(kw.get("limit", 5400)))


def no_leak(text: str) -> bool:
    return str(LEAK_AP)[:8] not in text and str(LEAK_LOSS)[:8] not in text and "/" not in text \
        and "leak_video" not in text and "validation_ap" not in text


def fresh(fn) -> None:
    root = Path(tempfile.mkdtemp(prefix="s19_9_check_test_"))
    try:
        fn(root)
    finally:
        shutil.rmtree(root)


# ---- extract and phase1_run ----------------------------------------------------------------------------------------


def base(root: Path) -> None:
    build(root)
    rc, out = extract(root)
    x = json.loads(out) if rc == 0 else {}
    case("extract:base_complete", rc == 0 and x.get("status") == "epoch_1_complete", out[-300:])
    case("extract:base_no_metric_no_path", no_leak(out), out[-300:])
    r = phase1(root, out)
    case("phase1_run:base", r["ok"] is True and r["_rc"] == 0, r)
fresh(base)


def no_best(root: Path) -> None:
    build(root, best=False)
    rc, out = extract(root)
    r = phase1(root, out)
    case("phase1_run:no_best_update_is_still_complete", rc == 0 and r["ok"] is True, r)
fresh(no_best)


def other_preset(root: Path) -> None:
    build(root, "C2-4")
    rc, out = extract(root, "C2-4")
    case("phase1_run:another_preset_of_the_order", phase1(root, out, "C2-4")["ok"] is True, out[-200:])
    case("phase1_run:extract_of_another_preset_refused", phase1(root, out, "C0")["ok"] is False)
fresh(other_preset)


def extract_stop(name: str, alter, code: str, **kw) -> None:
    def body(root: Path) -> None:
        run = build(root)
        alter(run)
        rc, out = extract(root, kw.get("preset", "C0"), kw.get("seed", "42"))
        x = json.loads(out) if out.strip().startswith("{") else {}
        case(f"extract:{name}", rc == 4 and x.get("failure_code") == code and no_leak(out), out[-300:])
        case(f"phase1_run:{name}_refused", phase1(root, out)["ok"] is False)
    fresh(body)


extract_stop("no_run_directory", lambda run: shutil.rmtree(run), "run_directory_missing")
extract_stop("seed_100_not_phase1", lambda run: None, "preset_or_seed_not_phase1", seed="100")
extract_stop("run_json_identity", lambda run: write_json(run / "run.json", {"schema": "s519-run-v1"}), "run_json_identity")


def tamper_checkpoint(run: Path) -> None:
    (run / "epochs" / "epoch_0001" / "checkpoint.pt").write_bytes(b"changed after the manifest")
extract_stop("checkpoint_changed", tamper_checkpoint, "manifest_file_differs")


def manifest_changed(run: Path) -> None:
    path = run / "manifests" / "epoch_0001_complete.json"
    path.write_text(path.read_text().replace('"created_utc"', '"created_utc" ', 1))
extract_stop("manifest_not_the_ledger_one", manifest_changed, "manifest_hash_differs_from_ledger")


def incomplete_dir(run: Path) -> None:
    (run / "epochs" / "epoch_0001.incomplete_before_a002").mkdir()
extract_stop("an_incomplete_epoch_directory", incomplete_dir, "epoch_directories_not_epoch_1_only")


def second_manifest(run: Path) -> None:
    write_json(run / "manifests" / "epoch_0002_complete.json", {})
extract_stop("a_second_manifest", second_manifest, "manifests_not_epoch_1_only")


def latest_wrong(run: Path) -> None:
    write_json(run / "pointers" / "latest.json", {"epoch": 1, "manifest_sha256": "0" * 64})
extract_stop("latest_pointer", latest_wrong, "pointer_latest")


def unknown_event(run: Path) -> None:
    set_ledger(run, ledger(run) + [{"event": "note", "text": LEAK_PATH}])
extract_stop("unknown_event", unknown_event, "ledger_unknown_event")


def not_new(run: Path) -> None:
    ev = ledger(run)
    ev[0]["mode"] = "restart_before_first_epoch"
    set_ledger(run, ev)
extract_stop("attempt_not_a_new_start", not_new, "attempt_start_not_a_new_epoch_1")


def bad_reason(run: Path) -> None:
    ev = ledger(run)
    ev[1]["resource_stops"] = [LEAK_PATH]
    set_ledger(run, ev)
extract_stop("unknown_resource_stop_reason", bad_reason, "epoch_resource_stops")


def extract_report(name: str, alter, want_status: str, must: str) -> None:
    """The extract reads the record (exit 0) but phase1_run refuses it."""
    def body(root: Path) -> None:
        run = build(root)
        alter(run)
        rc, out = extract(root)
        x = json.loads(out) if rc == 0 else {}
        r = phase1(root, out)
        case(f"extract:{name}", rc == 0 and x.get("status") == want_status and no_leak(out), out[-300:])
        case(f"phase1_run:{name}", r["ok"] is False and any(must in p for p in r.get("problems", [])), r)
    fresh(body)


def stops_p1(run: Path) -> None:   # report 275.2 P1: exit 0, epoch 1 complete, resource_stops not empty
    ev = ledger(run)
    ev[1]["resource_stops"] = ["resource_disk_low"]
    set_ledger(run, ev)
extract_report("resource_stops_at_epoch_1", stops_p1, "epoch_1_complete", "resource_stops")


def missing_resource(run: Path) -> None:
    ev = ledger(run)
    ev[1]["resources"].pop("gpu_peak_reserved_bytes")
    set_ledger(run, ev)
extract_report("a_resource_not_recorded", missing_resource, "epoch_1_complete", "resources_not_all_recorded")


def two_attempts(run: Path) -> None:
    ev = ledger(run)
    first = dict(ev[0], attempt_id="a002")
    set_ledger(run, [ev[0], {"event": "attempt_end", "attempt_id": "a001", "status": "technical_failure",
                             "epoch": 1, "type": "RuntimeError", "code": None}, first, *ev[1:]])
extract_report("two_attempts", two_attempts, "not_one_attempt", "not_complete:not_one_attempt")


def failure(run: Path) -> None:
    ev = ledger(run)
    (run / "stops").mkdir()
    write_json(run / "stops" / "training_stop_a001_DO_NOT_SHARE.json", {"message": LEAK_PATH})
    set_ledger(run, [ev[0], {"event": "attempt_end", "attempt_id": "a001", "status": "technical_failure",
                             "epoch": 1, "type": "OutOfMemoryError", "code": None,
                             "process_memory": {"rss_high_water_bytes": 5}}])
extract_report("technical_failure", failure, "epoch_1_not_completed", "not_complete:epoch_1_not_completed")


def failure_path_code(run: Path) -> None:   # a code that is not a fixed word stops the extract (report 278.2 P1-B)
    ev = ledger(run)
    set_ledger(run, [ev[0], {"event": "attempt_end", "attempt_id": "a001", "status": "technical_failure",
                             "epoch": 1, "type": "S519Error", "code": LEAK_PATH}])
extract_stop("failure_code_not_a_fixed_word", failure_path_code, "attempt_end_malformed")


# ---- report 278.2 P1-B: every shared value checked first; nothing read outside the run directory -----------------


def end_field(field: str, value):
    def alter(run: Path) -> None:
        ev = ledger(run)
        if field == "rss":
            ev[2]["process_memory"]["rss_high_water_bytes"] = value
        else:
            ev[2][field] = value
        set_ledger(run, ev)
    return alter


extract_stop("end_epoch_a_path", end_field("last_complete_epoch", LEAK_PATH), "attempt_end_malformed")
extract_stop("end_memory_a_path", end_field("rss", LEAK_PATH), "attempt_end_malformed")
extract_stop("end_type_a_path", end_field("type", LEAK_PATH), "attempt_end_malformed")


def failure_rss_path(run: Path) -> None:   # also on the path that returns early (not completed)
    ev = ledger(run)
    set_ledger(run, [ev[0], {"event": "attempt_end", "attempt_id": "a001", "status": "technical_failure",
                             "epoch": 1, "type": "RuntimeError", "code": None,
                             "process_memory": {"rss_high_water_bytes": LEAK_PATH}}])
extract_stop("failure_memory_a_path", failure_rss_path, "attempt_end_malformed")


def resource_text(run: Path) -> None:
    ev = ledger(run)
    ev[1]["resources"]["disk_free_bytes"] = LEAK_PATH
    set_ledger(run, ev)
extract_stop("resource_a_path", resource_text, "epoch_resources")


def startup_text(run: Path) -> None:
    ev = ledger(run)
    ev[0]["startup"]["main_entry_to_attempt_start_seconds"] = LEAK_PATH
    set_ledger(run, ev)
extract_stop("startup_a_path", startup_text, "attempt_start_records")


def rewrite_manifest(run: Path, change) -> None:
    """Change the manifest and keep the ledger and the pointers naming it (only the change differs)."""
    path = run / "manifests" / "epoch_0001_complete.json"
    m = json.loads(path.read_text())
    change(m)
    write_json(path, m)
    msha = sha(path)
    ev = ledger(run)
    ev[1]["manifest_sha256"] = msha
    set_ledger(run, ev)
    for name in ("latest", "best"):
        pointer = run / "pointers" / f"{name}.json"
        if pointer.is_file():
            p = json.loads(pointer.read_text())
            p["manifest_sha256"] = msha
            write_json(pointer, p)


def absolute_listed(run: Path) -> None:
    outside = run.parent / "outside.bin"
    outside.write_bytes(b"outside")
    rewrite_manifest(run, lambda m: (m["files"]["permanent"].__setitem__(str(outside), sha(outside)),
                                     m["file_bytes"].__setitem__(str(outside), 7)))
extract_stop("listed_absolute_path", absolute_listed, "path_outside_the_run")


def link_out(run: Path) -> None:
    target = run / "epochs" / "epoch_0001" / "metrics.json"
    outside = run.parent / "outside_metrics.json"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
extract_stop("listed_file_links_out", link_out, "path_outside_the_run")


def run_is_a_link(run: Path) -> None:
    moved = run.parent / "elsewhere"
    run.rename(moved)
    run.symlink_to(moved)
extract_stop("run_directory_is_a_link", run_is_a_link, "run_directory_not_in_the_root")


def ledger_links_out(run: Path) -> None:
    outside = run.parent / "outside_ledger.jsonl"
    outside.write_bytes((run / "ledger.jsonl").read_bytes())
    (run / "ledger.jsonl").unlink()
    (run / "ledger.jsonl").symlink_to(outside)
extract_stop("ledger_links_out", ledger_links_out, "path_outside_the_run")


# ---- report 278.2 P1-C: order, identity, strict integers and booleans ---------------------------------------------


def end_twice(run: Path) -> None:
    ev = ledger(run)
    set_ledger(run, [*ev, ev[2]])
extract_stop("attempt_end_twice", end_twice, "ledger_order")


def end_before_epoch(run: Path) -> None:
    ev = ledger(run)
    set_ledger(run, [ev[0], ev[2], ev[1]])
extract_stop("end_before_epoch_complete", end_before_epoch, "ledger_order")


def start_identity(run: Path) -> None:
    ev = ledger(run)
    ev[0]["active_sha256"] = "e" * 64
    set_ledger(run, ev)
extract_stop("attempt_start_another_active_hash", start_identity, "attempt_start_identity")


extract_stop("manifest_another_contract_hash",
             lambda run: rewrite_manifest(run, lambda m: m.update(training_contract_sha256="e" * 64)), "manifest_identity")
extract_stop("manifest_another_split_manifest",
             lambda run: rewrite_manifest(run, lambda m: m.update(split_manifest_sha256="e" * 64)), "manifest_identity")
extract_stop("manifest_epoch_true", lambda run: rewrite_manifest(run, lambda m: m.update(epoch=True)), "manifest_identity")


def run_seed_float(run: Path) -> None:
    meta = json.loads((run / "run.json").read_text())
    meta["run_seed"] = 42.0
    write_json(run / "run.json", meta)
extract_stop("run_seed_float", run_seed_float, "run_json_identity")


def epoch_float(run: Path) -> None:
    ev = ledger(run)
    ev[1]["epoch"] = 1.0
    set_ledger(run, ev)
extract_stop("epoch_complete_epoch_float", epoch_float, "epoch_complete_records")


def new_best_int(run: Path) -> None:
    ev = ledger(run)
    ev[1]["new_best"] = 1
    set_ledger(run, ev)
extract_stop("new_best_an_integer", new_best_int, "epoch_complete_records")


def latest_epoch_true(run: Path) -> None:
    p = json.loads((run / "pointers" / "latest.json").read_text())
    p["epoch"] = True
    write_json(run / "pointers" / "latest.json", p)
extract_stop("latest_epoch_true", latest_epoch_true, "pointer_latest")


def phase1_alter(name: str, change, must: str, **kw) -> None:
    def body(root: Path) -> None:
        build(root)
        rc, out = extract(root)
        x = json.loads(out)
        change(x)
        r = phase1(root, json.dumps(x), **kw)
        case(f"phase1_run:{name}", r["ok"] is False and any(must in p for p in r.get("problems", [])), r)
    fresh(body)


phase1_alter("another_fingerprint", lambda x: x["input_check"].update(input_content_fingerprint="0" * 64),
             "input_check_not_the_accepted_e4")
phase1_alter("another_record", lambda x: x["input_check"].update(record_sha256="0" * 64), "input_check_not_the_accepted_e4")
phase1_alter("another_pins", lambda x: None, "pins_not_the_approved_digest", approved="9" * 64)
phase1_alter("another_head", lambda x: None, "git_state", head="d" * 40)
phase1_alter("dirty", lambda x: x["git"].update(dirty=True), "git_state")
phase1_alter("another_init_artifact", lambda x: x.update(init_artifact_sha256="1" * 64), "init_artifact")
phase1_alter("over_the_limit", lambda x: None, "seconds", limit=1000)
phase1_alter("parts_over_the_total", lambda x: x["seconds"].update(epoch_total=10.0), "seconds_parts_exceed_the_total")
phase1_alter("a_metric_added", lambda x: x.update(validation_ap=0.5), "extract_keys")
phase1_alter("path_like_value", lambda x: x.update(manifest_sha256=LEAK_PATH), "path_like_string")
phase1_alter("output_dir_elsewhere", lambda x: x.update(output_dir_is_the_run_root=False), "output_dir")
phase1_alter("zero_checkpoint", lambda x: x.update(checkpoint_bytes=0), "sizes_inconsistent")
phase1_alter("seed_as_float", lambda x: x.update(seed=42.0), "identity")


def extract_main_output(root: Path) -> None:
    rc, out = extract(root / "no_such_root")
    case("extract:main_one_line_no_path_on_a_stop", rc == 4 and out.count("\n") == 1 and "/" not in out, out)
fresh(extract_main_output)


# ---- resources, e4_record, the accepted runs ----------------------------------------------------------------------


def resources(root: Path) -> None:
    rec = root / "r.txt"
    for name, text, ok, must in (
            ("enough", "disk_available_bytes=20000000000\nram_total_kib=1000\nram_available_kib=200\n", True, None),
            ("disk_one_byte_short", "disk_available_bytes=19999999999\nram_total_kib=1000\nram_available_kib=900\n",
             False, "disk_below_the_minimum"),
            ("ram_19_percent", "disk_available_bytes=90000000000\nram_total_kib=1000\nram_available_kib=199\n", False,
             "ram_available_below_the_minimum"),
            ("incomplete", "disk_available_bytes=90000000000\n", False, "record_incomplete"),
            ("not_a_number", "disk_available_bytes=9e10\nram_total_kib=1000\nram_available_kib=900\n", False,
             "record_incomplete")):
        rec.write_text(text)
        r = check("resources", "--record", str(rec), "--disk-min", "20000000000", "--ram-min-percent", "20")
        case(f"resources:{name}", r["ok"] is ok and (must is None or any(must in p for p in r["problems"])), r)
fresh(resources)


def e4_record(root: Path) -> None:
    good = {"check": "e4_record", "run": "20261109T200158Z", "record_sha256": E4_RECORD, "matches_summary": True,
            "status": "pass"}
    out = root / "o.json"
    for name, text, ok in (("the_fixed_record", json.dumps(good, sort_keys=True) + "\n", True),
                           ("another_hash", json.dumps({**good, "record_sha256": "0" * 64}) + "\n", False),
                           ("stopped", json.dumps({"check": "e4_record", "run": "20261109T200158Z",
                                                   "status": "stopped", "failure_code": "record_missing"}) + "\n", False),
                           ("two_lines", json.dumps(good) + "\n" + json.dumps(good) + "\n", False)):
        out.write_text(text)
        r = check("e4_record", "--output", str(out))
        case(f"e4_record:{name}", r["ok"] is ok, r)
fresh(e4_record)


def accepted(root: Path) -> None:
    stage5 = Path.cwd()
    acmp = Path("../.tmp/s5_19_verify/acmp_runs/20261108T153030Z/summary.json")
    e4 = Path("../.tmp/s5_19_verify/input_check/20261109T200158Z/summary.json")
    if (stage5 / acmp).is_file() and (stage5 / e4).is_file():
        r = check("acmp_accepted", "--summary", str(acmp), cwd=stage5)
        case("acmp_accepted:the_formal_run_as_it_is", r["ok"] is True, r)
        r = check("e4_accepted", "--summary", str(e4), cwd=stage5)
        case("e4_accepted:the_accepted_run_as_it_is", r["ok"] is True, r)
    else:
        case("accepted_runs:run_from_stage5_with_the_shared_records", False, "run this test from Stage5/")
    # report 278.2 P1-A: the results replaced, the summary kept (its hash still the accepted one)
    if (stage5 / acmp).is_file():
        for name, alter, must in (
                ("a_case_renamed", lambda ids: ids.__setitem__(0, ids[0].split(":")[0] + ":not_in_the_catalog"),
                 "results:unknown:"),
                ("a_case_repeated", lambda ids: ids.__setitem__(1, ids[0]), "results:duplicate:")):
            copy = root / f"{name}" / acmp.parent.name
            shutil.copytree(stage5 / acmp.parent, copy)
            copy.chmod(0o755)
            results = copy / "results.jsonl"
            results.chmod(0o644)
            rows = [json.loads(l) for l in results.read_text().splitlines() if l.strip()]
            ids = [r["id"] for r in rows]
            alter(ids)
            for r, i in zip(rows, ids):
                r["id"] = i
            results.write_text("".join(json.dumps(r) + "\n" for r in rows))
            r = check("acmp_accepted", "--summary", str(copy / "summary.json"), cwd=stage5)
            hash_kept = not any("hash_differs" in p for p in r.get("problems", []))
            case(f"acmp_accepted:{name}_summary_kept", r["ok"] is False and hash_kept
                 and any(must in p for p in r["problems"]) and any("results:missing:" in p for p in r["problems"]), r)
    # a synthetic copy is refused (its hash is not the accepted one)
    for name, src in (("acmp_accepted", acmp), ("e4_accepted", e4)):
        if not (stage5 / src).is_file():
            continue
        copy = root / src.parent.name
        shutil.copytree(stage5 / src.parent, copy)
        copy.chmod(0o755)
        path = copy / "summary.json"
        path.chmod(0o644)
        path.write_text(path.read_text().rstrip("\n") + " \n")
        r = check(name, "--summary", str(path), cwd=stage5)
        case(f"{name}:an_altered_copy_refused", r["ok"] is False and any("hash_differs" in p for p in r["problems"]), r)
fresh(accepted)


def main() -> int:
    failed = [r for r in RESULTS if not r[1]]
    for name, good, detail in RESULTS:
        print(json.dumps({"case": name, "pass": good, **({} if good else {"detail": str(detail)[:600]})},
                         sort_keys=True))
    print(json.dumps({"summary": "s19_9_check_test", "cases": len(RESULTS), "failed": len(failed)}))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
