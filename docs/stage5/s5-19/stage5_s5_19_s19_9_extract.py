"""S5-19 S19-9 phase 1: what may be shared of one logical run after its first epoch (report 274.3, 275.1 K10-2, 275.2).

Standard library only; run by stage5_s5_19_s19_9_run.sh on the machine, never by a chat. It reads, in the PRIVATE run
directory <run root>/s519_<preset>_seed<seed>/, the records the training entry wrote (run.json, ledger.jsonl, the
epoch-1 manifest, the pointers) and hashes the files the manifest names, then prints ONE JSON line with enumerated
fields only:

  completion and integrity  the attempts, the attempt_end status and fixed code, the one complete epoch, the manifest /
                            checkpoint / listed files re-hashed and bound to the epoch_complete record (report 275.2 P3)
  time                      the epoch seconds (train, validation, save, total), the start-up and the check A seconds
  resources                 what the entry recorded at the epoch boundary, its resource_stops (fixed reasons), the disk
                            need it estimated, the sizes of the checkpoint, the evaluation and the run directory
  hashes                    manifest, checkpoint, the input_check record and fingerprint, pins, initial artifact, git

NEVER printed (report 275.1 K10-2, 275.2 P2): train loss, validation AP or loss, any metric, per-video values, paths,
identities, exception text. A record that does not have the expected form stops with a fixed code; nothing of the
record is printed then either.

    Exit 0 = the record was read (its "status" says whether the run completed epoch 1); 4 = stopped with a fixed code.

    python3 -I stage5_s5_19_s19_9_extract.py --run-root <root> --preset <preset> --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

RUN_SCHEMA = "s519-run-v1"
MANIFEST_SCHEMA = "s519-epoch-manifest-v1"
EXTRACT_SCHEMA = "s5_19_phase1_extract_v1"
PRESETS = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")
CHECKPOINT = "epochs/epoch_0001/checkpoint.pt"
SECONDS = ("train", "validation", "save", "epoch_total")
RESOURCES = ("gpu_peak_reserved_bytes", "gpu_peak_allocated_bytes", "gpu_free_bytes", "gpu_total_bytes",
             "ram_total_bytes", "ram_available_bytes", "rss_bytes", "rss_high_water_bytes", "disk_free_bytes",
             "disk_total_bytes")
STOP_REASONS = ("resource_ram_low", "resource_disk_low")
FIXED_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
CLASS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class Stop(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, code: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Stop(code) from None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf")


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _hex(value) -> bool:
    return isinstance(value, str) and bool(HEX64.match(value))


def tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def extract(run_root: Path, preset: str, seed: int) -> dict:
    if preset not in PRESETS or seed != 42:
        raise Stop("preset_or_seed_not_phase1")
    run_id = f"s519_{preset}_seed{seed}"
    run = Path(run_root) / run_id
    if not run.is_dir():
        raise Stop("run_directory_missing")
    out = {"schema": EXTRACT_SCHEMA, "logical_run_id": run_id, "preset": preset, "seed": seed}

    # run.json: the identity the entry wrote at the new start
    meta = _json(run / "run.json", "run_json_unreadable")
    if not isinstance(meta, dict) or meta.get("schema") != RUN_SCHEMA or meta.get("logical_run_id") != run_id \
            or meta.get("preset") != preset or meta.get("run_seed") != seed:
        raise Stop("run_json_identity")
    init = ((meta.get("base") or {}).get("init_artifact") or {}).get("artifact_sha256")
    if not _hex(init):
        raise Stop("run_json_init_artifact")
    settings = meta.get("settings") or {}
    out["output_dir_is_the_run_root"] = settings.get("output_dir") == str(Path(run_root).resolve())
    out["init_artifact_sha256"] = init

    # the ledger: attempts and their events
    try:
        events = [json.loads(line) for line in (run / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    except (OSError, ValueError):
        raise Stop("ledger_unreadable") from None
    if not events or not all(isinstance(e, dict) and isinstance(e.get("event"), str) for e in events):
        raise Stop("ledger_malformed")
    starts = [e for e in events if e["event"] == "attempt_start"]
    ends = [e for e in events if e["event"] == "attempt_end"]
    completes = [e for e in events if e["event"] == "epoch_complete"]
    if {e["event"] for e in events} - {"attempt_start", "attempt_end", "epoch_complete"}:
        raise Stop("ledger_unknown_event")
    out["attempts"] = len(starts)
    out["attempt_ids"] = [e.get("attempt_id") for e in starts]
    if not all(isinstance(a, str) and re.match(r"^a[0-9]{3}$", a) for a in out["attempt_ids"]):
        raise Stop("ledger_attempt_id")
    end = ends[-1] if ends else None
    out["attempt_end"] = None if end is None else {
        "attempt_id": end.get("attempt_id"), "status": end.get("status"),
        "last_complete_epoch": end.get("last_complete_epoch"), "epoch": end.get("epoch"),
        "type": end.get("type") if isinstance(end.get("type"), str) and CLASS_NAME.match(end["type"]) else None,
        "code": end.get("code") if isinstance(end.get("code"), str) and FIXED_CODE.match(end["code"]) else None,
        "rss_high_water_bytes": (end.get("process_memory") or {}).get("rss_high_water_bytes")}
    if end is not None and not (isinstance(end.get("status"), str) and FIXED_CODE.match(end["status"])):
        raise Stop("ledger_attempt_end_status")
    out["stop_records"] = sum(1 for p in (run / "stops").iterdir() if p.name.startswith("training_stop_")) \
        if (run / "stops").is_dir() else 0
    if len(starts) != 1:
        out["status"] = "not_one_attempt"
        return out
    start = starts[0]
    ic = start.get("input_check") or {}
    git = start.get("git") or {}
    startup = (start.get("startup") or {}).get("main_entry_to_attempt_start_seconds")
    if not (start.get("mode") == "new" and start.get("next_epoch") == 1 and start.get("stop_after_epoch") == 1
            and start.get("resumed_from_epoch") is None):
        raise Stop("attempt_start_not_a_new_epoch_1")
    if not (_hex(ic.get("record_sha256")) and _hex(ic.get("input_content_fingerprint")) and _hex(ic.get("pins_sha256"))
            and _number(ic.get("recompute_seconds")) and _number(startup)):
        raise Stop("attempt_start_records")
    if not (git.get("head") is None or (isinstance(git.get("head"), str) and HEX40.match(git["head"]))) \
            or git.get("dirty") not in (True, False, None):
        raise Stop("attempt_start_git")
    out["input_check"] = {k: ic[k] for k in ("record_sha256", "input_content_fingerprint", "pins_sha256",
                                             "recompute_seconds")}
    out["startup_seconds"] = startup
    out["git"] = {"head": git.get("head"), "dirty": git.get("dirty")}
    if end is None or end.get("status") != "stopped_at_epoch_boundary":
        out["status"] = "epoch_1_not_completed"
        return out

    # the one complete epoch, bound to its manifest and its files (report 275.2 P3)
    if len(completes) != 1 or completes[0].get("epoch") != 1 or completes[0].get("attempt_id") != start["attempt_id"] \
            or end.get("attempt_id") != start["attempt_id"] or end.get("last_complete_epoch") != 1:
        raise Stop("epoch_complete_records")
    done = completes[0]
    seconds = done.get("seconds") or {}
    resources = done.get("resources") or {}
    need = (done.get("disk_need") or {}).get("remaining_bytes")
    stops = done.get("resource_stops")
    if not all(_number(seconds.get(k)) for k in SECONDS):
        raise Stop("epoch_seconds")
    if set(resources) - set(RESOURCES) or not all(resources.get(k) is None or _count(resources.get(k))
                                                  for k in RESOURCES):
        raise Stop("epoch_resources")
    if not isinstance(stops, list) or not all(s in STOP_REASONS for s in stops) or not _count(need):
        raise Stop("epoch_resource_stops")
    manifests = sorted(p.name for p in (run / "manifests").iterdir()) if (run / "manifests").is_dir() else []
    if manifests != ["epoch_0001_complete.json"]:
        raise Stop("manifests_not_epoch_1_only")
    manifest_path = run / "manifests" / "epoch_0001_complete.json"
    manifest_sha = sha256(manifest_path)
    if manifest_sha != done.get("manifest_sha256"):
        raise Stop("manifest_hash_differs_from_ledger")
    manifest = _json(manifest_path, "manifest_unreadable")
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("epoch") != 1 \
            or manifest.get("attempt_id") != start["attempt_id"] or manifest.get("logical_run_id") != run_id \
            or manifest.get("preset") != preset or manifest.get("run_seed") != seed \
            or manifest.get("previous_manifest_sha256") is not None:
        raise Stop("manifest_identity")
    ck = manifest.get("checkpoint") or {}
    files = manifest.get("files") or {}
    listed = {**(files.get("permanent") or {}), **(files.get("prunable") or {})}
    if ck.get("path") != CHECKPOINT or listed.get(CHECKPOINT) != ck.get("sha256") or not _hex(ck.get("sha256")):
        raise Stop("manifest_checkpoint")
    for relative, digest in listed.items():
        path = run / relative
        if ".." in Path(relative).parts or not path.is_file() or sha256(path) != digest:
            raise Stop("manifest_file_differs")
    sizes = manifest.get("file_bytes") or {}
    if set(sizes) != set(listed) or not all(_count(v) and v == (run / k).stat().st_size for k, v in sizes.items()):
        raise Stop("manifest_file_bytes")
    epochs = sorted(p.name for p in (run / "epochs").iterdir())
    if epochs != ["epoch_0001"]:
        raise Stop("epoch_directories_not_epoch_1_only")
    latest = _json(run / "pointers" / "latest.json", "pointer_unreadable")
    if latest != {"epoch": 1, "manifest_sha256": manifest_sha}:
        raise Stop("pointer_latest")
    best_update = manifest.get("best_update")
    if best_update not in (True, False) or done.get("new_best") is not best_update:
        raise Stop("manifest_best_update")
    if best_update:
        best = _json(run / "pointers" / "best.json", "pointer_unreadable")
        if not isinstance(best, dict) or best.get("epoch") != 1 or best.get("manifest_sha256") != manifest_sha:
            raise Stop("pointer_best")
    evaluation = sum(v for k, v in sizes.items() if "/evaluation/" in k)
    out.update(status="epoch_1_complete", epoch=1, manifest_sha256=manifest_sha, checkpoint_sha256=ck["sha256"],
               files_listed=len(listed), new_best=best_update,
               seconds={k: seconds[k] for k in SECONDS}, resources={k: resources.get(k) for k in RESOURCES},
               resource_stops=list(stops), disk_need_remaining_bytes=need, checkpoint_bytes=sizes[CHECKPOINT],
               evaluation_bytes=evaluation, run_dir_bytes=tree_bytes(run))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-root", default="")
    parser.add_argument("--preset", default="")
    parser.add_argument("--seed", default="")
    try:
        a = parser.parse_known_args(argv)[0]
        seed = int(a.seed) if re.match(r"^[0-9]{1,3}$", a.seed) else -1
    except SystemExit:
        a, seed = None, -1
    preset = a.preset if a is not None and a.preset in PRESETS else None
    try:
        if a is None or not a.run_root:
            raise Stop("arguments")
        out, rc = extract(Path(a.run_root), a.preset, seed), 0
    except Stop as stop:
        out, rc = {"schema": EXTRACT_SCHEMA, "preset": preset, "status": "stopped", "failure_code": stop.code}, 4
    except BaseException:  # noqa: BLE001 - no path or exception text may reach the output
        out, rc = {"schema": EXTRACT_SCHEMA, "preset": preset, "status": "stopped", "failure_code": "extract_failed"}, 4
    print(json.dumps(out, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
