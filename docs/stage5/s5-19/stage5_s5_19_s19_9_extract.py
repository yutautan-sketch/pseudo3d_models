"""S5-19 S19-9 phase 1: what may be shared of one logical run after its first epoch (report 274.3, 275.1 K10-2, 275.2,
278.2 P1-B, P1-C).

Standard library only; run by stage5_s5_19_s19_9_run.sh on the machine, never by a chat. It reads, in the PRIVATE run
directory <run root>/s519_<preset>_seed<seed>/, the records the training entry wrote (run.json, ledger.jsonl, the
epoch-1 manifest, the pointers) and hashes the files the manifest names, then prints ONE JSON line with enumerated
fields only: completion and integrity, time, resources and sizes, hashes.

Every value that reaches the output is checked first: a strict integer, a strict boolean, a finite number, a 64- or
40-digit hash, or one of the fixed words; a record that does not hold such a value stops with a fixed code, and then
nothing of the record is printed (report 278.2 P1-B). Every file is read only after it resolves inside the run
directory (no absolute path, no `..`, no symbolic link that leads out of it), and the run directory itself must be a
directory of the run root, not a link elsewhere.

A complete epoch 1 (report 278.2 P1-C) is one attempt a001 whose ledger is exactly attempt_start -> epoch_complete ->
attempt_end in this order, a new start of epoch 1 that stopped at the epoch boundary; run.json, attempt_start and the
manifest name the same identity (active and training-contract hashes; the manifest also the split manifest); the
manifest is the one the ledger names, its files hash as listed and have the listed sizes, and the pointers name it.
The checkpoint is bound by its file hash and the manifest's epoch; it is not deserialized here.

NEVER printed (report 275.1 K10-2, 275.2 P2): train loss, validation AP or loss, any metric, per-video values, paths,
identities, exception text.

    Exit 0 = the record was read (its "status" says whether the run completed epoch 1); 4 = stopped with a fixed code.

    python3 -I stage5_s5_19_s19_9_extract.py --run-root <root> --preset <preset> --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path

RUN_SCHEMA = "s519-run-v1"
MANIFEST_SCHEMA = "s519-epoch-manifest-v1"
SEED = 42   # report 356: seed 42 here; stage5_s5_19_formal_check.py sets 100 or 200 on its own loaded copy
EXTRACT_SCHEMA = "s5_19_phase1_extract_v1"
PRESETS = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")
CHECKPOINT = "epochs/epoch_0001/checkpoint.pt"
SECONDS = ("train", "validation", "save", "epoch_total")
RESOURCES = ("gpu_peak_reserved_bytes", "gpu_peak_allocated_bytes", "gpu_free_bytes", "gpu_total_bytes",
             "ram_total_bytes", "ram_available_bytes", "rss_bytes", "rss_high_water_bytes", "disk_free_bytes",
             "disk_total_bytes")
STOP_REASONS = ("resource_ram_low", "resource_disk_low")
IDENTITY = ("active_sha256", "training_contract_sha256")
FIXED_WORD = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
CLASS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
ATTEMPT = re.compile(r"^a[0-9]{3}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class Stop(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# ---- strict values -------------------------------------------------------------------------------------------------


def is_int(value, want: int | None = None) -> bool:
    return type(value) is int and value >= 0 and (want is None or value == want)


def is_bool(value) -> bool:
    return type(value) is bool


def is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def is_hex(value) -> bool:
    return isinstance(value, str) and bool(HEX64.match(value))


def word(value, pattern=FIXED_WORD) -> bool:
    return isinstance(value, str) and bool(pattern.match(value))


def int_or_none(value) -> bool:
    return value is None or is_int(value)


# ---- reading inside the run ----------------------------------------------------------------------------------------


class Run:
    def __init__(self, run_root: Path, run_id: str) -> None:
        root = Path(run_root)
        path = root / run_id
        if not path.exists() and not path.is_symlink():
            raise Stop("run_directory_missing")
        if path.is_symlink() or not path.is_dir() or path.resolve() != root.resolve() / run_id:
            raise Stop("run_directory_not_in_the_root")
        self.root = path
        self.real = path.resolve()

    def inside(self, relative: str | Path) -> Path:
        """The file `relative` names, after it resolves inside the run directory (else a stop)."""
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise Stop("path_outside_the_run")
        path = self.root / rel
        try:
            real = path.resolve(strict=True)
        except (OSError, RuntimeError):
            raise Stop("path_missing") from None
        if real != self.real and self.real not in real.parents:
            raise Stop("path_outside_the_run")
        return path

    def json(self, relative: str, code: str):
        path = self.inside(relative)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise Stop(code) from None

    def sha256(self, relative: str) -> str:
        path = self.inside(relative)
        if not path.is_file():
            raise Stop("path_not_a_file")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def names(self, relative: str) -> list[str]:
        path = self.root / relative
        if not path.exists() and not path.is_symlink():
            return []
        path = self.inside(relative)
        if not path.is_dir():
            raise Stop("path_not_a_directory")
        return sorted(p.name for p in path.iterdir())

    def bytes(self) -> int:
        """The size of the run directory: regular files only, no link followed."""
        total = 0
        for base, dirs, files in os.walk(self.root, followlinks=False):
            for name in files:
                info = os.lstat(os.path.join(base, name))
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
        return total


# ---- the extract ---------------------------------------------------------------------------------------------------


def _attempt_end(end: dict) -> dict:
    """The shareable part of an attempt_end, every value checked (a stop otherwise)."""
    memory = end.get("process_memory")
    rss = memory.get("rss_high_water_bytes") if isinstance(memory, dict) else None
    out = {"attempt_id": end.get("attempt_id"), "status": end.get("status"),
           "last_complete_epoch": end.get("last_complete_epoch"), "epoch": end.get("epoch"),
           "type": end.get("type"), "code": end.get("code"), "rss_high_water_bytes": rss}
    if not (word(out["attempt_id"], ATTEMPT) and word(out["status"]) and int_or_none(out["last_complete_epoch"])
            and int_or_none(out["epoch"]) and (out["type"] is None or word(out["type"], CLASS_NAME))
            and (out["code"] is None or word(out["code"])) and int_or_none(rss)):
        raise Stop("attempt_end_malformed")
    return out


def extract(run_root: Path, preset: str, seed: int) -> dict:
    if preset not in PRESETS or not is_int(seed, SEED):
        raise Stop("preset_or_seed_not_phase1")
    run_id = f"s519_{preset}_seed{seed}"
    run = Run(Path(run_root), run_id)
    out = {"schema": EXTRACT_SCHEMA, "logical_run_id": run_id, "preset": preset, "seed": seed}

    meta = run.json("run.json", "run_json_unreadable")
    if not isinstance(meta, dict) or meta.get("schema") != RUN_SCHEMA or meta.get("logical_run_id") != run_id \
            or meta.get("preset") != preset or not is_int(meta.get("run_seed"), seed) \
            or not all(is_hex(meta.get(k)) for k in (*IDENTITY, "split_manifest_sha256")):
        raise Stop("run_json_identity")
    init = ((meta.get("base") or {}).get("init_artifact") or {}).get("artifact_sha256") \
        if isinstance(meta.get("base"), dict) and isinstance(meta["base"].get("init_artifact"), dict) else None
    if not is_hex(init):
        raise Stop("run_json_init_artifact")
    settings = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
    out["output_dir_is_the_run_root"] = settings.get("output_dir") == str(Path(run_root).resolve())
    out["init_artifact_sha256"] = init

    try:
        text = run.inside("ledger.jsonl").read_text(encoding="utf-8")
        events = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (OSError, ValueError):
        raise Stop("ledger_unreadable") from None
    if not events or not all(isinstance(e, dict) and e.get("event") in ("attempt_start", "epoch_complete",
                                                                       "attempt_end") for e in events):
        raise Stop("ledger_unknown_event")
    kinds = [e["event"] for e in events]
    starts = [e for e in events if e["event"] == "attempt_start"]
    ends = [e for e in events if e["event"] == "attempt_end"]
    if not all(word(e.get("attempt_id"), ATTEMPT) for e in events):
        raise Stop("ledger_attempt_id")
    out["attempts"] = len(starts)
    out["attempt_ids"] = [e["attempt_id"] for e in starts]
    out["attempt_end"] = _attempt_end(ends[-1]) if ends else None
    stops = run.names("stops")
    out["stop_records"] = sum(1 for name in stops if name.startswith("training_stop_"))
    if len(starts) != 1:
        out["status"] = "not_one_attempt"
        return out
    start = starts[0]
    ic = start.get("input_check") if isinstance(start.get("input_check"), dict) else {}
    git = start.get("git") if isinstance(start.get("git"), dict) else {}
    startup = start.get("startup", {}).get("main_entry_to_attempt_start_seconds") \
        if isinstance(start.get("startup"), dict) else None
    if not (start.get("attempt_id") == "a001" and start.get("mode") == "new" and is_int(start.get("next_epoch"), 1)
            and is_int(start.get("stop_after_epoch"), 1) and start.get("resumed_from_epoch") is None):
        raise Stop("attempt_start_not_a_new_epoch_1")
    if any(start.get(k) != meta[k] for k in IDENTITY):
        raise Stop("attempt_start_identity")
    if not (is_hex(ic.get("record_sha256")) and is_hex(ic.get("input_content_fingerprint"))
            and is_hex(ic.get("pins_sha256")) and is_number(ic.get("recompute_seconds")) and is_number(startup)):
        raise Stop("attempt_start_records")
    if not ((git.get("head") is None or word(git.get("head"), HEX40)) and (git.get("dirty") is None
                                                                            or is_bool(git.get("dirty")))):
        raise Stop("attempt_start_git")
    out["input_check"] = {k: ic[k] for k in ("record_sha256", "input_content_fingerprint", "pins_sha256",
                                             "recompute_seconds")}
    out["startup_seconds"] = startup
    out["git"] = {"head": git.get("head"), "dirty": git.get("dirty")}
    end = out["attempt_end"]
    if end is None or end["status"] != "stopped_at_epoch_boundary":
        if len(ends) > 1 or kinds[0] != "attempt_start" or (ends and kinds[-1] != "attempt_end"):
            raise Stop("ledger_order")
        out["status"] = "epoch_1_not_completed"
        return out

    # the complete epoch 1: exactly start -> epoch_complete -> end of a001 (report 278.2 P1-C)
    if kinds != ["attempt_start", "epoch_complete", "attempt_end"] \
            or any(e["attempt_id"] != "a001" for e in events):
        raise Stop("ledger_order")
    done = events[1]
    if not (is_int(done.get("epoch"), 1) and is_int(end["last_complete_epoch"], 1) and end["epoch"] is None
            and end["type"] is None and end["code"] is None):
        raise Stop("epoch_complete_records")
    seconds = done.get("seconds") if isinstance(done.get("seconds"), dict) else {}
    resources = done.get("resources") if isinstance(done.get("resources"), dict) else {}
    need = done.get("disk_need", {}).get("remaining_bytes") if isinstance(done.get("disk_need"), dict) else None
    reasons = done.get("resource_stops")
    if set(seconds) != set(SECONDS) or not all(is_number(seconds[k]) for k in SECONDS):
        raise Stop("epoch_seconds")
    if set(resources) - set(RESOURCES) or not all(int_or_none(resources.get(k)) for k in RESOURCES):
        raise Stop("epoch_resources")
    if not isinstance(reasons, list) or not all(r in STOP_REASONS for r in reasons) or not is_int(need):
        raise Stop("epoch_resource_stops")
    if not is_bool(done.get("new_best")) or not is_hex(done.get("manifest_sha256")):
        raise Stop("epoch_complete_records")
    if run.names("manifests") != ["epoch_0001_complete.json"]:
        raise Stop("manifests_not_epoch_1_only")
    manifest_sha = run.sha256("manifests/epoch_0001_complete.json")
    if manifest_sha != done["manifest_sha256"]:
        raise Stop("manifest_hash_differs_from_ledger")
    manifest = run.json("manifests/epoch_0001_complete.json", "manifest_unreadable")
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA or not is_int(manifest.get("epoch"), 1) \
            or manifest.get("attempt_id") != "a001" or manifest.get("logical_run_id") != run_id \
            or manifest.get("preset") != preset or not is_int(manifest.get("run_seed"), seed) \
            or manifest.get("previous_manifest_sha256") is not None \
            or any(manifest.get(k) != meta[k] for k in (*IDENTITY, "split_manifest_sha256")):
        raise Stop("manifest_identity")
    ck = manifest.get("checkpoint") if isinstance(manifest.get("checkpoint"), dict) else {}
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    permanent, prunable = files.get("permanent"), files.get("prunable")
    if not isinstance(permanent, dict) or not isinstance(prunable, dict) or set(permanent) & set(prunable):
        raise Stop("manifest_files")
    listed = {**permanent, **prunable}
    if ck.get("path") != CHECKPOINT or not is_hex(ck.get("sha256")) or permanent.get(CHECKPOINT) != ck["sha256"]:
        raise Stop("manifest_checkpoint")
    for relative, digest in listed.items():
        if not isinstance(relative, str) or not is_hex(digest) or run.sha256(relative) != digest:
            raise Stop("manifest_file_differs")
    sizes = manifest.get("file_bytes")
    if not isinstance(sizes, dict) or set(sizes) != set(listed) \
            or not all(is_int(v) and v == run.inside(k).stat().st_size for k, v in sizes.items()):
        raise Stop("manifest_file_bytes")
    best_update = manifest.get("best_update")
    if not is_bool(best_update) or done["new_best"] is not best_update:
        raise Stop("manifest_best_update")
    if run.names("epochs") != ["epoch_0001"]:
        raise Stop("epoch_directories_not_epoch_1_only")
    latest = run.json("pointers/latest.json", "pointer_unreadable")
    if not (isinstance(latest, dict) and set(latest) == {"epoch", "manifest_sha256"} and is_int(latest["epoch"], 1)
            and latest["manifest_sha256"] == manifest_sha):
        raise Stop("pointer_latest")
    if best_update:
        best = run.json("pointers/best.json", "pointer_unreadable")
        if not isinstance(best, dict) or not is_int(best.get("epoch"), 1) or best.get("manifest_sha256") != manifest_sha:
            raise Stop("pointer_best")
    elif run.names("pointers") != ["latest.json"]:
        raise Stop("pointer_best")
    evaluation = sum(v for k, v in sizes.items() if "/evaluation/" in k)
    out.update(status="epoch_1_complete", epoch=1, manifest_sha256=manifest_sha, checkpoint_sha256=ck["sha256"],
               files_listed=len(listed), new_best=best_update,
               seconds={k: seconds[k] for k in SECONDS}, resources={k: resources.get(k) for k in RESOURCES},
               resource_stops=list(reasons), disk_need_remaining_bytes=need, checkpoint_bytes=sizes[CHECKPOINT],
               evaluation_bytes=evaluation, run_dir_bytes=run.bytes())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-root", default="")
    parser.add_argument("--preset", default="")
    parser.add_argument("--seed", default="")
    try:
        a = parser.parse_known_args(argv)[0]
    except SystemExit:
        a = None
    preset = a.preset if a is not None and a.preset in PRESETS else None
    try:
        if a is None or not a.run_root or not re.match(r"^[0-9]{1,3}$", a.seed):
            raise Stop("arguments")
        out, rc = extract(Path(a.run_root), a.preset, int(a.seed)), 0
    except Stop as stop:
        out, rc = {"schema": EXTRACT_SCHEMA, "preset": preset, "status": "stopped", "failure_code": stop.code}, 4
    except BaseException:  # noqa: BLE001 - no path or exception text may reach the output
        out, rc = {"schema": EXTRACT_SCHEMA, "preset": preset, "status": "stopped", "failure_code": "extract_failed"}, 4
    print(json.dumps(out, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
