"""S5-19 S19-9 phase 2: what may be shared of one logical run after its resume to epoch 20 (report 284.4).

Standard library only; run by stage5_s5_19_s19_9_phase2_run.sh on the machine, never by a chat. The reading rules of
the phase-1 extract are reused unchanged (stage5_s5_19_s19_9_extract.py, loaded by path): every value checked before it
is printed, every file resolved inside the run directory, a fixed code and nothing of the record on a stop.

A complete phase 2 is, in the PRIVATE run directory:
  ledger      exactly: a001 attempt_start / epoch_complete 1 / attempt_end stopped_at_epoch_boundary (phase 1), then a002
              attempt_start (resume of epoch 2, stop after 20, resumed from 1, no changed setting) / epoch_complete 2..20
              in order / run_complete / attempt_end completed at 20; the identity hashes of run.json in both starts
  manifests   epochs 1..20, each the one its epoch_complete names, chained by the previous manifest's hash, of the run's
              identity and of its attempt; every permanent file present with its hash and size; every prunable file
              present with its hash, or removed under a retention record that names a later, strictly better best of
              the same files (as stage5.s519.run_state.verify_run); the current best never pruned; the fixed epochs
              5, 10, 20 with their evaluation as permanent files and nothing prunable
  best        best_update follows the AP sequence (finite, strictly larger); the best pointer names the last update,
              latest names epoch 20; aux_best.json equals what Policy 6.3 selects from the 20 APs (largest, earliest on a
              tie) and is the file run_complete names; no pointer was repaired
  directory   epochs/ holds epoch_0001..epoch_0020 only (no incomplete epoch set aside), no stop record
  evaluation  (report 288.2 P2-R1) each fixed epoch's evaluation, and a provisional best's that is kept, against the
              evaluation contract of the fixed source: provenance of this run, attempt, preset, seed, epoch and
              checkpoint hash, its label and collection (validation + train_sanity at a fixed epoch, validation only
              otherwise), window 16/8/tail, 18 validation and 3 train_sanity videos each predicted or empty, the
              artifacts, coverage and predictions named and present, and nothing else in the directory

The APs are read here, privately, only for these checks. NEVER printed (report 275.1 K10-2, 284.4): an AP, a loss, the
best epoch, which epochs updated the best, how many were pruned, a path, an identity, exception text. Printed: the
completion, the attempts, per epoch its seconds, resources, resource_stops, disk need, the checkpoint size and the
manifest and checkpoint hashes, whether it is a fixed epoch; for a002 its start-up and check-A times, its input_check and
git; the finalisation time, aux status and hash; the run directory size.

    Exit 0 = the record was read (its "status" says whether phase 2 completed); 4 = stopped with a fixed code.

    python3 -I stage5_s5_19_s19_9_phase2_extract.py --run-root <root> --preset <preset> --seed 42
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s19_9_extract", _HERE / "stage5_s5_19_s19_9_extract.py")
p1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p1)
Stop, Run = p1.Stop, p1.Run
is_int, is_bool, is_number, is_hex, word, int_or_none = p1.is_int, p1.is_bool, p1.is_number, p1.is_hex, p1.word, p1.int_or_none

SEED = 42   # report 356: seed 42 here; stage5_s5_19_formal_check.py sets 100 or 200 on its own loaded copy
EXTRACT_SCHEMA = "s5_19_phase2_extract_v1"
TOTAL, FIXED = 20, (5, 10, 20)
EVENTS = ("attempt_start", "epoch_complete", "attempt_end", "run_complete")
RETENTION_KEYS = {"utc", "attempt_id", "epoch", "reason", "superseded_by_epoch", "superseded_by_manifest_sha256", "files"}
AUX_KEYS_SELECTED = {"status", "epoch", "ap", "manifest_sha256", "label", "alias_of_fixed_epoch", "evaluation_label"}
# the evaluation contract of the fixed source (stage5/s519/records.py writes it, stage5/s519/evaluation_records.py
# verify_evaluation_directory reads it; restated here with the standard library only, report 288.2 P2-R1)
EVAL_SCHEMA = "stage5_s5_19_evaluation_provenance_v1"
EVAL_PROVENANCE, EVAL_COVERAGE = "evaluation_provenance.json", "artifact_coverage_DO_NOT_SHARE.json"
EVAL_ARTIFACTS = ("summary.json", "h5_metrics.csv", "window_metrics.csv")
EVAL_WINDOW = {"size": 16, "stride": 8, "include_tail": True}
SPLIT_VIDEOS = {"validation": 18, "train_sanity": 3}
IDENTITY = p1.IDENTITY


def _utc(value) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise Stop("ledger_time") from None


def _epoch_record(done: dict) -> dict:
    """The shareable part of one epoch_complete, every value checked."""
    seconds = done.get("seconds") if isinstance(done.get("seconds"), dict) else {}
    resources = done.get("resources") if isinstance(done.get("resources"), dict) else {}
    need = done.get("disk_need", {}).get("remaining_bytes") if isinstance(done.get("disk_need"), dict) else None
    reasons = done.get("resource_stops")
    if set(seconds) != set(p1.SECONDS) or not all(is_number(seconds[k]) for k in p1.SECONDS):
        raise Stop("epoch_seconds")
    if set(resources) - set(p1.RESOURCES) or not all(int_or_none(resources.get(k)) for k in p1.RESOURCES):
        raise Stop("epoch_resources")
    if not isinstance(reasons, list) or not all(r in p1.STOP_REASONS for r in reasons) or not is_int(need):
        raise Stop("epoch_resource_stops")
    if not is_hex(done.get("manifest_sha256")) or not is_bool(done.get("new_best")):
        raise Stop("epoch_complete_records")
    return {"seconds": {k: seconds[k] for k in p1.SECONDS}, "resources": {k: resources.get(k) for k in p1.RESOURCES},
            "resource_stops": list(reasons), "disk_need_remaining_bytes": need}


def _start(start: dict, meta: dict, *, attempt: str, mode: str, next_epoch: int, stop_after: int, resumed_from) -> dict:
    ic = start.get("input_check") if isinstance(start.get("input_check"), dict) else {}
    git = start.get("git") if isinstance(start.get("git"), dict) else {}
    startup = start.get("startup", {}).get("main_entry_to_attempt_start_seconds") \
        if isinstance(start.get("startup"), dict) else None
    resumed = start.get("resumed_from_epoch")
    if not (start.get("attempt_id") == attempt and start.get("mode") == mode and is_int(start.get("next_epoch"), next_epoch)
            and is_int(start.get("stop_after_epoch"), stop_after)
            and (resumed is None if resumed_from is None else is_int(resumed, resumed_from))):
        raise Stop(f"attempt_start_{attempt}")
    if any(start.get(k) != meta[k] for k in IDENTITY):
        raise Stop("attempt_start_identity")
    if start.get("changed_settings") not in ({}, None) or (attempt == "a002" and start.get("changed_settings") != {}):
        raise Stop("attempt_start_changed_settings")
    if not (is_hex(ic.get("record_sha256")) and is_hex(ic.get("input_content_fingerprint"))
            and is_hex(ic.get("pins_sha256")) and is_number(ic.get("recompute_seconds")) and is_number(startup)):
        raise Stop("attempt_start_records")
    if not ((git.get("head") is None or word(git.get("head"), p1.HEX40)) and (git.get("dirty") is None
                                                                               or is_bool(git.get("dirty")))):
        raise Stop("attempt_start_git")
    return {"input_check": {k: ic[k] for k in ("record_sha256", "input_content_fingerprint", "pins_sha256",
                                               "recompute_seconds")},
            "startup_seconds": startup, "git": {"head": git.get("head"), "dirty": git.get("dirty")}}


def _evaluation(run, epoch: int, listed: dict, *, preset: str, seed: int, attempt: str, checkpoint_sha256: str,
                meta: dict, run_id: str) -> None:
    """The evaluation directory of one epoch against the evaluation contract (report 288.2 P2-R1): a fixed epoch holds
    validation + train_sanity under its fixed label, a provisional best validation only under its _best label; the
    record names this run, attempt, preset, seed, epoch and checkpoint; its artifacts, coverage and predictions are the
    files it names and the files on disk, which are exactly the manifest's evaluation files. Read privately; a stop
    names the first failing part only."""
    fixed = epoch in FIXED
    label = f"{preset}_s{seed:03d}_e{epoch:02d}" + ("" if fixed else "_best")
    collection = "validation+train_sanity" if fixed else "validation"
    splits = {"validation", "train_sanity"} if fixed else {"validation"}
    base = f"epochs/epoch_{epoch:04d}/evaluation"
    root = run.inside(base)
    on_disk = set()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise Stop("path_outside_the_run")
        if path.is_file():
            on_disk.add(str(path.relative_to(run.root)))
    if on_disk != {k for k in listed if k.startswith(base + "/")}:
        raise Stop("evaluation_files_not_the_manifest_ones")
    rec = run.json(f"{base}/{EVAL_PROVENANCE}", "evaluation_provenance_unreadable")
    if not isinstance(rec, dict) or rec.get("schema") != EVAL_SCHEMA or rec.get("generation") != "training_retained" \
            or rec.get("producer") != "train_stage5_s5_19" or rec.get("label") != label \
            or rec.get("collection") != collection:
        raise Stop("evaluation_label_or_collection")
    r = rec.get("run") if isinstance(rec.get("run"), dict) else {}
    if r.get("logical_run_id") != run_id or r.get("attempt_id") != attempt or r.get("preset") != preset \
            or not is_int(r.get("run_seed"), seed) or any(r.get(k) != meta[k] for k in IDENTITY) \
            or rec.get("split_manifest_sha256") != meta["split_manifest_sha256"]:
        raise Stop("evaluation_run")
    ck = rec.get("checkpoint") if isinstance(rec.get("checkpoint"), dict) else {}
    if not is_int(ck.get("epoch"), epoch) or ck.get("sha256") != checkpoint_sha256 or ck.get("file_name") != "checkpoint.pt":
        raise Stop("evaluation_checkpoint")
    if rec.get("window") != EVAL_WINDOW:
        raise Stop("evaluation_window")
    artifacts = rec.get("artifacts_sha256") if isinstance(rec.get("artifacts_sha256"), dict) else {}
    if set(artifacts) != set(EVAL_ARTIFACTS) or any(run.sha256(f"{base}/{n}") != d for n, d in artifacts.items()):
        raise Stop("evaluation_artifacts")
    if rec.get("coverage_sha256") != run.sha256(f"{base}/{EVAL_COVERAGE}"):
        raise Stop("evaluation_coverage")
    videos = rec.get("videos") if isinstance(rec.get("videos"), dict) else {}
    if set(videos) != splits:
        raise Stop("evaluation_videos")
    for split in splits:
        v = videos[split] if isinstance(videos[split], dict) else {}
        names = v.get("empty_video_names")
        if not (is_int(v.get("listed"), SPLIT_VIDEOS[split]) and is_int(v.get("predicted")) and is_int(v.get("empty"))
                and v["predicted"] + v["empty"] == v["listed"] and isinstance(names, list) and len(names) == v["empty"]):
            raise Stop("evaluation_videos")
    roles = rec.get("roles") if isinstance(rec.get("roles"), dict) else {}
    val = roles.get("validation") if isinstance(roles.get("validation"), dict) else {}
    sanity = roles.get("train_sanity")
    if not is_int(val.get("n_videos"), SPLIT_VIDEOS["validation"]) or not is_hex(val.get("identity_sha256")):
        raise Stop("evaluation_roles")
    if fixed:
        if not (isinstance(sanity, dict) and is_int(sanity.get("n_videos"), SPLIT_VIDEOS["train_sanity"])
                and is_hex(sanity.get("list_file_sha256"))):
            raise Stop("evaluation_roles")
    elif sanity is not None:
        raise Stop("evaluation_roles")
    predictions = rec.get("predictions_sha256") if isinstance(rec.get("predictions_sha256"), dict) else {}
    npz = {k[len(base) + 1:] for k in on_disk if k.startswith(f"{base}/predictions/")}
    if set(predictions) != npz:
        raise Stop("evaluation_predictions")
    for name, digest in predictions.items():
        parts = Path(name).parts
        if len(parts) != 3 or parts[0] != "predictions" or parts[1] not in splits or not parts[2].endswith(".npz") \
                or run.sha256(f"{base}/{name}") != digest:
            raise Stop("evaluation_predictions")
    for split in splits:
        if sum(1 for name in predictions if Path(name).parts[1] == split) != videos[split]["predicted"]:
            raise Stop("evaluation_predictions")
    coverage = run.json(f"{base}/{EVAL_COVERAGE}", "evaluation_coverage")
    entries = coverage.get("entries") if isinstance(coverage, dict) else None
    want_ids = sum(SPLIT_VIDEOS[sp] for sp in splits)
    if not isinstance(entries, list) or sorted(str(e.get("artifact_name")) for e in entries if isinstance(e, dict)) \
            != sorted(EVAL_ARTIFACTS) or not all(e.get("sha256") == artifacts.get(e.get("artifact_name"))
                                                 and isinstance(e.get("video_identities"), list)
                                                 and len(set(map(str, e["video_identities"]))) == want_ids
                                                 for e in entries):
        raise Stop("evaluation_coverage")
    summary = run.json(f"{base}/summary.json", "evaluation_summary")
    s519 = summary.get("s519") if isinstance(summary, dict) and isinstance(summary.get("s519"), dict) else {}
    if not is_int(summary.get("checkpoint_epoch") if isinstance(summary, dict) else None, epoch) \
            or s519.get("label") != label or s519.get("collection") != collection or s519.get("preset") != preset \
            or not is_int(s519.get("run_seed"), seed):
        raise Stop("evaluation_summary")


def _finite(ap) -> bool:
    return type(ap) in (int, float) and math.isfinite(ap)


def extract(run_root: Path, preset: str, seed: int) -> dict:
    if preset not in p1.PRESETS or not is_int(seed, SEED):
        raise Stop("preset_or_seed_not_phase1")
    run_id = f"s519_{preset}_seed{seed}"
    run = Run(Path(run_root), run_id)
    out = {"schema": EXTRACT_SCHEMA, "logical_run_id": run_id, "preset": preset, "seed": seed}

    meta = run.json("run.json", "run_json_unreadable")
    if not isinstance(meta, dict) or meta.get("schema") != p1.RUN_SCHEMA or meta.get("logical_run_id") != run_id \
            or meta.get("preset") != preset or not is_int(meta.get("run_seed"), seed) \
            or not all(is_hex(meta.get(k)) for k in (*IDENTITY, "split_manifest_sha256")):
        raise Stop("run_json_identity")
    base = meta.get("base") if isinstance(meta.get("base"), dict) else {}
    init = base.get("init_artifact", {}).get("artifact_sha256") if isinstance(base.get("init_artifact"), dict) else None
    if not is_hex(init):
        raise Stop("run_json_init_artifact")
    settings = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
    out["output_dir_is_the_run_root"] = settings.get("output_dir") == str(Path(run_root).resolve())
    out["init_artifact_sha256"] = init

    try:
        events = [json.loads(line) for line in run.inside("ledger.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    except (OSError, ValueError):
        raise Stop("ledger_unreadable") from None
    if not events or not all(isinstance(e, dict) and e.get("event") in EVENTS for e in events):
        raise Stop("ledger_unknown_event")
    if not all(word(e.get("attempt_id"), p1.ATTEMPT) for e in events):
        raise Stop("ledger_attempt_id")
    kinds = [e["event"] for e in events]
    starts = [e for e in events if e["event"] == "attempt_start"]
    ends = [e for e in events if e["event"] == "attempt_end"]
    out["attempts"] = len(starts)
    out["attempt_ids"] = [e["attempt_id"] for e in starts]
    out["attempt_end"] = p1._attempt_end(ends[-1]) if ends else None
    out["stop_records"] = sum(1 for name in run.names("stops") if name.startswith("training_stop_"))
    if len(starts) != 2:
        out["status"] = "not_two_attempts"
        return out
    if kinds[:3] != ["attempt_start", "epoch_complete", "attempt_end"] or any(e["attempt_id"] != "a001"
                                                                              for e in events[:3]):
        raise Stop("ledger_phase1_part")
    a001 = _start(events[0], meta, attempt="a001", mode="new", next_epoch=1, stop_after=1, resumed_from=None)
    end1 = p1._attempt_end(events[2])
    if end1["status"] != "stopped_at_epoch_boundary" or not is_int(end1["last_complete_epoch"], 1) \
            or not is_int(events[1].get("epoch"), 1):
        raise Stop("ledger_phase1_part")
    a002 = _start(events[3], meta, attempt="a002", mode="resume", next_epoch=2, stop_after=TOTAL, resumed_from=1)
    out.update(a001={**a001}, a002={**a002})
    end = out["attempt_end"]
    if end is None or end["attempt_id"] != "a002" or end["status"] != "completed":
        if len(ends) > 2 or (len(ends) == 2 and kinds[-1] != "attempt_end"):
            raise Stop("ledger_order")
        out["status"] = "phase2_not_completed"
        return out

    # the complete phase 2: the exact sequence of events
    want = ["attempt_start", "epoch_complete", "attempt_end", "attempt_start", *["epoch_complete"] * (TOTAL - 1),
            "run_complete", "attempt_end"]
    if kinds != want or any(e["attempt_id"] != "a002" for e in events[3:]):
        raise Stop("ledger_order")
    completes = [events[1], *events[4:4 + TOTAL - 1]]
    if [e.get("epoch") for e in completes] != list(range(1, TOTAL + 1)) \
            or not all(is_int(e.get("epoch")) for e in completes):
        raise Stop("ledger_epochs")
    if not (is_int(end["last_complete_epoch"], TOTAL) and end["epoch"] is None and end["type"] is None
            and end["code"] is None):
        raise Stop("attempt_end_a002")
    finished = events[-2]
    if not (is_hex(finished.get("aux_best_sha256")) and word(finished.get("aux_status"))
            and finished.get("repaired_pointers") == []):
        raise Stop("run_complete_record")

    # manifests 1..20: chain, identity, files, best updates (APs read privately)
    if run.names("manifests") != [f"epoch_{e:04d}_complete.json" for e in range(1, TOTAL + 1)]:
        raise Stop("manifests_not_epochs_1_to_20")
    if run.names("epochs") != [f"epoch_{e:04d}" for e in range(1, TOTAL + 1)]:
        raise Stop("epoch_directories_not_1_to_20")
    manifests, shas, epochs_out = {}, {}, []
    previous, running = None, None
    for epoch, done in zip(range(1, TOTAL + 1), completes):
        rel = f"manifests/epoch_{epoch:04d}_complete.json"
        sha = run.sha256(rel)
        if sha != done.get("manifest_sha256"):
            raise Stop("manifest_hash_differs_from_ledger")
        m = run.json(rel, "manifest_unreadable")
        attempt = "a001" if epoch == 1 else "a002"
        if not isinstance(m, dict) or m.get("schema") != p1.MANIFEST_SCHEMA or not is_int(m.get("epoch"), epoch) \
                or m.get("attempt_id") != attempt or done.get("attempt_id") != attempt \
                or m.get("logical_run_id") != run_id or m.get("preset") != preset or not is_int(m.get("run_seed"), seed) \
                or any(m.get(k) != meta[k] for k in (*IDENTITY, "split_manifest_sha256")) \
                or m.get("previous_manifest_sha256") != previous:
            raise Stop("manifest_identity_or_chain")
        ap = m.get("validation_ap")
        expected_update = _finite(ap) and (running is None or ap > running)
        if m.get("best_update") is not expected_update or done.get("new_best") is not expected_update:
            raise Stop("best_update_disagrees_with_the_ap_sequence")
        if expected_update:
            running = ap
        ck = m.get("checkpoint") if isinstance(m.get("checkpoint"), dict) else {}
        files = m.get("files") if isinstance(m.get("files"), dict) else {}
        permanent, prunable = files.get("permanent"), files.get("prunable")
        if not isinstance(permanent, dict) or not isinstance(prunable, dict) or set(permanent) & set(prunable):
            raise Stop("manifest_files")
        ck_rel = f"epochs/epoch_{epoch:04d}/checkpoint.pt"
        if ck.get("path") != ck_rel or not is_hex(ck.get("sha256")) or permanent.get(ck_rel) != ck["sha256"]:
            raise Stop("manifest_checkpoint")
        evaluation = m.get("evaluation")
        if epoch in FIXED:
            if prunable or not isinstance(evaluation, dict) or evaluation.get("retained_as") != "fixed_epoch" \
                    or not any("/evaluation/" in k for k in permanent):
                raise Stop("fixed_epoch_evaluation")
        elif any("/evaluation/" in k for k in permanent) or (bool(prunable) != expected_update):
            raise Stop("provisional_best_files")
        sizes = m.get("file_bytes")
        listed = {**permanent, **prunable}
        for relative in listed:   # every listed name relative and inside the run, before any use
            if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise Stop("path_outside_the_run")
        if not isinstance(sizes, dict) or set(sizes) != set(listed) or not all(is_int(v) for v in sizes.values()):
            raise Stop("manifest_file_bytes")
        for relative, digest in permanent.items():
            if not isinstance(relative, str) or not is_hex(digest) or run.sha256(relative) != digest \
                    or run.inside(relative).stat().st_size != sizes[relative]:
                raise Stop("manifest_file_differs")
        if epoch in FIXED:
            _evaluation(run, epoch, permanent, preset=preset, seed=seed, attempt=attempt,
                        checkpoint_sha256=ck["sha256"], meta=meta, run_id=run_id)
        manifests[epoch], shas[epoch] = m, sha
        previous = sha
        epochs_out.append({"epoch": epoch, "attempt_id": attempt, "fixed": epoch in FIXED, "manifest_sha256": sha,
                           "checkpoint_sha256": ck["sha256"], "checkpoint_bytes": sizes[ck_rel], **_epoch_record(done)})

    # retention: each pruning legitimate; the current best never pruned; every other prunable file present
    pruned = {}
    try:
        lines = run.inside("retention.jsonl").read_text(encoding="utf-8").splitlines() \
            if (run.root / "retention.jsonl").exists() else []
        entries = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError):
        raise Stop("retention_unreadable") from None
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != RETENTION_KEYS or entry["reason"] != "superseded_provisional_best":
            raise Stop("retention_record")
        old, new = entry["epoch"], entry["superseded_by_epoch"]
        if not (is_int(old) and is_int(new)) or old in pruned or old not in manifests or new not in manifests \
                or not old < new or old in FIXED or entry["attempt_id"] not in ("a001", "a002"):
            raise Stop("retention_record")
        om, nm = manifests[old], manifests[new]
        if entry["superseded_by_manifest_sha256"] != shas[new] or nm.get("best_update") is not True \
                or om.get("best_update") is not True or not _finite(nm.get("validation_ap")) \
                or not _finite(om.get("validation_ap")) or not nm["validation_ap"] > om["validation_ap"] \
                or entry["files"] != om["files"]["prunable"] or not entry["files"]:
            raise Stop("retention_record")
        pruned[old] = entry
    current_best = max((e for e in manifests if manifests[e]["best_update"]), default=None)
    if current_best in pruned:
        raise Stop("current_best_pruned")
    for epoch, m in manifests.items():
        for relative, digest in m["files"]["prunable"].items():
            present = (run.root / relative).exists() or (run.root / relative).is_symlink()
            if present:
                if run.sha256(relative) != digest or run.inside(relative).stat().st_size != m["file_bytes"][relative]:
                    raise Stop("prunable_file_changed")
            elif epoch not in pruned:
                raise Stop("prunable_file_missing_without_record")
        if m["files"]["prunable"] and epoch not in pruned:   # a provisional best kept: its evaluation, privately
            _evaluation(run, epoch, m["files"]["prunable"], preset=preset, seed=seed,
                        attempt="a001" if epoch == 1 else "a002", checkpoint_sha256=m["checkpoint"]["sha256"],
                        meta=meta, run_id=run_id)
        if epoch in pruned and (run.root / f"epochs/epoch_{epoch:04d}/evaluation").exists():
            raise Stop("pruned_evaluation_still_present")

    # pointers and aux best (Policy 6.3), privately
    latest = run.json("pointers/latest.json", "pointer_unreadable")
    if not (isinstance(latest, dict) and set(latest) == {"epoch", "manifest_sha256"} and is_int(latest["epoch"], TOTAL)
            and latest["manifest_sha256"] == shas[TOTAL]):
        raise Stop("pointer_latest")
    if current_best is not None:
        best = run.json("pointers/best.json", "pointer_unreadable")
        if not isinstance(best, dict) or not is_int(best.get("epoch"), current_best) \
                or best.get("manifest_sha256") != shas[current_best]:
            raise Stop("pointer_best")
    elif run.names("pointers") != ["latest.json"]:
        raise Stop("pointer_best")
    aps = [manifests[e].get("validation_ap") for e in range(1, TOTAL + 1)]
    if all(_finite(a) for a in aps):
        pick = max(range(TOTAL), key=lambda i: (aps[i], -i)) + 1
        alias = pick in FIXED
        expected = {"status": "selected", "epoch": pick, "ap": aps[pick - 1], "manifest_sha256": shas[pick],
                    "label": f"{preset}_s{seed:03d}_e{pick:02d}_best", "alias_of_fixed_epoch": alias,
                    "evaluation_label": f"{preset}_s{seed:03d}_e{pick:02d}" + ("" if alias else "_best")}
        if pick != current_best:
            raise Stop("aux_best_differs_from_the_running_best")
    else:
        expected = None
    aux = run.json("aux_best.json", "aux_best_unreadable")
    if run.sha256("aux_best.json") != finished["aux_best_sha256"]:
        raise Stop("aux_best_not_the_one_run_complete_names")
    if expected is not None:
        if aux != expected or finished["aux_status"] != "selected":
            raise Stop("aux_best_not_the_policy_selection")
    elif not (isinstance(aux, dict) and aux.get("status") == "undetermined" and finished["aux_status"] == "undetermined"):
        raise Stop("aux_best_not_the_policy_selection")

    times = [_utc(e.get("utc")) for e in events[3:]]
    if any(b < a for a, b in zip(times, times[1:])):
        raise Stop("ledger_time")
    out.update(status="phase2_complete", epochs=epochs_out, fixed_evaluations_verified=len(FIXED),
               aux_status=finished["aux_status"],
               aux_best_sha256=finished["aux_best_sha256"],
               finalize_seconds=(times[-2] - times[-3]).total_seconds(),
               attempt_seconds=(times[-1] - times[0]).total_seconds(), run_dir_bytes=run.bytes())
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
    preset = a.preset if a is not None and a.preset in p1.PRESETS else None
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
