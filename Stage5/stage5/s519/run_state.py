from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from stage5.evaluation import provenance as prov
from stage5.utils.split_identity import file_sha256

from .config import SCHEMA_VERSION
from .errors import S519Error
from .runtime import capture_rng, check_weights_only_payload, restore_rng
from .state import build_model_from_checkpoint, check_optimizer, check_resume_request, check_resume_settings, s519_record
from .video_data import VideoEpochSampler

# ----------------------------------------------------------------------------
# S5-19 S19-4c: run directory, epoch checkpoints, epoch-complete manifests,
# prediction retention and resume (Policy 7.2.5, 7.4.3, 7.5.3; report 11.1,
# 11.2, 12.2-2, 17.2).
#
# <root>/<logical_run_id>/
#   run.json                      identity: preset, seed, structure / contract hashes, settings
#   ledger.jsonl                  append-only attempt and epoch events
#   epochs/epoch_XXXX/            checkpoint.pt, metrics.json, evaluation/ (fixed epoch or provisional best)
#   manifests/epoch_XXXX_complete.json   written LAST for an epoch; the logical completion mark
#   pointers/latest.json, best.json      refer to an epoch manifest by its SHA-256
#   retention.jsonl               append-only record of pruned provisional-best predictions
#   aux_best.json                 after epoch 20
#
# Manifests are never rewritten. Each lists its epoch's files in two groups:
# `permanent` (checkpoint, metrics, fixed-epoch evaluation) must exist with
# the recorded hash forever; `prunable` (the evaluation of a provisional best
# that is not a fixed epoch) must exist with the recorded hash UNLESS
# retention.jsonl records its removal with the same hashes. Anything else is a
# broken record. Each manifest also holds the previous manifest's SHA-256.
#
# An epoch directory without a manifest is incomplete (a failed attempt); the
# next attempt moves it aside (never deletes or overwrites it) and redoes the
# epoch from the last complete manifest. Mid-epoch resume does not exist.
# ----------------------------------------------------------------------------

RUN_SCHEMA = "s519-run-v1"
MANIFEST_SCHEMA = "s519-epoch-manifest-v1"
TOTAL_EPOCHS = 20
FIXED_EPOCHS: tuple[int, ...] = (5, 10, 20)


def logical_run_id(preset: str, run_seed: int) -> str:
    """Matches stage5_s5_19_execution_schedule.csv."""
    return f"s519_{preset}_seed{run_seed}"


def _write_json_new(path: Path, payload: Any) -> None:
    """Write to a temporary name, then rename: an existing file is never replaced."""
    if path.exists():
        raise S519Error("record_exists", f"{path.name} already exists and is never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _replace_json(path: Path, payload: Any) -> None:
    """Pointers only (latest / best): atomic replacement of the referring file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _hash_tree(root: Path, base: Path) -> dict[str, str]:
    return {str(p.relative_to(base)): file_sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


@dataclass
class RunDirectory:
    root: Path

    @property
    def run_json(self) -> Path:
        return self.root / "run.json"

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.jsonl"

    @property
    def retention(self) -> Path:
        return self.root / "retention.jsonl"

    def epoch_dir(self, epoch: int) -> Path:
        return self.root / "epochs" / f"epoch_{epoch:04d}"

    def manifest_path(self, epoch: int) -> Path:
        return self.root / "manifests" / f"epoch_{epoch:04d}_complete.json"

    def pointer(self, name: str) -> Path:
        return self.root / "pointers" / f"{name}.json"

    def completed_epochs(self) -> list[int]:
        directory = self.root / "manifests"
        if not directory.is_dir():
            return []
        epochs = sorted(int(p.name[6:10]) for p in directory.glob("epoch_*_complete.json"))
        if epochs != list(range(1, len(epochs) + 1)):
            raise S519Error("run_record_broken", f"completed epochs are not contiguous from 1: {epochs}")
        return epochs

    def event(self, payload: dict[str, Any]) -> None:
        _append_jsonl(self.ledger, {"utc": prov.utc_now(), **payload})

    def set_aside_incomplete(self, epoch: int, attempt_id: str) -> Path | None:
        """Move an epoch directory without a manifest aside for the new attempt (kept, never deleted)."""
        directory = self.epoch_dir(epoch)
        if not directory.exists() or self.manifest_path(epoch).exists():
            return None
        target = directory.with_name(f"{directory.name}.incomplete_before_{attempt_id}")
        if target.exists():
            raise S519Error("record_exists", f"{target.name} already exists")
        os.replace(directory, target)
        return target


# ---- checkpoint ------------------------------------------------------------------------------------------------


def checkpoint_payload(*, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int,
                       config: Mapping[str, Any], train_metrics: Mapping[str, Any], val_metrics: Mapping[str, Any],
                       best_score: float | None, s519: Mapping[str, Any]) -> dict[str, Any]:
    """The existing checkpoint keys plus `schema` and the `s519` record; loadable with weights_only=True."""
    return {
        "schema": SCHEMA_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": dict(config),
        "epoch": int(epoch),
        "train_metrics": dict(train_metrics),
        "val_metrics": dict(val_metrics),
        "best_score": best_score,
        "s519": dict(s519),
    }


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> str:
    if path.exists():
        raise S519Error("record_exists", f"{path.name} already exists and is never overwritten")
    payload = dict(payload)
    check_weights_only_payload(payload)  # report 31.1-R4: refuse before writing, not at the next load
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return file_sha256(path)


def s519_epoch_record(*, base: Mapping[str, Any], epoch: int, counters: Mapping[str, Any],
                      sampler: VideoEpochSampler, history: list[dict[str, Any]], best: Mapping[str, Any] | None,
                      attempt_id: str) -> dict[str, Any]:
    """The `s519` record of an epoch checkpoint: identity (base) + epoch-boundary state."""
    return {
        **dict(base),
        "epoch_complete": True,
        "completed_epoch": epoch,
        "next_epoch": epoch + 1,
        "attempt_id": attempt_id,
        "counters": dict(counters),
        "sampler": sampler.state_dict(next_epoch=epoch + 1),
        "epoch_record": sampler.epoch_record(epoch),
        "history": list(history),
        "best": dict(best) if best else None,
        "rng": capture_rng(),
    }


# ---- manifests -------------------------------------------------------------------------------------------------


def write_epoch_manifest(run: RunDirectory, *, epoch: int, attempt_id: str, identity: Mapping[str, Any],
                         permanent: Mapping[str, str], prunable: Mapping[str, str], checkpoint_sha256: str,
                         evaluation: Mapping[str, Any] | None, validation_ap: float | None,
                         best_update: bool) -> str:
    """Re-hash every listed file, then publish the manifest LAST. Returns the manifest's SHA-256."""
    for relative, digest in {**permanent, **prunable}.items():
        if file_sha256(run.root / relative) != digest:
            raise S519Error("record_invalid", f"{relative} changed between writing and the manifest")
    previous = run.manifest_path(epoch - 1)
    payload = {
        "schema": MANIFEST_SCHEMA,
        "epoch": epoch,
        "attempt_id": attempt_id,
        **dict(identity),
        "previous_manifest_sha256": file_sha256(previous) if epoch > 1 else None,
        "checkpoint": {"path": str(Path("epochs") / f"epoch_{epoch:04d}" / "checkpoint.pt"),
                       "sha256": checkpoint_sha256},
        "files": {"permanent": dict(permanent), "prunable": dict(prunable)},
        # Sizes at publication (report 33.2-R5a): later pruning never turns an observed size into 0.
        "file_bytes": {rel: (run.root / rel).stat().st_size for rel in {**permanent, **prunable}},
        "evaluation": dict(evaluation) if evaluation else None,
        "validation_ap": validation_ap,
        "best_update": bool(best_update),
        "created_utc": prov.utc_now(),
    }
    if bool(prunable) and (not best_update or epoch in FIXED_EPOCHS):
        raise S519Error("record_invalid", "only a provisional best outside the fixed epochs has prunable files")
    if epoch > 1 and not previous.is_file():
        raise S519Error("run_record_broken", f"epoch {epoch - 1} has no complete manifest")
    _write_json_new(run.manifest_path(epoch), payload)
    return file_sha256(run.manifest_path(epoch))


def load_manifest(run: RunDirectory, epoch: int) -> dict[str, Any]:
    path = run.manifest_path(epoch)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != MANIFEST_SCHEMA or payload.get("epoch") != epoch:
        raise S519Error("run_record_broken", f"manifest of epoch {epoch} is malformed")
    return payload


def _check_retention(run: RunDirectory, manifests: dict[int, dict[str, Any]],
                     manifest_sha: dict[int, str]) -> dict[int, dict[str, Any]]:
    """Every pruning record must describe a legitimate supersession (report 31.1-R3): a non-fixed provisional
    best with exactly its manifest's prunable files, replaced by a LATER best-update epoch whose manifest hash
    and strictly larger AP the record names. Returns {pruned epoch: record}."""
    records: dict[int, dict[str, Any]] = {}
    keys = {"utc", "attempt_id", "epoch", "reason", "superseded_by_epoch", "superseded_by_manifest_sha256", "files"}
    for entry in _read_jsonl(run.retention):
        if set(entry) != keys or entry["reason"] != "superseded_provisional_best":
            raise S519Error("run_record_broken", "a pruning record has unexpected fields or reason")
        old, new = entry["epoch"], entry["superseded_by_epoch"]
        if any(isinstance(e, bool) or not isinstance(e, int) for e in (old, new)) or old in records:
            raise S519Error("run_record_broken", "a pruning record names an invalid or repeated epoch")
        if old not in manifests or new not in manifests or not old < new or old in FIXED_EPOCHS:
            raise S519Error("run_record_broken", f"pruning record for epoch {old}: invalid epochs")
        old_manifest, new_manifest = manifests[old], manifests[new]
        old_ap, new_ap = old_manifest.get("validation_ap"), new_manifest.get("validation_ap")
        if entry["superseded_by_manifest_sha256"] != manifest_sha[new] or new_manifest.get("best_update") is not True \
                or old_manifest.get("best_update") is not True or old_ap is None or new_ap is None \
                or not new_ap > old_ap:
            raise S519Error("run_record_broken", f"pruning record for epoch {old}: no valid successor best")
        if entry["files"] != old_manifest["files"]["prunable"] or not entry["files"]:
            raise S519Error("run_record_broken", f"pruning record for epoch {old}: files differ from the manifest")
        records[old] = entry
    return records


def verify_run(run: RunDirectory, identity: Mapping[str, Any]) -> list[int]:
    """Audit / resume check of every completed epoch (§12.2-2, report 31.1-R3): chain, identity, best updates,
    permanent files, and prunable files present or legitimately pruned. The current best is never pruned."""
    epochs = run.completed_epochs()
    manifests: dict[int, dict[str, Any]] = {}
    manifest_sha: dict[int, str] = {}
    previous_sha: str | None = None
    running: float | None = None
    for epoch in epochs:
        manifest = load_manifest(run, epoch)
        for key, value in identity.items():
            if manifest.get(key) != value:
                raise S519Error("run_record_broken", f"epoch {epoch}: manifest {key} differs from the run")
        if manifest["previous_manifest_sha256"] != previous_sha:
            raise S519Error("run_record_broken", f"epoch {epoch}: the manifest chain is broken")
        ap = manifest.get("validation_ap")
        expected_update = ap is not None and math.isfinite(ap) and (running is None or ap > running)
        if manifest.get("best_update") is not expected_update:
            raise S519Error("run_record_broken", f"epoch {epoch}: best_update disagrees with the AP sequence")
        if expected_update:
            running = ap
        listed = {**manifest["files"]["permanent"], **manifest["files"]["prunable"]}
        sizes = manifest.get("file_bytes") or {}
        if set(sizes) != set(listed):
            raise S519Error("run_record_broken", f"epoch {epoch}: file sizes do not match the file list")
        for relative, size in sizes.items():
            # Report 35.2-2: a non-negative int (bool excluded); a file still present must have that size. A pruned
            # file keeps its recorded size (never replaced by 0).
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise S519Error("run_record_broken", f"epoch {epoch}: recorded size of {relative} is invalid")
            path = run.root / relative
            if path.is_file() and path.stat().st_size != size:
                raise S519Error("run_record_broken", f"epoch {epoch}: {relative} differs from its recorded size")
        for relative, digest in manifest["files"]["permanent"].items():
            path = run.root / relative
            if not path.is_file() or file_sha256(path) != digest:
                raise S519Error("run_record_broken", f"epoch {epoch}: permanent file {relative} missing or changed")
        manifests[epoch] = manifest
        previous_sha = manifest_sha[epoch] = file_sha256(run.manifest_path(epoch))
    pruned = _check_retention(run, manifests, manifest_sha)
    current_best = max((e for e in epochs if manifests[e]["best_update"]), default=None)
    if current_best in pruned:
        raise S519Error("run_record_broken", f"the current best (epoch {current_best}) is recorded as pruned")
    for epoch, manifest in manifests.items():
        for relative, digest in manifest["files"]["prunable"].items():
            path = run.root / relative
            if path.is_file():
                if file_sha256(path) != digest:
                    raise S519Error("run_record_broken", f"epoch {epoch}: {relative} changed")
            elif epoch not in pruned:
                raise S519Error("run_record_broken", f"epoch {epoch}: {relative} missing without a pruning record")
    return epochs


def run_is_complete(run: RunDirectory) -> bool:
    """Complete = aux_best.json exists AND a run_complete ledger event names its current SHA-256 (report 33.2-R2a,
    35.2-1). The boundary is the run_complete record: a missing attempt_end after it, or a later technical_failure
    entry, does not make the run incomplete; aux_best.json alone does not make it complete."""
    aux = run.root / "aux_best.json"
    if not aux.is_file():
        return False
    digest = file_sha256(aux)
    return any(entry.get("event") == "run_complete" and entry.get("aux_best_sha256") == digest
               for entry in _read_jsonl(run.ledger))


def run_size_bytes(run: RunDirectory) -> int:
    return sum(p.stat().st_size for p in run.root.rglob("*") if p.is_file())


def estimate_remaining_bytes(run: RunDirectory, completed_epoch: int) -> dict[str, Any]:
    """Remaining disk need of the run (Policy 7.4.3, report 31.1-R5), from sizes observed in this run.

    Components: one checkpoint and one metrics file per remaining epoch; one fixed-epoch evaluation
    (validation + train_sanity) per remaining fixed epoch; a reserve of two validation-only provisional-best
    evaluations (old and new coexist until the old is pruned); one temporary checkpoint during saving. The
    assumptions used where a size has not been observed yet are listed."""
    manifests = {e: load_manifest(run, e) for e in range(1, completed_epoch + 1)}

    def size_of(manifest: Mapping[str, Any], files: Mapping[str, str]) -> int:
        # The size recorded when the manifest was published: a pruned file keeps its observed size.
        return sum(manifest["file_bytes"][rel] for rel in files)

    last = manifests[completed_epoch]
    checkpoint = last["file_bytes"][last["checkpoint"]["path"]]
    metrics = last["file_bytes"][str(Path("epochs") / f"epoch_{completed_epoch:04d}" / "metrics.json")]
    fixed_sizes = [size_of(m, {k: v for k, v in m["files"]["permanent"].items() if "/evaluation/" in k})
                   for e, m in manifests.items() if e in FIXED_EPOCHS]
    provisional = [size_of(m, m["files"]["prunable"]) for m in manifests.values() if m["files"]["prunable"]]
    assumptions: list[str] = []
    validation_only = max(provisional) if provisional else None
    if validation_only is None and fixed_sizes:
        validation_only = max(fixed_sizes)
        assumptions.append("validation-only evaluation size taken from a fixed-epoch evaluation (upper bound)")
    if validation_only is None:
        validation_only = 0
        assumptions.append("no evaluation observed yet: evaluation sizes counted as 0 until one is written")
    if fixed_sizes:
        fixed = max(fixed_sizes)
    else:
        fixed = int(validation_only * (1 + 3 / 18))
        assumptions.append("fixed-epoch evaluation = validation-only size x (1 + 3/18) (sanity3 scaled by video count)")
    remaining = TOTAL_EPOCHS - completed_epoch
    remaining_fixed = sum(1 for e in FIXED_EPOCHS if e > completed_epoch)
    components = {
        "checkpoints": checkpoint * remaining,
        "metrics": metrics * remaining,
        "fixed_epoch_evaluations": fixed * remaining_fixed,
        "provisional_best_reserve": 2 * validation_only if remaining else 0,
        "temporary_checkpoint": checkpoint if remaining else 0,
    }
    return {"already_saved_bytes": run_size_bytes(run), "remaining_components": components,
            "remaining_bytes": sum(components.values()), "remaining_epochs": remaining,
            "observed": {"source": "manifest file_bytes at publication", "checkpoint": checkpoint,
                         "metrics": metrics, "fixed_evaluation": fixed_sizes, "provisional_evaluation": provisional},
            "assumptions": assumptions}


def read_completed_run(run: RunDirectory, identity: Mapping[str, Any]) -> dict[str, Any]:
    """The verified last epoch's history and best, without rebuilding a model (finalisation recovery)."""
    epochs = verify_run(run, identity)
    if not epochs:
        raise S519Error("resume_not_epoch_boundary", "no complete epoch")
    manifest = load_manifest(run, epochs[-1])
    path = run.root / manifest["checkpoint"]["path"]
    if file_sha256(path) != manifest["checkpoint"]["sha256"]:
        raise S519Error("run_record_broken", "the latest checkpoint differs from its manifest")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    s519_record(checkpoint)
    completed = check_epoch_consistency(checkpoint, manifest)
    record = checkpoint["s519"]
    return {"completed_epoch": completed, "history": list(record["history"]),
            "best": dict(record["best"]) if record.get("best") else None}


def prune_provisional_best(run: RunDirectory, *, old_epoch: int, new_epoch: int, new_manifest_sha256: str,
                           attempt_id: str) -> None:
    """Remove a superseded provisional best's predictions (its own files only), after the new best is published.

    Fixed epochs are never pruned; the record lists every removed file with the hash its manifest holds."""
    if old_epoch in FIXED_EPOCHS:
        return
    manifest = load_manifest(run, old_epoch)
    prunable = manifest["files"]["prunable"]
    if not prunable:
        return
    evaluation_dir = run.epoch_dir(old_epoch) / "evaluation"
    for relative, digest in prunable.items():
        if not (run.root / relative).resolve().is_relative_to(evaluation_dir.resolve()):
            raise S519Error("record_invalid", f"{relative} is outside the provisional-best evaluation directory")
        if file_sha256(run.root / relative) != digest:
            raise S519Error("run_record_broken", f"{relative} changed before pruning")
    if set(_hash_tree(evaluation_dir, run.root)) != set(prunable):
        raise S519Error("run_record_broken", "the evaluation directory holds files its manifest does not list")
    # The record is written (and synced) before anything is removed.
    _append_jsonl(run.retention, {"utc": prov.utc_now(), "attempt_id": attempt_id, "epoch": old_epoch,
                                  "reason": "superseded_provisional_best", "superseded_by_epoch": new_epoch,
                                  "superseded_by_manifest_sha256": new_manifest_sha256, "files": dict(prunable)})
    shutil.rmtree(evaluation_dir)


def update_best(best: Mapping[str, Any] | None, *, epoch: int, ap: float | None) -> bool:
    """Running auxiliary best: the largest finite pooled AP; an exact tie keeps the earlier epoch."""
    if ap is None or not math.isfinite(ap):
        return False
    return best is None or ap > best["ap"]


def select_aux_best(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Policy 6.3: epochs 1..20 must all have a finite AP; max AP, exact ties to the earliest epoch."""
    epochs = [entry["epoch"] for entry in history]
    if epochs != list(range(1, TOTAL_EPOCHS + 1)):
        return {"status": "undetermined", "reason": "not every epoch 1..20 is recorded"}
    aps = [entry.get("validation_ap") for entry in history]
    if any(ap is None or not math.isfinite(ap) for ap in aps):
        return {"status": "undetermined", "reason": "an epoch has no finite AP (no fallback)"}
    best = max(range(TOTAL_EPOCHS), key=lambda i: (aps[i], -i))
    return {"status": "selected", "epoch": best + 1, "ap": aps[best]}


# ---- resume ----------------------------------------------------------------------------------------------------


def check_epoch_consistency(checkpoint: Mapping[str, Any], manifest: Mapping[str, Any]) -> int:
    """§17.2: checkpoint epoch = completed epoch = epoch_record.epoch = manifest epoch = last history epoch,
    and next_epoch = completed + 1 in both the record and the sampler state."""
    record = checkpoint["s519"]
    completed = record.get("completed_epoch")
    if record.get("epoch_complete") is not True or isinstance(completed, bool) or not isinstance(completed, int):
        raise S519Error("resume_not_epoch_boundary", "the checkpoint is not an epoch-complete checkpoint")
    history = record.get("history") or []
    checks = {
        "checkpoint.epoch": checkpoint.get("epoch"),
        "epoch_record.epoch": (record.get("epoch_record") or {}).get("epoch"),
        "manifest.epoch": manifest.get("epoch"),
        "history[-1].epoch": history[-1].get("epoch") if history else None,
    }
    differing = sorted(name for name, value in checks.items() if value != completed)
    if differing or len(history) != completed:
        raise S519Error("resume_epoch_mismatch", f"epoch records disagree with completed epoch {completed}: "
                        f"{differing or ['history length']}")
    if record.get("next_epoch") != completed + 1 or (record.get("sampler") or {}).get("next_epoch") != completed + 1:
        raise S519Error("resume_epoch_mismatch", "next_epoch is not completed epoch + 1")
    return completed


@dataclass
class ResumedRun:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    sampler: VideoEpochSampler
    next_epoch: int
    counters: dict[str, Any]
    history: list[dict[str, Any]]
    best: dict[str, Any] | None
    checkpoint_record: dict[str, Any]
    changed_settings: list[str]


def resume_run(*, run: RunDirectory, identity: Mapping[str, Any], requested_active_sha256: str,
               requested_contract: Mapping[str, Any], requested_settings: Mapping[str, Any],
               make_optimizer, num_videos: int, index_fingerprint: str, device: torch.device) -> ResumedRun:
    """Policy 7.2.5 order: contract checks -> model (strict) -> optimizer + settings check -> counters / history /
    best -> sampler -> RNG last."""
    epochs = verify_run(run, identity)
    if not epochs:
        raise S519Error("resume_not_epoch_boundary", "no complete epoch to resume from")
    last = epochs[-1]
    manifest = load_manifest(run, last)
    path = run.root / manifest["checkpoint"]["path"]
    if file_sha256(path) != manifest["checkpoint"]["sha256"]:
        raise S519Error("run_record_broken", "the latest checkpoint differs from its manifest")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    record = s519_record(checkpoint)
    check_resume_request(record, requested_active_sha256=requested_active_sha256,
                         requested_training_contract=requested_contract)
    run_info = json.loads(run.run_json.read_text(encoding="utf-8"))
    changed = check_resume_settings(run_info.get("settings", {}), requested_settings)
    completed = check_epoch_consistency(checkpoint, manifest)
    model = build_model_from_checkpoint(checkpoint)
    model.to(device)
    optimizer = make_optimizer(model)
    optimizer.load_state_dict(checkpoint["optimizer"])
    check_optimizer(optimizer, model, record["training_contract"])  # loaded options replace the constructed ones
    counters = dict(record["counters"])
    history = list(record["history"])
    best = dict(record["best"]) if record.get("best") else None
    sampler, next_epoch = VideoEpochSampler.from_state_dict(
        record["sampler"], run_seed=record["training_contract"]["run_seed"], num_videos=num_videos,
        index_fingerprint=index_fingerprint)
    sampler.verify_epoch_record(record["epoch_record"])
    if next_epoch != completed + 1:
        raise S519Error("resume_epoch_mismatch", "the sampler's next epoch is not completed + 1")
    restore_rng(record["rng"])  # last
    return ResumedRun(model, optimizer, sampler, next_epoch, counters, history, best, dict(record), changed)
