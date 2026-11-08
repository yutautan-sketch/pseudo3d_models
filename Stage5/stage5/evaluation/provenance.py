from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from stage5.utils.split_identity import COVERAGE_SCHEMA, file_sha256

# ----------------------------------------------------------------------------
# S5-18 S18-1: provenance recorded by the PRODUCER at generation time
# (management document 4.1).
#
#   run_provenance.json         written by training: contract, lists, initial
#                               weights, effective-config hash, revision, loss
#                               spec, and each saved checkpoint's epoch + SHA-256.
#   evaluation_provenance.json  written by evaluate_stage5.py (S5-18 profile):
#                               the checkpoint's SHA-256 and epoch as loaded,
#                               the run_provenance hash, role fingerprints,
#                               revision, window/aggregation, artifact hashes
#                               and the coverage file's hash.
#   coverage                    written by the evaluator right after its
#                               multi-video artifacts: hash -> video identities.
#                               Video identities stay in this PRIVATE file.
#
# Consumers take expected values as arguments and compare them with these
# records; a mismatch stops. There is no switch that skips a check.
#
# stdlib only.
# ----------------------------------------------------------------------------

RUN_PROVENANCE_SCHEMA = "stage5_s5_18_run_provenance_v1"
EVALUATION_PROVENANCE_SCHEMA = "stage5_s5_18_evaluation_provenance_v1"
RUN_PROVENANCE_NAME = "run_provenance.json"
EVALUATION_PROVENANCE_NAME = "evaluation_provenance.json"
EVALUATION_COVERAGE_NAME = "artifact_coverage_DO_NOT_SHARE.json"
EVALUATION_ARTIFACTS = ("summary.json", "h5_metrics.csv", "window_metrics.csv")


class ProvenanceError(ValueError):
    """A provenance record is missing, malformed or disagrees with an artifact."""


def canonical_sha256(payload: Any) -> str:
    """SHA-256 of a JSON value in canonical form (sorted keys, no whitespace, UTF-8)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_sha256(config: dict[str, Any]) -> str:
    """The effective-config hash: canonical form of the config dict exactly as written to config.json."""
    return canonical_sha256(config)


def identity_set_fingerprint(identities: Sequence[str]) -> str:
    """Order-free fingerprint of a set of video identities (shareable; the identities are not)."""
    return hashlib.sha256("\n".join(sorted(set(identities))).encode("utf-8")).hexdigest()


def git_state(repo_root: Path) -> dict[str, Any]:
    """head: the revision, or None when it could not be read. dirty: True with changes, False with none, and None when
    `git status` could not be read (report 189 V0-R5): an unknown state is never written as clean. Records written before
    this change hold False for a failed status too, and cannot be told apart."""
    def run(args: list[str]) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
        except FileNotFoundError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    status = run(["status", "--short"])
    return {"head": run(["rev-parse", "HEAD"]), "dirty": None if status is None else bool(status)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_private_json(path: Path, payload: Any, *, allow_overwrite: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not allow_overwrite:
        raise ProvenanceError(f"{path.name} already exists; a provenance record is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def read_json(path: Path, *, schema: str, label: str) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ProvenanceError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ProvenanceError(f"{label} is not valid JSON") from error
    if not isinstance(payload, dict) or payload.get("schema") != schema:
        raise ProvenanceError(f"{label} has schema {payload.get('schema') if isinstance(payload, dict) else None!r}, "
                              f"expected {schema!r}")
    return payload


# ---- run provenance (written by training; builder shared with S18-2) ----------


def build_run_provenance(*, split_manifest: str, manifest_sha256: str, train_identity_sha256: str,
                         val_identity_sha256: str, init_checkpoint_sha256: str | None, config: dict[str, Any],
                         loss_spec: dict[str, Any], git: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": RUN_PROVENANCE_SCHEMA,
        "created_utc": utc_now(),
        "split_manifest": split_manifest,
        "manifest_sha256": manifest_sha256,
        "train_identity_sha256": train_identity_sha256,
        "val_identity_sha256": val_identity_sha256,
        "init_checkpoint_sha256": init_checkpoint_sha256,
        "config_sha256": config_sha256(config),
        "loss_spec": loss_spec,
        "git": git,
        "checkpoints": [],
    }


def record_checkpoint(provenance: dict[str, Any], checkpoint_path: Path, *, epoch: int) -> dict[str, Any]:
    """Append the epoch and full SHA-256 of a checkpoint the producer has just written."""
    epochs = {int(entry["epoch"]) for entry in provenance["checkpoints"]}
    if int(epoch) in epochs:
        raise ProvenanceError(f"epoch {epoch} is already recorded")
    entry = {"epoch": int(epoch), "file_name": Path(checkpoint_path).name, "sha256": file_sha256(checkpoint_path)}
    provenance["checkpoints"].append(entry)
    return entry


def load_run_provenance(path: Path) -> dict[str, Any]:
    payload = read_json(path, schema=RUN_PROVENANCE_SCHEMA, label="run_provenance.json")
    for key in ("manifest_sha256", "train_identity_sha256", "val_identity_sha256", "config_sha256", "checkpoints"):
        if key not in payload:
            raise ProvenanceError(f"run_provenance.json lacks {key!r}")
    return payload


def checkpoint_entry(provenance: dict[str, Any], epoch: int) -> dict[str, Any]:
    matches = [e for e in provenance["checkpoints"] if int(e.get("epoch", -1)) == int(epoch)]
    if len(matches) != 1:
        raise ProvenanceError(f"run_provenance.json records {len(matches)} checkpoint(s) for epoch {epoch}")
    return matches[0]


def verify_checkpoint(provenance: dict[str, Any], *, checkpoint_sha256: str, file_name: str, epoch: int) -> None:
    """The loaded checkpoint (hashed before loading) must be the one the run recorded for its epoch."""
    entry = checkpoint_entry(provenance, epoch)
    if entry.get("file_name") != file_name:
        raise ProvenanceError(f"epoch {epoch}: the checkpoint file name differs from the run's record")
    if str(entry.get("sha256", "")).lower() != checkpoint_sha256.lower():
        raise ProvenanceError(f"epoch {epoch}: the checkpoint SHA-256 differs from the run's record")


def verify_run_contract(provenance: dict[str, Any], *, manifest_sha256: str, train_identity_sha256: str,
                        val_identity_sha256: str) -> None:
    for key, expected in (("manifest_sha256", manifest_sha256), ("train_identity_sha256", train_identity_sha256),
                          ("val_identity_sha256", val_identity_sha256)):
        if provenance.get(key) != expected:
            raise ProvenanceError(f"run_provenance.json {key} differs from the active contract")


# ---- generation-time coverage (written by the evaluator) ---------------------


def write_generation_coverage(path: Path, artifacts: Sequence[Path], identities: Sequence[str], *,
                              producer: str, git: dict[str, Any]) -> dict[str, str]:
    """Record, right after writing them, which videos each multi-video artifact covers.

    A new file only: an existing coverage record is never appended to or rewritten here.
    Returns {artifact name: full SHA-256}.
    """
    if not identities or len(set(identities)) != len(identities):
        raise ProvenanceError("coverage needs a non-empty list of distinct video identities")
    evidence = {"producer": producer, "recorded_at_generation": True, "contents_parsed_before_registration": False,
                "registered_utc": utc_now(), "git": git}
    entries, hashes = [], {}
    for artifact in artifacts:
        artifact = Path(artifact)
        if not artifact.is_file():
            raise ProvenanceError(f"{artifact.name} was not written, so it cannot be registered")
        digest = file_sha256(artifact)
        hashes[artifact.name] = digest
        entries.append({"artifact_name": artifact.name, "sha256": digest, "video_identities": sorted(identities),
                        "provenance": evidence})
    write_private_json(path, {"schema": COVERAGE_SCHEMA, "entries": entries})
    return hashes


AGGREGATION_NOTE = ("mean_probability_by_original_point_index; float32 window probabilities summed and averaged in "
                    "float64, stored as float32; 2-class argmax, ties to background")


def write_evaluation_records(output_dir: Path, *, checkpoint_epoch: int, checkpoint_sha256: str,
                             checkpoint_file_name: str, run_provenance_sha256: str, split_manifest: str | None,
                             manifest_sha256: str, train_core_identity_sha256: str,
                             validation_identity_sha256: str, val_ids: Sequence[str], sanity_ids: Sequence[str],
                             sanity_list_sha256: str, window: tuple[int, int, bool], git: dict[str, Any],
                             producer: str) -> dict[str, Any]:
    """Evaluator side: coverage for the multi-video artifacts, then evaluation_provenance.json (both new files)."""
    output_dir = Path(output_dir)
    coverage_path = output_dir / EVALUATION_COVERAGE_NAME
    hashes = write_generation_coverage(coverage_path, [output_dir / name for name in EVALUATION_ARTIFACTS],
                                       [*sanity_ids, *val_ids], producer=producer, git=git)
    record = {
        "schema": EVALUATION_PROVENANCE_SCHEMA,
        "created_utc": utc_now(),
        "producer": producer,
        "checkpoint": {"epoch": int(checkpoint_epoch), "sha256": checkpoint_sha256, "file_name": checkpoint_file_name},
        "run_provenance_sha256": run_provenance_sha256,
        "split_manifest": split_manifest,
        "manifest_sha256": manifest_sha256,
        "roles": {
            "train_core": {"identity_sha256": train_core_identity_sha256},
            "validation": {"identity_sha256": validation_identity_sha256, "n_videos": len(val_ids)},
            "train_sanity": {"list_file_sha256": sanity_list_sha256,
                             "identity_set_fingerprint": identity_set_fingerprint(sanity_ids),
                             "n_videos": len(sanity_ids)},
        },
        "window": {"size": int(window[0]), "stride": int(window[1]), "include_tail": bool(window[2])},
        "aggregation": AGGREGATION_NOTE,
        "predictions_saved": True,
        "ply_written": False,
        "artifacts_sha256": hashes,
        "coverage_sha256": file_sha256(coverage_path),
        "git": git,
    }
    write_private_json(output_dir / EVALUATION_PROVENANCE_NAME, record)
    return record


def load_evaluation_provenance(path: Path) -> dict[str, Any]:
    payload = read_json(path, schema=EVALUATION_PROVENANCE_SCHEMA, label="evaluation_provenance.json")
    for key in ("checkpoint", "run_provenance_sha256", "artifacts_sha256", "coverage_sha256", "window"):
        if key not in payload:
            raise ProvenanceError(f"evaluation_provenance.json lacks {key!r}")
    return payload


def verify_evaluation_directory(directory: Path, *, expected_epoch: int, expected_checkpoint_sha256: str
                                ) -> dict[str, Any]:
    """Consumer side: the evaluation's own record, its coverage and artifacts, and the caller's expectations agree."""
    directory = Path(directory)
    record = load_evaluation_provenance(directory / EVALUATION_PROVENANCE_NAME)
    checkpoint = record["checkpoint"]
    if int(checkpoint.get("epoch", -1)) != int(expected_epoch):
        raise ProvenanceError("the evaluation's checkpoint epoch differs from the expected epoch")
    if str(checkpoint.get("sha256", "")).lower() != expected_checkpoint_sha256.lower():
        raise ProvenanceError("the evaluation's checkpoint SHA-256 differs from the expected value")
    coverage = directory / EVALUATION_COVERAGE_NAME
    if not coverage.is_file() or file_sha256(coverage) != record["coverage_sha256"]:
        raise ProvenanceError("the evaluation's coverage record is missing or differs from its recorded hash")
    for name, digest in record["artifacts_sha256"].items():
        if file_sha256(directory / name) != digest:
            raise ProvenanceError(f"{name} differs from the hash recorded at generation")
    return record


def _truncate_role_hashes(roles: dict[str, Any]) -> dict[str, Any]:
    """Role list/set hashes are shared as their first 16 hex digits, as S5-17 did; counts are kept."""
    out: dict[str, Any] = {}
    for role, entry in roles.items():
        out[role] = {}
        for key, value in (entry or {}).items():
            if isinstance(value, str) and len(value) == 64:
                out[role][key.replace("_sha256", "") + "16"] = value[:16]
            else:
                out[role][key] = value
    return out


def shared_summary(record: dict[str, Any]) -> dict[str, Any]:
    """What may be shared about an evaluation's provenance: hashes, fingerprints, counts -- no identities, no paths."""
    return {
        "checkpoint_epoch": int(record["checkpoint"]["epoch"]),
        "checkpoint_sha256": record["checkpoint"]["sha256"],
        "run_provenance_sha256": record["run_provenance_sha256"],
        "artifacts_sha256": dict(sorted(record["artifacts_sha256"].items())),
        "coverage_sha256": record["coverage_sha256"],
        "roles": _truncate_role_hashes(record.get("roles") or {}),
        "window": record["window"],
        "aggregation": record.get("aggregation"),
        "git": {"head": (record.get("git") or {}).get("head"), "dirty": (record.get("git") or {}).get("dirty")},
    }
