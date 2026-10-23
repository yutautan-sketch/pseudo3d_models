from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from stage5.evaluation import provenance as prov
from stage5.utils.split_identity import file_sha256

# ----------------------------------------------------------------------------
# S5-19 S19-4d: reading S5-19 evaluation directories (stdlib only, no torch),
# shared by the geometry diagnosis (`evaluate_stage5_geometry.py
# diagnose-s519`) and the comparison CLI. The writer is stage5.s519.records.
#
# Labels (report 11.1, 30.3): fixed epochs <preset>_s<seed>_e05|e10|e20 hold
# validation + train_sanity; a provisional best outside the fixed epochs is
# <preset>_s<seed>_eNN_best and holds validation only. A best at a fixed epoch
# has no directory of its own: its label is an alias of the fixed label and is
# refused here (the caller resolves it to the fixed label).
# ----------------------------------------------------------------------------

EVALUATION_SCHEMA = "stage5_s5_19_evaluation_provenance_v1"
GENERATIONS: dict[str, str] = {"training_retained": "train_stage5_s5_19",
                               "approved_reinference": "infer_stage5_s5_19"}
VIDEO_PREDICTED = "predicted"
VIDEO_EMPTY = "empty_no_window"
COLLECTION_VALIDATION = "validation"
COLLECTION_WITH_SANITY = "validation+train_sanity"
FIXED_EPOCHS: tuple[int, ...] = (5, 10, 20)
WINDOW = {"size": 16, "stride": 8, "include_tail": True}
LABEL = re.compile(r"^(?P<preset>C0|C1-[1-4]|C2-[1-4])_s(?P<seed>042|100|200)_e(?P<epoch>\d{2})(?P<best>_best)?$")


class S519RecordError(ValueError):
    """An S5-19 evaluation record is missing, malformed or disagrees with an expectation."""


def parse_label(label: str) -> dict[str, Any]:
    """Preset, seed, epoch, whether it is a best label, and the collection its directory must hold."""
    match = LABEL.match(label or "")
    if not match:
        raise S519RecordError("label must look like C1-3_s042_e05 or C2-4_s100_e07_best")
    epoch = int(match.group("epoch"))
    best = bool(match.group("best"))
    if not 1 <= epoch <= 20:
        raise S519RecordError("label epoch outside 1..20")
    if best and epoch in FIXED_EPOCHS:
        fixed = label[: -len("_best")]
        raise S519RecordError(f"a best at a fixed epoch is an alias: use the fixed label {fixed!r}")
    if not best and epoch not in FIXED_EPOCHS:
        raise S519RecordError(f"a label without _best must name a fixed epoch {FIXED_EPOCHS}")
    return {"preset": match.group("preset"), "run_seed": int(match.group("seed")), "epoch": epoch, "best": best,
            "collection": COLLECTION_WITH_SANITY if not best else COLLECTION_VALIDATION}


def verify_evaluation_directory(directory: Path, *, label: str, expected_epoch: int,
                                expected_checkpoint_sha256: str,
                                allowed_generations: tuple[str, ...] = ("training_retained",)) -> dict[str, Any]:
    """The directory's own provenance, coverage, artifacts and predictions agree with each other and with the
    caller's expectations (label, epoch, checkpoint hash, collection, window, generation)."""
    directory = Path(directory)
    expected = parse_label(label)
    if expected["epoch"] != int(expected_epoch):
        raise S519RecordError("the label names another epoch than expected")
    path = directory / prov.EVALUATION_PROVENANCE_NAME
    if not path.is_file():
        raise S519RecordError("evaluation_provenance.json is missing")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != EVALUATION_SCHEMA:
        raise S519RecordError(f"evaluation provenance schema {record.get('schema')!r}")
    if record.get("label") != label or record.get("collection") != expected["collection"]:
        raise S519RecordError("the record's label or collection differs from the label's contract")
    generation = record.get("generation")
    if generation not in allowed_generations or record.get("producer") != GENERATIONS.get(generation):
        raise S519RecordError(f"generation {generation!r} / producer not accepted here")
    run = record.get("run") or {}
    if run.get("preset") != expected["preset"] or run.get("run_seed") != expected["run_seed"]:
        raise S519RecordError("the record belongs to another preset or seed")
    checkpoint = record.get("checkpoint") or {}
    if checkpoint.get("epoch") != int(expected_epoch) or checkpoint.get("sha256") != expected_checkpoint_sha256:
        raise S519RecordError("the record's checkpoint epoch or SHA-256 differs from the expected one")
    if record.get("window") != WINDOW:
        raise S519RecordError("the record's window is not 16/8/tail")
    coverage = directory / prov.EVALUATION_COVERAGE_NAME
    if not coverage.is_file() or file_sha256(coverage) != record.get("coverage_sha256"):
        raise S519RecordError("the coverage record is missing or differs from its recorded hash")
    for group in ("artifacts_sha256", "predictions_sha256"):
        for name, digest in (record.get(group) or {}).items():
            target = directory / name
            if not target.is_file() or file_sha256(target) != digest:
                raise S519RecordError(f"{name} is missing or differs from the hash recorded at generation")
    if set(record.get("artifacts_sha256") or {}) != set(prov.EVALUATION_ARTIFACTS):
        raise S519RecordError("the record does not cover every evaluation artifact")
    on_disk = {str(p.relative_to(directory)) for p in (directory / "predictions").rglob("*.npz")} \
        if (directory / "predictions").is_dir() else set()
    if on_disk != set(record.get("predictions_sha256") or {}):
        raise S519RecordError("prediction files on disk differ from the recorded set")
    videos = record.get("videos") or {}
    wanted = {"validation"} if expected["collection"] == COLLECTION_VALIDATION else {"validation", "train_sanity"}
    if set(videos) != wanted:
        raise S519RecordError("the record's video counts do not match its collection")
    return record
