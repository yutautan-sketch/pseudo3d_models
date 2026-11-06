from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from stage5.evaluation import roles
from stage5.utils.split_contract import SplitContractError

from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 S19-4e-4: the input_check record and what is shared by its two users
# (report 31.3, 33.3, 34.2, 157 R2, 159.3).
#
#   checks/real_h5/check_stage5_s5_19_inputs.py writes the record: the 162
#   train_core + validation H5 passed the existing teacher rules, and their
#   content is bound to the result by file SHA-256 before and after the rules.
#   train_stage5_s5_19.py verifies it (check A: verify_entry) and compares the
#   fingerprint with every earlier attempt of the run (check B: verify_history).
#
# The pins file holds values the management chat accepted after V1 / V2 and the
# preparation reads, which is why it is not a V1 / V2 source and why these are
# not constants. Nothing here writes it, fills it in or adopts an observed value
# (report 159.3-4). Its status inside the file is not the approval: the SHA-256 of
# the whole file, fixed in the approval record, comes in from outside as an
# argument of each entry and is never derived from the file (report 161 E4-R3).
#
# The worker writes a provisional record; only the parent, after every check of
# its own, writes the record the entry accepts (report 161 E4-R2).
# Stops carry fixed codes and no path or video identity. stdlib only.
# ----------------------------------------------------------------------------

RECORD_SCHEMA = "s5_19_input_check_record_v1"
PINS_SCHEMA = "s5_19_real_pins_v1"

STAGE5 = Path(__file__).resolve().parents[2]
PINS_PATH = STAGE5 / "checks" / "real_h5" / "s5_19_real_pins.json"
TRAIN_STAGE5_SH = STAGE5 / "train_stage5.sh"
CHECK_SCRIPTS = ("checks/real_h5/check_stage5_s5_19_inputs.py", "checks/real_h5/check_stage5_s5_19_inputs.sh",
                 "checks/real_h5/s5_19_real_common.py", "stage5/s519/input_check.py")
TEACHER_EXPECTED_PATH = Path("/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime/teacher_preflight_expected_162.json")
INPUT_FILE_COUNT = 162

# The teacher rules are the second <<'PY' block of train_stage5.sh (the first prints the torch directory). Its
# opening line is unique; the body is run unchanged only when it has this SHA-256 (K2).
TEACHER_RULES_START = "  \"${PREFLIGHT_PRIVATE_LOG}\" <<'PY'"
TEACHER_RULES_END = "PY"
TEACHER_RULES_SHA256 = "2ad21b230b6bf0b7b074f5d84729c8b4c49137a1d90407f30639592539d7fbe0"

PINS_SECTIONS: dict[str, dict[str, Any]] = {
    "v1": {"run_id": str, "summary_sha256": "sha256"},
    "v2": {"run_id": str, "summary_sha256": "sha256"},
    "teacher_expected": {"sha256": "sha256", "independent_past_hash": ("matched", "none_recorded")},
    "s5_18_checkpoint": {"sha256": "sha256", "epoch": int, "file_name": str, "provenance_sha256": "sha256"},
}
RECORD_KEYS = frozenset({
    "schema", "status", "contents_unchanged", "split_manifest_sha256", "train_identity_sha256",
    "validation_identity_sha256", "teacher_expected_sha256", "teacher_rules_sha256", "train_stage5_sh_sha256",
    "check_scripts_sha256", "pins_sha256", "input_list_sha256", "identity_set_sha256", "input_content_fingerprint",
    "files", "created_utc", "git", "finalized",
})


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def identity_set_sha256(identities: Sequence[str]) -> str:
    return text_sha256(_canonical(sorted(identities)))


def content_fingerprint(files: Sequence[Mapping[str, str]]) -> str:
    """Of the (identity, content SHA-256) pairs, independent of the order of the list."""
    return text_sha256(_canonical(sorted([str(row["identity"]), str(row["sha256"])] for row in files)))


def scripts_sha256(*, root: Path = STAGE5, names: Sequence[str] = CHECK_SCRIPTS) -> dict[str, str]:
    return {name: file_sha256(Path(root) / name) for name in names}


def extract_teacher_rules(text: str, *, expected_sha256: str = TEACHER_RULES_SHA256) -> str:
    """The body of the block, unchanged, or a stop: no opening line, more than one, no closing line, other hash."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line == TEACHER_RULES_START]
    if len(starts) != 1:
        raise S519Error("input_check_rules_mismatch", f"{len(starts)} opening lines of the teacher rules")
    ends = [i for i in range(starts[0] + 1, len(lines)) if lines[i] == TEACHER_RULES_END]
    if not ends:
        raise S519Error("input_check_rules_mismatch", "the teacher rules have no closing line")
    body = "\n".join(lines[starts[0] + 1:ends[0]]) + "\n"
    if text_sha256(body) != expected_sha256:
        raise S519Error("input_check_rules_mismatch", "the teacher rules differ from the fixed SHA-256")
    return body


def load_pins(path: str | Path | None = None, *, require: Sequence[str] = (),
              approved_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """(pins, SHA-256 of the whole file). Read only. Requiring a section needs the digest fixed by the approval: a file
    with another digest stops, whatever it says about itself. Not approved, an unknown or missing key, a wrong type or
    an empty value in a required section stops; nothing is completed or defaulted."""
    target = Path(path) if path is not None else PINS_PATH
    try:
        raw = target.read_bytes()
        pins = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        raise S519Error("input_check_pins_invalid", "the pins file cannot be read") from None
    digest = hashlib.sha256(raw).hexdigest()
    if require and (not is_sha256(approved_sha256) or approved_sha256 != digest):
        raise S519Error("input_check_pins_invalid", "the pins file is not the one the approval fixed")
    allowed = {"schema", "status", "approval_report_section", *PINS_SECTIONS}
    if not isinstance(pins, dict) or set(pins) != allowed or pins.get("schema") != PINS_SCHEMA:
        raise S519Error("input_check_pins_invalid", "the pins file does not have the fixed schema")
    for section, fields in PINS_SECTIONS.items():
        if not isinstance(pins[section], dict) or set(pins[section]) != set(fields):
            raise S519Error("input_check_pins_invalid", f"the pins section {section} does not have the fixed keys")
    if require:
        if pins["status"] != "approved" or not isinstance(pins["approval_report_section"], str) \
                or not pins["approval_report_section"]:
            raise S519Error("input_check_pins_invalid", "the pins are not approved")
    for section in require:
        for field, kind in PINS_SECTIONS[section].items():
            value = pins[section][field]
            valid = (is_sha256(value) if kind == "sha256"
                     else value in kind if isinstance(kind, tuple)
                     else type(value) is kind and bool(value))
            if not valid:
                raise S519Error("input_check_pins_invalid", f"the pins value {section}.{field} is not filled in")
    return pins, digest


def hash_inputs(paths: Sequence[str | Path]) -> list[dict[str, str]]:
    """(identity, whole-file SHA-256) per file, in list order. The bytes are read, not interpreted."""
    identities = roles.list_identities(paths, label="input_check inputs")
    return [{"identity": identity, "sha256": file_sha256(path)} for identity, path in zip(identities, paths)]


def make_record(*, files: Sequence[Mapping[str, str]], split_manifest_sha256: str, train_identity_sha256: str,
                validation_identity_sha256: str, teacher_expected_sha256: str, teacher_rules_sha256: str,
                train_stage5_sh_sha256: str, check_scripts_sha256: Mapping[str, str], pins_sha256: str,
                input_list_sha256: str, created_utc: str, git: Any) -> dict[str, Any]:
    """The PROVISIONAL record of a check the worker passed; `files` carry `sha256` (before the rules) and `sha256_after`
    (after them). The entry refuses it until the parent has made it final (finalize_record)."""
    rows = [{"identity": row["identity"], "sha256": row["sha256"], "sha256_after": row["sha256_after"]}
            for row in files]
    return {"schema": RECORD_SCHEMA, "status": "provisional", "finalized": None,
            "contents_unchanged": all(row["sha256"] == row["sha256_after"] for row in rows),
            "split_manifest_sha256": split_manifest_sha256, "train_identity_sha256": train_identity_sha256,
            "validation_identity_sha256": validation_identity_sha256,
            "teacher_expected_sha256": teacher_expected_sha256, "teacher_rules_sha256": teacher_rules_sha256,
            "train_stage5_sh_sha256": train_stage5_sh_sha256, "check_scripts_sha256": dict(check_scripts_sha256),
            "pins_sha256": pins_sha256, "input_list_sha256": input_list_sha256,
            "identity_set_sha256": identity_set_sha256([row["identity"] for row in rows]),
            "input_content_fingerprint": content_fingerprint(rows), "files": rows, "created_utc": created_utc,
            "git": git}


def finalize_record(provisional: Mapping[str, Any], *, provisional_sha256: str, run_id: str) -> dict[str, Any]:
    """The record the entry accepts: only the parent calls this, after the child ended well within its limits."""
    return {**provisional, "status": "pass", "finalized": {"provisional_sha256": provisional_sha256, "run_id": run_id}}


def _load_record(path: str | Path) -> tuple[dict[str, Any], str]:
    invalid = "input_check_record_invalid"
    try:
        raw = Path(path).read_bytes()
        record = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        raise S519Error(invalid, "the input_check record cannot be read") from None
    if not isinstance(record, dict) or set(record) != RECORD_KEYS or record.get("schema") != RECORD_SCHEMA:
        raise S519Error(invalid, "the input_check record does not have the fixed schema")
    if record["status"] != "pass" or record["contents_unchanged"] is not True:
        raise S519Error(invalid, "the input_check record is not a passed check")
    finalized = record["finalized"]
    if not isinstance(finalized, dict) or set(finalized) != {"provisional_sha256", "run_id"} \
            or not is_sha256(finalized["provisional_sha256"]) or not isinstance(finalized["run_id"], str):
        raise S519Error(invalid, "the input_check record was not made final by its supervising process")
    files = record["files"]
    if not isinstance(files, list) or not all(
            isinstance(row, dict) and set(row) == {"identity", "sha256", "sha256_after"} and is_sha256(row["sha256"])
            and row["sha256"] == row["sha256_after"] for row in files):
        raise S519Error(invalid, "the file rows of the input_check record are invalid")
    if content_fingerprint(files) != record["input_content_fingerprint"] \
            or identity_set_sha256([row["identity"] for row in files]) != record["identity_set_sha256"]:
        raise S519Error(invalid, "the digests of the input_check record do not match its rows")
    return record, hashlib.sha256(raw).hexdigest()


def verify_entry(record_path: str | Path, *, approved_pins_sha256: str, train_paths: Sequence[str | Path],
                 val_paths: Sequence[str | Path], split_manifest_sha256: str, train_identity_sha256: str,
                 validation_identity_sha256: str,
                 expected_path: str | Path | None = None, pins_path: str | Path | None = None,
                 train_stage5_sh: str | Path | None = None, scripts_root: str | Path = STAGE5,
                 expected_count: int | None = None) -> dict[str, Any]:
    """Check A (after the seal / role checks, before the training Datasets). The cheap comparisons first; the 162
    files are hashed last. Returns what attempt_start records."""
    record, record_sha = _load_record(record_path)
    _pins, pins_sha = load_pins(pins_path, require=("teacher_expected",), approved_sha256=approved_pins_sha256)
    if record["pins_sha256"] != pins_sha:
        raise S519Error("input_check_pins_invalid", "the record was made under other pins")
    pinned = _pins["teacher_expected"]["sha256"]
    try:
        expected_sha = file_sha256(expected_path if expected_path is not None else TEACHER_EXPECTED_PATH)
    except OSError:
        raise S519Error("input_check_expected_mismatch", "the teacher expectation file cannot be read") from None
    if expected_sha != pinned or record["teacher_expected_sha256"] != pinned:
        raise S519Error("input_check_expected_mismatch", "the teacher expectation differs from the approved value")
    source = Path(train_stage5_sh) if train_stage5_sh is not None else TRAIN_STAGE5_SH
    try:
        rules = extract_teacher_rules(source.read_text(encoding="utf-8"))
        scripts = scripts_sha256(root=Path(scripts_root))
    except OSError:
        raise S519Error("input_check_rules_mismatch", "the rules or the check scripts cannot be read") from None
    if text_sha256(rules) != record["teacher_rules_sha256"] or scripts != record["check_scripts_sha256"]:
        raise S519Error("input_check_rules_mismatch", "the record was made with other rules or other scripts")
    if record["split_manifest_sha256"] != split_manifest_sha256 \
            or record["train_identity_sha256"] != train_identity_sha256 \
            or record["validation_identity_sha256"] != validation_identity_sha256:
        raise S519Error("input_check_contract_mismatch", "the record was made for another manifest or role set")
    paths = [*train_paths, *val_paths]
    count = INPUT_FILE_COUNT if expected_count is None else expected_count
    if len(paths) != count:
        raise S519Error("input_check_set_mismatch", f"{len(paths)} input files, {count} expected")
    try:
        identities = roles.list_identities(paths, label="input_check inputs")
    except SplitContractError:
        raise S519Error("input_check_set_mismatch", "a video identity is missing or repeated") from None
    if identity_set_sha256(identities) != record["identity_set_sha256"]:
        raise S519Error("input_check_set_mismatch", "the input set differs from the checked set")
    start = time.perf_counter()
    try:
        files = hash_inputs(paths)
    except OSError:
        raise S519Error("input_content_changed", "an input file cannot be read") from None
    if content_fingerprint(files) != record["input_content_fingerprint"]:
        raise S519Error("input_content_changed", "the content of the input files differs from the checked content")
    return {"record_sha256": record_sha, "input_content_fingerprint": record["input_content_fingerprint"],
            "pins_sha256": pins_sha, "recompute_seconds": round(time.perf_counter() - start, 3)}


def verify_history(ledger: str | Path, current: Mapping[str, Any]) -> int:
    """Check B: every attempt_start of the run names the fingerprint of this launch. A missing value is a stop, never
    completed; a changed record hash alone (input_check run again on the same content) is allowed. Returns the number
    of earlier attempts."""
    path = Path(ledger)
    if not path.is_file():
        return 0
    attempts = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            raise S519Error("input_check_history_broken", "a ledger line is not JSON") from None
        if not isinstance(entry, dict) or entry.get("event") != "attempt_start":
            continue
        attempts += 1
        earlier = entry.get("input_check")
        value = earlier.get("input_content_fingerprint") if isinstance(earlier, dict) else None
        if not is_sha256(value):
            raise S519Error("input_check_history_broken", "an earlier attempt records no input fingerprint")
        if value != current["input_content_fingerprint"]:
            raise S519Error("input_content_changed", "the input content differs from an earlier attempt of the run")
    return attempts
