"""S5-19 S19-4e-4: self-check of input_check, of the training entry's checks A / B and of the parent's limits (plan 8).

Synthetic only: no real H5, no real expectation file, no real pins, no GPU. The rules that run are the real block of
train_stage5.sh, extracted and hash-checked as in production, over synthetic teacher-layout H5. Not part of the 43 IDs
and no substitute for V1 / V2 / V3. Prints one JSON line per case and a summary line; exit 0 only when every case passed.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_input_check.py; echo "exit=$?"
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(STAGE5 / "checks" / "real_h5")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_stage5_s5_19_inputs as ins  # noqa: E402
import s5_19_real_common as rc  # noqa: E402
import s5_19_real_read_guard as rg  # noqa: E402
from stage5.s519 import input_check as ic  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402

TEACHER = ins.TEACHER_DEFAULTS["STAGE4_TEACHER"]
EXCLUDED = ins.TEACHER_DEFAULTS["EXPECTED_EXCLUDED_VIDEOS"].split(",")[0]
SEALED_ID = "20990101_999999_1"
QC_NAMES = ("cvat_videos", "cvat_frames", "invalidated_frames", "invalidated_videos", "removed_positive",
            "removed_bbox_rows", "crop_invalidated", "crop_removed", "bound_to")
TRAIN, VAL = 4, 2
COUNT = TRAIN + VAL


def identity(k: int) -> str:
    return f"20990101_{k:06d}_1"


def write_teacher_h5(path: Path, name: str, *, teacher: str = TEACHER, label_value: int | None = None,
                     valid_mask_differs: bool = False, invalidated_keeps_positive: bool = False,
                     manifest_hash: str = "synthetic-xml-manifest") -> None:
    """The layout the rules read: 4 frames of 10 points; frame 0 XML-invalidated, frame 1 crop-invalidated."""
    import h5py
    import numpy as np

    frame_order = np.repeat(np.arange(4, dtype=np.int32), 10)
    labels = np.zeros(40, dtype=np.int8)
    labels[20:25], labels[25:27] = 1, -1
    if label_value is not None:
        labels[30] = label_value
    if invalidated_keeps_positive:
        labels[0] = 1
    valid = labels != -1
    if valid_mask_differs:
        valid = valid.copy()
        valid[39] = not valid[39]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update({"label_mode": "bbox_ranked_global_local", "contour_teacher_schema": teacher,
                             "label_source": teacher, "video_name": name})
        handle.create_dataset("point_cloud/frame_order", data=frame_order)
        handle.create_dataset("annotation/point_label", data=labels)
        handle.create_dataset("annotation/valid_mask", data=valid)
        handle["annotation"].attrs["label_source"] = teacher
        handle.create_dataset("frame_annotation/frame_order", data=np.array([2, 3], dtype=np.int32))
        review = handle.create_group("manual_review_fullvideo_frames")
        review.create_dataset("frame_order", data=np.array([2, 3], dtype=np.int32))
        review.create_dataset("positive_outside_cvat_mask_points", data=np.zeros(2, dtype=np.int32))
        xml = handle.create_group("xml_annotation_invalidation")
        xml.create_dataset("frame_order", data=np.array([0], dtype=np.int32))
        for key, value in (("after_positive_points", 0), ("after_ignore_points", 0), ("before_positive_points", 3),
                           ("removed_frame_annotation_rows", 1)):
            xml.create_dataset(key, data=np.array([value], dtype=np.int32))
        xml.attrs.update({"manifest_sha256": manifest_hash, "manifest_fingerprint": "synthetic-xml-fingerprint",
                          "teacher_version": "bboxrank_v6_cvat_authoritative_xml_invalidation_v1",
                          "source_teacher_version": "bboxrank_v5_cvat_authoritative_v1",
                          "policy": "explicit_deleted_xml_frame_tombstone", "frame_authority": "xml_deletion_manifest"})
        crop = handle.create_group("crop_quality_invalidation")
        crop.create_dataset("frame_order", data=np.array([1], dtype=np.int32))
        for key, value in (("after_positive_points", 0), ("after_ignore_points", 0), ("before_positive_points", 0),
                           ("before_ignore_points", 2), ("removed_frame_annotation_rows", 1)):
            crop.create_dataset(key, data=np.array([value], dtype=np.int32))
        crop.attrs.update({"manifest_sha256": "synthetic-crop-manifest", "manifest_fingerprint": "synthetic-crop-fp",
                           "teacher_version": teacher,
                           "source_teacher_version": "bboxrank_v6_cvat_authoritative_xml_invalidation_v1",
                           "policy": "fully-outside local-crop frame -> all background",
                           "frame_authority": "crop_quality_invalidation_manifest"})


def write_list(path: Path, paths: list[Path]) -> Path:
    path.write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
    return path


class World:
    """Six teacher H5 (four train_core, two validation), a synthetic contract, an expectation and approved pins."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.videos = self.root / "videos"
        self.train = [self.video(k) for k in range(1, TRAIN + 1)]
        self.val = [self.video(k) for k in range(101, 101 + VAL)]
        for path in [*self.train, *self.val]:
            write_teacher_h5(path, path.name.split("_teacher")[0])
        self.train_list = write_list(self.root / "train.txt", self.train)
        self.val_list = write_list(self.root / "val.txt", self.val)
        self.sanity_list = write_list(self.root / "sanity.txt", self.train[:3])
        self.split_pins = self._contract()
        self.expected = self.root / "expected.json"
        self.real_pins = self.root / "real_pins.json"
        self.write_expected()
        self.approve()

    def video(self, k: int) -> Path:
        return self.videos / f"{identity(k)}_teacher.h5"

    def _contract(self) -> Path:
        directory = self.root / "contract"
        directory.mkdir()
        registry = directory / "registry.json"
        registry.write_text(json.dumps({"schema": "stage5_seal_registry_v1", "sealed_video_identities": [SEALED_ID],
                                        "sealed_list_identity_sha256": "sealed-list-hash"}), encoding="utf-8")
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({
            "schema": "stage5_split_contract_v1", "name": "synthetic", "allows_new_training": True,
            "lists": {"train_core": {"identity_sha256": list_identity_sha256(self.train)},
                      "validation": {"identity_sha256": list_identity_sha256(self.val)},
                      "internal_test": {"identity_sha256": "sealed-list-hash"}},
            "sealed_splits": ["internal_test"], "seal_registry_required": True,
            "input_sha256": {"sanity_list": ic.file_sha256(self.sanity_list)}}), encoding="utf-8")
        pins = directory / "pins.json"
        pins.write_text(json.dumps({"schema": "stage5_split_contract_pins_v1", "pins": {
            "seal_registry": {"path": str(registry), "expected_sha256": ic.file_sha256(registry)},
            "synthetic": {"path": str(manifest), "expected_sha256": ic.file_sha256(manifest)}}}), encoding="utf-8")
        return pins

    def write_expected(self, **override: int) -> None:
        n = COUNT
        values = {"input_files": n, "cvat_videos": n, "cvat_frames": 2 * n, "invalidated_frames": n,
                  "invalidated_videos": n, "removed_positive": 3 * n, "removed_bbox_rows": n,
                  "crop_invalidated_frames": n, "crop_invalidated_videos": n, "crop_removed_positive": 0,
                  "crop_removed_ignore": 2 * n, "crop_removed_bbox_rows": n, "videos": n}
        values.update(override)
        self.expected.write_text(json.dumps({
            "schema": "stage5_teacher_preflight_expected_v1", "teacher": TEACHER, "expected": values,
            "bound_to": {"list_manifest": "/synthetic/creation/time/list.txt"}}), encoding="utf-8")

    def approve(self) -> None:
        """Approved pins of the current expectation file."""
        self.real_pins.write_text(json.dumps({
            "schema": ic.PINS_SCHEMA, "status": "approved", "approval_report_section": "synthetic",
            "v1": {"run_id": None, "summary_sha256": None}, "v2": {"run_id": None, "summary_sha256": None},
            "teacher_expected": {"sha256": ic.file_sha256(self.expected), "independent_past_hash": "none_recorded"},
            "s5_18_checkpoint": {"sha256": None, "epoch": 20, "file_name": "checkpoint_epoch_0020.pt",
                                 "provenance_sha256": None}}), encoding="utf-8")
        self.approved = ic.file_sha256(self.real_pins)  # what an approval record would state

    def config(self, **override: Any) -> ins.Config:
        values: dict[str, Any] = dict(
            train_list=self.train_list, val_list=self.val_list, sanity_list=self.sanity_list,
            split_manifest="synthetic", split_pins=self.split_pins, expected_path=self.expected,
            real_pins=self.real_pins, approved_pins_sha256=self.approved, private_root=self.root / "private",
            shared_root=self.root / "shared", expected_count=COUNT)
        values.update(override)
        return ins.Config(**values)

    def private(self, name: str = "e4") -> Path:
        path = self.root / "work" / name
        path.mkdir(parents=True)
        return path

    def entry(self, record: Path, **override: Any) -> dict[str, Any]:
        contract = self.config()
        verified = ins.verify_contract(contract)
        values: dict[str, Any] = dict(
            train_paths=self.train, val_paths=self.val, split_manifest_sha256=verified["split_manifest_sha256"],
            train_identity_sha256=verified["train_identity_sha256"],
            validation_identity_sha256=verified["validation_identity_sha256"], expected_path=self.expected,
            pins_path=self.real_pins, approved_pins_sha256=self.approved, expected_count=COUNT)
        values.update(override)
        return ic.verify_entry(record, **values)

    def passed_record(self, name: str = "e4", run_id: str = "20990101T000000Z") -> Path:
        """What the worker and then the parent do on success."""
        private = self.private(name)
        result = ins.execute(self.config(), private)
        target, _left = ins.write_final_record(private, ins.prepare_final(self.config(), private, result, run_id))
        return target


@contextlib.contextmanager
def world() -> Any:
    with tempfile.TemporaryDirectory(prefix="s519_input_check_") as tmp:
        yield World(Path(tmp))


def code_of(fn: Callable[[], Any]) -> str | None:
    """The fixed code of the stop fn raises; None when it returns."""
    try:
        fn()
    except (rc.RealCheckError, S519Error) as error:
        return error.code
    return None


def flip_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))


# ---- the rules ---------------------------------------------------------------------------------------------------


def rules_cases(case) -> None:
    with world() as w:
        private = w.private()
        result = ins.execute(w.config(), private)
        case("rules:synthetic_set_passes", result["file_count"] == COUNT and (private / ins.PROVISIONAL_NAME).is_file()
             and not (private / ins.RECORD_NAME).exists() and result["contents_unchanged"] is True)
        case("rules:temporary_list_removed", not (private / ins.TEMPORARY_LIST_NAME).exists())
        case("rules:qc_only_in_private_log", any(n in (private / ins.RULES_LOG).read_text() for n in QC_NAMES)
             and not any(n in json.dumps(result) for n in QC_NAMES))

    def changed(name: str, change: Callable[[World], None], *, rewrite_expected: bool = False) -> None:
        with world() as w:
            change(w)
            if rewrite_expected:
                w.approve()
            private = w.private()
            got = code_of(lambda: ins.execute(w.config(), private))
            case(f"rules:{name}", got == "teacher_rules_failed" and not (private / ins.PROVISIONAL_NAME).exists(), str(got))

    target = lambda w: w.train[0]  # noqa: E731
    name_of = lambda w: target(w).name.split("_teacher")[0]  # noqa: E731
    changed("teacher_name", lambda w: write_teacher_h5(target(w), name_of(w), teacher="another_teacher"))
    changed("label_value", lambda w: write_teacher_h5(target(w), name_of(w), label_value=5))
    changed("valid_mask", lambda w: write_teacher_h5(target(w), name_of(w), valid_mask_differs=True))
    changed("invalidated_frame_keeps_positive",
            lambda w: write_teacher_h5(target(w), name_of(w), invalidated_keeps_positive=True))
    changed("manifest_identity", lambda w: write_teacher_h5(target(w), name_of(w), manifest_hash="another"))
    changed("excluded_video", lambda w: write_teacher_h5(target(w), EXCLUDED))
    changed("count", lambda w: w.write_expected(input_files=COUNT + 1), rewrite_expected=True)
    changed("qc_total", lambda w: w.write_expected(cvat_frames=1), rewrite_expected=True)


# ---- how the rules are run -----------------------------------------------------------------------------------------


def execution_cases(case) -> None:
    real = ic.TRAIN_STAGE5_SH.read_text(encoding="utf-8")
    rules = ic.extract_teacher_rules(real)
    case("exec:real_block_has_the_pinned_hash", ic.text_sha256(rules) == ic.TEACHER_RULES_SHA256)
    case("exec:other_hash_refused", code_of(lambda: ic.extract_teacher_rules(real.replace(
        "Unexpected labels in", "Unexpected labels: in"))) == "input_check_rules_mismatch")
    case("exec:no_opening_line", code_of(lambda: ic.extract_teacher_rules(real.replace(
        ic.TEACHER_RULES_START, "  x"))) == "input_check_rules_mismatch")
    case("exec:two_opening_lines", code_of(lambda: ic.extract_teacher_rules(
        real + "\n" + ic.TEACHER_RULES_START + "\nPY\n")) == "input_check_rules_mismatch")
    start = real.index(ic.TEACHER_RULES_START)
    case("exec:no_closing_line", code_of(lambda: ic.extract_teacher_rules(
        real[:start] + ic.TEACHER_RULES_START + "\nprint(1)\n")) == "input_check_rules_mismatch")

    with world() as w:
        seen: dict[str, Any] = {}

        def observe(cfg, rules_text, arguments, private_dir):
            seen.update(rules=rules_text, arguments=list(arguments))
            ins.run_rules(cfg, rules_text, arguments, private_dir)

        ins.execute(w.config(rules_runner=observe), w.private())
        arguments = seen["arguments"]
        case("exec:twenty_arguments_emit_empty", len(arguments) == 20 and arguments[18] == ""
             and arguments[17] == str(w.expected) and arguments[3] == TEACHER)
        case("exec:unchanged_body", ic.text_sha256(seen["rules"]) == ic.TEACHER_RULES_SHA256)
        changed_sh = w.root / "train_stage5_changed.sh"
        changed_sh.write_text(real.replace('EXPECTED_CVAT_VIDEOS:-58', 'EXPECTED_CVAT_VIDEOS:-59'), encoding="utf-8")
        case("exec:default_changed_refused",
             code_of(lambda: ins.teacher_rules(w.config(train_stage5_sh=changed_sh))) == "teacher_defaults_changed")
        other = w.config(rules_sha256="0" * 64)
        private = w.private("other_hash")
        case("exec:hash_mismatch_runs_nothing", code_of(lambda: ins.execute(other, private)) == "teacher_rules_mismatch"
             and not (private / ins.RULES_STDOUT).exists())

    for name in ins.FORBIDDEN_ENVIRONMENT:
        with mock_environment(name, "x"):
            refused = code_of(lambda: ins.check_environment(os.environ))
        case(f"exec:environment_{name}", refused == "forbidden_environment")
    with mock_environment("EMIT_TEACHER_EXPECTED", "x"), world() as w:
        private = w.private()
        case("exec:emit_environment_stops_before_the_rules",
             code_of(lambda: ins.execute(w.config(), private)) == "forbidden_environment"
             and not (private / ins.RULES_STDOUT).exists())

    with world() as w:
        w.expected.unlink()
        private = w.private()
        case("exec:expectation_missing", code_of(lambda: ins.execute(w.config(), private)) == "teacher_expected_missing")
    with world() as w:
        w.write_expected(cvat_frames=1)       # the file changed; the pins did not
        before = w.real_pins.read_bytes()
        private = w.private()
        got = code_of(lambda: ins.execute(w.config(), private))
        case("exec:expectation_differs_from_pin_not_adopted", got == "teacher_expected_mismatch"
             and w.real_pins.read_bytes() == before and not (private / ins.RULES_STDOUT).exists(), str(got))
    with world() as w:
        record = w.passed_record("first")
        before = record.read_bytes()
        got = code_of(lambda: ins.execute(w.config(), record.parent))
        case("exec:existing_record_not_overwritten", got == "record_exists" and record.read_bytes() == before, str(got))
    with world() as w:
        before = w.real_pins.read_bytes()
        ins.execute(w.config(), w.private())
        case("exec:a_passed_check_does_not_write_the_pins", w.real_pins.read_bytes() == before)
    with world() as w:
        private = w.private()
        got = code_of(lambda: ins.execute(w.config(approved_pins_sha256="0" * 64), private))
        case("exec:unapproved_digest_runs_nothing", got == "pins_invalid" and not (private / ins.RULES_STDOUT).exists(), str(got))


@contextlib.contextmanager
def mock_environment(name: str, value: str) -> Any:
    saved = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if saved is None:
            del os.environ[name]
        else:
            os.environ[name] = saved


# ---- pins ----------------------------------------------------------------------------------------------------------

APPROVED_PINS_SHA256 = "7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690"  # report 242.5 (approval)


def pins_cases(case) -> None:
    require = ("teacher_expected",)

    def edited(change: Callable[[dict[str, Any]], None]) -> str | None:
        with world() as w:
            pins = json.loads(w.real_pins.read_text())
            change(pins)
            w.real_pins.write_text(json.dumps(pins))
            # The digest is approved here, so that each case is about the content.
            digest = ic.file_sha256(w.real_pins)
            return code_of(lambda: ic.load_pins(w.real_pins, require=require, approved_sha256=digest))

    code = "input_check_pins_invalid"
    case("pins:approved_loads", edited(lambda p: None) is None)
    case("pins:unapproved", edited(lambda p: p.update(status="unapproved")) == code)
    case("pins:no_approval_section", edited(lambda p: p.update(approval_report_section=None)) == code)
    case("pins:unfilled", edited(lambda p: p["teacher_expected"].update(sha256=None)) == code)
    case("pins:wrong_type", edited(lambda p: p["teacher_expected"].update(sha256=123)) == code)
    case("pins:short_hash", edited(lambda p: p["teacher_expected"].update(sha256="abc")) == code)
    case("pins:unknown_value", edited(lambda p: p["teacher_expected"].update(independent_past_hash="assumed")) == code)
    case("pins:extra_key", edited(lambda p: p.update(threshold=1)) == code)
    case("pins:missing_section", edited(lambda p: p.pop("v2")) == code)
    with world() as w:
        case("pins:missing_file", code_of(lambda: ic.load_pins(w.root / "absent.json")) == code)
        original = w.approved
        pins = json.loads(w.real_pins.read_text())
        pins["teacher_expected"]["sha256"] = "a" * 64  # status and section stay as they were: it only says it is approved
        w.real_pins.write_text(json.dumps(pins))
        case("pins:status_and_section_right_digest_not", pins["status"] == "approved" and code_of(
            lambda: ic.load_pins(w.real_pins, require=require, approved_sha256=original)) == code)
        current = ic.file_sha256(w.real_pins)
        case("pins:digest_of_the_file_itself_is_not_implied", code_of(
            lambda: ic.load_pins(w.real_pins, require=require)) == code
            and code_of(lambda: ic.load_pins(w.real_pins, require=require, approved_sha256="")) == code
            and code_of(lambda: ic.load_pins(w.real_pins, require=require, approved_sha256=current.upper())) == code)
    # Report 321.3: since commit 5611169 the committed pins are the ones approved in report 242. The expected digest is
    # the approved value written here, never derived from the file at run time; the file's own claims do not approve it.
    committed, digest = ic.load_pins(ic.PINS_PATH)
    loaded = code_of(lambda: ic.load_pins(ic.PINS_PATH, require=require, approved_sha256=APPROVED_PINS_SHA256))
    case("pins:the_committed_file_is_the_approved_one", committed["status"] == "approved"
         and committed["approval_report_section"] == "242" and digest == APPROVED_PINS_SHA256 and loaded is None
         and code_of(lambda: ic.load_pins(ic.PINS_PATH, require=require)) == code
         and code_of(lambda: ic.load_pins(ic.PINS_PATH, require=require, approved_sha256="")) == code
         and code_of(lambda: ic.load_pins(ic.PINS_PATH, require=require, approved_sha256="0" * 64)) == code
         and code_of(lambda: ic.load_pins(ic.PINS_PATH, require=require,
                                          approved_sha256=APPROVED_PINS_SHA256.upper())) == code,
         f"{committed.get('status')} {committed.get('approval_report_section')} {digest} {loaded}")


# ---- changes during the check -------------------------------------------------------------------------------------


def change_cases(case) -> None:
    def during(name: str, change: Callable[[World], None]) -> None:
        with world() as w:
            def runner(cfg, rules, arguments, private_dir):
                ins.run_rules(cfg, rules, arguments, private_dir)  # the rules really pass
                change(w)

            private = w.private()
            got = code_of(lambda: ins.execute(w.config(rules_runner=runner), private))
            case(f"during:{name}", got == "input_changed_during_check" and not (private / ins.PROVISIONAL_NAME).exists()
                 and not (private / ins.TEMPORARY_LIST_NAME).exists(), str(got))

    during("one_byte", lambda w: flip_byte(w.val[0]))
    during("deleted", lambda w: w.train[1].unlink())
    during("expectation_changed", lambda w: flip_byte(w.expected))


# ---- the order: nothing opened before the contract ------------------------------------------------------------------


OPENED: list[str] = []
WATCHING = [False]


def _audit(event: str, args: tuple) -> None:
    if WATCHING[0] and event == "open" and args and str(args[0]).endswith(".h5"):
        OPENED.append(str(args[0]))


def order_cases(case) -> None:
    import h5py

    sys.addaudithook(_audit)

    def nothing_opened(name: str, change: Callable[[World], None], want: str) -> None:
        with world() as w:
            change(w)
            private = w.private()
            calls: list[str] = []
            real_file, real_hash = h5py.File, ic.file_sha256

            def counting_file(*args, **kwargs):
                calls.append("h5py.File")
                return real_file(*args, **kwargs)

            def counting_hash(path):
                if str(path).endswith(".h5"):
                    calls.append("hash")
                return real_hash(path)

            OPENED.clear()
            WATCHING[0] = True
            h5py.File, ic.file_sha256 = counting_file, counting_hash
            try:
                got = code_of(lambda: ins.execute(w.config(), private))
            finally:
                h5py.File, ic.file_sha256 = real_file, real_hash
                WATCHING[0] = False
            case(f"order:{name}", got == want and not calls and not OPENED, f"{got} {calls} {OPENED[:2]}")

    def sealed(w: World) -> None:
        path = w.videos / f"{SEALED_ID}_teacher.h5"
        write_teacher_h5(path, SEALED_ID)
        write_list(w.train_list, [*w.train[:-1], path])

    nothing_opened("sealed_video", sealed, "sealed_or_unidentified_input")
    nothing_opened("role_swapped", lambda w: write_list(w.train_list, list(reversed(w.train))), "role_identity_mismatch")
    nothing_opened("list_missing", lambda w: w.val_list.unlink(), "list_unreadable")
    nothing_opened("unpinned_contract", lambda w: w.split_pins.write_text("{}"), "contract_unresolved")

    with world() as w:
        calls = []
        real_file = h5py.File

        def counting(*args, **kwargs):
            calls.append(1)
            return real_file(*args, **kwargs)

        h5py.File = counting
        try:
            ic.hash_inputs(w.train)
        finally:
            h5py.File = real_file
        case("order:hashing_reads_bytes_not_h5", not calls)


# ---- the record at the training entry: check A ------------------------------------------------------------------------


def entry_cases(case) -> None:
    with world() as w:
        record = w.passed_record()
        info = w.entry(record)
        case("entry:passes", info["input_content_fingerprint"] == json.loads(record.read_text())["input_content_fingerprint"]
             and info["record_sha256"] == ic.file_sha256(record) and ic.is_sha256(info["pins_sha256"])
             and info["recompute_seconds"] >= 0)
        case("entry:record_not_found", code_of(lambda: w.entry(w.root / "absent.json")) == "input_check_record_invalid")

        def edited_record(name: str, change: Callable[[dict[str, Any]], None], want: str) -> None:
            data = json.loads(record.read_text())
            change(data)
            other = w.root / f"edited_{name}.json"
            other.write_text(json.dumps(data))
            got = code_of(lambda: w.entry(other))
            case(f"entry:{name}", got == want, str(got))

        invalid = "input_check_record_invalid"
        edited_record("failed_record", lambda r: r.update(status="fail"), invalid)
        edited_record("contents_changed_record", lambda r: r.update(contents_unchanged=False), invalid)
        edited_record("schema", lambda r: r.update(schema="other"), invalid)
        edited_record("extra_key", lambda r: r.update(extra=1), invalid)
        edited_record("row_before_after_differ", lambda r: r["files"][0].update(sha256_after="0" * 64), invalid)
        edited_record("fingerprint_altered", lambda r: r.update(input_content_fingerprint="0" * 64), invalid)
        edited_record("identity_digest_altered", lambda r: r.update(identity_set_sha256="0" * 64), invalid)
        edited_record("provisional_status", lambda r: r.update(status="provisional"), invalid)
        edited_record("not_made_final", lambda r: r.update(finalized=None), invalid)
        edited_record("finalized_altered", lambda r: r.update(finalized={"run_id": "x"}), invalid)
        edited_record("other_pins", lambda r: r.update(pins_sha256="0" * 64), "input_check_pins_invalid")
        edited_record("other_rules", lambda r: r.update(teacher_rules_sha256="0" * 64), "input_check_rules_mismatch")
        edited_record("other_script", lambda r: r["check_scripts_sha256"].update(
            {ic.CHECK_SCRIPTS[0]: "0" * 64}), "input_check_rules_mismatch")
        edited_record("other_expectation", lambda r: r.update(teacher_expected_sha256="0" * 64),
                      "input_check_expected_mismatch")
        broken = w.root / "broken.json"
        broken.write_text("{")
        case("entry:broken_json", code_of(lambda: w.entry(broken)) == invalid)
        case("entry:other_manifest", code_of(lambda: w.entry(record, split_manifest_sha256="0" * 64))
             == "input_check_contract_mismatch")
        case("entry:other_train_role", code_of(lambda: w.entry(record, train_identity_sha256="0" * 64))
             == "input_check_contract_mismatch")
        case("entry:other_validation_role", code_of(lambda: w.entry(record, validation_identity_sha256="0" * 64))
             == "input_check_contract_mismatch")
        case("entry:fewer_files", code_of(lambda: w.entry(record, train_paths=w.train[:-1]))
             == "input_check_set_mismatch")
        case("entry:repeated_file", code_of(lambda: w.entry(record, train_paths=[*w.train[:-1], w.train[0]]))
             == "input_check_set_mismatch")
        other_video = w.video(50)
        write_teacher_h5(other_video, identity(50))
        case("entry:other_file", code_of(lambda: w.entry(record, train_paths=[*w.train[:-1], other_video]))
             == "input_check_set_mismatch")
        changed_sh = w.root / "changed.sh"
        changed_sh.write_text(ic.TRAIN_STAGE5_SH.read_text(encoding="utf-8").replace(
            "Unexpected labels in", "Unexpected labels: in"), encoding="utf-8")
        case("entry:rules_changed_since", code_of(lambda: w.entry(record, train_stage5_sh=changed_sh))
             == "input_check_rules_mismatch")
        saved = w.expected.read_bytes()
        flip_byte(w.expected)
        case("entry:expectation_changed_since", code_of(lambda: w.entry(record)) == "input_check_expected_mismatch")
        w.expected.write_bytes(saved)
        pins = json.loads(w.real_pins.read_text())
        approved = w.real_pins.read_bytes()
        pins["approval_report_section"] = "another"
        w.real_pins.write_text(json.dumps(pins))
        case("entry:pins_file_replaced", code_of(lambda: w.entry(record)) == "input_check_pins_invalid")
        new_digest = ic.file_sha256(w.real_pins)
        case("entry:pins_replaced_and_digest_approved_record_still_differs", code_of(
            lambda: w.entry(record, approved_pins_sha256=new_digest)) == "input_check_pins_invalid")
        w.real_pins.write_bytes(approved)
        case("entry:other_approved_digest", code_of(lambda: w.entry(record, approved_pins_sha256="0" * 64))
             == "input_check_pins_invalid")
        flip_byte(w.val[0])
        case("entry:same_path_one_byte_changed", code_of(lambda: w.entry(record)) == "input_content_changed")
        flip_byte(w.val[0])
        case("entry:restored_passes", code_of(lambda: w.entry(record)) is None)
        w.val[0].unlink()
        case("entry:file_gone", code_of(lambda: w.entry(record)) == "input_content_changed")


# ---- earlier attempts: check B --------------------------------------------------------------------------------------


def history_cases(case) -> None:
    good = "a" * 64
    current = {"input_content_fingerprint": good}

    def ledger(*lines: Any) -> Path:
        path = Path(tempfile.mkdtemp(prefix="s519_ledger_")) / "ledger.jsonl"
        path.write_text("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines), encoding="utf-8")
        return path

    def start(value: Any, record: str = "b" * 64) -> dict[str, Any]:
        return {"event": "attempt_start", "input_check": {"input_content_fingerprint": value, "record_sha256": record}}

    other = {"event": "epoch_complete"}
    case("history:no_ledger", ic.verify_history(Path(tempfile.gettempdir()) / "s519_no_ledger_here", current) == 0)
    case("history:all_attempts_agree", ic.verify_history(ledger(start(good), other, start(good)), current) == 2)
    case("history:record_hash_alone_may_change", ic.verify_history(ledger(start(good, "c" * 64), start(good)), current) == 2)
    case("history:first_attempt_differs", code_of(lambda: ic.verify_history(ledger(start("d" * 64), start(good)), current))
         == "input_content_changed")
    case("history:last_attempt_differs", code_of(lambda: ic.verify_history(ledger(start(good), start("d" * 64)), current))
         == "input_content_changed")
    case("history:value_missing_not_completed", code_of(lambda: ic.verify_history(
        ledger({"event": "attempt_start"}), current)) == "input_check_history_broken")
    case("history:value_not_a_hash", code_of(lambda: ic.verify_history(ledger(start("short")), current))
         == "input_check_history_broken")
    case("history:broken_line", code_of(lambda: ic.verify_history(ledger(start(good), "{"), current))
         == "input_check_history_broken")


# ---- the four modes of the training CLI -------------------------------------------------------------------------------


class CliWorld:
    """A synthetic run (FX-STUB, CPU) whose _inputs is replaced as in V1 but whose check A and B are the real ones."""

    def __init__(self, root: Path) -> None:
        import s5_19_v1_fixtures as fx

        self.fx = fx
        self.root = Path(root)
        self.run = fx.SyntheticRun(self.root / "cli")
        self.inputs = self.run.inputs()
        self.expected = self.root / "expected.json"
        self.expected.write_text('{"synthetic": true}')
        self.pins = self.root / "pins.json"
        self.pins.write_text(json.dumps({
            "schema": ic.PINS_SCHEMA, "status": "approved", "approval_report_section": "synthetic",
            "v1": {"run_id": None, "summary_sha256": None}, "v2": {"run_id": None, "summary_sha256": None},
            "teacher_expected": {"sha256": ic.file_sha256(self.expected), "independent_past_hash": "none_recorded"},
            "s5_18_checkpoint": {"sha256": None, "epoch": 20, "file_name": "checkpoint_epoch_0020.pt",
                                 "provenance_sha256": None}}))
        self.order: list[str] = []
        self.out = self.root / "out"

    @property
    def paths(self) -> list[Path]:
        return [*self.run.train, *self.run.val]

    def record(self, name: str, *, stamp: str = "2099-01-01T00:00:00Z") -> Path:
        before = ic.hash_inputs(self.paths)
        rules = ic.extract_teacher_rules(ic.TRAIN_STAGE5_SH.read_text(encoding="utf-8"))
        record = ic.make_record(
            files=[{**row, "sha256_after": row["sha256"]} for row in before],
            split_manifest_sha256=self.inputs["split_manifest_sha256"],
            train_identity_sha256=self.inputs["train_identity_sha256"],
            validation_identity_sha256=self.inputs["validation_identity_sha256"],
            teacher_expected_sha256=ic.file_sha256(self.expected), teacher_rules_sha256=ic.text_sha256(rules),
            train_stage5_sh_sha256=ic.file_sha256(ic.TRAIN_STAGE5_SH), check_scripts_sha256=ic.scripts_sha256(),
            pins_sha256=ic.file_sha256(self.pins), input_list_sha256="0" * 64, created_utc=stamp, git={})
        record = ic.finalize_record(record, provisional_sha256="0" * 64, run_id="20990101T000000Z")
        target = self.root / f"{name}.json"
        target.write_text(json.dumps(record))
        return target

    def main(self, record: Path, mode: str, stop: int, *, extra: list[tuple[Any, str, Any]] = (),
             approved: str | None = None) -> int:
        import train_stage5_s5_19 as cli
        from stage5.s519.state import load_initial_artifact

        self.fx.install_stub_backbone()
        argv = self.run.argv("C0", 42, mode, stop, self.out)
        argv[argv.index("--input_check_record") + 1] = str(record)
        argv[argv.index("--approved_pins_sha256") + 1] = approved or ic.file_sha256(self.pins)
        real_entry = functools.partial(ic.verify_entry, expected_path=self.expected, pins_path=self.pins,
                                       expected_count=len(self.paths))

        def entry(*args, **kwargs):
            self.order.append("check_a")
            return real_entry(*args, **kwargs)

        def history(*args, **kwargs):
            self.order.append("check_b")
            return ic.verify_history(*args, **kwargs)

        def dataset(*args, **kwargs):
            self.order.append("dataset")
            return real_dataset(*args, **kwargs)

        real_dataset = cli.make_s519_dataset
        load = functools.partial(load_initial_artifact, expected_sha256=self.run.artifact_sha256)
        patches = [(cli, "_inputs", self.run.inputs), (cli, "load_initial_artifact", load), (cli, "verify_entry", entry),
                   (cli, "verify_history", history), (cli, "make_s519_dataset", dataset), *extra]
        managers = [self.fx.patched(*p) for p in patches]
        with contextlib.ExitStack() as stack:
            for manager in managers:
                stack.enter_context(manager)
            return cli.main(argv)

    def starts(self) -> list[dict[str, Any]]:
        run = self.fx.run_dir(self.out, "C0", 42)
        return [e for e in map(json.loads, run.ledger.read_text(encoding="utf-8").splitlines())
                if e.get("event") == "attempt_start"]


def cli_cases(case) -> None:
    def code(fn: Callable[[], Any]) -> str | None:
        return code_of(fn)

    with tempfile.TemporaryDirectory(prefix="s519_input_cli_") as tmp:
        w = CliWorld(Path(tmp) / "a")
        first = w.record("first")
        case("cli:new_refused_without_a_record", code(lambda: w.main(w.root / "absent.json", "new", 1))
             == "input_check_record_invalid" and "dataset" not in w.order)
        w.order.clear()
        case("cli:new_refused_with_another_digest", code(lambda: w.main(first, "new", 1, approved="0" * 64))
             == "input_check_pins_invalid" and "dataset" not in w.order)
        w.order.clear()
        case("cli:new_runs", w.main(first, "new", 1) == 0)
        starts = w.starts()
        fingerprint = json.loads(first.read_text())["input_content_fingerprint"]
        case("cli:new_records_the_check", len(starts) == 1 and starts[0]["mode"] == "new"
             and starts[0]["input_check"]["input_content_fingerprint"] == fingerprint
             and starts[0]["input_check"]["record_sha256"] == ic.file_sha256(first)
             and "recompute_seconds" in starts[0]["input_check"] and "pins_sha256" in starts[0]["input_check"])
        run_json = json.loads(w.fx.run_dir(w.out, "C0", 42).run_json.read_text())
        case("cli:not_in_identity", "input_check" not in run_json and "input_content_fingerprint" not in run_json)
        case("cli:order_new", w.order == ["check_a", "dataset", "dataset", "dataset"], str(w.order))
        again = w.record("again", stamp="2099-01-02T00:00:00Z")
        w.order.clear()
        case("cli:resume_with_a_repeated_check", w.main(again, "resume", 2) == 0 and ic.file_sha256(again) != ic.file_sha256(first))
        case("cli:order_resume", w.order[:3] == ["check_a", "check_b", "dataset"], str(w.order))
        starts = w.starts()
        case("cli:record_hash_changed_fingerprint_same", len(starts) == 2
             and starts[1]["input_check"]["record_sha256"] == ic.file_sha256(again)
             and starts[1]["input_check"]["input_content_fingerprint"] == fingerprint)
        data = w.run.val[0]
        saved = data.read_bytes()
        flip_byte(data)
        w.order.clear()
        case("cli:resume_refused_by_check_a", code(lambda: w.main(again, "resume", 3)) == "input_content_changed"
             and w.order == ["check_a"], str(w.order))
        changed = w.record("changed_content")
        w.order.clear()
        case("cli:resume_refused_by_check_b", code(lambda: w.main(changed, "resume", 3)) == "input_content_changed"
             and w.order == ["check_a", "check_b"], str(w.order))
        case("cli:refused_attempts_not_recorded", len(w.starts()) == 2)
        data.write_bytes(saved)

    with tempfile.TemporaryDirectory(prefix="s519_input_cli_") as tmp:
        import train_stage5_s5_19 as cli

        w = CliWorld(Path(tmp) / "b")
        first = w.record("first")

        def boom(*_a, **_k):
            raise RuntimeError("injected failure before epoch 1 completed")

        failed = False
        try:
            w.main(first, "new", 1, extra=[(cli, "predict_split", boom)])
        except RuntimeError:
            failed = True
        case("cli:restart_setup_failed_first_attempt", failed)
        data = w.run.train[0]
        saved = data.read_bytes()
        flip_byte(data)
        changed = w.record("changed_content")
        w.order.clear()
        case("cli:restart_refused_by_check_b", code(lambda: w.main(changed, "resume", 1)) == "input_content_changed"
             and "dataset" not in w.order, str(w.order))
        data.write_bytes(saved)
        case("cli:restart_runs", w.main(first, "resume", 1) == 0)
        case("cli:restart_mode", [s["mode"] for s in w.starts()] == ["new", "restart_before_first_epoch"])

    with tempfile.TemporaryDirectory(prefix="s519_input_cli_") as tmp:
        w = CliWorld(Path(tmp) / "c")
        first = w.record("first")
        case("cli:full_run", w.main(first, "new", 20) == 0)
        run = w.fx.run_dir(w.out, "C0", 42)
        lines = [line for line in run.ledger.read_text(encoding="utf-8").splitlines()
                 if json.loads(line).get("event") != "run_complete"]
        run.ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (run.root / "aux_best.json").unlink()
        data = w.run.val[0]
        saved = data.read_bytes()
        flip_byte(data)
        case("cli:finalize_refused_by_check_a", code(lambda: w.main(first, "resume", 20)) == "input_content_changed")
        changed = w.record("changed_content")
        w.order.clear()
        case("cli:finalize_refused_by_check_b", code(lambda: w.main(changed, "resume", 20)) == "input_content_changed"
             and w.order == ["check_a", "check_b"], str(w.order))
        data.write_bytes(saved)
        repeated = w.record("repeated", stamp="2099-01-03T00:00:00Z")
        case("cli:finalize_runs", w.main(repeated, "resume", 20) == 0)
        starts = w.starts()
        case("cli:finalize_records_the_check", starts[-1]["mode"] == "finalize_only"
             and starts[-1]["input_check"]["record_sha256"] == ic.file_sha256(repeated)
             and (run.root / "aux_best.json").is_file())


# ---- the limits and the shared side --------------------------------------------------------------------------------


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie of another parent counts as gone
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


def supervision_cases(case) -> None:
    py = sys.executable

    template = "import json,os\nd=os.environ['D']\n"

    def stage(body: str, **kw: Any) -> rc.ChildResult:
        directory = Path(tempfile.mkdtemp(prefix="s519_child_")) / "stage"
        limits = rc.Limits(kw.get("walltime", 30.0), kw.get("private", 1024 * 1024), poll_seconds=kw.get("poll", 0.1),
                           term_grace_seconds=1.0)
        env = rc.child_environment({"D": str(directory)})
        return rc.run_child([py, "-c", template + body], env=env, cwd=Path(tempfile.gettempdir()),
                            private_dir=directory, limits=limits)

    def writes(code: Any, result: Any = None) -> str:
        return f"open(d+'/outcome_DO_NOT_SHARE.json','w').write(json.dumps({{'code':{code!r},'result':{result!r}}}));"

    done = stage(writes(None, {"a": 1}))
    case("limit:finished_child", done.code is None and done.result == {"a": 1})
    case("limit:no_outcome_is_a_failure", stage("pass").code == "child_failed")
    case("limit:reported_code", stage(writes("input_unreadable") + "raise SystemExit(3)").code == "input_unreadable")
    case("limit:unknown_code_not_passed_on", stage(writes("some text with /a/path")).code == "child_failed")
    case("limit:non_zero_exit_without_code", stage(writes(None, {"a": 1}) + "raise SystemExit(9)").code == "child_failed")
    case("limit:killed_by_signal", stage(writes(None) + "os.kill(os.getpid(),9)").code == "child_failed")
    late = stage(writes(None, {"a": 1}), walltime=30.0)
    case("limit:in_time_success", late.code is None and late.result == {"a": 1})
    # A long poll: the child ends well after the limit but before the next poll. The wait is bounded by the time left, so a
    # real child is stopped at the limit; the clock below gets at the check made when a child has just ended.
    bounded = time.monotonic()
    stopped_early = stage("import time;time.sleep(5)\n" + writes(None, {"a": 1}), walltime=0.5, poll=60.0)
    case("limit:wait_bounded_by_the_time_left", stopped_early.code == "walltime_exceeded"
         and time.monotonic() - bounded < 10, str(stopped_early.code))

    def clocked(ticks: list[float], body: str) -> rc.ChildResult:
        real, values = rc._now, iter(ticks)
        last = [ticks[-1]]

        def fake() -> float:
            last[0] = next(values, last[0])
            return last[0]

        rc._now = fake
        try:
            return stage(body, walltime=10.0, poll=60.0)
        finally:
            rc._now = real

    # start, time left at the wait, then the check on the child having ended.
    over = clocked([0.0, 0.0, 11.0], writes(None, {"a": 1}))
    case("limit:ended_well_after_the_budget", over.code == "walltime_exceeded" and over.result == {"a": 1}, str(over.code))
    within = clocked([0.0, 0.0, 9.0], writes(None, {"a": 1}))
    case("limit:ended_well_within_the_budget", within.code is None and within.result == {"a": 1}, str(within.code))
    start = time.monotonic()
    timed = stage("import time;time.sleep(120)", walltime=0.5)
    case("limit:walltime", timed.code == "walltime_exceeded" and time.monotonic() - start < 20)
    stubborn = stage("import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(120)", walltime=0.5)
    case("limit:walltime_ignoring_sigterm", stubborn.code == "walltime_exceeded")
    pid_file = Path(tempfile.mkdtemp(prefix="s519_pid_")) / "pid"
    grandchild = stage("import subprocess,sys,time;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);"
                       f"open({str(pid_file)!r},'w').write(str(p.pid));time.sleep(120)", walltime=3.0)
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    case("limit:whole_group_stopped_and_reaped", grandchild.code == "walltime_exceeded" and not _alive(pid))
    big = "b'x'*200000"
    efbig = stage(f"open(d+'/big','wb').write({big})", private=100000)
    case("limit:one_file_efbig", efbig.code == "private_file_limit_exceeded", str(efbig.code))
    sigxfsz = stage(f"import signal;signal.signal(signal.SIGXFSZ,signal.SIG_DFL);open(d+'/big','wb').write({big})",
                    private=100000)
    case("limit:one_file_sigxfsz", sigxfsz.code == "private_file_limit_exceeded", str(sigxfsz.code))
    total = stage("import time\nfor i in range(50):\n    open(d+f'/f{i}','wb').write(b'x'*9000);time.sleep(0.05)\n"
                  "time.sleep(120)", private=20000)
    case("limit:directory_total_polled", total.code == "private_output_limit_exceeded", str(total.code))
    total_after = stage("for i in range(5):\n    open(d+f'/f{i}','wb').write(b'x'*9000)\n" + writes(None), private=20000)
    case("limit:directory_total_at_exit", total_after.code == "private_output_limit_exceeded", str(total_after.code))
    directory = Path(tempfile.mkdtemp(prefix="s519_child_")) / "stage"
    missing = rc.run_child(["/nonexistent/program"], env={}, cwd=Path(tempfile.gettempdir()), private_dir=directory,
                           limits=rc.Limits(5.0, 1000))
    case("limit:start_failure", missing.code == "child_start_failed")
    plain = Path(tempfile.mkdtemp(prefix="s519_child_")) / "stage"
    judged = rc.run_child([py, "-c", "pass"], env=rc.child_environment(), cwd=Path(tempfile.gettempdir()),
                          private_dir=plain, limits=rc.Limits(30.0, 1000000, poll_seconds=0.1), expect_outcome=False)
    case("limit:plain_program_by_exit_code", judged.code is None)
    plain = Path(tempfile.mkdtemp(prefix="s519_child_")) / "stage"
    judged = rc.run_child([py, "-c", "raise SystemExit(4)"], env=rc.child_environment(), cwd=Path(tempfile.gettempdir()),
                          private_dir=plain, limits=rc.Limits(30.0, 1000000, poll_seconds=0.1), expect_outcome=False)
    case("limit:plain_program_failure", judged.code == "child_failed")

    guard = Path(tempfile.mkdtemp(prefix="s519_guard_"))

    def guarded(work: Callable[[], Any]) -> tuple[int, dict[str, Any]]:
        with contextlib.redirect_stderr(io.StringIO()):
            status = rc.worker_guard(guard, work)
        return status, json.loads(rc.outcome_path(guard).read_text())

    def raising(error: BaseException) -> Callable[[], Any]:
        def work() -> Any:
            raise error
        return work

    status, outcome = guarded(lambda: {"x": 1})
    case("guard:success", status == 0 and outcome == {"code": None, "result": {"x": 1}})
    status, outcome = guarded(raising(rc.RealCheckError("h5_unreadable")))
    case("guard:fixed_code_keeps_partial", status == 3 and outcome["code"] == "h5_unreadable" and outcome["result"] == {"x": 1})
    status, outcome = guarded(raising(ValueError("/secret/path/20990101_000001_1_teacher.h5")))
    case("guard:exception_text_not_in_outcome", status == 3 and outcome["code"] == "child_failed"
         and "secret" not in json.dumps(outcome))
    status, outcome = guarded(raising(RuntimeError("CUDA out of memory. Tried to allocate")))
    case("guard:oom", status == 3 and outcome["code"] == "gpu_oom")
    status, outcome = guarded(raising(OSError(27, "File too large")))
    case("guard:efbig", status == 3 and outcome["code"] == "private_file_limit_exceeded")

    with tempfile.TemporaryDirectory(prefix="s519_shared_") as tmp:
        schema = rc.fields({"a": rc.integer(0, 10)})
        shared = rc.SharedWriter(Path(tmp) / "run", rc.RESERVE_BYTES + 200)
        shared.write_json("ok.json", {"a": 1}, schema)

        def refused(value: Any, want: str) -> bool:
            before = sorted(p.name for p in shared.root.iterdir())
            got = code_of(lambda: shared.write_json("bad.json", value, schema))
            return got == want and sorted(p.name for p in shared.root.iterdir()) == before

        case("shared:unlisted_key", refused({"a": 1, "path": "/secret"}, "shared_schema_violation"))
        case("shared:value_out_of_range", refused({"a": 11}, "shared_schema_violation"))
        case("shared:string_for_integer", refused({"a": "/secret"}, "shared_schema_violation"))
        case("shared:bool_is_not_an_integer", refused({"a": True}, "shared_schema_violation"))
        wide = rc.fields({"a": rc.list_of(rc.integer(0, 10), max_items=10000)})
        case("shared:over_the_limit", code_of(lambda: shared.write_json("large.json", {"a": [1] * 500}, wide))
             == "shared_output_limit_exceeded" and not (shared.root / "large.json").exists())
        shared.write_failure("shared_output_limit_exceeded")
        case("shared:fixed_error_fits_the_reserve", json.loads((shared.root / "failure.json").read_text())["code"]
             == "shared_output_limit_exceeded" and rc.directory_bytes(shared.root) <= shared.limit)
        case("shared:no_overwrite", code_of(lambda: shared.write_json("again.json", {"a": 2}, schema)) is None
             and _raises_exists(lambda: shared.write_json("again.json", {"a": 3}, schema)))
        case("shared:nan", rc.number(0, 1)(float("nan")) is False)
        case("shared:free_text_does_not_pass_a_pattern", rc.UTC_RUN_ID("/secret") is False
             and rc.GIT_HEAD("/secret") is False and rc.VERSION("/a b") is False and rc.GPU_NAME("/secret") is False)
        shared.seal()
        case("shared:sealed", not os.access(shared.root / "ok.json", os.W_OK) or os.geteuid() == 0)
    shutil.rmtree(guard, ignore_errors=True)


def _raises_exists(fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except FileExistsError:
        return True
    return False


# ---- the parent end to end: no leak on any path ------------------------------------------------------------------------


def leak_cases(case) -> None:
    def fixture_argv(cfg_path: Path, private: Path, behaviour: str) -> list[str]:
        return [sys.executable, str(Path(__file__).resolve()), "--fixture-worker", str(cfg_path), str(private), behaviour]

    def end_to_end(name: str, behaviour: str, change: Callable[[World], None] = lambda w: None, *, want_exit: int,
                   want_code: str | None, minutes: int = 30, argv: list[str] | None = None,
                   environment: tuple[str, str] | None = None) -> None:
        with world() as w:
            change(w)
            cfg = w.config()
            cfg_path = w.root / "cfg.json"
            cfg_path.write_text(json.dumps({k: str(getattr(cfg, k)) for k in (
                "train_list", "val_list", "sanity_list", "split_manifest", "split_pins", "expected_path", "real_pins",
                "approved_pins_sha256")}))
            run_id = "20990101T000000Z"
            private = cfg.private_root / run_id / "e4"
            terminal = io.StringIO()
            context = mock_environment(*environment) if environment else contextlib.nullcontext()
            with contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(terminal), context:
                status = ins.supervise(cfg, run_id=run_id, walltime_minutes=minutes,
                                       worker_argv=argv or fixture_argv(cfg_path, private, behaviour))
            shared_dir = cfg.shared_root / run_id
            text = terminal.getvalue() + "".join(p.read_text() for p in shared_dir.iterdir())
            summary = json.loads((shared_dir / "summary.json").read_text())
            forbidden = [str(w.root), ".h5", "/tmp", "20990101_", "Traceback", "secret", *QC_NAMES]
            leaks = [item for item in forbidden if item in text]
            case(f"leak:{name}", status == want_exit and summary["failure_code"] == want_code and not leaks,
                 f"exit={status} code={summary['failure_code']} leaks={leaks}")
            if want_code is None:
                case(f"leak:{name}:private_has_the_record", (private / ins.RECORD_NAME).is_file()
                     and ins.RECORD_NAME not in text and summary["result"]["record_sha256"]
                     == ic.file_sha256(private / ins.RECORD_NAME))

    def rule_failure(w: World) -> None:
        write_teacher_h5(w.train[0], w.train[0].name.split("_teacher")[0], label_value=5)

    end_to_end("success", "normal", want_exit=0, want_code=None)
    end_to_end("rules_fail_with_a_path_in_the_message", "normal", rule_failure, want_exit=4,
               want_code="teacher_rules_failed")
    end_to_end("exception_text", "raise", want_exit=4, want_code="child_failed")
    end_to_end("memory_error", "oom", want_exit=4, want_code="gpu_oom")
    end_to_end("start_failure", "normal", want_exit=4, want_code="child_start_failed", argv=["/nonexistent/program"])
    end_to_end("forbidden_environment", "normal", want_exit=4, want_code="forbidden_environment",
               environment=("TEACHER_EXPECTED_JSON", "/secret/expected.json"))
    end_to_end("private_output", "flood", want_exit=4, want_code="private_file_limit_exceeded")
    # The walltime through the same path, with a limit of one minute and a child that outlasts it, takes a minute by
    # design; the mechanism is covered in limit:walltime, and here only the fixed code's way to the summary is exercised.
    with world() as w:
        cfg = w.config()
        terminal = io.StringIO()
        stop = rc.ChildResult("walltime_exceeded", 60.0, None)
        real = rc.run_child
        rc.run_child = lambda *a, **k: stop
        try:
            with contextlib.redirect_stdout(terminal):
                status = ins.supervise(cfg, run_id="20990101T000001Z", walltime_minutes=1, worker_argv=["unused"])
        finally:
            rc.run_child = real
        summary = json.loads((cfg.shared_root / "20990101T000001Z" / "summary.json").read_text())
        case("leak:walltime_code_reaches_the_summary", status == 4 and summary["failure_code"] == "walltime_exceeded"
             and summary["walltime_limit_minutes"] == 1 and summary["result"] is None)


def fixture_worker(cfg_path: str, private: str, behaviour: str) -> int:
    values = json.loads(Path(cfg_path).read_text())
    cfg = ins.Config(train_list=Path(values["train_list"]), val_list=Path(values["val_list"]),
                     sanity_list=Path(values["sanity_list"]), split_manifest=values["split_manifest"],
                     split_pins=Path(values["split_pins"]), expected_path=Path(values["expected_path"]),
                     real_pins=Path(values["real_pins"]), approved_pins_sha256=values["approved_pins_sha256"],
                     expected_count=COUNT)
    if behaviour.startswith("after_"):
        def work():
            result = ins.execute(cfg, Path(private))  # the provisional record exists from here on
            if behaviour == "after_sleep":
                time.sleep(120)
            elif behaviour == "after_kill":
                os.kill(os.getpid(), 9)
            elif behaviour == "after_flood":
                (Path(private) / "large").write_bytes(b"x" * (ins.PRIVATE_BYTES + 10))
            elif behaviour == "after_unlisted_value":
                return {**result, "path": "/secret/value"}
            elif behaviour == "after_plant_final":
                (Path(private) / ins.RECORD_NAME).write_text("{}")
            elif behaviour == "after_lying_digest":
                return {**result, "provisional_record_sha256": "0" * 64}
            elif behaviour == "after_swapped_pins":
                Path(values["real_pins"]).write_text(Path(values["real_pins"]).read_text() + " ")
            return result
        return rc.worker_guard(Path(private), work)
    if behaviour == "raise":
        def work():
            raise ValueError(f"/secret/{identity(1)}_teacher.h5")
        return rc.worker_guard(Path(private), work)
    if behaviour == "oom":
        def work():
            raise RuntimeError("CUDA out of memory")
        return rc.worker_guard(Path(private), work)
    if behaviour == "flood":
        def work():
            (Path(private) / "large").write_bytes(b"x" * (ins.PRIVATE_BYTES + 10))
            return {}
        return rc.worker_guard(Path(private), work)
    return ins.worker_main(cfg, Path(private))


# ---- the final record: only the parent makes it (report 161 E4-R2) --------------------------------------------------


def final_record_cases(case) -> None:
    run_id = "20990102T000000Z"

    def parent(w: World, behaviour: str, *, walltime: float = 300.0, run: str = run_id) -> tuple[int, Path, Path]:
        cfg = w.config()
        cfg_path = w.root / f"cfg_{run}.json"
        cfg_path.write_text(json.dumps({k: str(getattr(cfg, k)) for k in (
            "train_list", "val_list", "sanity_list", "split_manifest", "split_pins", "expected_path", "real_pins",
            "approved_pins_sha256")}))
        private = cfg.private_root / run / "e4"
        argv = [sys.executable, str(Path(__file__).resolve()), "--fixture-worker", str(cfg_path), str(private), behaviour]
        with contextlib.redirect_stdout(io.StringIO()):
            status = ins.supervise(cfg, run_id=run, walltime_minutes=30, worker_argv=argv,
                                   limits=rc.Limits(walltime, ins.PRIVATE_BYTES, poll_seconds=0.1, term_grace_seconds=1.0))
        return status, private, cfg.shared_root / run

    def refused(name: str, behaviour: str, want: str, *, walltime: float = 300.0, restore_pins: bool = False) -> None:
        with world() as w:
            status, private, shared_dir = parent(w, behaviour, walltime=walltime)
            provisional = private / ins.PROVISIONAL_NAME
            left = provisional.is_file()
            if restore_pins:
                text = w.real_pins.read_text()
                w.real_pins.write_text(text[:-1])
            final_absent = not (private / ins.RECORD_NAME).exists()
            entry_code = code_of(lambda: w.entry(provisional))
            absent_code = code_of(lambda: w.entry(private / ins.RECORD_NAME))
            summary_path = shared_dir / "summary.json"
            shared_code = (json.loads(summary_path.read_text())["failure_code"] if summary_path.exists()
                           else json.loads((shared_dir / "failure.json").read_text())["code"])
            case(f"final:{name}", status == 4 and left and final_absent and shared_code == want
                 and entry_code == "input_check_record_invalid" and absent_code == "input_check_record_invalid",
                 f"exit={status} left={left} absent={final_absent} shared={shared_code} entry={entry_code} {absent_code}")

    refused("timeout_after_the_record", "after_sleep", "walltime_exceeded", walltime=20.0)
    refused("abnormal_exit_after_the_record", "after_kill", "child_failed")
    refused("output_limit_after_the_record", "after_flood", "private_file_limit_exceeded")
    refused("shared_schema_refused_after_the_record", "after_unlisted_value", "shared_schema_violation")
    refused("child_reports_another_digest", "after_lying_digest", "record_not_finalizable")
    refused("pins_replaced_during_the_check", "after_swapped_pins", "pins_invalid", restore_pins=True)

    with world() as w:
        status, private, _shared = parent(w, "normal")
        record = private / ins.RECORD_NAME
        info = code_of(lambda: w.entry(record))
        case("final:normal_is_accepted", status == 0 and record.is_file() and info is None, f"{status} {info}")
        case("final:provisional_next_to_it_still_refused", code_of(lambda: w.entry(private / ins.PROVISIONAL_NAME))
             == "input_check_record_invalid")
        data = json.loads(record.read_text())
        case("final:names_its_provisional_and_run", data["status"] == "pass" and data["finalized"]["run_id"] == run_id
             and data["finalized"]["provisional_sha256"] == ic.file_sha256(private / ins.PROVISIONAL_NAME))
        case("final:no_unfinished_file_left", not record.with_suffix(".unfinished").exists())
        second = "20990103T000000Z"
        status, private_2, _shared = parent(w, "normal", run=second)
        record_2 = private_2 / ins.RECORD_NAME
        first_info, second_info = w.entry(record), w.entry(record_2)
        case("final:a_repeated_check_gives_a_new_record_of_the_same_content", status == 0
             and first_info["record_sha256"] != second_info["record_sha256"]
             and first_info["input_content_fingerprint"] == second_info["input_content_fingerprint"])

    with world() as w:
        status, private, shared_dir = parent(w, "after_plant_final")
        case("final:existing_final_not_overwritten", status == 4 and (private / ins.RECORD_NAME).read_text() == "{}"
             and json.loads((shared_dir / "summary.json").read_text())["failure_code"] == "record_exists")

    def failing_write(*_a: Any, **_k: Any) -> Any:
        raise OSError(28, "No space left on device")

    with world() as w:
        real = ins.write_final_record
        ins.write_final_record = failing_write
        try:
            status, private, shared_dir = parent(w, "normal")
        finally:
            ins.write_final_record = real
        summary = json.loads((shared_dir / "summary.json").read_text())
        case("final:writing_it_fails", status == 4 and not (private / ins.RECORD_NAME).exists()
             and summary["failure_code"] == "record_finalize_failed" and summary["status"] == "stopped"
             and summary["result"] is None)

    with world() as w:
        real_commit = rc.SharedWriter.commit
        rc.SharedWriter.commit = failing_write
        try:
            status, private, shared_dir = parent(w, "normal")
        finally:
            rc.SharedWriter.commit = real_commit
        case("final:summary_fails_takes_the_record_back", status == 4 and not (private / ins.RECORD_NAME).exists()
             and json.loads((shared_dir / "failure.json").read_text())["code"] == "record_finalize_failed")

    # Report 163 E4-R2a: the link succeeded and only the cleanup of the temporary name fails. The record, the exit code, the
    # shared summary and the entry must say the same thing.
    real_unlink, real_truncate, real_link, real_commit = Path.unlink, os.truncate, os.link, rc.SharedWriter.commit

    def refuse_temporary(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.suffix == ".unfinished":
            raise OSError(13, "Permission denied")
        real_unlink(path, *args, **kwargs)

    def refuse_final_names(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.suffix == ".unfinished" or path.name == ins.RECORD_NAME:
            raise OSError(13, "Permission denied")
        real_unlink(path, *args, **kwargs)

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise OSError(28, "No space left on device")

    @contextlib.contextmanager
    def patched_for_parent(*, unlink: Any = real_unlink, truncate: Any = real_truncate, link: Any = real_link,
                           commit: Any = real_commit) -> Any:
        """Only the parent, which runs in this process; the child is a process of its own and is not affected."""
        Path.unlink, os.truncate, os.link, rc.SharedWriter.commit = unlink, truncate, link, commit
        try:
            yield
        finally:
            Path.unlink, os.truncate, os.link, rc.SharedWriter.commit = real_unlink, real_truncate, real_link, real_commit

    def entry_code(w: World, path: Path) -> str | None:
        return code_of(lambda: w.entry(path))

    with world() as w:
        with patched_for_parent(unlink=refuse_temporary):
            status, private, shared_dir = parent(w, "normal")
        record, temporary = private / ins.RECORD_NAME, (private / ins.RECORD_NAME).with_suffix(".unfinished")
        summary = json.loads((shared_dir / "summary.json").read_text())
        case("r2a:cleanup_fails_finalisation_stands", status == 0 and record.is_file() and summary["status"] == "pass"
             and summary["failure_code"] is None and summary["final_record_temporary_left"] is True
             and summary["result"]["record_sha256"] == ic.file_sha256(record), f"{status} {summary['failure_code']}")
        case("r2a:cleanup_fails_entry_agrees", entry_code(w, record) is None, str(entry_code(w, record)))
        case("r2a:left_name_is_the_same_record", temporary.exists() and os.path.samefile(temporary, record))
        case("r2a:reported_without_a_failure_file", not (shared_dir / "failure.json").exists())

    with world() as w:
        with patched_for_parent(unlink=refuse_temporary, commit=refuse):
            status, private, shared_dir = parent(w, "normal")
        record, temporary = private / ins.RECORD_NAME, (private / ins.RECORD_NAME).with_suffix(".unfinished")
        case("r2a:with_summary_failure_stops", status == 4 and not (shared_dir / "summary.json").exists()
             and json.loads((shared_dir / "failure.json").read_text())["code"] == "record_finalize_failed")
        case("r2a:with_summary_failure_no_usable_record", not record.exists() and entry_code(w, record)
             == "input_check_record_invalid" and temporary.exists() and temporary.stat().st_size == 0
             and entry_code(w, temporary) == "input_check_record_invalid")

    with world() as w:
        with patched_for_parent(unlink=refuse_final_names, commit=refuse):
            status, private, shared_dir = parent(w, "normal")
        record = private / ins.RECORD_NAME
        case("r2a:nothing_can_be_removed_still_not_usable", status == 4 and record.exists() and record.stat().st_size == 0
             and entry_code(w, record) == "input_check_record_invalid"
             and json.loads((shared_dir / "failure.json").read_text())["code"] == "record_finalize_failed")

    with world() as w:
        with patched_for_parent(unlink=refuse_final_names, truncate=refuse, commit=refuse):
            status, private, shared_dir = parent(w, "normal")
        case("r2a:retraction_impossible_is_reported_as_such", status == 4
             and json.loads((shared_dir / "failure.json").read_text())["code"] == "record_retract_failed")

    with world() as w:
        with patched_for_parent(unlink=refuse_temporary, link=refuse):
            status, private, shared_dir = parent(w, "normal")
        record, temporary = private / ins.RECORD_NAME, (private / ins.RECORD_NAME).with_suffix(".unfinished")
        summary = json.loads((shared_dir / "summary.json").read_text())
        case("r2a:link_fails_temporary_left_is_not_a_record", status == 4 and summary["failure_code"]
             == "record_finalize_failed" and summary["final_record_temporary_left"] is False and not record.exists()
             and temporary.exists() and temporary.stat().st_size == 0
             and entry_code(w, temporary) == "input_check_record_invalid")

    with world() as w:
        with patched_for_parent(unlink=refuse_temporary):
            status, private, shared_dir = parent(w, "after_plant_final")
        record, temporary = private / ins.RECORD_NAME, (private / ins.RECORD_NAME).with_suffix(".unfinished")
        case("r2a:existing_target_kept_temporary_not_a_record", status == 4 and record.read_text() == "{}"
             and json.loads((shared_dir / "summary.json").read_text())["failure_code"] == "record_exists"
             and temporary.stat().st_size == 0 and entry_code(w, temporary) == "input_check_record_invalid")

    with world() as w:
        with patched_for_parent(commit=refuse):
            status, private, shared_dir = parent(w, "after_plant_final")
        case("r2a:existing_target_not_taken_back_on_summary_failure", status == 4
             and (private / ins.RECORD_NAME).read_text() == "{}"
             and json.loads((shared_dir / "failure.json").read_text())["code"] == "record_finalize_failed")

    # Report 165.2 E4-R2b: the link fails and the temporary can be neither emptied nor removed.
    with world() as w:
        with patched_for_parent(unlink=refuse_final_names, truncate=refuse, link=refuse):
            status, private, shared_dir = parent(w, "normal")
        record, temporary = private / ins.RECORD_NAME, (private / ins.RECORD_NAME).with_suffix(".unfinished")
        summary = json.loads((shared_dir / "summary.json").read_text())
        case("r2b:link_and_both_cleanups_fail_code", status == 4 and summary["status"] == "stopped"
             and summary["failure_code"] == "record_retract_failed" and summary["final_record_temporary_left"] is True
             and summary["result"] is None, f"{status} {summary['failure_code']}")
        case("r2b:link_and_both_cleanups_fail_files", not record.exists() and temporary.stat().st_size > 0
             and json.loads(temporary.read_text())["status"] == "pass")
        # The known limit, stated as a fact: the code above is the protection, and the entry does not refuse this file.
        case("r2b:known_limit_the_entry_does_not_refuse_it", entry_code(w, temporary) is None, str(entry_code(w, temporary)))

    with world() as w:
        with patched_for_parent(unlink=refuse_final_names, truncate=refuse):
            status, private, shared_dir = parent(w, "after_plant_final")
        record, temporary = private / ins.RECORD_NAME, (private / ins.RECORD_NAME).with_suffix(".unfinished")
        summary = json.loads((shared_dir / "summary.json").read_text())
        case("r2b:existing_target_kept_and_code_is_not_record_exists", status == 4 and record.read_text() == "{}"
             and summary["failure_code"] == "record_retract_failed" and temporary.stat().st_size > 0)

    def one_cleanup_works(name: str, **patches: Any) -> None:
        with world() as w:
            with patched_for_parent(link=refuse, **patches):
                status, private, shared_dir = parent(w, "normal")
            temporary = (private / ins.RECORD_NAME).with_suffix(".unfinished")
            summary = json.loads((shared_dir / "summary.json").read_text())
            case(f"r2b:{name}", status == 4 and summary["failure_code"] == "record_finalize_failed"
                 and summary["final_record_temporary_left"] is False and entry_code(w, temporary)
                 == "input_check_record_invalid", str(summary["failure_code"]))

    one_cleanup_works("emptying_fails_removal_works", truncate=refuse)
    one_cleanup_works("removal_fails_emptying_works", unlink=refuse_temporary)

    with world() as w:
        target_dir = w.private("planted_temporary")
        temporary = target_dir / f"{Path(ins.RECORD_NAME).stem}.unfinished"
        temporary.write_text("not ours")
        got = _raises_exists(lambda: ins.write_final_record(target_dir, b"{}"))
        case("r2a:existing_temporary_not_touched", got and temporary.read_text() == "not ours"
             and not (target_dir / ins.RECORD_NAME).exists())


# ---- the real main(), its worker branch and the launchers (plan 12, report 168.3) ------------------------------------------
#
# Isolation: main() runs with Config replaced by a synthetic one whose paths are checked before it starts, and its worker command
# goes through a shim that records the arguments and starts this file, which calls the real main() with --worker under the same
# replacement. Parent and worker run under s5_19_real_read_guard (which lists what is limited how), and any refusal fails a case.
# The launchers run with PYTHON set to a stub that only records its arguments and environment, so no real check starts; the hook of
# this process does not watch their shell. What this does not show: the real Config against real data, the real interpreter behind
# the launchers, and that the fixed paths of the launchers are right.

CONFIG_PATHS = ("train_list", "val_list", "sanity_list", "split_pins", "expected_path", "real_pins", "private_root", "shared_root")
# The rules' first argument, fixed by train_stage5.sh: only a path string, unused when a list is given (the block globs it otherwise).
RULES_INPUT_DIR = ins.teacher_arguments(Path("unused"), Path("unused"), Path("unused"))[0]


def config_problems(w: World, cfg: ins.Config) -> list[str]:
    fields = rg.outside(w.root, {name: getattr(cfg, name) for name in CONFIG_PATHS})
    entries = [f"{name}:{i}" for name in ("train_list", "val_list", "sanity_list") for i in rg.list_outside(w.root, getattr(cfg, name))]
    return fields + entries


def _executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _main_shim(w: World, guard: rg.Guard, violations: Path) -> tuple[Path, Path]:
    log = w.root / "worker_argv.jsonl"
    cfg_path = w.root / "main_cfg.json"
    cfg_path.write_text(json.dumps({k: str(getattr(w.config(), k)) for k in (
        "train_list", "val_list", "sanity_list", "split_manifest", "split_pins", "expected_path", "real_pins")}))
    shim = _executable(w.root / "python_shim.sh", (
        f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" --main-worker "{cfg_path}" "{log}" "{violations}" "$@"\n'))
    guard.allow(shim)
    return shim, log


def main_worker(cfg_path: str, log: str, opens: str, argv: list[str]) -> int:
    """The worker side of main_cases: what `python check_stage5_s5_19_inputs.py --worker ...` would run, on the synthetic Config."""
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    values = json.loads(Path(cfg_path).read_text())
    base = ins.Config(train_list=Path(values["train_list"]), val_list=Path(values["val_list"]),
                      sanity_list=Path(values["sanity_list"]), split_manifest=values["split_manifest"],
                      split_pins=Path(values["split_pins"]), expected_path=Path(values["expected_path"]),
                      real_pins=Path(values["real_pins"]), expected_count=COUNT)
    ins.Config = lambda approved_pins_sha256="": dataclasses.replace(base, approved_pins_sha256=approved_pins_sha256)
    if argv[0] != str(HERE.parents[0] / "real_h5" / "check_stage5_s5_19_inputs.py"):
        return 70
    guard = rg.Guard(record=opens, programs=(sys.executable, "git"), exempt_arguments=(RULES_INPUT_DIR,))
    with guard.active():
        return ins.main(argv[1:])


def main_cases(case) -> None:
    violations = Path(tempfile.mkdtemp(prefix="s519_main_guard_")) / "violations.txt"
    guard = rg.Guard(record=violations, programs=(sys.executable, "git"), exempt_arguments=(RULES_INPUT_DIR,))
    with guard.active():
        _main_body(case, guard, violations)
    case("main:nothing_refused_in_any_parent_or_worker", not guard.violations and not violations.exists(),
         f"{guard.violations[:2]} {violations.read_text()[:300] if violations.exists() else ''}")


def _main_body(case, guard: rg.Guard, violations: Path) -> None:
    real_config = ins.Config

    def call(w: World, shim: Path, argv: list[str]) -> tuple[int, str]:
        base = w.config(python=str(shim))
        problems = config_problems(w, base)
        if problems:
            raise RuntimeError(f"the case's Config is not synthetic: {problems}")
        ins.Config = lambda approved_pins_sha256="": dataclasses.replace(base, approved_pins_sha256=approved_pins_sha256)
        terminal = io.StringIO()
        try:
            with contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(terminal):
                try:
                    return ins.main(argv), terminal.getvalue()
                except SystemExit as stop:
                    return int(stop.code or 0), terminal.getvalue()
        finally:
            ins.Config = real_config

    def started(log: Path) -> list[list[str]]:
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def refused(name: str, argv_of: Callable[[str], list[str]]) -> None:
        with world() as w:
            shim, log = _main_shim(w, guard, violations)
            status, terminal = call(w, shim, argv_of(w.approved))
            case(f"main:{name}", status == 2 and not started(log) and not (w.root / "private").exists()
                 and str(w.root) not in terminal, f"{status} {terminal[:200]}")

    refused("no_walltime", lambda d: ["--approved_pins_sha256", d])
    refused("walltime_zero", lambda d: ["--walltime_minutes", "0", "--approved_pins_sha256", d])
    refused("no_digest", lambda d: ["--walltime_minutes", "30"])
    refused("digest_empty", lambda d: ["--walltime_minutes", "30", "--approved_pins_sha256", ""])
    refused("digest_malformed", lambda d: ["--walltime_minutes", "30", "--approved_pins_sha256", d[:-1] + "Z"])

    with world() as w:
        shim, log = _main_shim(w, guard, violations)
        status, terminal = call(w, shim, ["--walltime_minutes", "30", "--approved_pins_sha256", w.approved])
        calls = started(log)
        records = list((w.root / "private").glob(f"*/e4/{ins.RECORD_NAME}"))
        summaries = list((w.root / "shared").glob("*/summary.json"))
        summary = json.loads(summaries[0].read_text()) if len(summaries) == 1 else {}
        case("main:connects_to_the_worker", status == 0 and len(calls) == 1 and calls[0][1] == "--worker"
             and calls[0][3:] == ["--approved_pins_sha256", w.approved] and len(records) == 1
             and Path(calls[0][2]) == records[0].parent, f"{status} {calls} {records}")
        case("main:the_control_passes_end_to_end", summary.get("status") == "pass" and summary.get("walltime_limit_minutes") == 30
             and code_of(lambda: w.entry(records[0])) is None, json.dumps(summary)[:300])
        case("main:terminal_is_fixed_lines", terminal == "[input_check] passed\n", terminal[:200])
        fields = {name: getattr(real_config(), name) for name in CONFIG_PATHS}   # compared only; a real Config is never started
        case("main:the_check_refuses_the_real_config", len(rg.outside(w.root, fields)) == len(CONFIG_PATHS))

    with world() as w:
        shim, log = _main_shim(w, guard, violations)
        status, terminal = call(w, shim, ["--walltime_minutes", "30", "--approved_pins_sha256", "0" * 64])
        summary = json.loads(next((w.root / "shared").glob("*/summary.json")).read_text())
        case("main:unapproved_digest_reaches_the_worker_and_stops", status == 4 and started(log)[0][4] == "0" * 64
             and summary["failure_code"] == "pins_invalid" and not list((w.root / "private").glob(f"*/e4/{ins.RECORD_NAME}"))
             and "pins_invalid" in terminal, f"{status} {summary['failure_code']}")

    with world() as w:
        write_teacher_h5(w.train[0], w.train[0].name.split("_teacher")[0], label_value=5)
        shim, _log = _main_shim(w, guard, violations)
        status, terminal = call(w, shim, ["--walltime_minutes", "30", "--approved_pins_sha256", w.approved])
        case("main:worker_failure_reaches_the_caller", status == 4 and "teacher_rules_failed" in terminal, f"{status} {terminal[:200]}")

    with world() as w:
        failing = _executable(w.root / "failing_python.sh", "#!/bin/sh\nexit 9\n")
        guard.allow(failing)
        status, terminal = call(w, failing, ["--walltime_minutes", "30", "--approved_pins_sha256", w.approved])
        case("main:worker_exit_code_reaches_the_caller", status == 4 and "child_failed" in terminal, f"{status} {terminal[:200]}")

    with world() as w:
        private = w.private("direct")
        previous = os.umask(0o022)   # worker_main sets the worker's umask; this process goes on afterwards
        try:                         # the real interpreter here: the rules run with cfg.python, and a shim is not for them
            status, _terminal = call(w, Path(sys.executable), ["--worker", str(private), "--approved_pins_sha256", w.approved])
        finally:
            os.umask(previous)
        outcome = json.loads(rc.outcome_path(private).read_text())
        case("main:worker_branch_runs_the_check", status == 0 and (private / ins.PROVISIONAL_NAME).is_file()
             and not (private / ins.RECORD_NAME).exists() and outcome["code"] is None, f"{status} {outcome['code']}")
    case("main:config_restored", ins.Config is real_config)


def guard_probe(root: str, record: str) -> int:
    """A worker that swallows the refusal and ends well: the record must still show it."""
    guard = rg.Guard((root,), record=record)
    with guard.active():
        try:
            open(os.path.join(root, "secret.txt"), encoding="utf-8").close()
        except PermissionError:
            pass
    return 0


def guard_cases(case) -> None:
    """On a synthetic forbidden root: real data is never opened to try the guard."""
    import h5py

    with tempfile.TemporaryDirectory(prefix="s519_guard_root_") as tmp:
        base = Path(tmp)
        root = base / "forbidden"
        root.mkdir()
        (root / "secret.txt").write_text("synthetic", encoding="utf-8")
        sibling = base / "forbidden_other"
        sibling.mkdir()
        (sibling / "ok.txt").write_text("synthetic", encoding="utf-8")
        (base / "link").symlink_to(root)
        (base / "inner").mkdir()
        allowed = base / "allowed.txt"
        allowed.write_text("synthetic", encoding="utf-8")

        def refused(call: Callable[[], Any]) -> bool:
            before = len(guard.violations)
            try:
                call()
            except rg.RealReadRefused:
                return len(guard.violations) == before + 1
            return False

        guard = rg.Guard((str(root),), programs=(sys.executable,), exempt_arguments=(str(root / "named_but_unused"),))
        working = os.getcwd()
        with guard.active():
            os.chdir(base / "inner")
            try:
                case("guard:absolute", refused(lambda: open(root / "secret.txt", encoding="utf-8")))
                case("guard:relative", refused(lambda: open("../forbidden/secret.txt", encoding="utf-8")))
                case("guard:dot_dot_in_an_allowed_path", refused(lambda: open(sibling / ".." / "forbidden" / "secret.txt", encoding="utf-8")))
                case("guard:symbolic_link", refused(lambda: open(base / "link" / "secret.txt", encoding="utf-8")))
                case("guard:bytes_path", refused(lambda: open(os.fsencode(root / "secret.txt"), encoding="utf-8")))
                case("guard:pathlib_read", refused(lambda: (root / "secret.txt").read_text(encoding="utf-8")))
                case("guard:os_open", refused(lambda: os.open(root / "secret.txt", os.O_RDONLY)))
                case("guard:the_root_itself_scandir", refused(lambda: list(os.scandir(root))))
                case("guard:listdir", refused(lambda: os.listdir(root)))
                case("guard:h5py_refused_before_it_creates", refused(lambda: h5py.File(root / "made.h5", "w"))
                     and not (root / "made.h5").exists())
                case("guard:program_not_listed", refused(lambda: subprocess.run(["/bin/true"], check=False)))
                case("guard:argument_under_the_root", refused(lambda: subprocess.run(
                    [sys.executable, "-c", "pass", str(root / "secret.txt")], check=False)))
                case("guard:cwd_under_the_root", refused(lambda: subprocess.run([sys.executable, "-c", "pass"], cwd=root, check=False)))
                before = len(guard.violations)
                case("guard:sibling_with_the_same_prefix_is_allowed", (sibling / "ok.txt").read_text(encoding="utf-8") == "synthetic")
                case("guard:allowed_file", allowed.read_text(encoding="utf-8") == "synthetic")
                done = subprocess.run([sys.executable, "-c", "pass", str(root / "named_but_unused")], check=False)
                case("guard:exact_exempt_argument_starts", done.returncode == 0)
                case("guard:allowed_paths_record_nothing", len(guard.violations) == before)
            finally:
                os.chdir(working)
        case("guard:inactive_again", (root / "secret.txt").read_text(encoding="utf-8") == "synthetic")
        record = base / "violations.txt"
        probe = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--guard-probe", str(root), str(record)], check=False)
        case("guard:worker_swallowing_it_exits_0_and_the_record_shows_it", probe.returncode == 0 and record.is_file()
             and "secret.txt" in record.read_text(encoding="utf-8"))
        case("guard:outside_finds_a_path_elsewhere", rg.outside(base, {"in": allowed, "out": "/nonexistent/x", "link": base / "link"}) == ["out"]
             and rg.outside(base / "inner", {"up": base / "inner" / ".." / "allowed.txt"}) == ["up"])
        listed = base / "list.txt"
        listed.write_text(f"{allowed}\n/nonexistent/x\n", encoding="utf-8")
        case("guard:list_outside_finds_an_entry", rg.list_outside(base, listed) == ["1"])


def launcher_cases(case) -> None:
    guard = rg.Guard(programs=(sys.executable, "bash", "git"))
    with guard.active():
        _launcher_body(case, guard)


def _launcher_body(case, guard: rg.Guard) -> None:
    digest = "ab" * 32

    def stub(root: Path, code: int, torch_found: bool = True) -> tuple[Path, Path]:
        log = root / "stub_calls.jsonl"
        program = (f'import json,os,sys\nopen({str(log)!r},"a").write(json.dumps({{"argv":sys.argv[1:],"env":dict(os.environ)}})+"\\n")\n')
        recorder = root / "stub_recorder.py"
        recorder.write_text(program, encoding="utf-8")
        torch_answer = "echo /stub/torch/lib; exit 0" if torch_found else "exit 1"
        script = (f'#!/bin/bash\nif [[ "${{1:-}}" == "-c" ]]; then {torch_answer}; fi\n'
                  f'"{sys.executable}" -I "{recorder}" "$@"\nexit {code}\n')
        return _executable(root / "python_stub.sh", script), log

    def launch(script: str, env: dict[str, str], *, code: int = 0,
               torch_found: bool = True) -> tuple[int, list[dict[str, Any]], str]:
        with tempfile.TemporaryDirectory(prefix="s519_launcher_") as tmp:
            python, log = stub(Path(tmp), code, torch_found)
            done = subprocess.run(["bash", str(STAGE5 / script)], env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                                  "HOME": os.environ.get("HOME", "/tmp"), "PYTHON": str(python), **env},
                                  capture_output=True, text=True, timeout=60, check=False)
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            return done.returncode, calls, done.stdout + done.stderr

    inputs = "checks/real_h5/check_stage5_s5_19_inputs.sh"
    full = {"CONFIRM_S5_19_E4": "1", "S5_19_E4_WALLTIME_MINUTES": "77", "S5_19_APPROVED_PINS_SHA256": digest}

    def blocked(prefix: str, script: str, env: dict[str, str], key: str, want: int = 2) -> None:
        without = {k: v for k, v in env.items() if k != key}
        status, calls, _text = launch(script, without)
        case(f"{prefix}:without_{key}", status == want and not calls, f"{status} {len(calls)}")

    for key in full:
        blocked("e4_sh", inputs, full, key)
    status, calls, _text = launch(inputs, {**full, "TEACHER_EXPECTED_JSON": "/secret", "EMIT_TEACHER_EXPECTED": "/secret",
                                           "S5_19_E4_EXTRA": "1"})
    argv = calls[0]["argv"] if calls else []
    env = calls[0]["env"] if calls else {}
    case("e4_sh:arguments_kept", status == 0 and argv == ["checks/real_h5/check_stage5_s5_19_inputs.py", "--walltime_minutes", "77",
                                                           "--approved_pins_sha256", digest], str(argv))
    case("e4_sh:environment_does_not_pass", "TEACHER_EXPECTED_JSON" not in env and "EMIT_TEACHER_EXPECTED" not in env
         and "S5_19_E4_EXTRA" not in env and "S5_19_APPROVED_PINS_SHA256" not in env and env.get("CUDA_VISIBLE_DEVICES") == "",
         str(sorted(env)))
    status, calls, _text = launch(inputs, {**full, "S5_19_APPROVED_PINS_SHA256": "with space"})
    case("e4_sh:value_stays_one_argument", calls[0]["argv"][-1] == "with space" if calls else False)
    for code in (4, 7):
        status, _calls, _text = launch(inputs, full, code=code)
        case(f"e4_sh:child_exit_{code}_reaches_the_caller", status == code, str(status))

    v3_script = "checks/real_h5/check_stage5_s5_19_v3.sh"
    v3_full = {"CONFIRM_S5_19_V3": "1", "S5_19_V1_SUMMARY": "/synthetic/v1.json", "S5_19_V2_SUMMARY": "/synthetic/v2.json",
               "S5_19_APPROVED_PINS_SHA256": digest}
    for key in v3_full:
        blocked("v3_sh", v3_script, v3_full, key)
    status, calls, _text = launch(v3_script, {**v3_full, "S5_19_EXTRA": "1"})
    argv = calls[0]["argv"] if calls else []
    env = calls[0]["env"] if calls else {}
    case("v3_sh:arguments_kept", status == 0 and argv == ["checks/real_h5/check_stage5_s5_19_v3.py", "--v1_summary", "/synthetic/v1.json",
                                                           "--v2_summary", "/synthetic/v2.json", "--approved_pins_sha256", digest], str(argv))
    case("v3_sh:environment", "S5_19_EXTRA" not in env and "/stub/torch/lib" in env.get("LD_LIBRARY_PATH", ""), str(sorted(env)))
    for code in (2, 4):
        status, _calls, _text = launch(v3_script, v3_full, code=code)
        case(f"v3_sh:child_exit_{code}_reaches_the_caller", status == code, str(status))

    train = "train_stage5_s5_19.sh"
    train_full = {"PRESET": "C0", "SEED": "42", "RUN_ROOT": "/synthetic/runs", "RECOMPUTE": "m1", "MODE": "new",
                  "STOP_AFTER_EPOCH": "1",
                  "INPUT_CHECK_RECORD": "/synthetic/record.json", "APPROVED_PINS_SHA256": digest, "CONFIRM": "1"}
    # This launcher tests that its fixed lists exist (a stat, nothing is opened) before anything else: on a machine without them
    # every case below would stop there, so that is established first and reported as such.
    status, calls, text = launch(train, {**train_full, "MODE": "dry_run"})
    case("train_sh:dry_run_starts_nothing", status == 0 and not calls and "dry_run" in text, f"{status} {text[:200]}")
    for key in ("INPUT_CHECK_RECORD", "APPROVED_PINS_SHA256", "CONFIRM", "STOP_AFTER_EPOCH", "RECOMPUTE"):
        blocked("train_sh", train, train_full, key, want=1)
    # Policy I-7a: RECOMPUTE is required and only m1 / m1_geometry_memo are accepted.
    status, calls, _text = launch(train, {**train_full, "RECOMPUTE": "m2"})
    case("train_sh:recompute_value_refused", status == 1 and not calls, f"{status} {len(calls)}")
    status, calls, _text = launch(train, {**train_full, "S5_19_EXTRA": "1", "PYTHONPATH": "/synthetic/elsewhere",
                                          "TEACHER_EXPECTED_JSON": "/secret"})
    argv = calls[0]["argv"] if calls else []
    env = calls[0]["env"] if calls else {}

    def value_of(flag: str) -> str | None:
        return argv[argv.index(flag) + 1] if flag in argv else None

    case("train_sh:arguments_kept", status == 0 and value_of("--input_check_record") == "/synthetic/record.json"
         and value_of("--approved_pins_sha256") == digest and value_of("--preset") == "C0" and value_of("--seed") == "42"
         and value_of("--mode") == "new" and value_of("--stop_after_epoch") == "1"
         and value_of("--recompute") == "m1", str(argv))
    case("train_sh:environment_does_not_pass", "S5_19_EXTRA" not in env and "APPROVED_PINS_SHA256" not in env
         and "PYTHONPATH" not in env and "TEACHER_EXPECTED_JSON" not in env, str(sorted(env)))
    # Report 202.2 (R5-1): the library variables of V2 / V3 reach the child, set explicitly, with the torch lib first.
    case("train_sh:library_environment", env.get("LD_LIBRARY_PATH", "").startswith("/stub/torch/lib:")
         and bool(env.get("CONDA_PREFIX")) and env.get("CUDA_HOME") == env.get("CONDA_PREFIX")
         and env.get("TORCH_CUDA_ARCH_LIST") == "12.0", str({k: env.get(k) for k in (
             "LD_LIBRARY_PATH", "CONDA_PREFIX", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST")}))
    status, calls, text = launch(train, train_full, torch_found=False)
    case("train_sh:no_torch_library_starts_nothing", status == 1 and not calls and "torch_unavailable" in text,
         f"{status} {len(calls)} {text[:200]}")
    for code in (3, 9):
        status, _calls, _text = launch(train, train_full, code=code)
        case(f"train_sh:child_exit_{code}_reaches_the_caller", status == code, str(status))

    for script in (inputs, v3_script, train):
        lines = [line for line in (STAGE5 / script).read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]
        body = "\n".join(lines)
        case(f"no_digest_computed:{Path(script).name}", "sha256sum" not in body and "s5_19_real_pins" not in body and "hashlib" not in body)
    # Reported as what it is: this process's hook sees this process. It says nothing about the shell of the launchers, which is
    # limited by the stub (no real check starts) and is allowed its cd and [[ -f ]] on the fixed paths.
    case("launcher:the_parent_python_was_refused_nothing", not guard.violations, str(guard.violations[:2]))


# ---- running --------------------------------------------------------------------------------------------------------


def run_cases() -> dict[str, tuple[bool, str]]:
    out: dict[str, tuple[bool, str]] = {}

    def case(name: str, ok: Any, detail: str = "") -> None:
        if name in out:
            raise RuntimeError(f"case {name} twice")
        out[name] = (bool(ok), str(detail))

    for group in (rules_cases, execution_cases, pins_cases, change_cases, order_cases, entry_cases, history_cases,
                  supervision_cases, leak_cases, final_record_cases, cli_cases, guard_cases, main_cases, launcher_cases):
        try:
            group(case)
        except Exception as error:  # noqa: BLE001 - a broken group is a failed case, not a crash of the self-check
            out[f"{group.__name__}:raised"] = (False, f"{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}")
    return out


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--fixture-worker":
        return fixture_worker(*sys.argv[2:5])
    if len(sys.argv) == 4 and sys.argv[1] == "--guard-probe":
        return guard_probe(sys.argv[2], sys.argv[3])
    if len(sys.argv) > 5 and sys.argv[1] == "--main-worker":
        return main_worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    results = run_cases()
    for name, (ok, detail) in results.items():
        print(json.dumps({"case": name, "status": "pass" if ok else "fail", "detail": "" if ok else detail[:1800]}))
    failed = [name for name, (ok, _) in results.items() if not ok]
    print(json.dumps({"summary": "s5_19_input_check_selftest", "cases": len(results), "failed": failed,
                      "status": "pass" if not failed else "fail"}))
    return 0 if not failed else 4


if __name__ == "__main__":
    raise SystemExit(main())
