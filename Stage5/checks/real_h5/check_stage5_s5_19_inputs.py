"""S5-19 S19-4e-4 input_check (E4): the inputs S5-19 really uses, under the expectation and the rules of S5-18.

Runs the teacher rules of train_stage5.sh, unchanged and pinned by SHA-256, over the 162 train_core + validation H5, and
binds the result to their content (report 31.3, 33.3, 157 K2 K3 R2). Steps, each stopping the check when it fails:

    1 contract, seal, roles, 162 files without repeats     lists and manifest only; no input file is opened
    2 rules extracted and pinned, approved expectation     train_stage5.sh; the expectation file's SHA-256
    3 the fixed list written to the private directory
    4 SHA-256 of every file, whole, before the rules       file bytes
    5 the rules in a child process                         only what the rules open
    6 SHA-256 of every file again; list, set and           file bytes
      expectation compared with step 2-4
    7 the PROVISIONAL record, never over an existing file (the temporary list is removed after step 6, whatever happened)
    8 in the parent, after the child ended well and within its limits and the summary fits its schema: the final record,
      created atomically, never over an existing file. Only this one is accepted by the training entry.

Known limit: when the file system refuses both emptying and removing, a record the entry would accept can remain. The run then
stops with record_retract_failed; the entry cannot refuse that file by itself, so no record of such a run may be used.

Before / after hashes do not detect every concurrent change (a file changed and restored during the check passes), so the
inputs must not be updated while this runs. The expectation is approved before the check (pins file, report 157 K3), and the
pins file is the one whose digest the approval fixed (--approved_pins_sha256, report 161 E4-R3); nothing here derives either
from a result or from the file, generates them or writes the pins.

This process supervises; the work runs in a child (`--worker`) with its output in the private directory
(s5_19_real_common). Only enumerated fields reach the shared directory and fixed codes reach the terminal. There is no
option or environment variable that changes an input, the rules or the expectation.

    Exit 0 = passed, 4 = stopped with a fixed code, 2 = could not run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_real_common as rc  # noqa: E402
from stage5.s519 import input_check as ic  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402

SUMMARY_SCHEMA_NAME = "s5_19_input_check_summary_v1"
SPLIT_DIR = Path("/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime")
PRIVATE_ROOT = Path("/mnt/data/3d_projects/stage5_private_work/s5_19_v3")
SHARED_ROOT = STAGE5.parent / ".tmp" / "s5_19_verify" / "input_check"
RECORD_NAME = "input_check_record_DO_NOT_SHARE.json"
PROVISIONAL_NAME = "input_check_PROVISIONAL_DO_NOT_SHARE.json"
TEMPORARY_LIST_NAME = "input_list_DO_NOT_SHARE.txt"
RULES_STDOUT, RULES_STDERR = "rules_stdout_DO_NOT_SHARE.txt", "rules_stderr_DO_NOT_SHARE.txt"
RULES_LOG = "rules_private_log_DO_NOT_SHARE.json"
SHARED_BYTES, PRIVATE_BYTES = 100 * 1024, 10 * 1024 * 1024

# The defaults of train_stage5.sh, enumerated here and compared with that file before the rules run. The set-dependent
# ones are overridden by the approved expectation file, exactly as in S5-18.
TEACHER_DEFAULTS = {
    "DATASET_ROOT": "/mnt/data/3d_projects/pseudo3d_dataset", "DATE": "260711",
    "STAGE4_SAMPLING_RUN": "global_local_l75_w31_c12_area15",
    "STAGE4_TEACHER": "bboxrank_v7_cvat_authoritative_crop_quality_v1", "MODE": "foreground",
    "EXPECTED_INPUT_FILES": "180", "EXPECTED_CVAT_VIDEOS": "58", "EXPECTED_CVAT_FRAMES": "2960",
    "EXPECTED_XML_INVALIDATED_FRAMES": "7", "EXPECTED_XML_INVALIDATED_VIDEOS": "2",
    "EXPECTED_XML_REMOVED_POSITIVE_POINTS": "2124", "EXPECTED_XML_REMOVED_BBOX_ROWS": "7",
    "EXPECTED_CROP_INVALIDATED_FRAMES": "1", "EXPECTED_CROP_INVALIDATED_VIDEOS": "1",
    "EXPECTED_CROP_REMOVED_POSITIVE_POINTS": "0", "EXPECTED_CROP_REMOVED_IGNORE_POINTS": "6",
    "EXPECTED_CROP_REMOVED_BBOX_ROWS": "1", "EXPECTED_EXCLUDED_VIDEOS": "20250626_090758_8000,20250626_090652_6340",
}
FORBIDDEN_ENVIRONMENT = ("EMIT_TEACHER_EXPECTED", "TEACHER_EXPECTED_JSON", "PREFLIGHT_PRIVATE_LOG", "SPLIT_MANIFEST",
                         "STAGE5_SPLIT_MANIFEST", "SPLIT_CONTRACT_PINS", "STAGE5_SPLIT_CONTRACT_PINS",
                         "ARTIFACT_COVERAGE", "TRAIN_LIST", "VAL_LIST", "EXPECTED_INPUT_FILES")

SUMMARY_SCHEMA = rc.fields({
    "schema": rc.member(SUMMARY_SCHEMA_NAME), "run_id": rc.UTC_RUN_ID, "status": rc.member("pass", "stopped"),
    "failure_code": rc.FAILURE_CODE, "walltime_limit_minutes": rc.integer(1, 1440),
    "seconds": rc.number(0, 86400 * 2), "git_head": rc.GIT_HEAD, "git_dirty": rc.maybe(rc.boolean),
    "final_record_temporary_left": rc.boolean,
    "result": rc.maybe(rc.fields({
        "file_count": rc.integer(0, 1000), "contents_unchanged": rc.boolean, "pins_matched": rc.boolean,
        "phase_seconds": rc.fields({name: rc.number(0, 86400 * 2) for name in ("hash_before", "rules", "hash_after")}),
        "teacher_rules_sha256": rc.sha256_value, "train_stage5_sh_sha256": rc.sha256_value,
        "check_scripts_sha256": rc.sha256_value, "teacher_expected_sha256": rc.sha256_value,
        "pins_sha256": rc.sha256_value, "input_list_sha256": rc.sha256_value,
        "train_identity_sha256": rc.sha256_value, "validation_identity_sha256": rc.sha256_value,
        "identity_set_sha256": rc.sha256_value, "input_content_fingerprint": rc.sha256_value,
        "record_sha256": rc.sha256_value})),
})


@dataclass
class Config:
    train_list: Path = SPLIT_DIR / "train_core_144.txt"
    val_list: Path = SPLIT_DIR / "validation_18.txt"
    sanity_list: Path = Path("/mnt/data/3d_projects/stage5_evaluations/260919/pointnext_s_EX260919_s5_15_r0long50_none_gn8_cwfixed_lr1e3_ep50_bs1_acc8_nopad/evaluation_data/selected_train_files.txt")
    split_manifest: str = "s5_16_bprime"
    split_pins: Path = STAGE5 / "stage5" / "config" / "split_contract_pins.json"
    expected_path: Path = ic.TEACHER_EXPECTED_PATH
    real_pins: Path = ic.PINS_PATH
    approved_pins_sha256: str = ""  # from the approval record, by argument; there is no default and no derivation
    train_stage5_sh: Path = ic.TRAIN_STAGE5_SH
    scripts_root: Path = STAGE5
    private_root: Path = PRIVATE_ROOT
    shared_root: Path = SHARED_ROOT
    python: str = sys.executable
    expected_count: int = ic.INPUT_FILE_COUNT
    rules_sha256: str = ic.TEACHER_RULES_SHA256
    # A self-check replaces this to act during the rules; the real run has no way to set it.
    rules_runner: Callable[..., None] | None = field(default=None, repr=False)


# ---- the steps (in the child) -----------------------------------------------------------------------------------


def verify_contract(cfg: Config) -> dict[str, Any]:
    """Step 1: the checks of the training entry's _inputs. No input file is opened; on a refusal none has been hashed."""
    from stage5.evaluation import roles
    from stage5.utils.h5_io import read_path_list
    from stage5.utils.split_contract import SplitContractError, resolve_active_contract

    try:
        train, val, sanity = read_path_list(cfg.train_list), read_path_list(cfg.val_list), read_path_list(cfg.sanity_list)
    except Exception:
        raise rc.RealCheckError("list_unreadable") from None
    try:
        contract = resolve_active_contract(manifest_key=cfg.split_manifest, pins_path=cfg.split_pins, coverage_path=None)
        contract.assert_new_training_allowed()
    except Exception:
        raise rc.RealCheckError("contract_unresolved") from None
    try:
        for paths, purpose in ((train, "training"), (val, "validation"), (sanity, "train_sanity")):
            contract.assert_paths_allowed(paths, purpose=f"input_check {purpose}")
    except SplitContractError:
        raise rc.RealCheckError("sealed_or_unidentified_input") from None
    try:
        roles.assert_training_roles(contract, train_paths=train, val_paths=val)
        roles.assert_step0_sanity(contract, Path(cfg.sanity_list), sanity, train)
        identities = roles.list_identities([*train, *val], label="input_check inputs")
    except SplitContractError:
        raise rc.RealCheckError("role_identity_mismatch") from None
    if len(identities) != cfg.expected_count:
        raise rc.RealCheckError("input_set_mismatch")
    return {"paths": [*train, *val], "split_manifest_sha256": contract.manifest.sha256,
            "train_identity_sha256": roles.manifest_identity(contract, "train_core"),
            "validation_identity_sha256": roles.manifest_identity(contract, "validation")}


def check_environment(environ: Mapping[str, str]) -> None:
    if any(name in environ for name in FORBIDDEN_ENVIRONMENT):
        raise rc.RealCheckError("forbidden_environment")


def teacher_rules(cfg: Config) -> tuple[str, str]:
    """(rules, SHA-256 of train_stage5.sh). The defaults enumerated here must still be that file's."""
    try:
        text = Path(cfg.train_stage5_sh).read_text(encoding="utf-8")
    except OSError:
        raise rc.RealCheckError("teacher_rules_mismatch") from None
    try:
        rules = ic.extract_teacher_rules(text, expected_sha256=cfg.rules_sha256)
    except S519Error:
        raise rc.RealCheckError("teacher_rules_mismatch") from None
    for name, value in TEACHER_DEFAULTS.items():
        if text.count(f'{name}="${{{name}:-{value}}}"') != 1:
            raise rc.RealCheckError("teacher_defaults_changed")
    return rules, ic.text_sha256(text)


def teacher_arguments(list_path: Path, expected_path: Path, private_log: Path) -> list[str]:
    """The twenty arguments of the block, in the order of train_stage5.sh. Argument 19 (EMIT) is always empty."""
    d = TEACHER_DEFAULTS
    run_name = f"{d['STAGE4_SAMPLING_RUN']}_{d['STAGE4_TEACHER']}"
    arguments = [f"{d['DATASET_ROOT']}/stage4_training_ablation/{d['DATE']}/{run_name}/collected",
                 f"*_pointcloud_annotated_{d['MODE']}_combined_v2_{run_name}.h5",
                 d["EXPECTED_INPUT_FILES"], d["STAGE4_TEACHER"], d["EXPECTED_CVAT_VIDEOS"], d["EXPECTED_CVAT_FRAMES"],
                 d["EXPECTED_XML_INVALIDATED_FRAMES"], d["EXPECTED_XML_INVALIDATED_VIDEOS"],
                 d["EXPECTED_XML_REMOVED_POSITIVE_POINTS"], d["EXPECTED_XML_REMOVED_BBOX_ROWS"],
                 d["EXPECTED_CROP_INVALIDATED_FRAMES"], d["EXPECTED_CROP_INVALIDATED_VIDEOS"],
                 d["EXPECTED_CROP_REMOVED_POSITIVE_POINTS"], d["EXPECTED_CROP_REMOVED_IGNORE_POINTS"],
                 d["EXPECTED_CROP_REMOVED_BBOX_ROWS"], d["EXPECTED_EXCLUDED_VIDEOS"],
                 str(list_path), str(expected_path), "", str(private_log)]
    assert len(arguments) == 20
    return arguments


def run_rules(cfg: Config, rules: str, arguments: Sequence[str], private_dir: Path) -> None:
    """`python - <args>` with the block on stdin, as train_stage5.sh runs it. Same process group: a stop of the
    supervisor stops it too. Its messages hold paths and go to the private directory only."""
    with (private_dir / RULES_STDOUT).open("wb") as out, (private_dir / RULES_STDERR).open("wb") as err:
        done = subprocess.run([cfg.python, "-", *arguments], input=rules.encode("utf-8"), stdout=out, stderr=err,
                              env=rc.child_environment(), cwd=str(private_dir), check=False)
    if done.returncode != 0:
        raise rc.RealCheckError("teacher_rules_failed")


def _hash_all(paths: Sequence[Any]) -> list[dict[str, str]]:
    try:
        return ic.hash_inputs(paths)
    except OSError:
        raise rc.RealCheckError("input_unreadable") from None


def _expected_sha(path: Path) -> str:
    try:
        return ic.file_sha256(path)
    except OSError:
        raise rc.RealCheckError("teacher_expected_missing") from None


def execute(cfg: Config, private_dir: Path) -> dict[str, Any]:
    """Steps 1 to 7. Returns the values the parent may share, after its schema check."""
    private_dir = Path(private_dir)
    check_environment(os.environ)
    contract = verify_contract(cfg)                                                     # 1
    rules, sh_sha = teacher_rules(cfg)                                                  # 2
    try:
        pins, pins_sha = ic.load_pins(cfg.real_pins, require=("teacher_expected",),
                                      approved_sha256=cfg.approved_pins_sha256)
    except S519Error:
        raise rc.RealCheckError("pins_invalid") from None
    expected_sha = _expected_sha(cfg.expected_path)
    if expected_sha != pins["teacher_expected"]["sha256"]:
        raise rc.RealCheckError("teacher_expected_mismatch")
    record_path = private_dir / PROVISIONAL_NAME
    if record_path.exists() or (private_dir / RECORD_NAME).exists():
        raise rc.RealCheckError("record_exists")
    list_path = private_dir / TEMPORARY_LIST_NAME                                       # 3
    list_path.write_text("".join(f"{p}\n" for p in contract["paths"]), encoding="utf-8")
    try:
        list_sha = ic.file_sha256(list_path)
        t0 = time.perf_counter()
        before = _hash_all(contract["paths"])                                           # 4
        t1 = time.perf_counter()
        arguments = teacher_arguments(list_path, Path(cfg.expected_path), private_dir / RULES_LOG)
        (cfg.rules_runner or run_rules)(cfg, rules, arguments, private_dir)             # 5
        t2 = time.perf_counter()
        try:
            after = ic.hash_inputs(contract["paths"])                                   # 6
            unchanged = (before == after and ic.file_sha256(list_path) == list_sha
                         and ic.file_sha256(cfg.expected_path) == expected_sha)
        except OSError:
            unchanged = False
        if not unchanged:
            raise rc.RealCheckError("input_changed_during_check")
        t3 = time.perf_counter()
    finally:
        list_path.unlink(missing_ok=True)
    from stage5.evaluation import provenance as prov

    git = prov.git_state(STAGE5)
    scripts = ic.scripts_sha256(root=cfg.scripts_root)
    record = ic.make_record(
        files=[{**row, "sha256_after": other["sha256"]} for row, other in zip(before, after)],
        split_manifest_sha256=contract["split_manifest_sha256"],
        train_identity_sha256=contract["train_identity_sha256"],
        validation_identity_sha256=contract["validation_identity_sha256"], teacher_expected_sha256=expected_sha,
        teacher_rules_sha256=ic.text_sha256(rules), train_stage5_sh_sha256=sh_sha, check_scripts_sha256=scripts,
        pins_sha256=pins_sha, input_list_sha256=list_sha, created_utc=prov.utc_now(), git=git)
    with record_path.open("x", encoding="utf-8") as handle:                             # 7
        json.dump(record, handle, indent=1, sort_keys=True)
    return {"file_count": len(record["files"]), "contents_unchanged": record["contents_unchanged"], "pins_matched": True,
            "phase_seconds": {"hash_before": round(t1 - t0, 3), "rules": round(t2 - t1, 3),
                              "hash_after": round(t3 - t2, 3)},
            "teacher_rules_sha256": record["teacher_rules_sha256"], "train_stage5_sh_sha256": sh_sha,
            "check_scripts_sha256": ic.text_sha256(json.dumps(scripts, sort_keys=True)),
            "teacher_expected_sha256": expected_sha, "pins_sha256": pins_sha, "input_list_sha256": list_sha,
            "train_identity_sha256": record["train_identity_sha256"],
            "validation_identity_sha256": record["validation_identity_sha256"],
            "identity_set_sha256": record["identity_set_sha256"],
            "input_content_fingerprint": record["input_content_fingerprint"],
            "provisional_record_sha256": ic.file_sha256(record_path)}


def worker_main(cfg: Config, private_dir: Path) -> int:
    os.umask(0o077)
    return rc.worker_guard(Path(private_dir), lambda: execute(cfg, Path(private_dir)))


# ---- the parent ---------------------------------------------------------------------------------------------------


def _git() -> tuple[str | None, bool | None]:
    from stage5.evaluation import provenance as prov

    state = prov.git_state(STAGE5)
    return state.get("head"), state.get("dirty")


def prepare_final(cfg: Config, private_dir: Path, result: Any, run_id: str) -> bytes:
    """The bytes of the final record, from the provisional one the child reported; nothing is written. The pins must
    still be the approved file, and be the ones the check ran under."""
    try:
        raw = (Path(private_dir) / PROVISIONAL_NAME).read_bytes()
        record = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        raise rc.RealCheckError("record_not_finalizable") from None
    digest = ic.text_sha256(raw.decode("utf-8"))
    if not isinstance(result, dict) or result.get("provisional_record_sha256") != digest \
            or not isinstance(record, dict) or set(record) != ic.RECORD_KEYS or record["schema"] != ic.RECORD_SCHEMA \
            or record["status"] != "provisional" or record["finalized"] is not None \
            or record["contents_unchanged"] is not True or len(record["files"]) != cfg.expected_count:
        raise rc.RealCheckError("record_not_finalizable")
    try:
        _pins, pins_sha = ic.load_pins(cfg.real_pins, require=("teacher_expected",),
                                       approved_sha256=cfg.approved_pins_sha256)
    except S519Error:
        raise rc.RealCheckError("pins_invalid") from None
    if record["pins_sha256"] != pins_sha:
        raise rc.RealCheckError("pins_invalid")
    final = ic.finalize_record(record, provisional_sha256=digest, run_id=run_id)
    return json.dumps(final, indent=1, sort_keys=True).encode("utf-8")


def _temporary_of(target: Path) -> Path:
    return target.with_suffix(".unfinished")


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _empty_quietly(path: Path) -> None:
    try:
        os.truncate(path, 0)
    except OSError:
        pass


def _holds_a_record(path: Path) -> bool:
    try:
        return os.lstat(path).st_size > 0
    except FileNotFoundError:
        return False
    except OSError:
        return True  # unknown is not "gone"


class TemporaryRecordLeft(Exception):
    """The link failed and this process's own temporary could be neither emptied nor removed (report 165.2 E4-R2b)."""


def write_final_record(private_dir: Path, data: bytes) -> tuple[Path, bool]:
    """(target, the temporary name is still there). Atomic, and never over an existing file. The link is the moment the
    record exists; what happens to the temporary name after it cannot take that back, so a failed removal is reported and
    is not a failed finalisation (report 163 E4-R2a). Left behind, that name is the same file as the target.

    Until the link succeeds the temporary holds a complete status=pass record that is not final, so a failure empties it
    before trying to remove it: a name that could not be removed must not be a record the entry accepts. When neither
    worked, and a record cannot be ruled out, that is what is reported, whatever the failure of the link was. The entry
    cannot refuse such a file by itself; no record of a run stopped this way may be used."""
    target = Path(private_dir) / RECORD_NAME
    temporary = _temporary_of(target)
    handle = temporary.open("xb")  # an existing file is not ours: refused here and left untouched
    try:
        with handle:  # closed before any emptying: a buffer written at close must not refill the file
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, target)
    except BaseException as error:
        _empty_quietly(temporary)
        _unlink_quietly(temporary)
        if isinstance(error, Exception) and _holds_a_record(temporary):
            raise TemporaryRecordLeft() from error
        raise
    _unlink_quietly(temporary)
    return target, temporary.exists()


def retract_final_record(target: Path) -> bool:
    """Takes back a final record THIS process linked (its only caller holds what write_final_record returned), and returns
    whether no name is left holding it. Emptied first: the target and a temporary name left behind are one file, so this
    invalidates both even if neither can be removed."""
    target = Path(target)
    _empty_quietly(target)
    _unlink_quietly(target)
    temporary = _temporary_of(target)
    if temporary.exists():
        _empty_quietly(temporary)
        _unlink_quietly(temporary)
    return not _holds_a_record(target) and not _holds_a_record(temporary)


def supervise(cfg: Config, *, run_id: str, walltime_minutes: int, worker_argv: Sequence[str],
              limits: rc.Limits | None = None) -> int:
    shared = rc.SharedWriter(Path(cfg.shared_root) / run_id, SHARED_BYTES)
    limits = limits or rc.Limits(walltime_seconds=walltime_minutes * 60.0, private_bytes=PRIVATE_BYTES)
    private_run = Path(cfg.private_root) / run_id
    private_run.mkdir(parents=True, exist_ok=False, mode=0o700)
    private_dir = private_run / "e4"
    if any(name in os.environ for name in FORBIDDEN_ENVIRONMENT):  # the child would not see them: refuse here
        outcome = rc.ChildResult("forbidden_environment", 0.0, None)
    else:
        outcome = rc.run_child(worker_argv, env=rc.child_environment(), cwd=STAGE5, private_dir=private_dir,
                               limits=limits)
    head, dirty = _git()

    def summary_of(code: str | None, result: Any, temporary_left: bool = False) -> dict[str, Any]:
        return {"schema": SUMMARY_SCHEMA_NAME, "run_id": run_id, "status": "pass" if code is None else "stopped",
                "failure_code": code, "walltime_limit_minutes": walltime_minutes,
                "seconds": round(outcome.seconds, 3), "git_head": head, "git_dirty": dirty,
                "final_record_temporary_left": temporary_left, "result": result}

    def stopped(code: str) -> int:
        shared.write_failure(code)
        shared.seal()
        rc.progress("input_check", f"stopped {code}")
        return 4

    code, result, final = outcome.code, None, None
    if code is None:
        try:
            final = prepare_final(cfg, private_dir, outcome.result, run_id)
            result = {key: value for key, value in outcome.result.items() if key != "provisional_record_sha256"}
            result["record_sha256"] = hashlib.sha256(final).hexdigest()
        except rc.RealCheckError as error:
            code = error.code
    # The order is the contract: everything that can refuse comes first, the final record is the last thing to appear
    # but for the summary that names it, and a summary that cannot be written takes the record back.
    final_path, temporary_left = None, False  # set only when this process's link succeeded; only that may be taken back
    try:
        data = shared.prepare(summary_of(code, result), SUMMARY_SCHEMA)
    except rc.RealCheckError as error:
        return stopped(error.code)
    if code is None:
        try:
            final_path, temporary_left = write_final_record(private_dir, final)
        except TemporaryRecordLeft:
            code, temporary_left = "record_retract_failed", True
        except FileExistsError:
            code = "record_exists"
        except OSError:
            code = "record_finalize_failed"
    try:
        if code is not None:
            data = shared.prepare(summary_of(code, None, temporary_left), SUMMARY_SCHEMA)
        elif temporary_left:   # same fields, and "true" is shorter than "false": it fits what was checked above
            data = shared.prepare(summary_of(code, result, True), SUMMARY_SCHEMA)
        shared.commit("summary.json", data)
    except (OSError, rc.RealCheckError):
        if final_path is not None and not retract_final_record(final_path):
            return stopped("record_retract_failed")
        return stopped("record_finalize_failed")
    shared.seal()
    rc.progress("input_check", "passed" if code is None else f"stopped {code}")
    return 0 if code is None else 4


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 input_check (no option changes an input, a rule or a limit type)")
    parser.add_argument("--walltime_minutes", type=int, default=None, help="the limit fixed by the execution approval")
    parser.add_argument("--approved_pins_sha256", default="", help="the pins digest fixed by the approval record")
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cfg = Config(approved_pins_sha256=args.approved_pins_sha256)
    if args.worker is not None:
        return worker_main(cfg, Path(args.worker))
    if args.walltime_minutes is None or not 1 <= args.walltime_minutes <= 1440:
        rc.progress("input_check", "stopped walltime_limit_not_approved")
        return 2
    if not ic.is_sha256(args.approved_pins_sha256):
        rc.progress("input_check", "stopped pins_invalid")
        return 2
    run_id = rc.utc_stamp()
    private = Path(cfg.private_root) / run_id / "e4"
    try:
        return supervise(cfg, run_id=run_id, walltime_minutes=args.walltime_minutes,
                         worker_argv=[cfg.python, str(Path(__file__).resolve()), "--worker", str(private),
                                      "--approved_pins_sha256", args.approved_pins_sha256])
    except BaseException:  # noqa: BLE001 - a path in a traceback must not reach the terminal
        rc.progress("input_check", "stopped parent_failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
