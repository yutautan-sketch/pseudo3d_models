"""S5-19 preparation reads P1 and P2 (plan 4e-4 10.1, 6.7; report 157 K3 K5). DRAFT: not reviewed, not approved, never run.

Each stage is one limited read of real files, run by the user on the real machine under its own approval.

    P1  teacher expectation file   where it is, what already uses it, its SHA-256, an independent past hash if there is one
    P2  S5-18 arm A run            run_provenance.json and checkpoint_epoch_0020.pt under the existing provenance contract

What each stage opens, and nothing else:

    P1  train_stage5.sh and the S5-18 launcher (text, code of this repository); the pins file (bytes, for its hash); the
        expectation file (bytes, for its hash: never parsed, so its totals and `bound_to` are not read).
    P2  the split contract and manifest (no list, no H5); the pins file (bytes, for its hash); run_provenance.json (parsed);
        the checkpoint (bytes for its hash, then loaded on the CPU to read `epoch` and `config`; no weight is compared,
        kept or written).

The hash P1 reports is an observed value, not a proof that the file is the one S5-18 used (K3). Whether to fix it, and any
value of s5_19_real_pins.json, is decided elsewhere: the management chat accepts, the user fills the pins in. This script has
no path that writes the pins; it only reports that their bytes did not change while it ran.

Layout as the other real-data checks (s5_19_real_common): the work runs in a child with its output in the private directory;
only the parent writes the shared directory, each value checked against an enumerated schema first; fixed codes only on the
terminal. Limits are those of plan 6.7 and have no option: 10 minutes each, private 100 KB, shared 100 KB, no GPU.

    Exit 0 = passed, 4 = stopped with a fixed code (not repeated automatically), 2 = could not run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(HERE.parent / "dummy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_real_common as rc  # noqa: E402
from stage5.s519 import input_check as ic  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402

SUMMARY_SCHEMA_NAME = "s5_19_prepare_summary_v1"
STAGES = ("P1", "P2")
SHARED_ROOT = STAGE5.parent / ".tmp" / "s5_19_verify" / "prepare"
PRIVATE_ROOT = Path("/mnt/data/3d_projects/stage5_private_work/s5_19_v3")
SPLIT_PINS = STAGE5 / "stage5" / "config" / "split_contract_pins.json"
SPLIT_MANIFEST = "s5_16_bprime"
S5_18_LAUNCHER = STAGE5 / "checks" / "real_h5" / "run_stage5_s5_18_arm.sh"
RECORD_NAME = "prepare_record_DO_NOT_SHARE.json"
SCRIPT_NAMES = {"prepare_py": "checks/real_h5/check_stage5_s5_19_prepare.py",
                "prepare_sh": "checks/real_h5/check_stage5_s5_19_prepare.sh",
                "real_common_py": "checks/real_h5/s5_19_real_common.py"}
WALLTIME_MINUTES = 10
KB = 1024
LIMITS = rc.Limits(walltime_seconds=WALLTIME_MINUTES * 60.0, private_bytes=100 * KB)  # plan 6.7
SHARED_BYTES = 100 * KB
NO_PAST_HASH = "none"  # the explicit statement that no independent past hash is known; there is no default

P1_CHECKS = ("path_matches_s5_18_launcher", "train_stage5_takes_the_variable", "teacher_rules_pinned", "is_regular_file")
P2_CHECKS = ("contract_resolved", "provenance_loaded", "entry_unique_for_epoch", "file_name_matched",
             "checkpoint_sha256_matched", "run_contract_matched", "not_an_s5_19_checkpoint", "checkpoint_epoch_matched",
             "config_matched")

# ---- what may reach the shared side -------------------------------------------------------------------------------

_MAYBE_SHA = rc.maybe(rc.sha256_value)
_MAYBE_BOOL = rc.maybe(rc.boolean)
RESULT_SCHEMAS: dict[str, Callable[[Any], bool]] = {
    "P1": rc.fields({
        "read_finished": rc.boolean, "checks": rc.fields({name: rc.boolean for name in P1_CHECKS}),
        "teacher_expected_sha256": _MAYBE_SHA,
        "independent_past_hash": rc.maybe(rc.member("matched", "none_recorded", "mismatch")),
        "pins_sha256": _MAYBE_SHA, "pins_unchanged": _MAYBE_BOOL}),
    "P2": rc.fields({
        "read_finished": rc.boolean, "checks": rc.fields({name: rc.boolean for name in P2_CHECKS}),
        "provenance_sha256": _MAYBE_SHA, "checkpoint_sha256": _MAYBE_SHA, "epoch": rc.maybe(rc.integer(20, 20)),
        "pins_sha256": _MAYBE_SHA, "pins_unchanged": _MAYBE_BOOL}),
}


def summary_schema(stage: str) -> Callable[[Any], bool]:
    return rc.fields({
        "schema": rc.member(SUMMARY_SCHEMA_NAME), "run_id": rc.UTC_RUN_ID, "stage": rc.member(stage),
        "status": rc.member("pass", "stopped"), "failure_code": rc.FAILURE_CODE,
        "walltime_limit_minutes": rc.member(WALLTIME_MINUTES), "seconds": rc.number(0, 86400),
        "git_head": rc.GIT_HEAD, "git_dirty": _MAYBE_BOOL,
        "script_sha256": rc.fields({name: rc.sha256_value for name in SCRIPT_NAMES}),
        "result": rc.maybe(RESULT_SCHEMAS[stage])})


def new_result(stage: str) -> dict[str, Any]:
    if stage == "P1":
        return {"read_finished": False, "checks": dict.fromkeys(P1_CHECKS, False), "teacher_expected_sha256": None,
                "independent_past_hash": None, "pins_sha256": None, "pins_unchanged": None}
    return {"read_finished": False, "checks": dict.fromkeys(P2_CHECKS, False), "provenance_sha256": None,
            "checkpoint_sha256": None, "epoch": None, "pins_sha256": None, "pins_unchanged": None}


# ---- configuration ----------------------------------------------------------------------------------------------


@dataclass
class Config:
    independent_past_sha256: str = ""       # P1 only: NO_PAST_HASH or 64 hex digits, given explicitly; never searched for
    expected_path: Path = ic.TEACHER_EXPECTED_PATH
    s5_18_launcher: Path = S5_18_LAUNCHER
    train_stage5_sh: Path = ic.TRAIN_STAGE5_SH
    rules_sha256: str = ic.TEACHER_RULES_SHA256
    real_pins: Path = ic.PINS_PATH           # hashed, never written
    s5_18_run: Path | None = None            # None = the fixed run of the V3 check, so that there is one definition
    split_manifest: str = SPLIT_MANIFEST
    split_pins: Path = SPLIT_PINS
    private_root: Path = PRIVATE_ROOT
    shared_root: Path = SHARED_ROOT
    scripts_root: Path = STAGE5
    python: str = sys.executable
    # A self-check replaces these; the real run has no way to set them.
    contract_fn: Callable[["Config"], Mapping[str, str]] | None = field(default=None, repr=False)
    load_checkpoint_fn: Callable[[Path], Any] | None = field(default=None, repr=False)
    config_check_fn: Callable[[Mapping[str, Any]], None] | None = field(default=None, repr=False)


# ---- shared helpers of the two stages ----------------------------------------------------------------------------


def _pins_sha(cfg: Config) -> str:
    try:
        return ic.file_sha256(cfg.real_pins)
    except OSError:
        raise rc.RealCheckError("pins_invalid") from None


def _finish_pins(cfg: Config, result: dict[str, Any]) -> None:
    """The bytes of the pins, compared at the end. This reports; it fills in nothing and it adopts nothing."""
    result["pins_unchanged"] = _pins_sha(cfg) == result["pins_sha256"]
    if not result["pins_unchanged"]:
        raise rc.RealCheckError("pins_invalid")


def _write_private_record(private_dir: Path, record: Mapping[str, Any]) -> None:
    with (Path(private_dir) / RECORD_NAME).open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, sort_keys=True, allow_nan=False)


# ---- P1 -----------------------------------------------------------------------------------------------------------


def launcher_expected_path(text: str) -> str | None:
    """The expectation file the S5-18 launcher fixes, from its two assignment lines; None unless each appears once."""
    directories = re.findall(r'^SPLIT_DIR="([^"$]+)"$', text, flags=re.MULTILINE)
    names = re.findall(r'^S5_18_TEACHER_EXPECTED_JSON="\$\{SPLIT_DIR\}/([^"/$]+)"$', text, flags=re.MULTILINE)
    return f"{directories[0]}/{names[0]}" if len(directories) == 1 and len(names) == 1 else None


def run_p1(cfg: Config, private_dir: Path, result: dict[str, Any]) -> None:
    checks = result["checks"]
    result["pins_sha256"] = _pins_sha(cfg)
    # Existing use, from the code alone: nothing of the expectation file has been opened yet.
    try:
        launcher = Path(cfg.s5_18_launcher).read_text(encoding="utf-8")
        script = Path(cfg.train_stage5_sh).read_text(encoding="utf-8")
    except OSError:
        raise rc.RealCheckError("teacher_rules_mismatch") from None
    checks["path_matches_s5_18_launcher"] = (
        launcher_expected_path(launcher) == str(cfg.expected_path)
        and launcher.count('"TEACHER_EXPECTED_JSON=${S5_18_TEACHER_EXPECTED_JSON}"') == 1)
    checks["train_stage5_takes_the_variable"] = script.count('TEACHER_EXPECTED_JSON="${TEACHER_EXPECTED_JSON:-}"') == 1
    try:
        ic.extract_teacher_rules(script, expected_sha256=cfg.rules_sha256)
        checks["teacher_rules_pinned"] = True
    except S519Error:
        raise rc.RealCheckError("teacher_rules_mismatch") from None
    if not (checks["path_matches_s5_18_launcher"] and checks["train_stage5_takes_the_variable"]):
        raise rc.RealCheckError("teacher_expected_mismatch")
    # The file: its kind, then its bytes. It is hashed, not parsed.
    path = Path(cfg.expected_path)
    try:
        info = os.lstat(path)
    except OSError:
        raise rc.RealCheckError("teacher_expected_missing") from None
    checks["is_regular_file"] = stat.S_ISREG(info.st_mode)
    if not checks["is_regular_file"]:
        raise rc.RealCheckError("teacher_expected_missing")
    try:
        digest = ic.file_sha256(path)
    except OSError:
        raise rc.RealCheckError("teacher_expected_missing") from None
    result["teacher_expected_sha256"] = digest
    _write_private_record(private_dir, {"stage": "P1", "expected_path": str(path), "bytes": info.st_size,
                                        "mtime_ns": info.st_mtime_ns, "s5_18_launcher": str(cfg.s5_18_launcher),
                                        "bound_to_read": False, "sha256": digest})
    # K3: a past hash that exists is compared and a difference stops; none is a limit to record, not a pass.
    if cfg.independent_past_sha256 == NO_PAST_HASH:
        result["independent_past_hash"] = "none_recorded"
    elif digest == cfg.independent_past_sha256:
        result["independent_past_hash"] = "matched"
    else:
        result["independent_past_hash"] = "mismatch"
        raise rc.RealCheckError("teacher_expected_mismatch")
    _finish_pins(cfg, result)
    result["read_finished"] = True


# ---- P2 -----------------------------------------------------------------------------------------------------------


def _active_contract(cfg: Config) -> dict[str, str]:
    """The contract of the training entry, by manifest only. No list and no H5 is opened."""
    from stage5.evaluation import roles
    from stage5.utils.split_contract import SplitContractError, resolve_active_contract

    try:
        contract = resolve_active_contract(manifest_key=cfg.split_manifest, pins_path=cfg.split_pins, coverage_path=None)
    except Exception:  # noqa: BLE001 - the text can hold a path
        raise rc.RealCheckError("contract_unresolved") from None
    try:
        return {"manifest_sha256": contract.manifest.sha256,
                "train_identity_sha256": roles.manifest_identity(contract, "train_core"),
                "val_identity_sha256": roles.manifest_identity(contract, "validation")}
    except SplitContractError:
        raise rc.RealCheckError("role_identity_mismatch") from None


def _load_checkpoint_cpu(path: Path) -> Any:
    from infer_stage5 import load_checkpoint

    return load_checkpoint(path, map_location="cpu")


def run_p2(cfg: Config, private_dir: Path, result: dict[str, Any]) -> None:
    import check_stage5_s5_19_v3 as v3  # one definition of the run, the epoch, the file name and the fixed config

    from stage5.evaluation import provenance as prov

    checks = result["checks"]
    result["pins_sha256"] = _pins_sha(cfg)
    contract = (cfg.contract_fn or _active_contract)(cfg)
    checks["contract_resolved"] = True
    run = Path(cfg.s5_18_run) if cfg.s5_18_run is not None else v3.S5_18_RUN
    provenance_path = run / prov.RUN_PROVENANCE_NAME
    checkpoint_path = run / v3.S5_18_FILE_NAME
    try:
        result["provenance_sha256"] = ic.file_sha256(provenance_path)
        provenance = prov.load_run_provenance(provenance_path)
        checks["provenance_loaded"] = True
        entry = prov.checkpoint_entry(provenance, v3.S5_18_EPOCH)
        checks["entry_unique_for_epoch"] = True
    except (OSError, ValueError, prov.ProvenanceError):
        raise rc.RealCheckError("provenance_rejected") from None
    checks["file_name_matched"] = entry.get("file_name") == v3.S5_18_FILE_NAME
    try:
        digest = ic.file_sha256(checkpoint_path)
    except OSError:
        raise rc.RealCheckError("checkpoint_rejected") from None
    result["checkpoint_sha256"] = digest
    checks["checkpoint_sha256_matched"] = str(entry.get("sha256", "")).lower() == digest
    try:
        # The existing functions decide; the two booleans above only say which part differed.
        prov.verify_checkpoint(provenance, checkpoint_sha256=digest, file_name=v3.S5_18_FILE_NAME, epoch=v3.S5_18_EPOCH)
        prov.verify_run_contract(provenance, **contract)
        checks["run_contract_matched"] = True
    except prov.ProvenanceError:
        raise rc.RealCheckError("provenance_rejected") from None
    try:
        checkpoint = (cfg.load_checkpoint_fn or _load_checkpoint_cpu)(checkpoint_path)
    except Exception:  # noqa: BLE001 - classified; the text stays out of the shared side
        raise rc.RealCheckError("checkpoint_rejected") from None
    if not isinstance(checkpoint, Mapping):
        raise rc.RealCheckError("checkpoint_rejected")
    if "s519" in checkpoint or checkpoint.get("schema") == "s519-state-v1":
        raise rc.RealCheckError("s5_19_checkpoint_refused")
    checks["not_an_s5_19_checkpoint"] = True
    if checkpoint.get("epoch") != v3.S5_18_EPOCH:
        raise rc.RealCheckError("checkpoint_rejected")
    checks["checkpoint_epoch_matched"] = True
    result["epoch"] = v3.S5_18_EPOCH
    config = checkpoint.get("config")
    (cfg.config_check_fn or v3.check_s5_18_config)(config if isinstance(config, Mapping) else {})  # stops on a difference
    checks["config_matched"] = True
    _write_private_record(private_dir, {"stage": "P2", "run": str(run), "checkpoint_entry": dict(entry),
                                        "checkpoint_bytes": checkpoint_path.stat().st_size,
                                        "provenance_bytes": provenance_path.stat().st_size,
                                        "provenance_copied": False})
    _finish_pins(cfg, result)
    result["read_finished"] = True


STAGE_BODIES = {"P1": run_p1, "P2": run_p2}


# ---- child and parent -------------------------------------------------------------------------------------------


def worker_main(cfg: Config, stage: str, private_dir: Path) -> int:
    os.umask(0o077)
    private_dir = Path(private_dir)
    result = new_result(stage)

    def work() -> dict[str, Any]:
        try:
            STAGE_BODIES[stage](cfg, private_dir, result)
        except BaseException:
            rc.write_outcome(private_dir, code=None, result=result)  # what was established survives; the guard adds the code
            raise
        return result

    return rc.worker_guard(private_dir, work)


def _git() -> tuple[str | None, bool | None]:
    from stage5.evaluation import provenance as prov

    state = prov.git_state(STAGE5)
    return state.get("head"), state.get("dirty")


def supervise(cfg: Config, stage: str, *, run_id: str, worker_argv: Sequence[str], limits: rc.Limits = LIMITS) -> int:
    shared = rc.SharedWriter(Path(cfg.shared_root) / run_id, SHARED_BYTES)
    private_run = Path(cfg.private_root) / run_id
    private_run.mkdir(parents=True, exist_ok=False, mode=0o700)
    outcome = rc.run_child(worker_argv, env=rc.child_environment(), cwd=STAGE5, private_dir=private_run / stage.lower(),
                           limits=limits)
    code, result = outcome.code, outcome.result
    # A child that reports success has to show it: every check true and the read finished.
    if code is None and not (isinstance(result, dict) and result.get("read_finished") is True
                             and isinstance(result.get("checks"), dict) and all(v is True for v in result["checks"].values())):
        code = "child_failed"
    head, dirty = _git()
    summary = {"schema": SUMMARY_SCHEMA_NAME, "run_id": run_id, "stage": stage, "status": "pass" if code is None else "stopped",
               "failure_code": code, "walltime_limit_minutes": WALLTIME_MINUTES, "seconds": round(outcome.seconds, 3),
               "git_head": head, "git_dirty": dirty,
               "script_sha256": {name: ic.file_sha256(Path(cfg.scripts_root) / relative)
                                 for name, relative in SCRIPT_NAMES.items()},
               "result": result}
    try:
        shared.write_json("summary.json", summary, summary_schema(stage))
    except rc.RealCheckError as error:   # not written, not even in part
        shared.write_failure(error.code)
        shared.seal()
        rc.progress(stage, f"stopped {error.code}")
        return 4
    shared.seal()
    rc.progress(stage, "passed" if code is None else f"stopped {code}")
    return 0 if code is None else 4


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 preparation reads (no option changes a target, a limit or the output)")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--independent_past_sha256", default="",
                        help=f"P1 only, required: {NO_PAST_HASH!r} or the 64 hex digits fixed by the approval")
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    past = args.independent_past_sha256
    if (args.stage == "P1" and past != NO_PAST_HASH and not ic.is_sha256(past)) or (args.stage == "P2" and past):
        rc.progress(args.stage, "stopped past_hash_argument_invalid")
        return 2
    cfg = Config(independent_past_sha256=past)
    if args.worker is not None:
        return worker_main(cfg, args.stage, Path(args.worker))
    run_id = rc.utc_stamp()
    private = Path(cfg.private_root) / run_id / args.stage.lower()
    worker = [cfg.python, str(Path(__file__).resolve()), "--stage", args.stage, "--worker", str(private)]
    if past:
        worker += ["--independent_past_sha256", past]
    try:
        return supervise(cfg, args.stage, run_id=run_id, worker_argv=worker)
    except BaseException:  # noqa: BLE001 - a path in a traceback must not reach the terminal
        rc.progress(args.stage, "stopped parent_failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
