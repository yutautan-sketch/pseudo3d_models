"""S5-19 preparation reads P1 / P2: self-check on synthetic files. DRAFT: not reviewed, never run.

No real expectation file, provenance, checkpoint, split or pins: every target is a file made here, and the real roots of
Config are replaced before anything runs. Checks the flow, the fixed codes and what reaches the shared side. It does not
confirm anything about the real files. Not part of the 43 IDs or of A-CMP. Needs the Stage5 interpreter because P2 imports
the V3 check and its config comparison (torch); nothing is loaded on a GPU.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_prepare.py; echo "exit=$?"

Entry cases (report 195.3 (2)), apart from the stage bodies above:
  launcher   check_stage5_s5_19_prepare.sh run by bash with PYTHON set to a stub that records its arguments and environment;
             the shell's own `cd` goes to the fixed Stage5 directory (code, not data). The real interpreter is not behind it.
  main       the real main() in this process, Config replaced by a synthetic one whose paths are checked first, and its worker
             command started for real (rc.run_child) through a shim that runs this file with --entry-worker; that worker calls
             the real main() --worker branch under the same replacement. The real _active_contract (resolve_active_contract on a
             pinned synthetic contract) and the real _load_checkpoint_cpu (torch.load of a synthetic checkpoint) run there, and
             the real V3 config rule. Parent and worker run under s5_19_real_read_guard and any refusal fails the case.
  Not shown: main() building the real default Config (real paths). That is reached only by the real read, with no argument
  or variable to change a path, and a failure there is not repeated automatically.
The summary line adds the sources the workers imported (child_source_sha256) and the shell scripts run (executed_script_sha256).
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(STAGE5 / "checks" / "real_h5")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_stage5_s5_19_prepare as prep  # noqa: E402
import s5_19_real_common as rc  # noqa: E402
import s5_19_real_read_guard as rg  # noqa: E402

CASES: dict[str, Callable[[], dict[str, bool]]] = {}
CHILD_SOURCES: dict[str, str] = {}      # what the entry workers imported (union; a differing hash is a failure)
CHILD_SOURCE_CONFLICTS: list[str] = []
EXECUTED_SCRIPTS = ("checks/real_h5/check_stage5_s5_19_prepare.sh",)
PREPARE_PY = STAGE5 / "checks" / "real_h5" / "check_stage5_s5_19_prepare.py"
CONFIG_PATHS = ("expected_path", "s5_18_launcher", "train_stage5_sh", "real_pins", "split_pins", "private_root", "shared_root")


def case(function: Callable[[], dict[str, bool]]) -> Callable[[], dict[str, bool]]:
    CASES[function.__name__] = function
    return function


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class World:
    """A temporary tree holding every file a stage reads; the expectation file is deliberately not JSON."""

    EXPECTED_BYTES = b"not json: this file is hashed and never parsed\n"
    PINS_BYTES = b'{"schema": "synthetic pins"}\n'
    RULES = "print('rules')\n"

    def __init__(self, root: Path) -> None:
        self.root = root
        self.expected = root / "split" / "teacher_preflight_expected_162.json"
        self.expected.parent.mkdir()
        self.expected.write_bytes(self.EXPECTED_BYTES)
        self.pins = root / "pins.json"
        self.pins.write_bytes(self.PINS_BYTES)
        self.launcher = root / "run_arm.sh"
        self.launcher.write_text(f'SPLIT_DIR="{self.expected.parent}"\n'
                                 'S5_18_TEACHER_EXPECTED_JSON="${SPLIT_DIR}/teacher_preflight_expected_162.json"\n'
                                 '  "TEACHER_EXPECTED_JSON=${S5_18_TEACHER_EXPECTED_JSON}"\n', encoding="utf-8")
        self.train_sh = root / "train_stage5.sh"
        self.train_sh.write_text('TEACHER_EXPECTED_JSON="${TEACHER_EXPECTED_JSON:-}"\n'
                                 '  "${PREFLIGHT_PRIVATE_LOG}" <<\'PY\'\n' + self.RULES + "PY\n", encoding="utf-8")
        self.run_dir = root / "s5_18_run"
        self.run_dir.mkdir()
        self.checkpoint = self.run_dir / "checkpoint_epoch_0020.pt"
        self.checkpoint.write_bytes(b"synthetic checkpoint bytes")
        self.contract = {"manifest_sha256": "a" * 64, "train_identity_sha256": "b" * 64, "val_identity_sha256": "c" * 64}
        self.write_provenance()

    def write_provenance(self, **changes: Any) -> None:
        entry = {"epoch": 20, "file_name": "checkpoint_epoch_0020.pt", "sha256": sha(self.checkpoint.read_bytes())}
        record = {"schema": "stage5_s5_18_run_provenance_v1", **self.contract, "config_sha256": "d" * 64,
                  "checkpoints": [entry]}
        record.update(changes)
        (self.run_dir / "run_provenance.json").write_text(json.dumps(record), encoding="utf-8")

    def config(self, past: str = prep.NO_PAST_HASH, **changes: Any) -> prep.Config:
        settings: dict[str, Any] = {
            "independent_past_sha256": past, "expected_path": self.expected, "s5_18_launcher": self.launcher,
            "train_stage5_sh": self.train_sh, "rules_sha256": sha(self.RULES.encode("utf-8")), "real_pins": self.pins,
            "s5_18_run": self.run_dir, "private_root": self.root / "private", "shared_root": self.root / "shared",
            "contract_fn": lambda _cfg: dict(self.contract),
            "load_checkpoint_fn": lambda _path: {"epoch": 20, "config": {"synthetic": True}},
            "config_check_fn": lambda _config: None}
        settings.update(changes)
        return prep.Config(**settings)

    def body(self, stage: str, cfg: prep.Config) -> tuple[str | None, dict[str, Any]]:
        """One stage body, as the worker runs it, in this process: (fixed code or None, what it established)."""
        private = self.root / "private_dir"
        private.mkdir(exist_ok=True)
        (private / prep.RECORD_NAME).unlink(missing_ok=True)
        result = prep.new_result(stage)
        try:
            prep.STAGE_BODIES[stage](cfg, private, result)
        except rc.RealCheckError as error:
            return error.code, result
        return None, result


def in_world(function: Callable[[World], dict[str, bool]]) -> dict[str, bool]:
    with tempfile.TemporaryDirectory() as directory:
        return function(World(Path(directory)))


# ---- P1 -----------------------------------------------------------------------------------------------------------


@case
def p1_no_past_hash_is_recorded_as_a_limit() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        code, result = w.body("P1", w.config())
        return {"passes": code is None and result["read_finished"] is True,
                "none_recorded": result["independent_past_hash"] == "none_recorded",
                "hash": result["teacher_expected_sha256"] == sha(World.EXPECTED_BYTES),
                "every_check": all(result["checks"].values()), "schema": prep.RESULT_SCHEMAS["P1"](result)}
    return in_world(run)


@case
def p1_past_hash_matched_and_mismatch_stops() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        good, good_result = w.body("P1", w.config(past=sha(World.EXPECTED_BYTES)))
        bad, bad_result = w.body("P1", w.config(past="0" * 64))
        return {"matched": good is None and good_result["independent_past_hash"] == "matched",
                "stops": bad == "teacher_expected_mismatch", "named": bad_result["independent_past_hash"] == "mismatch",
                "not_finished": bad_result["read_finished"] is False}
    return in_world(run)


@case
def p1_never_parses_the_file() -> dict[str, bool]:
    """Not JSON, and it passes: nothing of the content (totals, bound_to) can have been read as data."""
    def run(w: World) -> dict[str, bool]:
        code, _result = w.body("P1", w.config())
        record = json.loads((w.root / "private_dir" / prep.RECORD_NAME).read_text(encoding="utf-8"))
        return {"passes": code is None, "records_it_was_not_read": record["bound_to_read"] is False}
    return in_world(run)


@case
def p1_a_launcher_elsewhere_stops_before_the_file_is_opened() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        w.launcher.write_text('SPLIT_DIR="/elsewhere"\nS5_18_TEACHER_EXPECTED_JSON="${SPLIT_DIR}/other.json"\n', encoding="utf-8")
        code, result = w.body("P1", w.config())
        return {"stops": code == "teacher_expected_mismatch", "named": result["checks"]["path_matches_s5_18_launcher"] is False,
                "no_hash": result["teacher_expected_sha256"] is None}
    return in_world(run)


@case
def p1_missing_file_and_symlink_stop() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        target = w.root / "real_elsewhere.json"
        w.expected.rename(target)
        missing, _ = w.body("P1", w.config())
        w.expected.symlink_to(target)
        link, link_result = w.body("P1", w.config())
        return {"missing": missing == "teacher_expected_missing", "symlink": link == "teacher_expected_missing",
                "no_hash": link_result["teacher_expected_sha256"] is None}
    return in_world(run)


@case
def p1_other_rules_stop() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        code, _result = w.body("P1", w.config(rules_sha256="0" * 64))
        return {"stops": code == "teacher_rules_mismatch"}
    return in_world(run)


# ---- P2 -----------------------------------------------------------------------------------------------------------


@case
def p2_passes_on_a_consistent_run() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        code, result = w.body("P2", w.config(past=""))
        private = (w.root / "private_dir" / prep.RECORD_NAME).read_text(encoding="utf-8")
        return {"passes": code is None and result["read_finished"] is True, "every_check": all(result["checks"].values()),
                "epoch": result["epoch"] == 20, "hash": result["checkpoint_sha256"] == sha(w.checkpoint.read_bytes()),
                "schema": prep.RESULT_SCHEMAS["P2"](result), "provenance_not_copied": '"config_sha256"' not in private}
    return in_world(run)


@case
def p2_each_provenance_difference_stops() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        out: dict[str, bool] = {}
        entry = {"epoch": 20, "file_name": "checkpoint_epoch_0020.pt", "sha256": sha(w.checkpoint.read_bytes())}
        for name, changes, failed in (
                ("no_entry", {"checkpoints": []}, "entry_unique_for_epoch"),
                ("two_entries", {"checkpoints": [entry, entry]}, "entry_unique_for_epoch"),
                ("file_name", {"checkpoints": [{**entry, "file_name": "other.pt"}]}, "file_name_matched"),
                ("sha256", {"checkpoints": [{**entry, "sha256": "0" * 64}]}, "checkpoint_sha256_matched"),
                ("contract", {"manifest_sha256": "0" * 64}, "run_contract_matched")):
            w.write_provenance(**changes)
            code, result = w.body("P2", w.config(past=""))
            out[name] = code == "provenance_rejected" and result["checks"][failed] is False
        w.write_provenance(schema="another_schema")
        code, _result = w.body("P2", w.config(past=""))
        out["schema"] = code == "provenance_rejected"
        return out
    return in_world(run)


@case
def p2_each_checkpoint_difference_stops() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        def code_for(loaded: Any) -> str | None:
            return w.body("P2", w.config(past="", load_checkpoint_fn=lambda _path: loaded))[0]

        def unreadable(_path: Path) -> Any:
            raise ValueError("synthetic")

        def differs(_config: Any) -> None:
            raise rc.RealCheckError("checkpoint_config_mismatch")

        return {"s5_19_record": code_for({"epoch": 20, "s519": {}}) == "s5_19_checkpoint_refused",
                "s5_19_schema": code_for({"epoch": 20, "schema": "s519-state-v1"}) == "s5_19_checkpoint_refused",
                "other_epoch": code_for({"epoch": 19, "config": {}}) == "checkpoint_rejected",
                "not_a_mapping": code_for([1, 2]) == "checkpoint_rejected",
                "unreadable": w.body("P2", w.config(past="", load_checkpoint_fn=unreadable))[0] == "checkpoint_rejected",
                "config": w.body("P2", w.config(past="", config_check_fn=differs))[0] == "checkpoint_config_mismatch"}
    return in_world(run)


@case
def p2_the_real_config_rule_is_the_v3_one() -> dict[str, bool]:
    """The comparison P2 uses by default, on the values it fixes and on one changed value."""
    import check_stage5_s5_19_v3 as v3

    good = {**v3.S5_18_CONFIG, "feature_names": list(v3.F_FEATURES)}
    bad = {**good, "pointnext_nsample": 16}

    def run(w: World) -> dict[str, bool]:
        settings = {"past": "", "config_check_fn": None}
        passed = w.body("P2", w.config(load_checkpoint_fn=lambda _p: {"epoch": 20, "config": good}, **settings))[0]
        failed = w.body("P2", w.config(load_checkpoint_fn=lambda _p: {"epoch": 20, "config": bad}, **settings))[0]
        absent = w.body("P2", w.config(load_checkpoint_fn=lambda _p: {"epoch": 20}, **settings))[0]
        return {"passes": passed is None, "changed_value": failed == "checkpoint_config_mismatch",
                "no_config": absent == "checkpoint_config_mismatch"}
    return in_world(run)


# ---- pins, parent, shared side ------------------------------------------------------------------------------------


@case
def pins_are_never_written() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        before = w.pins.stat().st_mtime_ns
        p1, p1_result = w.body("P1", w.config())
        p2, p2_result = w.body("P2", w.config(past=""))
        return {"both_pass": p1 is None and p2 is None, "same_bytes": w.pins.read_bytes() == World.PINS_BYTES,
                "same_mtime": w.pins.stat().st_mtime_ns == before,
                "reported": p1_result["pins_unchanged"] is True and p2_result["pins_unchanged"] is True,
                "no_writer_in_the_source": "real_pins" not in _writer_lines()}
    return in_world(run)


def _writer_lines() -> str:
    """The lines of the script that can write, to confirm that none of them names the pins."""
    words = ("write_text", "write_bytes", ".open(", "json.dump", "os.replace", "unlink", "rename")
    source = (STAGE5 / "checks" / "real_h5" / "check_stage5_s5_19_prepare.py").read_text(encoding="utf-8")
    return "\n".join(line for line in source.splitlines() if any(word in line for word in words))


@case
def pins_changed_during_the_read_stops() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        def change_pins(_path: Path) -> Any:
            w.pins.write_bytes(b"changed\n")
            return {"epoch": 20, "config": {}}

        code, result = w.body("P2", w.config(past="", load_checkpoint_fn=change_pins))
        return {"stops": code == "pins_invalid", "reported": result["pins_unchanged"] is False,
                "not_finished": result["read_finished"] is False}
    return in_world(run)


def _fake_child(outcome: dict[str, Any], private: Path, exit_code: int = 0) -> list[str]:
    program = ("import json, pathlib, sys\n"
               f"pathlib.Path({str(private / 'outcome_DO_NOT_SHARE.json')!r}).write_text({json.dumps(outcome)!r})\n"
               f"sys.exit({exit_code})\n")
    return [sys.executable, "-c", program]


def _supervised(w: World, stage: str, result: Any, code: str | None = None) -> tuple[int, dict[str, Any] | None, list[str]]:
    cfg = w.config(scripts_root=STAGE5)
    run_id = "20261106T000000Z"
    private = cfg.private_root / run_id / stage.lower()
    limits = rc.Limits(walltime_seconds=60.0, private_bytes=100 * 1024)
    exit_code = prep.supervise(cfg, stage, run_id=run_id, worker_argv=_fake_child({"code": code, "result": result}, private),
                               limits=limits)
    shared = cfg.shared_root / run_id
    summary = shared / "summary.json"
    return (exit_code, json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None,
            sorted(p.name for p in shared.iterdir()))


@case
def parent_writes_a_passing_summary_with_the_schema() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        result = prep.new_result("P1")
        result.update(read_finished=True, checks=dict.fromkeys(prep.P1_CHECKS, True), teacher_expected_sha256="e" * 64,
                      independent_past_hash="none_recorded", pins_sha256="f" * 64, pins_unchanged=True)
        exit_code, summary, _names = _supervised(w, "P1", result)
        return {"exit": exit_code == 0, "status": summary is not None and summary["status"] == "pass",
                "limit": summary is not None and summary["walltime_limit_minutes"] == 10}
    return in_world(run)


@case
def parent_refuses_a_success_without_every_check() -> dict[str, bool]:
    def run(w: World) -> dict[str, bool]:
        result = prep.new_result("P1")
        result.update(read_finished=True)   # every check still false
        exit_code, summary, _names = _supervised(w, "P1", result)
        return {"exit": exit_code == 4, "code": summary is not None and summary["failure_code"] == "child_failed"}
    return in_world(run)


@case
def parent_keeps_a_path_off_the_shared_side() -> dict[str, bool]:
    """A value outside the enumeration is not written at all: only the fixed failure remains."""
    def run(w: World) -> dict[str, bool]:
        result = prep.new_result("P1")
        result.update(read_finished=True, checks=dict.fromkeys(prep.P1_CHECKS, True),
                      teacher_expected_sha256="/mnt/data/some/path.h5")
        exit_code, summary, names = _supervised(w, "P1", result)
        added = prep.new_result("P2")
        return {"exit": exit_code == 4, "no_summary": summary is None, "only_the_failure": names == ["failure.json"],
                "extra_key_refused": not prep.RESULT_SCHEMAS["P2"]({**added, "path": "/mnt/data/x"})}
    return in_world(run)


@case
def main_refuses_a_bad_past_hash_argument() -> dict[str, bool]:
    def quiet(argv: list[str]) -> int:
        return prep.main(argv)
    return {"p1_empty": quiet(["--stage", "P1"]) == 2,
            "p1_short": quiet(["--stage", "P1", "--independent_past_sha256", "abc"]) == 2,
            "p1_upper": quiet(["--stage", "P1", "--independent_past_sha256", "A" * 64]) == 2,
            "p2_given": quiet(["--stage", "P2", "--independent_past_sha256", "a" * 64]) == 2}


# ---- entry: the launcher, main() and its worker as real processes (report 195.3 (2)) ------------------------------------


class EntryWorld(World):
    """World plus what the real functions behind the entry read: a pinned synthetic split contract (no list, no H5) and a
    checkpoint written by torch.save with the values the V3 rule fixes."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        import torch

        import check_stage5_s5_19_v3 as v3

        self.split_pins = self._split_contract()
        torch.save({"epoch": 20, "config": {**v3.S5_18_CONFIG, "feature_names": list(v3.F_FEATURES)}}, self.checkpoint)
        self.write_provenance()

    def _split_contract(self) -> Path:
        directory = self.root / "contract"
        directory.mkdir()
        registry = directory / "registry.json"
        registry.write_text(json.dumps({"schema": "stage5_seal_registry_v1", "sealed_video_identities": ["20990101_999999_1"],
                                        "sealed_list_identity_sha256": "sealed-list-hash"}), encoding="utf-8")
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({
            "schema": "stage5_split_contract_v1", "name": "synthetic", "allows_new_training": True,
            "lists": {"train_core": {"identity_sha256": "1" * 64}, "validation": {"identity_sha256": "2" * 64},
                      "internal_test": {"identity_sha256": "sealed-list-hash"}},
            "sealed_splits": ["internal_test"], "seal_registry_required": True}), encoding="utf-8")
        pins = directory / "pins.json"
        pins.write_text(json.dumps({"schema": "stage5_split_contract_pins_v1", "pins": {
            "seal_registry": {"path": str(registry), "expected_sha256": sha(registry.read_bytes())},
            "synthetic": {"path": str(manifest), "expected_sha256": sha(manifest.read_bytes())}}}), encoding="utf-8")
        # By hand, what the run's provenance must name: the manifest file's SHA-256 and the two role identities.
        self.contract = {"manifest_sha256": sha(manifest.read_bytes()), "train_identity_sha256": "1" * 64,
                         "val_identity_sha256": "2" * 64}
        return pins

    def entry_config(self, python: Path) -> prep.Config:
        """Every function of the real path (contract, loader, config rule): only the paths are synthetic."""
        return dataclasses.replace(self.config(past=""), split_manifest="synthetic", split_pins=self.split_pins,
                                   scripts_root=STAGE5, python=str(python), contract_fn=None, load_checkpoint_fn=None,
                                   config_check_fn=None)


def _executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _shim(w: EntryWorld, base: prep.Config, violations: Path) -> tuple[Path, Path, Path]:
    """cfg.python of the parent: starts this file as the worker, which replaces Config the same way and calls the real main()."""
    spec = w.root / "entry_spec.json"
    log = w.root / "worker_argv.jsonl"
    sources = w.root / "worker_sources.jsonl"
    values = {name: str(getattr(base, name)) for name in (*CONFIG_PATHS, "s5_18_run")}
    spec.write_text(json.dumps({"config": {**values, "rules_sha256": base.rules_sha256, "split_manifest": base.split_manifest},
                                "log": str(log), "violations": str(violations), "sources": str(sources)}), encoding="utf-8")
    shim = _executable(w.root / "python_shim.sh",
                       f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" --entry-worker "{spec}" "$@"\n')
    return shim, log, sources


def entry_worker(spec_path: str, argv: list[str]) -> int:
    """The worker side: what `python check_stage5_s5_19_prepare.py --stage .. --worker ..` runs, on the synthetic Config."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    with open(spec["log"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    if not argv or argv[0] != str(PREPARE_PY):
        return 70
    values = spec["config"]
    base = prep.Config(**{name: Path(values[name]) for name in (*CONFIG_PATHS, "s5_18_run")},
                       rules_sha256=values["rules_sha256"], split_manifest=values["split_manifest"], scripts_root=STAGE5)
    prep.Config = lambda independent_past_sha256="": dataclasses.replace(base, independent_past_sha256=independent_past_sha256)
    guard = rg.Guard(record=spec["violations"], programs=(sys.executable, "git"))
    try:
        with guard.active():
            return prep.main(argv[1:])
    finally:
        import s5_19_draft_sources

        with open(spec["sources"], "a", encoding="utf-8") as handle:   # outside the private directory of the stage
            handle.write(json.dumps(s5_19_draft_sources.loaded_sources()) + "\n")


def _collect_child_sources(path: Path) -> list[dict[str, str]]:
    runs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    for sources in runs:
        for name, digest in sources.items():
            if CHILD_SOURCES.setdefault(name, digest) != digest:
                CHILD_SOURCE_CONFLICTS.append(name)
    return runs


def _entry_main(stage: str, argv: list[str], prepare: Callable[[EntryWorld], None] | None = None) -> dict[str, Any]:
    """The real main() of the parent, its worker started for real. Returns what the case judges."""
    violations = Path(tempfile.mkdtemp(prefix="s519_prepare_guard_")) / "violations.txt"
    with tempfile.TemporaryDirectory() as directory:
        w = EntryWorld(Path(directory))
        if prepare is not None:
            prepare(w)
        guard = rg.Guard(record=violations, programs=(sys.executable, "git"))
        base = w.entry_config(Path(sys.executable))
        shim, log, sources = _shim(w, base, violations)
        guard.allow(shim)
        base = dataclasses.replace(base, python=str(shim))
        problems = rg.outside(w.root, {name: getattr(base, name) for name in (*CONFIG_PATHS, "s5_18_run")})
        if problems:
            raise RuntimeError(f"the case's Config is not synthetic: {problems}")
        real_config = prep.Config
        prep.Config = lambda independent_past_sha256="": dataclasses.replace(base, independent_past_sha256=independent_past_sha256)
        terminal = io.StringIO()
        try:
            with guard.active(), contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(terminal):
                status = prep.main(argv)
        finally:
            prep.Config = real_config
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        summaries = list((w.root / "shared").glob("*/summary.json"))
        records = list((w.root / "private").glob(f"*/{stage.lower()}/{prep.RECORD_NAME}"))
        return {"status": status, "terminal": terminal.getvalue(), "calls": calls, "records": records,
                "summary": json.loads(summaries[0].read_text(encoding="utf-8")) if len(summaries) == 1 else None,
                "worker_dir": [p.parent for p in records], "private_dirs": sorted((w.root / "private").glob(f"*/{stage.lower()}")),
                "refused": guard.violations + (violations.read_text(encoding="utf-8").splitlines() if violations.exists() else []),
                "child_sources": _collect_child_sources(sources), "root": str(w.root),
                "checkpoint_sha256": sha(w.checkpoint.read_bytes()), "config_restored": prep.Config is real_config}


def _passed(out: dict[str, Any], stage: str) -> bool:
    s = out["summary"] or {}
    result = s.get("result") or {}
    return (out["status"] == 0 and s.get("status") == "pass" and s.get("failure_code") is None
            and result.get("read_finished") is True and all(v is True for v in result.get("checks", {}).values())
            and out["terminal"] == f"[{stage}] passed\n")


def _connected(out: dict[str, Any], stage: str, tail: list[str]) -> bool:
    """One worker, started with the parent's own command: the script, the stage, --worker <its private dir>, the rest."""
    calls = out["calls"]
    return (len(calls) == 1 and calls[0][:3] == [str(PREPARE_PY), "--stage", stage] and calls[0][3] == "--worker"
            and len(out["private_dirs"]) == 1 and Path(calls[0][4]) == out["private_dirs"][0] and calls[0][5:] == tail)


@case
def entry_p1_main_and_worker_as_processes() -> dict[str, bool]:
    out = _entry_main("P1", ["--stage", "P1", "--independent_past_sha256", prep.NO_PAST_HASH])
    result = (out["summary"] or {}).get("result") or {}
    sources = out["child_sources"][0] if out["child_sources"] else {}
    return {"passes_end_to_end": _passed(out, "P1"), "connected": _connected(out, "P1", ["--independent_past_sha256", "none"]),
            "hash_of_the_synthetic_file": result.get("teacher_expected_sha256") == sha(World.EXPECTED_BYTES),
            "private_record_in_the_worker_dir": len(out["records"]) == 1,
            "nothing_refused": not out["refused"], "no_path_on_the_terminal": out["root"] not in out["terminal"],
            "worker_ran_the_real_script": "checks/real_h5/check_stage5_s5_19_prepare.py" in sources,
            "config_restored": out["config_restored"]}


@case
def entry_p2_real_contract_and_checkpoint_loader() -> dict[str, bool]:
    out = _entry_main("P2", ["--stage", "P2"])
    result = (out["summary"] or {}).get("result") or {}
    sources = out["child_sources"][0] if out["child_sources"] else {}
    return {"passes_end_to_end": _passed(out, "P2"), "connected": _connected(out, "P2", []),
            "checkpoint_hash": result.get("checkpoint_sha256") == out["checkpoint_sha256"], "epoch": result.get("epoch") == 20,
            "contract_and_config_checked": result.get("checks", {}).get("contract_resolved") is True
            and result.get("checks", {}).get("config_matched") is True,
            "real_functions_loaded": all(name in sources for name in (
                "stage5/utils/split_contract.py", "stage5/evaluation/roles.py", "infer_stage5.py",
                "checks/real_h5/check_stage5_s5_19_v3.py", "checks/real_h5/check_stage5_s5_19_prepare.py")),
            "nothing_refused": not out["refused"], "no_path_on_the_terminal": out["root"] not in out["terminal"]}


@case
def entry_p2_failures_of_the_real_functions_stop_with_their_codes() -> dict[str, bool]:
    def other_contract(w: EntryWorld) -> None:
        w.contract = {**w.contract, "manifest_sha256": "0" * 64}
        w.write_provenance()

    def unpinned(w: EntryWorld) -> None:
        manifest = w.root / "contract" / "manifest.json"
        manifest.write_text(manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")   # no longer the pinned bytes

    def not_a_checkpoint(w: EntryWorld) -> None:
        w.checkpoint.write_bytes(b"not a torch file")
        w.write_provenance()

    def other_config(w: EntryWorld) -> None:
        import torch

        import check_stage5_s5_19_v3 as v3

        torch.save({"epoch": 20, "config": {**v3.S5_18_CONFIG, "pointnext_nsample": 16,
                                            "feature_names": list(v3.F_FEATURES)}}, w.checkpoint)
        w.write_provenance()

    def stopped(prepare: Callable[[EntryWorld], None], code: str) -> bool:
        out = _entry_main("P2", ["--stage", "P2"], prepare)
        s = out["summary"] or {}
        return (out["status"] == 4 and s.get("status") == "stopped" and s.get("failure_code") == code
                and out["terminal"] == f"[P2] stopped {code}\n" and not out["refused"] and len(out["calls"]) == 1)

    return {"provenance_of_another_contract": stopped(other_contract, "provenance_rejected"),
            "manifest_not_the_pinned_one": stopped(unpinned, "contract_unresolved"),
            "file_torch_cannot_load": stopped(not_a_checkpoint, "checkpoint_rejected"),
            "checkpoint_with_another_config": stopped(other_config, "checkpoint_config_mismatch")}


@case
def entry_the_real_config_is_not_synthetic() -> dict[str, bool]:
    """Compared only: the default Config names real paths, so no case can start it by accident; it is never started."""
    import check_stage5_s5_19_v3 as v3

    with tempfile.TemporaryDirectory() as directory:
        real = prep.Config()
        fields = {name: getattr(real, name) for name in CONFIG_PATHS}
        return {"every_path_outside_a_case": len(rg.outside(directory, fields)) == len(CONFIG_PATHS),
                "run_is_the_v3_one": real.s5_18_run is None and str(v3.S5_18_RUN).startswith("/mnt/data/3d_projects/stage5_runs/"),
                "no_function_replaced": real.contract_fn is None and real.load_checkpoint_fn is None
                and real.config_check_fn is None}


def _launch(env: dict[str, str], *args: str, code: int = 0) -> tuple[int, list[dict[str, Any]], str]:
    """The launcher, run by bash; PYTHON is a stub that records argv and environment, writes to stderr and exits `code`."""
    with tempfile.TemporaryDirectory(prefix="s519_prepare_launcher_") as tmp:
        root = Path(tmp)
        log = root / "stub_calls.jsonl"
        recorder = root / "stub_recorder.py"
        recorder.write_text(f'import json,os,sys\nopen({str(log)!r},"a").write(json.dumps({{"argv":sys.argv[1:],'
                            f'"env":dict(os.environ)}})+"\\n")\nprint("stub stderr {root}", file=sys.stderr)\n',
                            encoding="utf-8")
        stub = _executable(root / "python_stub.sh", f'#!/bin/bash\n"{sys.executable}" -I "{recorder}" "$@"\nexit {code}\n')
        done = subprocess.run(["bash", str(STAGE5 / EXECUTED_SCRIPTS[0]), *args],
                              env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),
                                   "PYTHON": str(stub), **env}, capture_output=True, text=True, timeout=60, check=False)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return done.returncode, calls, done.stdout + done.stderr


@case
def launcher_refuses_before_python_and_passes_only_the_arguments() -> dict[str, bool]:
    guard = rg.Guard(programs=(sys.executable, "bash", "git"))
    p1 = {"CONFIRM_S5_19_PREPARE": "P1", "S5_19_P1_INDEPENDENT_PAST_SHA256": prep.NO_PAST_HASH}
    with guard.active():
        refused = {
            "no_stage": _launch(p1)[:2] == (2, []),
            "other_stage": _launch(p1, "P3")[:2] == (2, []),
            "no_confirmation": _launch({"S5_19_P1_INDEPENDENT_PAST_SHA256": "none"}, "P1")[:2] == (2, []),
            "confirmation_of_the_other_stage": _launch({**p1, "CONFIRM_S5_19_PREPARE": "P2"}, "P1")[:2] == (2, []),
            "p1_without_the_past_hash": _launch({"CONFIRM_S5_19_PREPARE": "P1"}, "P1")[:2] == (2, [])}
        p1_code, p1_calls, p1_text = _launch({**p1, "TEACHER_EXPECTED_JSON": "/secret", "S5_19_EXTRA": "1"}, "P1")
        p2_code, p2_calls, _p2_text = _launch({"CONFIRM_S5_19_PREPARE": "P2", "S5_19_P1_INDEPENDENT_PAST_SHA256": "a" * 64}, "P2")
        _c, spaced, _t = _launch({**p1, "S5_19_P1_INDEPENDENT_PAST_SHA256": "with space"}, "P1")
        exits = {code: _launch(p1, "P1", code=code)[0] for code in (4, 7)}
    env = p1_calls[0]["env"] if p1_calls else {}
    return {**refused,
            "p1_arguments": p1_code == 0 and [c["argv"] for c in p1_calls] == [
                ["checks/real_h5/check_stage5_s5_19_prepare.py", "--stage", "P1", "--independent_past_sha256", "none"]],
            "p2_arguments_without_the_p1_value": p2_code == 0 and [c["argv"] for c in p2_calls] == [
                ["checks/real_h5/check_stage5_s5_19_prepare.py", "--stage", "P2"]],
            "environment_does_not_pass": not ({"TEACHER_EXPECTED_JSON", "S5_19_EXTRA", "CONFIRM_S5_19_PREPARE",
                                               "S5_19_P1_INDEPENDENT_PAST_SHA256", "PYTHON"} & set(env))
            and env.get("CUDA_VISIBLE_DEVICES") == "",
            "value_stays_one_argument": bool(spaced) and spaced[0]["argv"][-1] == "with space",
            "stderr_kept_off_the_terminal": "stub stderr" not in p1_text,
            "child_exit_reaches_the_caller": exits == {4: 4, 7: 7},
            "nothing_refused": not guard.violations}


def main() -> int:
    failed = 0
    for name, function in CASES.items():
        try:
            verdicts = function()
            problems = sorted(key for key, value in verdicts.items() if value is not True)
        except BaseException:  # noqa: BLE001 - a broken case is a failed case
            problems = ["exception"]
            traceback.print_exc()
        failed += bool(problems)
        print(json.dumps({"case": name, "status": "fail" if problems else "pass", "failed": problems}))
    import s5_19_draft_sources

    sources = s5_19_draft_sources.loaded_sources()   # report 185.5 (1): what this result ran on
    executed = {name: hashlib.sha256((STAGE5 / name).read_bytes()).hexdigest() for name in EXECUTED_SCRIPTS}
    if CHILD_SOURCE_CONFLICTS:   # a source that changed between workers: the result is not bound to one source
        failed += 1
        print(json.dumps({"case": "child_sources_are_one_set", "status": "fail", "failed": sorted(set(CHILD_SOURCE_CONFLICTS))}))
    print(json.dumps({"summary": "check_dummy_s5_19_prepare", "cases": len(CASES), "failed": failed,
                      "source_count": len(sources), "source_sha256": sources,
                      "child_source_count": len(CHILD_SOURCES), "child_source_sha256": dict(sorted(CHILD_SOURCES.items())),
                      "executed_script_sha256": executed}, sort_keys=True))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--entry-worker":
        raise SystemExit(entry_worker(sys.argv[2], sys.argv[3:]))
    raise SystemExit(main())
