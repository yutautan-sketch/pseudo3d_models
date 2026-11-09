#!/usr/bin/env python3
"""S5-19 S19-8: synthetic checks of stage5_s5_19_s19_8_check.py (report 232.3-4). Standard library only.

Everything lives in a temporary directory: a synthetic Stage5/ tree (the 98 candidate names with synthetic content),
the candidate list, synthetic pins, synthetic shared records of P1, P2 and V3, and a synthetic formal-V2 results line
(its source names only). No real data, no saved run, no Stage5 code, no GPU; nothing outside the temporary directory
is written. Each case alters one thing of a base that passes and expects the checker to refuse it.

    python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_check_test.py; echo "exit=$?"
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = HERE / "stage5_s5_19_s19_8_check.py"
LIST_NAME = "stage5_s5_19_v0_source_candidate.sha256"
PINS = "checks/real_h5/s5_19_real_pins.json"
V1_RUN, V1_SHA = "20261108T153247Z", "016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d"
V2_RUN, V2_SHA = "20261109T015726Z", "295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619"
INIT_SHA = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
PRESETS = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
V3_EXTRA = ("checks/real_h5/check_stage5_s5_19_v3.py", "checks/real_h5/check_stage5_s5_19_v3.sh",
            "checks/real_h5/s5_19_real_common.py", PINS, "checks/real_h5/check_stage5_s5_19_video_scale.py",
            "checks/dummy/check_dummy_s5_19_v3_selftest.py", "checks/dummy/s5_19_real_read_guard.py")
PREPARE_SCRIPTS = {"prepare_py": "checks/real_h5/check_stage5_s5_19_prepare.py",
                   "prepare_sh": "checks/real_h5/check_stage5_s5_19_prepare.sh",
                   "real_common_py": "checks/real_h5/s5_19_real_common.py"}
HEAD = "a" * 40
E4_SCRIPTS = ("checks/real_h5/check_stage5_s5_19_inputs.py", "checks/real_h5/check_stage5_s5_19_inputs.sh",
              "checks/real_h5/s5_19_real_common.py", "stage5/s519/input_check.py")
E4_RULES = hashlib.sha256(b"synthetic rules").hexdigest()
E4_RECORD = HERE / "stage5_s5_19_s19_8_e4_record.py"
H = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class World:
    def __init__(self, root: Path) -> None:
        self.root, self.stage5 = root, root / "Stage5"
        self.docs = root / "docs" / "stage5" / "s5-19"
        self.docs.mkdir(parents=True)
        real_names = [line.split("  ", 1)[1] for line in (HERE / LIST_NAME).read_text().splitlines() if line.strip()]
        self.names = real_names                                   # the names only; the content is synthetic
        for name in self.names:
            self.write(name, f"synthetic {name}\n")
        self.write(PINS, json.dumps({"schema": "s5_19_real_pins_v1", "status": "unapproved"}) + "\n")
        self.list_lines()
        self.unfilled = sha(self.stage5 / PINS)
        for path in PREPARE_SCRIPTS.values():
            if not (self.stage5 / path).exists():
                self.write(path, f"synthetic {path}\n")
        # a synthetic formal V2 results line: only its source names are used
        self.v2_names = [n for n in self.names if n.startswith(("stage5/", "checks/dummy/check_dummy_s5_19_v2"))][:82]
        v2dir = root / ".tmp" / "s5_19_verify" / "v2_runs" / V2_RUN
        v2dir.mkdir(parents=True)
        (v2dir / "results.jsonl").write_text(json.dumps({"source_sha256": dict.fromkeys(self.v2_names, "0" * 64)}) + "\n")
        self.prepare_root = root / ".tmp" / "s5_19_verify" / "prepare"
        self.v3_root = root / ".tmp" / "s5_19_verify" / "v3_runs"
        self.e4_root = root / ".tmp" / "s5_19_verify" / "input_check"

    def write(self, name: str, text: str) -> None:
        path = self.stage5 / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.chmod(0o644)
        path.write_text(text)

    def list_lines(self) -> None:
        (self.docs / LIST_NAME).write_text("".join(f"{sha(self.stage5 / n)}  {n}\n" for n in self.names))

    def fill_pins(self, **change) -> str:
        pins = {"schema": "s5_19_real_pins_v1", "status": "approved", "approval_report_section": "233",
                "v1": {"run_id": V1_RUN, "summary_sha256": V1_SHA}, "v2": {"run_id": V2_RUN, "summary_sha256": V2_SHA},
                "teacher_expected": {"sha256": H("teacher"), "independent_past_hash": "none_recorded"},
                "s5_18_checkpoint": {"sha256": H("checkpoint"), "epoch": 20, "file_name": "checkpoint_epoch_0020.pt",
                                     "provenance_sha256": H("provenance")}}
        for key, value in change.items():
            section, _, field = key.partition("__")
            if field:
                pins[section][field] = value
            else:
                pins[section] = value
        self.write(PINS, json.dumps(pins, indent=1) + "\n")
        return sha(self.stage5 / PINS)

    def run(self, *args: str) -> dict:
        done = subprocess.run([sys.executable, "-I", str(CHECK), *args], cwd=self.stage5, capture_output=True, text=True,
                              check=False)
        try:
            out = json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            out = {"ok": None, "problems": [f"no output: {done.stderr[-300:]}"]}
        out["_rc"] = done.returncode
        return out


# ---- synthetic shared records -------------------------------------------------------------------------------


def prepare_summary(world: World, stage: str, run_id: str) -> dict:
    checks = {"P1": ("path_matches_s5_18_launcher", "train_stage5_takes_the_variable", "teacher_rules_pinned",
                     "is_regular_file"),
              "P2": ("contract_resolved", "provenance_loaded", "entry_unique_for_epoch", "file_name_matched",
                     "checkpoint_sha256_matched", "run_contract_matched", "not_an_s5_19_checkpoint",
                     "checkpoint_epoch_matched", "config_matched")}[stage]
    result = {"read_finished": True, "checks": dict.fromkeys(checks, True), "pins_sha256": sha(world.stage5 / PINS),
              "pins_unchanged": True}
    if stage == "P1":
        result.update(teacher_expected_sha256=H("teacher"), independent_past_hash="none_recorded")
    else:
        result.update(provenance_sha256=H("provenance"), checkpoint_sha256=H("checkpoint"), epoch=20)
    return {"schema": "s5_19_prepare_summary_v1", "run_id": run_id, "stage": stage, "status": "pass",
            "failure_code": None, "walltime_limit_minutes": 10, "seconds": 3.2, "git_head": HEAD, "git_dirty": False,
            "script_sha256": {k: sha(world.stage5 / p) for k, p in PREPARE_SCRIPTS.items()}, "result": result}


def write_prepare(world: World, stage: str, summary: dict, *, run_id: str = "20261110T010101Z", extra: dict | None = None,
                  line: str | None = None) -> list[str]:
    before = world.root / f"before_{stage}.txt"
    before.write_text("".join(f"{p.name}\n" for p in sorted(world.prepare_root.iterdir())) if world.prepare_root.is_dir()
                      else "")
    run = world.prepare_root / run_id
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    for name, text in (extra or {}).items():
        (run / name).write_text(text)
    log = world.root / f"{stage}.log"
    log.write_text((line if line is not None else f"[{stage}] passed") + "\n")
    return ["prepare", "--stage", stage, "--log", str(log), "--root", str(world.prepare_root), "--before", str(before),
            "--past", "none", "--head", HEAD]


def v3_records(world: World, approved: str) -> dict:
    srcs = {n: sha(world.stage5 / n) for n in [*world.v2_names, *V3_EXTRA]}
    srcs[PINS] = approved
    runtime = {"python": "3.11.15", "torch": "2.7.1+cu128", "cuda": "12.8", "device": "cuda",
               "gpu_name": "NVIDIA GeForce RTX 5090"}
    route = {"status": "pass", "prob_max_abs": 0.0, "label_differences": 0, "near_threshold_only": None}
    rows = [{"id": "V-KEY-2:real_initial_artifact", "verification_id": "V-KEY-2", "status": "pass", "reasons": [],
             "values": {"artifact_sha256": INIT_SHA, "key_count": 120, "state_sha256": H("state"),
                        "metadata_keys_unlisted": 0,
                        "presets": {p: {"strict_load": True, "pointnext_state_matches": True} for p in PRESETS}},
             "source_sha256": srcs, "fixture_sha256": approved, "runtime": {**runtime, "gpu_name": None}}]
    for role in ("m_min", "m_median", "m_max"):
        rows.append({"id": f"V-INF-2:{role}", "verification_id": "V-INF-2", "status": "pass", "reasons": [],
                     "values": {"windows_match": True, "point_indices_match": True, "votes_match": True,
                                "predict_h5": route, "predict_frame_windows": route, "seconds": 9.0,
                                "checkpoint_sha256": H("checkpoint")},
                     "source_sha256": srcs, "fixture_sha256": approved, "runtime": runtime})
    part = lambda names, run_id: {"status": "pass", "checks": dict.fromkeys(names, True), "run_id": run_id}  # noqa: E731
    gate = {"schema": "s5_19_v3_gate_v1", "selftest_passed": True, "sources_present": True,
            "v1": part(("summary_schema", "sources_unchanged_now"), V1_RUN),
            "v2": part(("summary_schema", "g_evidence_ok"), V2_RUN),
            "pins": {"status": "pass", "checks": {"pins_valid": True, "v1_run_accepted": True}, "pins_sha256": approved},
            "gpu_preflight_recorded": True, "passed": True}
    inv = [{"label": "V-KEY-2", "expected_ids": ["V-KEY-2:real_initial_artifact"], "line_start": 0, "line_end": 1,
            "exit_code": 0},
           {"label": "V-INF-2", "expected_ids": ["V-INF-2:m_min", "V-INF-2:m_median", "V-INF-2:m_max"], "line_start": 1,
            "line_end": 4, "exit_code": 0}]
    selection = {"schema": "s5_19_v3_selection_v1", "status": "pass", "failure_code": None, "sum_m": 87,
                 "selection_record_sha256": H("selection"), "m_min": 2, "m_median": 5, "m_max": 9}
    summary = {"stage": "V3", "expected_cases": 4, "received_cases": 4, "collection_complete": True,
               "all_required_pass": True, "status_counts": {"pass": 4}, "not_passed": {}}
    return {"gate": gate, "rows": rows, "inv": inv, "selection": selection, "summary": summary}


def write_v3(world: World, rec: dict, approved: str, *, run_id: str = "20261110T020202Z", extra: dict | None = None,
             log: str = "[v3] gate passed\n[v3] E1 start\n[v3] collected\n") -> list[str]:
    before = world.root / "before_v3.txt"
    before.write_text("".join(f"{p.name}\n" for p in sorted(world.v3_root.iterdir())) if world.v3_root.is_dir() else "")
    run = world.v3_root / run_id
    run.mkdir(parents=True)
    for row in rec["rows"]:
        row["run_id"] = run_id
    (run / "gate.json").write_text(json.dumps(rec["gate"]) + "\n")
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rec["rows"]))
    (run / "invocations.jsonl").write_text("".join(json.dumps(i) + "\n" for i in rec["inv"]))
    if rec["selection"] is not None:
        (run / "selection.json").write_text(json.dumps(rec["selection"]) + "\n")
    (run / "summary.json").write_text(json.dumps({**rec["summary"], "run_id": run_id}) + "\n")
    for name, text in (extra or {}).items():
        (run / name).write_text(text)
    log_path = world.root / "v3.log"
    log_path.write_text(log)
    return ["v3", "--log", str(log_path), "--root", str(world.v3_root), "--before", str(before), "--approved", approved,
            "--pins", str(world.stage5 / PINS)]


def e4_world(world: World) -> str:
    """The fixed values the e4 check reads from the code (a synthetic input_check.py) and the approved pins."""
    world.write("stage5/s519/input_check.py",
                f"CHECK_SCRIPTS = {E4_SCRIPTS!r}\nTEACHER_RULES_SHA256 = {E4_RULES!r}\nOTHER = 1\n")
    world.list_lines()
    return world.fill_pins()


def e4_summary(world: World, approved: str, run_id: str) -> dict:
    scripts = {n: sha(world.stage5 / n) for n in E4_SCRIPTS}
    result = {"file_count": 162, "contents_unchanged": True, "pins_matched": True,
              "phase_seconds": {"hash_before": 6.5, "rules": 40.1, "hash_after": 6.4},
              "teacher_rules_sha256": E4_RULES, "train_stage5_sh_sha256": sha(world.stage5 / "train_stage5.sh"),
              "check_scripts_sha256": H(json.dumps(scripts, sort_keys=True)), "teacher_expected_sha256": H("teacher"),
              "pins_sha256": approved, **{k: H(k) for k in ("input_list_sha256", "train_identity_sha256",
                                                              "validation_identity_sha256", "identity_set_sha256",
                                                              "input_content_fingerprint", "record_sha256")}}
    return {"schema": "s5_19_input_check_summary_v1", "run_id": run_id, "status": "pass", "failure_code": None,
            "walltime_limit_minutes": 120, "seconds": 60.2, "git_head": HEAD, "git_dirty": False,
            "final_record_temporary_left": False, "result": result}


def write_e4(world: World, summary: dict, approved: str, *, run_id: str = "20261110T030303Z",
             extra: dict | None = None, line: str = "[input_check] passed") -> list[str]:
    before = world.root / "before_e4.txt"
    before.write_text("".join(f"{p.name}\n" for p in sorted(world.e4_root.iterdir())) if world.e4_root.is_dir() else "")
    run = world.e4_root / run_id
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    for name, text in (extra or {}).items():
        (run / name).write_text(text)
    log = world.root / "e4.log"
    log.write_text(line + "\n")
    return ["e4", "--log", str(log), "--root", str(world.e4_root), "--before", str(before), "--approved", approved,
            "--pins", str(world.stage5 / PINS), "--walltime", "120", "--head", HEAD]


# ---- cases --------------------------------------------------------------------------------------------------------


def main() -> int:
    results: list[tuple[str, bool, list]] = []

    def case(name: str, out: dict, want_ok: bool, must: str | None = None) -> None:
        good = out.get("ok") is want_ok and out["_rc"] == (0 if want_ok else 1)
        if must is not None:
            good = good and any(must in p for p in out.get("problems", []))
        results.append((name, good, out.get("problems", [])))

    def fresh(fn) -> None:
        root = Path(tempfile.mkdtemp(prefix="s19_8_check_test_"))
        try:
            fn(World(root))
        finally:
            for path in root.rglob("*"):
                if not path.is_symlink():
                    path.chmod(0o755 if path.is_dir() else 0o644)
            shutil.rmtree(root)

    # stage5_diff
    def diff(w: World) -> None:
        rec = w.root / "diff.txt"
        for name, text, mode, ok, must in (
                ("prepare:empty", "", "prepare", True, None),
                ("prepare:a_changed_file", "stage5/s519/model.py\n", "prepare", False, "stage5_differs"),
                ("v3:only_the_pins", f"{PINS}\n", "v3", True, None),
                ("v3:pins_and_another", f"{PINS}\nstage5/s519/model.py\n", "v3", False, "stage5_differs"),
                ("v3:another_instead_of_pins", "stage5/s519/model.py\n", "v3", False, "stage5_differs"),
                ("v3:nothing", "", "v3", False, "stage5_differs"),
                ("e4:only_the_pins", f"{PINS}\n", "e4", True, None),
                ("e4:pins_and_another", f"{PINS}\nstage5/s519/model.py\n", "e4", False, "stage5_differs"),
                ("e4:nothing", "", "e4", False, "stage5_differs"),
                ("e4:the_path_from_the_repository_root", f"Stage5/{PINS}\n", "e4", False, "stage5_differs")):
            rec.write_text(text)
            case(f"stage5_diff:{name}", w.run("stage5_diff", "--record", str(rec), "--mode", mode), ok, must)
    fresh(diff)

    # candidates_pins and pins
    def cand(w: World) -> None:
        approved = w.fill_pins()
        case("candidates_pins:base", w.run("candidates_pins", "--approved", approved), True)
        case("candidates_pins:another_digest", w.run("candidates_pins", "--approved", H("other")), False,
             "pins_not_the_approved_digest")
        case("pins:base", w.run("pins", "--file", str(w.stage5 / PINS), "--approved", approved), True)
        case("pins:another_digest", w.run("pins", "--file", str(w.stage5 / PINS), "--approved", H("other")), False,
             "pins_not_the_approved_digest")
        w.write("stage5/s519/model.py", "changed\n")
        case("candidates_pins:a_file_other_than_the_pins_changed", w.run("candidates_pins", "--approved", approved), False,
             "hash_differs:stage5/s519/model.py")
    fresh(cand)

    def unfilled(w: World) -> None:
        case("candidates_pins:approved_is_the_unfilled_pins", w.run("candidates_pins", "--approved", w.unfilled), False,
             "approved_digest_is_the_unfilled_pins")
    fresh(unfilled)

    def pins_bad(w: World) -> None:
        for name, change, must in (("not_approved", {"status": "unapproved"}, "pins_not_approved"),
                                   ("v2_not_the_formal_run", {"v2__run_id": "20261105T141026Z"}, "pins_v2_not_the_formal_run"),
                                   ("value_not_filled", {"s5_18_checkpoint__provenance_sha256": None}, "pins_not_filled"),
                                   ("no_approval_section", {"approval_report_section": ""}, "pins_approval_section_empty"),
                                   ("epoch_not_20", {"s5_18_checkpoint__epoch": 19}, "pins_s5_18_not_epoch_20"),
                                   ("past_hash_is_the_p1_argument", {"teacher_expected__independent_past_hash": "none"},
                                    "pins_past_hash_malformed"),
                                   ("past_hash_is_a_digest", {"teacher_expected__independent_past_hash": H("past")},
                                    "pins_past_hash_malformed")):
            approved = w.fill_pins(**change)
            case(f"pins:{name}", w.run("pins", "--file", str(w.stage5 / PINS), "--approved", approved), False, must)
    fresh(pins_bad)

    # prepare_sources: the recorded log is the accepted one, by its hash (a synthetic log is refused)
    def drafts(w: World) -> None:
        log = w.root / "drafts.log"
        log.write_text(json.dumps({"summary": "check_dummy_s5_19_prepare", "failed": 0, "source_sha256": {},
                                   "executed_script_sha256": {}}) + "\n")
        case("prepare_sources:not_the_accepted_log", w.run("prepare_sources", "--log", str(log)), False,
             "drafts_log_hash_differs")
    fresh(drafts)

    # prepare
    def prep(w: World) -> None:
        case("prepare:P1_base", w.run(*write_prepare(w, "P1", prepare_summary(w, "P1", "20261110T010101Z"))), True)
        case("prepare:P2_base", w.run(*write_prepare(w, "P2", prepare_summary(w, "P2", "20261110T010202Z"),
                                                     run_id="20261110T010202Z")), True)
    fresh(prep)

    def prep_bad(name: str, stage: str, alter, must: str, **kw) -> None:
        def body(w: World) -> None:
            s = prepare_summary(w, stage, kw.get("run_id", "20261110T010101Z"))
            alter(s)
            args = write_prepare(w, stage, s, **kw)
            if name == "past_given_but_none_recorded":
                args[args.index("--past") + 1] = H("past")
            case(f"prepare:{name}", w.run(*args), False, must)
        fresh(body)

    def set_(path: str, value):
        def alter(s: dict) -> None:
            target = s
            keys = path.split(".")
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
        return alter

    prep_bad("stopped", "P1", set_("status", "stopped"), "status:stopped")
    prep_bad("failure_code", "P1", set_("failure_code", "teacher_expected_mismatch"), "status:pass")
    prep_bad("a_check_false", "P2", set_("result.checks.config_matched", False), "checks_not_all_true")
    prep_bad("path_like_value", "P1", set_("result.independent_past_hash", "/mnt/data/x"), "path_like_string")
    prep_bad("past_given_but_none_recorded", "P1", lambda s: None, "independent_past_hash")
    prep_bad("dirty", "P1", set_("git_dirty", True), "git_state")
    prep_bad("another_head", "P1", set_("git_head", "b" * 40), "git_state")
    prep_bad("pins_changed", "P1", set_("result.pins_unchanged", False), "pins_differ")
    prep_bad("script_hash", "P2", set_("script_sha256.prepare_py", H("x")), "scripts_differ_from_now")
    prep_bad("an_extra_field", "P1", set_("result.bound_to", 1), "result_keys")
    prep_bad("failure_file", "P1", lambda s: None, "files:", extra={"failure.json": "{}\n"})
    prep_bad("launcher_did_not_say_passed", "P1", lambda s: None, "launcher_lines_not_passed",
             line="[P1] stopped teacher_expected_mismatch")

    def two_new(w: World) -> None:
        (w.prepare_root / "20261110T000000Z").mkdir(parents=True)
        args = write_prepare(w, "P1", prepare_summary(w, "P1", "20261110T010101Z"))
        before = Path(args[args.index("--before") + 1])
        before.write_text("")                       # the earlier directory now looks new as well
        case("prepare:two_new_directories", w.run(*args), False, "new_run_directories_2_not_1")
    fresh(two_new)

    # v3
    def v3_case(name: str, alter=None, must: str | None = None, ok: bool = False, **kw) -> None:
        def body(w: World) -> None:
            approved = w.fill_pins()
            rec = v3_records(w, approved)
            if alter is not None:
                alter(rec, w, approved)
            case(f"v3:{name}", w.run(*write_v3(w, rec, approved, **kw)), ok, must)
        fresh(body)

    v3_case("base", ok=True)

    def gate_pins_fail(rec, w, a):
        rec["gate"]["pins"]["status"] = "fail"
    v3_case("gate_pins_failed", gate_pins_fail, "gate_pins_not_passed")

    def gate_digest(rec, w, a):
        rec["gate"]["pins"]["pins_sha256"] = H("other")
    v3_case("gate_another_pins_digest", gate_digest, "gate_pins_not_the_approved_digest")

    def gate_v2_run(rec, w, a):
        rec["gate"]["v2"]["run_id"] = "20261105T141026Z"
    v3_case("gate_another_v2_run", gate_v2_run, "gate_v2_run_id")

    def src_other(rec, w, a):
        for r in rec["rows"]:
            r["source_sha256"] = {**r["source_sha256"], "checks/real_h5/check_stage5_s5_19_v3.py": H("other")}
    v3_case("a_source_other_than_the_pins_differs", src_other, "source_hash_differs:checks/real_h5/check_stage5_s5_19_v3.py")

    def src_pins(rec, w, a):
        for r in rec["rows"]:
            r["source_sha256"] = {**r["source_sha256"], PINS: H("other")}
    v3_case("source_pins_not_the_approved_digest", src_pins, "source_pins_not_the_approved_digest")

    def src_missing(rec, w, a):
        for r in rec["rows"]:
            r["source_sha256"] = {k: v for k, v in r["source_sha256"].items() if k != "checks/real_h5/s5_19_real_common.py"}
    v3_case("a_source_missing", src_missing, "source_names_")

    def order(rec, w, a):
        rec["rows"][1], rec["rows"][2] = rec["rows"][2], rec["rows"][1]
    v3_case("cases_swapped", order, "cases_or_order")

    def needs_review(rec, w, a):
        rec["rows"][3]["status"] = "needs_review"
        rec["summary"]["all_required_pass"] = False
    v3_case("a_case_needs_review", needs_review, "a_case_not_pass")

    def sel_path(rec, w, a):
        rec["selection"]["failure_code"] = "/mnt/data/3d_projects/pseudo3d_dataset/x.h5"
    v3_case("path_like_in_selection", sel_path, "selection:path_like_string")

    def row_path(rec, w, a):
        rec["rows"][0]["reasons"] = ["stage5_private_work/s5_19_v3/x"]
    v3_case("path_like_in_a_result", row_path, "results0:path_like_string")

    def sum_m(rec, w, a):
        rec["selection"].update(sum_m=86, status="needs_review")
    v3_case("selection_sum_m_86", sum_m, "selection")

    def no_sel(rec, w, a):
        rec["selection"] = None
    v3_case("selection_missing", no_sel, "file_missing:selection.json")

    v3_case("an_extra_file", None, "file_not_allowed:failure.json", extra={"failure.json": "{}\n"})

    def gpu(rec, w, a):
        rec["rows"][2]["runtime"] = {**rec["rows"][2]["runtime"], "gpu_name": "NVIDIA RTX A6000"}
    v3_case("another_gpu", gpu, "V-INF-2:m_median:runtime")

    def ckpt(rec, w, a):
        rec["rows"][1]["values"]["checkpoint_sha256"] = H("other")
    v3_case("checkpoint_not_the_pinned_one", ckpt, "V-INF-2:m_min:checkpoint_not_the_pinned_one")

    def key_preset(rec, w, a):
        rec["rows"][0]["values"]["presets"]["C2-4"]["strict_load"] = False
    v3_case("a_preset_not_strict", key_preset, "v_key_2_values")

    def inv(rec, w, a):
        rec["inv"][1]["line_start"] = 2
    v3_case("invocation_range", inv, "invocations")

    v3_case("launcher_did_not_say_collected", None, "launcher_line_missing:[v3] collected",
            log="[v3] gate passed\n[v3] collection incomplete\n")

    # v3_accepted: only the formal V3 summary (its fixed hash) passes; a synthetic one is refused
    def v3_acc(w: World) -> None:
        d = w.v3_root / "20261109T173211Z"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"run_id": "20261109T173211Z", "stage": "V3",
                                                    "all_required_pass": True}) + "\n")
        case("v3_accepted:not_the_formal_summary", w.run("v3_accepted", "--summary", str(d / "summary.json")), False,
             "v3_summary_hash_differs")
    fresh(v3_acc)

    # e4
    def e4_case(name: str, alter=None, must: str | None = None, ok: bool = False, args=None, **kw) -> None:
        def body(w: World) -> None:
            approved = e4_world(w)
            summary = e4_summary(w, approved, kw.get("run_id", "20261110T030303Z"))
            if alter is not None:
                alter(summary, w)
            argv = write_e4(w, summary, approved, **kw)
            if args is not None:
                args(argv, w)
            case(f"e4:{name}", w.run(*argv), ok, must)
        fresh(body)

    def at(path: str, value):
        def alter(s: dict, w: World) -> None:
            target = s
            keys = path.split(".")
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
        return alter

    e4_case("base", ok=True)
    e4_case("stopped", at("status", "stopped"), "status:stopped")
    e4_case("a_failure_code", at("failure_code", "walltime_exceeded"), "status:pass:walltime_exceeded")
    e4_case("failure_file", None, "files:", extra={"failure.json": "{}\n"})
    e4_case("over_100_KiB", None, "shared_output_over_100_KiB", extra={"pad": "x" * (101 * 1024)})
    e4_case("another_walltime", at("walltime_limit_minutes", 60), "walltime_limit")
    e4_case("seconds_over_the_walltime", at("seconds", 120 * 60 + 1), "seconds")
    e4_case("dirty", at("git_dirty", True), "git_state")
    e4_case("another_head", at("git_head", "b" * 40), "git_state")
    e4_case("temporary_record_left", at("final_record_temporary_left", True), "final_record_temporary_left")
    e4_case("161_files", at("result.file_count", 161), "file_count")
    # E4-O1 (report 267.3): the two counts are integers, as rc.integer of the E4 schema; an equal float, a bool or a
    # string is refused
    e4_case("walltime_120_float", at("walltime_limit_minutes", 120.0), "walltime_limit")
    e4_case("walltime_bool", at("walltime_limit_minutes", True), "walltime_limit")
    e4_case("walltime_string", at("walltime_limit_minutes", "120"), "walltime_limit")
    e4_case("file_count_162_float", at("result.file_count", 162.0), "file_count")
    e4_case("file_count_bool", at("result.file_count", True), "file_count")
    e4_case("file_count_string", at("result.file_count", "162"), "file_count")
    e4_case("seconds_integer_allowed", at("seconds", 60), ok=True)
    e4_case("contents_changed", at("result.contents_unchanged", False), "contents_or_pins_not_true")
    e4_case("a_phase_missing", at("result.phase_seconds", {"hash_before": 1.0, "rules": 2.0}), "phase_seconds")
    e4_case("rules_not_the_fixed_hash", at("result.teacher_rules_sha256", H("other rules")),
            "not_the_fixed_value:teacher_rules_sha256")
    e4_case("train_stage5_sh_not_the_fixed_hash", at("result.train_stage5_sh_sha256", H("other")),
            "not_the_fixed_value:train_stage5_sh_sha256")
    e4_case("scripts_hash_well_formed_but_not_derived", at("result.check_scripts_sha256", H("scripts")),
            "not_the_fixed_value:check_scripts_sha256")
    e4_case("expectation_not_the_pins_value", at("result.teacher_expected_sha256", H("other teacher")),
            "not_the_fixed_value:teacher_expected_sha256")
    e4_case("pins_not_the_approved", at("result.pins_sha256", H("other pins")), "not_the_fixed_value:pins_sha256")
    e4_case("observed_hash_malformed", at("result.input_content_fingerprint", "abc"), "malformed:input_content_fingerprint")
    e4_case("an_extra_result_field", at("result.paths", 1), "result_keys")
    e4_case("an_extra_summary_field", at("hostname", "x"), "summary_keys")
    e4_case("path_like_value", at("result.record_sha256", "/mnt/data/3d_projects/stage5_private_work/x"),
            "e4:path_like_string")
    e4_case("launcher_did_not_say_passed", None, "launcher_lines_not_passed", line="[input_check] stopped pins_invalid")

    def other_digest(argv, w):
        argv[argv.index("--approved") + 1] = H("other")
    e4_case("approved_is_not_the_pins_file", None, "pins_not_the_approved_digest", args=other_digest)

    def script_changed(s, w):
        w.write("checks/real_h5/s5_19_real_common.py", "changed after the list\n")
        s["result"]["check_scripts_sha256"] = H(json.dumps({n: sha(w.stage5 / n) for n in E4_SCRIPTS}, sort_keys=True))
    e4_case("a_fixed_script_not_the_listed_one", script_changed,
            "fixed_script_not_the_listed_one:checks/real_h5/s5_19_real_common.py")

    def two_new_e4(w: World) -> None:
        approved = e4_world(w)
        (w.e4_root / "20261110T000000Z").mkdir(parents=True)
        argv = write_e4(w, e4_summary(w, approved, "20261110T030303Z"), approved)
        Path(argv[argv.index("--before") + 1]).write_text("")
        case("e4:two_new_directories", w.run(*argv), False, "new_run_directories_2_not_1")
    fresh(two_new_e4)

    # e4_record: the digest of the private record of a passed run (synthetic roots in the temporary directory)
    spec = importlib.util.spec_from_file_location("e4_record", E4_RECORD)
    er = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(er)

    def record_case(name: str, change=None, want: str | None = None) -> None:
        root = Path(tempfile.mkdtemp(prefix="s19_8_e4_record_"))
        try:
            run = "20261110T030303Z"
            shared, private = root / "shared", root / "private"
            (shared / run).mkdir(parents=True)
            (private / run / "e4").mkdir(parents=True)
            data = b'{"status": "pass"}\n'
            (private / run / "e4" / "input_check_record_DO_NOT_SHARE.json").write_bytes(data)
            summary = {"run_id": run, "status": "pass", "failure_code": None, "final_record_temporary_left": False,
                       "result": {"record_sha256": hashlib.sha256(data).hexdigest()}}
            if change is not None:
                change(summary, shared / run, private / run / "e4")
            (shared / run / "summary.json").write_text(json.dumps(summary))
            try:
                got = er.record_digest(run if name != "run_id_malformed" else "../x", private_root=private,
                                       shared_root=shared)
                good = want is None and got == hashlib.sha256(data).hexdigest()
                problems = [] if good else [f"returned {got}"]
            except er.Stop as stop:
                good, problems = want == stop.code, [stop.code]
            results.append((f"e4_record:{name}", good, problems))
        finally:
            shutil.rmtree(root)

    record_case("base")
    record_case("failure_file", lambda s, sh, pr: (sh / "failure.json").write_text("{}"), "run_stopped")
    record_case("stopped", lambda s, sh, pr: s.update(status="stopped"), "run_not_passed")
    record_case("temporary_record_left", lambda s, sh, pr: s.update(final_record_temporary_left=True), "record_not_usable")
    record_case("record_missing", lambda s, sh, pr: (pr / "input_check_record_DO_NOT_SHARE.json").unlink(), "record_missing")
    record_case("record_differs", lambda s, sh, pr: s["result"].update(record_sha256=H("other")),
                "record_differs_from_summary")
    record_case("run_id_malformed", None, "run_id_malformed")

    # its output: one JSON line, no path, for a run whose shared directory is absent (stops before the private area)
    tmp = Path(tempfile.mkdtemp(prefix="s19_8_e4_record_main_"))
    try:
        (tmp / "Stage5").mkdir()
        for label, argv, code in (("absent_run", ["--run", "20991231T235959Z"], "shared_run_missing"),
                                  ("path_as_run", ["--run", "../../etc"], "run_id_malformed"),
                                  ("no_run", [], "run_id_malformed")):
            done = subprocess.run([sys.executable, "-I", str(E4_RECORD), *argv], cwd=tmp / "Stage5", capture_output=True,
                                  text=True, check=False)
            lines = done.stdout.splitlines()
            good = (done.returncode == 4 and len(lines) == 1 and not done.stderr and "/" not in done.stdout
                    and json.loads(lines[0]).get("failure_code") == code)
            results.append((f"e4_record:main_{label}", good, [done.stdout[-200:], done.stderr[-200:]]))
    finally:
        shutil.rmtree(tmp)

    failed = [r for r in results if not r[1]]
    for name, good, problems in results:
        print(json.dumps({"case": name, "pass": good, **({} if good else {"problems": problems})}, sort_keys=True))
    print(json.dumps({"summary": "s19_8_check_test", "cases": len(results), "failed": len(failed)}))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
