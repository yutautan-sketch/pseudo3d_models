#!/usr/bin/env python3
"""S5-19 S19-8 (V3, limited real data): checks around the preparation reads and the one V3 run (report 231/232).

Standard library only. Run from Stage5/ by stage5_s5_19_s19_8_run.sh; it never imports Stage5 code, never touches
the GPU, never changes a file and never opens the private area (stage5_private_work) or any real data: it reads the
repository, the candidate list, saved logs and the SHARED records the launchers wrote. Each subcommand prints one
JSON line and exits 0 (ok) or 1 (not ok). "ok" is a mechanical check (schema, sources, this run, required status);
the acceptance is the management chat's.

  candidates --output F             as S19-6: the 98 listed paths, each ": OK" (preparation reads, pins not filled)
  env --record F --baseline LOG     as S19-6: the environment section equals the J-1 record
  gpu --record F                    as S19-7: the expected device, no compute process
  v1 --summary F                    as S19-7: the formal V1 run, unchanged
  v2 --summary F                    the formal V2 run (S19-7, report 230), unchanged
  stage5_diff --record F --mode M   `git diff --name-only FIXED HEAD -- .`: empty (M=prepare), or exactly the pins
                                    file (M=v3; report 232.2 J8-3)
  prepare_sources --log LOG         the 33 parent sources and the launcher of the accepted P1/P2 check (report 197/198)
                                    have the hashes recorded then
  candidates_pins --approved D      the 97 other listed paths keep their listed hashes; the pins file is the approved
                                    digest D, which is not the listed (unfilled) one. Exactly one exception, by path
  pins --file F --approved D        the filled pins: digest D, the fixed schema, approved, the formal V1 / V2 runs,
                                    the S5-18 epoch 20 file; every value filled
  prepare --stage S --log F --root D --before F --past P --head H
                                    the P1 / P2 run of this session: one new shared directory, summary.json only,
                                    the fixed fields, passed, every check true, the scripts and pins as now
  v3 --log F --root D --before F --approved D --pins F
                                    the V3 run of this session: one new shared directory, the gate passed in every
                                    part, 4 cases collected and passed, sources (pins = D), runtime, the selection
Every shared record is also searched for a path-like string (report 232.3-4: private content stays private).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s6 = _load("s19_6_check", "stage5_s5_19_s19_6_check.py")
s7 = _load("s19_7_check", "stage5_s5_19_s19_7_check.py")

PINS = "checks/real_h5/s5_19_real_pins.json"
V2_RUN_ID = "20261109T015726Z"
V2_SUMMARY_SHA256 = "295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619"
V2_SOURCES = 82
DRAFTS_LOG_SHA256 = "b3a5dfaf26faa3a69f223119c261e3e141b0f8a9c6d21d6acaa011573748ace1"  # .tmp/log_261107_s196_drafts.log
PREPARE_SOURCES = 34  # 33 parent sources and the launcher (report 198.2)
INIT_SHA256 = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"  # Policy 7.2.4
S5_18_EPOCH, S5_18_FILE_NAME = 20, "checkpoint_epoch_0020.pt"
EXPECTED_SUM_M = 87
PRESETS = s7.CONDITIONS
V3_EXTRA_SOURCES = ("checks/real_h5/check_stage5_s5_19_v3.py", "checks/real_h5/check_stage5_s5_19_v3.sh",
                    "checks/real_h5/s5_19_real_common.py", PINS, "checks/real_h5/check_stage5_s5_19_video_scale.py",
                    "checks/dummy/check_dummy_s5_19_v3_selftest.py", "checks/dummy/s5_19_real_read_guard.py")
V3_CASE_ORDER = ("V-KEY-2:real_initial_artifact", "V-INF-2:m_min", "V-INF-2:m_median", "V-INF-2:m_max")
V3_INVOCATIONS = (("V-KEY-2", 0, 1), ("V-INF-2", 1, 4))
V3_FILES_REQUIRED = ("gate.json", "results.jsonl", "invocations.jsonl", "summary.json")
V3_FILES_ALLOWED = (*V3_FILES_REQUIRED, "selection.json")
PREPARE_SCRIPTS = {"prepare_py": "checks/real_h5/check_stage5_s5_19_prepare.py",
                   "prepare_sh": "checks/real_h5/check_stage5_s5_19_prepare.sh",
                   "real_common_py": "checks/real_h5/s5_19_real_common.py"}
PREPARE_CHECKS = {"P1": ("path_matches_s5_18_launcher", "train_stage5_takes_the_variable", "teacher_rules_pinned",
                         "is_regular_file"),
                  "P2": ("contract_resolved", "provenance_loaded", "entry_unique_for_epoch", "file_name_matched",
                         "checkpoint_sha256_matched", "run_contract_matched", "not_an_s5_19_checkpoint",
                         "checkpoint_epoch_matched", "config_matched")}
PREPARE_RESULT_KEYS = {"P1": {"read_finished", "checks", "teacher_expected_sha256", "independent_past_hash",
                              "pins_sha256", "pins_unchanged"},
                       "P2": {"read_finished", "checks", "provenance_sha256", "checkpoint_sha256", "epoch",
                              "pins_sha256", "pins_unchanged"}}
PREPARE_SUMMARY_KEYS = {"schema", "run_id", "stage", "status", "failure_code", "walltime_limit_minutes", "seconds",
                        "git_head", "git_dirty", "script_sha256", "result"}
PINS_KEYS = {"schema": "s5_19_real_pins_v1",
             "sections": {"v1": ("run_id", "summary_sha256"), "v2": ("run_id", "summary_sha256"),
                          "teacher_expected": ("sha256", "independent_past_hash"),
                          "s5_18_checkpoint": ("sha256", "epoch", "file_name", "provenance_sha256")}}
HEX64 = s6.HEX64
# the values the production loader accepts (stage5/s519/input_check.PINS_SECTIONS): the P1 outcome, not its argument
PAST_HASH_STATES = ("matched", "none_recorded")
PATH_LIKE = re.compile(r"[/\\]")
SHARED_V2 = "../.tmp/s5_19_verify/v2_runs/" + V2_RUN_ID


def _hex(value) -> bool:
    return isinstance(value, str) and bool(HEX64.match(value))


def path_like(value, where: str) -> list[str]:
    """Every string anywhere in a shared record (keys included) that looks like a path."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found += path_like(key, where) + path_like(item, where)
    elif isinstance(value, list):
        for item in value:
            found += path_like(item, where)
    elif isinstance(value, str) and PATH_LIKE.search(value):
        found.append(f"{where}:path_like_string")
    return found


def _source_path_like(record: dict, where: str) -> list[str]:
    """As path_like, but a source record's keys are repository names (checks/...): only its values are searched."""
    rest = {k: v for k, v in record.items() if k != "source_sha256"}
    out = path_like(rest, where)
    src = record.get("source_sha256")
    if isinstance(src, dict):
        out += path_like(list(src.values()), where)
    return out


# ---- gates ------------------------------------------------------------------------------------------------------


def cmd_v2(a) -> dict:
    path = Path(a.summary)
    problems = []
    if s6.sha256(path) != V2_SUMMARY_SHA256:
        problems.append("v2_summary_hash_differs")
    s = json.loads(path.read_text())
    if s.get("run_id") != V2_RUN_ID or s.get("stage") != "V2" or s.get("all_required_pass") is not True:
        problems.append("v2_summary_content")
    if path.parent.name != V2_RUN_ID:
        problems.append("v2_summary_not_in_the_formal_run")
    return {"check": "v2", "run": V2_RUN_ID, "problems": problems}


def cmd_stage5_diff(a) -> dict:
    names = [line.strip() for line in Path(a.record).read_text().splitlines() if line.strip()]
    want = [] if a.mode == "prepare" else [PINS]
    problems = [] if names == want else [f"stage5_differs:{','.join(names) or 'none'}"]
    return {"check": f"stage5_diff:{a.mode}", "paths": names, "problems": problems}


def cmd_prepare_sources(a) -> dict:
    log = Path(a.log)
    problems = []
    if s6.sha256(log) != DRAFTS_LOG_SHA256:
        problems.append("drafts_log_hash_differs")
    lines = [x for x in s6.json_lines_of(log.read_text()) if x.get("summary") == "check_dummy_s5_19_prepare"]
    if len(lines) != 1:
        return {"check": "prepare_sources", "problems": problems + [f"prepare_lines_{len(lines)}_not_1"]}
    rec = lines[0]
    if rec.get("failed") != 0:
        problems.append("recorded_check_failed")
    want = {**(rec.get("source_sha256") or {}), **(rec.get("executed_script_sha256") or {})}
    if len(want) != PREPARE_SOURCES:
        problems.append(f"recorded_{len(want)}_not_{PREPARE_SOURCES}")
    for name, digest in want.items():
        path = Path(name)
        if not path.is_file():
            problems.append(f"missing:{name}")
        elif s6.sha256(path) != digest:
            problems.append(f"hash_differs:{name}")
    return {"check": "prepare_sources", "sources": len(want), "problems": problems}


def cmd_candidates_pins(a) -> dict:
    cand = s6.candidates()
    problems = []
    if PINS not in cand:
        return {"check": "candidates_pins", "problems": ["pins_not_listed"]}
    if not _hex(a.approved):
        problems.append("approved_digest_malformed")
    elif a.approved == cand[PINS]:
        problems.append("approved_digest_is_the_unfilled_pins")
    same = 0
    for name, digest in cand.items():
        path = Path(name)
        now = s6.sha256(path) if path.is_file() else "missing"
        if name == PINS:
            if now != a.approved:
                problems.append("pins_not_the_approved_digest")
        elif now != digest:
            problems.append(f"hash_differs:{name}")
        else:
            same += 1
    return {"check": "candidates_pins", "unchanged": same, "pins_sha256": s6.sha256(Path(PINS)) if Path(PINS).is_file()
            else None, "problems": problems}


def cmd_pins(a) -> dict:
    path = Path(a.file)
    problems = []
    digest = s6.sha256(path)
    if not _hex(a.approved) or digest != a.approved:
        problems.append("pins_not_the_approved_digest")
    pins = json.loads(path.read_text(encoding="utf-8"))
    sections = PINS_KEYS["sections"]
    if not isinstance(pins, dict) or set(pins) != {"schema", "status", "approval_report_section", *sections}:
        return {"check": "pins", "problems": problems + ["pins_keys"]}
    if pins["schema"] != PINS_KEYS["schema"]:
        problems.append("pins_schema")
    if pins["status"] != "approved":
        problems.append("pins_not_approved")
    if not isinstance(pins["approval_report_section"], str) or not pins["approval_report_section"].strip():
        problems.append("pins_approval_section_empty")
    for section, keys in sections.items():
        if not isinstance(pins[section], dict) or set(pins[section]) != set(keys):
            problems.append(f"pins_section_keys:{section}")
            continue
        for key in keys:
            value = pins[section][key]
            if value is None or value == "":
                problems.append(f"pins_not_filled:{section}.{key}")
    if not problems:
        v1, v2, cp, te = pins["v1"], pins["v2"], pins["s5_18_checkpoint"], pins["teacher_expected"]
        if v1["run_id"] != s7.V1_RUN_ID or v1["summary_sha256"] != s7.V1_SUMMARY_SHA256:
            problems.append("pins_v1_not_the_formal_run")
        if v2["run_id"] != V2_RUN_ID or v2["summary_sha256"] != V2_SUMMARY_SHA256:
            problems.append("pins_v2_not_the_formal_run")
        if cp["epoch"] != S5_18_EPOCH or cp["file_name"] != S5_18_FILE_NAME:
            problems.append("pins_s5_18_not_epoch_20")
        if not (_hex(cp["sha256"]) and _hex(cp["provenance_sha256"]) and _hex(te["sha256"])):
            problems.append("pins_hash_malformed")
        if te["independent_past_hash"] not in PAST_HASH_STATES:
            problems.append("pins_past_hash_malformed")
    return {"check": "pins", "pins_sha256": digest, "approval_report_section": pins.get("approval_report_section"),
            "problems": problems}


# ---- the runs of this session ---------------------------------------------------------------------------------


def _files_of(run: Path) -> list[str]:
    return sorted(p.name for p in run.iterdir())


def cmd_prepare(a) -> dict:
    stage = a.stage
    log_text = Path(a.log).read_text()
    where = f"prepare:{stage}"
    run, problems = s6.new_run(Path(a.root), Path(a.before), None)
    lines = [l for l in log_text.splitlines() if l.startswith(f"[{stage}] ")]
    if lines != [f"[{stage}] passed"]:
        problems.append("launcher_lines_not_passed")
    if run is None:
        return {"check": where, "problems": problems}
    files = _files_of(run)
    if files != ["summary.json"]:
        problems.append(f"files:{','.join(files)}")
    if not (run / "summary.json").is_file():
        return {"check": where, "run": str(run), "problems": problems}
    s = json.loads((run / "summary.json").read_text())
    problems += path_like(s, where)
    out = {"check": where, "run": str(run)}
    if not isinstance(s, dict) or set(s) != PREPARE_SUMMARY_KEYS:
        return {**out, "problems": problems + ["summary_keys"]}
    if s["schema"] != "s5_19_prepare_summary_v1" or s["stage"] != stage or s["run_id"] != run.name:
        problems.append("summary_identity")
    if s["status"] != "pass" or s["failure_code"] is not None:
        problems.append(f"status:{s['status']}:{s['failure_code']}")
    if s["walltime_limit_minutes"] != 10:
        problems.append("walltime_limit")
    if s["git_head"] != a.head or s["git_dirty"] is not False:
        problems.append("git_state")
    scripts = s["script_sha256"] if isinstance(s["script_sha256"], dict) else {}
    if set(scripts) != set(PREPARE_SCRIPTS) or any(scripts[k] != s6.sha256(Path(p)) for k, p in PREPARE_SCRIPTS.items()):
        problems.append("scripts_differ_from_now")
    r = s["result"]
    if not isinstance(r, dict) or set(r) != PREPARE_RESULT_KEYS[stage]:
        return {**out, "problems": problems + ["result_keys"]}
    checks = r["checks"] if isinstance(r["checks"], dict) else {}
    if sorted(checks) != sorted(PREPARE_CHECKS[stage]) or not all(v is True for v in checks.values()):
        problems.append("checks_not_all_true")
    if r["read_finished"] is not True:
        problems.append("read_not_finished")
    if r["pins_unchanged"] is not True or r["pins_sha256"] != s6.sha256(Path(PINS)):
        problems.append("pins_differ")
    if stage == "P1":
        want = "none_recorded" if a.past == "none" else "matched"
        if r["independent_past_hash"] != want:
            problems.append(f"independent_past_hash:{r['independent_past_hash']}")
        if not _hex(r["teacher_expected_sha256"]):
            problems.append("teacher_expected_sha256")
        values = {"teacher_expected_sha256": r["teacher_expected_sha256"],
                  "independent_past_hash": r["independent_past_hash"]}
    else:
        if not (_hex(r["provenance_sha256"]) and _hex(r["checkpoint_sha256"])) or r["epoch"] != S5_18_EPOCH:
            problems.append("p2_values")
        values = {"provenance_sha256": r["provenance_sha256"], "checkpoint_sha256": r["checkpoint_sha256"],
                  "epoch": r["epoch"]}
    return {**out, "seconds": s["seconds"], "values": values, "pins_sha256": r["pins_sha256"], "problems": problems}


def _v2_source_names() -> set[str]:
    first = s6.jsonl(Path(SHARED_V2) / "results.jsonl")[0]
    return set(first["source_sha256"])


def cmd_v3(a) -> dict:
    log_text = Path(a.log).read_text()
    run, problems = s6.new_run(Path(a.root), Path(a.before), None)
    for want in ("[v3] gate passed", "[v3] collected"):
        if log_text.splitlines().count(want) != 1:
            problems.append(f"launcher_line_missing:{want}")
    if run is None:
        return {"check": "v3", "problems": problems}
    out = {"check": "v3", "run": str(run)}
    files = _files_of(run)
    extra = [f for f in files if f not in V3_FILES_ALLOWED]
    missing = [f for f in V3_FILES_REQUIRED if f not in files]
    problems += [f"file_not_allowed:{f}" for f in extra] + [f"file_missing:{f}" for f in missing]
    if missing:
        return {**out, "files": files, "problems": problems}

    gate = json.loads((run / "gate.json").read_text())
    problems += path_like(gate, "gate")
    if gate.get("passed") is not True or gate.get("selftest_passed") is not True or gate.get("sources_present") is not True \
            or gate.get("gpu_preflight_recorded") is not True:
        problems.append("gate_not_passed")
    for part, run_id in (("v1", s7.V1_RUN_ID), ("v2", V2_RUN_ID), ("pins", None)):
        g = gate.get(part) or {}
        if g.get("status") != "pass" or not g.get("checks") or not all(v is True for v in g["checks"].values()):
            problems.append(f"gate_{part}_not_passed")
        if run_id is not None and g.get("run_id") != run_id:
            problems.append(f"gate_{part}_run_id")
    if (gate.get("pins") or {}).get("pins_sha256") != a.approved:
        problems.append("gate_pins_not_the_approved_digest")

    s = json.loads((run / "summary.json").read_text())
    problems += path_like(s, "summary")
    if s.get("stage") != "V3" or s.get("run_id") != run.name or s.get("expected_cases") != 4 \
            or s.get("received_cases") != 4 or s.get("collection_complete") is not True:
        problems.append("summary_collection")
    if s.get("all_required_pass") is not True:
        problems.append("summary_not_all_required_pass")

    rows = s6.jsonl(run / "results.jsonl")
    for k, row in enumerate(rows):
        problems += _source_path_like(row, f"results{k}")
    if [r.get("id") for r in rows] != list(V3_CASE_ORDER):
        problems.append("cases_or_order")
    if any(r.get("status") != "pass" for r in rows):
        problems.append("a_case_not_pass")
    srcs = {json.dumps(r.get("source_sha256"), sort_keys=True) for r in rows}
    recorded = json.loads(next(iter(srcs))) if len(srcs) == 1 else None
    if not isinstance(recorded, dict):
        problems.append("not_one_source_record")
        recorded = {}
    want_names = _v2_source_names() | set(V3_EXTRA_SOURCES)
    if set(recorded) != want_names:
        problems.append(f"source_names_{len(recorded)}_not_{len(want_names)}")
    cand = s6.candidates()
    for name, digest in recorded.items():
        if name == PINS:
            if digest != a.approved:
                problems.append("source_pins_not_the_approved_digest")
        elif cand.get(name) != digest:
            problems.append(f"source_hash_differs:{name}")
    if any(r.get("fixture_sha256") != a.approved for r in rows):
        problems.append("fixture_not_the_approved_pins")

    inv = s6.jsonl(run / "invocations.jsonl")
    problems += path_like(inv, "invocations")
    got = [(i.get("label"), i.get("line_start"), i.get("line_end")) for i in inv]
    if got != list(V3_INVOCATIONS) or any(i.get("exit_code") != 0 for i in inv) \
            or [i.get("expected_ids") for i in inv] != [list(V3_CASE_ORDER[:1]), list(V3_CASE_ORDER[1:])]:
        problems.append("invocations")

    pins = json.loads(Path(a.pins).read_text(encoding="utf-8"))
    checkpoint = (pins.get("s5_18_checkpoint") or {}).get("sha256")
    key = next((r for r in rows if r.get("id") == V3_CASE_ORDER[0]), {})
    kv = key.get("values") or {}
    presets = kv.get("presets") or {}
    if kv.get("artifact_sha256") != INIT_SHA256 or sorted(presets) != sorted(PRESETS) \
            or not all(p.get("strict_load") is True and p.get("pointnext_state_matches") is True for p in presets.values()):
        problems.append("v_key_2_values")
    inf = {}
    for r in rows:
        if r.get("verification_id") != "V-INF-2":
            continue
        v, rt = r.get("values") or {}, r.get("runtime") or {}
        if v.get("checkpoint_sha256") != checkpoint:
            problems.append(f"{r.get('id')}:checkpoint_not_the_pinned_one")
        if rt.get("device") != "cuda" or rt.get("gpu_name") != s7.GPU_NAME:
            problems.append(f"{r.get('id')}:runtime")
        inf[r.get("id")] = {"windows_match": v.get("windows_match"), "point_indices_match": v.get("point_indices_match"),
                            "votes_match": v.get("votes_match"),
                            **{route: {k: (v.get(route) or {}).get(k) for k in ("status", "prob_max_abs",
                                                                                 "label_differences",
                                                                                 "near_threshold_only")}
                               for route in ("predict_h5", "predict_frame_windows")}}
    selection = None
    if "selection.json" in files:
        selection = json.loads((run / "selection.json").read_text())
        problems += path_like(selection, "selection")
        m = [selection.get(k) for k in ("m_min", "m_median", "m_max")]
        if selection.get("status") != "pass" or selection.get("sum_m") != EXPECTED_SUM_M \
                or not _hex(selection.get("selection_record_sha256")) or not all(isinstance(x, int) for x in m) \
                or not m[0] <= m[1] <= m[2]:
            problems.append("selection")
    else:
        problems.append("file_missing:selection.json")
    return {**out, "files": files, "status_counts": s.get("status_counts"), "not_passed": s.get("not_passed"),
            "sources": len(recorded), "v_key_2": {"key_count": kv.get("key_count"), "state_sha256": kv.get("state_sha256"),
                                                  "metadata_keys_unlisted": kv.get("metadata_keys_unlisted")},
            "v_inf_2": inf, "selection": selection, "problems": problems}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--output", required=True)
    e = sub.add_parser("env")
    e.add_argument("--record", required=True)
    e.add_argument("--baseline", required=True)
    sub.add_parser("gpu").add_argument("--record", required=True)
    sub.add_parser("v1").add_argument("--summary", required=True)
    sub.add_parser("v2").add_argument("--summary", required=True)
    d = sub.add_parser("stage5_diff")
    d.add_argument("--record", required=True)
    d.add_argument("--mode", required=True, choices=["prepare", "v3"])
    sub.add_parser("prepare_sources").add_argument("--log", required=True)
    sub.add_parser("candidates_pins").add_argument("--approved", required=True)
    q = sub.add_parser("pins")
    q.add_argument("--file", required=True)
    q.add_argument("--approved", required=True)
    r = sub.add_parser("prepare")
    r.add_argument("--stage", required=True, choices=["P1", "P2"])
    for name in ("--log", "--root", "--before", "--head"):
        r.add_argument(name, required=True)
    r.add_argument("--past", default="")
    v = sub.add_parser("v3")
    for name in ("--log", "--root", "--before", "--approved", "--pins"):
        v.add_argument(name, required=True)
    a = p.parse_args()
    run = {"candidates": s6.cmd_candidates, "env": s6.cmd_env, "gpu": s7.cmd_gpu, "v1": s7.cmd_v1, "v2": cmd_v2,
           "stage5_diff": cmd_stage5_diff, "prepare_sources": cmd_prepare_sources, "candidates_pins": cmd_candidates_pins,
           "pins": cmd_pins, "prepare": cmd_prepare, "v3": cmd_v3}
    try:
        out = run[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration) as exc:
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
