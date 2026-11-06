"""S5-19 S19-4e-3: self-check of the V2 G records and of the CPU-testable parts of the G path (synthetic only).

A precondition of the G targets (integration spec B4, B4.1). Every class of the expectation table is run through the
same functions the runner uses: synthetic G lines -> evaluate_g_records -> the case lines -> vc.summarize ->
recheck_summary -> the exit code. No GPU, no data, no checkpoint, no earlier run. Prints one JSON line per case and a
summary line; exit 0 only when every case passed.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_v2_g_selftest.py; echo "exit=$?"
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
for _path in (str(HERE.parents[1]), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_v2_g_path as gp  # noqa: E402
import s5_19_verify_common as vc  # noqa: E402

RUN = "selftest"
SOURCES = {"checks/dummy/x.py": "0" * 64}
GROUPS = ["group_a", "group_b"]


def _line(target: str) -> dict[str, Any]:
    config = dict(gp.config_wanted(target))
    passes = gp.expected_passes(target)
    return {"schema": gp.SCHEMA, "run_id": RUN, "target": target, "status": "diagnostic",
            "g_rules_version": vc.G_RULES_VERSION, "reasons": [], "valid": True, "state": "completed",
            "candidates": dict(vc.G_CANDIDATES), "source_sha256": dict(SOURCES),
            "passes": {"counted": passes, "expected": passes},
            "config": {"at_start": config, "after": dict(config), "unchanged": True}, "values": {}}


def _completed_stages(target: str) -> dict[str, Any]:
    stages = {name: {"state": "completed"} for name in gp.plan_of(target)}
    if target.startswith(("R:", "P:")):
        stages["final_sync"] = {"state": "completed"}
    return stages


def _digest(value: Any) -> str:
    return gp.json_sha256(value)


def _names(vid: str) -> list[str]:
    return ["sa3"] if vid == "V-GRAD-3" else ["pointnext.encoder.encoder.0.w", "s519_context.fusion.w"]


def _family(vid: str) -> list[str]:
    return ["s519_context.fusion.w"] if vid == "V-GRAD-2" else _names(vid)


def _hashes(vid: str) -> dict[str, str]:
    return {name: _digest(["gradient", name]) for name in _names(vid)}


def _fix_manifest(preset: str) -> dict[str, Any]:
    return {"preset": preset, "run_id": RUN, "source_sha256": _digest(SOURCES), "config": dict(gp.DEFAULT_CONFIG),
            "out": "out", "captured_sha256": "c", "checkpoint_sha256": "k", "run_json_sha256": "j",
            "inputs": {"root": "r"}, "input_files_sha256": {"f": "d"}}


def _fix_sha256(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()


def _normal(cid: str, side: str) -> dict[str, Any]:
    vid, preset = cid.split(":")
    names, family = _names(vid), _family(vid)
    passes = [{"pass": i + 1, "side": s, "state": "completed", "hashes": _hashes(vid)} for i, s in enumerate(gp.ORDER)]
    record = {"state": "completed", "expected_count": len(names), "expected_sha256": _digest(names),
              "expected_sorted_sha256": _digest(sorted(names)), "family_count": len(family),
              "family_sha256": _digest(family), "groups": ["sa3"] if vid == "V-GRAD-3" else list(GROUPS),
              "content_sha256": _digest(["content", cid]), "snap_sha256": _digest(["snap", cid]),
              "fixture_manifest_sha256": _fix_sha256(_fix_manifest(preset)) if vid == "V-SR-2" else None,
              "hashes": [{"state": "completed", "order": list(gp.ORDER), "passes": passes,
                          "completed_passes": len(gp.ORDER)}], "trial_state": "completed",
              "completed_passes": len(gp.ORDER), "R_not_identical": [], "Q_not_identical": []}
    if side == "R":
        record["W1"] = True
    return record


def _reference(cid: str) -> dict[str, Any]:
    vid = cid.split(":")[0]
    normal = _normal(cid, "R")
    body = {"condition": cid, "run_id": RUN, "source_sha256": _digest(SOURCES), "config": dict(gp.D1_CONFIG),
            "file_sha256": _digest(["file", cid]), "tensors_sha256": _digest({"R1": _hashes(vid), "Q1": _hashes(vid)}),
            **{k: normal[k] for k in ("expected_sha256", "family_sha256", "snap_sha256", "content_sha256",
                                      "fixture_manifest_sha256")}}
    return {"manifest": body, "body_sha256": _digest(body), "manifest_sha256": f"h1-{cid}"}


def _gp_record(vid: str) -> dict[str, Any]:
    checks = {name: {"status": "pass"} for name in gp.GP_CHECKS[gp.KIND[vid]]}
    noise = {"value": 2e-5, "state": "defined", "pairs": [1e-5, 2e-5, 1.5e-5]}
    return {"checks": checks, "noise_R": dict(noise), "noise_Q": dict(noise),
            "normal_comparison": {"value": 5e-5, "kind": "defined"}, "normal_checks_pass": True,
            "normal_checks_status": "pass", "noise": 2e-5, "threshold": vc.dp_threshold(2e-5), "d_p2": True,
            "state": "measured"}


def _retained(side: str, vid: str) -> dict[str, Any]:
    rows = {"all_parameters": {"status": "pass", "comparison": {"status": "pass", "structural": []}}
            if side == "R" else {"status": "pass", "value": {"value": 0.0, "kind": "both_zero"}},
            "update_classes": {"status": "pass", "consistent": True, "counts": {"grad_update": 1}},
            "manual_staging_equals_forward_video": {"status": "pass", "comparison": {"status": "pass"}},
            "branch_norms": {"status": "pass", "norms": {"sa4": 1.0, "skip": 1.0, "token": 0.0}}}
    return {key: rows[key] for key in gp.RETAINED_KEYS.get((side, vid), ())}


def _units(cid: str) -> list[str]:
    return ["whole"] if cid.startswith("V-GRAD-3:") else ["whole"] + GROUPS


def _h1_rows(cid: str, peak: float = 1e-4) -> dict[str, Any]:
    return {f"{side}:{unit}": {"max": peak, "undefined": False, "met": True} for side in ("R", "Q")
            for unit in _units(cid)}


def _w2(cid: str) -> dict[str, Any]:
    def row():
        return {"state": "met", "across_max": 1e-5, "within_max": 1e-5, "limit": vc.W2_FACTOR * 1e-5, "ratio": 1.0,
                "h4_review": False, "n_production": 5}
    return {"rows": {side: {unit: row() for unit in _units(cid)} for side in ("R", "Q")}, "factor": vc.W2_FACTOR,
            "h4_review_units": [], "undefined_units": []}


def _negative_row(target: str, negative: str, info: dict[str, bool]) -> dict[str, Any]:
    """A negative with the evidence the measurement saves. Its classification comes from negative_expected in build()."""
    if info["not_applicable"]:
        return {"id": negative, "state": "not_applicable"}
    side = target.split(":", 1)[0]
    head, _, tail = negative.rpartition(":")
    sized = bool(head) and tail[:1].isdigit()
    name, size = (head, float(tail)) if sized else (negative, None)
    row: dict[str, Any] = {"id": negative, "negative": name, "state": "completed"}
    if sized:
        row["size"] = size
    failed = {"status": "fail", "structural": [], "numeric": ["exact_rule"], "target_unit_failed": True}
    detected = {"value": 1e-1, "kind": "defined", "threshold": vc.dp_threshold(2e-5), "met": True}
    if name.startswith("T3:"):
        row.update(target="whole", effective=size, comparison=dict(failed))
    elif name == "GP:global_systematic":
        row.update(target="whole", effective=size, gp=dict(detected))
    elif name in ("T4", "N1", "N2", "n1g"):
        row.update(target="whole", realised_change={"value": 1e-1, "kind": "defined"}, windows=3)
        if name == "T4":
            row.update(logs=[[{"calls": 2, "first_unchanged": True, "injections": 1, "effective": [size]}
                              for _ in range(3)] for _ in range(3)], effective_values=[size] * 9)
        elif name == "n1g":
            row.update(logs=[{"parameter": "h", "effective": [size]}], effective_values=[size])
        else:
            row.update(logs=[{"calls": 3, "effective": [size] * 3} for _ in range(3)], effective_values=[size] * 9)
        row.update({"comparison": dict(failed)} if side == "R" else {"gp": dict(detected)})
    elif name == "N3":
        row.update(target="whole", calls={"N3": [3, 3, 3], "N3c": [3, 3, 3]}, comparison=dict(failed),
                   realised_change={"N3": {"value": 1e-2, "kind": "defined"}, "N3c": {"value": 1e-5, "kind": "defined"}})
    elif name == "V-ADP-3:stale_list":
        row.update(phase="backward", calls=6, windows=3, forward_finite=True, exception=None,
                   realised_change={"value": 1e-1, "kind": "defined"})
        row.update({"comparison": dict(failed)} if side == "R" else {"gp": dict(detected), "logits_max_abs": 1.0})
    elif name == "n1":
        row.update(parameter="h", effective=gp.N1G_SIZE, states_differ=True)
    elif name == "n2":
        row.update(pre_state_differs=True, rng_checks={"torch_cpu": False})
    return row


def refresh_negatives(line: dict[str, Any]) -> None:
    """The classification each saved row must carry, given its evidence (the runner computes it when it measures)."""
    values = line["values"]
    for row in values.get("negatives") or []:
        if row.get("state") == "completed":
            row.pop("reason", None)
            row.update(gp.negative_expected(line["target"], row, values))


def _base_lines() -> dict[str, dict[str, Any]]:
    by = {target: _line(target) for target in gp.TARGETS}
    for which in ("U0-R", "U0-P"):
        by[which]["values"] = {"candidate_conditions_met": True, "unit_verified_ops": list(gp.OPS),
                               "stages": _completed_stages(which),
                               "measurement": {"stopped_at": None, "stop_state": None, "all_gates_met": True}}
    for preset in vc.V2_CASES["V-SR-2"]:
        manifest = _fix_manifest(preset)
        by[f"FIX:V-SR-2:{preset}"]["values"] = {"manifest_sha256": _fix_sha256(manifest), "manifest": manifest}
    for cid in gp.CONDITIONS:
        vid = cid.split(":")[0]
        for side in ("R", "P"):
            target = f"{side}:{cid}"
            values: dict[str, Any] = {
                "stages": _completed_stages(target), "retained": _retained(side, vid),
                "negatives": [_negative_row(target, i, info) for i, info in gp.expected_negatives(target).items()],
                "measurement": {"stopped_at": None, "stop_state": None, "all_gates_met": True},
                "capture_window": {"sha256": "c"}, "videos_built": [{"sizes": [1], "seed": 1}],
                "U2_U3": {"forward_maintained": {"met": True}, "verified_ops": ["grouping"], "not_accepted_ops": []},
                "normal": _normal(cid, side)}
            if side == "R":
                gr_normal: dict[str, Any] = {"status": "pass", "structural": [], "numeric": [], "failing_units": [],
                                             "units": {"whole": 0.0}}
                if vid == "V-GRAD-3":
                    gr_normal.update(channel_max=0.0)
                values.update(gr_normal=gr_normal, h1_reference=_reference(cid))
            else:
                reference = _reference(cid)
                values.update(gp=_gp_record(vid), w2=_w2(cid),
                              h1={"judged": True, "met": True, "manifest_sha256": reference["manifest_sha256"],
                                  "body_sha256": reference["body_sha256"], "limit": vc.H1_LIMIT, "rows": _h1_rows(cid)})
            by[target]["values"] = values
    return by


def stop(line: dict[str, Any], stage: str, state: str, reason: str = "synthetic") -> None:
    """A consistent stop of an R / P line at `stage`: what was not reached has left nothing."""
    target = line["target"]
    plan = gp.plan_of(target)
    index = plan.index(stage)
    values = line["values"]
    for i, name in enumerate(plan):
        values["stages"][name] = ({"state": "completed"} if i < index else {"state": state, "reason": reason}
                                  if i == index else {"state": "not_run", "reason": "stopped"})
    values["measurement"] = {"stopped_at": stage, "stop_state": state, "all_gates_met": False}
    values["progress_at_stop"] = {"stage": stage}
    line.update(valid=False, state="gate_not_met" if state == "gate_not_met" else "partial")
    done = plan[:index]
    if "normal" not in done:
        for key in ("normal", "gr_normal", "h1_reference", "gp"):
            values.pop(key, None)
    if "U2_U3" not in done:
        values.pop("U2_U3", None)
    if "setup" not in done:
        values.pop("capture_window", None)
        values.pop("videos_built", None)
    if "h1" not in done and target.startswith("P:"):
        values.pop("h1", None)
        values.pop("w2", None)
    if "negatives" not in done:
        values["negatives"] = []
    if "retained" not in done:
        values.pop("retained", None)
    line["passes"]["counted"] = 8 if "normal" in done else 0


def h1_not_judged(line: dict[str, Any], reason: str) -> None:
    stop(line, "h1", "gate_not_met", reason)
    line["values"]["h1"] = {"judged": False, "reason": reason}
    if reason == "h1_reference_mismatch":
        line["values"]["h1"]["mismatched"] = ["comparison_start_state"]


def h1_not_met(line: dict[str, Any], peak: float | None) -> None:
    cid = line["target"].split(":", 1)[1]
    keep = line["values"]["w2"]
    stop(line, "h1", "gate_not_met", "reference_production_gross_mismatch")
    rows = _h1_rows(cid)
    rows["R:whole"] = {"max": peak, "undefined": peak is None, "met": False}
    reference = _reference(cid)
    line["values"]["h1"] = {"judged": True, "met": False, "manifest_sha256": reference["manifest_sha256"],
                            "body_sha256": reference["body_sha256"], "limit": vc.H1_LIMIT, "rows": rows}
    line["values"]["w2"] = keep


def u0_not_met(by: dict[str, Any], which: str, state: str = "gate_not_met") -> None:
    side = which[-1]
    line = by[which]
    values = line["values"]
    values["stages"] = {"U1": {"state": "completed"}, "hand_made": {"state": state, "reason": "synthetic"},
                        "gpu_ops": {"state": "not_run", "reason": "stopped"}}
    values.update(candidate_conditions_met=False, unit_verified_ops=[], progress_at_stop={},
                  measurement={"stopped_at": "hand_made", "stop_state": state, "all_gates_met": False})
    line.update(valid=False, state="gate_not_met" if state == "gate_not_met" else "partial")
    for cid in gp.CONDITIONS:
        _not_run(by[f"{side}:{cid}"])
        if side == "R":
            h1_not_judged(by[f"P:{cid}"], "h1_reference_missing")


def _not_run(line: dict[str, Any]) -> None:
    line["values"] = {"stages": {name: {"state": "not_run", "reason": "the U0 gate"} for name in
                                 gp.plan_of(line["target"])}, "u0_gate": {"met": False, "line_sha256": None}}
    line.update(valid=False, state="not_run_u0_gate")
    line["passes"]["counted"] = 0


def exception_line(line: dict[str, Any], *, keep_config: bool = False) -> None:
    line.update(valid=False, state="exception", reasons=["RuntimeError: synthetic"])
    line["values"] = {}
    if not keep_config:
        line["config"] = {}
    line["passes"]["counted"] = 0


def build(coherent: Callable | None = None, tamper: Callable | None = None) -> tuple[list, list]:
    """A consistent synthetic run; `coherent` changes it before the dependent fields are made consistent, `tamper`
    after (it writes what the runner would never write)."""
    by = _base_lines()
    if coherent:
        coherent(by)
    gates = {w: gp.u0_line_gate(by[w], w, RUN) for w in ("U0-R", "U0-P")}
    for cid in gp.CONDITIONS:
        for side in ("R", "P"):
            line = by[f"{side}:{cid}"]
            if line["state"] != "exception":
                line["values"]["u0_gate"] = {"met": gates[f"U0-{side}"]["met"],
                                             "line_sha256": gates[f"U0-{side}"]["line_sha256"]}
            refresh_negatives(line)
            line["case"] = gp.case_state(line)
    lines = [by[t] for t in gp.TARGETS]
    calls = [{"target": line["target"], "line_start": i, "line_end": i + 1,
              "exit_code": 0 if line["valid"] is True and line["state"] == "completed" else 3}
             for i, line in enumerate(lines)]
    if tamper:
        tamper(by, lines, calls)
    return copy.deepcopy(lines), copy.deepcopy(calls)


def run_through(coherent=None, tamper=None, after_cases=None) -> dict[str, Any]:
    """The whole path of the runner on the synthetic records."""
    lines, calls = build(coherent, tamper)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        g_records, g_invocations = root / "g_records.jsonl", root / "g_invocations.jsonl"
        results, invocations = root / "results.jsonl", root / "invocations.jsonl"
        g_records.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines), encoding="utf-8")
        g_invocations.write_text("".join(json.dumps(x) + "\n" for x in calls), encoding="utf-8")
        evaluation, records_sha, invocations_sha, _ = gp._load_records(g_records, g_invocations, RUN, SOURCES)
        expected = vc.expected_cases("V2")
        rows = []
        for case_id in expected:
            outcome = (gp.case_outcome(case_id, evaluation, records_sha, invocations_sha)
                       if case_id in evaluation["conditions"] else {"status": "pass", "reasons": [], "values": {}})
            rows.append(vc.make_record(run_id=RUN, stage="V2", case_id=case_id, status=outcome["status"],
                                       reasons=outcome["reasons"], values=outcome["values"], sources=SOURCES,
                                       fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={}))
        with results.open("w") as handle:
            for row in rows:
                vc.write_record(handle, row)
        invocations.write_text(json.dumps({"label": "all", "expected_ids": expected, "line_start": 0,
                                           "line_end": len(rows), "exit_code": vc.exit_code(r["status"] for r in rows)})
                               + "\n", encoding="utf-8")
        if after_cases:
            after_cases(g_records, results)
        summary = vc.summarize(results, invocations, run_id=RUN, stage="V2", sources=SOURCES)
        summary = gp.recheck_summary(summary, results, g_records, g_invocations, RUN, SOURCES)
    return {"evaluation": evaluation, "summary": summary, "exit": gp.summary_exit(summary),
            "evidence": rows[expected.index("V-GRAD-4:C0")]["values"].get("g_evidence")}


def expect(case, name: str, out: dict[str, Any], cid: str, status: str, *, ok: bool, complete: bool, passed: bool,
           code: int, also: bool = True) -> None:
    summary = out["summary"]
    got = (out["evaluation"]["conditions"][cid]["status"], summary["g_evidence"]["ok"],
           summary["collection_complete"], summary["all_required_pass"], out["exit"], bool(also))
    want = (status, ok, complete, passed, code, True)
    case(name, got == want, f"got={got} want={want} problems={summary['g_evidence']['problems'][:4]}")


def _class_1(case) -> None:
    """(1) a record inconsistency: error, incomplete, code 2."""
    t, cid = "R:V-GRAD-4:C0", "V-GRAD-4:C0"

    def bad(name, tamper, *, on=cid, status="error", after_cases=None):
        out = run_through(tamper=tamper, after_cases=after_cases)
        expect(case, f"C1:{name}", out, on, status, ok=False, complete=False, passed=False, code=2)

    def drop(by, lines, calls):
        index = gp.TARGETS.index(t)
        del lines[index], calls[index]
        for i, call in enumerate(calls):
            call.update(line_start=i, line_end=i + 1)
    bad("line_missing", drop)

    def duplicate(by, lines, calls):
        lines.insert(gp.TARGETS.index(t) + 1, copy.deepcopy(by[t]))
        calls.append({"target": lines[-1]["target"], "line_start": len(lines) - 1, "line_end": len(lines),
                      "exit_code": 0})
    bad("line_duplicated", duplicate)

    def unknown(by, lines, calls):
        extra = copy.deepcopy(by[t])
        extra["target"] = "R:V-GRAD-4:other"
        lines.append(extra)
        calls.append({"target": extra["target"], "line_start": len(lines) - 1, "line_end": len(lines), "exit_code": 0})
    bad("line_unknown", unknown)
    bad("other_run", lambda by, lines, calls: by[t].update(run_id="other"))
    bad("other_source", lambda by, lines, calls: by[t].update(source_sha256={"checks/dummy/x.py": "1" * 64}))
    bad("schema", lambda by, lines, calls: by[t].update(schema="other"))
    bad("rules_version", lambda by, lines, calls: by[t].update(g_rules_version="8"))
    bad("candidates", lambda by, lines, calls: by[t]["candidates"].update(H1_LIMIT=1e-2))
    bad("exit_code", lambda by, lines, calls: calls[gp.TARGETS.index(t)].update(exit_code=3))
    bad("not_standard_line", lambda by, lines, calls: by[t].clear() or by[t].update(
        target=t, schema=gp.SCHEMA, run_id=RUN, status="diagnostic", valid=False, state="not_standard_json",
        reasons=["x"]))
    bad("passes_short", lambda by, lines, calls: by[t]["passes"].update(counted=by[t]["passes"]["expected"] - 1))
    bad("negative_missing", lambda by, lines, calls: by[t]["values"]["negatives"].pop(0))
    bad("negative_duplicated", lambda by, lines, calls: by[t]["values"]["negatives"].append(
        copy.deepcopy(by[t]["values"]["negatives"][0])))
    bad("negative_unknown", lambda by, lines, calls: by[t]["values"]["negatives"][0].update(id="T3:unknown:0.001"))
    bad("retained_missing", lambda by, lines, calls: by["P:V-GRAD-2:C1-1"]["values"].pop("retained"),
        on="V-GRAD-2:C1-1")
    bad("retained_key_missing", lambda by, lines, calls: by["P:V-GRAD-2:C1-1"]["values"]["retained"].pop(
        "update_classes"), on="V-GRAD-2:C1-1")
    bad("w2_missing", lambda by, lines, calls: by["P:V-GRAD-4:C0"]["values"].pop("w2"))
    bad("stage_evidence_missing", lambda by, lines, calls: by[t]["values"].pop("gr_normal"))
    bad("config_at_start", lambda by, lines, calls: by[t]["config"]["at_start"].update(cudnn_deterministic=False))
    bad("completed_config_changed", lambda by, lines, calls: by[t]["config"].update(unchanged=False))
    # U0: the claim against the U0 line.
    bad("u0_claim_not_backed", lambda by, lines, calls: by["U0-R"]["values"].update(candidate_conditions_met=False))
    bad("u0_line_sha256", lambda by, lines, calls: by[t]["values"]["u0_gate"].update(line_sha256="x"))
    bad("u0_line_missing", lambda by, lines, calls: (lines.pop(0), calls.pop(0), [
        c.update(line_start=i, line_end=i + 1) for i, c in enumerate(calls)]))

    def not_run_though_met(by, lines, calls):
        _not_run(by[t])
        by[t]["values"]["u0_gate"] = {"met": False, "line_sha256": by["U0-R"] and gp.line_sha256(by["U0-R"])}
        by[t]["case"] = gp.case_state(by[t])
        calls[gp.TARGETS.index(t)]["exit_code"] = 3
    bad("not_run_though_u0_met", not_run_though_met)

    def measured_though_not_run(by, lines, calls):
        by[t]["values"]["negatives"] = [{"id": "T4:0.001", "state": "completed", "detection_test": "detected"}]
    out = run_through(coherent=lambda by: u0_not_met(by, "U0-R"), tamper=measured_though_not_run)
    expect(case, "C1:measurement_on_a_not_run_line", out, cid, "error", ok=False, complete=False, passed=False, code=2)
    # H1: the claim against its rows and the R line.
    p, ph = "P:V-GRAD-4:C0", cid
    bad("h1_manifest", lambda by, lines, calls: by[p]["values"]["h1"].update(manifest_sha256="other"), on=ph)
    bad("h1_rows_missing", lambda by, lines, calls: by[p]["values"]["h1"].pop("rows"), on=ph)
    bad("h1_row_missing", lambda by, lines, calls: by[p]["values"]["h1"]["rows"].pop("Q:whole"), on=ph)
    bad("h1_met_over_limit", lambda by, lines, calls: by[p]["values"]["h1"]["rows"]["R:whole"].update(max=2e-3), on=ph)
    bad("h1_claim_against_rows", lambda by, lines, calls: by[p]["values"]["h1"].update(met=False), on=ph)
    bad("h1_judged_false_completed", lambda by, lines, calls: by[p]["values"]["h1"].update(judged=False), on=ph)

    def h1_no_reason(by, lines, calls):
        h1_not_judged(by[p], "h1_reference_missing")
        by[p]["values"]["h1"].pop("reason")
        by[p]["case"] = gp.case_state(by[p])
        calls[gp.TARGETS.index(p)]["exit_code"] = 3
    bad("h1_not_judged_without_reason", h1_no_reason, on=ph)
    # FIX.
    s, sc = "R:V-SR-2:C0", "V-SR-2:C0"
    bad("fix_sha256", lambda by, lines, calls: by[s]["values"]["normal"].update(fixture_manifest_sha256="x"), on=sc)
    bad("fix_manifest_missing", lambda by, lines, calls: by["FIX:V-SR-2:C0"]["values"].pop("manifest_sha256"), on=sc)
    bad("fix_source", lambda by, lines, calls: by["FIX:V-SR-2:C0"]["values"]["manifest"].update(source_sha256="x"),
        on=sc)
    # The stored case against the line, and what happens after the case lines were written.
    bad("line_case_altered", lambda by, lines, calls: by[t]["case"].update(status="fail"))

    def change_g_file(g_records, results):
        text = g_records.read_text(encoding="utf-8").replace('"state": "completed"', '"state": "completed" ', 1)
        g_records.write_text(text, encoding="utf-8")
    out = run_through(after_cases=change_g_file)
    summary = out["summary"]
    case("C1:g_file_changed_after_the_cases", not summary["g_evidence"]["ok"] and not summary["collection_complete"]
         and out["exit"] == 2 and any("g_files_sha256" in p for p in summary["g_evidence"]["problems"]),
         str(summary["g_evidence"]["problems"][:3]))

    def alter_case_status(g_records, results):
        rows = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
        row = next(r for r in rows if r["id"] == cid)
        row["values"]["g_evidence"]["condition"]["reasons"] = ["altered"]
        results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = run_through(after_cases=alter_case_status)
    summary = out["summary"]
    case("C1:case_evidence_altered", not summary["g_evidence"]["ok"] and not summary["all_required_pass"]
         and out["exit"] == 2 and out["evaluation"]["conditions"][cid]["status"] == "pass"
         and any("g_evidence" in p for p in summary["g_evidence"]["problems"]),
         str(summary["g_evidence"]["problems"][:3]))

    def alter_case_row_status(g_records, results):
        rows = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
        next(r for r in rows if r["id"] == cid)["status"] = "needs_review"
        results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = run_through(after_cases=alter_case_row_status)
    case("C1:case_status_altered", not out["summary"]["collection_complete"] and out["exit"] == 2,
         str(out["summary"]["g_evidence"]["problems"][:3]))
    # Files that cannot be read at all.
    with tempfile.TemporaryDirectory() as tmp:
        missing = gp._load_records(Path(tmp) / "a", Path(tmp) / "b", RUN, SOURCES)[0]
    case("C1:g_files_missing", not missing["ok"] and all(row["status"] == "error"
                                                         for row in missing["conditions"].values()))


def _class_2(case) -> None:
    """(2) non-pass recorded consistently: the state of A5, collection complete, code 4."""
    cid = "V-GRAD-4:C0"
    r, p = f"R:{cid}", f"P:{cid}"

    def non_pass(name, coherent, status, on=cid, also=None):
        out = run_through(coherent=coherent)
        expect(case, f"C2:{name}", out, on, status, ok=True, complete=True, passed=False, code=4,
               also=True if also is None else also(out["evaluation"]["conditions"][on], out))
    # (2-1) a prerequisite not met or a stop: inconclusive.
    non_pass("u0_not_met", lambda by: u0_not_met(by, "U0-R"), "inconclusive",
             also=lambda row, out: row["condition"]["u0"]["R"] == "not_met" and any(
                 "u0_gate_not_met" in r for r in row["reasons"]) and out["evaluation"]["measurement"]["u0"]["U0-R"]
             == "not_met")

    def no_negative_detected(row, _out):
        tests = row["detection_tests"]["P"]["required"]
        return all(t["detection_test"] == "not_evaluated" and str(t["reason"]).startswith("not_run:h1")
                   for t in tests.values()) and row["condition"]["not_run_negatives"] and row["condition"][
            "stopped"]["P"]["stopped_at"] == "h1"
    non_pass("h1_over_limit", lambda by: h1_not_met(by[p], 1.001e-3), "inconclusive", also=no_negative_detected)
    non_pass("h1_undefined", lambda by: h1_not_met(by[p], None), "inconclusive", also=no_negative_detected)
    non_pass("h1_reference_missing", lambda by: h1_not_judged(by[p], "h1_reference_missing"), "inconclusive",
             also=no_negative_detected)
    non_pass("h1_reference_mismatch", lambda by: h1_not_judged(by[p], "h1_reference_mismatch"), "inconclusive",
             also=no_negative_detected)

    def w1_stop(by):
        stop(by[r], "normal", "gate_not_met", "W1: the reference repeats do not reproduce")
        h1_not_judged(by[p], "h1_reference_missing")
    non_pass("w1_not_met", w1_stop, "inconclusive", also=lambda row, _o: all(
        t["detection_test"] == "not_evaluated" for t in row["detection_tests"]["R"]["required"].values()))

    def r_stopped_after_h1(by):
        stop(by[r], "negatives", "gate_not_met", "stop")
    non_pass("r_stopped_keeps_p_detected", r_stopped_after_h1, "inconclusive", also=lambda row, _o: all(
        t["detection_test"] == "detected" for t in row["detection_tests"]["P"]["required"].values()))

    def p_stopped_r_not_adopted(by):
        stop(by[p], "negatives", "gate_not_met", "G-P normal not measured")
    non_pass("p_stopped_r_not_adopted", p_stopped_r_not_adopted, "inconclusive", also=lambda row, _o: all(
        str(t["reason"]).startswith("not_adopted:") and t["measured"] == "detected"
        for t in row["detection_tests"]["R"]["required"].values()))

    def d_p2(by):
        by[p]["values"]["gp"]["normal_comparison"]["value"] = 2e-3
        by[p]["values"]["gp"].update(state="inconclusive", reason="production_normal_comparison_deviates", d_p2=False)
        stop(by[p], "negatives", "gate_not_met", "G-P normal not measured")
    non_pass("d_p2_not_met", d_p2, "inconclusive")
    sc = "V-SR-2:C0"

    def fixture_mismatch(by):
        stop(by[f"R:{sc}"], "setup", "gate_not_met", "fixture_mismatch: ['captured']")
        stop(by[f"P:{sc}"], "setup", "gate_not_met", "fixture_mismatch: ['captured']")
    non_pass("fixture_mismatch", fixture_mismatch, "inconclusive", on=sc)

    def config_changed(by):
        by[r].update(valid=False, state="config_changed")
        by[r]["config"]["unchanged"] = False
        by[r]["config"]["after"] = dict(by[r]["config"]["at_start"], cudnn_benchmark=True)
    non_pass("config_changed", config_changed, "inconclusive")

    def missed(by):
        by[r]["values"]["negatives"][0]["comparison"].update(status="pass", target_unit_failed=False)
    non_pass("required_negative_missed", missed, "inconclusive")

    def record_only_invalid(by):
        by["P:V-GRAD-2:C1-1"]["values"]["negatives"][0]["effective_values"] = [10.0]
    non_pass("record_only_measurement_invalid", record_only_invalid, "inconclusive", on="V-GRAD-2:C1-1")
    # (2-2) an execution anomaly that was recorded: error, not rounded to a prerequisite.
    non_pass("exception_line", lambda by: exception_line(by[r]) or h1_not_judged(by[p], "h1_reference_missing"), "error")
    non_pass("oom_stage", lambda by: (stop(by[r], "negatives", "oom"), h1_rows_kept(by, cid)), "error")
    non_pass("non_finite_stage", lambda by: stop(by[r], "normal", "non_finite") or h1_not_judged(
        by[p], "h1_reference_missing"), "error")

    def budget(by):
        stop(by[r], "negatives", "budget_exceeded")
        by[r]["passes"]["counted"] = gp.expected_passes(r) + 1
    non_pass("budget_exceeded", budget, "error")
    non_pass("h1_structural", lambda by: stop(by[p], "h1", "exception", "RuntimeError: H1 R:whole") or by[
        p]["values"].update(h1={"judged": False}), "error")

    def u0_error(by):
        exception_line(by["U0-R"])
        for c in gp.CONDITIONS:
            _not_run(by[f"R:{c}"])
            h1_not_judged(by[f"P:{c}"], "h1_reference_missing")
    non_pass("u0_exception", u0_error, "error", also=lambda row, _o: any("u0_error" in r for r in row["reasons"]))
    non_pass("u0_stage_error", lambda by: u0_not_met(by, "U0-P", "oom"), "error",
             also=lambda row, _o: any("u0_error" in r for r in row["reasons"]))

    def fix_error(by):
        exception_line(by["FIX:V-SR-2:C0"], keep_config=True)
        stop(by[f"R:{sc}"], "setup", "gate_not_met", "fixture_mismatch: no manifest")
        stop(by[f"P:{sc}"], "setup", "gate_not_met", "fixture_mismatch: no manifest")
    non_pass("fix_exception", fix_error, "error", on=sc, also=lambda row, _o: "fix_error" in row["reasons"])
    # (2-3) a comparison that does not hold: fail, not a record problem.

    def gr_fail(by):
        by[r]["values"]["gr_normal"] = {"status": "fail", "structural": [], "numeric": ["exact_rule"], "units": {},
                                        "failing_units": ["whole"]}
    non_pass("gr_normal_fail", gr_fail, "fail")
    non_pass("retained_fail", lambda by: by["P:V-GRAD-2:C1-1"]["values"]["retained"]["update_classes"].update(
        status="fail", consistent=False), "fail", on="V-GRAD-2:C1-1")
    non_pass("retained_error", lambda by: by["P:V-GRAD-3:C1-4"]["values"]["retained"]["branch_norms"].update(
        status="error", norms=None), "error", on="V-GRAD-3:C1-4")

    def state_e_fail(by):
        record = by[f"P:{sc}"]["values"]["gp"]
        record["checks"]["state_E"]["status"] = "fail"
        record.update(normal_checks_status="fail", normal_checks_pass=False)
    non_pass("state_e_fail", state_e_fail, "fail", on=sc)
    # Needs review on the G-R normal comparison: negatives not evaluated, so the case ends inconclusive (spec A5.1).

    def needs_review(by):
        by[r]["values"]["gr_normal"] = {"status": "needs_review", "structural": [], "numeric": [],
                                        "units": {"whole": 1e-7}, "failing_units": []}
    non_pass("gr_needs_review_ends_inconclusive", needs_review, "inconclusive", also=lambda row, _o: any(
        "needs_review" in r for r in row["reasons"]))


def h1_rows_kept(by, cid) -> None:
    """R stopped after H1's reference: P still judged H1 from the file R saved; nothing to change on P."""
    assert by[f"P:{cid}"]["values"]["h1"]["met"] is True


def _classes_3_and_4(case) -> None:
    cid = "V-VID-1:C0"
    out = run_through()
    summary = out["summary"]
    review = summary["review_required"]
    expect(case, "C4:normal_complete", out, cid, "pass", ok=True, complete=True, passed=True, code=0,
           also=not review["h4"] and not review["b_tol_margin"] and not review["not_measured"])
    case("C4:no_problem_and_all_measured", summary["g_evidence"]["problems"] == []
         and summary["g_evidence"]["measurement"]["logical_passes"] == {"fixed": 1214, "counted": 1214}
         and summary["g_evidence"]["measurement"]["h1"] == {"met": 41, "not_met": 0, "not_judged": 0}
         and summary["g_evidence"]["measurement"]["required_negatives_not_run"] == 0)

    def h4(by):
        by[f"P:{cid}"]["values"]["w2"]["rows"]["R"]["whole"].update(state="not_met_needs_investigation", across_max=2e-5,
                                                                    ratio=2e-5 / 1e-5, h4_review=True)
        by[f"P:{cid}"]["values"]["w2"]["h4_review_units"] = ["R:whole"]
    out = run_through(coherent=h4)
    review = out["summary"]["review_required"]
    expect(case, "C3:h4_only", out, cid, "pass", ok=True, complete=True, passed=True, code=0,
           also=review["h4"] == [{"case": cid, "path": "R", "unit": "whole", "ratio": 2e-5 / 1e-5, "n_production": 5}])
    grad3 = "V-GRAD-3:C1-4"

    def margin(by):
        by[f"R:{grad3}"]["values"]["gr_normal"]["units"]["whole"] = 5e-7
    out = run_through(coherent=margin)
    review = out["summary"]["review_required"]
    expect(case, "C3:b_tol_margin_only", out, grad3, "pass", ok=True, complete=True, passed=True, code=0,
           also=review["b_tol_margin"] and review["b_tol_margin"][0]["case"] == grad3)

    def at_margin(by):
        by[f"R:{grad3}"]["values"]["gr_normal"]["units"]["whole"] = vc.B_MARGIN_REVIEW
    out = run_through(coherent=at_margin)
    case("C3:at_the_margin_not_listed", not out["summary"]["review_required"]["b_tol_margin"])


def _pairs(case) -> None:
    """The same missing item: a consistent stop (2) or a record inconsistency (1), by the stage reached (spec B4.1)."""
    r, p, cid = "R:V-GRAD-2:C1-1", "P:V-GRAD-2:C1-1", "V-GRAD-2:C1-1"

    def stopped(by):
        stop(by[p], "negatives", "gate_not_met", "x")
    out = run_through(coherent=stopped)
    expect(case, "PAIR:stopped_before_retained", out, cid, "inconclusive", ok=True, complete=True, passed=False, code=4,
           also=out["evaluation"]["conditions"][cid]["retained"]["P"] == "not_run")
    out = run_through(tamper=lambda by, lines, calls: by[p]["values"].pop("retained"))
    expect(case, "PAIR:completed_without_retained", out, cid, "error", ok=False, complete=False, passed=False, code=2)
    out = run_through(coherent=lambda by: stop(by[r], "negatives", "gate_not_met", "x"))
    expect(case, "PAIR:stopped_without_negatives", out, cid, "inconclusive", ok=True, complete=True, passed=False,
           code=4)
    out = run_through(tamper=lambda by, lines, calls: by[r]["values"].update(negatives=[]))
    expect(case, "PAIR:completed_without_negatives", out, cid, "error", ok=False, complete=False, passed=False, code=2)
    out = run_through(coherent=lambda by: stop(by[r], "negatives", "gate_not_met", "x"))
    case("PAIR:stopped_with_fewer_passes", out["summary"]["g_evidence"]["ok"])
    out = run_through(tamper=lambda by, lines, calls: by[r]["passes"].update(counted=8))
    expect(case, "PAIR:completed_with_fewer_passes", out, cid, "error", ok=False, complete=False, passed=False, code=2)
    out = run_through(coherent=lambda by: h1_not_judged(by[p], "h1_reference_missing"))
    expect(case, "PAIR:h1_not_judged_with_reason", out, cid, "inconclusive", ok=True, complete=True, passed=False,
           code=4)
    out = run_through(tamper=lambda by, lines, calls: by[p]["values"].pop("h1"))
    expect(case, "PAIR:h1_completed_without_record", out, cid, "error", ok=False, complete=False, passed=False, code=2)
    out = run_through(coherent=lambda by: u0_not_met(by, "U0-R"))
    expect(case, "PAIR:u0_not_met_both_lines", out, cid, "inconclusive", ok=True, complete=True, passed=False, code=4)

    def claim(by, lines, calls):
        by[r]["values"]["u0_gate"]["met"] = False
    out = run_through(tamper=claim)
    expect(case, "PAIR:u0_met_but_line_says_not", out, cid, "error", ok=False, complete=False, passed=False, code=2)

    def budget(by):
        stop(by[r], "negatives", "budget_exceeded")
        by[r]["passes"]["counted"] = gp.expected_passes(r) + 1
    out = run_through(coherent=budget)
    expect(case, "PAIR:over_budget_with_its_stop", out, cid, "error", ok=True, complete=True, passed=False, code=4)
    out = run_through(tamper=lambda by, lines, calls: by[r]["passes"].update(counted=gp.expected_passes(r) + 1))
    expect(case, "PAIR:over_budget_without_a_stop", out, cid, "error", ok=False, complete=False, passed=False, code=2)
    out = run_through(coherent=lambda by: exception_line(by[r]) or h1_not_judged(by[p], "h1_reference_missing"))
    expect(case, "PAIR:exception_without_config", out, cid, "error", ok=True, complete=True, passed=False, code=4)
    out = run_through(tamper=lambda by, lines, calls: by[r].update(config={}))
    expect(case, "PAIR:completed_without_config", out, cid, "error", ok=False, complete=False, passed=False, code=2)


def _not_started(case) -> None:
    """A gate failed before any G target: every case not_run, no records, nothing claimed (spec B4)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        g_records, g_invocations, results = root / "g.jsonl", root / "gi.jsonl", root / "r.jsonl"
        g_records.write_text("")
        g_invocations.write_text("")
        with results.open("w") as handle:
            for case_id in vc.expected_cases("V2"):
                vc.write_record(handle, vc.make_record(run_id=RUN, stage="V2", case_id=case_id, status="not_run",
                                                       reasons=["v1_gate_failed"], sources=SOURCES,
                                                       fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={}))
        base = {"collection_complete": True, "all_required_pass": False}
        out = gp.recheck_summary(base, results, g_records, g_invocations, RUN, SOURCES)
        case("NS:not_run_without_records", out["g_evidence"]["ok"] and out["g_evidence"]["measurement"]["not_started"]
             and gp.summary_exit(out) == 4)
        rows = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
        next(r for r in rows if r["id"] == "V-GRAD-4:C0")["status"] = "pass"
        results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out = gp.recheck_summary(base, results, g_records, g_invocations, RUN, SOURCES)
        case("NS:pass_without_records", not out["g_evidence"]["ok"] and gp.summary_exit(out) == 2)


def _fixed_values(case) -> None:
    case("FV:targets", len(gp.TARGETS) == 93 and gp.TARGETS[:3] == ("U0-R", "U0-P", "FIX:V-SR-2:C0")
         and len(gp.CONDITIONS) == 41)
    case("FV:logical_passes", sum(gp.expected_passes(t) for t in gp.TARGETS) == 1214
         and gp.expected_passes("R:V-GRAD-2:C1-1") == 32 and gp.expected_passes("R:V-GRAD-2:C2-1") == 40
         and gp.expected_passes("P:V-GRAD-2:C1-1") == 24 and gp.expected_passes("R:V-GRAD-4:C0") == 20
         and gp.expected_passes("P:V-GRAD-4:C0") == 12)
    rows = [info for t in gp.TARGETS for info in gp.expected_negatives(t).values()]
    required = [x for x in rows if not x["record_only"] and not x["not_applicable"]]
    record_only = [x for x in rows if x["record_only"]]
    case("FV:negatives", len(required) == 410 and len(record_only) == 16, f"{len(required)} {len(record_only)}")
    case("FV:seed", gp.seed_of("V-GRAD-2:C1-1", 21, 2) == 30382123 and gp.seed_of("V-SR-2:C2-4", 3, 2) == 71064123
         and gp.seed_of("V-GRAD-4:C0", 1, 1) == 20262113 and gp.seed_of("V-GRAD-2:C1-1", 11, 1, 2) == 30372115)
    case("FV:gp_sizes", gp.N12_SIZES_P == (1e-3, 1e-2) and gp.expected_negatives("P:V-GRAD-2:C1-1")["N1:0.001"]
         ["record_only"] is True and gp.expected_negatives("P:V-GRAD-2:C1-1")["N1:0.01"]["record_only"] is False)
    case("FV:settings", gp.D1_CONFIG["cudnn_deterministic"] is True and gp.DEFAULT_CONFIG["cudnn_deterministic"] is False
         and gp.D1_CONFIG["CUBLAS_WORKSPACE_CONFIG"] is None and gp.DEFAULT_CONFIG["CUBLAS_WORKSPACE_CONFIG"] is None
         and gp.ORDER == ("R", "Q", "R", "Q", "R", "Q", "R", "R"))
    case("FV:n3_only_on_c2", gp.expected_negatives("R:V-GRAD-2:C1-1")["N3"]["not_applicable"] is True
         and gp.expected_negatives("R:V-GRAD-2:C2-1")["N3"]["not_applicable"] is False)
    case("FV:v_grad_3_no_parameter", gp.expected_negatives("R:V-GRAD-3:C1-4")[
        "T3:parameter_systematic:0.001"]["not_applicable"] is True)


def _torch_cases(case) -> None:
    """The parts of the path that need tensors, on the CPU."""
    import torch

    import s5_19_v2_fixtures as gx

    def t(*v):
        return torch.tensor(v, dtype=torch.float32)

    # The T3 targets (spec A2.6).
    cid = "V-GRAD-2:C1-1"
    names = ["s519_context.block.w", "s519_context.fusion.w", "s519_context.fusion.b"]
    reference = {"s519_context.block.w": t(1.0, 1.0), "s519_context.fusion.w": t(3.0, 4.0),
                 "s519_context.fusion.b": t(0.0)}
    chosen = gp.choose_targets(reference, names, "context", cid)
    case("T3:smallest_group", chosen["local"]["group"] == "context_block"
         and chosen["parameter"]["name"] == "s519_context.block.w", str(chosen))
    same = {"s519_context.block.w": t(3.0, 4.0), "s519_context.fusion.w": t(3.0, 4.0), "s519_context.fusion.b": t(0.0)}
    case("T3:tie_lexicographic", gp.choose_targets(same, names, "context", cid)["local"]["group"] == "context_block")
    tiny = {"s519_context.fusion.w": t(3.0, 4.0), "s519_context.fusion.b": t(1e-13)}
    case("T3:parameter_not_tiny", gp.choose_targets(tiny, list(tiny), "context", cid)["parameter"]["name"]
         == "s519_context.fusion.w")
    case("T3:no_target", gp.choose_targets({"s519_context.block.w": t(0.0)}, ["s519_context.block.w"], "context", cid)
         == {"local": None, "parameter": None})
    head = {"pointnext.head.w": t(1.0), "pointnext.encoder.encoder.0.w": t(3.0)}
    case("T3:deterministic_units_excluded", gp.choose_targets(head, list(head), "all", "V-GRAD-4:C0")["local"]["group"]
         == "encoder_stage0")
    sa3 = torch.tensor([[[1.0], [0.0], [0.5]]], dtype=torch.float64)
    picked = gp.choose_targets({"sa3": sa3}, ["sa3"], "sa3", "V-GRAD-3:C1-4")
    case("T3:smallest_nonzero_channel", picked["local"]["channel"] == 2 and picked["parameter"] == "not_applicable")
    case("T3:position1_units", gp.deterministic_units("V-GRAD-4:C1-1") >= {"head", "context_fusion"}
         and gp.deterministic_units("V-GRAD-2:C1-1") == set() and "context_fusion" not in gp.deterministic_units(
             "V-GRAD-4:C1-2"))

    # The stage retained, on the saved normal trial.
    expected = ["a", "b"]

    def holder(r1, q1):
        return {"rs": [r1], "qs": [q1], "expected": expected}
    base = OrderedDict([("a", t(1.0)), ("b", t(2.0))])
    r = gp.retained_all_parameters_r(holder(base, OrderedDict([("a", t(1.5)), ("b", t(2.0))])))
    case("RT:r_numeric_is_a_record", r["status"] == "pass" and r["numeric_is_a_record"], str(r))
    r = gp.retained_all_parameters_r(holder(base, OrderedDict([("a", None), ("b", t(2.0))])))
    case("RT:r_structural_fails", r["status"] == "fail", str(r))
    r = gp.retained_all_parameters_r(holder(base, OrderedDict([("a", t(float("nan"))), ("b", t(2.0))])))
    case("RT:r_non_finite_error", r["status"] == "error", str(r))
    r = gp.retained_all_parameters_r(holder(base, OrderedDict([("a", t(1.0))])))
    case("RT:r_keys_fail", r["status"] == "fail" and r["reason"] == "grad_keys", str(r))
    r = gp.retained_all_parameters_p(holder(base, OrderedDict([("a", t(1.5)), ("b", t(2.0))])))
    case("RT:p_numeric_is_a_record", r["status"] == "pass" and r["value"]["kind"] == "defined", str(r))
    r = gp.retained_all_parameters_p(holder(base, OrderedDict([("a", None), ("b", t(2.0))])))
    case("RT:p_structural_fails", r["status"] == "fail", str(r))
    r = gp.retained_all_parameters_p(holder(base, OrderedDict([("a", t(float("inf"))), ("b", t(2.0))])))
    case("RT:p_non_finite_error", r["status"] == "error", str(r))
    case("RT:branch_norms", gp.branch_norms({"ctx": {"first_q_branch_norms": {"sa4": 1.0, "skip": 0.0, "token": 0.0}}})[
        "status"] == "pass" and gp.branch_norms({"ctx": {"first_q_branch_norms": {"sa4": float("nan")}}})["status"]
        == "error" and gp.branch_norms({"ctx": {}})["status"] == "error")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.s519_context = torch.nn.ParameterDict({
                "n": torch.nn.Parameter(t(1.0)), "z": torch.nn.Parameter(t(2.0)), "u": torch.nn.Parameter(t(3.0))})
            self.other = torch.nn.Parameter(t(4.0))

        def forward_video(self, video, use_checkpoint):
            return [self.other * video[0]]

    model = Tiny()
    snap = gx.snapshot(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    grads = {"s519_context.n": None, "s519_context.z": t(0.0), "s519_context.u": t(0.5), "other": t(0.25)}
    r = gp.update_classes(model, snap, grads, torch.device("cpu"))
    case("RT:update_classes", r["status"] == "pass" and r["counts"] == {"grad_none": 1, "grad_zero_decay_only": 1,
                                                                        "grad_update": 1}, str(r))
    case("RT:update_classes_restores", all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
         and all(p.grad is None for p in model.parameters()))
    good = gp.manual_staging({"ctx": {"model": model, "snap": snap, "first_window": t(2.0)},
                              "normal_stash": {"logits": [[t(8.0)]]}})
    wrong = gp.manual_staging({"ctx": {"model": model, "snap": snap, "first_window": t(2.0)},
                               "normal_stash": {"logits": [[t(9.0)]]}})
    case("RT:manual_staging", good["status"] == "pass" and wrong["status"] == "fail", f"{good} {wrong}")

    # Missing names are caught on the pass itself, not hidden by `subset` as None.
    case("GK:keys_match", gp.keys_match({"expected": ["a", "b"]}, {"a": None, "b": None})
         and not gp.keys_match({"expected": ["a", "b"]}, {"a": None}))
    grads_full = OrderedDict([("a", t(1.0)), ("b", t(2.0))])
    h = {"expected": ["a", "b"], "family": ["a", "b"], "groups": {"a": "A", "b": "A"}, "ctx": {"kind": "parameters"},
         "rs": [grads_full], "gp": {"threshold": 1e-3}}
    r = gp.gr_compare(h, OrderedDict([("a", t(1.0))]))
    case("GK:gr_compare", r["status"] == "fail" and r["structural"] == ["grad_keys"], str(r))
    r = gp.gp_detect(h, OrderedDict([("a", t(1.0))]))
    case("GK:gp_detect", r["met"] is False and r["error"] == "negative_comparison_structural", str(r))
    r = gp.gp_detect(h, OrderedDict([("a", t(float("nan"))), ("b", t(2.0))]))
    case("GK:gp_detect_non_finite", r["met"] is False and r["error"] == "negative_comparison_non_finite", str(r))
    r = gp.gp_detect(h, OrderedDict([("a", t(1.0)), ("b", t(2.1))]))
    case("GK:gp_detect_met", r["met"] is True and "error" not in r, str(r))
    # V-ADP-3 before the gradient branch.
    held = {"normal_control": True, "injection_attributed": True}
    r = gp.adp3_early_result(error=None, forward_finite=False, expected_exception="CheckpointError", prerequisites=held)
    case("AD:non_finite_with_expected_exception", r["detection_test"] == "error", str(r))
    r = gp.adp3_early_result(error="unexpected:ValueError", forward_finite=True, expected_exception=None,
                             prerequisites=held)
    case("AD:unrelated_error", r["detection_test"] == "error", str(r))
    r = gp.adp3_early_result(error=None, forward_finite=True, expected_exception="CheckpointError", prerequisites=held)
    case("AD:expected_exception", r["detection_test"] == "detected", str(r))
    case("AD:gradient_branch_next", gp.adp3_early_result(error=None, forward_finite=True, expected_exception=None,
                                                         prerequisites=held) is None)
    r = gp.adp3_early_result(error=None, forward_finite=True, expected_exception="CheckpointError",
                             prerequisites={"normal_control": True, "injection_attributed": False})
    case("AD:not_attributed", r["detection_test"] == "not_evaluated", str(r))
    # A budget overrun stops; the stage records it.
    gp.BUDGET.update(passes=0, limit=1)
    gp.count_pass()
    stages: dict[str, Any] = {}
    gp.run_stage(stages, "x", gp.count_pass)
    case("BG:budget_exceeded_stage", stages["x"]["state"] == "budget_exceeded" and gp.BUDGET["passes"] == 2)
    plan_stages: dict[str, Any] = {}

    def gate():
        raise gp.GateNotMet("g")
    gp.run_plan([("a", lambda: None), ("b", gate), ("c", lambda: None)], plan_stages, {})
    case("BG:stop_rule", [plan_stages[k]["state"] for k in "abc"] == ["completed", "gate_not_met", "not_run"])


def _rejected(case, name: str, tamper: Callable, cid: str = "V-GRAD-4:C0", coherent: Callable | None = None) -> None:
    """A record the runner would never write: a record problem through the case and the summary, never a pass."""
    out = run_through(coherent=coherent, tamper=tamper)
    expect(case, name, out, cid, "error", ok=False, complete=False, passed=False, code=2)


def _gint_r1(case) -> None:
    """Judgement fields outside their range or against their own grounds (report 149, GINT-R1)."""
    r, p, cid = "R:V-GRAD-4:C0", "P:V-GRAD-4:C0", "V-GRAD-4:C0"

    def rows(by, target=r):
        return by[target]["values"]["negatives"]

    def bad(name, tamper, on=cid):
        _rejected(case, f"R1:{name}", tamper, on)
    # Negatives: the value range, and the classification against its grounds.
    bad("negative_test_unknown", lambda by, ls, cs: rows(by)[0].update(detection_test="unknown"))
    bad("negative_test_missing", lambda by, ls, cs: rows(by)[0].pop("detection_test"))
    bad("negative_test_not_a_string", lambda by, ls, cs: rows(by)[0].update(detection_test=["detected"]))
    bad("negative_state_unknown", lambda by, ls, cs: rows(by)[0].update(state="done"))
    bad("detected_without_a_failure", lambda by, ls, cs: rows(by)[0]["comparison"].update(target_unit_failed=False))
    bad("detected_on_another_unit", lambda by, ls, cs: rows(by)[0]["comparison"].update(status="needs_review"))
    bad("detected_outside_the_size", lambda by, ls, cs: rows(by)[0].update(effective=1.0))
    bad("missed_with_a_failure", lambda by, ls, cs: rows(by)[0].update(detection_test="missed"))
    bad("not_evaluated_with_the_grounds", lambda by, ls, cs: rows(by)[0].update(detection_test="not_evaluated",
                                                                                reason=["normal_control"]))
    bad("reason_changed", lambda by, ls, cs: rows(by)[0].update(reason=["x"]))
    bad("outcome_changed", lambda by, ls, cs: rows(by)[0].update(negative_outcome="pass"))
    bad("comparison_status_unknown", lambda by, ls, cs: rows(by)[0]["comparison"].update(status="other"))
    bad("injection_not_logged", lambda by, ls, cs: rows(by)[6]["logs"][0].pop())
    bad("realised_change_zero", lambda by, ls, cs: rows(by)[6]["realised_change"].update(value=0.0))
    bad("negative_id_of_another", lambda by, ls, cs: rows(by)[0].update(size=1.0))
    bad("p_below_threshold", lambda by, ls, cs: rows(by, p)[0]["gp"].update(value=1e-4, met=True))
    bad("p_met_against_value", lambda by, ls, cs: rows(by, p)[0]["gp"].update(met=False))
    bad("p_threshold_of_another", lambda by, ls, cs: rows(by, p)[0]["gp"].update(threshold=1.0))
    adp = "V-ADP-3:C1-3"

    def adp_row(by, side):
        return by[f"{side}:{adp}"]["values"]["negatives"][-1]
    bad("adp_exception_not_attributed", lambda by, ls, cs: adp_row(by, "R").update(exception="c", calls=3), adp)
    bad("adp_logits_at_the_tolerance", lambda by, ls, cs: (adp_row(by, "P")["gp"].update(value=0.0, met=False),
                                                           adp_row(by, "P").update(logits_max_abs=vc.LOGITS_TOL)), adp)
    bad("adp_not_finite_forward", lambda by, ls, cs: adp_row(by, "R").update(forward_finite=False), adp)
    n3 = "V-GRAD-2:C2-1"
    bad("n3_ratio_not_met", lambda by, ls, cs: by[f"R:{n3}"]["values"]["negatives"][12]["realised_change"]["N3c"].update(
        value=1.0), n3)
    bad("n3_ratio_field", lambda by, ls, cs: by[f"R:{n3}"]["values"]["negatives"][12].update(ratio_met=False), n3)
    sr2 = "V-SR-2:C0"

    def sr2_row(by, name):
        return next(x for x in by[f"P:{sr2}"]["values"]["negatives"] if x["negative"] == name)
    bad("n1_states_equal", lambda by, ls, cs: sr2_row(by, "n1").update(states_differ=False), sr2)
    bad("n2_rng_restored", lambda by, ls, cs: sr2_row(by, "n2")["rng_checks"].update(torch_cpu=True), sr2)
    bad("n2_rng_not_moved", lambda by, ls, cs: sr2_row(by, "n2").update(pre_state_differs=False), sr2)
    # The normal comparison.
    bad("gr_status_unknown", lambda by, ls, cs: by[r]["values"]["gr_normal"].update(status="ok"))
    bad("gr_status_missing", lambda by, ls, cs: by[r]["values"]["gr_normal"].pop("status"))
    bad("gr_pass_with_failing_units", lambda by, ls, cs: by[r]["values"]["gr_normal"].update(failing_units=["whole"]))
    bad("gr_pass_not_exact", lambda by, ls, cs: by[r]["values"]["gr_normal"]["units"].update(whole=1e-3))
    bad("gr_review_beyond_the_limit", lambda by, ls, cs: (by[r]["values"]["gr_normal"].update(status="needs_review"),
                                                          by[r]["values"]["gr_normal"]["units"].update(whole=1e-3)))
    bad("gr_fail_without_a_reason", lambda by, ls, cs: by[r]["values"]["gr_normal"].update(status="fail"))
    grad3 = "V-GRAD-3:C1-4"
    bad("branch_pass_beyond_b_tol", lambda by, ls, cs: by[f"R:{grad3}"]["values"]["gr_normal"]["units"].update(whole=1e-5),
        grad3)
    bad("branch_channel_beyond_b_tol", lambda by, ls, cs: by[f"R:{grad3}"]["values"]["gr_normal"].update(channel_max=1e-5),
        grad3)

    def gp_of(by):
        return by[p]["values"]["gp"]
    bad("gp_checks_status_unknown", lambda by, ls, cs: gp_of(by).update(normal_checks_status="ok"))
    bad("gp_checks_status_missing", lambda by, ls, cs: gp_of(by).pop("normal_checks_status"))
    bad("gp_check_status_unknown", lambda by, ls, cs: gp_of(by)["checks"]["forward_F"].update(status="ok"))
    bad("gp_check_missing", lambda by, ls, cs: gp_of(by)["checks"].pop("forward_F"))
    bad("gp_failed_check_called_pass", lambda by, ls, cs: gp_of(by)["checks"]["forward_F"].update(status="fail"))
    bad("gp_state_unknown", lambda by, ls, cs: gp_of(by).update(state="ok"))
    bad("d_p2_missing", lambda by, ls, cs: gp_of(by).pop("d_p2"))
    bad("d_p2_false_but_measured", lambda by, ls, cs: gp_of(by).update(d_p2=False))
    bad("d_p2_against_the_values", lambda by, ls, cs: gp_of(by)["normal_comparison"].update(value=1.0))
    bad("threshold_changed", lambda by, ls, cs: gp_of(by).update(threshold=1.0))
    bad("noise_changed", lambda by, ls, cs: gp_of(by).update(noise=1.0))
    bad("noise_pair_changed", lambda by, ls, cs: gp_of(by)["noise_R"].update(pairs=[1e-5, 2e-5]))
    bad("noise_state_unknown", lambda by, ls, cs: gp_of(by)["noise_R"].update(state="ok"))
    bad("normal_comparison_kind_unknown", lambda by, ls, cs: gp_of(by)["normal_comparison"].update(kind="ok"))
    # Stages, retained, W2.
    bad("stage_state_unknown", lambda by, ls, cs: by[r]["values"]["stages"]["normal"].update(state="fine"))
    bad("final_sync_state_unknown", lambda by, ls, cs: by[r]["values"]["stages"]["final_sync"].update(state="fine"))
    g2 = "V-GRAD-2:C1-1"

    def retained(by, side="P"):
        return by[f"{side}:{g2}"]["values"]["retained"]
    bad("retained_status_unknown", lambda by, ls, cs: retained(by)["update_classes"].update(status="ok"), g2)
    bad("retained_status_missing", lambda by, ls, cs: retained(by)["update_classes"].pop("status"), g2)
    bad("retained_pass_though_inconsistent", lambda by, ls, cs: retained(by)["update_classes"].update(consistent=False), g2)
    bad("retained_unknown_key", lambda by, ls, cs: retained(by).update(other={"status": "pass"}), g2)
    bad("retained_structural_called_pass", lambda by, ls, cs: retained(by, "R")["all_parameters"]["comparison"].update(
        structural=["none_vs_tensor"]), g2)
    bad("retained_non_finite_called_pass", lambda by, ls, cs: retained(by)["all_parameters"]["value"].update(
        kind="non_finite"), g2)
    bad("retained_manual_against_comparison", lambda by, ls, cs: by[f"P:{grad3}"]["values"]["retained"][
        "manual_staging_equals_forward_video"]["comparison"].update(status="fail"), grad3)
    bad("retained_norms_missing", lambda by, ls, cs: by[f"P:{grad3}"]["values"]["retained"]["branch_norms"].update(
        norms=None), grad3)
    w2 = lambda by: by[p]["values"]["w2"]  # noqa: E731
    bad("w2_review_hidden", lambda by, ls, cs: w2(by)["rows"]["R"]["whole"].update(across_max=1.0))
    bad("w2_flag_hidden", lambda by, ls, cs: (w2(by)["rows"]["R"]["whole"].update(
        state="not_met_needs_investigation", across_max=1.0, ratio=1.0 / 1e-5)))
    bad("w2_unit_missing", lambda by, ls, cs: w2(by)["rows"]["R"].pop("whole"))
    bad("w2_list_against_rows", lambda by, ls, cs: w2(by).update(h4_review_units=["R:whole"]))
    # Records a check cannot even read stay a record problem: the summary still comes out.
    bad("values_not_an_object", lambda by, ls, cs: by[r].update(values="x"))
    bad("negatives_not_a_list", lambda by, ls, cs: by[r]["values"].update(negatives="x"))
    bad("negative_not_an_object", lambda by, ls, cs: rows(by).insert(0, "x"))
    bad("gr_normal_not_an_object", lambda by, ls, cs: by[r]["values"].update(gr_normal="pass"))
    bad("gp_not_an_object", lambda by, ls, cs: by[p]["values"].update(gp="measured"))
    bad("stage_not_an_object", lambda by, ls, cs: by[r]["values"]["stages"].update(normal="completed"))
    bad("h1_row_not_an_object", lambda by, ls, cs: by[p]["values"]["h1"]["rows"].update({"R:whole": "x"}))
    bad("passes_not_an_object", lambda by, ls, cs: by[r].update(passes=8))
    bad("logs_of_the_wrong_kind", lambda by, ls, cs: rows(by)[6].update(logs=["x", "y", "z"]))


def _negative_expected_values(case) -> None:
    """negative_expected against values written out here (not through the helpers that built the records)."""
    def t3(**changes):
        row = {"negative": "T3:global_systematic", "size": 1e-3, "target": "whole", "effective": 1e-3,
               "comparison": {"status": "fail", "target_unit_failed": True}}
        row.update(changes)
        return row
    normal_ok = {"gr_normal": {"status": "pass"}}
    expected = gp.negative_expected
    r = "R:V-GRAD-4:C0"
    case("GE:t3_detected", expected(r, t3(), normal_ok) == {"negative_outcome": "numeric_fail",
                                                            "detection_test": "detected"})
    case("GE:t3_other_unit_missed", expected(r, t3(comparison={"status": "fail", "target_unit_failed": False}), normal_ok)
         == {"negative_outcome": "fail_not_on_target", "detection_test": "missed"})
    case("GE:t3_comparison_error", expected(r, t3(comparison={"status": "error"}), normal_ok)
         == {"negative_outcome": "error", "detection_test": "error", "reason": "comparison_error"})
    case("GE:t3_normal_control", expected(r, t3(), {"gr_normal": {"status": "needs_review"}})["reason"]
         == ["normal_control"])
    case("GE:t3_effective_size", expected(r, t3(effective=2e-3), normal_ok)["reason"] == ["effective_size"])
    case("GE:t3_no_target", expected(r, t3(target=None), normal_ok)
         == {"negative_outcome": None, "detection_test": "not_evaluated", "reason": ["valid_target"]})
    held = {"gp": {"threshold": 1e-3, "normal_checks_pass": True, "d_p2": True,
                   "checks": {"state_E": {"status": "pass"}}}}

    def gp_row(value):
        return {"negative": "GP:global_systematic", "size": 1e-2, "effective": 1e-2, "gp": {"value": value}}
    p = "P:V-GRAD-3:C1-4"
    case("GE:gp_at_threshold", expected(p, gp_row(1e-3), held)["detection_test"] == "detected")
    case("GE:gp_below_threshold", expected(p, gp_row(0.9e-3), held)["detection_test"] == "missed")
    case("GE:gp_value_undefined", expected(p, gp_row(None), held)["reason"] == ["negative_value_defined"])
    case("GE:gp_no_d_p2", expected(p, gp_row(1.0), {"gp": {**held["gp"], "d_p2": None}})["reason"] == ["d_p2"])
    case("GE:gp_error_first", expected(p, {**gp_row(None), "gp": {"value": None, "error": "x"}}, held)
         == {"negative_outcome": "pass", "detection_test": "error", "reason": "x"})

    def injected(**changes):
        row = {"negative": "N1", "size": 1e-2, "effective_values": [1e-2] * 9, "windows": 3,
               "logs": [{"calls": 3}] * 3, "realised_change": {"value": 1e-2}, "gp": {"value": 1.0}}
        row.update(changes)
        return row
    pg = "P:V-GRAD-2:C1-1"
    case("GE:injected_detected", expected(pg, injected(), held)["detection_test"] == "detected")
    case("GE:injected_realised_zero", expected(pg, injected(realised_change={"value": 0.0}), held)["reason"]
         == ["realised_change_nonzero"])
    case("GE:injected_not_attributed", expected(pg, injected(logs=[{"calls": 2}] * 3), held)["reason"]
         == ["injection_attributed"])
    case("GE:injected_too_few_logs", expected(pg, injected(logs=[{"calls": 3}] * 2), held)["reason"]
         == ["injection_attributed"])

    def adp(**changes):
        row = {"negative": "V-ADP-3:stale_list", "calls": 6, "windows": 3, "forward_finite": True, "exception": None,
               "realised_change": {"value": 1.0}, "gp": {"value": 0.0}, "logits_max_abs": 0.0}
        row.update(changes)
        return row
    pa = "P:V-ADP-3:C1-3"
    case("GE:adp_expected_exception", expected(pa, adp(exception="c"), held)
         == {"negative_outcome": "expected_checkpoint_error", "detection_test": "detected"})
    case("GE:adp_exception_not_attributed", expected(pa, adp(exception="c", calls=3), held)["reason"]
         == ["injection_attributed"])
    case("GE:adp_logits", expected(pa, adp(logits_max_abs=2e-5), held)
         == {"negative_outcome": "logits_detected", "detection_test": "detected"})
    case("GE:adp_logits_at_tolerance", expected(pa, adp(logits_max_abs=vc.LOGITS_TOL), held)
         == {"negative_outcome": "pass", "detection_test": "missed"})
    case("GE:adp_gradient", expected(pa, adp(gp={"value": 1.0}), held)["negative_outcome"] == "numeric_fail")
    case("GE:adp_gradient_needs_a_realised_change", expected(pa, adp(gp={"value": 1.0}, realised_change={"value": 0.0}),
                                                             held)["detection_test"] == "missed")
    case("GE:adp_non_finite_forward", expected(pa, adp(forward_finite=False), held)["detection_test"] == "error")
    case("GE:n1", expected("P:V-SR-2:C0", {"negative": "n1", "effective": gp.N1G_SIZE, "states_differ": True}, held)
         ["detection_test"] == "detected")
    case("GE:n2", expected("P:V-SR-2:C0", {"negative": "n2", "pre_state_differs": True, "rng_checks": {"torch_cpu": False}},
                           held)["detection_test"] == "detected")
    case("GE:n2_not_moved", expected("P:V-SR-2:C0", {"negative": "n2", "pre_state_differs": False,
                                                     "rng_checks": {"torch_cpu": False}}, held)["reason"]
         == ["pre_state_differs"])
    case("GE:unknown_kind", expected(r, {"negative": "other"}, normal_ok) is None)


def rehash_reference(by: dict[str, Any], cid: str) -> None:
    """The R and P hash strings made equal again, as a change that also rewrites them would leave them."""
    reference = by[f"R:{cid}"]["values"]["h1_reference"]
    reference["body_sha256"] = _digest(reference["manifest"])
    by[f"P:{cid}"]["values"]["h1"]["body_sha256"] = reference["body_sha256"]


def _gint_r2(case) -> None:
    """The evidence of a completed normal trial, and the content of H1 and FIX behind their hash strings (GINT-R2)."""
    r, p, cid = "R:V-GRAD-4:C0", "P:V-GRAD-4:C0", "V-GRAD-4:C0"

    def bad(name, tamper, on=cid):
        _rejected(case, f"R2:{name}", tamper, on)

    def normal(by, target=r):
        return by[target]["values"]["normal"]

    def passes(by, target=r):
        return normal(by, target)["hashes"][0]["passes"]
    first = _names("V-GRAD-4")[0]
    bad("hash_log_missing", lambda by, ls, cs: normal(by).pop("hashes"))
    bad("hash_log_missing_p", lambda by, ls, cs: normal(by, p).pop("hashes"))
    bad("pass_missing", lambda by, ls, cs: passes(by).pop())
    bad("pass_side_changed", lambda by, ls, cs: passes(by)[0].update(side="Q"))
    bad("pass_not_completed", lambda by, ls, cs: passes(by)[0].update(state="checking"))
    bad("pass_hash_missing", lambda by, ls, cs: passes(by)[0].pop("hashes"))
    bad("pass_hash_name_missing", lambda by, ls, cs: passes(by)[3]["hashes"].pop(first))
    bad("pass_hash_other_name", lambda by, ls, cs: (passes(by)[3]["hashes"].pop(first),
                                                    passes(by)[3]["hashes"].update(other="x")))
    bad("trial_state_changed", lambda by, ls, cs: normal(by).update(trial_state="stopped"))
    bad("completed_passes_changed", lambda by, ls, cs: normal(by).update(completed_passes=7))
    bad("w1_against_the_hashes", lambda by, ls, cs: passes(by)[2]["hashes"].update({first: "other"}))
    bad("not_identical_against_the_hashes", lambda by, ls, cs: normal(by).update(R_not_identical=[first]))
    for key in ("expected_sha256", "expected_sorted_sha256", "family_sha256", "snap_sha256", "content_sha256"):
        bad(f"{key}_missing", lambda by, ls, cs, key=key: normal(by).pop(key))
    bad("expected_count_missing", lambda by, ls, cs: normal(by).pop("expected_count"))
    bad("family_not_expected", lambda by, ls, cs: normal(by).update(family_sha256="other"))
    # R and P must describe the same comparison, whatever the hash strings say.
    for key in ("expected_sha256", "family_sha256", "snap_sha256", "content_sha256"):
        bad(f"p_{key}_of_another", lambda by, ls, cs, key=key: normal(by, p).update({key: "other"}))
    bad("p_groups_of_another", lambda by, ls, cs: normal(by, p).update(groups=["group_a"]))

    def both(by, key):
        normal(by).update({key: "other"})
        normal(by, p).update({key: "other"})
    bad("both_snap_against_the_body", lambda by, ls, cs: both(by, "snap_sha256"))
    bad("both_expected_against_the_body", lambda by, ls, cs: both(by, "expected_sha256"))

    def body(by):
        return by[r]["values"]["h1_reference"]["manifest"]
    bad("body_missing", lambda by, ls, cs: by[r]["values"]["h1_reference"].pop("manifest"))
    bad("reference_missing", lambda by, ls, cs: by[r]["values"].pop("h1_reference"))
    bad("body_changed_hash_kept", lambda by, ls, cs: body(by).update(snap_sha256="other"))
    bad("p_body_hash_missing", lambda by, ls, cs: by[p]["values"]["h1"].pop("body_sha256"))
    bad("p_body_hash_of_another", lambda by, ls, cs: by[p]["values"]["h1"].update(body_sha256="other"))
    bad("r_body_hash_of_another", lambda by, ls, cs: by[r]["values"]["h1_reference"].update(body_sha256="other"))
    # The hash strings agree; the content does not.

    def consistent(key, value):
        def tamper(by, ls, cs):
            body(by).update({key: value})
            rehash_reference(by, cid)
        return tamper
    bad("same_hash_other_condition", consistent("condition", "V-GRAD-4:C1-1"))
    bad("same_hash_other_run", consistent("run_id", "other"))
    bad("same_hash_other_source", consistent("source_sha256", "other"))
    bad("same_hash_other_expected", consistent("expected_sha256", "other"))
    bad("same_hash_other_family", consistent("family_sha256", "other"))
    bad("same_hash_other_state", consistent("snap_sha256", "other"))
    bad("same_hash_other_content", consistent("content_sha256", "other"))
    bad("same_hash_other_tensors", consistent("tensors_sha256", "other"))
    bad("same_hash_other_config", consistent("config", dict(gp.DEFAULT_CONFIG)))
    bad("same_hash_no_file", consistent("file_sha256", None))
    sc = "V-SR-2:C0"
    other_fix = _fix_sha256(_fix_manifest("C1-1"))

    def fix_of_another(by, ls, cs):
        by[f"R:{sc}"]["values"]["normal"]["fixture_manifest_sha256"] = other_fix
        by[f"P:{sc}"]["values"]["normal"]["fixture_manifest_sha256"] = other_fix
        by[f"R:{sc}"]["values"]["h1_reference"]["manifest"]["fixture_manifest_sha256"] = other_fix
        rehash_reference(by, sc)
    bad("both_use_the_fixture_of_another", fix_of_another, sc)
    # FIX: the saved manifest is the content its hash names.
    fix = "FIX:V-SR-2:C0"

    def manifest(by):
        return by[fix]["values"]["manifest"]
    bad("fix_body_changed_hash_kept", lambda by, ls, cs: manifest(by).update(captured_sha256="other"), sc)
    bad("fix_body_missing", lambda by, ls, cs: by[fix]["values"].pop("manifest"), sc)

    def rewritten(key, value):
        def tamper(by, ls, cs):
            manifest(by)[key] = value
            digest = _fix_sha256(manifest(by))
            by[fix]["values"]["manifest_sha256"] = digest
            for side in ("R", "P"):
                by[f"{side}:{sc}"]["values"]["normal"]["fixture_manifest_sha256"] = digest
            by[f"R:{sc}"]["values"]["h1_reference"]["manifest"]["fixture_manifest_sha256"] = digest
            rehash_reference(by, sc)
        return tamper
    bad("fix_same_hash_other_preset", rewritten("preset", "C1-1"), sc)
    bad("fix_same_hash_other_run", rewritten("run_id", "other"), sc)
    bad("fix_same_hash_other_source", rewritten("source_sha256", "other"), sc)
    bad("fix_same_hash_other_config", rewritten("config", dict(gp.D1_CONFIG)), sc)
    bad("fix_same_hash_no_checkpoint", rewritten("checkpoint_sha256", None), sc)
    bad("fix_same_hash_no_inputs", rewritten("input_files_sha256", {}), sc)

    def mismatch_without_list(by, ls, cs):
        h1_not_judged(by[p], "h1_reference_mismatch")
        by[p]["values"]["h1"].pop("mismatched")
        by[p]["case"] = gp.case_state(by[p])
        cs[gp.TARGETS.index(p)]["exit_code"] = 3
    bad("h1_mismatch_without_a_list", mismatch_without_list)
    # Not required of a stage that was not reached: the same absence, consistently stopped, stays a measurement result.
    out = run_through(coherent=lambda by: (stop(by[r], "normal", "gate_not_met", "W1: x"),
                                           h1_not_judged(by[p], "h1_reference_missing")))
    expect(case, "R2:stopped_before_the_trial_needs_no_hash", out, cid, "inconclusive", ok=True, complete=True,
           passed=False, code=4)
    # A key mismatch really measured stays the fail of the comparison (spec A2.2), not a record problem.

    def keys_measured(by):
        names = _names("V-GRAD-4")
        for entry in passes(by):
            entry["hashes"].pop(names[0])
        by[r]["values"]["gr_normal"] = {"status": "fail", "structural": ["grad_keys"], "numeric": [], "units": {},
                                        "failing_units": []}
        body(by)["tensors_sha256"] = _digest({"R1": passes(by)[0]["hashes"], "Q1": passes(by)[1]["hashes"]})
        rehash_reference(by, cid)
    out = run_through(coherent=keys_measured)
    expect(case, "R2:measured_key_mismatch_is_a_fail", out, cid, "fail", ok=True, complete=True, passed=False, code=4)


def run_cases() -> dict[str, tuple[bool, str]]:
    out: dict[str, tuple[bool, str]] = {}

    def case(name: str, ok: Any, detail: str = "") -> None:
        if name in out:
            raise ValueError(f"case {name} twice")
        out[name] = (bool(ok), detail)

    _fixed_values(case)
    _classes_3_and_4(case)
    _class_1(case)
    _class_2(case)
    _pairs(case)
    _not_started(case)
    _gint_r1(case)
    _gint_r2(case)
    _negative_expected_values(case)
    _torch_cases(case)
    return out


def main() -> int:
    results = run_cases()
    for name, (ok, detail) in results.items():
        print(json.dumps({"case": name, "status": "pass" if ok else "fail", "detail": "" if ok else detail[:700]}))
    failed = [name for name, (ok, _) in results.items() if not ok]
    summary = {"summary": "s5_19_v2_g_selftest", "cases": len(results), "failed": failed,
               "status": "pass" if not failed else "fail"}
    print(json.dumps(summary))
    return 0 if not failed else 4


if __name__ == "__main__":
    raise SystemExit(main())
