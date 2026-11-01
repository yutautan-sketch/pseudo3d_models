"""S5-19 D plan, stage A (report sections 90-95): the W stage of the reference check under requested determinism.
RECORD ONLY.

Nothing here writes into, or changes, the V2 run, the diagnosis, the design measurement or the reference-check runs,
and nothing here is a V2 pass / fail or an adopted threshold. The values come from synthetic inputs and this
implementation / environment and are not generalised.

Variants (one run each, one process per target; report 92.2 / 94.2):
    D1  torch.backends.cudnn.deterministic = True, torch.backends.cudnn.benchmark = False
    D2  D1 + torch.use_deterministic_algorithms(True) (warn_only False) with CUBLAS_WORKSPACE_CONFIG=:4096:8 set by the
        launcher before Python starts. An op without a deterministic implementation raises; that is recorded as an
        exception of the setting (report 89.2), never worked around.
The setting is applied at the start of every process (U0 included), before any model is built, to the reference and
the production modes alike; the actual values are read back at the start and after the run and recorded (nothing is
assumed from "not set"). torch's determinism request does not make the OpenPoints custom CUDA atomicAdd kernels of the
production mode deterministic (report 91.3).

Targets: U0, then S1, S2, S3, S8, S9 (the W1 residual of run 20261027T010530Z) and S6 (control). Each setting runs the
reference check's setup -> U2_U3 -> W (check_dummy_s5_19_v2_reference_check.setting_run(through="W")), with the
gradient of every pass hashed per parameter as soon as the pass is done (report 97.2-A-R2). Each setting is
classified (report 92.2; every stage, final_sync included, is checked before W2 / W1, report 97.2-A-R1):
    prerequisite_not_met  U0 gate, identity, forward kept, U2_U3 acceptance, unverified op, op mixing, or the
                          determinism setting changed during the run
    exception             exception / OOM / non-finite (D2: an op without a deterministic implementation)
    W2_not_met            W measured, W2 not met (whatever W1 is)
    W1_residual           W2 met, W1 not met
    W1_holds              W1 and W2 met
D2 runs a setting only when D1 classified it W1_residual (S6: W1_residual or W1_holds), after the D1 records have
been checked as a whole (report 97.2-A-R3); the others are recorded as "not_sent_d1_routing". Stage B is due for
each residual setting whose last measurement (D2 if measured there, else D1) is W1_residual or W1_holds; the summary
lists them (stage B itself is not part of this script).

    CONFIRM_S5_19_V2_DETERMINISM=1 S5_19_DETERMINISM_VARIANT=D1 \\
      S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      S5_19_PREVIOUS_REFERENCE_RUN_DIR=../.tmp/s5_19_verify/v2_reference_check/20261027T010530Z \\
      bash checks/dummy/check_dummy_s5_19_v2_determinism_check.sh
    (D2: S5_19_DETERMINISM_VARIANT=D2 and S5_19_D1_RUN_DIR=<the D1 run directory>)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v2_design_measure as dm  # noqa: E402  (accepted: run_trial)
import check_dummy_s5_19_v2_noise_diag as diag  # noqa: E402  (accepted: runtime)
import check_dummy_s5_19_v2_reference_check as rc  # noqa: E402  (accepted: U0, setting_run, gate)
import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_determinism_check_v1"
RUN_ID_ENV = "S5_19_DETERMINISM_RUN_ID"
VARIANT_ENV = "S5_19_DETERMINISM_VARIANT"
D1_RUN_ENV = "S5_19_D1_RUN_DIR"
PREVIOUS_RUN_ENV = "S5_19_PREVIOUS_REFERENCE_RUN_DIR"
VARIANTS = ("D1", "D2")
CUBLAS_CONFIG = ":4096:8"
RESIDUAL_SETTINGS = ("S1", "S2", "S3", "S8", "S9")
CONTROL_SETTING = "S6"
SETTINGS = RESIDUAL_SETTINGS + (CONTROL_SETTING,)
TARGETS = ("U0",) + SETTINGS
STATES = ("prerequisite_not_met", "exception", "W2_not_met", "W1_residual", "W1_holds")
SEND_TO_D2 = {"residual": ("W1_residual",), "control": ("W1_residual", "W1_holds")}
STAGE_B_DUE = ("W1_residual", "W1_holds")
FILES = ("checks/dummy/check_dummy_s5_19_v2_determinism_check.py",
         "checks/dummy/check_dummy_s5_19_v2_determinism_check.sh") + rc.FILES


def sources() -> dict[str, str]:
    names = list(FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in dict.fromkeys(names)}


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


# ---- the determinism setting -------------------------------------------------------------------------------


def actual_config() -> dict[str, Any]:
    """Read back from torch and the environment; nothing is inferred from "not set" (report 91.3)."""
    import torch

    return {"cudnn_enabled": bool(torch.backends.cudnn.enabled),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def requested(variant: str) -> dict[str, Any]:
    want = {"cudnn_deterministic": True, "cudnn_benchmark": False}
    if variant == "D2":
        want.update(deterministic_algorithms=True, deterministic_warn_only=False, CUBLAS_WORKSPACE_CONFIG=CUBLAS_CONFIG)
    else:
        want.update(deterministic_algorithms=False, CUBLAS_WORKSPACE_CONFIG=None)
    return want


def apply_variant(variant: str) -> dict[str, Any]:
    """Applies the variant in this process and checks that the read-back values are the requested ones."""
    import torch

    if variant not in VARIANTS:
        raise SystemExit(f"{VARIANT_ENV} must be one of {VARIANTS}")
    before = actual_config()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if variant == "D2":
        torch.use_deterministic_algorithms(True, warn_only=False)
    want = requested(variant)
    after = actual_config()
    mismatched = sorted(k for k, v in want.items() if after.get(k) != v)
    if mismatched:
        raise RuntimeError(f"determinism setting not in effect: {mismatched}")
    return {"variant": variant, "requested": want, "before_apply": before, "at_start": after}


# ---- gradient hashes of every pass (report 90.2) ------------------------------------------------------------


def hash_grads(grads) -> dict[str, str | None]:
    return {name: None if g is None else rc.tensor_sha256(g)["sha256"] for name, g in grads.items()}


def hashing_run_trial(log: list):
    """Hashes the gradient of every pass as soon as that pass is done (report 97.2-A-R2). dm.run_trial checks each
    pass with dm.check_finite right after computing it; that check is wrapped (module attribute, looked up at call
    time) so that a pass found finite is hashed and registered at once, with its mode, side, order and the count of
    completed passes. A trial stopped by OOM / exception / non-finite keeps the passes done before it and names the
    pass in progress; nothing missing is reported as completed. The trial order, the finiteness check and every
    number used by the reference check are unchanged. Returns a function that restores both originals."""
    original_trial, original_finite = dm.run_trial, dm.check_finite
    active: dict[str, Any] = {}

    def finite_then_hash(grads, where):
        entry = active.get("entry")
        if entry is None:                        # not inside a W trial (e.g. T3): unchanged
            return original_finite(grads, where)
        index = len(entry["passes"])
        side = dm.ORDER[index] if index < len(dm.ORDER) else None
        record: dict[str, Any] = {"pass": index + 1, "side": side, "where": where, "state": "checking",
                                  "side_matches": side is not None and where.endswith(f"({side})")}
        entry["passes"].append(record)
        try:
            original_finite(grads, where)
        except BaseException as error:
            record.update(state="non_finite" if isinstance(error, dm.NonFiniteGradient) else "exception")
            raise
        record.update(state="completed", hashes=hash_grads(grads))
        entry["completed_passes"] = index + 1

    def recorded(ctx, q_path, progress):
        entry: dict[str, Any] = {"mode": progress.get("mode"), "state": "started", "order": list(dm.ORDER),
                                 "passes": [], "completed_passes": 0}
        log.append(entry)                        # registered before the first pass
        active["entry"] = entry
        try:
            rs, qs = original_trial(ctx, q_path, progress)
        except BaseException as error:
            entry.update(state="stopped", error=f"{type(error).__name__}: {error}"[:300],
                         pass_in_progress=entry["completed_passes"] + 1)
            raise
        finally:
            active.pop("entry", None)
        complete = entry["completed_passes"] == len(dm.ORDER) and all(
            r["state"] == "completed" and r["side_matches"] for r in entry["passes"]) and (
            len(rs), len(qs)) == (dm.ORDER.count("R"), dm.ORDER.count("Q"))
        entry["state"] = "completed" if complete else "incomplete"
        return rs, qs

    dm.run_trial, dm.check_finite = recorded, finite_then_hash

    def restore():
        dm.run_trial, dm.check_finite = original_trial, original_finite
    return restore


def not_identical(passes: list) -> list[str]:
    if not passes:
        return []
    return sorted(name for name in passes[0] if len({p.get(name) for p in passes}) > 1)


def hashes_complete(log: list) -> bool:
    return sorted(str(e.get("mode")) for e in log) == ["production", "reference"] and all(
        e.get("state") == "completed" for e in log)


def hash_summary(log: list) -> dict[str, Any]:
    out = {}
    for entry in log:
        done = [r for r in entry["passes"] if r.get("state") == "completed"]
        row: dict[str, Any] = {"state": entry.get("state"), "completed_passes": entry.get("completed_passes"),
                               "pass_in_progress": entry.get("pass_in_progress")}
        if entry.get("state") == "completed":
            row.update(R_parameters_not_identical=not_identical([r["hashes"] for r in done if r["side"] == "R"]),
                       Q_parameters_not_identical=not_identical([r["hashes"] for r in done if r["side"] == "Q"]))
        out[str(entry.get("mode"))] = row
    return out


# ---- classification and routing (report 92.2 / 94.2) --------------------------------------------------------

REQUIRED_STAGES = ("setup", "U2_U3", "W")
EXCEPTION_STATES = ("exception", "oom", "non_finite", "started")
PREREQUISITE_STATES = ("gate_not_met", "unverified_op_used")


def classify(line: Any) -> dict[str, str]:
    """One state per setting line, in the approved order (report 92.2 / 97.2-A-R1): every stage, final_sync
    included, is checked for a prerequisite stop and then for an exception before W2 / W1 are looked at."""
    if not isinstance(line, dict):
        return {"state": "exception", "reason": "no record"}
    state = line.get("state")
    values = line.get("values") or {}
    if state == "not_sent_d1_routing":
        return {"state": "not_sent", "reason": "not sent by the D1 routing"}
    if state in ("exception", "not_standard_json"):
        return {"state": "exception", "reason": "; ".join(line.get("reasons") or [])[:200]}
    if state == "not_run_u0_gate":
        return {"state": "prerequisite_not_met", "reason": "U0 gate not met"}
    if (line.get("determinism") or {}).get("config_unchanged") is not True:
        return {"state": "prerequisite_not_met", "reason": "determinism setting changed or not recorded"}
    stages = values.get("stages") or {}
    states = {name: (stages.get(name) or {}).get("state") for name in REQUIRED_STAGES + ("final_sync",)}
    w_reason = (stages.get("W") or {}).get("reason") or ""
    w_measured_stop = states["W"] == "gate_not_met" and w_reason.startswith(("W1:", "W2:"))
    for name in REQUIRED_STAGES:                                       # 1. prerequisite stops
        if states[name] in PREREQUISITE_STATES and not (name == "W" and w_measured_stop):
            reason = (stages.get(name) or {}).get("reason", "")
            return {"state": "prerequisite_not_met", "reason": f"{name}: {states[name]}: {reason}"[:200]}
    for name, st in states.items():                                    # 2. exceptions anywhere, final_sync too
        if st in EXCEPTION_STATES:
            reason = (stages.get(name) or {}).get("reason", "")
            return {"state": "exception", "reason": f"{name}: {st}: {reason}"[:200]}
    for name in REQUIRED_STAGES + ("final_sync",):                     # 3. nothing missing
        if states[name] is None or states[name] == "not_run":
            return {"state": "prerequisite_not_met", "reason": f"{name}: {states[name] or 'not recorded'}"}
    if states["final_sync"] != "completed":
        return {"state": "exception", "reason": f"final_sync: {states['final_sync']}"}
    if not hashes_complete(line.get("W_gradient_hashes") or []):
        return {"state": "prerequisite_not_met", "reason": "gradient hashes of W incomplete"}
    if w_measured_stop:                                                # 4. W2, then W1
        if values.get("W2_met") is not True:
            return {"state": "W2_not_met", "reason": "W2 not met"}
        if values.get("W1_reference_repeats_exactly_equal") is False:
            return {"state": "W1_residual", "reason": "W1 not met, W2 met"}
        return {"state": "prerequisite_not_met", "reason": "W stopped without a W1 / W2 record"}
    if states["W"] == "completed" and values.get("W1_reference_repeats_exactly_equal") is True \
            and values.get("W2_met") is True:
        return {"state": "W1_holds", "reason": ""}
    return {"state": "prerequisite_not_met", "reason": f"W: {states['W']} without W1 and W2 met"}


def sent_to_d2(setting: str, d1_state: str) -> bool:
    return d1_state in SEND_TO_D2["control" if setting == CONTROL_SETTING else "residual"]


def d1_routing() -> dict[str, Any]:
    """The D1 run named by S5_19_D1_RUN_DIR, read back and checked as a whole before any routing (report
    97.2-A-R3): one run ID ending in _D1 on every line, every target once, U0 first, invocations consistent with the
    lines (range, target, exit code), valid / state, the U0 gate each setting used, the read-back D1 setting the same
    in every process, and the saved classification equal to the recomputed one. Exit codes alone are never used. Any
    problem makes the routing invalid: nothing is sent."""
    path = os.environ.get(D1_RUN_ENV)
    if not path:
        return {"valid": False, "reason": f"{D1_RUN_ENV} is not set", "settings": {}}
    records, invocations = Path(path) / "records.jsonl", Path(path) / "invocations.jsonl"
    lines, _ = vc.read_lines(records)
    first = lines[0] if lines and isinstance(lines[0], dict) else {}
    d1_run_id = first.get("run_id")
    checked = check_records(records, invocations, run_id=d1_run_id, variant="D1")
    problems = list(checked["problems"])
    if not (isinstance(d1_run_id, str) and d1_run_id.endswith("_D1")):
        problems.append("run_id_not_D1")
    valid = not problems and checked["complete"]
    settings = {setting: {**checked["states"][setting],
                          "sent": valid and sent_to_d2(setting, checked["states"][setting]["state"])}
                for setting in SETTINGS}
    return {"valid": valid, "run_dir": str(path), "run_id": d1_run_id, "records_sha256": file_sha256(records),
            "invocations_sha256": file_sha256(invocations), "u0_gate_met": checked["u0_met"],
            "problems": problems[:20], "missing": checked["missing"], "settings": settings}


# ---- one process ---------------------------------------------------------------------------------------------


def mode_run(target: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    variant = os.environ.get(VARIANT_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    if target not in TARGETS:
        raise SystemExit(f"{target} is not a determinism-check target")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": target, "status": "diagnostic",
                            "reasons": [], "valid": False, "state": "exception", "values": {},
                            "determinism": {"variant": variant}}
    restore = None
    try:
        line["source_sha256"], line["runtime"] = sources(), diag._runtime()
        line["determinism"] = apply_variant(variant)
        if target == "U0":
            rc.u0(line)
        else:
            if variant == "D2":
                routing = d1_routing()
                line["d1_routing"] = {k: v for k, v in routing.items() if k != "settings"}
                line["d1_routing"]["setting"] = (routing.get("settings") or {}).get(target)
                if not (routing["valid"] and routing["settings"][target]["sent"]):
                    line["state"] = "not_sent_d1_routing"
                    raise _NotSent()
            log: list = []
            line["W_gradient_hashes"] = log
            restore = hashing_run_trial(log)
            try:
                rc.setting_run(target, line, rc.u0_gate(run_id, schema=SCHEMA), through="W")
            finally:
                restore()
                restore = None
            line["W_hash_summary"] = hash_summary(log)
        line["determinism"]["after"] = actual_config()
        line["determinism"]["config_unchanged"] = line["determinism"]["after"] == line["determinism"]["at_start"]
        if not line["determinism"]["config_unchanged"]:
            line.update(valid=False, state="determinism_config_changed")
        if target != "U0":
            line["stage_a"] = classify(line)
    except _NotSent:
        line["valid"] = False
        line["stage_a"] = {"state": "not_sent", "reason": "D1 routing"}
    except BaseException as error:  # noqa: BLE001 - keep what was obtained
        line["valid"], line["state"] = False, "exception"
        line["reasons"] = [f"{type(error).__name__}: {error}"[:300]]
        try:
            line["values"]["traceback"] = traceback.format_exc()[-3000:]
            line["stage_a"] = {"state": "exception", "reason": line["reasons"][0]}
        except Exception:  # noqa: BLE001
            pass
    finally:
        if restore is not None:
            restore()
    try:
        text = json.dumps(line, sort_keys=True, allow_nan=False, default=str)
    except ValueError as error:
        text = json.dumps({**{k: line[k] for k in ("schema", "run_id", "target", "status")}, "valid": False,
                           "state": "not_standard_json", "reasons": [str(error)[:300]]}, sort_keys=True)
    saved = json.loads(text)
    stream.write(text + "\n")
    stream.close()
    return 0 if saved.get("valid") is True and saved.get("state") == "completed" else 3


class _NotSent(Exception):
    """D2: the setting is not sent by the D1 routing (recorded, not an error)."""


# ---- summary -------------------------------------------------------------------------------------------------


def previous_correspondence(good: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Same capture window and the same captured op inputs as the reference-check run 20261027T010530Z (report
    90.2: the gradients of that run were not saved, so only this and the distances can be compared)."""
    path = os.environ.get(PREVIOUS_RUN_ENV)
    if not path:
        return {"valid": False, "reason": f"{PREVIOUS_RUN_ENV} is not set"}
    records = Path(path) / "records.jsonl"
    lines, problems = vc.read_lines(records)
    previous = {line.get("target"): line for line in lines if isinstance(line, dict)}
    out: dict[str, Any] = {"run_dir": str(path), "records_sha256": file_sha256(records), "problems": problems[:5],
                           "settings": {}}
    for setting in SETTINGS:
        now, then = (good.get(setting) or {}).get("values") or {}, (previous.get(setting) or {}).get("values") or {}
        if not now.get("U2_U3") or not then.get("U2_U3"):
            out["settings"][setting] = {"compared": False}
            continue
        inputs = lambda v: {k: [r.get("inputs") for r in rows] for k, rows in v["U2_U3"]["ops"].items()}  # noqa: E731
        out["settings"][setting] = {
            "compared": True,
            "capture_window_equal": (now.get("capture_window") or {}).get("sha256")
            == (then.get("capture_window") or {}).get("sha256"),
            "captured_inputs_equal": inputs(now) == inputs(then),
            "identity_valid_both": (now.get("v2_identity") or {}).get("valid") is True
            and (then.get("v2_identity") or {}).get("valid") is True}
    return out


def whole_w_max(mode: dict[str, Any] | None) -> float | None:
    w = (((mode or {}).get("distances") or {}).get("units") or {}).get("whole", {}).get("w") or []
    finite = [x for x in w if x is not None]
    return max(finite) if finite and len(finite) == len(w) else None


def check_records(records: Path, invocations: Path, *, run_id: str | None, variant: str | None) -> dict[str, Any]:
    """The record checks shared by the summary and the D2 routing (report 97.2-A-R3)."""
    lines, problems = vc.read_lines(records)
    calls, call_problems = vc.read_lines(invocations)
    problems = list(problems) + [f"invocations:{p}" for p in call_problems]
    good: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            problems.append(f"line{number}:not_an_object")
            continue
        target = line.get("target")
        if not (isinstance(target, str) and target in TARGETS):
            problems.append(f"line{number}:target_invalid")
        elif target in good:
            problems.append(f"line{number}:duplicated")
        else:
            good[target] = line
        for key, want in (("schema", SCHEMA), ("run_id", run_id), ("status", "diagnostic")):
            if line.get(key) != want:
                problems.append(f"line{number}:{key}")
        if (line.get("determinism") or {}).get("variant") != variant:
            problems.append(f"line{number}:variant")
        if type(line.get("valid")) is not bool or line["valid"] != (line.get("state") == "completed"):
            problems.append(f"line{number}:valid_state")
    if not lines or not (isinstance(lines[0], dict) and lines[0].get("target") == "U0"):
        problems.append("line1:not_U0")
    covered = 0
    for number, call in enumerate(calls, start=1):
        where = f"invocation{number}"
        if not isinstance(call, dict) or any(type(call.get(k)) is not int for k in ("line_start", "line_end",
                                                                                    "exit_code")):
            problems.append(f"{where}:malformed")
            continue
        start, end = call["line_start"], call["line_end"]
        if start != covered or end != start + 1 or end > len(lines):
            problems.append(f"{where}:line_range")
            covered = max(covered, end)
            continue
        covered = end
        line = lines[start]
        if not (isinstance(call.get("target"), str) and isinstance(line, dict) and line.get("target") == call["target"]):
            problems.append(f"{where}:target")
        elif call["exit_code"] != (0 if line.get("valid") is True and line.get("state") == "completed" else 3):
            problems.append(f"{where}:exit_code")
    if covered != len(lines):
        problems.append("lines_outside_any_invocation")
    # The same determinism setting, read back, in every process (U0 included; report 91.3), and the requested one.
    configs = {t: (l.get("determinism") or {}).get("at_start") for t, l in good.items()}
    if len({json.dumps(c, sort_keys=True) for c in configs.values()}) > 1:
        problems.append("determinism_config_differs_between_processes")
    if variant in VARIANTS:
        want = requested(variant)
        if any(not isinstance(c, dict) or any(c.get(k) != v for k, v in want.items()) for c in configs.values()):
            problems.append("determinism_config_not_the_requested_one")
    # The U0 gate each setting used must be the one its U0 line gives.
    u0_line = good.get("U0")
    u0_met = bool(u0_line) and u0_line.get("valid") is True and u0_line.get("state") == "completed" and (
        (u0_line.get("values") or {}).get("candidate_conditions_met") is True) and sorted(
        (u0_line.get("values") or {}).get("unit_verified_ops") or []) == sorted(rc.OPS)
    for target, line in good.items():
        if target == "U0" or line.get("state") in ("exception", "not_standard_json", "not_sent_d1_routing"):
            continue
        gate = (line.get("values") or {}).get("u0_gate") or {}
        if gate.get("met") is not u0_met or (u0_met and gate.get("line_sha256") != rc.line_sha256(u0_line)):
            problems.append(f"{target}:u0_gate_inconsistent")
    # Classification recomputed from the saved lines and compared with the saved one.
    states = {s: classify(good.get(s)) for s in SETTINGS}
    for s in SETTINGS:
        saved = (good.get(s) or {}).get("stage_a") or {}
        if s in good and states[s]["state"] != "not_sent" and saved.get("state") != states[s]["state"]:
            problems.append(f"{s}:stage_a_inconsistent")
    missing = [t for t in TARGETS if t not in good]
    return {"lines": lines, "good": good, "problems": problems, "missing": missing, "complete": not missing,
            "configs": configs, "u0_met": u0_met, "states": states}


def mode_summarize(records: Path, invocations: Path) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    variant = os.environ.get(VARIANT_ENV)
    checked = check_records(records, invocations, run_id=run_id, variant=variant)
    lines, good, problems = checked["lines"], checked["good"], checked["problems"]
    configs, u0_met, states = checked["configs"], checked["u0_met"], checked["states"]
    routing = d1_routing() if variant == "D2" else None
    if routing is not None:
        # Every D2 line must have read the same D1 records that this summary re-reads (report 97.2-A-R3).
        for s in SETTINGS:
            seen = (good.get(s) or {}).get("d1_routing") or {}
            for key in ("run_id", "records_sha256", "invocations_sha256"):
                if seen.get(key) != routing.get(key):
                    problems.append(f"{s}:d1_routing_{key}_differs")
            if seen.get("valid") is not routing.get("valid"):
                problems.append(f"{s}:d1_routing_validity_differs")
        if not routing.get("valid"):
            problems.append("d1_routing_invalid")
        for s in SETTINGS:
            sent = bool(routing.get("valid")) and routing["settings"][s]["sent"]
            if sent == (good.get(s, {}).get("state") == "not_sent_d1_routing"):
                problems.append(f"{s}:d1_routing_inconsistent")
        routing_usable = routing.get("valid") and not any("d1_routing" in p for p in problems)
    else:
        routing_usable = False
    collected = not problems and sorted(good) == sorted(TARGETS)
    final = {}
    for s in RESIDUAL_SETTINGS:
        if variant == "D1":
            final[s] = None if sent_to_d2(s, states[s]["state"]) else {"from": "D1", **states[s]}
        elif not routing_usable:
            final[s] = None
        elif routing["settings"][s]["sent"]:
            final[s] = {"from": "D2", **states[s]}
        else:
            final[s] = {"from": "D1", **{k: v for k, v in routing["settings"][s].items() if k != "sent"}}
    overview = {}
    for s in SETTINGS:
        line = good.get(s) or {}
        v = line.get("values") or {}
        modes = (v.get("W") or {}).get("modes") or {}
        whole_w = {m: whole_w_max(modes.get(m)) for m in ("reference", "production")}
        overview[s] = {"state": line.get("state"), "stage_a": states[s],
                       "W1": v.get("W1_reference_repeats_exactly_equal"), "W2_met": v.get("W2_met"),
                       "whole_w_max": whole_w, "hash_summary": line.get("W_hash_summary"),
                       "stages": {n: st.get("state") for n, st in (v.get("stages") or {}).items()}}
    out = {"schema": SCHEMA + "_summary", "run_id": run_id, "variant": variant, "targets": len(TARGETS),
           "received": len(lines), "missing": [t for t in TARGETS if t not in good],
           "all_targets_collected": collected, "u0_gate_met": u0_met,
           "determinism_at_start": configs.get("U0"), "states": {s: states[s]["state"] for s in SETTINGS},
           "send_to_D2": [s for s in SETTINGS if sent_to_d2(s, states[s]["state"])] if variant == "D1" else None,
           "d1_routing": None if routing is None else {**routing, "usable": routing_usable},
           "final_measurement_of_residual_settings": final,
           "stage_B_due": sorted(s for s, f in final.items() if f and f.get("state") in STAGE_B_DUE),
           "returned_to_management": sorted(s for s in SETTINGS if states[s]["state"] in STATES[:3]),
           "previous_run_correspondence": previous_correspondence(good), "overview": overview,
           "problems": problems[:50],
           "meaning": "record only; the states route D1 -> D2 -> stage B (report 92.2 / 94.2); not V2 results"}
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0 if collected else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 stage A: W under requested determinism (record only)")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("targets")
    sub.add_parser("run").add_argument("--target", required=True)
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--records", required=True)
    summarize.add_argument("--invocations", required=True)
    args = parser.parse_args(argv)
    if args.mode == "targets":
        print("\n".join(TARGETS))
        return 0
    if args.mode == "run":
        return mode_run(args.target)
    return mode_summarize(Path(args.records), Path(args.invocations))


if __name__ == "__main__":
    raise SystemExit(main())
