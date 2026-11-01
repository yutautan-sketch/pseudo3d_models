"""S5-19 D plan: exploratory probe of the S3 W2 record (report sections 100, 102-106). RECORD ONLY.

Nothing here writes into, or changes, the V2 run or any earlier verification run, and nothing here is a V2 pass /
fail, a new judgement of S3 or an adopted threshold. The S3 "W2_not_met" of run 20261027T075505Z_D1 stays as it is;
the probe runs once with a fixed number of passes and its results go back to management whatever they are. The values
come from synthetic inputs and this implementation / environment and are not generalised.

Setting: S3 (V-GRAD-4:C2-4) under the D1 setting of the determinism check (cuDNN deterministic True, benchmark False,
deterministic algorithms False, CUBLAS_WORKSPACE_CONFIG unset; read back and recorded). The reference check's gates run
first (U0 line, identity with the V2 run, U2_U3 with the op checks incl. the rounded-product variant, forward kept).

Trials, in this fixed order, each the existing R,Q,R,Q,R,Q,R,R (48 passes in all; report 105.3 / 106.4):
    P1 P2 P3 P4   production mode
    REF           reference mode, default (exact products)
    REF_ROUNDED   reference mode, rounded_product=True (three_interpolate products rounded to float32 as in production;
                  the additions stay the reference's fixed order in float64)
Every pass is hashed per parameter as soon as it is done. Premise (report 105.3, S3-R4): REF and REF_ROUNDED each
repeat exactly (all parameters, R x5 and Q x3); REF is also compared with the reference hashes of the D1 run. If the
premise does not hold, the distances are still recorded but not interpreted, and the stage is "gate_not_met".

Distances (report 105.3, S3-R2), per unit (every module group and the whole family) and path (R, Q), in float64:
    c                 the production centroid (mean of P1-P4: R 20 passes, Q 12)
    absolute          ||a - b||_2 over the unit's parameters
    normalised        ||a - b||_2 / ||c||_2 (||c|| = 0: 0 when the difference is 0, else null)
    production -> c, REF -> c, REF_ROUNDED -> c, REF <-> REF_ROUNDED, production pairs, REF / REF_ROUNDED vs each
    production pass. A parameter whose gradient is None in every compared tensor is excluded and listed; None in some
    but not all, or a shape mismatch, makes the unit "structural" (no number). The existing W2 (dm.distance, which
    excludes a pair where both sides are None) is recomputed unchanged per production trial in a separate field;
    the four values share REF and are exploratory, not independent tests.
Numbers and readings are kept apart (report 108.2-SP-R1 / SP-R2). Each unit records where REF -> c and
REF_ROUNDED -> c fall against the production -> c range (below_range / within_range / above_range; within means
min <= d <= max, ends included). Readings are made afterwards from the saved line, and only when the S3 stages
(setup, U2_U3, probe, final_sync) completed, the setting stayed unchanged, the premise held and every unit / W2 row
finished; otherwise "not_interpreted" with the reasons, in the record and in the summary. Readings (auxiliary only,
never a cause or a judgement): within_range "consistent with sampling variation"; above_range "auxiliary
observation of a systematic offset"; below_range is not read as an offset; REF above the range with REF_ROUNDED
closer "supports product rounding as a contributing candidate". c includes each production pass itself
(self-inclusion makes production -> c small) and the samples are finite; both limits are stated in the record. The
distances and W2 rows are written unit by unit into places registered beforehand (SP-R3, SP-R3a). The
comparison with the D1 run is made only after the D1 records pass their own checks (SP-R4).

    CONFIRM_S5_19_V2_S3_PROBE=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      S5_19_D1_RUN_DIR=../.tmp/s5_19_verify/v2_determinism_check/20261027T075505Z_D1 \\
      bash checks/dummy/check_dummy_s5_19_v2_s3_w2_probe.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v2_design_measure as dm  # noqa: E402  (accepted: run_trial, units)
import check_dummy_s5_19_v2_determinism_check as dc  # noqa: E402  (accepted: D1 setting, per-pass hashes)
import check_dummy_s5_19_v2_noise_diag as diag  # noqa: E402  (accepted: runtime, relative)
import check_dummy_s5_19_v2_reference_check as rc  # noqa: E402  (accepted: U0, setting_run, gate, w2)
import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_s3_w2_probe_v1"
RUN_ID_ENV = "S5_19_S3_PROBE_RUN_ID"
D1_RUN_ENV = "S5_19_D1_RUN_DIR"
SETTING = "S3"
TARGETS = ("U0", SETTING)
VARIANT = "D1"
TRIALS = (("P1", "production", False), ("P2", "production", False), ("P3", "production", False),
          ("P4", "production", False), ("REF", "reference", False), ("REF_ROUNDED", "reference", True))
FOCUS_UNIT = "decoder_FP3"
FILES = ("checks/dummy/check_dummy_s5_19_v2_s3_w2_probe.py",
         "checks/dummy/check_dummy_s5_19_v2_s3_w2_probe.sh") + dc.FILES
LIMITS = ("the production centroid includes each production pass itself, so production -> centroid tends to be "
          "smaller than reference -> centroid (self-inclusion)",
          "R has 20 and Q 12 production passes: the range ends depend on the sample (finite samples)",
          "REF_ROUNDED rounds only the three_interpolate products; its additions are not production's",
          "readings are auxiliary observations, not causes, and no judgement of S3 changes")


def sources() -> dict[str, str]:
    names = list(FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in dict.fromkeys(names)}


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


# ---- distances -----------------------------------------------------------------------------------------------


def unit_members(grads_list: list, members: list[str]) -> dict[str, Any]:
    """Which members enter a unit's distances (report 106.4): None in every tensor -> excluded; None in some, or
    shapes that differ -> structural."""
    excluded, structural = [], []
    for name in members:
        values = [g.get(name) for g in grads_list]
        nones = sum(v is None for v in values)
        if nones == len(values):
            excluded.append(name)
        elif nones or len({tuple(v.shape) for v in values}) > 1:
            structural.append(name)
    used = [n for n in members if n not in excluded and n not in structural]
    return {"used": used, "excluded_all_none": excluded, "structural": structural}


def centroid(grads_list: list, names: list[str]) -> dict[str, Any]:
    return {n: sum(g[n].double() for g in grads_list) / len(grads_list) for n in names}


def abs_l2(a: dict, b: dict, names: list[str]) -> float:
    return math.sqrt(math.fsum(float((a[n].double() - b[n].double()).pow(2).sum()) for n in names))


def norm_l2(a: dict, names: list[str]) -> float:
    return math.sqrt(math.fsum(float(a[n].double().pow(2).sum()) for n in names))


def pair(a: dict, b: dict, names: list[str], c_norm: float) -> dict[str, Any]:
    d = abs_l2(a, b, names)
    return {"absolute": d, "normalised": diag.relative(d, c_norm)["value"]}


def stats(values: list) -> dict[str, Any]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return {"n": len(values), "defined": len(finite), "min": min(finite) if finite else None,
            "median": statistics.median(finite) if finite else None, "max": max(finite) if finite else None}


def range_position(value: float, low: float, high: float) -> str:
    """Against the production -> centroid range, ends included (report 108.2-SP-R2)."""
    return "below_range" if value < low else ("above_range" if value > high else "within_range")


def analyse_path(prod: list, ref: list, rounded: list, units: dict[str, list[str]], out: dict[str, Any],
                 progress: dict[str, Any], path: str) -> None:
    """Writes each unit into `out` (registered by the caller) as soon as it is done (report 108.2-SP-R3); the unit in
    progress is marked "started", so a later failure keeps the finished units and names the unfinished one. Only
    numbers and their range positions are recorded here; readings are made later, and only when every condition
    holds (SP-R1)."""
    for unit, members in units.items():
        progress.update(stage="probe", part="distances", path=path, unit=unit)
        row: dict[str, Any] = {"state": "started", "members": len(members)}
        out[unit] = row
        sel = unit_members(prod + ref + rounded, members)
        row.update({k: v for k, v in sel.items() if k != "used"}, used=len(sel["used"]))
        if sel["structural"] or not sel["used"]:
            row["state"] = "structural" if sel["structural"] else "no_parameters"
            continue
        names = sel["used"]
        c = centroid(prod, names)
        c_norm = norm_l2(c, names)
        to_c = [pair(g, c, names, c_norm) for g in prod]
        prod_pairs = [pair(prod[i], prod[j], names, c_norm) for i in range(len(prod)) for j in range(i + 1, len(prod))]
        ref_c, rnd_c = pair(ref[0], c, names, c_norm), pair(rounded[0], c, names, c_norm)
        ref_vs = [pair(ref[0], g, names, c_norm) for g in prod]
        rnd_vs = [pair(rounded[0], g, names, c_norm) for g in prod]
        low, high = min(d["absolute"] for d in to_c), max(d["absolute"] for d in to_c)
        row.update(
            centroid_norm=c_norm,
            production_to_centroid={"absolute": [d["absolute"] for d in to_c],
                                    "normalised": [d["normalised"] for d in to_c],
                                    "absolute_stats": stats([d["absolute"] for d in to_c])},
            production_pairs={"absolute_stats": stats([d["absolute"] for d in prod_pairs]),
                              "normalised_stats": stats([d["normalised"] for d in prod_pairs])},
            ref_to_centroid=ref_c, ref_rounded_to_centroid=rnd_c,
            ref_vs_ref_rounded=pair(ref[0], rounded[0], names, c_norm),
            ref_vs_production={"absolute_stats": stats([d["absolute"] for d in ref_vs]),
                               "normalised_stats": stats([d["normalised"] for d in ref_vs])},
            ref_rounded_vs_production={"absolute_stats": stats([d["absolute"] for d in rnd_vs]),
                                       "normalised_stats": stats([d["normalised"] for d in rnd_vs])},
            positions={"range": {"min": low, "max": high, "definition": "within_range: min <= d <= max (absolute "
                                                                         "distance to the centroid, ends included)"},
                       "ref": range_position(ref_c["absolute"], low, high),
                       "ref_rounded": range_position(rnd_c["absolute"], low, high),
                       "ref_rounded_closer_than_ref": rnd_c["absolute"] < ref_c["absolute"]},
            state="measured")


# ---- readings, only when every condition holds (report 108.2-SP-R1 / SP-R2) ---------------------------------

READING = {"within_range": "consistent_with_sampling_variation",
           "above_range": "auxiliary_observation_systematic_offset",
           "below_range": "below_production_range_no_offset_reading"}


def interpret(line: dict[str, Any]) -> dict[str, Any]:
    """Readings from the saved numbers of one S3 line, or "not_interpreted" with the reasons. Conditions: the S3
    stages (setup, U2_U3, probe, final_sync) completed, the determinism setting unchanged, the premise (both reference
    variants repeat exactly, the rounded-product unit check accepted), and every distance unit of both paths and every
    W2 row finished. Recomputed in the summary from the saved line; never a cause or a judgement of S3."""
    values = line.get("values") or {}
    stages = values.get("stages") or {}
    probe = values.get("probe") or {}
    premise = probe.get("premise") or {}
    reasons = []
    for name in ("setup", "U2_U3", "probe", "final_sync"):
        if (stages.get(name) or {}).get("state") != "completed":
            reasons.append(f"stage {name}: {(stages.get(name) or {}).get('state')}")
    if (line.get("determinism") or {}).get("config_unchanged") is not True:
        reasons.append("determinism setting changed or not recorded")
    for label in ("REF", "REF_ROUNDED"):
        v = premise.get(label) or {}
        if not (v.get("trial_complete") and v.get("R_repeats_identical") and v.get("Q_repeats_identical")):
            reasons.append(f"premise {label}: repeats not identical or trial incomplete")
    if premise.get("rounded_product_unit_accepted") is not True:
        reasons.append("premise: rounded-product unit check not accepted")
    distances = probe.get("distances") or {}
    progress = probe.get("analysis_progress") or {}
    for path in ("R", "Q"):
        if progress.get(f"distances_{path}") != "completed":
            reasons.append(f"distances {path}: {progress.get(f'distances_{path}')}")
    if progress.get("w2") != "completed":
        reasons.append(f"w2: {progress.get('w2')}")
    w2_rows = probe.get("w2_per_production_trial") or {}
    for label in ("P1", "P2", "P3", "P4"):
        for path in ("R", "Q"):
            cell = (w2_rows.get(label) or {}).get(path) or {}
            done = cell.get("units") or {}
            if cell.get("state") != "completed" or any(
                    (done.get(u) or {}).get("state") in (None, "started") for u in cell.get("units_planned") or [None]):
                reasons.append(f"w2 {label} {path}: not every unit finished")
    if reasons:
        return {"state": "not_interpreted", "reasons": reasons}
    readings = {}
    for path, rows in distances.items():
        for unit, row in rows.items():
            if row.get("state") != "measured":
                readings[f"{path}:{unit}"] = {"state": row.get("state")}
                continue
            pos = row["positions"]
            readings[f"{path}:{unit}"] = {"ref": READING[pos["ref"]], "ref_position": pos["ref"],
                                          "ref_rounded_position": pos["ref_rounded"],
                                          "ref_rounded_closer_than_ref": pos["ref_rounded_closer_than_ref"],
                                          "rounding_reading": "supports_product_rounding_as_a_contributing_candidate"
                                          if pos["ref"] == "above_range" and pos["ref_rounded_closer_than_ref"]
                                          else None}
    return {"state": "interpreted", "readings": readings, "limits": list(LIMITS)}


# ---- the probe stage -----------------------------------------------------------------------------------------


def probe_stage(holder, values, progress, device) -> None:
    import s5_19_v2_reference_backward as rb

    ctx = holder["ctx"]
    record: dict[str, Any] = {"order": [t[0] for t in TRIALS], "trials": [], "limits": list(LIMITS)}
    values["probe"] = record
    ops = values.get("U2_U3", {}).get("ops", {})
    record["rounded_product_unit_acceptance"] = [r.get("acceptance", {}).get("U2_rounded_product")
                                                 for r in ops.get("three_interpolate", [])]
    log: list = []
    record["gradient_hashes"] = log
    kept: dict[str, tuple] = {}
    restore = dc.hashing_run_trial(log)
    try:
        for label, mode, rounded in TRIALS:
            progress.update(stage="probe", mode=label)
            entry = {"trial": label, "mode": mode, "rounded_product": rounded, "state": "started"}
            record["trials"].append(entry)            # registered before the trial runs
            with rb.install(mode, allowed=holder["verified"] if mode == "reference" else None,
                            rounded_product=rounded):
                rs, qs = dm.run_trial(ctx, "Q", progress)
            kept[label] = (rs, qs)
            entry["state"] = "completed"
    finally:
        restore()
    hashes = {e["mode"]: e for e in log}
    premise = {}
    for label in ("REF", "REF_ROUNDED"):
        e = hashes.get(label) or {}
        done = [p for p in e.get("passes", []) if p.get("state") == "completed"]
        premise[label] = {"trial_complete": e.get("state") == "completed",
                          "R_repeats_identical": not dc.not_identical([p["hashes"] for p in done if p["side"] == "R"]),
                          "Q_repeats_identical": not dc.not_identical([p["hashes"] for p in done if p["side"] == "Q"])}
    premise["rounded_product_unit_accepted"] = bool(record["rounded_product_unit_acceptance"]) and all(
        x is True for x in record["rounded_product_unit_acceptance"])
    premise["REF_equals_D1_reference"] = d1_reference_correspondence(hashes.get("REF"))
    record["premise"] = premise
    premise_ok = all(v["trial_complete"] and v["R_repeats_identical"] and v["Q_repeats_identical"]
                     for k, v in premise.items() if k in ("REF", "REF_ROUNDED")) \
        and premise["rounded_product_unit_accepted"]
    names = dm.family_names(kept["P1"][0][0], "all")
    units = dm.units_of(names, "all")
    progress_rec: dict[str, Any] = {"distances_R": "not_started", "distances_Q": "not_started", "w2": "not_started"}
    record["analysis_progress"] = progress_rec
    record["distances"] = {"R": {}, "Q": {}}            # registered before any unit is computed (SP-R3)
    record["w2_per_production_trial"] = {}
    record["w2_note"] = ("existing definition (dm.distance excludes a parameter where both sides are None); the four "
                         "share REF and are exploratory, not independent tests")
    for side, path in ((0, "R"), (1, "Q")):
        progress_rec[f"distances_{path}"] = "started"
        prod = [g for label in ("P1", "P2", "P3", "P4") for g in kept[label][side]]
        analyse_path(prod, kept["REF"][side], kept["REF_ROUNDED"][side], units, record["distances"][path], progress,
                     path)
        progress_rec[f"distances_{path}"] = "completed"
    # The existing W2, unchanged (rc.w2_unit = one unit of rc.w2: dm.distance, REF's first pass as reference), once
    # per production trial, stored unit by unit (report 110.3-SP-R3a): each unit is registered as "started" in the
    # place of its trial / path before it is computed and replaced by its row when done, and the trial / path keeps
    # its own state, so a failure leaves the finished units, the unit in progress and the units not reached apart.
    progress_rec["w2"] = "started"
    for label in ("P1", "P2", "P3", "P4"):
        record["w2_per_production_trial"][label] = rows = {}
        for side, path in ((0, "R"), (1, "Q")):
            rows[path] = cell = {"state": "started", "units": {}, "units_planned": list(units)}
            for unit, members in units.items():
                progress.update(stage="probe", part="w2", trial=label, path=path, unit=unit)
                cell["units"][unit] = {"state": "started"}
                cell["units"][unit] = rc.w2_unit(kept["REF"][side], kept[label][side], members)
            cell["state"] = "completed"
    progress_rec["w2"] = "completed"
    record["premise_met"] = premise_ok
    if not premise_ok:
        raise rc.GateNotMet("premise not met (reference repeats / rounded-product unit acceptance): distances "
                            "recorded but not interpreted")


def d1_reference_correspondence(entry: dict[str, Any] | None) -> dict[str, Any]:
    """REF against the S3 reference-mode hashes of the D1 run (same setting, inputs and order), as a reference
    comparison only (report 108.2-SP-R4). The D1 run is first checked as a whole with the determinism check's own
    record checks (schema, one run ID ending in _D1, every target once, invocations, valid / state, settings, U0 gate,
    classification); then its S3 line must hold exactly one completed reference trial of 8 completed passes in the
    order R,Q,R,Q,R,Q,R,R, as must REF here. Anything else is compared=False with the reason."""
    path = os.environ.get(D1_RUN_ENV)
    if not path:
        return {"compared": False, "reason": f"{D1_RUN_ENV} is not set"}
    if entry is None:
        return {"compared": False, "reason": "no REF trial"}
    records, invocations = Path(path) / "records.jsonl", Path(path) / "invocations.jsonl"
    lines, _ = vc.read_lines(records)
    d1_run_id = lines[0].get("run_id") if lines and isinstance(lines[0], dict) else None
    checked = dc.check_records(records, invocations, run_id=d1_run_id, variant="D1")
    base = {"run_id": d1_run_id, "records_sha256": file_sha256(records),
            "invocations_sha256": file_sha256(invocations)}
    if checked["problems"] or checked["missing"] or not (isinstance(d1_run_id, str) and d1_run_id.endswith("_D1")):
        return {**base, "compared": False, "reason": "the D1 records do not pass the record checks",
                "problems": (checked["problems"] + [f"missing:{t}" for t in checked["missing"]])[:20]}
    s3 = checked["good"][SETTING]
    trials = [e for e in s3.get("W_gradient_hashes") or [] if e.get("mode") == "reference"]

    def shaped(e) -> bool:
        passes = e.get("passes") or []
        return e.get("state") == "completed" and len(passes) == len(dm.ORDER) and all(
            p.get("state") == "completed" and p.get("side") == side and p.get("pass") == i + 1
            for i, (p, side) in enumerate(zip(passes, dm.ORDER)))
    if len(trials) != 1 or not shaped(trials[0]):
        return {**base, "compared": False, "reason": "the D1 S3 line has no single complete reference trial"}
    if not shaped(entry):
        return {**base, "compared": False, "reason": "REF is not a complete trial of 8 passes in order"}
    now = [p["hashes"] for p in entry["passes"]]
    then = [p["hashes"] for p in trials[0]["passes"]]
    return {**base, "compared": True, "passes_equal": now == then,
            "passes_differing": [i + 1 for i, (a, b) in enumerate(zip(now, then)) if a != b]}


# ---- process modes -----------------------------------------------------------------------------------------


def mode_run(target: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    if target not in TARGETS:
        raise SystemExit(f"{target} is not a probe target")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMA, "run_id": run_id, "target": target, "status": "diagnostic",
                            "reasons": [], "valid": False, "state": "exception", "values": {},
                            "determinism": {"variant": VARIANT}}
    try:
        line["source_sha256"], line["runtime"] = sources(), diag._runtime()
        line["determinism"] = dc.apply_variant(VARIANT)          # the D1 setting in full, read back (report 106.4)
        if target == "U0":
            rc.u0(line)
        else:
            rc.setting_run(target, line, rc.u0_gate(run_id, schema=SCHEMA), through="U2_U3",
                           extra_stages=(("probe", probe_stage),))
        line["determinism"]["after"] = dc.actual_config()
        line["determinism"]["config_unchanged"] = line["determinism"]["after"] == line["determinism"]["at_start"]
        if not line["determinism"]["config_unchanged"]:
            line.update(valid=False, state="determinism_config_changed")
        if target == SETTING:
            line["interpretation"] = interpret(line)              # after final_sync and the setting check (SP-R1)
    except BaseException as error:  # noqa: BLE001 - keep what was obtained
        line["valid"], line["state"] = False, "exception"
        line["reasons"] = [f"{type(error).__name__}: {error}"[:300]]
        try:
            line["values"]["traceback"] = traceback.format_exc()[-3000:]
        except Exception:  # noqa: BLE001
            pass
    try:
        text = json.dumps(line, sort_keys=True, allow_nan=False, default=str)
    except ValueError as error:
        text = json.dumps({**{k: line[k] for k in ("schema", "run_id", "target", "status")}, "valid": False,
                           "state": "not_standard_json", "reasons": [str(error)[:300]]}, sort_keys=True)
    saved = json.loads(text)
    stream.write(text + "\n")
    stream.close()
    return 0 if saved.get("valid") is True and saved.get("state") == "completed" else 3


def mode_summarize(records: Path, invocations: Path) -> int:
    lines, problems = vc.read_lines(records)
    calls, call_problems = vc.read_lines(invocations)
    problems = list(problems) + [f"invocations:{p}" for p in call_problems]
    run_id = os.environ.get(RUN_ID_ENV)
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
        if (line.get("determinism") or {}).get("variant") != VARIANT:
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
    configs = {t: (l.get("determinism") or {}).get("at_start") for t, l in good.items()}
    want = dc.requested(VARIANT)
    if len({json.dumps(c, sort_keys=True) for c in configs.values()}) > 1:
        problems.append("determinism_config_differs_between_processes")
    if any(not isinstance(c, dict) or any(c.get(k) != v for k, v in want.items()) for c in configs.values()):
        problems.append("determinism_config_not_D1")
    u0_line = good.get("U0")
    u0_met = bool(u0_line) and u0_line.get("valid") is True and u0_line.get("state") == "completed" and (
        (u0_line.get("values") or {}).get("candidate_conditions_met") is True) and sorted(
        (u0_line.get("values") or {}).get("unit_verified_ops") or []) == sorted(rc.OPS)
    s3 = good.get(SETTING) or {}
    gate = (s3.get("values") or {}).get("u0_gate") or {}
    if s3 and s3.get("state") not in ("exception", "not_standard_json") and (
            gate.get("met") is not u0_met or (u0_met and gate.get("line_sha256") != rc.line_sha256(u0_line))):
        problems.append("S3:u0_gate_inconsistent")
    collected = not problems and sorted(good) == sorted(TARGETS)
    probe = (s3.get("values") or {}).get("probe") or {}
    # Readings recomputed from the saved line; shown only when interpreted (report 108.2-SP-R1).
    interpretation = interpret(s3) if s3 else {"state": "not_interpreted", "reasons": ["no S3 line"]}
    if s3 and s3.get("state") not in ("exception", "not_standard_json") and \
            (s3.get("interpretation") or {}).get("state") != interpretation["state"]:
        problems.append("S3:interpretation_inconsistent")
        collected = False
    focus = {path: {k: (rows.get(FOCUS_UNIT) or {}).get(k) for k in
                    ("state", "centroid_norm", "production_to_centroid", "ref_to_centroid", "ref_rounded_to_centroid",
                     "ref_vs_ref_rounded", "positions")}
             for path, rows in (probe.get("distances") or {}).items()}
    focus_readings = ({k: v for k, v in interpretation["readings"].items() if k.endswith(f":{FOCUS_UNIT}")}
                      if interpretation["state"] == "interpreted" else None)
    out = {"schema": SCHEMA + "_summary", "run_id": run_id, "targets": len(TARGETS), "received": len(lines),
           "missing": [t for t in TARGETS if t not in good], "all_targets_collected": collected,
           "u0_gate_met": u0_met, "determinism_at_start": configs.get("U0"),
           "states": {t: l.get("state") for t, l in good.items()},
           "stages": {n: st.get("state") for n, st in ((s3.get("values") or {}).get("stages") or {}).items()},
           "premise": probe.get("premise"), "analysis_progress": probe.get("analysis_progress"),
           "interpretation": {"state": interpretation["state"], "reasons": interpretation.get("reasons")},
           "focus_unit": FOCUS_UNIT, "focus_numbers": focus, "focus_readings": focus_readings,
           "w2_per_production_trial_focus": {t: {p: {"state": cell.get("state"),
                                                     "row": (cell.get("units") or {}).get(FOCUS_UNIT)}
                                                 for p, cell in v.items()}
                                             for t, v in (probe.get("w2_per_production_trial") or {}).items()},
           "limits": list(LIMITS), "problems": problems[:50],
           "meaning": "record only; exploratory readings, never a cause or a judgement; the S3 W2_not_met of run "
                      "20261027T075505Z_D1 is unchanged"}
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0 if collected else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 S3 W2 probe (record only)")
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
