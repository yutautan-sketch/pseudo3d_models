"""S5-19 S19-4e: common parts of the verification harness (V1 / V2 / V3 and A-CMP).

NOT imported by any training / inference / evaluation path. Four parts:

1. The expected-case catalog (`expected_cases`): every verification ID of the S6-4 matrix (version 8, 43 IDs)
   expanded to its conditions, fixtures and stage as in report 4.2 (with Q4: V-INF-3 in V1 and V2), plus the
   additional comparison / adoption checks A-CMP-1..12, kept apart from the 43 IDs (report 8.2, 9.3, 36.5).
   The catalog is fixed in code and its SHA-256 goes into every run record; R-3's 41 ids / 30 invocations are
   not reused.
2. Result management in the R-3 form (S4-4): one JSON line per case in results.jsonl, one line per child
   process in invocations.jsonl (expected case ids, line range, exit code), and a separate summary.json that
   reports COLLECTION (every expected case written exactly once, schema valid) apart from PASS (every required
   case passed). fail / error / inconclusive / needs_review / not_run never become pass.
3. Comparators with their own self-check (report 7.1 of the matrix): forward F (logits max abs <= 1e-5, loss
   relative <= 1e-6, reference 0 needs exactly 0), gradients G (L-1: T = min(2e-4, max(1e-5, 2 noise)),
   noise > 1e-4 inconclusive, per parameter <= 1e-3 / near-zero rule, None vs 0 mismatch, non-finite error),
   structural zero Z, final labels L (L-a / L-b / L-c -> needs_review), capacity C (margin_effective >= 10 %),
   float64 loss-equivalence (relative L2 <= 1e-12).
4. The V2 G comparison (matrix 7.1a): G-R, G-P, the detection-test classification, H1 and W2 as pure functions. L-1
   above stays for V1's CPU stub.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HARNESS = "s5_19_verify"
HARNESS_VERSION = "1"
RESULT_SCHEMA = "s5_19_verify_result_v1"
SUMMARY_SCHEMA = "s5_19_verify_summary_v1"
STATUSES = ("pass", "fail", "error", "inconclusive", "needs_review", "not_run")
RECORD_ONLY = ("V-CAP-2",)  # measured and recorded; not a numeric pass / fail gate (matrix 3.9)
EXIT_FOR_STATUS = {"pass": 0, "error": 2, "needs_review": 3, "fail": 4, "inconclusive": 5, "not_run": 6}
# The worst status of an invocation decides its exit code, in this precedence (worst first).
STATUS_PRECEDENCE = ("error", "fail", "inconclusive", "needs_review", "not_run", "pass")


def worst_status(statuses: Iterable[str]) -> str:
    present = set(statuses)
    return next((s for s in STATUS_PRECEDENCE if s in present), "pass")


def exit_code(statuses: Iterable[str]) -> int:
    return EXIT_FOR_STATUS[worst_status(statuses)]

PRESETS = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
CONTEXT = PRESETS[1:]
SEEDS = (42, 100, 200)

# ---- 1. expected cases ---------------------------------------------------------------------------------------

V1_CASES: dict[str, Sequence[str]] = {
    "V-CFG-1": PRESETS,
    "V-CFG-2": ("unknown_preset", "override_equal_value", "override_other_value", "seed_outside_range",
                "seed_bool", "experimental_heads_indivisible", "backbone_radius_same_shape",
                "backbone_nsample_same_shape", "spec_field_type", "active_hash_contains_backbone"),
    "V-KEY-1": PRESETS,
    "V-KEY-2": ("synthetic_ok", "missing_file", "hash_mismatch", "missing_key", "extra_s519_key", "shape_mismatch",
                "dtype_mismatch", "non_finite", "metadata_not_a_key", "no_random_fallback"),
    "V-INIT-1a": tuple(f"seed{s}" for s in SEEDS),
    "V-INIT-1b": tuple(f"seed{s}" for s in SEEDS),
    "V-INIT-1c": ("three_seeds",),
    "V-INIT-2": ("reverse_build_order", "after_other_presets", "global_rng_untouched"),
    "V-INIT-3": ("tokenizer_32", "tokenizer_256", "tokenizer_512", "fusion_32", "fusion_256", "fusion_512",
                 "c2_block_packed_qkv", "conv1d_out_in_view"),
    "V-ADP-2": tuple(f"pos{k}_shapes_stub" for k in range(1, 5)),
    "V-ADP-4": tuple(f"{p}_N{n}" for p in PRESETS for n in (255, 767)),
    "V-GRAD-5": ("non_finite_input", "non_finite_logits", "non_finite_loss", "non_finite_gradient",
                 "comparator_non_finite_first"),
    "V-VID-1": PRESETS,
    "V-VID-2": tuple(PRESETS) + ("all_videos_empty",),
    "V-VID-3": CONTEXT,
    "V-VID-4": PRESETS,
    "V-VID-5": ("dataset_expansion", "empty_video_visited", "index_inconsistent"),
    "V-LOSS-1": ("C0_float64", "C1-1_float64", "C2-4_float64"),
    "V-LOSS-2": tuple(f"item{i}" for i in range(1, 11)),
    "V-LOSS-3": ("overlap_occurrences", "unsupervised_window_zero_in_graph", "large_logits_zero_term",
                 "labels_shape_refused"),
    "V-LOSS-4": ("no_step_inside_group", "clip_once_after_division"),
    "V-SMP-1": ("same_seed_all_presets", "seeds_differ", "independent_of_module_rng"),
    "V-SMP-2": ("once_per_epoch_without_replacement",),
    "V-SR-1": ("C0_continuation", "C2-4_continuation", "restart_before_first_epoch", "finalize_after_manifest",
               "finalize_after_pointer_update", "finalize_after_aux", "run_complete_then_attempt_end_missing"),
    "V-SR-3": ("structure_hash", "radius_nsample_same_shape", "contract_class_weight", "contract_k",
               "contract_lr", "contract_seed", "contract_split_identity", "optimizer_settings",
               "optimizer_maximize", "optimizer_loaded_state", "not_epoch_boundary", "epoch_record_swapped",
               "num_workers_changed", "output_dir_allowed", "verbosity_allowed", "sampler_state_types",
               "requested_seed_float", "spec_unknown_field", "experimental_refused", "checkpoint_tensor_dtype",
               "checkpoint_tensor_nan", "payload_weights_only_roundtrip", "payload_type_refusals",
               "manifest_chain_broken", "pruning_record_invalid", "current_best_pruned", "best_update_altered",
               "file_bytes_invalid", "already_complete_refused", "aux_mismatch_stops", "fixed_contract_deep_copy"),
    "V-INF-3": tuple(CONTEXT) + ("saved_window_mismatch", "dataset_window_types", "legacy_loader_refuses"),
    "V-INF-4": ("ap_tied_scores", "recall_at_fpr_all_negative_point", "dice_precision_recall_undefined",
                "pooled_vs_per_video", "macro_counts", "window_disagreement_per_video", "video_spread_mean_median",
                "no_point_with_two_votes", "strata_empty", "strata_unsupervised", "single_class_video_recall",
                "existing_aggregator_parity", "empty_video_record", "remote_fp_classes", "fp_class_sum",
                "unclassifiable_rate_zero_fp", "diagnose_s519_labels", "diagnose_s519_alias_refused",
                "diagnose_s519_inventory"),
    "V-INF-5": ("tie_0_5_background", "femur_slightly_larger", "background_slightly_larger"),
    "V-PROV-1": ("new_start", "resume", "evaluation_generation"),
    "V-STOP-1": ("construction_invalid", "small_window_codes", "position_invalid", "region_state_invalid",
                 "config_codes", "init_artifact_codes", "resume_codes", "record_codes", "resource_stops",
                 "legacy_guard_markers"),
}

V2_CASES: dict[str, Sequence[str]] = {
    "V-INIT-4": CONTEXT,
    "V-ADP-1": ("C0",),
    "V-ADP-2": CONTEXT,
    "V-ADP-3": ("C1-3", "C2-3", "C1-4", "C2-4"),
    "V-ADP-4": tuple(f"{p}_N768" for p in PRESETS),
    "V-ADP-5": ("C1-4", "C2-4"),
    "V-GRAD-1": CONTEXT,
    "V-GRAD-2": CONTEXT,
    "V-GRAD-3": ("C1-4", "C2-4"),
    "V-GRAD-4": PRESETS,
    "V-GRAD-5": ("gpu_non_finite",),
    "V-VID-1": PRESETS,
    "V-VID-3": CONTEXT,
    "V-VID-4": PRESETS,
    "V-SR-2": PRESETS,
    "V-INF-1": ("C0",),
    "V-INF-3": CONTEXT,
    "V-CAP-1": PRESETS,
    "V-CAP-2": PRESETS,
}

V3_CASES: dict[str, Sequence[str]] = {
    "V-KEY-2": ("real_initial_artifact",),
    "V-INF-2": ("m_min", "m_median", "m_max"),
}

ACMP_CASES: dict[str, Sequence[str]] = {
    "A-CMP-1": ("ap_0_005_boundary", "recall_0_01_boundary", "ap_floor_boundary", "dice_floor_boundary",
                "frame_floor_boundary", "remote_fp_1_05_boundary", "geometry_0_05_boundary", "q_0_0025_boundary",
                "unrounded_values"),
    "A-CMP-2": ("same_seed_mean", "two_of_three_epochs", "other_epoch_floor", "seed_period_floor",
                "2a_one_positive_seed", "2b_two_positive_seeds", "2c_zero_is_not_positive", "2d_unrounded_positive",
                "2e_all_positive_mean_short"),
    "A-CMP-3": ("median_and_majority", "ties_not_wins", "eighteen_needs_ten", "common_set_exclusions"),
    "A-CMP-4": ("two_levels_required",),
    "A-CMP-5": ("pooled_dice", "macro_dice_common_set", "point_recall", "tp0_mean_and_per_seed", "frame_presence",
                "remote_fp", "remote_fp_c0_zero", "geometry_lost_fails", "geometry_seed_order_invariant",
                "required_undefined_with_other_failure", "point_precision_report_only"),
    "A-CMP-6": ("missing_run", "partial_epochs", "missing_fixed_epoch", "missing_geometry", "geometry_input_failure",
                "geometry_suspended", "no_final_winner"),
    "A-CMP-7": ("three_consecutive", "onset_first", "both_observed_3_earlier", "candidate_only_observed",
                "c0_only_observed", "neither_observed", "final_pending_with_formal_ranking"),
    "A-CMP-8": ("q_nine_points", "same_level_not_chained", "fewest_parameters", "condition_number"),
    "A-CMP-9": ("c2_extra_effect", "c2_not_satisfied_prefers_c1", "c2_undetermined_vs_c1", "no_adoptable_c1"),
    "A-CMP-10": ("held_blocks_final", "none_keeps_c0"),
    "A-CMP-11": ("aux_best_max", "aux_best_earliest_tie", "aux_best_no_fallback"),
    "A-CMP-12": ("identity_mismatch", "checkpoint_hash_binding", "run_complete_boundary", "shared_has_no_private",
                 "seed_stats_and_distributions", "ranking_status_fields"),
}

STAGES = {"V1": V1_CASES, "V2": V2_CASES, "V3": V3_CASES, "ACMP": ACMP_CASES}


def expected_cases(stage: str) -> list[str]:
    """Case ids `<ID>:<condition>` of one stage, in a fixed order."""
    return [f"{vid}:{condition}" for vid, conditions in STAGES[stage].items() for condition in conditions]


def catalog_sha256() -> str:
    payload = json.dumps({stage: {k: list(v) for k, v in cases.items()} for stage, cases in STAGES.items()},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def covered_verification_ids() -> set[str]:
    """The 43 matrix IDs must all appear (A-CMP excluded); checked by the self-check."""
    return {vid for stage in ("V1", "V2", "V3") for vid in STAGES[stage]}


MATRIX_IDS = frozenset({
    "V-CFG-1", "V-CFG-2", "V-KEY-1", "V-KEY-2", "V-INIT-1a", "V-INIT-1b", "V-INIT-1c", "V-INIT-2", "V-INIT-3",
    "V-INIT-4", "V-ADP-1", "V-ADP-2", "V-ADP-3", "V-ADP-4", "V-ADP-5", "V-GRAD-1", "V-GRAD-2", "V-GRAD-3",
    "V-GRAD-4", "V-GRAD-5", "V-VID-1", "V-VID-2", "V-VID-3", "V-VID-4", "V-VID-5", "V-LOSS-1", "V-LOSS-2",
    "V-LOSS-3", "V-LOSS-4", "V-SMP-1", "V-SMP-2", "V-SR-1", "V-SR-2", "V-SR-3", "V-INF-1", "V-INF-2", "V-INF-3",
    "V-INF-4", "V-INF-5", "V-CAP-1", "V-CAP-2", "V-PROV-1", "V-STOP-1",
})

# ---- 2. records, validation, summary --------------------------------------------------------------------------


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# A case without a fixture file declares it explicitly; a missing key or None is an error, not "not applicable".
FIXTURE_NOT_APPLICABLE = "not_applicable"


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def make_record(*, run_id: str, stage: str, case_id: str, status: str, sources: Mapping[str, str],
                fixture_sha256: str, runtime: Mapping[str, Any], reasons: Sequence[str] = (),
                values: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One result line. fixture_sha256 is a SHA-256 or FIXTURE_NOT_APPLICABLE (always given explicitly).
    The record must be standard JSON: a non-finite number anywhere stops here (R3), it is never written."""
    if status not in STATUSES:
        raise ValueError(f"status {status!r}")
    if not (_is_sha256(fixture_sha256) or fixture_sha256 == FIXTURE_NOT_APPLICABLE):
        raise ValueError("fixture_sha256 must be a SHA-256 or 'not_applicable'")
    record = {"schema": RESULT_SCHEMA, "harness": HARNESS, "harness_version": HARNESS_VERSION,
              "catalog_sha256": catalog_sha256(), "run_id": run_id, "stage": stage, "id": case_id,
              "verification_id": case_id.split(":", 1)[0], "status": status, "reasons": [str(r) for r in reasons],
              "values": dict(values or {}), "source_sha256": dict(sources), "fixture_sha256": fixture_sha256,
              "runtime": dict(runtime)}
    json.dumps(record, allow_nan=False)  # raises on NaN / Infinity and on non-JSON values (no default=str)
    return record


def write_record(handle, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()


def read_lines(path: Path) -> tuple[list[Any], list[str]]:
    values, problems = [], []
    if not Path(path).is_file():
        return [], [f"{Path(path).name}:missing"]
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        try:
            values.append(json.loads(line, parse_constant=_reject_constant))
        except ValueError:
            problems.append(f"line{number}:broken_json")
            values.append(None)
    return values, problems


RECORD_FIELDS = ("schema", "harness", "harness_version", "catalog_sha256", "run_id", "stage", "id",
                 "verification_id", "status", "reasons", "values", "source_sha256", "fixture_sha256", "runtime")


def validate_record(value: Any, number: int, *, run_id: str, stage: str, sources: Mapping[str, str]) -> list[str]:
    """Every required field present with its type (R2); an invalid line is reported, never raised."""
    where = f"line{number}"
    if not isinstance(value, dict):
        return [f"{where}:not_an_object"]
    problems = [f"{where}:missing_{key}" for key in RECORD_FIELDS if key not in value]
    problems += [f"{where}:unknown_field_{key}" for key in sorted(set(value) - set(RECORD_FIELDS))]
    for key, expected in (("schema", RESULT_SCHEMA), ("harness", HARNESS), ("harness_version", HARNESS_VERSION),
                          ("catalog_sha256", catalog_sha256()), ("run_id", run_id), ("stage", stage)):
        if key in value and value[key] != expected:
            problems.append(f"{where}:{key}")
    if "status" in value and value["status"] not in STATUSES:
        problems.append(f"{where}:status")
    case_id = value.get("id")
    if "id" in value and (not isinstance(case_id, str) or value.get("verification_id") != case_id.split(":", 1)[0]):
        problems.append(f"{where}:id")
    if "reasons" in value and not (isinstance(value["reasons"], list)
                                   and all(isinstance(r, str) for r in value["reasons"])):
        problems.append(f"{where}:reasons_type")
    for key in ("values", "runtime"):
        if key in value and not isinstance(value[key], dict):
            problems.append(f"{where}:{key}_type")
    if "source_sha256" in value and value["source_sha256"] != dict(sources):
        problems.append(f"{where}:source_sha256")
    if "fixture_sha256" in value and not (_is_sha256(value["fixture_sha256"])
                                          or value["fixture_sha256"] == FIXTURE_NOT_APPLICABLE):
        problems.append(f"{where}:fixture_sha256")
    return problems


def summarize(results: Path, invocations: Path, *, run_id: str, stage: str,
              sources: Mapping[str, str]) -> dict[str, Any]:
    """Collection (structure, every expected case exactly once) and pass (every required case passed) apart."""
    values, problems = read_lines(results)
    absent = sum(1 for digest in sources.values() if digest == "missing")
    if absent:
        problems.append(f"sources_missing:{absent}")   # a listed file that does not exist cannot be fixed by its hash
    valid_lines: list[bool] = []
    for number, value in enumerate(values, start=1):
        line_problems = validate_record(value, number, run_id=run_id, stage=stage, sources=sources)
        problems += line_problems
        valid_lines.append(not line_problems)
    rows: dict[str, list[dict[str, Any]]] = OrderedDict()
    invalid_ids: set[str] = set()
    for value, valid in zip(values, valid_lines):
        if isinstance(value, dict) and isinstance(value.get("id"), str):
            rows.setdefault(value["id"], []).append(value)
            if not valid:
                invalid_ids.add(value["id"])
    inv_values, inv_problems = read_lines(invocations)
    problems += [f"invocations:{p}" for p in inv_problems]
    covered = 0
    for number, inv in enumerate(inv_values, start=1):
        where = f"invocation{number}"
        if not isinstance(inv, dict):
            problems.append(f"{where}:not_an_object")
            continue
        start, end, rc, expected = inv.get("line_start"), inv.get("line_end"), inv.get("exit_code"), \
            inv.get("expected_ids")
        ints = all(type(x) is int for x in (start, end, rc))  # bool is not accepted (R2)
        if not (ints and isinstance(expected, list) and all(isinstance(e, str) for e in expected)):
            problems.append(f"{where}:malformed")
            continue
        if not 0 <= start <= end <= len(values):
            problems.append(f"{where}:line_range_invalid")
            continue
        if rc not in EXIT_FOR_STATUS.values():
            problems.append(f"{where}:unknown_exit_code")
        if start != covered:
            problems.append(f"{where}:line_range_gap_or_overlap")
        covered = end
        written = values[start:end]
        if [v.get("id") if isinstance(v, dict) else None for v in written] != expected:
            problems.append(f"{where}:ids_or_count_differ")
        statuses = [v.get("status") for v in written if isinstance(v, dict) and v.get("status") in STATUSES]
        want = exit_code(statuses)
        if rc != want:
            problems.append(f"{where}:exit_code_{rc}_inconsistent_with_lines")
    if covered != len(values):
        problems.append("lines_outside_any_invocation")
    expected = expected_cases(stage)
    missing = [c for c in expected if c not in rows]
    duplicated = sorted(c for c, r in rows.items() if len(r) > 1)
    unknown = sorted(c for c in rows if c not in expected)
    collection_complete = not (problems or missing or duplicated or unknown)
    by_status: dict[str, list[str]] = {s: [] for s in STATUSES}
    for case_id, case_rows in rows.items():
        if case_id in expected and len(case_rows) == 1 and case_id not in invalid_ids:
            by_status[case_rows[0]["status"]].append(case_id)
    required = [c for c in expected if c.split(":", 1)[0] not in RECORD_ONLY]
    all_required_pass = collection_complete and all(
        len(rows.get(c, [])) == 1 and c not in invalid_ids and rows[c][0]["status"] == "pass" for c in required)
    return {"schema": SUMMARY_SCHEMA, "harness_version": HARNESS_VERSION, "catalog_sha256": catalog_sha256(),
            "run_id": run_id, "stage": stage, "expected_cases": len(expected), "received_cases": len(rows),
            "collection_complete": collection_complete, "all_required_pass": all_required_pass,
            "missing": missing, "duplicated": duplicated, "unknown": unknown, "invalid_lines": sorted(invalid_ids),
            "status_counts": {s: len(v) for s, v in by_status.items()},
            "not_passed": {s: v for s, v in by_status.items() if s != "pass" and v},
            "record_only": sorted(c for c in expected if c.split(":", 1)[0] in RECORD_ONLY),
            "problems": problems[:200],
            "meaning": "collection_complete = every expected case written once with a valid schema; "
                       "all_required_pass = every required case passed. Neither alone is the other."}


# ---- 3. comparators -------------------------------------------------------------------------------------------

TOL_LOGITS_ABS = 1e-5
TOL_LOSS_REL = 1e-6
TOL_PROB_ABS = 1e-5
T_MIN, T_MAX, NOISE_INCONCLUSIVE = 1e-5, 2e-4, 1e-4
TOL_PARAM_REL = 1e-3
NEAR_ZERO_REF, NEAR_ZERO_OTHER = 1e-12, 1e-10
TOL_LOSS_EQUIVALENCE = 1e-12
LABEL_BAND = 1e-5
M_SAFE_FRACTION = 0.10


def _finite(*values: float) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def compare_forward(ref_logits: Sequence[Any], other_logits: Sequence[Any], ref_loss: float | None = None,
                    other_loss: float | None = None) -> dict[str, Any]:
    """F: logits max abs <= 1e-5; loss relative <= 1e-6 with an exact 0 for a 0 reference. Non-finite -> error."""
    import torch

    if (ref_loss is None) != (other_loss is None):
        return {"status": "error", "reasons": ["loss_one_sided"]}
    tensors = list(ref_logits) + list(other_logits)
    if any(not bool(torch.isfinite(t).all()) for t in tensors) or (
            ref_loss is not None and not _finite(ref_loss, other_loss)):
        return {"status": "error", "reasons": ["non_finite"]}
    if len(ref_logits) != len(other_logits) or any(a.shape != b.shape for a, b in zip(ref_logits, other_logits)):
        return {"status": "fail", "reasons": ["logits_shape"]}
    diff = max((float((a.double() - b.double()).abs().max()) for a, b in zip(ref_logits, other_logits)
                if a.numel()), default=0.0)
    reasons = ["logits"] if diff > TOL_LOGITS_ABS else []
    loss_rel = None
    if ref_loss is not None:
        if ref_loss == 0:
            # A zero reference needs exactly 0; a finite mismatch is a fail with no ratio (null, never Infinity).
            loss_rel = 0.0 if other_loss == 0 else None
            if other_loss != 0:
                reasons.append("loss_zero_reference_mismatch")
        else:
            loss_rel = abs(other_loss - ref_loss) / abs(ref_loss)
            if loss_rel > TOL_LOSS_REL:
                reasons.append("loss")
    return {"status": "fail" if reasons else "pass", "reasons": reasons, "logits_max_abs": diff, "loss_rel": loss_rel}


def gradient_threshold(noise_total: float) -> dict[str, Any]:
    """L-1 from three no-checkpoint repeats measured on the same state and fixture just before the comparison."""
    if isinstance(noise_total, bool) or not isinstance(noise_total, (int, float)) or not _finite(noise_total):
        return {"status": "error", "reasons": ["noise_non_finite"]}
    if noise_total < 0:
        return {"status": "error", "reasons": ["noise_negative"]}
    if noise_total > NOISE_INCONCLUSIVE:
        return {"status": "inconclusive", "reasons": ["noise_above_1e-4"], "noise_total": noise_total}
    return {"status": "pass", "noise_total": noise_total, "threshold": min(T_MAX, max(T_MIN, 2.0 * noise_total))}


def _norm64(tensor) -> float:
    return float(tensor.double().norm())


def compare_gradients(ref: Mapping[str, Any], other: Mapping[str, Any], total_threshold: float) -> dict[str, Any]:
    """G in the fixed order: keys / shapes -> None vs tensor (a 0 tensor is NOT None) -> finiteness -> zero
    reference -> total relative L2 <= T and per parameter <= 1e-3 (near-zero reference: other norm < 1e-10)."""
    import torch

    if isinstance(total_threshold, bool) or not isinstance(total_threshold, (int, float)) \
            or not _finite(total_threshold) or not T_MIN <= total_threshold <= T_MAX:
        return {"status": "error", "reasons": ["threshold_invalid"]}  # R4: never compare against NaN
    if list(ref) != list(other):
        return {"status": "fail", "reasons": ["grad_keys"]}
    for name in ref:
        a, b = ref[name], other[name]
        if (a is None) != (b is None):
            return {"status": "fail", "reasons": ["none_vs_tensor"], "param": name}
        if a is not None and a.shape != b.shape:
            return {"status": "fail", "reasons": ["grad_shape"], "param": name}
        if a is not None and not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
            return {"status": "error", "reasons": ["grad_non_finite"], "param": name}
    pairs = [(n, ref[n], other[n]) for n in ref if ref[n] is not None]
    ref_sq = math.fsum(_norm64(a) ** 2 for _, a, _ in pairs)
    other_sq = math.fsum(_norm64(b) ** 2 for _, _, b in pairs)
    diff_sq = math.fsum(_norm64(a.double() - b.double()) ** 2 for _, a, b in pairs)
    reasons = []
    if ref_sq == 0:
        total = 0.0 if other_sq == 0 else None  # a finite mismatch on a zero reference: fail, ratio null (R3)
        if other_sq != 0:
            reasons.append("grad_total_zero_reference")
    else:
        total = math.sqrt(diff_sq) / math.sqrt(ref_sq)
        if total > total_threshold:
            reasons.append("grad_total")
    worst, worst_name, near_zero = 0.0, None, []
    for name, a, b in pairs:
        ref_n = _norm64(a)
        if ref_n < NEAR_ZERO_REF:
            if _norm64(b) >= NEAR_ZERO_OTHER:
                near_zero.append(name)
            continue
        rel = _norm64(a.double() - b.double()) / ref_n
        if rel > worst:
            worst, worst_name = rel, name
    if worst > TOL_PARAM_REL:
        reasons.append("grad_param")
    if near_zero:
        reasons.append("grad_param_near_zero")
    return {"status": "fail" if reasons else "pass", "reasons": reasons, "grad_total_rel": total,
            "threshold": total_threshold, "grad_param_rel_max": worst, "grad_param_rel_max_name": worst_name,
            "near_zero_fail": near_zero[:10]}


def check_structural_zero(grads: Mapping[str, Any], names: Iterable[str]) -> dict[str, Any]:
    """Z: every named context-path gradient is a tensor that is exactly 0 (None is not converted to 0)."""
    import torch

    reasons, nonzero, missing = [], [], []
    for name in names:
        g = grads.get(name)
        if g is None:
            missing.append(name)
        elif not bool(torch.isfinite(g).all()):
            return {"status": "error", "reasons": ["non_finite"], "param": name}
        elif bool((g != 0).any()):
            nonzero.append(name)
    if missing:
        reasons.append("gradient_none")
    if nonzero:
        reasons.append("gradient_nonzero")
    return {"status": "fail" if reasons else "pass", "reasons": reasons, "none": missing[:10],
            "nonzero": nonzero[:10]}


def compare_labels(prob_a, prob_b, label_a, label_b) -> dict[str, Any]:
    """L (matrix 2.1): L-a probability max abs <= 1e-5, L-b labels equal; label differences ONLY where both
    p_femur lie in [0.5 - 1e-5, 0.5 + 1e-5] with L-a holding -> needs_review (no automatic pass)."""
    import numpy as np

    pa, pb = np.asarray(prob_a, dtype=np.float64), np.asarray(prob_b, dtype=np.float64)
    la, lb = np.asarray(label_a), np.asarray(label_b)
    if pa.shape != pb.shape or la.shape != lb.shape or pa.shape[0] != la.shape[0]:
        return {"status": "fail", "reasons": ["shape"]}
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
        return {"status": "error", "reasons": ["non_finite"]}
    prob_max = float(np.max(np.abs(pa - pb))) if pa.size else 0.0
    l_a = prob_max <= TOL_PROB_ABS
    differ = la != lb
    n_differ = int(differ.sum())
    femur_a = pa[:, 1] if pa.ndim == 2 else pa
    femur_b = pb[:, 1] if pb.ndim == 2 else pb
    in_band = bool(np.all((np.abs(femur_a[differ] - 0.5) <= LABEL_BAND) & (np.abs(femur_b[differ] - 0.5) <= LABEL_BAND)))
    if l_a and n_differ == 0:
        status, reasons = "pass", []
    elif l_a and n_differ and in_band:
        status, reasons = "needs_review", ["label_difference_only_near_threshold"]
    else:
        status, reasons = "fail", (["probability"] if not l_a else []) + (["label"] if n_differ else [])
    return {"status": status, "reasons": reasons, "L_a_prob_max_abs": prob_max, "L_b_label_equal": n_differ == 0,
            "L_c_differences": n_differ, "L_c_all_in_band": in_band if n_differ else None,
            "L_c_values": [[float(x), float(y)] for x, y in zip(femur_a[differ][:20], femur_b[differ][:20])]}


def capacity_margin(*, total_bytes: int, peak_reserved_max: int, outside_allocator_bytes: int) -> dict[str, Any]:
    """C: margin_effective = total - peak reserved (incl. reserve) - boundary-observed non-allocator use >= 10 %.
    An invalid value stops (never corrected to 0)."""
    values = (total_bytes, peak_reserved_max, outside_allocator_bytes)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values) or total_bytes == 0:
        return {"status": "error", "reasons": ["invalid_memory_value"]}
    margin = total_bytes - peak_reserved_max - outside_allocator_bytes
    required = M_SAFE_FRACTION * total_bytes
    return {"status": "pass" if margin >= required else "fail", "reasons": [] if margin >= required else ["margin"],
            "margin_effective": margin, "m_safe": required}


def loss_equivalence(reference: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """V-LOSS-1: float64 gradients, total relative L2 <= 1e-12; reference norm 0 needs exactly 0. Keys, None
    state and finiteness are checked first."""
    import torch

    if list(reference) != list(other):
        return {"status": "fail", "reasons": ["grad_keys"]}
    for name in reference:
        a, b = reference[name], other[name]
        if (a is None) != (b is None):
            return {"status": "fail", "reasons": ["none_vs_tensor"], "param": name}
        if a is not None and tuple(a.shape) != tuple(b.shape):
            # R1: checked before subtracting, so a broadcastable mismatch never passes as a zero difference.
            return {"status": "fail", "reasons": ["grad_shape"], "param": name}
        if a is not None and (a.dtype != torch.float64 or b.dtype != torch.float64):
            return {"status": "error", "reasons": ["not_float64"], "param": name}
        if a is not None and not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
            return {"status": "error", "reasons": ["non_finite"], "param": name}
    pairs = [(reference[n], other[n]) for n in reference if reference[n] is not None]
    ref_sq = math.fsum(float(a.norm()) ** 2 for a, _ in pairs)
    diff_sq = math.fsum(float((a - b).norm()) ** 2 for a, b in pairs)
    if ref_sq == 0:
        ok = diff_sq == 0
        return {"status": "pass" if ok else "fail", "reasons": [] if ok else ["zero_reference"], "rel": None}
    rel = math.sqrt(diff_sq) / math.sqrt(ref_sq)
    return {"status": "pass" if rel <= TOL_LOSS_EQUIVALENCE else "fail",
            "reasons": [] if rel <= TOL_LOSS_EQUIVALENCE else ["relative_l2"], "rel": rel}


# ---- 4. the V2 G comparison (matrix 7.1a; integration spec A2-A5) -----------------------------------------------
# Ported from the record-only script check_dummy_s5_19_v2_discrimination.py (and the helpers it took from the
# diagnostic scripts) with the same inequalities; pure functions of the values given. V1 keeps L-1 above.

G_RULES_VERSION = "9"       # the matrix version that adopted these rules
R_REVIEW = 1e-6             # G-R: a non-zero difference at or below this everywhere -> needs_review
B_TOL = 1e-6                # G-R branch sum (V-GRAD-3): whole and every channel
DP_FACTOR, DP_FLOOR = 10.0, 1e-3    # G-P detection threshold: max(DP_FLOOR, DP_FACTOR x noise)
H1_LIMIT = 1e-3             # reference vs production, whole and groups, R and Q
N3_RATIO = 100.0            # N3 realised change against N3c's
N12_SIZE_GP_REQUIRED, N12_SIZE_GP_RECORD = 1e-2, 1e-3   # V-GRAD-2 G-P N1 / N2: required, record only
NEAR_ZERO_DIFF = NEAR_ZERO_OTHER    # the inherited value, now applied to the difference norm: a rule change
LOGITS_TOL = TOL_LOGITS_ABS
W2_FACTOR = 1.5
B_MARGIN_REVIEW = 1e-7      # above this: listed for the acceptance review, the verdict stays with B_TOL
G_EFFECTIVE_RANGE = (0.9, 1.1)
G_CANDIDATES = {"R_REVIEW": R_REVIEW, "B_TOL": B_TOL, "DP_FACTOR": DP_FACTOR, "DP_FLOOR": DP_FLOOR,
                "H1_LIMIT": H1_LIMIT, "N3_RATIO": N3_RATIO, "NEAR_ZERO_REF": NEAR_ZERO_REF,
                "NEAR_ZERO_DIFF": NEAR_ZERO_DIFF, "LOGITS_TOL": LOGITS_TOL,
                "N12_SIZE_GP_REQUIRED": N12_SIZE_GP_REQUIRED, "N12_SIZE_GP_RECORD": N12_SIZE_GP_RECORD}


def compare_exact(ref: Mapping[str, Any], other: Mapping[str, Any], expected: list[str],
                  groups: Mapping[str, str]) -> dict[str, Any]:
    """G-R (spec A2.2). Expected keys -> None vs tensor -> dtype / shape -> finiteness -> both-None exclusion and
    empty checks -> exact value equality -> tiny / normal parameters, groups and whole. Structural and numeric reasons
    are kept apart; a non-zero difference at or below R_REVIEW everywhere is needs_review."""
    import torch

    out: dict[str, Any] = {"structural": [], "numeric": [], "excluded_both_none": [], "tiny": [], "units": {},
                           "failing_units": []}
    if list(ref) != list(expected) or list(other) != list(expected):
        return {**out, "status": "fail", "structural": ["grad_keys"]}
    for name in expected:
        a, b = ref[name], other[name]
        if (a is None) != (b is None):
            return {**out, "status": "fail", "structural": ["none_vs_tensor"], "param": name}
        if a is None:
            continue
        if a.dtype != b.dtype:
            return {**out, "status": "fail", "structural": ["grad_dtype"], "param": name}
        if tuple(a.shape) != tuple(b.shape):
            return {**out, "status": "fail", "structural": ["grad_shape"], "param": name}
        if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
            return {**out, "status": "error", "numeric": ["grad_non_finite"], "param": name}
    compared = [n for n in expected if ref[n] is not None]
    out["excluded_both_none"] = [n for n in expected if ref[n] is None]
    if not compared:
        return {**out, "status": "error", "structural": ["empty_comparison"]}
    members: dict[str, list[str]] = {}
    for name in expected:
        members.setdefault(groups[name], [])
        if ref[name] is not None:
            members[groups[name]].append(name)
    empty = sorted(g for g, m in members.items() if not m)
    if empty:
        return {**out, "status": "error", "structural": ["empty_group"], "groups": empty}
    if all(torch.equal(ref[n], other[n]) for n in compared):
        out["units"] = {"whole": 0.0, **{g: 0.0 for g in members}}
        return {**out, "status": "pass"}
    ref_sq, diff_sq = {}, {}
    for name in compared:
        a, b = ref[name].double(), other[name].double()
        ref_sq[name], diff_sq[name] = float(a.pow(2).sum()), float((a - b).pow(2).sum())
        r, d = math.sqrt(ref_sq[name]), math.sqrt(diff_sq[name])
        if r < NEAR_ZERO_REF:
            out["tiny"].append(name)
            if d >= NEAR_ZERO_DIFF:
                out["numeric"].append("near_zero_mismatch")
                out["failing_units"].append(f"param:{name}")
            out["units"][f"param:{name}"] = {"tiny_diff_norm": d}
            continue
        rel = d / r
        out["units"][f"param:{name}"] = rel
        if rel > R_REVIEW:
            out["failing_units"].append(f"param:{name}")
    for unit, names in [("whole", compared)] + [(g, m) for g, m in members.items()]:
        r = math.sqrt(math.fsum(ref_sq[n] for n in names))
        d = math.sqrt(math.fsum(diff_sq[n] for n in names))
        if r == 0:
            out["units"][unit] = 0.0 if d == 0 else None
            if d != 0:
                out["structural"].append("zero_reference_mismatch")
                out["failing_units"].append(unit)
            continue
        out["units"][unit] = d / r
        if d / r > R_REVIEW:
            out["failing_units"].append(unit)
    if any(u.startswith("param:") and u[6:] not in out["tiny"] for u in out["failing_units"]) or any(
            not u.startswith("param:") for u in out["failing_units"]):
        if "exact_rule" not in out["numeric"]:
            out["numeric"].append("exact_rule")
    failed = bool(out["structural"]) or bool(out["failing_units"])
    out["structural"] = sorted(set(out["structural"]))
    out["numeric"] = sorted(set(out["numeric"]))
    return {**out, "status": "fail" if failed else "needs_review"}


def compare_branch_sum(ref: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """G-R for V-GRAD-3 (spec A2.2): agreement WITHIN B_TOL, not exact equality. The SA3 feature gradient, whole and
    per channel (dim 1; denominator: that channel's all-branch gradient norm). There is no needs_review."""
    import torch

    out: dict[str, Any] = {"structural": [], "numeric": [], "units": {}, "failing_units": []}
    if list(ref) != ["sa3"] or list(other) != ["sa3"]:
        return {**out, "status": "fail", "structural": ["grad_keys"]}
    a, b = ref["sa3"], other["sa3"]
    if a is None or b is None:
        return {**out, "status": "fail" if (a is None) != (b is None) else "error",
                "structural": ["none_vs_tensor" if (a is None) != (b is None) else "empty_comparison"]}
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return {**out, "status": "fail", "structural": ["grad_dtype" if a.dtype != b.dtype else "grad_shape"]}
    if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
        return {**out, "status": "error", "numeric": ["grad_non_finite"]}
    x, y = a.double(), b.double()
    whole_r, whole_d = float(x.norm()), float((x - y).norm())
    entries = [("whole", whole_r, whole_d)]
    num = (x - y).pow(2).sum(dim=(0, 2)).sqrt()
    den = x.pow(2).sum(dim=(0, 2)).sqrt()
    entries += [(f"channel:{i}", float(d), float(n)) for i, (n, d) in enumerate(zip(num.tolist(), den.tolist()))]
    for unit, r, d in entries:
        if r == 0:
            out["units"][unit] = 0.0 if d == 0 else None
            if d != 0:
                out["structural"].append("zero_reference_mismatch")
                out["failing_units"].append(unit)
            continue
        out["units"][unit] = d / r
        if d / r > B_TOL:
            out["failing_units"].append(unit)
    if out["failing_units"]:
        out["numeric"].append("branch_sum")
    out["structural"] = sorted(set(out["structural"]))
    out["channel_max"] = max((v for k, v in out["units"].items() if k.startswith("channel:") and v is not None),
                             default=None)
    return {**out, "status": "fail" if out["failing_units"] else "pass"}


def rel_pair(front: Mapping[str, Any], back: Mapping[str, Any], names: list[str]) -> dict[str, Any]:
    """G-P relative L2 of back against front over `names` (spec A2.3): structural / non_finite / empty are reported as
    such; a zero denominator gives 0 for no difference, else undefined (null). Never 0 or Infinity in place of an
    undefined value."""
    import torch

    if any(n not in front or n not in back for n in names):
        return {"value": None, "kind": "structural", "reason": "grad_keys"}
    ref_sq = diff_sq = 0.0
    used = 0
    for name in names:
        a, b = front[name], back[name]
        if a is None and b is None:
            continue
        if (a is None) != (b is None):
            return {"value": None, "kind": "structural", "reason": "none_vs_tensor", "param": name}
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            return {"value": None, "kind": "structural", "reason": "grad_dtype_or_shape", "param": name}
        if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
            return {"value": None, "kind": "non_finite", "param": name}
        x, y = a.double(), b.double()
        ref_sq += float(x.pow(2).sum())
        diff_sq += float((x - y).pow(2).sum())
        used += 1
    if not used:
        return {"value": None, "kind": "empty"}
    r, d = math.sqrt(ref_sq), math.sqrt(diff_sq)
    if r == 0:
        return {"value": 0.0, "kind": "both_zero"} if d == 0 else {"value": None, "kind": "undefined"}
    return {"value": d / r, "kind": "defined"}


def noise_of(passes: list, names: list[str]) -> dict[str, Any]:
    """The largest of the three pairs among the first three passes (spec A2.3)."""
    pairs = [(0, 1), (0, 2), (1, 2)]
    rows = [rel_pair(passes[i], passes[j], names) for i, j in pairs]
    if any(r["kind"] in ("structural", "non_finite", "empty") for r in rows):
        return {"value": None, "state": "error", "pairs": rows}
    if any(r["value"] is None for r in rows):
        return {"value": None, "state": "undefined", "pairs": rows}
    return {"value": max(r["value"] for r in rows), "state": "defined", "pairs": [r["value"] for r in rows]}


def dp_threshold(noise_value: float) -> float:
    return max(DP_FLOOR, DP_FACTOR * noise_value)


def d_p1_met(value: float | None, threshold: float | None) -> bool:
    """D_P1: the negative's difference >= the threshold; an undefined value never detects."""
    return value is not None and threshold is not None and value >= threshold


def d_p2_met(value: float, threshold: float) -> bool:
    """D_P2: the (defined) normal comparison < the threshold."""
    return value < threshold


def classify_detection(*, error: str | None, prerequisites: Mapping[str, Any], evidence: bool) -> dict[str, Any]:
    """Spec A2.4: error first, then not_evaluated (a prerequisite not True), then detected / missed."""
    if error:
        return {"detection_test": "error", "reason": error}
    failed = sorted(k for k, v in prerequisites.items() if v is not True)
    if failed:
        return {"detection_test": "not_evaluated", "reason": failed}
    return {"detection_test": "detected" if evidence else "missed"}


def auxiliary_ratios(realised: float | None, difference: float | None, threshold: float | None) -> dict[str, Any]:
    """A record only: no verdict uses these. The realised change and D_P1's difference have different partners and
    denominators, so neither is derived from the other."""
    def ratio(value):
        return None if value is None or not threshold else value / threshold
    return {"realised_over_threshold": ratio(realised), "d_p1_over_threshold": ratio(difference)}


def record_only_effect(row: Mapping[str, Any]) -> str:
    """A record-only negative (spec A3.2). Its sensitivity does not count: detected, missed, or not_evaluated with the
    realised change being 0 as the ONLY reason. Anything else about the measurement does."""
    test = row.get("detection_test")
    if test in ("detected", "missed"):
        return "ignored"
    if test == "error":
        return "error"
    if test == "not_evaluated" and row.get("reason") == ["realised_change_nonzero"]:
        return "ignored"
    return "measurement_invalid"


def effective_ok(value: float | None, size: float) -> bool:
    return value is not None and math.isfinite(value) and \
        G_EFFECTIVE_RANGE[0] * size <= value <= G_EFFECTIVE_RANGE[1] * size


def logits_detected(difference: float) -> bool:
    """V-ADP-3 on the production path: the logits difference strictly above LOGITS_TOL (a finite one is the caller's
    prerequisite)."""
    return difference > LOGITS_TOL


def n3_detection(*, comparison_outcome: str, normal_control: bool, attributed: bool, realised_n3: float | None,
                 realised_n3c: float | None) -> dict[str, Any]:
    """N3 on C2 (spec A2.6). The ratio is never filled in with 0 or Infinity when a realised change is undefined."""
    if realised_n3c is None or realised_n3 is None:
        ratio_met = None
    else:
        ratio_met = realised_n3 > 0 if realised_n3c == 0 else realised_n3 >= N3_RATIO * realised_n3c
    prerequisites = {"normal_control": normal_control, "injection_attributed": attributed,
                     "realised_change_defined": realised_n3 is not None and realised_n3c is not None,
                     "realised_change_nonzero": realised_n3 is not None and realised_n3 > 0}
    return {"ratio_met": ratio_met,
            **classify_detection(error="comparison_error" if comparison_outcome == "error" else None,
                                 prerequisites=prerequisites,
                                 evidence=comparison_outcome == "numeric_fail" and ratio_met is True)}


def g_relative(diff: float, ref: float) -> dict[str, Any]:
    if not (math.isfinite(diff) and math.isfinite(ref)):
        return {"value": None, "kind": "non_finite"}
    if ref == 0:
        return {"value": 0.0 if diff == 0 else None, "kind": "both_zero" if diff == 0 else "reference_norm_zero"}
    return {"value": diff / ref, "kind": "defined"}


def g_distance(a: Mapping[str, Any], b: Mapping[str, Any], names: Iterable[str]) -> dict[str, Any]:
    """Relative L2 difference of b against a over `names` (float64), for H1 and W2. None on one side is structural."""
    ref_sq = diff_sq = 0.0
    for name in names:
        x, y = a.get(name), b.get(name)
        if x is None and y is None:
            continue
        if x is None or y is None or tuple(x.shape) != tuple(y.shape):
            return {"value": None, "kind": "structural"}
        ref_sq += _norm64(x) ** 2
        diff_sq += _norm64(x.double() - y.double()) ** 2
    return g_relative(math.sqrt(diff_sq), math.sqrt(ref_sq))


def h1_unit(distances: list[Mapping[str, Any]]) -> dict[str, Any]:
    """H1 for one unit (spec A5.3), from the g_distance of each production pass: met when the largest is <= H1_LIMIT;
    above it or undefined is not met; a structural or non-finite distance is an error, not an unmet H1."""
    if any(d.get("kind") in ("structural", "non_finite") for d in distances):
        return {"state": "error"}
    undefined = any(d["value"] is None for d in distances)
    peak = None if undefined else max(d["value"] for d in distances)
    return {"state": "judged", "max": peak, "undefined": undefined, "met": not undefined and peak <= H1_LIMIT}


def w2_unit(ref_list: list, prod_list: list, members: Iterable[str]) -> dict[str, Any]:
    """One unit of W2: across = reference vs each production pass, within = production pairs, limit = W2_FACTOR x
    within, exact equality when production has no spread."""
    members = list(members)
    across = [g_distance(ref_list[0], p, members)["value"] for p in prod_list]
    within = [g_distance(prod_list[i], prod_list[j], members)["value"] for i in range(len(prod_list))
              for j in range(i + 1, len(prod_list))]

    def defined(values: list) -> bool:
        return bool(values) and all(v is not None and math.isfinite(v) for v in values)
    if not (defined(across) and defined(within)):
        return {"state": "undefined", "across": across, "within": within}
    limit = W2_FACTOR * max(within)
    met = max(across) == 0 if max(within) == 0 else max(across) <= limit
    return {"state": "met" if met else "not_met_needs_investigation", "across_max": max(across),
            "within_max": max(within), "limit": limit}


def w2_rows(reference: Mapping[str, Any], productions: list, units: Mapping[str, list[str]]) -> dict[str, Any]:
    """W2 per unit with the ratio, the sample size and the H4 flag "representativeness to be checked" (spec A5.3).
    A record: it stops nothing."""
    rows = {}
    for unit, members in units.items():
        row = dict(w2_unit([reference], productions, members))
        row["n_production"] = len(productions)
        if row["state"] == "undefined":
            row.update(ratio=None, h4_review=None, reason="a distance is undefined (zero reference norm, structural "
                                                          "or non-finite)")
        else:
            within = row["within_max"]
            row["ratio"] = row["across_max"] / within if within > 0 else None
            row["h4_review"] = row["state"] != "met"
        rows[unit] = row
    return rows


# Comparator self-check cases (matrix 7.1; R-3's 55 + the one-sided None / 0 and label / capacity cases).
SELFTEST_CASES = (
    "F:identical_pass", "F:logits_above_tolerance_fail", "F:loss_zero_reference_exact", "F:non_finite_error",
    "F:loss_one_sided_error",
    "G:threshold_formula", "G:noise_inconclusive", "G:identical_pass", "G:param_perturbation_1e-2_detected",
    "G:total_perturbation_1e-3_detected", "G:none_vs_zero_tensor_mismatch", "G:zero_reference_nonzero_other",
    "G:near_zero_reference_rule", "G:non_finite_error", "G:key_order_mismatch",
    "Z:exact_zero_pass", "Z:none_not_zero", "Z:tiny_nonzero_fail",
    "L:identical_pass", "L:near_threshold_needs_review", "L:far_label_fail", "L:probability_fail",
    "C:margin_pass", "C:margin_fail", "C:invalid_value_error",
    "G:negative_noise_error", "G:non_finite_noise_error", "G:threshold_nan_error", "G:threshold_out_of_range_error",
    "E:loss_equivalence_pass", "E:loss_equivalence_fail", "E:not_float64_error",
    "E:shape_broadcastable_mismatch", "E:shape_non_broadcastable_mismatch",
    "R:summary_missing_case", "R:summary_refuses_a_missing_source", "R:summary_duplicate_case", "R:summary_unknown_case", "R:summary_exit_code_mismatch",
    "R:summary_not_run_is_not_pass", "R:catalog_covers_43_ids",
    "R:summary_unknown_status", "R:summary_missing_status", "R:summary_missing_field", "R:summary_field_type",
    "R:summary_line_range_bool", "R:summary_line_range_negative", "R:summary_line_range_reversed",
    "R:summary_line_range_beyond", "R:fixture_not_applicable_vs_missing", "R:record_roundtrip_zero_reference",
    # The V2 G rules (matrix 7.1a).
    "GR:keys_fail", "GR:same_missing_key_fail", "GR:none_vs_tensor_fail", "GR:none_vs_zero_tensor_fail",
    "GR:dtype_fail", "GR:shape_fail", "GR:non_finite_error", "GR:empty_comparison_error", "GR:empty_group_error",
    "GR:identical_pass", "GR:signed_zero_equal", "GR:both_none_recorded", "GR:tiny_within_needs_review",
    "GR:tiny_beyond_fail", "GR:not_tiny_uses_relative", "GR:rounding_needs_review", "GR:clear_fail",
    "GR:zero_reference_group_fail", "GR:at_r_review_needs_review", "GR:above_r_review_fail", "GB:identical_pass",
    "GB:rounding_pass", "GB:channel_local_fail", "GB:keys_fail", "GB:both_none_error", "GB:one_none_fail",
    "GB:dtype_fail", "GB:shape_fail", "GB:non_finite_error", "GB:zero_whole_fail", "GB:zero_both_pass",
    "GB:zero_channel_fail", "GB:at_b_tol_pass", "GB:above_b_tol_fail", "GP:rel_defined", "GP:rel_both_zero",
    "GP:rel_undefined", "GP:rel_structural", "GP:rel_non_finite", "GP:rel_empty", "GP:noise_largest_pair",
    "GP:noise_undefined", "GP:noise_error", "GP:threshold", "GP:d_p1_boundary", "GP:d_p2_boundary", "GP:no_k_gp",
    "GP:auxiliary_record", "GD:error_first", "GD:not_evaluated", "GD:detected_missed", "GD:record_only_table",
    "GD:effective_boundary", "GD:logits_boundary", "GN:detected", "GN:ratio_boundary", "GN:n3c_zero",
    "GN:n3c_undefined", "GN:n3_undefined", "GN:n3_zero", "GN:prerequisites", "GN:comparison_error",
    "GN:not_failing_is_missed", "H1:boundary", "H1:undefined_not_met", "H1:both_zero_met", "H1:structural_error",
    "H1:non_finite_error", "H1:distance", "W2:within_zero_equal", "W2:within_zero_differs", "W2:normal_ratio",
    "W2:h4_review", "W2:undefined", "GS:priority", "GS:candidates", "GS:l1_unchanged", "GS:catalog_counts",
)
