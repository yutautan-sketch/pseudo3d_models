"""S5-19 S19-4e: self-check of the verification comparators and the result bookkeeping (CPU, synthetic only).

A precondition of V1 (matrix 7.1, S4-4): every comparator must detect the deviations it exists for (parameter and
total gradient perturbations, a one-sided None vs a 0 tensor, labels near and far from the threshold, memory
margin) and the summary must refuse missing / duplicate / unknown cases and inconsistent exit codes. Prints one
JSON line per case and a final summary line; exit 0 only when every case passed. Reads no data, no checkpoint.

    bash checks/dummy/check_dummy_s5_19_selftest.sh; echo "exit=$?"
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import s5_19_verify_common as vc  # noqa: E402


_DROP = object()


def _grads(torch, scale: float = 1.0):
    generator = torch.Generator().manual_seed(0)
    return OrderedDict((name, torch.randn(shape, generator=generator) * scale)
                       for name, shape in (("a.weight", (8, 4)), ("a.bias", (8,)), ("b.weight", (2, 8))))


def run_cases() -> dict[str, tuple[bool, str]]:
    import numpy as np
    import torch

    out: dict[str, tuple[bool, str]] = {}

    def case(name: str, ok: bool, detail: str = "") -> None:
        out[name] = (bool(ok), detail)

    logits = [torch.randn(1, 50, 2, generator=torch.Generator().manual_seed(1))]
    r = vc.compare_forward(logits, [t.clone() for t in logits], 1.5, 1.5)
    case("F:identical_pass", r["status"] == "pass", str(r))
    r = vc.compare_forward(logits, [t + 2e-5 for t in logits])
    case("F:logits_above_tolerance_fail", r["status"] == "fail" and "logits" in r["reasons"], str(r))
    r = vc.compare_forward(logits, logits, 0.0, 1e-30)
    case("F:loss_zero_reference_exact", r["status"] == "fail" and r["loss_rel"] is None
         and "loss_zero_reference_mismatch" in r["reasons"], str(r))
    case("F:loss_one_sided_error", vc.compare_forward(logits, logits, 1.0, None)["status"] == "error")
    bad = [logits[0].clone()]
    bad[0][0, 0, 0] = float("nan")
    case("F:non_finite_error", vc.compare_forward(logits, bad)["status"] == "error")

    t = vc.gradient_threshold(3e-5)
    case("G:threshold_formula", t["status"] == "pass" and abs(t["threshold"] - 6e-5) < 1e-18
         and vc.gradient_threshold(1e-7)["threshold"] == vc.T_MIN
         and vc.gradient_threshold(1e-4)["threshold"] == vc.T_MAX, str(t))
    case("G:noise_inconclusive", vc.gradient_threshold(1.01e-4)["status"] == "inconclusive")
    r = vc.gradient_threshold(-1e-6)
    case("G:negative_noise_error", r["status"] == "error" and r["reasons"] == ["noise_negative"], str(r))
    case("G:non_finite_noise_error", all(vc.gradient_threshold(x)["status"] == "error"
                                         for x in (float("nan"), float("inf"), float("-inf"), None, True)))
    ref = _grads(torch)
    same = OrderedDict((k, v.clone()) for k, v in ref.items())
    case("G:threshold_nan_error", all(vc.compare_gradients(ref, same, x)["reasons"] == ["threshold_invalid"]
                                      for x in (float("nan"), float("inf"), None, True)))
    case("G:threshold_out_of_range_error", all(vc.compare_gradients(ref, same, x)["status"] == "error"
                                               for x in (vc.T_MIN / 2, vc.T_MAX * 2, 0.0, -1e-4))
         and vc.compare_gradients(ref, same, vc.T_MIN)["status"] == "pass"
         and vc.compare_gradients(ref, same, vc.T_MAX)["status"] == "pass")
    case("G:identical_pass", vc.compare_gradients(ref, OrderedDict((k, v.clone()) for k, v in ref.items()),
                                                  1e-5)["status"] == "pass")
    other = OrderedDict((k, v.clone()) for k, v in ref.items())
    other["b.weight"] = other["b.weight"] * (1 + 1e-2)
    r = vc.compare_gradients(ref, other, vc.T_MAX)
    case("G:param_perturbation_1e-2_detected", r["status"] == "fail" and "grad_param" in r["reasons"], str(r))
    noise = _grads(torch, 1.0)
    total = sum(float(v.double().norm()) ** 2 for v in ref.values()) ** 0.5
    nn = sum(float(v.double().norm()) ** 2 for v in noise.values()) ** 0.5
    other = OrderedDict((k, ref[k] + noise[k].flip(0) * (1e-3 * total / nn)) for k in ref)
    r = vc.compare_gradients(ref, other, vc.T_MAX)
    case("G:total_perturbation_1e-3_detected", r["status"] == "fail" and "grad_total" in r["reasons"], str(r))
    other = OrderedDict((k, v.clone()) for k, v in ref.items())
    ref_none = OrderedDict(ref)
    ref_none["a.bias"] = None
    other["a.bias"] = torch.zeros(8)
    r = vc.compare_gradients(ref_none, other, vc.T_MAX)
    case("G:none_vs_zero_tensor_mismatch", r["status"] == "fail" and r["reasons"] == ["none_vs_tensor"], str(r))
    zero = OrderedDict((k, torch.zeros_like(v)) for k, v in ref.items())
    r = vc.compare_gradients(zero, ref, vc.T_MAX)
    case("G:zero_reference_nonzero_other", r["status"] == "fail" and "grad_total_zero_reference" in r["reasons"])
    tiny = OrderedDict((k, v.clone()) for k, v in ref.items())
    tiny["a.bias"] = torch.full((8,), 1e-14)
    other = OrderedDict((k, v.clone()) for k, v in tiny.items())
    other["a.bias"] = torch.full((8,), 1e-9)
    r = vc.compare_gradients(tiny, other, vc.T_MAX)
    case("G:near_zero_reference_rule", r["status"] == "fail" and "grad_param_near_zero" in r["reasons"], str(r))
    other = OrderedDict((k, v.clone()) for k, v in ref.items())
    other["a.weight"][0, 0] = float("inf")
    case("G:non_finite_error", vc.compare_gradients(ref, other, vc.T_MAX)["status"] == "error")
    case("G:key_order_mismatch", vc.compare_gradients(ref, OrderedDict(reversed(list(ref.items()))),
                                                      vc.T_MAX)["reasons"] == ["grad_keys"])

    names = ("ctx.w", "ctx.b")
    case("Z:exact_zero_pass", vc.check_structural_zero({"ctx.w": torch.zeros(3), "ctx.b": torch.zeros(1)},
                                                       names)["status"] == "pass")
    case("Z:none_not_zero", vc.check_structural_zero({"ctx.w": torch.zeros(3), "ctx.b": None},
                                                     names)["reasons"] == ["gradient_none"])
    case("Z:tiny_nonzero_fail", vc.check_structural_zero({"ctx.w": torch.tensor([0.0, 1e-30, 0.0]),
                                                          "ctx.b": torch.zeros(1)}, names)["status"] == "fail")

    prob = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    labels = np.argmax(prob, axis=1)
    case("L:identical_pass", vc.compare_labels(prob, prob.copy(), labels, labels.copy())["status"] == "pass")
    near_a = np.array([[0.5000004, 0.4999996], [0.2, 0.8]])
    near_b = np.array([[0.4999996, 0.5000004], [0.2, 0.8]])
    r = vc.compare_labels(near_a, near_b, np.argmax(near_a, 1), np.argmax(near_b, 1))
    case("L:near_threshold_needs_review", r["status"] == "needs_review" and r["L_c_differences"] == 1, str(r))
    far_b = prob.copy()
    far_lab = labels.copy()
    far_lab[0] = 1
    case("L:far_label_fail", vc.compare_labels(prob, far_b, labels, far_lab)["status"] == "fail")
    case("L:probability_fail", vc.compare_labels(prob, prob + 1e-3, labels, labels)["status"] == "fail")

    case("C:margin_pass", vc.capacity_margin(total_bytes=100, peak_reserved_max=80,
                                             outside_allocator_bytes=10)["status"] == "pass")
    case("C:margin_fail", vc.capacity_margin(total_bytes=100, peak_reserved_max=85,
                                             outside_allocator_bytes=10)["status"] == "fail")
    case("C:invalid_value_error", vc.capacity_margin(total_bytes=100, peak_reserved_max=-1,
                                                     outside_allocator_bytes=0)["status"] == "error")

    g64 = OrderedDict((k, v.double()) for k, v in ref.items())
    case("E:loss_equivalence_pass", vc.loss_equivalence(g64, OrderedDict((k, v.clone()) for k, v in g64.items())
                                                        )["status"] == "pass")
    off = OrderedDict((k, v * (1 + 1e-10)) for k, v in g64.items())
    case("E:loss_equivalence_fail", vc.loss_equivalence(g64, off)["status"] == "fail")
    case("E:not_float64_error", vc.loss_equivalence(ref, ref)["status"] == "error")
    one = OrderedDict([("p", torch.ones(1, dtype=torch.float64))])
    r = vc.loss_equivalence(one, OrderedDict([("p", torch.ones(1, 1, dtype=torch.float64))]))
    case("E:shape_broadcastable_mismatch", r["status"] == "fail" and r["reasons"] == ["grad_shape"], str(r))
    r = vc.loss_equivalence(OrderedDict([("p", torch.ones(3, dtype=torch.float64))]),
                            OrderedDict([("p", torch.ones(4, dtype=torch.float64))]))
    case("E:shape_non_broadcastable_mismatch", r["status"] == "fail" and r["reasons"] == ["grad_shape"], str(r))

    zero = OrderedDict((k, torch.zeros_like(v)) for k, v in ref.items())
    comparator_results = [vc.compare_gradients(zero, ref, vc.T_MAX), vc.compare_forward(logits, logits, 0.0, 1e-30)]
    _bookkeeping_cases(case, comparator_results)
    _g_rule_cases(case)
    return out


def _bookkeeping_cases(case, comparator_results: list[dict]) -> None:
    sources = {"x": "0" * 64}
    stage = "V3"
    expected = vc.expected_cases(stage)
    with tempfile.TemporaryDirectory() as tmp:
        def write(rows, invocations) -> dict:
            results, inv = Path(tmp) / "results.jsonl", Path(tmp) / "invocations.jsonl"
            with results.open("w") as handle:
                for row in rows:
                    vc.write_record(handle, row)
            with inv.open("w") as handle:
                for item in invocations:
                    handle.write(json.dumps(item) + "\n")
            return vc.summarize(results, inv, run_id="r", stage=stage, sources=sources)

        def rec(case_id, status="pass", values=None):
            return vc.make_record(run_id="r", stage=stage, case_id=case_id, status=status, sources=sources,
                                  fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={"device": "cpu"},
                                  values=values)

        def safe_write(rows, invocations):
            try:
                return write(rows, invocations), ""
            except Exception as exc:  # noqa: BLE001 - a crash is the defect being checked
                return None, f"{type(exc).__name__}: {exc}"

        def rejected(rows, invocations, problem):
            s, err = safe_write(rows, invocations)
            return (s is not None and not s["collection_complete"] and not s["all_required_pass"]
                    and any(problem in p for p in s["problems"])), err or str(s and s["problems"][:5])

        def altered(index, **changes):
            rows = [dict(r) for r in full]
            for key, value in changes.items():
                if value is _DROP:
                    del rows[index][key]
                else:
                    rows[index][key] = value
            return rows

        full = [rec(c) for c in expected]
        inv_ok = [{"expected_ids": expected, "line_start": 0, "line_end": len(full), "exit_code": 0}]
        good = write(full, inv_ok)
        missing = write(full[:-1], [{"expected_ids": expected[:-1], "line_start": 0, "line_end": len(full) - 1,
                                     "exit_code": 0}])
        case("R:summary_missing_case", good["collection_complete"] and not missing["collection_complete"]
             and missing["missing"] == expected[-1:])
        write(full, inv_ok)
        absent = vc.summarize(Path(tmp) / "results.jsonl", Path(tmp) / "invocations.jsonl", run_id="r", stage=stage,
                              sources={**sources, "listed_but_absent.py": "missing"})
        case("R:summary_refuses_a_missing_source", not absent["collection_complete"] and not absent["all_required_pass"]
             and "sources_missing:1" in absent["problems"])
        dup = write(full + full[-1:], [{"expected_ids": expected + expected[-1:], "line_start": 0,
                                        "line_end": len(full) + 1, "exit_code": 0}])
        case("R:summary_duplicate_case", dup["duplicated"] == expected[-1:] and not dup["all_required_pass"])
        unknown = write(full + [rec("V-INF-2:other")], [{"expected_ids": expected + ["V-INF-2:other"],
                                                         "line_start": 0, "line_end": len(full) + 1,
                                                         "exit_code": 0}])
        case("R:summary_unknown_case", unknown["unknown"] == ["V-INF-2:other"])
        failing = [rec(expected[0], "fail")] + full[1:]
        mismatch = write(failing, inv_ok)
        case("R:summary_exit_code_mismatch", any("exit_code" in p for p in mismatch["problems"]))
        not_run = write([rec(c, "not_run") for c in expected],
                        [{"expected_ids": expected, "line_start": 0, "line_end": len(expected), "exit_code": 6}])
        case("R:summary_not_run_is_not_pass", not_run["collection_complete"] and not not_run["all_required_pass"])
        ok, detail = rejected(altered(0, status="weird"), inv_ok, "line1:status")
        case("R:summary_unknown_status", ok, detail)
        ok, detail = rejected(altered(0, status=_DROP), inv_ok, "line1:missing_status")
        case("R:summary_missing_status", ok, detail)
        ok, detail = rejected(altered(1, runtime=_DROP), inv_ok, "line2:missing_runtime")
        case("R:summary_missing_field", ok, detail)
        checks = [rejected(altered(0, reasons="x"), inv_ok, "line1:reasons_type"),
                  rejected(altered(0, reasons=[1]), inv_ok, "line1:reasons_type"),
                  rejected(altered(0, values=[]), inv_ok, "line1:values_type"),
                  rejected(altered(0, runtime=None), inv_ok, "line1:runtime_type")]
        case("R:summary_field_type", all(c[0] for c in checks), str([c[1] for c in checks]))

        def inv(**changes):
            return [dict(inv_ok[0], **changes)]
        checks = [rejected(full, inv(line_start=False), "invocation1:malformed"),
                  rejected(full, inv(exit_code=False), "invocation1:malformed"),
                  rejected(full, inv(line_end=float(len(full))), "invocation1:malformed")]
        case("R:summary_line_range_bool", all(c[0] for c in checks), str([c[1] for c in checks]))
        ok, detail = rejected(full, inv(line_start=-1), "invocation1:line_range_invalid")
        case("R:summary_line_range_negative", ok, detail)
        ok, detail = rejected(full, inv(line_start=3, line_end=1), "invocation1:line_range_invalid")
        case("R:summary_line_range_reversed", ok, detail)
        ok, detail = rejected(full, inv(line_end=len(full) + 1), "invocation1:line_range_invalid")
        case("R:summary_line_range_beyond", ok, detail)

        refused = []
        for value in (None, "", "0" * 63, "G" * 64):
            try:
                vc.make_record(run_id="r", stage=stage, case_id=expected[0], status="pass", sources=sources,
                               fixture_sha256=value, runtime={})
            except ValueError:
                refused.append(value)
        checks = [rejected(altered(0, fixture_sha256=_DROP), inv_ok, "line1:missing_fixture_sha256"),
                  rejected(altered(0, fixture_sha256=None), inv_ok, "line1:fixture_sha256")]
        case("R:fixture_not_applicable_vs_missing", len(refused) == 4 and good["all_required_pass"]
             and all(c[0] for c in checks), str([refused, [c[1] for c in checks]]))

        # R3: comparator results go into the record unconverted and survive allow_nan=False + summarize.
        try:
            vc.make_record(run_id="r", stage=stage, case_id=expected[0], status="fail", sources=sources,
                           fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={}, values={"x": float("inf")})
            inf_refused = False
        except ValueError:
            inf_refused = True
        round_rows = [rec(c, "fail", comparator_results[i]) if i < len(comparator_results) else rec(c)
                      for i, c in enumerate(expected)]
        rc = vc.exit_code(r["status"] for r in round_rows)
        s, err = safe_write(round_rows, inv(exit_code=rc))
        back = vc.read_lines(Path(tmp) / "results.jsonl")[0] if s is not None else []
        case("R:record_roundtrip_zero_reference",
             s is not None and inf_refused and s["collection_complete"] and not s["all_required_pass"]
             and all(r["status"] == "fail" for r in comparator_results)
             and back[0]["values"]["grad_total_rel"] is None and back[1]["values"]["loss_rel"] is None
             and s["status_counts"]["fail"] == 2, err or str(s))
    case("R:catalog_covers_43_ids", vc.covered_verification_ids() == set(vc.MATRIX_IDS) and len(vc.MATRIX_IDS) == 43)


def _g_rule_cases(case) -> None:
    """The V2 G rules (matrix 7.1a; integration spec A2, A3.2, A5.3 and the boundaries of A2.5)."""
    import torch

    def t(*v):
        return torch.tensor(v, dtype=torch.float32)

    def d(*v):
        return torch.tensor(v, dtype=torch.float64)

    expected = ["a.w", "a.b", "c.w"]
    groups = {"a.w": "A", "a.b": "A", "c.w": "C"}
    base = OrderedDict([("a.w", t(1.0, 2.0)), ("a.b", t(3.0)), ("c.w", t(4.0, 5.0))])

    def mod(**changes):
        out = OrderedDict((k, v.clone()) for k, v in base.items())
        out.update(changes)
        return out

    def exact(ref, other):
        return vc.compare_exact(ref, other, expected, groups)

    # G-R, in the order of A2.2.
    r = exact(base, OrderedDict(list(base.items())[:2]))
    case("GR:keys_fail", r["status"] == "fail" and r["structural"] == ["grad_keys"], str(r))
    same_missing = OrderedDict(list(base.items())[:2])
    case("GR:same_missing_key_fail", exact(same_missing, same_missing)["status"] == "fail")
    r = exact(base, mod(**{"a.b": None}))
    case("GR:none_vs_tensor_fail", r["status"] == "fail" and r["structural"] == ["none_vs_tensor"], str(r))
    r = exact(mod(**{"a.b": None}), mod(**{"a.b": torch.zeros(1)}))
    case("GR:none_vs_zero_tensor_fail", r["structural"] == ["none_vs_tensor"], str(r))
    r = exact(base, mod(**{"a.b": t(3.0).double()}))
    case("GR:dtype_fail", r["status"] == "fail" and r["structural"] == ["grad_dtype"], str(r))
    r = exact(base, mod(**{"a.b": t(3.0, 3.0)}))
    case("GR:shape_fail", r["status"] == "fail" and r["structural"] == ["grad_shape"], str(r))
    r = exact(base, mod(**{"a.b": t(float("nan"))}))
    case("GR:non_finite_error", r["status"] == "error" and r["numeric"] == ["grad_non_finite"], str(r))
    none_all = OrderedDict((k, None) for k in base)
    r = exact(none_all, none_all)
    case("GR:empty_comparison_error", r["status"] == "error" and r["structural"] == ["empty_comparison"], str(r))
    c_none = mod(**{"c.w": None})
    r = exact(c_none, c_none)
    case("GR:empty_group_error", r["status"] == "error" and r["structural"] == ["empty_group"], str(r))
    case("GR:identical_pass", exact(base, mod())["status"] == "pass")
    case("GR:signed_zero_equal", exact(mod(**{"a.b": t(0.0)}), mod(**{"a.b": t(-0.0)}))["status"] == "pass")
    both_none = mod(**{"a.b": None})
    r = exact(both_none, mod(**{"a.b": None}))
    case("GR:both_none_recorded", r["status"] == "pass" and r["excluded_both_none"] == ["a.b"], str(r))
    tiny = mod(**{"a.b": t(0.0)})
    r = exact(tiny, mod(**{"a.b": t(1e-11)}))
    case("GR:tiny_within_needs_review", r["status"] == "needs_review" and "a.b" in r["tiny"], str(r))
    r = exact(tiny, mod(**{"a.b": t(1e-9)}))
    case("GR:tiny_beyond_fail", r["status"] == "fail" and "near_zero_mismatch" in r["numeric"], str(r))
    r = exact(mod(**{"a.b": t(1e-11)}), mod(**{"a.b": t(1.1e-11)}))
    case("GR:not_tiny_uses_relative", r["status"] == "fail" and "a.b" not in r["tiny"]
         and "param:a.b" in r["failing_units"], str(r))
    r = exact(base, mod(**{"a.w": t(1.0 + 1e-7, 2.0)}))
    case("GR:rounding_needs_review", r["status"] == "needs_review" and r["numeric"] == [], str(r))
    r = exact(base, mod(**{"a.w": t(1.01, 2.0)}))
    case("GR:clear_fail", r["status"] == "fail" and "param:a.w" in r["failing_units"]
         and "exact_rule" in r["numeric"] and r["structural"] == [], str(r))
    zero_group = mod(**{"c.w": t(0.0, 0.0)})
    r = exact(zero_group, mod(**{"c.w": t(1e-3, 0.0)}))
    case("GR:zero_reference_group_fail", r["status"] == "fail" and "zero_reference_mismatch" in r["structural"]
         and r["units"]["C"] is None, str(r))
    # 1 / 1e6 is the double literal 1e-6: exactly at R_REVIEW and B_TOL.
    one = ["x"]
    r = vc.compare_exact({"x": d(1e6)}, {"x": d(1e6 + 1)}, one, {"x": "A"})
    case("GR:at_r_review_needs_review", r["status"] == "needs_review" and r["units"]["whole"] == vc.R_REVIEW, str(r))
    r = vc.compare_exact({"x": d(1e6)}, {"x": d(1e6 + 2)}, one, {"x": "A"})
    case("GR:above_r_review_fail", r["status"] == "fail", str(r))

    # V-GRAD-3 branch sum: within B_TOL, not exact equality.
    sa = {"sa3": torch.ones(1, 4, 5, dtype=torch.float64)}
    case("GB:identical_pass", vc.compare_branch_sum(sa, {"sa3": sa["sa3"].clone()})["status"] == "pass")
    case("GB:rounding_pass", vc.compare_branch_sum(sa, {"sa3": sa["sa3"] * (1 + 1e-8)})["status"] == "pass")
    local = sa["sa3"].clone()
    local[:, 2, :] += 1e-3
    r = vc.compare_branch_sum(sa, {"sa3": local})
    case("GB:channel_local_fail", r["status"] == "fail" and "channel:2" in r["failing_units"]
         and r["numeric"] == ["branch_sum"], str(r))
    r = vc.compare_branch_sum(sa, {"other": sa["sa3"]})
    case("GB:keys_fail", r["status"] == "fail" and r["structural"] == ["grad_keys"], str(r))
    r = vc.compare_branch_sum({"sa3": None}, {"sa3": None})
    case("GB:both_none_error", r["status"] == "error" and r["structural"] == ["empty_comparison"], str(r))
    r = vc.compare_branch_sum(sa, {"sa3": None})
    case("GB:one_none_fail", r["status"] == "fail" and r["structural"] == ["none_vs_tensor"], str(r))
    r = vc.compare_branch_sum(sa, {"sa3": sa["sa3"].float()})
    case("GB:dtype_fail", r["status"] == "fail" and r["structural"] == ["grad_dtype"], str(r))
    r = vc.compare_branch_sum(sa, {"sa3": torch.ones(1, 4, 6, dtype=torch.float64)})
    case("GB:shape_fail", r["status"] == "fail" and r["structural"] == ["grad_shape"], str(r))
    bad = sa["sa3"].clone()
    bad[0, 0, 0] = float("inf")
    case("GB:non_finite_error", vc.compare_branch_sum(sa, {"sa3": bad})["status"] == "error")
    zeros = torch.zeros(1, 2, 1, dtype=torch.float64)
    r = vc.compare_branch_sum({"sa3": zeros}, {"sa3": zeros + 1e-3})
    case("GB:zero_whole_fail", r["status"] == "fail" and r["units"]["whole"] is None
         and "zero_reference_mismatch" in r["structural"], str(r))
    case("GB:zero_both_pass", vc.compare_branch_sum({"sa3": zeros}, {"sa3": zeros.clone()})["units"]["whole"] == 0.0)
    a = torch.tensor([[[1.0], [0.0]]], dtype=torch.float64)
    b = torch.tensor([[[1.0], [1e-9]]], dtype=torch.float64)
    r = vc.compare_branch_sum({"sa3": a}, {"sa3": b})
    case("GB:zero_channel_fail", r["status"] == "fail" and r["units"]["channel:1"] is None
         and r["failing_units"] == ["channel:1"] and "zero_reference_mismatch" in r["structural"], str(r))
    single = torch.full((1, 1, 1), 1e6, dtype=torch.float64)
    r = vc.compare_branch_sum({"sa3": single}, {"sa3": single + 1})
    case("GB:at_b_tol_pass", r["status"] == "pass" and r["units"]["whole"] == vc.B_TOL, str(r))
    case("GB:above_b_tol_fail", vc.compare_branch_sum({"sa3": single}, {"sa3": single + 2})["status"] == "fail")

    # G-P.
    case("GP:rel_defined", vc.rel_pair({"x": d(2.0)}, {"x": d(3.0)}, ["x"]) == {"value": 0.5, "kind": "defined"})
    case("GP:rel_both_zero", vc.rel_pair({"x": t(0.0)}, {"x": t(0.0)}, ["x"]) == {"value": 0.0, "kind": "both_zero"})
    case("GP:rel_undefined", vc.rel_pair({"x": t(0.0)}, {"x": t(1.0)}, ["x"]) == {"value": None, "kind": "undefined"})
    case("GP:rel_structural", vc.rel_pair({"x": t(1.0)}, {"x": None}, ["x"])["kind"] == "structural"
         and vc.rel_pair({"x": t(1.0)}, {}, ["x"])["reason"] == "grad_keys")
    case("GP:rel_non_finite", vc.rel_pair({"x": t(1.0)}, {"x": t(float("inf"))}, ["x"])["kind"] == "non_finite")
    case("GP:rel_empty", vc.rel_pair({"x": None}, {"x": None}, ["x"])["kind"] == "empty")
    r = vc.noise_of([{"x": d(1.0)}, {"x": d(1.5)}, {"x": d(1.25)}], ["x"])
    case("GP:noise_largest_pair", r["state"] == "defined" and r["value"] == 0.5 and len(r["pairs"]) == 3, str(r))
    case("GP:noise_undefined", vc.noise_of([{"x": t(0.0)}, {"x": t(1.0)}, {"x": t(0.0)}], ["x"])["state"] == "undefined")
    case("GP:noise_error", vc.noise_of([{"x": t(1.0)}, {"x": None}, {"x": t(1.0)}], ["x"])["state"] == "error")
    case("GP:threshold", vc.dp_threshold(1e-5) == vc.DP_FLOOR and vc.dp_threshold(2e-4) == 10.0 * 2e-4)
    case("GP:d_p1_boundary", (vc.d_p1_met(0.999e-3, 1e-3), vc.d_p1_met(1e-3, 1e-3), vc.d_p1_met(1.001e-3, 1e-3),
                              vc.d_p1_met(None, 1e-3), vc.d_p1_met(1.0, None)) == (False, True, True, False, False))
    case("GP:d_p2_boundary", (vc.d_p2_met(0.999e-3, 1e-3), vc.d_p2_met(1e-3, 1e-3), vc.d_p2_met(1.001e-3, 1e-3))
         == (True, False, False))
    case("GP:no_k_gp", "K_GP" not in vc.G_CANDIDATES and not hasattr(vc, "K_GP"))
    r = vc.auxiliary_ratios(2e-3, 3e-3, 1e-3)
    case("GP:auxiliary_record", abs(r["realised_over_threshold"] - 2.0) < 1e-12
         and abs(r["d_p1_over_threshold"] - 3.0) < 1e-12
         and vc.auxiliary_ratios(None, 1.0, None) == {"realised_over_threshold": None, "d_p1_over_threshold": None})

    # Detection tests, record-only negatives, effective size, N3, logits.
    held = {"a": True}
    case("GD:error_first", vc.classify_detection(error="x", prerequisites={"a": False}, evidence=True)
         == {"detection_test": "error", "reason": "x"})
    case("GD:not_evaluated", vc.classify_detection(error=None, prerequisites={"a": None, "b": True}, evidence=True)
         == {"detection_test": "not_evaluated", "reason": ["a"]})
    case("GD:detected_missed", vc.classify_detection(error=None, prerequisites=held, evidence=True)["detection_test"]
         == "detected" and vc.classify_detection(error=None, prerequisites=held, evidence=False)["detection_test"]
         == "missed")
    effect = vc.record_only_effect
    case("GD:record_only_table",
         (effect({"detection_test": "detected"}), effect({"detection_test": "missed"}),
          effect({"detection_test": "not_evaluated", "reason": ["realised_change_nonzero"]}),
          effect({"detection_test": "not_evaluated", "reason": ["realised_change_nonzero", "d_p2"]}),
          effect({"detection_test": "not_evaluated", "reason": ["d_p2"]}),
          effect({"detection_test": "error", "reason": "x"}), effect({}))
         == ("ignored", "ignored", "ignored", "measurement_invalid", "measurement_invalid", "error",
             "measurement_invalid"))
    size = 1e-3
    case("GD:effective_boundary",
         (vc.effective_ok(0.9 * size, size), vc.effective_ok(1.1 * size, size), vc.effective_ok(0.89 * size, size),
          vc.effective_ok(1.11 * size, size), vc.effective_ok(None, size), vc.effective_ok(float("inf"), size))
         == (True, True, False, False, False, False))
    case("GD:logits_boundary", (vc.logits_detected(0.5e-5), vc.logits_detected(vc.LOGITS_TOL),
                                vc.logits_detected(2e-5)) == (False, False, True))

    def n3(**changes):
        args = dict(comparison_outcome="numeric_fail", normal_control=True, attributed=True, realised_n3=1e-2,
                    realised_n3c=1e-5)
        args.update(changes)
        return vc.n3_detection(**args)

    case("GN:detected", n3()["detection_test"] == "detected")
    case("GN:ratio_boundary", (n3(realised_n3=1.0, realised_n3c=0.01)["detection_test"],
                               n3(realised_n3=0.99, realised_n3c=0.01)["detection_test"]) == ("detected", "missed"))
    case("GN:n3c_zero", n3(realised_n3c=0.0)["detection_test"] == "detected" and n3(realised_n3c=0.0)["ratio_met"])
    r = n3(realised_n3c=None)
    case("GN:n3c_undefined", r["detection_test"] == "not_evaluated" and r["ratio_met"] is None
         and "realised_change_defined" in r["reason"], str(r))
    r = n3(realised_n3=None)
    case("GN:n3_undefined", r["detection_test"] == "not_evaluated" and r["ratio_met"] is None, str(r))
    r = n3(realised_n3=0.0, realised_n3c=0.0)
    case("GN:n3_zero", r["detection_test"] == "not_evaluated" and r["reason"] == ["realised_change_nonzero"], str(r))
    case("GN:prerequisites", n3(normal_control=False)["detection_test"] == "not_evaluated"
         and n3(attributed=False)["detection_test"] == "not_evaluated")
    case("GN:comparison_error", n3(comparison_outcome="error")["detection_test"] == "error")
    case("GN:not_failing_is_missed", n3(comparison_outcome="pass")["detection_test"] == "missed")

    # H1: just below, equal to and just above the limit; the states that are not an unmet H1.
    def at(value):
        return {"value": value, "kind": "defined"}

    limit = vc.H1_LIMIT
    r = [vc.h1_unit([at(0.0), at(v)]) for v in (0.999e-3, limit, 1.001e-3)]
    case("H1:boundary", [x["met"] for x in r] == [True, True, False] and r[1]["max"] == limit, str(r))
    r = vc.h1_unit([at(0.0), {"value": None, "kind": "reference_norm_zero"}])
    case("H1:undefined_not_met", r == {"state": "judged", "max": None, "undefined": True, "met": False}, str(r))
    case("H1:both_zero_met", vc.h1_unit([{"value": 0.0, "kind": "both_zero"}])["met"] is True)
    case("H1:structural_error", vc.h1_unit([at(0.0), {"value": None, "kind": "structural"}]) == {"state": "error"})
    case("H1:non_finite_error", vc.h1_unit([{"value": None, "kind": "non_finite"}]) == {"state": "error"})
    case("H1:distance", vc.g_distance({"x": d(2.0)}, {"x": d(3.0)}, ["x"]) == {"value": 0.5, "kind": "defined"}
         and vc.g_distance({"x": d(2.0)}, {"x": None}, ["x"])["kind"] == "structural"
         and vc.g_distance({"x": d(0.0)}, {"x": d(1.0)}, ["x"]) == {"value": None, "kind": "reference_norm_zero"}
         and vc.g_distance({"x": d(float("inf"))}, {"x": d(1.0)}, ["x"])["kind"] == "non_finite")

    # W2 / H4: a record, with the ratio and the sample size.
    units = {"whole": ["w"]}
    same = [{"w": t(1.0, 1.0)} for _ in range(3)]
    row = vc.w2_rows({"w": t(1.0, 1.0)}, same, units)["whole"]
    case("W2:within_zero_equal", (row["state"], row["ratio"], row["h4_review"], row["n_production"])
         == ("met", None, False, 3), str(row))
    row = vc.w2_rows({"w": t(1.0, 1.1)}, same, units)["whole"]
    case("W2:within_zero_differs", (row["state"], row["h4_review"]) == ("not_met_needs_investigation", True), str(row))
    spread = [{"w": t(1.0, 1.0)}, {"w": t(1.0, 1.001)}, {"w": t(1.0, 1.002)}]
    row = vc.w2_rows({"w": t(1.0, 1.001)}, spread, units)["whole"]
    case("W2:normal_ratio", row["state"] == "met" and row["h4_review"] is False and row["ratio"] is not None, str(row))
    row = vc.w2_rows({"w": t(1.0, 1.1)}, spread, units)["whole"]
    case("W2:h4_review", (row["state"], row["h4_review"]) == ("not_met_needs_investigation", True), str(row))
    row = vc.w2_rows({"w": t(0.0, 0.0)}, spread, units)["whole"]
    case("W2:undefined", (row["state"], row["ratio"], row["h4_review"]) == ("undefined", None, None), str(row))

    # Priority, the fixed values, and what must not move.
    case("GS:priority", vc.worst_status(["needs_review", "inconclusive", "fail", "pass"]) == "fail"
         and vc.worst_status(["fail", "error"]) == "error"
         and vc.worst_status(["needs_review", "inconclusive"]) == "inconclusive"
         and vc.worst_status(["pass", "needs_review"]) == "needs_review")
    case("GS:candidates", vc.G_CANDIDATES == {
        "R_REVIEW": 1e-6, "B_TOL": 1e-6, "DP_FACTOR": 10.0, "DP_FLOOR": 1e-3, "H1_LIMIT": 1e-3, "N3_RATIO": 100.0,
        "NEAR_ZERO_REF": 1e-12, "NEAR_ZERO_DIFF": 1e-10, "LOGITS_TOL": 1e-5, "N12_SIZE_GP_REQUIRED": 1e-2,
        "N12_SIZE_GP_RECORD": 1e-3} and vc.G_RULES_VERSION == "9" and vc.W2_FACTOR == 1.5
        and vc.G_EFFECTIVE_RANGE == (0.9, 1.1) and vc.B_MARGIN_REVIEW == 1e-7)
    case("GS:l1_unchanged", (vc.T_MIN, vc.T_MAX, vc.NOISE_INCONCLUSIVE, vc.TOL_PARAM_REL, vc.NEAR_ZERO_OTHER)
         == (1e-5, 2e-4, 1e-4, 1e-3, 1e-10))
    case("GS:catalog_counts", len(vc.expected_cases("V1")) == 229 and len(vc.expected_cases("V2")) == 122
         and sum(len(vc.V2_CASES[v]) for v in ("V-GRAD-4", "V-GRAD-2", "V-GRAD-3", "V-VID-1", "V-ADP-3", "V-SR-2")) == 41)


def main() -> int:
    results = run_cases()
    missing = [c for c in vc.SELFTEST_CASES if c not in results]
    unknown = [c for c in results if c not in vc.SELFTEST_CASES]
    for name in vc.SELFTEST_CASES:
        ok, detail = results.get(name, (False, "not run"))
        print(json.dumps({"case": name, "status": "pass" if ok else "fail", "detail": detail[:500]}))
    failed = [c for c, (ok, _) in results.items() if not ok]
    summary = {"summary": "s5_19_selftest", "harness_version": vc.HARNESS_VERSION, "cases": len(vc.SELFTEST_CASES),
               "failed": failed, "missing": missing, "unknown": unknown,
               "status": "pass" if not (failed or missing or unknown) else "fail"}
    print(json.dumps(summary))
    return 0 if summary["status"] == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
