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
