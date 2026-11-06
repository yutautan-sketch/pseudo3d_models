"""S5-19 S19-4e-3 step 2a: the functions moved to s5_19_verify_common give the results of their source (CPU, synthetic).

Integration spec B4, B7. A record for the code audit, run once by hand: not part of V1 or V2, and V2 does not depend on
it. It imports the frozen record-only script, so it first compares that script with the SHA-256 the spec names. Reads no
data, no checkpoint, no run. Prints one JSON line per check and a final summary line; exit 0 only when all agree.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_port_2a.py; echo "exit=$?"
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SOURCE = HERE / "check_dummy_s5_19_v2_discrimination.py"
SOURCE_SHA256 = "38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131"


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def main() -> int:
    import torch

    source_ok = hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256
    print(json.dumps({"check": "source_sha256", "status": "pass" if source_ok else "fail"}))
    if not source_ok:
        print(json.dumps({"summary": "s5_19_port_2a", "status": "fail", "failed": ["source_sha256"]}))
        return 4

    import check_dummy_s5_19_v2_design_measure as dm
    import check_dummy_s5_19_v2_discrimination as src
    import check_dummy_s5_19_v2_noise_diag as diag
    import check_dummy_s5_19_v2_reference_check as rc
    import s5_19_verify_common as vc

    failed: list[str] = []

    def same(name: str, new, old) -> None:
        ok = canonical(new) == canonical(old)
        if not ok:
            failed.append(name)
        print(json.dumps({"check": name, "status": "pass" if ok else "fail",
                          "detail": "" if ok else f"new={canonical(new)[:300]} old={canonical(old)[:300]}"}))

    def t(*v):
        return torch.tensor(v, dtype=torch.float32)

    def d(*v):
        return torch.tensor(v, dtype=torch.float64)

    same("candidates", vc.G_CANDIDATES, src.CANDIDATES_BY_SCOPE["grad2"])
    same("constants", (vc.W2_FACTOR, vc.G_EFFECTIVE_RANGE), (rc.W2_FACTOR, dm.EFFECTIVE_RANGE))

    expected = ["a.w", "a.b", "c.w"]
    groups = {"a.w": "A", "a.b": "A", "c.w": "C"}
    base = OrderedDict([("a.w", t(1.0, 2.0)), ("a.b", t(3.0)), ("c.w", t(4.0, 5.0))])

    def mod(**changes):
        out = OrderedDict((k, v.clone()) for k, v in base.items())
        out.update(changes)
        return out

    none_all = OrderedDict((k, None) for k in base)
    tiny = mod(**{"a.b": t(0.0)})
    zero_group = mod(**{"c.w": t(0.0, 0.0)})
    exact_inputs = {
        "identical": (base, mod()), "signed_zero": (mod(**{"a.b": t(0.0)}), mod(**{"a.b": t(-0.0)})),
        "rounding": (base, mod(**{"a.w": t(1.0 + 1e-7, 2.0)})), "clear": (base, mod(**{"a.w": t(1.01, 2.0)})),
        "keys": (base, OrderedDict(list(base.items())[:2])), "none": (base, mod(**{"a.b": None})),
        "dtype": (base, mod(**{"a.b": t(3.0).double()})), "shape": (base, mod(**{"a.b": t(3.0, 3.0)})),
        "non_finite": (base, mod(**{"a.b": t(float("nan"))})), "empty": (none_all, none_all),
        "empty_group": (mod(**{"c.w": None}), mod(**{"c.w": None})), "both_none": (mod(**{"a.b": None}), mod(**{"a.b": None})),
        "tiny_in": (tiny, mod(**{"a.b": t(1e-11)})), "tiny_out": (tiny, mod(**{"a.b": t(1e-9)})),
        "zero_group": (zero_group, mod(**{"c.w": t(1e-3, 0.0)})),
    }
    for name, (ref, other) in exact_inputs.items():
        same(f"compare_exact:{name}", vc.compare_exact(ref, other, expected, groups),
             src.compare_exact(ref, other, expected, groups))

    sa = torch.ones(1, 4, 5, dtype=torch.float64)
    local = sa.clone()
    local[:, 2, :] += 1e-3
    bad = sa.clone()
    bad[0, 0, 0] = float("inf")
    zeros = torch.zeros(1, 2, 1, dtype=torch.float64)
    branch_inputs = {
        "identical": ({"sa3": sa}, {"sa3": sa.clone()}), "rounding": ({"sa3": sa}, {"sa3": sa * (1 + 1e-8)}),
        "local": ({"sa3": sa}, {"sa3": local}), "keys": ({"sa3": sa}, {"x": sa}), "both_none": ({"sa3": None}, {"sa3": None}),
        "one_none": ({"sa3": sa}, {"sa3": None}), "dtype": ({"sa3": sa}, {"sa3": sa.float()}),
        "shape": ({"sa3": sa}, {"sa3": torch.ones(1, 4, 6, dtype=torch.float64)}), "non_finite": ({"sa3": sa}, {"sa3": bad}),
        "zero_whole": ({"sa3": zeros}, {"sa3": zeros + 1e-3}), "zero_both": ({"sa3": zeros}, {"sa3": zeros.clone()}),
        "zero_channel": ({"sa3": torch.tensor([[[1.0], [0.0]]], dtype=torch.float64)},
                         {"sa3": torch.tensor([[[1.0], [1e-9]]], dtype=torch.float64)}),
    }
    for name, (ref, other) in branch_inputs.items():
        same(f"compare_branch_sum:{name}", vc.compare_branch_sum(ref, other), src.compare_branch_sum(ref, other))

    pairs = {"defined": ({"x": d(2.0)}, {"x": d(3.0)}), "both_zero": ({"x": t(0.0)}, {"x": t(0.0)}),
             "undefined": ({"x": t(0.0)}, {"x": t(1.0)}), "none": ({"x": t(1.0)}, {"x": None}), "keys": ({"x": t(1.0)}, {}),
             "non_finite": ({"x": t(1.0)}, {"x": t(float("inf"))}), "empty": ({"x": None}, {"x": None})}
    for name, (a, b) in pairs.items():
        same(f"rel_pair:{name}", vc.rel_pair(a, b, ["x"]), src.rel_pair(a, b, ["x"]))
    for name, runs in {"defined": [{"x": d(1.0)}, {"x": d(1.5)}, {"x": d(1.25)}],
                       "undefined": [{"x": t(0.0)}, {"x": t(1.0)}, {"x": t(0.0)}],
                       "error": [{"x": t(1.0)}, {"x": None}, {"x": t(1.0)}]}.items():
        same(f"noise_of:{name}", vc.noise_of(runs, ["x"]), src.noise_of(runs, ["x"]))
    for noise in (0.0, 1e-5, 1e-4, 2e-4, 1.0):
        same(f"dp_threshold:{noise}", vc.dp_threshold(noise), src.dp_threshold(noise))
    for name, kw in {"error": dict(error="x", prerequisites={"a": False}, evidence=True),
                     "not_evaluated": dict(error=None, prerequisites={"a": None, "b": True}, evidence=True),
                     "detected": dict(error=None, prerequisites={"a": True}, evidence=True),
                     "missed": dict(error=None, prerequisites={"a": True}, evidence=False)}.items():
        same(f"classify_detection:{name}", vc.classify_detection(**kw), src.classify_detection(**kw))
    for args in ((2e-3, 3e-3, 1e-3), (None, 1.0, 1e-3), (1.0, 1.0, None), (1.0, None, 0.0)):
        same(f"auxiliary_ratios:{args}", vc.auxiliary_ratios(*args), src.auxiliary_ratios(*args))
    for row in ({"detection_test": "detected"}, {"detection_test": "missed"}, {"detection_test": "error"}, {},
                {"detection_test": "not_evaluated", "reason": ["realised_change_nonzero"]},
                {"detection_test": "not_evaluated", "reason": ["realised_change_nonzero", "d_p2"]}):
        same(f"record_only_effect:{canonical(row)}", vc.record_only_effect(row), src.record_only_effect(row))
    for value in (None, float("inf"), 0.89e-3, 0.9e-3, 1e-3, 1.1e-3, 1.11e-3):
        same(f"effective_ok:{value}", vc.effective_ok(value, 1e-3), src.effective_ok(value, 1e-3))

    units = {"whole": ["w"]}
    spread = [{"w": t(1.0, 1.0)}, {"w": t(1.0, 1.001)}, {"w": t(1.0, 1.002)}]
    same_runs = [{"w": t(1.0, 1.0)} for _ in range(3)]
    for name, (reference, runs) in {"zero_equal": ({"w": t(1.0, 1.0)}, same_runs), "zero_diff": ({"w": t(1.0, 1.1)}, same_runs),
                                    "ratio": ({"w": t(1.0, 1.001)}, spread), "h4": ({"w": t(1.0, 1.1)}, spread),
                                    "undefined": ({"w": t(0.0, 0.0)}, spread)}.items():
        same(f"w2_rows:{name}", vc.w2_rows(reference, runs, units), src.w2_rows(reference, runs, units))
    for name, (a, b) in {"defined": ({"x": d(2.0)}, {"x": d(3.0)}), "none": ({"x": d(2.0)}, {"x": None}),
                         "zero": ({"x": d(0.0)}, {"x": d(1.0)}), "both_none": ({"x": None}, {"x": None}),
                         "inf": ({"x": d(float("inf"))}, {"x": d(1.0)})}.items():
        same(f"g_distance:{name}", vc.g_distance(a, b, ["x"]), dm.distance(a, b, ["x"]))
    for args in ((1.0, 2.0), (0.0, 0.0), (1.0, 0.0), (float("inf"), 1.0)):
        same(f"g_relative:{args}", vc.g_relative(*args), diag.relative(*args))

    status = "fail" if failed else "pass"
    print(json.dumps({"summary": "s5_19_port_2a", "status": status, "failed": failed}))
    return 0 if status == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
