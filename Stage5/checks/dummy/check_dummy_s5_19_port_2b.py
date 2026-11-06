"""S5-19 S19-4e-3 step 2b: the functions moved to s5_19_v2_g_path give the results of their sources (CPU, synthetic).

Integration spec B4, B7. A record for the code audit, run once by hand: not part of V1 or V2, and V2 does not depend on
it. The record classification (`evaluate_g_records`) is not compared: spec B6.0 changes it on purpose, and it is checked
by check_dummy_s5_19_v2_g_selftest.py. Reads no data, no checkpoint, no run. One JSON line per check, then a summary;
exit 0 only when all agree.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_port_2b.py; echo "exit=$?"
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _path in (str(HERE.parents[1]), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

SOURCE = HERE / "check_dummy_s5_19_v2_discrimination.py"
SOURCE_SHA256 = "38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131"


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def main() -> int:
    import torch

    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        print(json.dumps({"summary": "s5_19_port_2b", "status": "fail", "failed": ["source_sha256"]}))
        return 4
    print(json.dumps({"check": "source_sha256", "status": "pass"}))

    import check_dummy_s5_19_v2_design_measure as dm
    import check_dummy_s5_19_v2_determinism_check as dc
    import check_dummy_s5_19_v2_discrimination as src
    import check_dummy_s5_19_v2_layer_isolation as li
    import check_dummy_s5_19_v2_noise_diag as diag
    import check_dummy_s5_19_v2_reference_check as rc
    import s5_19_v2_g_path as gp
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

    same("constants", (gp.ORDER, gp.OPS, gp.D_CALLS_PER_OP, gp.D_PROD_REPEATS, gp.UPSTREAM_SEED, gp.U0_GPU_SEED,
                       gp.U1_SEEDS, gp.U2_REL_CANDIDATE, gp.U3_REL_CANDIDATE, gp.FORWARD_REL_CANDIDATE),
         (dm.ORDER, rc.OPS, rc.D_CALLS_PER_OP, rc.D_PROD_REPEATS, rc.UPSTREAM_SEED, rc.U0_GPU_SEED, rc.U1_SEEDS,
          rc.U2_REL_CANDIDATE, rc.U3_REL_CANDIDATE, rc.FORWARD_REL_CANDIDATE))
    same("settings", (gp.D1_CONFIG, gp.DEFAULT_CONFIG), (dc.requested("D1"), li.DEFAULT_CONFIG))
    same("negative_sizes", (gp.T3_SIZES, gp.T4_EPS_R, gp.T4_EPS_P, gp.N12_SIZES_R, gp.N12_SIZES_P, gp.GP_SYSTEMATIC,
                            gp.N1G_SIZE, gp.SEED_BASE, gp.SR2_BATCH),
         (src.T3_SIZES, src.T4_EPS_R, src.T4_EPS_P, src.N12_SIZES_R, src.N12_SIZES_P["grad2"], src.GP_SYSTEMATIC,
          src.N1G_SIZE, src.SEED_BASE, src.SR2_BATCH))
    same("conditions", (gp.TYPES, gp.CONDITIONS, gp.KIND, gp.OFFSET, gp.SUBSET, gp.FAMILY, gp.TARGETS),
         (src.TYPES, src.CONDITIONS, src.KIND, src.OFFSET, src.SUBSET, src.FAMILY, src.TARGETS))
    # V-GRAD-2 as in the limited revalidation (scope grad2); the other five types as in the full scope.
    new_passes, old_passes, new_neg, old_neg = {}, {}, {}, {}
    for target in gp.TARGETS:
        scope = "grad2" if ":V-GRAD-2:" in target else "full"
        new_passes[target], old_passes[target] = gp.expected_passes(target), src.expected_passes(target, scope)
        new_neg[target], old_neg[target] = gp.expected_negatives(target), src.expected_negatives(target, scope)
    same("expected_passes", new_passes, old_passes)
    same("expected_negatives", new_neg, old_neg)
    same("seed_of", [gp.seed_of(c, n, j, r) for c in gp.CONDITIONS for n in (1, 10, 21, 23) for j in (1, 2) for r in (0, 2)],
         [src.seed_of(c, n, j, r) for c in gp.CONDITIONS for n in (1, 10, 21, 23) for j in (1, 2) for r in (0, 2)])
    same("group_of", [gp.group_of(n) for n in ("pointnext.encoder.encoder.2.x", "pointnext.decoder.decoder.3.x",
                                               "pointnext.head.0.w", "s519_context.fusion.w", "other.w")],
         [diag.group_of(n) for n in ("pointnext.encoder.encoder.2.x", "pointnext.decoder.decoder.3.x",
                                     "pointnext.head.0.w", "s519_context.fusion.w", "other.w")])
    src.register_conditions()
    same("deterministic_units", {c: sorted(gp.deterministic_units(c)) for c in gp.CONDITIONS},
         {c: sorted(dm.deterministic_units(c)) for c in gp.CONDITIONS})
    names = ["pointnext.encoder.encoder.1.w", "pointnext.head.0.w", "s519_context.fusion.w"]
    same("units_of", gp.units_of(names, "all"), dm.units_of(names, "all"))
    same("units_of_sa3", gp.units_of(["sa3"], "sa3"), dm.units_of(["sa3"], "sa3"))
    reference = OrderedDict([("pointnext.encoder.encoder.1.w", t(1.0, 2.0)), ("pointnext.head.0.w", t(0.5)),
                             ("s519_context.fusion.w", t(0.25, 0.5)), ("s519_context.fusion.b", t(0.0))])
    keys = list(reference)
    for cid, family in (("V-GRAD-4:C1-1", "all"), ("V-GRAD-4:C0", "all"), ("V-GRAD-2:C1-1", "context")):
        family_names = keys if family == "all" else [n for n in keys if n.startswith("s519_context.")]
        same(f"choose_targets:{cid}", gp.choose_targets(reference, family_names, family, cid),
             dm.choose_targets(reference, family_names, family, cid))
    sa3 = {"sa3": torch.tensor([[[1.0, 2.0], [0.0, 0.0], [0.5, 0.1]]], dtype=torch.float32)}
    same("choose_targets:sa3", gp.choose_targets(sa3, ["sa3"], "sa3", "V-GRAD-3:C1-4"),
         dm.choose_targets(sa3, ["sa3"], "sa3", "V-GRAD-3:C1-4"))

    def tensors(value):
        return {k: v.tolist() for k, v in value.items()}
    scope = {"kind": "whole", "members": keys[:3]}
    new_error, new_norm = gp.make_error(reference, keys, scope, 1e-3, 123, "all")
    old_error, old_norm = dm.make_error(reference, keys, scope, 1e-3, 123, "all")
    same("make_error", (tensors(new_error), new_norm), (tensors(old_error), old_norm))
    channel = {"kind": "channel", "channel": 2, "norm": 0.5}
    new_e3, new_n3 = gp.make_error(sa3, ["sa3"], channel, 1e-2, 5, "sa3")
    old_e3, old_n3 = dm.make_error(sa3, ["sa3"], channel, 1e-2, 5, "sa3")
    same("make_error:sa3", (tensors(new_e3), new_n3), (tensors(old_e3), old_n3))
    new_q, new_eff = gp.apply_error(reference, new_error)
    old_q, old_eff = dm.apply_error(reference, old_error)
    same("apply_error", ({k: v.tolist() for k, v in new_q.items()}, new_eff),
         ({k: v.tolist() for k, v in old_q.items()}, old_eff))
    same("tensor_sha256", gp.tensor_sha256(t(1.0, 2.0)), rc.tensor_sha256(t(1.0, 2.0)))
    same("hash_grads", gp.hash_grads({"a": t(1.0), "b": None}), dc.hash_grads({"a": t(1.0), "b": None}))
    same("line_sha256", gp.line_sha256({"a": 1, "b": [2.5, None]}), rc.line_sha256({"a": 1, "b": [2.5, None]}))
    same("not_identical", gp.not_identical([{"a": "x", "b": "y"}, {"a": "x", "b": "z"}]),
         dc.not_identical([{"a": "x", "b": "y"}, {"a": "x", "b": "z"}]))
    same("synthetic_args", [[a.tolist() for a in gp.synthetic_args(k, 0, "cpu")] for k in gp.OPS],
         [[a.tolist() for a in rc.synthetic_args(k, 0, "cpu")] for k in rc.OPS])
    held = {"normal_control": True, "injection_attributed": True}
    for kw in (dict(error="x", forward_finite=True, expected_exception=None, prerequisites=held),
               dict(error=None, forward_finite=False, expected_exception="c", prerequisites=held),
               dict(error=None, forward_finite=True, expected_exception="c", prerequisites=held),
               dict(error=None, forward_finite=True, expected_exception=None, prerequisites=held)):
        same(f"adp3_early_result:{kw['error']}:{kw['forward_finite']}:{kw['expected_exception']}",
             gp.adp3_early_result(**kw), src.adp3_early_result(**kw))
    for cmp_, target in (({"status": "error"}, "whole"), ({"status": "fail", "failing_units": ["whole"]}, "whole"),
                         ({"status": "fail", "failing_units": ["x"]}, "whole"), ({"status": "pass"}, "whole"),
                         ({"status": "needs_review"}, "whole")):
        same(f"gr_outcome:{cmp_['status']}:{cmp_.get('failing_units')}", gp.gr_outcome(cmp_, target),
             src.gr_outcome(cmp_, target))
    # The measured formula against the helpers of step 2a that replaced it inline (spec B7).
    for v3, n3c in ((1.0, 0.01), (0.99, 0.01), (1e-3, 0.0), (None, 1.0), (1.0, None), (0.0, 0.0)):
        old_ratio = None if n3c is None or v3 is None else (v3 > 0 if n3c == 0 else v3 >= src.N3_RATIO * n3c)
        same(f"n3_ratio:{v3}:{n3c}", vc.n3_detection(comparison_outcome="numeric_fail", normal_control=True,
                                                     attributed=True, realised_n3=v3, realised_n3c=n3c)["ratio_met"],
             old_ratio)
    status = "fail" if failed else "pass"
    print(json.dumps({"summary": "s5_19_port_2b", "status": status, "failed": failed}))
    return 0 if status == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
