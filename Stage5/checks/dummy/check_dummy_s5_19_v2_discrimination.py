"""S5-19 S19-4e-3: discrimination check of the candidate G comparison rules ("version 9 draft", report sections
118, 120, 122, 124, 125). RECORD ONLY.

Nothing here changes the verification spec, the shared comparator (s5_19_verify_common) or any V2 case / verdict, and
nothing here is a V2 pass / fail or an adopted rule or threshold. The candidate comparison functions live in this
script. The values come from synthetic inputs and this implementation / environment and are not generalised.

Processes (one target each, in this order; report 122.1 / 122.4):
    U0-R              U0 under D1 (cuDNN deterministic, read back)
    U0-P              U0 with nothing requested for determinism (read back)
    FIX:V-SR-2:<p>    the save / resume fixture of V-SR-2, built once per preset (training CLI, 1 epoch; as V-SR-2)
    R:<case>          G-R: reference backward + D1. Gates (U0-R line, identity, U2_U3), the normal trial
                      (R,Q,R,Q,R,Q,R,R) with per-pass hashes, W1 (R x5 and Q x3 each reproduce), the normal G-R
                      comparison (R1 vs Q1), the H1 reference file (R1 / Q1 gradients + manifest), then the negatives
    P:<case>          G-P: production path, nothing requested. Gates (U0-P line, identity, U2_U3), the normal trial,
                      the production normal checks (forward F and the case's existing checks), noise and D_P2, H1
                      against the R file (manifest checked, file deleted), then the negatives
for the 41 conditions V-GRAD-4 x9, V-GRAD-2 x8, V-GRAD-3 x2, V-VID-1 x9, V-ADP-3 x4, V-SR-2 x9 (93 processes,
1,150 logical passes; each process refuses to exceed its fixed pass count).

S5_19_DISCRIMINATION_SCOPE selects what is run; every mode refuses any other value (limited revalidation plan 4.1):
    full (default, also when unset)   the above, unchanged: G-P N1 / N2 of V-GRAD-2 at 1e-3, required
    grad2                             V-GRAD-2 x8 only: U0-R, U0-P, R / P x8, no FIX (18 processes, 480 logical passes).
                                      G-P N1 / N2 at 1e-2 required and at 1e-3 record-only (run first). Own schema and
                                      output directory; the summary adds the judgement table of the plan (5.1)
A scope only narrows the list of conditions: TYPES and the seeds stay as they are.

Negatives are recorded first and adopted later (report 122.1): a condition whose H1 is not judged, or not met, keeps
its G-R negative records but they do not count for the discrimination of its type. Each negative records its inner
outcome (numeric_fail / expected_checkpoint_error / logits_detected / needs_review / pass / error) apart from the
detection test (detected / missed / not_evaluated / error; report 120.3, 124.1, 125.2): error first; then
not_evaluated when a prerequisite (normal control, injection attribution, numeric effective size, a defined value, a
non-zero realised change where required) does not hold; then detected when the type's evidence holds; else missed.
A negative's inner fail never becomes the case's fail. Candidate values are fixed below before any measurement.

The summary (evaluate_records, report 127.2) checks, apart from collection: every required negative by id
(expected_negatives; missing / duplicated / unknown, a complete process with fewer passes than fixed), R negatives
adopted only with R and P both validly complete, H1 met on the matching file and clean provenance (one source for
the run, the FIX manifest each V-SR-2 R / P used), and the W2 / H4 representativeness record (never a stop). The
self test also runs these record checks on synthetic runs.

    CONFIRM_S5_19_V2_DISCRIMINATION=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \\
      [S5_19_DISCRIMINATION_SCOPE=grad2] bash checks/dummy/check_dummy_s5_19_v2_discrimination.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v2_design_measure as dm  # noqa: E402  (accepted: run_trial, perturbations, units)
import check_dummy_s5_19_v2_determinism_check as dc  # noqa: E402  (accepted: D1 setting, per-pass hashes)
import check_dummy_s5_19_v2_layer_isolation as li  # noqa: E402  (accepted: default-setting check)
import check_dummy_s5_19_v2_noise_diag as diag  # noqa: E402  (accepted: identity, groups, setups)
import check_dummy_s5_19_v2_reference_check as rc  # noqa: E402  (accepted: U0, setting_run, op checks)
import s5_19_verify_common as vc  # noqa: E402

SCHEMA = "s5_19_discrimination_v1"
RUN_ID_ENV = "S5_19_DISCRIMINATION_RUN_ID"
# Scopes (limited revalidation plan 4.1): full is the version 9 draft as measured in run 20261103T071400Z; grad2 is
# the limited revalidation of V-GRAD-2. Each has its own targets, negatives, candidates, schema and pass counts.
SCOPE_ENV = "S5_19_DISCRIMINATION_SCOPE"
SCOPES = ("full", "grad2")
SCHEMAS = {"full": SCHEMA, "grad2": "s5_19_discrimination_grad2_v1"}
WORK_ENV = "S5_19_VERIFY_WORK"

# ---- candidate values, fixed before any measurement (report 118.8 / 120.8); adopted or not afterwards ---------
R_REVIEW = 1e-6            # G-R: a non-zero difference at or below this everywhere -> needs_review
B_TOL = 1e-6               # G-R branch sum (V-GRAD-3): whole and every channel
DP_FACTOR, DP_FLOOR = 10.0, 1e-3   # G-P detection: >= max(DP_FLOOR, DP_FACTOR x noise)
H1_LIMIT = 1e-3            # reference vs production, whole and groups, R and Q
N3_RATIO = 100.0           # N3 realised change against N3c's
NEAR_ZERO_REF = vc.NEAR_ZERO_REF        # 1e-12 (inherited)
NEAR_ZERO_DIFF = vc.NEAR_ZERO_OTHER     # 1e-10 (inherited value; applied to the difference norm: a rule change)
LOGITS_TOL = vc.TOL_LOGITS_ABS          # 1e-5 (inherited)
CANDIDATES = {"R_REVIEW": R_REVIEW, "B_TOL": B_TOL, "DP_FACTOR": DP_FACTOR, "DP_FLOOR": DP_FLOOR,
              "H1_LIMIT": H1_LIMIT, "N3_RATIO": N3_RATIO, "NEAR_ZERO_REF": NEAR_ZERO_REF,
              "NEAR_ZERO_DIFF": NEAR_ZERO_DIFF, "LOGITS_TOL": LOGITS_TOL}

CANDIDATES_BY_SCOPE = {"full": CANDIDATES}
N12_SIZE_GP_RECORD, N12_SIZE_GP_REQUIRED = 1e-3, 1e-2       # grad2 only: record-only and required G-P N1 / N2
CANDIDATES_BY_SCOPE["grad2"] = {**CANDIDATES, "N12_SIZE_GP_REQUIRED": N12_SIZE_GP_REQUIRED,
                                "N12_SIZE_GP_RECORD": N12_SIZE_GP_RECORD}

T3_SIZES = (1e-3, 1e-2)
T4_EPS_R, T4_EPS_P = (1e-5, 1e-4, 1e-3), (1e-3,)
N12_SIZES_R = (1e-5, 1e-4, 1e-3)
# The size index j of the seed is the position here: 1e-3 keeps j = 1 (and its seed) in both scopes, 1e-2 is j = 2.
N12_SIZES_P = {"full": (1e-3,), "grad2": (N12_SIZE_GP_RECORD, N12_SIZE_GP_REQUIRED)}
GP_SYSTEMATIC = 1e-2
N1G_SIZE = 1e-3
SEED_BASE = 20261103

TYPES = ("V-GRAD-4", "V-GRAD-2", "V-GRAD-3", "V-VID-1", "V-ADP-3", "V-SR-2")
CONDITIONS = tuple(f"{t}:{p}" for t in TYPES for p in vc.V2_CASES[t])
KIND = {"V-GRAD-4": "parameters", "V-GRAD-2": "parameters", "V-ADP-3": "parameters", "V-GRAD-3": "sa3",
        "V-VID-1": "vid1", "V-SR-2": "sr2"}
OFFSET = {"V-GRAD-4": 1, "V-ADP-3": 1, "V-GRAD-2": 2}
SUBSET = {"V-GRAD-2": "s519_context."}
FAMILY = {"V-GRAD-4": "all", "V-GRAD-2": "context", "V-GRAD-3": "sa3", "V-VID-1": "all", "V-ADP-3": "all",
          "V-SR-2": "all"}
FIX_TARGETS = tuple(f"FIX:V-SR-2:{p}" for p in vc.V2_CASES["V-SR-2"])
TARGETS = ("U0-R", "U0-P") + FIX_TARGETS + tuple(x for c in CONDITIONS for x in (f"R:{c}", f"P:{c}"))
SR2_BATCH = ((6000, 5000), 15)          # V-SR-2's next-backward batch: sizes, S_INPUT offset (as V-SR-2)
GRAD2_CONDITIONS = tuple(c for c in CONDITIONS if c.startswith("V-GRAD-2:"))
FILES = ("checks/dummy/check_dummy_s5_19_v2_discrimination.py",
         "checks/dummy/check_dummy_s5_19_v2_discrimination.sh") + li.FILES


def resolve_scope(value: str | None) -> str:
    """Unset means full; anything else but a known scope is refused before any GPU process (plan 4.1)."""
    scope = "full" if value is None else value
    if scope not in SCOPES:
        raise SystemExit(f"{SCOPE_ENV} must be one of {SCOPES}, got {value!r}")
    return scope


def scope_conditions(scope: str) -> tuple[str, ...]:
    """Only the list of conditions is narrowed; TYPES stays as it is, so seed_of does not depend on the scope."""
    return CONDITIONS if scope == "full" else GRAD2_CONDITIONS


def scope_targets(scope: str) -> tuple[str, ...]:
    fixes = FIX_TARGETS if scope == "full" else ()
    return ("U0-R", "U0-P") + fixes + tuple(x for c in scope_conditions(scope) for x in (f"R:{c}", f"P:{c}"))


def expected_passes(target: str, scope: str = "full") -> int:
    """Logical passes per process (report 120.7 / 122.4, plan 4.3): 8 for the normal trial plus the negatives."""
    if not target.startswith(("R:", "P:")):
        return 0
    side, cid = target.split(":", 1)
    vid, preset = cid.split(":")
    extra = {"V-GRAD-4": (12, 4), "V-GRAD-2": (24 + (8 if preset.startswith("C2") else 0),
                                               4 * 2 * len(N12_SIZES_P[scope])), "V-ADP-3": (1, 1),
             "V-SR-2": (3, 3)}.get(vid, (0, 0))
    return 8 + (extra[0] if side == "R" else extra[1])


def expected_negatives(target: str, scope: str = "full") -> dict[str, dict[str, bool]]:
    """The negatives each R / P process must record (report 118.8, 120.5, 127.2-DISC-R1), by id. `not_applicable`
    is True where that negative may only be recorded as not applicable (V-GRAD-3 parameter type, N3 on C1);
    `record_only` where it is measured but does not count for discrimination (grad2's G-P N1 / N2 at 1e-3)."""
    if not target.startswith(("R:", "P:")):
        return {}
    side, cid = target.split(":", 1)
    vid, preset = cid.split(":")
    out: dict[str, dict[str, bool]] = {}

    def add(negative, size=None, not_applicable=False, record_only=False):
        out[negative_id(negative, size)] = {"not_applicable": not_applicable, "record_only": record_only}
    if side == "R":
        for name in ("global_systematic", "local_systematic", "parameter_systematic"):
            for size in T3_SIZES:
                add(f"T3:{name}", size, not_applicable=vid == "V-GRAD-3" and name == "parameter_systematic")
        if vid == "V-GRAD-4":
            for eps in T4_EPS_R:
                add("T4", eps)
        if vid == "V-GRAD-2":
            for which in ("N1", "N2"):
                for size in N12_SIZES_R:
                    add(which, size)
            add("N3", not_applicable=not preset.startswith("C2"))
        if vid == "V-ADP-3":
            add("V-ADP-3:stale_list")
        if vid == "V-SR-2":
            add("n1g", N1G_SIZE)
    else:
        if vid == "V-GRAD-4":
            for eps in T4_EPS_P:
                add("T4", eps)
        if vid == "V-GRAD-2":
            for which in ("N1", "N2"):
                for size in N12_SIZES_P[scope]:
                    add(which, size, record_only=scope == "grad2" and size == N12_SIZE_GP_RECORD)
        if vid in ("V-GRAD-3", "V-VID-1", "V-SR-2"):
            add("GP:global_systematic", GP_SYSTEMATIC)
        if vid == "V-ADP-3":
            add("V-ADP-3:stale_list")
        if vid == "V-SR-2":
            add("n1g", N1G_SIZE)
            add("n1")
            add("n2")
    return out


assert len(CONDITIONS) == 41 and len(TARGETS) == 93
assert sum(expected_passes(t) for t in TARGETS) == 1150
assert scope_targets("full") == TARGETS
assert len(scope_targets("grad2")) == 18 and sum(expected_passes(t, "grad2") for t in scope_targets("grad2")) == 480


class GateNotMet(rc.GateNotMet):
    """A prerequisite of this condition does not hold."""


class MappingFailed(RuntimeError):
    stage_state = "mapping_failed"


class BudgetExceeded(RuntimeError):
    stage_state = "budget_exceeded"


def sources() -> dict[str, str]:
    names = list(FILES) + sorted(str(p.relative_to(STAGE5)) for p in (STAGE5 / "stage5" / "s519").glob("*.py"))
    return {n: hashlib.sha256((STAGE5 / n).read_bytes()).hexdigest() if (STAGE5 / n).is_file() else "missing"
            for n in dict.fromkeys(names)}


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def work_root() -> Path:
    base = os.environ.get(WORK_ENV)
    if not base:
        raise RuntimeError(f"{WORK_ENV} is not set")
    root = Path(base) / "discrimination"
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_name(cid: str) -> str:
    return cid.replace(":", "_")


# ---- candidate comparison functions (pure; the self test exercises them on the CPU) ------------------------


def _norm(t) -> float:
    return float(t.double().norm())


def compare_exact(ref: dict, other: dict, expected: list[str], groups: dict[str, str]) -> dict[str, Any]:
    """G-R (report 120.2). Steps: expected keys -> None vs tensor -> dtype / shape -> finiteness -> both-None
    exclusion and empty checks -> exact value equality -> tiny / normal parameters, groups and whole. Structural and
    numeric reasons are kept apart; a non-zero difference at or below R_REVIEW everywhere is needs_review."""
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


def compare_branch_sum(ref: dict, other: dict) -> dict[str, Any]:
    """G-R for V-GRAD-3 (report 120.2): the SA3 feature gradient, whole and per channel (denominator: that
    channel's all-branch gradient norm, as channel_distances), against B_TOL."""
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


def rel_pair(front: dict, back: dict, names: list[str]) -> dict[str, Any]:
    """G-P relative L2 of back against front over `names` (report 122.3): structural / non_finite / empty are
    reported as such; a zero denominator gives 0 for no difference, else undefined (null). Never 0 or Infinity in
    place of an undefined value."""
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
    """The largest of the three pairs among the first three passes (report 120.4)."""
    pairs = [(0, 1), (0, 2), (1, 2)]
    rows = [rel_pair(passes[i], passes[j], names) for i, j in pairs]
    if any(r["kind"] in ("structural", "non_finite", "empty") for r in rows):
        return {"value": None, "state": "error", "pairs": rows}
    if any(r["value"] is None for r in rows):
        return {"value": None, "state": "undefined", "pairs": rows}
    return {"value": max(r["value"] for r in rows), "state": "defined", "pairs": [r["value"] for r in rows]}


def dp_threshold(noise_value: float) -> float:
    return max(DP_FLOOR, DP_FACTOR * noise_value)


def classify_detection(*, error: str | None, prerequisites: dict[str, Any], evidence: bool) -> dict[str, Any]:
    """Report 125.2: error first, then not_evaluated (a prerequisite not True), then detected / missed."""
    if error:
        return {"detection_test": "error", "reason": error}
    failed = sorted(k for k, v in prerequisites.items() if v is not True)
    if failed:
        return {"detection_test": "not_evaluated", "reason": failed}
    return {"detection_test": "detected" if evidence else "missed"}


def auxiliary_ratios(realised: float | None, difference: float | None, threshold: float | None) -> dict[str, Any]:
    """A record only (plan 3.2): no verdict uses these. The realised change and D_P1's difference have different
    partners and denominators, so neither is derived from the other."""
    def ratio(value):
        return None if value is None or not threshold else value / threshold
    return {"realised_over_threshold": ratio(realised), "d_p1_over_threshold": ratio(difference)}


def record_only_effect(row: dict[str, Any]) -> str:
    """A record-only negative (plan 5.2, report 135.4). Its sensitivity does not count: detected, missed, or
    not_evaluated with the realised change being 0 as the ONLY reason. Anything else about the measurement does."""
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
        dm.EFFECTIVE_RANGE[0] * size <= value <= dm.EFFECTIVE_RANGE[1] * size


# ---- self test of the candidate functions (CPU only) ---------------------------------------------------------


def selftest() -> dict[str, Any]:
    import torch

    t = lambda *v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
    expected = ["a.w", "a.b", "c.w"]
    groups = {"a.w": "A", "a.b": "A", "c.w": "C"}
    base = OrderedDict([("a.w", t(1.0, 2.0)), ("a.b", t(3.0)), ("c.w", t(4.0, 5.0))])

    def mod(**changes):
        out = OrderedDict((k, v.clone() if v is not None else None) for k, v in base.items())
        out.update(changes)
        return out

    checks = []

    def check(name, got, want):
        checks.append({"name": name, "got": got, "want": want, "ok": got == want})

    check("identical_pass", compare_exact(base, mod(), expected, groups)["status"], "pass")
    check("signed_zero_equal", compare_exact(mod(**{"a.b": t(0.0)}), mod(**{"a.b": t(-0.0)}), expected,
                                             groups)["status"], "pass")
    r = compare_exact(base, mod(**{"a.w": t(1.0 + 1e-7, 2.0)}), expected, groups)
    check("rounding_needs_review", r["status"], "needs_review")
    r = compare_exact(base, mod(**{"a.w": t(1.01, 2.0)}), expected, groups)
    check("clear_fail", (r["status"], "param:a.w" in r["failing_units"], "exact_rule" in r["numeric"]),
          ("fail", True, True))
    check("keys_fail", compare_exact(base, OrderedDict(list(base.items())[:2]), expected, groups)["structural"],
          ["grad_keys"])
    check("same_missing_key_fail", compare_exact(OrderedDict(list(base.items())[:2]),
                                                 OrderedDict(list(base.items())[:2]), expected, groups)["status"],
          "fail")
    check("none_vs_tensor", compare_exact(base, mod(**{"a.b": None}), expected, groups)["structural"],
          ["none_vs_tensor"])
    check("dtype", compare_exact(base, mod(**{"a.b": t(3.0).double()}), expected, groups)["structural"],
          ["grad_dtype"])
    check("non_finite_error", compare_exact(base, mod(**{"a.b": t(float("nan"))}), expected, groups)["status"],
          "error")
    none_all = OrderedDict((k, None) for k in base)
    check("empty_comparison", compare_exact(none_all, none_all, expected, groups)["structural"],
          ["empty_comparison"])
    c_none = mod(**{"c.w": None})
    check("empty_group", compare_exact(c_none, c_none, expected, groups)["structural"], ["empty_group"])
    tiny = mod(**{"a.b": t(0.0)})
    r = compare_exact(tiny, mod(**{"a.b": t(1e-11)}), expected, groups)
    check("tiny_within_absolute", (r["status"], "a.b" in r["tiny"]), ("needs_review", True))
    r = compare_exact(tiny, mod(**{"a.b": t(1e-9)}), expected, groups)
    check("tiny_beyond_absolute", (r["status"], "near_zero_mismatch" in r["numeric"]), ("fail", True))
    zero_group = mod(**{"c.w": t(0.0, 0.0)})
    r = compare_exact(zero_group, mod(**{"c.w": t(1e-3, 0.0)}), expected, groups)
    check("zero_reference_group", ("zero_reference_mismatch" in r["structural"], r["status"]), (True, "fail"))
    sa = {"sa3": torch.ones(1, 4, 5)}
    check("branch_identical", compare_branch_sum(sa, {"sa3": sa["sa3"].clone()})["status"], "pass")
    local = sa["sa3"].clone()
    local[:, 2, :] += 1e-3
    r = compare_branch_sum(sa, {"sa3": local})
    check("branch_channel_local", (r["status"], "channel:2" in r["failing_units"]), ("fail", True))
    check("branch_rounding_pass", compare_branch_sum(sa, {"sa3": sa["sa3"] * (1 + 1e-8)})["status"], "pass")
    check("rel_both_zero", rel_pair({"x": t(0.0)}, {"x": t(0.0)}, ["x"])["kind"], "both_zero")
    check("rel_undefined", rel_pair({"x": t(0.0)}, {"x": t(1.0)}, ["x"])["value"], None)
    check("rel_structural", rel_pair({"x": t(1.0)}, {"x": None}, ["x"])["kind"], "structural")
    zero_runs = [{"x": t(0.0)}, {"x": t(1.0)}, {"x": t(0.0)}]
    check("noise_undefined", noise_of(zero_runs, ["x"])["state"], "undefined")
    check("dp_threshold_floor", dp_threshold(1e-5), DP_FLOOR)
    check("dp_threshold_noise", dp_threshold(2e-4), 2e-3)
    check("classify_error_first", classify_detection(error="x", prerequisites={"a": False},
                                                      evidence=True)["detection_test"], "error")
    check("classify_not_evaluated", classify_detection(error=None, prerequisites={"a": None},
                                                       evidence=True)["detection_test"], "not_evaluated")
    check("classify_detected", classify_detection(error=None, prerequisites={"a": True},
                                                  evidence=True)["detection_test"], "detected")
    check("classify_missed", classify_detection(error=None, prerequisites={"a": True},
                                                evidence=False)["detection_test"], "missed")
    check("priority", vc.worst_status(["needs_review", "inconclusive", "fail", "pass"]), "fail")
    check("priority_error", vc.worst_status(["fail", "error"]), "error")
    check("effective_range", (effective_ok(1e-3, 1e-3), effective_ok(1.2e-3, 1e-3), effective_ok(None, 1e-3)),
          (True, False, False))
    # V-ADP-3 before the gradient branch (DISC-R3).
    ok_pre = {"normal_control": True, "injection_attributed": True}
    r = adp3_early_result(error=None, forward_finite=False, expected_exception="CheckpointError", prerequisites=ok_pre)
    check("adp3_non_finite_with_expected_exception", (r["negative_outcome"], r["detection_test"]), ("error", "error"))
    r = adp3_early_result(error=None, forward_finite=True, expected_exception="CheckpointError", prerequisites=ok_pre)
    check("adp3_expected_exception_without_gradient",
          (r["negative_outcome"], r["detection_test"], r["gradient_change"]),
          ("expected_checkpoint_error", "detected", "not_applicable_for_expected_checkpoint_error"))
    r = adp3_early_result(error="unexpected:ValueError", forward_finite=True, expected_exception=None,
                          prerequisites=ok_pre)
    check("adp3_unrelated_error", r["detection_test"], "error")
    check("adp3_gradient_branch_next", adp3_early_result(error=None, forward_finite=True, expected_exception=None,
                                                         prerequisites=ok_pre), None)
    r = adp3_early_result(error=None, forward_finite=True, expected_exception="CheckpointError",
                          prerequisites={"normal_control": True, "injection_attributed": False})
    check("adp3_expected_exception_not_attributed", r["detection_test"], "not_evaluated")
    # W2 / H4 rows (DISC-R4).
    units = {"whole": ["w"]}
    same = [{"w": t(1.0, 1.0)} for _ in range(3)]
    row = w2_rows({"w": t(1.0, 1.0)}, same, units)["whole"]
    check("w2_within_zero_equal", (row["state"], row["ratio"], row["h4_review"], row["n_production"]),
          ("met", None, False, 3))
    row = w2_rows({"w": t(1.0, 1.1)}, same, units)["whole"]
    check("w2_within_zero_reference_differs", (row["state"], row["h4_review"]),
          ("not_met_needs_investigation", True))
    spread = [{"w": t(1.0, 1.0)}, {"w": t(1.0, 1.001)}, {"w": t(1.0, 1.002)}]
    row = w2_rows({"w": t(1.0, 1.001)}, spread, units)["whole"]
    check("w2_normal_ratio", (row["state"], row["h4_review"], row["ratio"] is not None), ("met", False, True))
    row = w2_rows({"w": t(1.0, 1.1)}, spread, units)["whole"]
    check("w2_h4_review", (row["state"], row["h4_review"]), ("not_met_needs_investigation", True))
    row = w2_rows({"w": t(0.0, 0.0)}, spread, units)["whole"]
    check("w2_undefined", (row["state"], row["h4_review"]), ("undefined", None))
    # grad2: D_P1 alone decides once the prerequisites hold; there is no K_GP (plan 3.2, 6.2).
    holder = {"family": ["x"], "rs": [{"x": t(1.0, 0.0)}], "gp": {"threshold": DP_FLOOR}}
    held = {"injection_attributed": True, "effective_size": True, "realised_change_defined": True,
            "realised_change_nonzero": True, "normal_control": True, "d_p2": True, "negative_value_defined": True}
    small = gp_detect(holder, {"x": t(1.0, 4e-4)})
    check("grad2_small_change_is_missed",
          (small["met"], classify_detection(error=None, prerequisites=held, evidence=small["met"])["detection_test"]),
          (False, "missed"))
    large = gp_detect(holder, {"x": t(1.0, 2e-3)})
    check("grad2_above_threshold_is_detected",
          (large["met"], classify_detection(error=None, prerequisites=held, evidence=large["met"])["detection_test"]),
          (True, "detected"))
    records = selftest_records() + selftest_grad2()
    checks.extend(records)
    return {"checks": checks, "passed": all(c["ok"] for c in checks), "count": len(checks)}


def _mock_run(scope: str = "full") -> tuple[list, list, str]:
    """A synthetic, fully consistent run of the scope's targets (every negative detected), for the record checks of
    the self test (report 127.4). Not a measurement."""
    import copy

    run_id, source = "selftest", {"checks/dummy/x.py": "0" * 64}
    lines: list = []
    for target in scope_targets(scope):
        r_side = target == "U0-R" or target.startswith("R:")
        config = dict(dc.requested("D1") if r_side else li.DEFAULT_CONFIG)
        passes = expected_passes(target, scope)
        line: dict[str, Any] = {"schema": SCHEMAS[scope], "scope": scope, "run_id": run_id, "target": target,
                                "status": "diagnostic", "reasons": [], "valid": True, "state": "completed",
                                "candidates": dict(CANDIDATES_BY_SCOPE[scope]), "source_sha256": dict(source),
                                "passes": {"counted": passes, "expected": passes},
                                "config": {"at_start": config, "after": dict(config), "unchanged": True},
                                "values": {}}
        lines.append(line)
    by = {line["target"]: line for line in lines}
    for which in ("U0-R", "U0-P"):
        by[which]["values"] = {"candidate_conditions_met": True, "unit_verified_ops": list(rc.OPS)}
    for preset in (vc.V2_CASES["V-SR-2"] if scope == "full" else ()):
        by[f"FIX:V-SR-2:{preset}"]["values"] = {"manifest_sha256": f"fix-{preset}",
                                                "manifest": {"source_sha256": json_sha256(source)}}
    gates = {w: u0_line_gate(by[w], w, run_id, scope) for w in ("U0-R", "U0-P")}
    for cid in scope_conditions(scope):
        fixture = f"fix-{cid.split(':')[1]}" if cid.startswith("V-SR-2:") else None
        for side in ("R", "P"):
            target = f"{side}:{cid}"
            rows = [{"id": i, "state": "not_applicable"} if info["not_applicable"] else
                    {"id": i, "state": "completed", "detection_test": "detected"}
                    for i, info in expected_negatives(target, scope).items()]
            values: dict[str, Any] = {"u0_gate": {"met": True, "line_sha256": gates["U0-" + side]["line_sha256"]},
                                      "stages": {}, "negatives": rows,
                                      "normal": {"state": "completed", "fixture_manifest_sha256": fixture,
                                                 "W1": True}}
            if side == "R":
                values.update(gr_normal={"status": "pass"}, h1_reference={"manifest_sha256": f"h1-{cid}"})
            else:
                values.update(gp={"normal_checks_status": "pass", "state": "measured", "d_p2": True},
                              h1={"judged": True, "met": True, "manifest_sha256": f"h1-{cid}"},
                              w2={"h4_review_units": [], "undefined_units": []})
            by[target]["values"] = values
            by[target]["case"] = case_state(by[target])
    calls = [{"target": line["target"], "line_start": i, "line_end": i + 1, "exit_code": 0}
             for i, line in enumerate(lines)]
    return copy.deepcopy(lines), calls, run_id


def selftest_records() -> list[dict[str, Any]]:
    """Record checks of the summary on synthetic runs (report 127.4); no torch."""
    import copy

    checks: list[dict[str, Any]] = []

    def check(name, got, want):
        checks.append({"name": name, "got": got, "want": want, "ok": got == want})

    lines, calls, run_id = _mock_run()
    out = evaluate_records(lines, calls, run_id)
    check("records_baseline", (out["all_targets_collected"], all(t["discrimination_confirmed"]
                                                                 for t in out["types"].values()),
                               out["problems"]), (True, True, []))

    def mutate(target, fn):
        ls, cs, rid = _mock_run()
        line = next(x for x in ls if x["target"] == target)
        fn(line, ls, cs)
        if target.startswith(("R:", "P:")):
            line["case"] = case_state(line)
        return evaluate_records(ls, cs, rid)

    t = "R:V-GRAD-4:C0"
    out = mutate(t, lambda line, ls, cs: line["values"]["negatives"].pop(0))
    check("records_required_negative_deleted", (out["all_targets_collected"],
                                                out["types"]["V-GRAD-4"]["discrimination_confirmed"]), (False, False))
    out = mutate(t, lambda line, ls, cs: line["values"]["negatives"].append(copy.deepcopy(
        line["values"]["negatives"][0])))
    check("records_negative_duplicated", (out["all_targets_collected"],
                                          out["types"]["V-GRAD-4"]["discrimination_confirmed"]), (False, False))
    out = mutate(t, lambda line, ls, cs: line["values"]["negatives"][0].update(id="T3:unknown:0.001"))
    check("records_negative_unknown", (out["all_targets_collected"],
                                       out["types"]["V-GRAD-4"]["discrimination_confirmed"]), (False, False))
    out = mutate(t, lambda line, ls, cs: line["passes"].update(counted=line["passes"]["expected"] - 1))
    check("records_passes_short", out["all_targets_collected"], False)

    def p_stopped(line, ls, cs):                          # H1 judged and met, then P stopped (DISC-R2)
        line.update(valid=False, state="partial")
        line["values"]["stages"] = {"negatives": {"state": "exception", "reason": "RuntimeError"}}
        line["values"]["negatives"] = []
        next(c for c in cs if c["target"] == line["target"])["exit_code"] = 3
    out = mutate("P:V-GRAD-4:C0", p_stopped)
    cond = out["conditions"]["V-GRAD-4:C0"]
    check("records_p_stopped_after_h1", (cond["h1_met"], cond["R_negatives_adopted"],
                                         out["types"]["V-GRAD-4"]["discrimination_confirmed"]), (True, False, False))
    out = mutate("P:V-VID-1:C0", lambda line, ls, cs: line["source_sha256"].update({"checks/dummy/x.py": "1" * 64}))
    check("records_source_mismatch", (out["all_targets_collected"],
                                      out["conditions"]["V-VID-1:C0"]["R_negatives_adopted"]), (False, False))
    out = mutate("R:V-SR-2:C0", lambda line, ls, cs: line["values"]["normal"].update(fixture_manifest_sha256="fix-x"))
    check("records_fixture_mismatch", (out["all_targets_collected"],
                                       out["types"]["V-SR-2"]["discrimination_confirmed"]), (False, False))

    def fix_missing(line, ls, cs):
        line["values"].pop("manifest_sha256")
    out = mutate("FIX:V-SR-2:C1-1", fix_missing)
    check("records_fixture_manifest_missing", (out["all_targets_collected"],
                                               out["conditions"]["V-SR-2:C1-1"]["R_negatives_adopted"]),
          (False, False))
    out = mutate("R:V-GRAD-3:C1-4", lambda line, ls, cs: line["values"]["negatives"][-1].update(
        state="completed", detection_test="detected"))
    check("records_not_applicable_violated", out["all_targets_collected"], False)
    out = mutate("P:V-GRAD-2:C1-1", lambda line, ls, cs: line["values"]["negatives"][0].update(
        detection_test="missed"))
    check("records_missed_not_confirmed", (out["all_targets_collected"],
                                           out["types"]["V-GRAD-2"]["discrimination_confirmed"],
                                           out["conditions"]["V-GRAD-2:C1-1"]["P"]), (True, False, "inconclusive"))
    out = mutate("P:V-VID-1:C1-1", lambda line, ls, cs: line["values"]["w2"].update(h4_review_units=["R:whole"]))
    check("records_h4_is_a_record", (out["all_targets_collected"], out["types"]["V-VID-1"]["discrimination_confirmed"],
                                     out["types"]["V-VID-1"]["representativeness_review_conditions"]),
          (True, True, ["V-VID-1:C1-1"]))
    return checks


def selftest_grad2() -> list[dict[str, Any]]:
    """The scopes (plan 6.2) on the fixed tables and on synthetic runs; no torch. The digests of `full` were taken
    from the code before the scopes were added."""
    checks: list[dict[str, Any]] = []

    def check(name, got, want):
        checks.append({"name": name, "got": got, "want": want, "ok": got == want})

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()

    # `full` is what it was.
    check("full_counts", (len(scope_targets("full")), sum(expected_passes(t, "full") for t in scope_targets("full"))),
          (93, 1150))
    check("full_targets_digest", hashlib.sha256(json.dumps(list(TARGETS)).encode("utf-8")).hexdigest(),
          "7a12e4a1589256670e002823f99339f523ba8afafb6100fcc4db0a2d8db605e1")
    check("full_negatives_digest", digest({t: {i: v["not_applicable"] for i, v in expected_negatives(t).items()}
                                           for t in TARGETS}),
          "bc70a84d60f1669f1f3ec861f125fe20888c80297b726e96e971fff3e523b458")
    check("full_passes_digest", digest({t: expected_passes(t) for t in TARGETS}),
          "643b1abf6c2634597a335f27a01d992d6e4b3d6baf972c9cd33035ade7615b75")
    check("full_has_no_record_only", any(v["record_only"] for t in TARGETS for v in expected_negatives(t).values()),
          False)
    check("full_gp_n12_required_only", sorted(expected_negatives("P:V-GRAD-2:C1-1")), ["N1:0.001", "N2:0.001"])
    check("full_candidates_and_schema", (CANDIDATES_BY_SCOPE["full"] is CANDIDATES, SCHEMAS["full"], SCHEMA),
          (True, "s5_19_discrimination_v1", "s5_19_discrimination_v1"))
    lines, calls, run_id = _mock_run()
    out = evaluate_records(lines, calls, run_id)
    check("full_summary", (out["scope"], out["judgement"], out["all_targets_collected"], sorted(out["types"])),
          ("full", None, True, sorted(TYPES)))
    # grad2: the fixed tables.
    grad2 = scope_targets("grad2")
    check("grad2_counts", (len(grad2), sum(expected_passes(t, "grad2") for t in grad2)), (18, 480))
    check("grad2_targets", (grad2[:2], any(t.startswith("FIX:") for t in grad2),
                            sorted({t.split(":")[1] for t in grad2[2:]})), (("U0-R", "U0-P"), False, ["V-GRAD-2"]))
    check("grad2_passes", (expected_passes("R:V-GRAD-2:C1-1", "grad2"), expected_passes("R:V-GRAD-2:C2-1", "grad2"),
                           expected_passes("P:V-GRAD-2:C1-1", "grad2")), (32, 40, 24))
    want_p = {"N1:0.001": True, "N1:0.01": False, "N2:0.001": True, "N2:0.01": False}
    check("grad2_gp_negatives", all({i: v["record_only"] for i, v in expected_negatives(f"P:{c}", "grad2").items()}
                                    == want_p for c in GRAD2_CONDITIONS), True)
    check("grad2_gp_order_record_first", N12_SIZES_P["grad2"], (1e-3, 1e-2))
    check("grad2_gr_unchanged", all(expected_negatives(f"R:{c}", "grad2") == expected_negatives(f"R:{c}")
                                    for c in GRAD2_CONDITIONS), True)
    check("grad2_candidates", CANDIDATES_BY_SCOPE["grad2"],
          {**CANDIDATES, "N12_SIZE_GP_REQUIRED": 1e-2, "N12_SIZE_GP_RECORD": 1e-3})
    check("grad2_schema", SCHEMAS["grad2"], "s5_19_discrimination_grad2_v1")
    # The scope value.
    check("scope_resolved", (resolve_scope(None), resolve_scope("full"), resolve_scope("grad2")),
          ("full", "full", "grad2"))
    refused = []
    for value in ("", "GRAD2", "all", " grad2"):
        try:
            resolve_scope(value)
        except SystemExit:
            refused.append(value)
    check("scope_refused", refused, ["", "GRAD2", "all", " grad2"])
    # The seeds do not depend on the scope; TYPES was not rebuilt.
    check("seed_types_not_rebuilt", TYPES, ("V-GRAD-4", "V-GRAD-2", "V-GRAD-3", "V-VID-1", "V-ADP-3", "V-SR-2"))
    seeds = []
    before = ACTIVE["scope"]
    for scope in SCOPES:
        ACTIVE["scope"] = scope
        seeds.append((seed_of("V-GRAD-2:C1-1", 21, 1), seed_of("V-GRAD-2:C1-1", 21, 2), seed_of("V-SR-2:C2-4", 23, 1)))
    ACTIVE["scope"] = before
    check("seed_fixed", seeds, [(30382113, 30382123, 71084113)] * 2)

    # grad2: the summary on synthetic runs.
    target, recorded, required = "P:V-GRAD-2:C1-1", "N1:0.001", "N1:0.01"
    rows = ("selftest", "record_completeness", "no_execution_anomaly", "normal_controls", "required_discrimination")

    def run(fn=None, selftest_passed=True):
        ls, cs, rid = _mock_run("grad2")
        by = {x["target"]: x for x in ls}
        if fn:
            fn(by, ls, cs)
        for name, line in by.items():
            if name.startswith(("R:", "P:")):
                line["case"] = case_state(line)
        return evaluate_records(ls, cs, rid, scope="grad2", selftest_passed=selftest_passed), by

    def row_of(by, negative):
        return next(x for x in by[target]["values"]["negatives"] if x["id"] == negative)

    def set_row(negative, **fields):
        return lambda by, ls, cs: row_of(by, negative).update(fields)

    def table(out):
        return tuple(out["judgement"][k] for k in rows) + (out["judgement"]["overall"],)

    out, by = run()
    check("grad2_baseline", (table(out), out["problems"], by[target]["case"]["status"], out["scope"]),
          ((True,) * 6, [], "pass", "grad2"))
    # 13 G-R per condition without N3 on C1 (100), 2 required G-P per condition (16); no record-only one among them.
    check("grad2_counts_required_only", out["types"]["V-GRAD-2"]["detection_tests"], {"detected": 116})
    check("grad2_record_only_column", sorted(out["conditions"]["V-GRAD-2:C1-1"]["record_only"]),
          ["N1:0.001", "N2:0.001"])
    # Record-only outcomes that say nothing about the measurement do not count (plan 5.2).
    for name, fields in (("missed", {"detection_test": "missed"}),
                         ("zero_change", {"detection_test": "not_evaluated", "reason": ["realised_change_nonzero"]})):
        out, by = run(set_row(recorded, state="completed", **fields))
        check(f"record_only_{name}_ignored",
              (table(out), by[target]["case"]["status"], out["types"]["V-GRAD-2"]["discrimination_confirmed"],
               out["conditions"]["V-GRAD-2:C1-1"]["record_only"][recorded]["effect"], out["problems"]),
              ((True,) * 6, "pass", True, "ignored", []))
    # A zero change next to anything else, or any other reason, is a measurement that is not valid (report 135.4).
    for reason in (["injection_attributed", "realised_change_nonzero"], ["realised_change_defined",
                                                                         "realised_change_nonzero"],
                   ["effective_size"], ["injection_attributed"], ["negative_value_defined"], [],
                   "realised_change_nonzero", None):
        out, by = run(set_row(recorded, state="completed", detection_test="not_evaluated", reason=reason))
        check(f"record_only_invalid:{reason}",
              (by[target]["case"]["status"], any("record_only_measurement_invalid" in r
                                                 for r in by[target]["case"]["reasons"]),
               f"{target}:record_only_measurement_invalid:{recorded}" in out["problems"],
               out["judgement"]["no_execution_anomaly"], out["judgement"]["overall"]),
              ("inconclusive", True, True, False, False))
    out, by = run(set_row(recorded, state="error", detection_test="error", reason="x"))
    check("record_only_error", (by[target]["case"]["status"],
                                f"{target}:record_only_error:{recorded}" in out["problems"],
                                out["judgement"]["no_execution_anomaly"], out["judgement"]["overall"]),
          ("error", True, False, False))
    # Records of a record-only negative are checked like any other.
    negatives = lambda by: by[target]["values"]["negatives"]  # noqa: E731
    for name, fn, problem in (
            ("missing", lambda by, ls, cs: negatives(by).remove(row_of(by, recorded)), "negatives_missing:1"),
            ("duplicated", lambda by, ls, cs: negatives(by).append(dict(row_of(by, recorded))),
             f"negative_duplicated:{recorded}"),
            ("unknown", lambda by, ls, cs: row_of(by, recorded).update(id="N1:0.002"), "negative_unknown:N1:0.002"),
            ("passes_short", lambda by, ls, cs: by[target]["passes"].update(counted=23), "passes_short")):
        out, by = run(fn)
        check(f"record_only_{name}", (f"{target}:{problem}" in out["problems"], out["judgement"]["record_completeness"],
                                      out["judgement"]["overall"]), (True, False, False))
    # The ratios are a record: they do not move a verdict in either direction.
    out, by = run(set_row(required, auxiliary={"realised_over_threshold": 0.01, "d_p1_over_threshold": 0.01}))
    check("auxiliary_small_ratio_detected", (table(out), out["types"]["V-GRAD-2"]["discrimination_confirmed"]),
          ((True,) * 6, True))
    out, by = run(set_row(required, detection_test="missed",
                          auxiliary={"realised_over_threshold": 100.0, "d_p1_over_threshold": 100.0}))
    check("auxiliary_large_ratio_missed", out["types"]["V-GRAD-2"]["discrimination_confirmed"], False)
    check("auxiliary_ratios", (auxiliary_ratios(1.0, 3.0, 2.0),
                               auxiliary_ratios(None, 3.0, 2.0)["realised_over_threshold"],
                               auxiliary_ratios(1.0, 3.0, None)["d_p1_over_threshold"]),
          ({"realised_over_threshold": 0.5, "d_p1_over_threshold": 1.5}, None, None))
    # Each row of the table on its own (plan 5.1).
    for passed in (False, None):
        out, by = run(selftest_passed=passed)
        check(f"judgement_selftest:{passed}", table(out), (False, True, True, True, True, False))
    for test in ("missed", "not_evaluated"):
        out, by = run(set_row(required, detection_test=test))
        check(f"judgement_required_{test}",
              (table(out), out["types"]["V-GRAD-2"]["detection_tests"].get(test)),
              ((True, True, True, True, False, False), 1))
    out, by = run(set_row(required, state="error", detection_test="error"))
    check("judgement_required_error", table(out), (True, True, False, True, False, False))
    for name, fn in (("w1", lambda by, ls, cs: by["R:V-GRAD-2:C1-1"]["values"]["normal"].update(W1=False)),
                     ("gr", lambda by, ls, cs: by["R:V-GRAD-2:C1-1"]["values"]["gr_normal"].update(status="fail")),
                     ("gp", lambda by, ls, cs: by[target]["values"]["gp"].update(normal_checks_status="fail")),
                     ("d_p2", lambda by, ls, cs: by[target]["values"]["gp"].update(d_p2=False)),
                     ("h1", lambda by, ls, cs: by[target]["values"]["h1"].update(met=False))):
        out, by = run(fn)
        check(f"judgement_normal_control_{name}", (out["judgement"]["normal_controls"], out["judgement"]["overall"]),
              (False, False))
    for name, fn, problem in (
            ("schema", lambda by, ls, cs: by[target].update(schema=SCHEMAS["full"]), "schema"),
            ("scope", lambda by, ls, cs: by[target].update(scope="full"), "scope"),
            ("scope_absent", lambda by, ls, cs: by[target].pop("scope"), "scope"),
            ("candidates", lambda by, ls, cs: by[target].update(candidates=CANDIDATES), "candidates"),
            ("h1_manifest", lambda by, ls, cs: by[target]["values"]["h1"].update(manifest_sha256="other"),
             "h1_manifest")):
        out, by = run(fn)
        check(f"judgement_records_{name}", (f"{target}:{problem}" in out["problems"],
                                            out["judgement"]["record_completeness"], out["judgement"]["overall"]),
              (True, False, False))
    # A line of the other scope's target, and a U0 gate that does not hold.
    out, by = run(lambda by, ls, cs: ls.append({**ls[-1], "target": "P:V-VID-1:C0"}))
    check("judgement_records_foreign_target", (any(p.endswith("target_invalid") for p in out["problems"]),
                                               out["judgement"]["record_completeness"]), (True, False))
    out, by = run(lambda by, ls, cs: by["U0-P"]["values"].update(candidate_conditions_met=False))
    check("judgement_records_u0_gate", (out["u0_gates"]["U0-P"]["met"], out["judgement"]["record_completeness"]),
          (False, False))
    for state in ("oom", "budget_exceeded", "mapping_failed", "exception", "non_finite"):
        out, by = run(lambda by, ls, cs: by[target]["values"]["stages"].update(negatives={"state": state}))
        check(f"judgement_anomaly_{state}", (out["judgement"]["no_execution_anomaly"], out["judgement"]["overall"],
                                             by[target]["case"]["status"]), (False, False, "error"))

    def stopped(by, ls, cs):                               # stopped after the first G-P negative
        line = by[target]
        line.update(valid=False, state="partial")
        line["passes"]["counted"] = 12
        line["values"]["stages"] = {"negatives": {"state": "budget_exceeded"}}
        line["values"]["negatives"] = line["values"]["negatives"][:1]
        next(c for c in cs if c["target"] == target)["exit_code"] = 3
    out, by = run(stopped)
    where = out["judgement"]["incomplete_processes"].get(target) or {}
    check("judgement_stopped_records_position",
          (out["judgement"]["record_completeness"], out["judgement"]["no_execution_anomaly"], where.get("stages"),
           where.get("negatives_not_recorded"), (where.get("passes") or {}).get("counted")),
          (False, False, {"negatives": "budget_exceeded"}, ["N1:0.01", "N2:0.001", "N2:0.01"], 12))
    return checks


# ---- pass budget (report 122.4) -----------------------------------------------------------------------------

BUDGET: dict[str, int] = {"passes": 0, "limit": 0}
ACTIVE: dict[str, str] = {"scope": "full"}          # the scope of this process, set by mode_run


def count_pass() -> None:
    BUDGET["passes"] += 1
    if BUDGET["passes"] > BUDGET["limit"]:
        raise BudgetExceeded(f"logical pass {BUDGET['passes']} exceeds the fixed {BUDGET['limit']}")


def seed_of(cid: str, negative: int, j: int, r: int = 0) -> int:
    vid, preset = cid.split(":")
    return (SEED_BASE + TYPES.index(vid) * 10_000_000 + vc.PRESETS.index(preset) * 100_000 + negative * 1_000
            + j * 10 + r)


# ---- condition contexts (the V2 fixtures; report 118.8) --------------------------------------------------------


def register_conditions() -> None:
    """The 41 conditions as design-measure settings in this process only, so that the reference check's
    setting_run (gates, identity, U2_U3) can run them; the file of the design measurement is not changed."""
    for cid in CONDITIONS:
        vid, preset = cid.split(":")
        dm.SETTINGS.setdefault(cid, {"v2_case": cid, "kind": KIND[vid], "preset": preset, "offset": OFFSET.get(vid),
                                     "family": FAMILY[vid], "t4": False})


def install_dispatch() -> None:
    original_build, original_identity = dm.build_setting, diag.v2_identity

    def build(setting, device):
        return build_condition(setting, device) if setting in CONDITIONS else original_build(setting, device)

    def identity(target, content):
        record = original_identity(target, content)
        if not target.startswith("V-SR-2:") or not record.get("checked"):
            return record
        kinds = record.get("kinds") or {}
        ok = not record.get("shared_code_changed") and (kinds.get("gpu_video") or {}).get("contained") is True and all(
            row.get("contained") for kind, row in kinds.items() if kind != "comparison_start_state")
        return {**record, "valid_v2_rule": record.get("valid"), "valid": ok,
                "scope": "V-SR-2: inputs, model-after-artifact and code; the comparison-start state comes from this "
                         "run's FIX fixture (a new 1-epoch training is not reproducible) and is checked by its "
                         "manifest"}
    dm.build_setting, diag.v2_identity = build, identity


def build_condition(cid: str, device) -> dict[str, Any]:
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519.loss import video_loss

    vid, preset = cid.split(":")
    kind = KIND[vid]
    stash: dict[str, list] = {"logits": [], "s": [], "z": []}

    def keep(out):
        stash["logits"].append(out["logits"])
        stash["s"].append(out.get("s"))
        z = out.get("z")
        stash["z"].append(float(z) if torch.is_tensor(z) else z)
        return out["grads"]

    if kind == "parameters":
        model = gx.build_gpu(preset, device).train()
        gx.set_g_fixture(model)
        video = gx.gpu_video(gx.S_VIDEO, gx.S_INPUT + OFFSET[vid], device)
        ctx: dict[str, Any] = {"model": model, "snap": gx.snapshot(model), "video": video}

        def run(ckpt, snap=None):
            count_pass()
            fx.seed_verification_rng()
            return keep(gx.restored_pass(model, snap or ctx["snap"], video, use_checkpoint=ckpt))
        ctx.update(R=lambda: run(False), Q=lambda: run(True), run=run)
    elif kind == "vid1":
        model = gx.build_gpu(preset, device).train()
        gx.set_g_fixture(model)
        video_a = gx.gpu_video((9000, 12000), gx.S_INPUT + 11, device)
        b1 = gx.gpu_video((6000, 8000, 7000), gx.S_INPUT + 12, device)
        b2 = gx.gpu_video((15000,), gx.S_INPUT + 13, device)
        ctx = {"model": model, "snap": gx.snapshot(model), "video": video_a, "b1": b1, "b2": b2}

        def run_vid(video_b, video=None):
            count_pass()
            fx.seed_verification_rng()
            gx.restore(model, ctx["snap"])
            model.zero_grad(set_to_none=True)
            loss_b = video_loss(model.forward_video(video_b, use_checkpoint=True), video_b)
            va = video if video is not None else video_a
            logits_a = model.forward_video(va, use_checkpoint=True)
            loss_a = video_loss(logits_a, va)
            names, params = zip(*model.named_parameters())
            grads = torch.autograd.grad(loss_a.s_v, list(params), allow_unused=True)
            out = {"logits": [t.detach().to("cpu") for t in logits_a], "s": loss_a.s_value,
                   "z": loss_a.z_v + loss_b.z_v,
                   "grads": OrderedDict((n, None if g is None else g.detach().to("cpu")) for n, g in zip(names, grads))}
            del loss_b, logits_a, loss_a, grads
            return keep(out)
        ctx.update(R=lambda: run_vid(b1), Q=lambda: run_vid(b2))
    elif kind == "sa3":
        ctx = diag._setup_grad3(preset, device)      # the snapshot is taken by setting_run after the identity check

        def branches(active):
            fx.seed_verification_rng()
            gx.restore(ctx["model"], ctx["snap"])
            return ctx["branch"](active)

        def all_branches():
            count_pass()
            out = branches(("sa4", "skip", "token"))
            return keep(out)

        def summed():
            count_pass()                            # one logical pass: the three single-branch backwards
            parts = [branches((name,)) for name in ("sa4", "skip", "token")]
            total = (parts[0]["grads"]["sa3"] + parts[1]["grads"]["sa3"]) + parts[2]["grads"]["sa3"]
            return keep({"logits": parts[-1]["logits"], "s": parts[-1].get("s"),
                         "grads": OrderedDict([("sa3", total)])})
        ctx.update(R=all_branches, Q=summed)
    else:
        ctx = build_sr2(preset, device, keep)
    ctx.update(stash=stash, kind=kind, cid=cid)
    return ctx


# ---- V-SR-2 fixture (report 122.1) ----------------------------------------------------------------------------


def fix_dir(preset: str) -> Path:
    return work_root() / "sr2" / preset


def fix_run(preset: str, line: dict[str, Any]) -> None:
    """FIX:V-SR-2:<preset>: the V-SR-2 fixture once (training CLI 1 epoch, the state captured when the checkpoint
    payload is built), saved with a manifest for R and P (they never train their own state)."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_cases_run as v2run
    import s5_19_v2_fixtures as gx
    import train_stage5_s5_19 as cli

    gx.require_cuda()
    root = fix_dir(preset)
    root.mkdir(parents=True, exist_ok=False)
    srun = gx.GpuRun(root / "inputs")
    out = root / "out"
    captured: dict[str, Any] = {}
    original_payload, original_record = cli.checkpoint_payload, cli.s519_epoch_record

    def capture_record(**kwargs):
        captured["raw_rng"] = v2run._raw_rng()
        record = original_record(**kwargs)
        sampler, epoch = kwargs["sampler"], kwargs["epoch"]
        captured["sampler_state"] = sampler.state_dict(next_epoch=epoch + 1)
        captured["epoch_record"] = sampler.epoch_record(epoch)
        captured["next_order"] = sampler.order(epoch + 1)
        return record

    def capture_payload(**kwargs):
        payload = original_payload(**kwargs)
        captured["model"] = {k: v.detach().to("cpu").clone() for k, v in kwargs["model"].state_dict().items()}
        captured["optimizer"] = gx.deep_state(kwargs["optimizer"].state_dict())
        captured["saved_rng"] = gx.deep_state(payload["s519"]["rng"])
        captured["saved_sampler"] = dict(payload["s519"]["sampler"])
        captured["counters"] = dict(payload["s519"]["counters"])
        return payload

    with fx.patched(cli, "s519_epoch_record", capture_record), fx.patched(cli, "checkpoint_payload", capture_payload):
        code = srun.main(preset, v2run.SEED, "new", 1, out)
    if code != 0 or "model" not in captured or "raw_rng" not in captured:
        raise RuntimeError(f"fixture_run_failed: exit {code}")
    torch.save(captured, root / "captured.pt")
    run = fx.run_dir(out, preset, v2run.SEED)
    inputs = {"root": str(srun.root), "train": [str(p) for p in srun.train], "val": [str(p) for p in srun.val],
              "sanity": [str(p) for p in srun.sanity], "lists": {k: str(v) for k, v in srun.lists.items()},
              "artifact": str(srun.artifact), "artifact_sha256": srun.artifact_sha256}
    files = sorted(set(inputs["train"] + inputs["val"] + list(inputs["lists"].values()) + [inputs["artifact"]]))
    manifest = {"preset": preset, "run_id": line["run_id"], "source_sha256": json_sha256(line["source_sha256"]),
                "config": line["config"].get("at_start"), "out": str(out),
                "captured_sha256": file_sha256(root / "captured.pt"),
                "checkpoint_sha256": file_sha256(run.epoch_dir(1) / "checkpoint.pt"),
                "run_json_sha256": file_sha256(run.run_json), "inputs": inputs,
                "input_files_sha256": {f: file_sha256(Path(f)) for f in files}}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    line["values"].update(manifest=manifest, manifest_sha256=file_sha256(root / "manifest.json"))
    line.update(valid=True, state="completed")


def load_fixture(preset: str) -> dict[str, Any]:
    """The FIX fixture, checked against its manifest and this process (report 122.1); fixture_mismatch otherwise."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_cases_run as v2run
    import s5_19_v2_fixtures as gx

    root = fix_dir(preset)
    path = root / "manifest.json"
    if not path.is_file():
        raise GateNotMet("fixture_mismatch: no manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    run = fx.run_dir(Path(manifest["out"]), preset, v2run.SEED)
    problems = []
    if manifest.get("run_id") != os.environ.get(RUN_ID_ENV):
        problems.append("run_id")
    if manifest.get("source_sha256") != json_sha256(sources()):
        problems.append("source")
    if file_sha256(root / "captured.pt") != manifest.get("captured_sha256"):
        problems.append("captured")
    if file_sha256(run.epoch_dir(1) / "checkpoint.pt") != manifest.get("checkpoint_sha256"):
        problems.append("checkpoint")
    if file_sha256(run.run_json) != manifest.get("run_json_sha256"):
        problems.append("run_json")
    if any(file_sha256(Path(f)) != digest for f, digest in (manifest.get("input_files_sha256") or {}).items()):
        problems.append("input_files")
    if problems:
        raise GateNotMet(f"fixture_mismatch: {problems}")
    srun = object.__new__(gx.GpuRun)                # the FIX inputs, reopened without rewriting them
    i = manifest["inputs"]
    srun.root, srun.train, srun.val, srun.sanity = Path(i["root"]), [Path(p) for p in i["train"]], \
        [Path(p) for p in i["val"]], [Path(p) for p in i["sanity"]]
    srun.lists = {k: Path(v) for k, v in i["lists"].items()}
    srun.artifact, srun.artifact_sha256 = Path(i["artifact"]), i["artifact_sha256"]
    captured = torch.load(root / "captured.pt", weights_only=False)
    return {"manifest": manifest, "manifest_sha256": file_sha256(path), "run": run, "srun": srun,
            "captured": captured, "out": Path(manifest["out"])}


def build_sr2(preset: str, device, keep) -> dict[str, Any]:
    import json as _json

    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_cases_run as v2run
    import s5_19_v2_fixtures as gx
    from stage5.s519.init import state_sha256
    from stage5.s519.run_state import resume_run

    fixture = load_fixture(preset)
    run, srun, captured = fixture["run"], fixture["srun"], fixture["captured"]
    checkpoint = fx.load_checkpoint(run.epoch_dir(1) / "checkpoint.pt")
    info = _json.loads(run.run_json.read_text(encoding="utf-8"))
    resume_args = {"run": run, "identity": srun.identity(preset, v2run.SEED, fixture["out"]),
                   "requested_active_sha256": info["active_sha256"],
                   "requested_contract": checkpoint["s519"]["training_contract"],
                   "requested_settings": info["settings"], "make_optimizer": fx.make_optimizer, "num_videos": 2,
                   "index_fingerprint": srun.inputs()["base_index_fingerprint"], "device": device}
    resumed = resume_run(**resume_args)
    after_resume = v2run._raw_rng()                 # nothing else has run since the resume (V-SR-2 (a))
    saved_vs_live = v2run._saved_matches_raw(captured["saved_rng"], captured["raw_rng"])
    resumed_vs_live = v2run._same_raw_rng(after_resume, captured["raw_rng"])
    state_checks = {
        "model": fx.states_equal({k: v.detach().to("cpu") for k, v in resumed.model.state_dict().items()},
                                 captured["model"]),
        "optimizer": fx.states_equal(gx.to_cpu(resumed.optimizer.state_dict()), captured["optimizer"]),
        "counters": resumed.counters == captured["counters"],
        "sampler_saved_equals_live": captured["saved_sampler"] == captured["sampler_state"],
        "sampler_state": resumed.next_epoch == 2
        and resumed.sampler.state_dict(next_epoch=resumed.next_epoch) == captured["sampler_state"],
        "sampler_epoch_record": resumed.sampler.epoch_record(1) == captured["epoch_record"],
        "sampler_next_order": resumed.sampler.order(2) == captured["next_order"],
        **{f"rng_saved_equals_live_{k}": v for k, v in saved_vs_live.items()},
        **{f"rng_resumed_equals_live_{k}": v for k, v in resumed_vs_live.items()}}
    unsaved = gx.build_gpu(preset, device)
    unsaved.load_state_dict({k: v.to(device) for k, v in captured["model"].items()}, strict=True)
    unsaved.train()
    resumed.model.train()
    batch = gx.gpu_video(SR2_BATCH[0], gx.S_INPUT + SR2_BATCH[1], device)
    rstate = {k: v.detach().to("cpu").clone() for k, v in resumed.model.state_dict().items()}
    rsnap = {"state": rstate, "sha256": state_sha256(rstate)}
    ctx: dict[str, Any] = {"model": unsaved, "snap": gx.snapshot(unsaved), "video": batch, "resumed": resumed,
                           "rsnap": rsnap, "captured": captured, "state_checks": state_checks,
                           "resume_args": resume_args, "fixture_manifest_sha256": fixture["manifest_sha256"]}

    def run_unsaved():
        count_pass()
        fx.seed_verification_rng()
        return keep(gx.restored_pass(unsaved, ctx["snap"], batch, use_checkpoint=True))

    def run_resumed(snap=None):
        count_pass()
        fx.seed_verification_rng()
        return keep(gx.restored_pass(resumed.model, snap or rsnap, batch, use_checkpoint=True))
    ctx.update(R=run_unsaved, Q=run_resumed, run_resumed=run_resumed)
    return ctx


# ---- helpers shared by the G-R and G-P stages --------------------------------------------------------------


def comparison_names(ctx) -> tuple[list[str], list[str], dict[str, str]]:
    """(expected parameter set of the whole model / SA3, the compared family, group of each compared name)."""
    if ctx["kind"] == "sa3":
        return ["sa3"], ["sa3"], {"sa3": "sa3"}
    expected = [n for n, _ in ctx["model"].named_parameters()]
    prefix = SUBSET.get(ctx["cid"].split(":")[0])
    family = [n for n in expected if n.startswith(prefix)] if prefix else list(expected)
    return expected, family, {n: diag.group_of(n) for n in family}


def subset(grads: dict, names: list[str]) -> OrderedDict:
    return OrderedDict((n, grads.get(n)) for n in names)


def path_install(side: str, holder: dict[str, Any]):
    import s5_19_v2_reference_backward as rb

    return rb.install("reference", allowed=holder["verified"]) if side == "R" else rb.install("production")


def run_normal(side: str, holder: dict[str, Any], values: dict[str, Any], progress: dict[str, Any]) -> None:
    import s5_19_v1_fixtures as fx

    ctx = holder["ctx"]
    expected, family, groups = comparison_names(ctx)
    record: dict[str, Any] = {"state": "started", "expected_count": len(expected),
                              "expected_sha256": json_sha256(expected), "family_count": len(family),
                              "family_sha256": json_sha256(family), "groups": sorted(set(groups.values())),
                              "content_sha256": json_sha256(fx.content_record()), "snap_sha256": ctx["snap"]["sha256"],
                              "fixture_manifest_sha256": ctx.get("fixture_manifest_sha256")}
    values["normal"] = record
    log: list = []
    record["hashes"] = log
    progress.update(stage="normal", mode="normal")
    restore = dc.hashing_run_trial(log)
    try:
        with path_install(side, holder):
            rs, qs = dm.run_trial(ctx, "Q", progress)
    finally:
        restore()
    stash = ctx["stash"]
    holder.update(rs=rs, qs=qs, expected=expected, family=family, groups=groups,
                  normal_stash={k: list(v) for k, v in stash.items()})
    for v in stash.values():
        v.clear()
    entry = log[0] if log else {}
    done = [p for p in entry.get("passes", []) if p.get("state") == "completed"]
    record.update(trial_state=entry.get("state"), completed_passes=entry.get("completed_passes"),
                  R_not_identical=dc.not_identical([p["hashes"] for p in done if p["side"] == "R"]),
                  Q_not_identical=dc.not_identical([p["hashes"] for p in done if p["side"] == "Q"]),
                  state="completed")


# ---- G-R ------------------------------------------------------------------------------------------------------


def r_normal_stage(holder, values, progress, device) -> None:
    import torch

    run_normal("R", holder, values, progress)
    ctx, record = holder["ctx"], values["normal"]
    rs, qs, family = holder["rs"], holder["qs"], holder["family"]
    # The H1 reference file first, so that P can judge H1 whatever happens next (report 122.1).
    root = work_root() / "h1"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{safe_name(ctx['cid'])}.pt"
    torch.save({"R1": subset(rs[0], holder["expected"]), "Q1": subset(qs[0], holder["expected"])}, path)
    manifest = {"condition": ctx["cid"], "run_id": os.environ.get(RUN_ID_ENV),
                "expected_sha256": record["expected_sha256"], "family_sha256": record["family_sha256"],
                "snap_sha256": record["snap_sha256"], "content_sha256": record["content_sha256"],
                "identity_valid": (values.get("v2_identity") or {}).get("valid"),
                "source_sha256": json_sha256(sources()), "config": dc.actual_config(),
                "fixture_manifest_sha256": ctx.get("fixture_manifest_sha256"),
                "file_sha256": file_sha256(path),
                "tensors": {side: {n: (None if g is None else rc.tensor_sha256(g)["sha256"])
                                   for n, g in grads.items()} for side, grads in (("R1", rs[0]), ("Q1", qs[0]))}}
    (root / f"{safe_name(ctx['cid'])}.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    values["h1_reference"] = {"manifest": {k: v for k, v in manifest.items() if k != "tensors"},
                              "manifest_sha256": file_sha256(root / f"{safe_name(ctx['cid'])}.json")}
    # W1: R x5 and Q x3 each reproduce exactly (report 122.2).
    w1 = record["trial_state"] == "completed" and not record["R_not_identical"] and not record["Q_not_identical"]
    record["W1"] = w1
    # The normal G-R comparison, R1 vs Q1 on the compared family.
    if ctx["kind"] == "sa3":
        normal = compare_branch_sum(rs[0], qs[0])
    else:
        normal = compare_exact(subset(rs[0], family), subset(qs[0], family), family, holder["groups"])
    values["gr_normal"] = normal
    holder["gr_normal_ok"] = normal["status"] == "pass"
    if not w1:
        raise GateNotMet("W1: the reference repeats do not reproduce")


def gr_compare(holder, back: dict) -> dict[str, Any]:
    if holder["ctx"]["kind"] == "sa3":
        return compare_branch_sum(holder["rs"][0], back)
    return compare_exact(subset(holder["rs"][0], holder["family"]), subset(back, holder["family"]), holder["family"],
                         holder["groups"])


def gr_outcome(cmp: dict[str, Any], target: str) -> str:
    if cmp["status"] == "error":
        return "error"
    if cmp["status"] == "fail" and target in cmp["failing_units"]:
        return "numeric_fail"
    return cmp["status"] if cmp["status"] in ("pass", "needs_review") else "fail_not_on_target"


def t3_targets(holder) -> list[tuple[str, dict, str]]:
    """(kind, scope, target unit) of the systematic perturbations (report 118.8), from the reference R1."""
    ctx, family = holder["ctx"], holder["family"]
    fam = FAMILY[ctx["cid"].split(":")[0]]
    reference = subset(holder["rs"][0], family)
    targets = dm.choose_targets(reference, family, fam, ctx["cid"])
    rows = [("global_systematic", {"kind": "whole", "members": [n for n in family if reference.get(n) is not None]},
             "whole")]
    local = targets.get("local")
    if local:
        if fam == "sa3":
            rows.append(("local_systematic", {"kind": "channel", **local}, f"channel:{local['channel']}"))
        else:
            rows.append(("local_systematic", {"kind": "group", **local}, local["group"]))
    else:
        rows.append(("local_systematic", None, None))
    parameter = targets.get("parameter")
    if parameter == "not_applicable":
        rows.append(("parameter_systematic", "not_applicable", None))
    elif parameter:
        rows.append(("parameter_systematic", {"kind": "parameter", "members": [parameter["name"]]},
                     f"param:{parameter['name']}"))
    else:
        rows.append(("parameter_systematic", None, None))
    return rows


def perturb(holder, scope, size, seed):
    """One systematic error on Q1 (dm.make_error / dm.apply_error); the effective relative size measured after."""
    fam = FAMILY[holder["ctx"]["cid"].split(":")[0]]
    reference = subset(holder["rs"][0], holder["family"])
    error, target_norm = dm.make_error(reference, holder["family"], scope, size, seed, fam)
    perturbed, eff = dm.apply_error(holder["qs"][0], error)
    dm.check_finite(perturbed, "perturbed Q1")
    return perturbed, (eff / target_norm if target_norm > 0 else None)


def negative_id(negative: str, size: float | None = None) -> str:
    return negative if size is None else f"{negative}:{size:g}"


def record_negative(store: list, row: dict[str, Any]) -> dict[str, Any]:
    """Registered before the negative runs; its id is the one expected_negatives() lists (report 127.2-DISC-R1)."""
    row["id"] = negative_id(row["negative"], row.get("size"))
    store.append(row)
    return row


def r_negatives_stage(holder, values, progress, device) -> None:
    ctx = holder["ctx"]
    vid, preset = ctx["cid"].split(":")
    negatives: list = []
    values["negatives"] = negatives
    normal_ok = holder.get("gr_normal_ok") is True
    with path_install("R", holder):
        for k, (name, scope, target) in enumerate(t3_targets(holder), start=1):
            for j, size in enumerate(T3_SIZES, start=1):
                progress.update(stage="negatives", negative=name, size=size)
                if scope == "not_applicable":
                    record_negative(negatives, {"negative": f"T3:{name}", "size": size, "state": "not_applicable",
                                                "reason": "the SA3 feature gradient has no parameter"})
                    continue
                row = record_negative(negatives, {"negative": f"T3:{name}", "size": size, "target": target,
                                                  "state": "started"})
                if scope is None:
                    row.update(state="completed", negative_outcome=None,
                               **classify_detection(error=None, prerequisites={"valid_target": None}, evidence=False))
                    continue
                perturbed, eff = perturb(holder, scope, size, seed_of(ctx["cid"], k, j))
                cmp = gr_compare(holder, perturbed)
                outcome = gr_outcome(cmp, target)
                row.update(effective=eff, comparison={x: cmp.get(x) for x in ("status", "structural", "numeric")},
                           negative_outcome=outcome, state="completed",
                           **classify_detection(error="comparison_error" if outcome == "error" else None,
                                                prerequisites={"normal_control": normal_ok,
                                                               "effective_size": effective_ok(eff, size)},
                                                evidence=outcome == "numeric_fail"))
        if vid == "V-GRAD-4":
            for j, eps in enumerate(T4_EPS_R, start=1):
                injected_negative(holder, negatives, "T4", eps, seed_of(ctx["cid"], 10, j), progress, "R")
        if vid == "V-GRAD-2":
            for which, code in (("N1", 11), ("N2", 12)):
                for j, size in enumerate(N12_SIZES_R, start=1):
                    injected_negative(holder, negatives, which, size, seed_of(ctx["cid"], code, j), progress, "R")
            n3_negative(holder, negatives, progress)
        if vid == "V-ADP-3":
            adp3_negative(holder, negatives, "R", progress)
        if vid == "V-SR-2":
            injected_negative(holder, negatives, "n1g", N1G_SIZE, 0, progress, "R")


# ---- injected negatives: T4, N1 / N2, n1g (report 118.8, 120.5, 124.1, 125.2) --------------------------------


def faulty_passes(holder, which: str, size: float, seed: int, count: int) -> dict[str, Any]:
    """`count` Q passes with the injection, then one correct Q pass (except n1g, compared with the normal Q1)."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx

    ctx = holder["ctx"]
    model = ctx["model"]
    logs, outs = [], []
    if which == "n1g":
        resumed = ctx["resumed"]
        name = n1_parameter(resumed.model)
        state = {k: v.clone() for k, v in ctx["rsnap"]["state"].items()}
        before = state[name].double()
        state[name] = state[name] * (1.0 + size)
        from stage5.s519.init import state_sha256

        snap = {"state": state, "sha256": state_sha256(state)}
        eff = float((state[name].double() - before).norm()) / float(before.norm()) if float(before.norm()) else None
        for _ in range(count):
            outs.append(ctx["run_resumed"](snap))
            dm.check_finite(outs[-1], "n1g Q")
        return {"faulty": outs, "clean": holder["qs"][0], "logs": [{"parameter": name, "effective": [eff]}],
                "attributed": True, "effective": [eff]}
    if which == "T4":
        preset = ctx["cid"].split(":")[1]
        windows = len(ctx["video"])

        def shifted(x):
            g = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(x.shape, generator=g, dtype=torch.float64).to(device=x.device)
            return x + (noise * (size * float(x.double().norm()) / float(noise.norm()))).to(x.dtype)

        for _ in range(count):
            by_input: dict[int, dict[str, Any]] = {}
            log: list = []
            logs.append(log)

            def record(x, by_input=by_input, log=log):
                window = by_input.get(id(x))
                if window is None:
                    window = {"calls": 0, "first_unchanged": None, "injections": 0, "effective": []}
                    by_input[id(x)] = window
                    log.append(window)
                window["calls"] += 1
                if window["calls"] == 1:
                    window["first_unchanged"] = True
                    return x
                y = shifted(x)
                window["injections"] += 1
                window["effective"].append(float((y.double() - x.double()).norm()) / float(x.double().norm()))
                return y
            if preset == "C0":
                original = model._c0_window
                model._c0_window = lambda points, features, o=original, r=record: o(points, r(features))
            else:
                original = model.adapter.region_a
                model.adapter.region_a = lambda position, pos, x, o=original, r=record: o(position, pos, r(x))
            try:
                outs.append(ctx["run"](True))
            finally:
                if preset == "C0":
                    del model._c0_window
                else:
                    del model.adapter.region_a
            dm.check_finite(outs[-1], "T4 Q")
        attributed = all(len(log) == windows and all(w["calls"] == 2 and w["first_unchanged"]
                                                     and w["injections"] == 1 for w in log) for log in logs)
        effective = [e for log in logs for w in log for e in w["effective"]]
    else:   # N1 (tokenizer input) / N2 (fusion target input)
        module = model.s519_context.tokenizer if which == "N1" else model.s519_context.fusion
        windows = len(ctx["video"])
        for _ in range(count):
            state = {"calls": 0, "effective": []}
            logs.append(state)
            original = module.forward

            def forward(feature, *rest, original=original, state=state):
                index = state["calls"]
                state["calls"] += 1
                norm = float(feature.double().norm())
                if norm == 0:
                    state["effective"].append(None)
                    return original(feature, *rest)
                g = torch.Generator(device="cpu").manual_seed(seed + index)
                noise = torch.randn(feature.shape, generator=g, dtype=torch.float64).to(feature.device)
                y = feature + (noise * (size * norm / float(noise.norm()))).to(feature.dtype)
                state["effective"].append(float((y.double() - feature.double()).norm()) / norm)
                return original(y, *rest)
            module.forward = forward
            try:
                outs.append(ctx["run"](True))
            finally:
                del module.forward
            dm.check_finite(outs[-1], f"{which} Q")
        attributed = all(s["calls"] == windows for s in logs)
        effective = [e for s in logs for e in s["effective"]]
    clean = ctx["Q"]()
    dm.check_finite(clean, f"{which} clean Q")
    fx.seed_verification_rng()
    gx.restore(model, ctx["snap"])
    return {"faulty": outs, "clean": clean, "logs": logs, "attributed": attributed, "effective": effective}


def n1_parameter(model) -> str:
    """The fixed parameter of n1 / n1g (report 120.5): the last head weight in named_parameters order."""
    names = [n for n, _ in model.named_parameters() if n.startswith("pointnext.head") and n.endswith(".weight")]
    if not names:
        raise MappingFailed("no pointnext.head weight for n1 / n1g")
    return names[-1]


def injected_negative(holder, negatives: list, which: str, size: float, seed: int, progress, side: str) -> None:
    progress.update(stage="negatives", negative=which, size=size)
    row = record_negative(negatives, {"negative": which, "size": size, "target": "whole", "state": "started"})
    if expected_negatives(f"{side}:{holder['ctx']['cid']}", ACTIVE["scope"]).get(row["id"], {}).get("record_only"):
        row["record_only"] = True
    count = 3
    try:
        trial = faulty_passes(holder, which, size, seed, count)
    except (BudgetExceeded, MappingFailed):
        raise
    except Exception as error:  # noqa: BLE001 - the negative's own failure is recorded, then the stage stops
        row.update(state="error", **classify_detection(error=f"{type(error).__name__}: {error}"[:200],
                                                       prerequisites={}, evidence=False))
        raise
    family = holder["family"]
    realised = rel_pair(subset(trial["clean"], family), subset(trial["faulty"][0], family), family)
    effective = trial["effective"]
    eff_ok = bool(effective) and all(effective_ok(e, size) for e in effective)
    prerequisites = {"injection_attributed": trial["attributed"], "effective_size": eff_ok,
                     "realised_change_defined": realised["value"] is not None,
                     "realised_change_nonzero": realised["value"] is not None and realised["value"] > 0}
    row.update(logs=trial["logs"], realised_change=realised)
    if side == "R":
        cmp = gr_compare(holder, trial["faulty"][0])
        outcome = gr_outcome(cmp, "whole")
        prerequisites["normal_control"] = holder.get("gr_normal_ok") is True
        row.update(comparison={x: cmp.get(x) for x in ("status", "structural", "numeric")}, negative_outcome=outcome,
                   state="completed", **classify_detection(error="comparison_error" if outcome == "error" else None,
                                                           prerequisites=prerequisites,
                                                           evidence=outcome == "numeric_fail"))
    else:
        dp = gp_detect(holder, trial["faulty"][0])
        prerequisites.update(gp_prerequisites(holder), negative_value_defined=dp["value"] is not None)
        if ACTIVE["scope"] == "grad2":
            row["auxiliary"] = auxiliary_ratios(realised["value"], dp["value"], dp.get("threshold"))
        row.update(gp=dp, negative_outcome="numeric_fail" if dp["met"] else "pass", state="completed",
                   **classify_detection(error=dp.get("error"), prerequisites=prerequisites, evidence=dp["met"]))


def n3_negative(holder, negatives: list, progress) -> None:
    """N3 / N3c on C2 (report 118.8.1); C1 is not applicable (the mean does not depend on the order)."""
    import torch

    ctx = holder["ctx"]
    preset = ctx["cid"].split(":")[1]
    if not preset.startswith("C2"):
        record_negative(negatives, {"negative": "N3", "state": "not_applicable",
                                    "reason": "C1 mean context does not depend on the token order"})
        return
    context = ctx["model"].s519_context
    family = holder["family"]
    results = {}
    for which in ("N3", "N3c"):
        progress.update(stage="negatives", negative=which)
        state = {"calls": [], "outs": []}
        original = context.mix

        def mix(tokens, original=original, which=which, state=state):
            state["calls"].append(int(tokens.shape[0]))
            if tokens.shape[0] != 3:
                return original(tokens)
            order = torch.tensor([0, 2, 1], device=tokens.device)
            out = original(tokens.index_select(0, order))
            return out.index_select(0, order) if which == "N3c" else out
        outs = []
        for _ in range(3):
            context.mix = mix
            try:
                outs.append(ctx["run"](True))
            finally:
                del context.mix
            dm.check_finite(outs[-1], f"{which} Q")
        clean = ctx["Q"]()
        results[which] = {"faulty": outs, "clean": clean, "calls": list(state["calls"]),
                          "attributed": state["calls"] == [3, 3, 3],
                          "realised": rel_pair(subset(clean, family), subset(outs[0], family), family)}
    n3, n3c = results["N3"], results["N3c"]
    cmp = gr_compare(holder, n3["faulty"][0])
    outcome = gr_outcome(cmp, "whole")
    v3, vc_ = n3["realised"]["value"], n3c["realised"]["value"]
    ratio_ok = None if vc_ is None or v3 is None else (v3 > 0 if vc_ == 0 else v3 >= N3_RATIO * vc_)
    prerequisites = {"normal_control": holder.get("gr_normal_ok") is True,
                     "injection_attributed": n3["attributed"] and n3c["attributed"],
                     "realised_change_defined": v3 is not None and vc_ is not None,
                     "realised_change_nonzero": v3 is not None and v3 > 0}
    record_negative(negatives, {"negative": "N3", "target": "whole", "state": "completed",
                                "calls": {"N3": n3["calls"], "N3c": n3c["calls"]},
                                "realised_change": {"N3": n3["realised"], "N3c": n3c["realised"]},
                                "ratio_rule": f">= {N3_RATIO:g} x N3c (N3c = 0: N3 > 0)", "ratio_met": ratio_ok,
                                "comparison": {x: cmp.get(x) for x in ("status", "structural", "numeric")},
                                "negative_outcome": outcome,
                                **classify_detection(error="comparison_error" if outcome == "error" else None,
                                                     prerequisites=prerequisites,
                                                     evidence=outcome == "numeric_fail" and ratio_ok is True)})


def adp3_early_result(*, error: str | None, forward_finite: bool | None, expected_exception: str | None,
                      prerequisites: dict[str, Any]) -> dict[str, Any] | None:
    """V-ADP-3 before the gradient branch (report 124.1, 127.2-DISC-R3): an unrelated error, then a non-finite
    forward (logits / loss obtained before the backward) is an error even with the expected CheckpointError; a
    clean expected exception is a valid detection without any gradient. None: go on to the gradient branch."""
    if error:
        return {"negative_outcome": "error", **classify_detection(error=error, prerequisites={}, evidence=False)}
    if forward_finite is not True:
        return {"negative_outcome": "error",
                **classify_detection(error="non_finite_forward" + ("_with_expected_checkpoint_error"
                                                                   if expected_exception else ""),
                                     prerequisites={}, evidence=False)}
    if expected_exception is not None:
        return {"negative_outcome": "expected_checkpoint_error",
                "gradient_change": "not_applicable_for_expected_checkpoint_error",
                **classify_detection(error=None, prerequisites=prerequisites, evidence=True)}
    return None


def adp3_negative(holder, negatives: list, side: str, progress) -> None:
    """V-ADP-3's list-ownership fixture (report 120.3 / 124.1): the expected CheckpointError, the gradient or (G-P
    only) the logits; the gradient change applies only to the gradient evidence."""
    from torch.utils.checkpoint import CheckpointError

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from s5_19_v2_cases_model import StaleListRegionA
    from stage5.s519.loss import video_loss

    ctx = holder["ctx"]
    model, video = ctx["model"], ctx["video"]
    progress.update(stage="negatives", negative="V-ADP-3")
    row = record_negative(negatives, {"negative": "V-ADP-3:stale_list", "state": "started"})
    count_pass()
    fx.seed_verification_rng()
    gx.restore(model, ctx["snap"])
    negative = StaleListRegionA(model.adapter)
    model.adapter.region_a = negative
    phase, error, expected_exception, grads, logits = "forward", None, None, None, None
    forward_finite, forward_calls = None, None
    try:
        import torch

        model.zero_grad(set_to_none=True)
        out = model.forward_video(video, use_checkpoint=True)
        loss = video_loss(out, video)
        logits = [t.detach().to("cpu") for t in out]
        forward_finite = all(bool(torch.isfinite(t).all()) for t in logits) and bool(
            torch.isfinite(loss.s_v.detach()).all())
        forward_calls = negative.calls
        phase = "backward"
        loss.s_v.backward()
        grads = gx.named_grads(model)
    except CheckpointError as exc:
        if phase == "backward" and negative.calls > len(video):
            expected_exception = str(exc)[:300]
        else:
            error = f"checkpoint_error_not_attributable:{phase}"
    except Exception as exc:  # noqa: BLE001 - an unrelated exception is never a detection
        error = f"unexpected:{type(exc).__name__}:{str(exc)[:200]}"
    finally:
        del model.adapter.region_a
    row.update(phase=phase, calls=negative.calls, windows=len(video), forward_finite=forward_finite,
               exception=expected_exception)
    attributed = negative.calls > len(video)
    base = {"normal_control": holder.get("gr_normal_ok") is True} if side == "R" else gp_prerequisites(holder)
    early = adp3_early_result(error=error, forward_finite=forward_finite, expected_exception=expected_exception,
                              prerequisites={**base, "injection_attributed": attributed})
    if early is not None:
        row.update(state="completed", **early)
        return
    dm.check_finite(grads, "V-ADP-3 negative")
    family = holder["family"]
    realised = rel_pair(subset(holder["qs"][0], family), subset(grads, family), family)
    grad_prereq = {**base, "injection_attributed": attributed, "realised_change_defined": realised["value"] is not None,
                   "realised_change_nonzero": realised["value"] is not None and realised["value"] > 0}
    if side == "R":
        cmp = gr_compare(holder, grads)
        outcome = gr_outcome(cmp, "whole")
        row.update(forward_calls=forward_calls, realised_change=realised, negative_outcome=outcome,
                   comparison={x: cmp.get(x) for x in ("status", "structural", "numeric")}, state="completed",
                   **classify_detection(error="comparison_error" if outcome == "error" else None,
                                        prerequisites=grad_prereq, evidence=outcome == "numeric_fail"))
        return
    import torch

    reference_logits = holder["normal_stash"]["logits"][0]
    finite = all(bool(torch.isfinite(t).all()) for t in logits) and all(bool(torch.isfinite(t).all())
                                                                        for t in reference_logits)
    if not finite or len(logits) != len(reference_logits) or any(a.shape != b.shape for a, b in
                                                                 zip(logits, reference_logits)):
        row.update(state="completed", negative_outcome="error",
                   **classify_detection(error="logits_non_finite_or_structural", prerequisites={}, evidence=False))
        return
    logit_diff = max(float((a.double() - b.double()).abs().max()) for a, b in zip(reference_logits, logits))
    dp = gp_detect(holder, grads)
    grad_ok = all(v is True for v in grad_prereq.values()) and dp["value"] is not None and dp["met"]
    logits_ok = all(v is True for v in base.values()) and attributed and logit_diff > LOGITS_TOL
    if grad_ok:
        outcome = "numeric_fail"
    elif logits_ok:
        outcome = "logits_detected"
    else:
        outcome = "pass"
    prerequisites = {**base, "injection_attributed": attributed}
    row.update(forward_calls=forward_calls, realised_change=realised, gp=dp, logits_max_abs=logit_diff,
               gradient_change=("measured" if grad_ok else "not_applicable_for_logits_detection" if logits_ok
                                else "measured"),
               negative_outcome=outcome, state="completed",
               **classify_detection(error=dp.get("error"), prerequisites=prerequisites, evidence=grad_ok or logits_ok))


# ---- G-P ------------------------------------------------------------------------------------------------------


def gp_prerequisites(holder) -> dict[str, Any]:
    gp = holder.get("gp") or {}
    return {"normal_control": gp.get("normal_checks_pass"), "d_p2": gp.get("d_p2")}


def gp_detect(holder, back: dict) -> dict[str, Any]:
    """D_P1 on the compared family: the negative's difference against R1 >= max(DP_FLOOR, DP_FACTOR x noise)."""
    gp = holder.get("gp") or {}
    family = holder["family"]
    value = rel_pair(subset(holder["rs"][0], family), subset(back, family), family)
    if value["kind"] in ("structural", "non_finite", "empty"):
        return {"value": None, "met": False, "error": f"negative_comparison_{value['kind']}", "detail": value}
    threshold = gp.get("threshold")
    met = value["value"] is not None and threshold is not None and value["value"] >= threshold
    return {"value": value["value"], "kind": value["kind"], "threshold": threshold, "met": met}


def p_normal_stage(holder, values, progress, device) -> None:
    import torch

    run_normal("P", holder, values, progress)
    ctx = holder["ctx"]
    rs, qs, family = holder["rs"], holder["qs"], holder["family"]
    stash = holder["normal_stash"]
    checks: dict[str, Any] = {}
    kind = ctx["kind"]
    if kind in ("parameters", "sr2"):
        checks["forward_F"] = vc.compare_forward(stash["logits"][0], stash["logits"][1], stash["s"][0], stash["s"][1])
    if kind == "sr2":
        checks["state_E"] = {"status": "pass" if all(ctx["state_checks"].values()) else "fail",
                             "checks": dict(ctx["state_checks"])}
    if kind == "vid1":
        import s5_19_v1_fixtures as fx
        import s5_19_v2_fixtures as gx
        from stage5.s519.loss import video_loss

        checks["forward_F_A"] = vc.compare_forward(stash["logits"][0], stash["logits"][1])
        changed = [dict(ctx["video"][0], features=ctx["video"][0]["features"] + 0.5), ctx["video"][1]]
        with torch.no_grad():                        # forward only (not a logical pass)
            fx.seed_verification_rng()
            gx.restore(ctx["model"], ctx["snap"])
            video_loss(ctx["model"].forward_video(ctx["b1"], use_checkpoint=False), ctx["b1"])
            moved = [t.detach().to("cpu") for t in ctx["model"].forward_video(changed, use_checkpoint=False)]
        checks["sensitivity"] = {"status": "pass" if vc.compare_forward(stash["logits"][0], moved)["status"] == "fail"
                                 else "fail"}
        checks["group_denominator"] = {"status": "pass" if stash["z"][0] != stash["z"][1] else "fail"}
    if kind == "sa3":
        checks["branch_sum_production"] = {"status": "pass", "record": rel_pair(rs[0], qs[0], family)}
    noise_r, noise_q = noise_of(rs[:3], family), noise_of(qs[:3], family)
    normal = rel_pair(subset(rs[0], family), subset(qs[0], family), family)
    gp: dict[str, Any] = {"checks": checks, "noise_R": noise_r, "noise_Q": noise_q, "normal_comparison": normal}
    values["gp"] = gp
    holder["gp"] = gp
    statuses = [c.get("status") for c in checks.values()]
    if normal["kind"] == "structural":
        statuses.append("fail")
    gp["normal_checks_pass"] = all(s == "pass" for s in statuses)
    gp["normal_checks_status"] = vc.worst_status(statuses) if statuses else "pass"
    if "error" in (noise_r["state"], noise_q["state"]) or normal["kind"] in ("non_finite", "empty"):
        gp.update(state="error")
        raise RuntimeError("G-P noise or normal comparison not computable (structural / non-finite / empty)")
    if "undefined" in (noise_r["state"], noise_q["state"]):
        gp.update(state="inconclusive", reason="noise_undefined", d_p2=None)
        return
    gp["noise"] = max(noise_r["value"], noise_q["value"])
    gp["threshold"] = dp_threshold(gp["noise"])
    if normal["value"] is None:
        gp.update(state="inconclusive", reason="normal_comparison_undefined", d_p2=None)
        return
    gp["d_p2"] = normal["value"] < gp["threshold"]
    gp["state"] = "measured" if gp["d_p2"] else "inconclusive"
    if not gp["d_p2"]:
        gp["reason"] = "production_normal_comparison_deviates"


def w2_rows(reference: dict, productions: list, units: dict[str, list[str]]) -> dict[str, Any]:
    """The inherited W2 per unit (rc.w2_unit: across = reference vs each production pass, within = production
    pairs, limit = 1.5 x within, exact equality when within is 0), with the ratio, the sample size and the H4 flag
    "representativeness to be checked" (report 118.6, 127.2-DISC-R4). A record: it stops nothing, and the old
    W2_not_met of S3 is not touched."""
    rows = {}
    for unit, members in units.items():
        row = dict(rc.w2_unit([reference], productions, members))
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


def p_h1_stage(holder, values, progress, device) -> None:
    """H1 (report 120.6, 122.1): the R file checked against this process, then reference vs production."""
    import torch

    ctx = holder["ctx"]
    record = values["normal"]
    root = work_root() / "h1"
    path, mpath = root / f"{safe_name(ctx['cid'])}.pt", root / f"{safe_name(ctx['cid'])}.json"
    h1: dict[str, Any] = {"judged": False}
    values["h1"] = h1
    if not path.is_file() or not mpath.is_file():
        h1["reason"] = "h1_reference_missing"
        raise GateNotMet("h1_reference_missing")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    h1["manifest_sha256"] = file_sha256(mpath)
    want_r = dc.requested("D1")
    mismatched = [k for k, ok in {
        "condition": manifest.get("condition") == ctx["cid"],
        "run_id": manifest.get("run_id") == os.environ.get(RUN_ID_ENV),
        "expected": manifest.get("expected_sha256") == record["expected_sha256"],
        "family": manifest.get("family_sha256") == record["family_sha256"],
        "comparison_start_state": manifest.get("snap_sha256") == record["snap_sha256"],
        "fixture_content": manifest.get("content_sha256") == record["content_sha256"],
        "source": manifest.get("source_sha256") == json_sha256(sources()),
        "fixture_manifest": manifest.get("fixture_manifest_sha256") == ctx.get("fixture_manifest_sha256"),
        "file": manifest.get("file_sha256") == file_sha256(path),
        "r_config_is_d1": all((manifest.get("config") or {}).get(k) == v for k, v in want_r.items()),
        "p_config_is_default": all(dc.actual_config().get(k) == v for k, v in li.DEFAULT_CONFIG.items()),
    }.items() if not ok]
    if mismatched:
        h1.update(reason="h1_reference_mismatch", mismatched=mismatched)
        raise GateNotMet(f"h1_reference_mismatch: {mismatched}")
    reference = torch.load(path, weights_only=False)
    family = holder["family"]
    fam = FAMILY[ctx["cid"].split(":")[0]]
    units = dm.units_of(family, fam)
    # W2 / H4 first (a record; DISC-R4), then the H1 stop condition.
    w2 = {side: w2_rows(reference[key], prods, units)
          for side, key, prods in (("R", "R1", holder["rs"]), ("Q", "Q1", holder["qs"]))}
    values["w2"] = {"rows": w2, "factor": rc.W2_FACTOR,
                    "h4_review_units": sorted(f"{side}:{unit}" for side, rows in w2.items()
                                              for unit, row in rows.items() if row.get("h4_review")),
                    "undefined_units": sorted(f"{side}:{unit}" for side, rows in w2.items()
                                              for unit, row in rows.items() if row["state"] == "undefined")}
    rows: dict[str, Any] = {}
    gross = False
    for side, ref_key, prods in (("R", "R1", holder["rs"]), ("Q", "Q1", holder["qs"])):
        ref = reference[ref_key]
        for unit, members in units.items():
            values_ = [dm.distance(ref, p, members) for p in prods]
            if any(v.get("kind") in ("structural", "non_finite") for v in values_):
                rows[f"{side}:{unit}"] = {"state": "error", "values": values_}
                raise RuntimeError(f"H1 {side}:{unit}: structural or non-finite")
            undefined = any(v["value"] is None for v in values_)
            peak = None if undefined else max(v["value"] for v in values_)
            met = not undefined and peak <= H1_LIMIT
            rows[f"{side}:{unit}"] = {"max": peak, "undefined": undefined, "met": met}
            gross = gross or not met
    path.unlink()
    mpath.unlink()
    h1.update(judged=True, met=not gross, rows=rows, limit=H1_LIMIT, reference_deleted=True)
    if gross:
        raise GateNotMet("reference_production_gross_mismatch")


def p_negatives_stage(holder, values, progress, device) -> None:
    ctx = holder["ctx"]
    vid = ctx["cid"].split(":")[0]
    gp = holder.get("gp") or {}
    negatives: list = []
    values["negatives"] = negatives
    if gp.get("state") != "measured":
        raise GateNotMet(f"G-P normal not measured: {gp.get('reason')}")
    with path_install("P", holder):
        if vid == "V-GRAD-4":
            for j, eps in enumerate(T4_EPS_P, start=1):
                injected_negative(holder, negatives, "T4", eps, seed_of(ctx["cid"], 20, j), progress, "P")
        if vid == "V-GRAD-2":
            for which, code in (("N1", 21), ("N2", 22)):
                for j, size in enumerate(N12_SIZES_P[ACTIVE["scope"]], start=1):
                    injected_negative(holder, negatives, which, size, seed_of(ctx["cid"], code, j), progress, "P")
        if vid in ("V-GRAD-3", "V-VID-1", "V-SR-2"):
            scope = {"kind": "whole", "members": [n for n in holder["family"]
                                                  if holder["rs"][0].get(n) is not None]}
            progress.update(stage="negatives", negative="global_systematic", size=GP_SYSTEMATIC)
            row = record_negative(negatives, {"negative": "GP:global_systematic", "size": GP_SYSTEMATIC,
                                              "target": "whole", "state": "started"})
            perturbed, eff = perturb(holder, scope, GP_SYSTEMATIC, seed_of(ctx["cid"], 23, 1))
            dp = gp_detect(holder, perturbed)
            row.update(effective=eff, gp=dp, negative_outcome="numeric_fail" if dp["met"] else "pass",
                       state="completed",
                       **classify_detection(error=dp.get("error"),
                                            prerequisites={**gp_prerequisites(holder),
                                                           "effective_size": effective_ok(eff, GP_SYSTEMATIC),
                                                           "negative_value_defined": dp["value"] is not None},
                                            evidence=dp["met"]))
        if vid == "V-ADP-3":
            adp3_negative(holder, negatives, "P", progress)
        if vid == "V-SR-2":
            injected_negative(holder, negatives, "n1g", N1G_SIZE, 0, progress, "P")
            sr2_state_negatives(holder, negatives, progress)


def sr2_state_negatives(holder, negatives: list, progress) -> None:
    """n1 / n2 (report 120.5): negatives of the state check E."""
    import random

    import numpy as np
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_cases_run as v2run
    from stage5.s519.run_state import resume_run

    ctx = holder["ctx"]
    e_ok = all(ctx["state_checks"].values())
    progress.update(stage="negatives", negative="n1")
    name = n1_parameter(ctx["resumed"].model)
    state = {k: v.detach().to("cpu").clone() for k, v in ctx["resumed"].model.state_dict().items()}
    before = state[name].double()
    state[name] = state[name] * (1.0 + N1G_SIZE)
    eff = float((state[name].double() - before).norm()) / float(before.norm()) if float(before.norm()) else None
    detected = not fx.states_equal(state, ctx["captured"]["model"])
    record_negative(negatives, {"negative": "n1", "parameter": name, "effective": eff, "state": "completed",
                                "negative_outcome": "numeric_fail" if detected else "pass",
                                **classify_detection(error=None, prerequisites={
                                    "normal_control": e_ok, "effective_size": effective_ok(eff, N1G_SIZE)},
                                    evidence=detected)})
    progress.update(stage="negatives", negative="n2")
    for _ in range(7):                                # move every RNG away from the saved state first
        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, device="cuda")
    before_rng = v2run._raw_rng()
    differs = not v2run._same_raw_rng(before_rng, ctx["captured"]["raw_rng"])["torch_cpu"]
    row = record_negative(negatives, {"negative": "n2", "state": "started", "pre_state_differs": differs})
    original = torch.set_rng_state
    torch.set_rng_state = lambda _state: None         # omit restoring the torch CPU RNG only
    try:
        resumed2 = resume_run(**ctx["resume_args"])
    finally:
        torch.set_rng_state = original
    after = v2run._same_raw_rng(v2run._raw_rng(), ctx["captured"]["raw_rng"])
    del resumed2
    detected = after["torch_cpu"] is False
    row.update(state="completed", rng_checks=after, negative_outcome="numeric_fail" if detected else "pass",
               **classify_detection(error=None, prerequisites={"normal_control": e_ok, "pre_state_differs": differs},
                                    evidence=detected))
    fx.seed_verification_rng()


# ---- U0 gate (the U0-R / U0-P line of this run; report 122.4) ---------------------------------------------------


def u0_gate(which: str, run_id: str) -> dict[str, Any]:
    path = os.environ.get(rc.RECORDS_ENV)
    if not path:
        return {"met": False, "reason": f"{rc.RECORDS_ENV} is not set"}
    lines, _ = vc.read_lines(Path(path))
    matches = [line for line in lines if isinstance(line, dict) and line.get("target") == which]
    if len(matches) != 1:
        return {"met": False, "reason": f"{which}: {len(matches)} lines"}
    line = matches[0]
    v = line.get("values") or {}
    config = (line.get("config") or {}).get("at_start") or {}
    want = dc.requested("D1") if which == "U0-R" else li.DEFAULT_CONFIG
    checks = {"schema": line.get("schema") == SCHEMAS[ACTIVE["scope"]], "run_id": line.get("run_id") == run_id,
              "status": line.get("status") == "diagnostic", "valid": line.get("valid") is True,
              "completed": line.get("state") == "completed",
              "candidate_conditions_met": v.get("candidate_conditions_met") is True,
              "every_op_unit_verified": sorted(v.get("unit_verified_ops") or []) == sorted(rc.OPS),
              "config": all(config.get(k) == val for k, val in want.items())}
    return {"met": all(checks.values()), "which": which, "checks": checks, "line_sha256": rc.line_sha256(line)}


# ---- case state of one R / P line (report 120.6) --------------------------------------------------------------

ERROR_STAGE_STATES = ("exception", "oom", "non_finite", "budget_exceeded", "mapping_failed", "started")


def case_state(line: dict[str, Any]) -> dict[str, Any]:
    """error > fail > inconclusive > needs_review > pass, every reason kept; a negative's inner fail never counts."""
    values = line.get("values") or {}
    found: list[tuple[str, str]] = []
    if line.get("state") in ("exception", "not_standard_json"):
        found.append(("error", f"line: {line.get('state')}"))
    if line.get("state") == "not_run_u0_gate":
        found.append(("inconclusive", "U0 gate not met"))
    if (line.get("config") or {}).get("unchanged") is False:
        found.append(("inconclusive", "setting changed during the process"))
    for name, stage in (values.get("stages") or {}).items():
        st = stage.get("state")
        if st in ERROR_STAGE_STATES:
            found.append(("error", f"{name}: {st}"))
        elif st in ("gate_not_met", "unverified_op_used"):
            found.append(("inconclusive", f"{name}: {st}: {stage.get('reason', '')}"[:200]))
    gr = values.get("gr_normal")
    if gr:
        found.append((gr["status"], f"G-R normal: {gr['status']}"))
    gp = values.get("gp")
    if gp:
        if gp.get("normal_checks_status") in ("fail", "error"):
            found.append((gp["normal_checks_status"], "G-P normal checks"))
        if gp.get("state") == "inconclusive":
            found.append(("inconclusive", gp.get("reason") or "G-P"))
    scope = line.get("scope") if line.get("scope") in SCOPES else "full"
    expected = expected_negatives(str(line.get("target")), scope)
    for row in values.get("negatives") or []:
        test = row.get("detection_test")
        if (expected.get(row.get("id")) or {}).get("record_only"):
            effect = record_only_effect(row)
            if effect == "error":
                found.append(("error", f"negative {row.get('id')}: error"))
            elif effect == "measurement_invalid":
                found.append(("inconclusive", f"record_only_measurement_invalid: {row.get('id')}"))
            continue
        if test == "error":
            found.append(("error", f"negative {row.get('negative')}: error"))
        elif test in ("missed", "not_evaluated"):
            found.append(("inconclusive", f"negative {row.get('negative')}: {test}"))
    status = vc.worst_status([s for s, _ in found]) if found else "pass"
    return {"status": status, "reasons": [f"{s}: {r}" for s, r in found if s != "pass"]}


# ---- processes ------------------------------------------------------------------------------------------------


def mode_run(target: str) -> int:
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        raise SystemExit(f"{RUN_ID_ENV} is not set")
    scope = resolve_scope(os.environ.get(SCOPE_ENV))
    ACTIVE["scope"] = scope
    if target not in scope_targets(scope):
        raise SystemExit(f"{target} is not a discrimination target of scope {scope}")
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    line: dict[str, Any] = {"schema": SCHEMAS[scope], "scope": scope, "run_id": run_id, "target": target,
                            "status": "diagnostic", "reasons": [], "valid": False, "state": "exception", "values": {},
                            "config": {}, "candidates": CANDIDATES_BY_SCOPE[scope]}
    BUDGET.update(passes=0, limit=expected_passes(target, scope))
    try:
        line["source_sha256"], line["runtime"] = sources(), diag._runtime()
        if target == "U0-R" or target.startswith("R:"):
            line["config"] = dc.apply_variant("D1")
        else:
            line["config"] = {"at_start": li.check_default_config()}
        if target in ("U0-R", "U0-P"):
            rc.u0(line)
        elif target.startswith("FIX:"):
            fix_run(target.split(":")[-1], line)
        else:
            side, cid = target.split(":", 1)
            register_conditions()
            install_dispatch()
            stages = ((("normal", r_normal_stage), ("negatives", r_negatives_stage)) if side == "R" else
                      (("normal", p_normal_stage), ("h1", p_h1_stage), ("negatives", p_negatives_stage)))
            rc.setting_run(cid, line, u0_gate("U0-R" if side == "R" else "U0-P", run_id), through="U2_U3",
                           extra_stages=stages)
        line["config"]["after"] = dc.actual_config()
        line["config"]["unchanged"] = line["config"]["after"] == line["config"]["at_start"]
        if not line["config"]["unchanged"]:
            line.update(valid=False, state="config_changed")
    except BaseException as error:  # noqa: BLE001 - keep what was obtained
        line["valid"], line["state"] = False, "exception"
        line["reasons"] = [f"{type(error).__name__}: {error}"[:300]]
        try:
            line["values"]["traceback"] = traceback.format_exc()[-3000:]
        except Exception:  # noqa: BLE001
            pass
    line["passes"] = {"counted": BUDGET["passes"], "expected": expected_passes(target, scope)}
    if target.startswith(("R:", "P:")):
        line["case"] = case_state(line)
    try:
        text = json.dumps(line, sort_keys=True, allow_nan=False, default=str)
    except ValueError as error:
        text = json.dumps({**{k: line[k] for k in ("schema", "scope", "run_id", "target", "status")}, "valid": False,
                           "state": "not_standard_json", "reasons": [str(error)[:300]]}, sort_keys=True)
    saved = json.loads(text)
    stream.write(text + "\n")
    stream.close()
    return 0 if saved.get("valid") is True and saved.get("state") == "completed" else 3


def mode_selftest() -> int:
    result = selftest()
    print(json.dumps({"schema": SCHEMA + "_selftest", **result}, sort_keys=True))
    return 0 if result["passed"] else 1


# ---- summary --------------------------------------------------------------------------------------------------


def evaluate_records(lines: list, calls: list, run_id: str | None, read_problems: list | None = None,
                     scope: str = "full", selftest_passed: bool | None = None) -> dict[str, Any]:
    """The summary as a pure function of the saved lines (the self test feeds it synthetic records). Collection and
    record validity (`all_targets_collected`) are reported apart from the discrimination of each type. grad2 also
    gets the judgement table of the plan (5.1); record-only negatives never count for discrimination (5.2)."""
    problems: list[str] = list(read_problems or [])
    line_problems: dict[str, list[str]] = {}
    targets, conditions_list = scope_targets(scope), scope_conditions(scope)
    anomalies: dict[str, list[str]] = {}                       # the execution-anomaly row of the plan's table (5.1)

    def flag(target: str, text: str) -> None:
        problems.append(f"{target}:{text}")
        line_problems.setdefault(target, []).append(text)

    good: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            problems.append(f"line{number}:not_an_object")
            continue
        target = line.get("target")
        if not (isinstance(target, str) and target in targets):
            problems.append(f"line{number}:target_invalid")
            continue
        if target in good:
            flag(target, "duplicated_line")
            continue
        good[target] = line
        for key, want in (("schema", SCHEMAS[scope]), ("scope", scope), ("run_id", run_id), ("status", "diagnostic")):
            if line.get(key) != want:
                flag(target, key)
        if type(line.get("valid")) is not bool or line["valid"] != (line.get("state") == "completed"):
            flag(target, "valid_state")
        if line.get("candidates") != CANDIDATES_BY_SCOPE[scope]:
            flag(target, "candidates")
        passes = line.get("passes") or {}
        counted = passes.get("counted")
        if not isinstance(counted, int) or counted > expected_passes(target, scope):
            flag(target, "passes_over_budget")
        elif line.get("state") == "completed" and counted != expected_passes(target, scope):
            flag(target, "passes_short")                         # DISC-R1: a complete process ran every pass
    order = [line.get("target") for line in lines if isinstance(line, dict)]
    if order != [t for t in targets if t in order]:
        problems.append("order")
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
            flag(call["target"], "exit_code")
    if covered != len(lines):
        problems.append("lines_outside_any_invocation")
    # Settings per path, and one source for the whole run (DISC-R5).
    want_r, want_p = dc.requested("D1"), li.DEFAULT_CONFIG
    sources_seen = {json_sha256(line.get("source_sha256")) for line in good.values()}
    common_source = next(iter(sources_seen)) if len(sources_seen) == 1 else None
    for target, line in good.items():
        config = (line.get("config") or {}).get("at_start") or {}
        want = want_r if target == "U0-R" or target.startswith("R:") else want_p
        if any(config.get(k) != v for k, v in want.items()):
            flag(target, "config")
        if line.get("state") == "completed" and (line.get("config") or {}).get("unchanged") is not True:
            flag(target, "config_unchanged")
        if common_source is None or json_sha256(line.get("source_sha256")) != common_source:
            flag(target, "source")
    # The V-SR-2 fixtures: each FIX line, and the manifest every R / P line used (DISC-R5).
    fixtures: dict[str, str | None] = {}
    for preset in (vc.V2_CASES["V-SR-2"] if scope == "full" else ()):
        target = f"FIX:V-SR-2:{preset}"
        line = good.get(target) or {}
        values = line.get("values") or {}
        sha = values.get("manifest_sha256") if line.get("state") == "completed" else None
        if line and line.get("state") == "completed" and (
                not sha or (values.get("manifest") or {}).get("source_sha256") != common_source):
            flag(target, "fixture_manifest")
        fixtures[preset] = sha
    gates = {w: u0_line_gate(good.get(w), w, run_id, scope) for w in ("U0-R", "U0-P")}
    tests_by_target: dict[str, dict[str, str]] = {}
    record_only_by_target: dict[str, dict[str, Any]] = {}
    for target, line in good.items():
        if not target.startswith(("R:", "P:")):
            continue
        values = line.get("values") or {}
        if line.get("state") not in ("exception", "not_standard_json"):
            which = "U0-R" if target.startswith("R:") else "U0-P"
            gate = values.get("u0_gate") or {}
            if gate.get("met") is not gates[which]["met"] or (
                    gates[which]["met"] and gate.get("line_sha256") != gates[which]["line_sha256"]):
                flag(target, "u0_gate_inconsistent")
        if line.get("case") != case_state(line):
            flag(target, "case_inconsistent")
        cid = target.split(":", 1)[1]
        if cid.startswith("V-SR-2:") and (values.get("normal") or {}).get("state") == "completed":
            used = (values.get("normal") or {}).get("fixture_manifest_sha256")
            if not used or used != fixtures.get(cid.split(":")[1]):
                flag(target, "fixture_mismatch")
        # Required negatives by id (DISC-R1): duplicates, unknown ids and, for a complete process, missing ones.
        expected = expected_negatives(target, scope)
        rows = values.get("negatives") or []
        ids = [row.get("id") for row in rows]
        for duplicate in sorted({i for i in ids if ids.count(i) > 1}, key=str):
            flag(target, f"negative_duplicated:{duplicate}")
        for unknown in sorted({i for i in ids if i not in expected}, key=str):
            flag(target, f"negative_unknown:{unknown}")
        missing = [i for i in expected if i not in ids]
        if missing and line.get("state") == "completed":
            flag(target, f"negatives_missing:{len(missing)}")
        tests: dict[str, str] = {}
        for negative_id_, info in expected.items():
            matches = [row for row in rows if row.get("id") == negative_id_]
            if info["record_only"]:                            # plan 5.2: never counted, never ignored when invalid
                row = matches[0] if len(matches) == 1 else {}
                effect = record_only_effect(row) if row else "not_recorded"
                record_only_by_target.setdefault(target, {})[negative_id_] = {
                    "detection_test": row.get("detection_test"), "reason": row.get("reason"), "effect": effect,
                    "auxiliary": row.get("auxiliary"), "value": (row.get("gp") or {}).get("value")}
                if effect in ("error", "measurement_invalid"):
                    flag(target, f"record_only_{effect}:{negative_id_}")
                    anomalies.setdefault(target, []).append(f"record_only {negative_id_}:{effect}")
                continue
            if len(matches) != 1:
                tests[negative_id_] = "not_evaluated"          # missing or duplicated: never dropped
                continue
            row = matches[0]
            if row.get("state") == "not_applicable":
                if info["not_applicable"]:
                    tests[negative_id_] = "not_applicable"
                else:
                    flag(target, f"negative_not_applicable_unexpected:{negative_id_}")
                    tests[negative_id_] = "not_evaluated"
                continue
            if info["not_applicable"]:
                flag(target, f"negative_should_be_not_applicable:{negative_id_}")
            tests[negative_id_] = row.get("detection_test") or "not_evaluated"
        tests_by_target[target] = tests
    conditions: dict[str, Any] = {}
    for cid in conditions_list:
        r_t, p_t = f"R:{cid}", f"P:{cid}"
        r_line, p_line = good.get(r_t) or {}, good.get(p_t) or {}
        rv, pv = r_line.get("values") or {}, p_line.get("values") or {}
        h1 = pv.get("h1") or {}
        manifest_match = bool(h1.get("manifest_sha256")) and h1.get("manifest_sha256") == (
            rv.get("h1_reference") or {}).get("manifest_sha256")
        if h1.get("judged") and not manifest_match:
            flag(p_t, "h1_manifest")
        fix_t = f"FIX:V-SR-2:{cid.split(':')[1]}" if cid.startswith("V-SR-2:") else None
        clean = lambda t: not line_problems.get(t)  # noqa: E731
        r_valid = r_line.get("valid") is True and r_line.get("state") == "completed" and clean(r_t)
        p_valid = p_line.get("valid") is True and p_line.get("state") == "completed" and clean(p_t)
        fix_valid = fix_t is None or ((good.get(fix_t) or {}).get("state") == "completed" and clean(fix_t))
        h1_ok = bool(h1.get("judged")) and h1.get("met") is True and manifest_match
        # DISC-R2: R negatives count only with R and P both validly complete, H1 met on the matching file, the
        # provenance clean (source, settings, fixture), and nothing wrong in the records of R, P or the fixture.
        r_adopted = r_valid and p_valid and h1_ok and fix_valid
        p_usable = p_valid and fix_valid
        required = {side: {i: "not_evaluated" for i, info in expected_negatives(t, scope).items()
                           if not info["record_only"]} for side, t in (("R", r_t), ("P", p_t))}
        tests = {"R": {i: (t if r_adopted or t == "not_applicable" else "not_evaluated")
                       for i, t in tests_by_target.get(r_t, required["R"]).items()},
                 "P": {i: (t if p_usable or t == "not_applicable" else "not_evaluated")
                       for i, t in tests_by_target.get(p_t, required["P"]).items()}}
        statuses = [(r_line.get("case") or {}).get("status", "error"), (p_line.get("case") or {}).get("status",
                                                                                                    "error")]
        if not h1_ok:
            statuses.append("inconclusive")
        w2 = pv.get("w2") or {}
        conditions[cid] = {"status": vc.worst_status(statuses), "R": (r_line.get("case") or {}).get("status"),
                           "P": (p_line.get("case") or {}).get("status"), "h1_judged": h1.get("judged"),
                           "h1_met": h1.get("met"), "h1_manifest_match": manifest_match, "R_valid": r_valid,
                           "P_valid": p_valid, "fixture_valid": fix_valid, "R_negatives_adopted": r_adopted,
                           "P_negatives_usable": p_usable, "detection_tests": tests,
                           "w2_h4_review_units": w2.get("h4_review_units"),
                           "w2_undefined_units": w2.get("undefined_units"),
                           "record_only": record_only_by_target.get(p_t),
                           "normal_controls_ok": (rv.get("normal") or {}).get("W1") is True
                           and (rv.get("gr_normal") or {}).get("status") == "pass"
                           and (pv.get("gp") or {}).get("normal_checks_status") == "pass"
                           and (pv.get("gp") or {}).get("d_p2") is True and h1_ok,
                           "line_problems": {t: line_problems.get(t) for t in (r_t, p_t, fix_t) if t and
                                             line_problems.get(t)}}
    types: dict[str, Any] = {}
    for vid in [v for v in TYPES if any(c.startswith(v + ":") for c in conditions_list)]:
        rows = [conditions[c] for c in conditions_list if c.startswith(vid + ":")]
        counted: dict[str, int] = {}
        for row in rows:
            for side in ("R", "P"):
                for test in row["detection_tests"][side].values():
                    if test != "not_applicable":
                        counted[test] = counted.get(test, 0) + 1
        types[vid] = {"conditions": len(rows), "detection_tests": counted,
                      "discrimination_confirmed": bool(counted) and set(counted) == {"detected"},
                      "representativeness_review_conditions": sorted(
                          c for c in conditions_list
                          if c.startswith(vid + ":") and conditions[c]["w2_h4_review_units"])}
    collected = not problems and sorted(good) == sorted(targets)
    for target, line in good.items():
        for name, stage in ((line.get("values") or {}).get("stages") or {}).items():
            if stage.get("state") in ERROR_STAGE_STATES:
                anomalies.setdefault(target, []).append(f"stage {name}:{stage.get('state')}")
        if line.get("state") in ("exception", "not_standard_json"):
            anomalies.setdefault(target, []).append(f"line:{line.get('state')}")
        for negative_id_, test in tests_by_target.get(target, {}).items():
            if test == "error":
                anomalies.setdefault(target, []).append(f"negative {negative_id_}:error")
    judgement = None
    if scope == "grad2":                                       # plan 5.1: judged apart, all must hold
        # Where a process stopped and what it did not run (plan 5.2); every negative id once needs complete processes.
        incomplete = {t: {"state": line.get("state"), "passes": line.get("passes"),
                          "stages": {k: v.get("state") for k, v in ((line.get("values") or {}).get("stages")
                                                                    or {}).items()},
                          "negatives_not_recorded": [
                              i for i in expected_negatives(t, scope)
                              if i not in [row.get("id") for row in (line.get("values") or {}).get("negatives") or []]]}
                      for t, line in good.items() if line.get("state") != "completed"}
        rows_j = {"selftest": selftest_passed is True,
                  "record_completeness": collected and not incomplete and all(g["met"] for g in gates.values()),
                  "no_execution_anomaly": not anomalies,
                  "normal_controls": all(conditions[c]["normal_controls_ok"] for c in conditions_list),
                  "required_discrimination": types["V-GRAD-2"]["discrimination_confirmed"]}
        judgement = {**rows_j, "overall": all(rows_j.values()), "execution_anomalies": anomalies,
                     "incomplete_processes": incomplete}
    return {"schema": SCHEMAS[scope] + "_summary", "scope": scope, "run_id": run_id, "targets": len(targets),
            "received": len(lines), "selftest_passed": selftest_passed, "judgement": judgement,
            "missing": [t for t in targets if t not in good], "all_targets_collected": collected,
            "u0_gates": gates, "candidates": CANDIDATES_BY_SCOPE[scope], "common_source_sha256": common_source,
            "fixtures": fixtures,
            "logical_passes": {"expected": sum(expected_passes(t, scope) for t in targets),
                               "counted": sum((line.get("passes") or {}).get("counted") or 0
                                              for line in good.values())},
            "conditions": conditions, "types": types, "problems": problems[:120],
            "meaning": "record only: the discrimination of the candidate rules (version 9 draft); no V2 verdict and "
                       "no adopted rule or threshold. all_targets_collected is the record check; a type counts only "
                       "when every required, applicable and adopted test is detected"}


def mode_summarize(records: Path, invocations: Path, scope: str) -> int:
    lines, read_problems = vc.read_lines(records)
    calls, call_problems = vc.read_lines(invocations)
    selftest_path = Path(records).parent / "selftest.json"
    selftest_passed = None
    if selftest_path.is_file():
        try:
            selftest_passed = json.loads(selftest_path.read_text(encoding="utf-8")).get("passed") is True
        except ValueError:
            selftest_passed = False
    out = evaluate_records(lines, calls, os.environ.get(RUN_ID_ENV),
                           list(read_problems) + [f"invocations:{p}" for p in call_problems], scope=scope,
                           selftest_passed=selftest_passed)
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0 if out["all_targets_collected"] else 2


def u0_line_gate(line: dict[str, Any] | None, which: str, run_id: str | None, scope: str = "full") -> dict[str, Any]:
    if not line:
        return {"met": False, "line_sha256": None}
    v = line.get("values") or {}
    config = (line.get("config") or {}).get("at_start") or {}
    want = dc.requested("D1") if which == "U0-R" else li.DEFAULT_CONFIG
    met = (line.get("schema") == SCHEMAS[scope] and line.get("run_id") == run_id and line.get("valid") is True
           and line.get("state") == "completed" and v.get("candidate_conditions_met") is True
           and sorted(v.get("unit_verified_ops") or []) == sorted(rc.OPS)
           and all(config.get(k) == val for k, val in want.items()))
    return {"met": met, "line_sha256": rc.line_sha256(line)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 discrimination check of the candidate G rules (record only)")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("targets")
    sub.add_parser("selftest")
    sub.add_parser("run").add_argument("--target", required=True)
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--records", required=True)
    summarize.add_argument("--invocations", required=True)
    args = parser.parse_args(argv)
    scope = resolve_scope(os.environ.get(SCOPE_ENV))           # every mode refuses an unknown scope
    if args.mode == "targets":
        print("\n".join(scope_targets(scope)))
        return 0
    if args.mode == "selftest":
        return mode_selftest()
    if args.mode == "run":
        return mode_run(args.target)
    return mode_summarize(Path(args.records), Path(args.invocations), scope)


if __name__ == "__main__":
    raise SystemExit(main())
