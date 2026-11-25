"""S5-19 geometry memo, GPU verification VB-G1 (memo plan v6 3.2, 3.3, 3.4; Policy I-7a). Synthetic inputs only.

One process per preset (`--part g1 --preset P`), plus one capacity process (`--part capacity --preset P`). Each
writes ONE new JSONL record (created exclusively before any GPU work, one fsynced line per stage, a failure line and an
end line on any stop); `--aggregate` (no torch, no GPU) judges a complete set of records.

R = M-1 (no memo; the original geometry entry points, checked), Q = memo (GeometryMemoSession; installed for the pass
and restored, checked). Stages of g1, in this order:
  count     condition 3: the geometry ops of every checkpoint region (C0: the whole window path, C1/C2: region A
            only, not the ops outside it) counted on the M-1 forward with counting wrappers that are restored
            (identity) before anything is timed. Fixed and recorded before any memo pass.
  u23       the reference backward of the ops this condition really calls, checked as V2 does (reused:
            s5_19_v2_g_path.capture_calls / op_check / forward_maintained); only accepted ops are installed for G-R.
  gr        G-R (spec A2.2): D1 + reference backward, fixed order R,Q,R,Q,R,Q,R,R; compare_exact(R1, Q1).
            The D1 setting and the reference backward are left (also on exceptions) before anything else; every
            pass records its effective setting and the state of the geometry entry points (condition 1).
  gp        G-P (spec A2.3): the production setting (checked), same order; noise = max(noise_R, noise_Q) of the
            first three of each, threshold max(1e-3, 10 x noise), normal comparison R1 vs Q1, D_P2.
  h1        H1: reference vs production of R1 and of Q1 (whole and groups) <= 1e-3.
  replay    full replay, verify=True, early stop OFF: regions = windows, per region and op the recorded count =
            the count of stage `count`, replayed = recorded = verified, nothing truncated, logits and loss bitwise
            equal to M-1.
  production  memo as in formal training (verify off, torch's early stop): every expected gradient present and
            finite, time and peak of one M-1 and one memo pass (recorded only).
  negatives N-M1 (another window's memo replayed: all checks on, a geometry_memo_invalid stop expected),
            N-M2a (one FPS index shifted in the record: all checks on, the value check of a later input expected
            to stop), N-M2b (same shift, value check 5 off for this pass only: G-R fail and G-P D_P1 expected).
capacity: the R-3 maximum L (two videos of one K = 2 update group, 15 windows each) with the memo as in formal
training, through the whole update group (Z_G division, clip, AdamW step): group 1 creates the optimizer state, group 2
runs with it held; every group's margin_effective = total - peak reserved - non-allocator use is computed and the
SMALLEST must be >= 10 % of total (report 326 MB-G1, 330 MB-G4); before each step every expected gradient must exist
and be finite, Z_G > 0 and the clipped norm finite, or the run stops before the step (MB-G4). The aggregate needs g1 AND capacity records of exactly the nine presets (MB-G2);
G-R also needs identical R repeats and identical Q repeats (MB-G3).

grads status ok / G-P pass means "comparable within the fixed contract", nothing more. needs_review is never pass.
Run only through stage5_s5_19_memo_gpu_run.sh, after the approval; never while another GPU job runs.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

SCHEMA = "s5_19_memo_gpu_v1"
PRESETS = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")
ORDER = ("R", "Q", "R", "Q", "R", "Q", "R", "R")
H1_LIMIT = 1e-3
CAPACITY_MARGIN = 0.10
CAPACITY_GROUPS = 2             # group 1 creates the AdamW state at its step, group 2 runs with the state held
VIDEO_SEED_OFFSET = 31          # synthetic video of g1: v2 fixtures S_INPUT + 31 (not used by V2)
G1_STAGES = ("count", "u23", "gr", "gp", "h1", "replay", "production", "N-M1", "N-M2a", "N-M2b")
NEGATIVES = ("N-M1", "N-M2a", "N-M2b")
G2_STAGES = ("cli_new", "cli_resume", "cli_mode_refused", "restore", "next_fg", "pre_update", "post_update")
SR2_SEED = 42
SOURCES = ("checks/dummy/check_dummy_s5_19_memo_gpu.py", "stage5/s519/geometry_memo.py", "stage5/s519/model.py",
           "stage5/s519/trainer.py", "stage5/s519/loss.py", "checks/dummy/s5_19_verify_common.py",
           "checks/dummy/s5_19_v2_reference_backward.py", "checks/dummy/s5_19_v2_g_path.py",
           "checks/dummy/s5_19_v2_fixtures.py", "checks/dummy/s5_19_v1_fixtures.py")
EXIT = {"pass": 0, "error": 1, "usage": 2, "not_pass": 4}


# ----------------------------------------------------------------------------------------------- records
class Recorder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("x", encoding="utf-8")
        self.rows = 0

    def write(self, row: dict[str, Any]) -> None:
        self.handle.write(json.dumps({"seq": self.rows, **row}, ensure_ascii=False, allow_nan=False, default=str) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.rows += 1

    def close(self) -> None:
        self.handle.close()


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def sources_sha256() -> dict[str, str | None]:
    return {rel: sha256_file(STAGE5 / rel) for rel in SOURCES}


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


# ----------------------------------------------------------------------------------------------- pure helpers
def group_margins(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Report 330 MB-G4: the margin of EVERY group, total - peak_reserved - non_allocator, and the smallest one (the
    group with the largest peak need not be the one with the least room when the non-allocator use differs)."""
    rows = []
    for g in groups:
        values = [g.get(k) for k in ("total", "peak_reserved", "non_allocator")]
        if not all(type(v) is int for v in values) or values[0] <= 0:
            return {"defined": False, "rows": rows}
        margin = values[0] - values[1] - values[2]
        rows.append({"group": g.get("group"), "margin": margin, "fraction": margin / values[0]})
    if not rows:
        return {"defined": False, "rows": rows}
    worst = min(rows, key=lambda r: r["fraction"])
    return {"defined": True, "rows": rows, "min_fraction": worst["fraction"], "min_group": worst["group"]}


def check_before_step(grads: dict[str, Any], names: list[str], sum_z: float, norm: float | None = None) -> None:
    """Report 330 MB-G4: before the AdamW step, every expected gradient exists and is finite and Z_G > 0; after the
    clip, the norm is finite. Raises (the group is not stepped)."""
    if list(grads) != list(names):
        raise RuntimeError("capacity: gradient keys differ from the expected parameters")
    missing = [n for n in names if grads[n] is None]
    if missing:
        raise RuntimeError(f"capacity: {len(missing)} expected gradients missing before the step")
    if any(not bool(g.isfinite().all()) for g in grads.values()):
        raise RuntimeError("capacity: a non-finite gradient before the step")
    if not (type(sum_z) in (int, float) and math.isfinite(sum_z) and sum_z > 0):
        raise RuntimeError("capacity: Z_G is not positive")
    if norm is not None and not math.isfinite(norm):
        raise RuntimeError("capacity: the clipped norm is not finite")


def tree_hashes(root: Path) -> dict[str, str]:
    """Report 330 MB-G5: relative path -> content SHA-256 of every file under root (an overwrite in place is seen)."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# ----------------------------------------------------------------------------------------------- judgement
def judge_preset(rows: list[dict[str, Any]], preset: str, sources: dict[str, Any] | None) -> dict[str, Any]:
    """Condition 2: the record of one g1 process, from its lines only (no torch). Every stage exactly once and in
    order, the header for this preset with these sources, every required result; needs_review and missed are never
    pass. Returns {"status": pass | needs_review | not_pass, "problems": [...]}."""
    problems: list[str] = []
    if [r.get("seq") for r in rows] != list(range(len(rows))):
        problems.append("seq")
    if not rows or rows[0].get("kind") != "header" or rows[0].get("schema") != SCHEMA:
        return {"status": "not_pass", "problems": problems + ["header"]}
    head = rows[0]
    if head.get("part") != "g1" or head.get("preset") != preset:
        problems.append("header_part_or_preset")
    if sources is not None and head.get("sources_sha256") != sources:
        problems.append("sources_differ")
    if None in (head.get("sources_sha256") or {None: None}).values():
        problems.append("sources_missing")
    stages = [r.get("stage") for r in rows if r.get("kind") == "stage"]
    if stages != list(G1_STAGES):
        problems.append("stages_missing_duplicated_or_out_of_order")
    if any(r.get("kind") == "failure" for r in rows):
        problems.append("failure_row")
    if rows[-1].get("kind") != "end" or rows[-1].get("status") != "completed":
        problems.append("end_not_completed")
    by = {r["stage"]: r for r in rows if r.get("kind") == "stage" and stages.count(r.get("stage")) == 1}
    review = False
    count = by.get("count", {})
    windows = count.get("windows")
    expected = count.get("per_window")
    if type(windows) is not int or windows < 2 or not isinstance(expected, list) or len(expected) != windows \
            or any(not isinstance(w, dict) or sum(w.values()) <= 0 for w in expected) \
            or count.get("wrappers_restored") is not True:
        problems.append("count")
    if by.get("u23", {}).get("met") is not True or not by.get("u23", {}).get("verified_ops"):
        problems.append("u23")
    gr = by.get("gr", {})
    if gr.get("config_restored") is not True or not gr.get("passes_ok"):
        problems.append("gr_setting_or_passes")
    if gr.get("r_repeats_identical") is not True or gr.get("q_repeats_identical") is not True:
        problems.append("gr_repeats_not_identical")      # report 326 MB-G3: R1/Q1 alone never decide
    if gr.get("status") == "needs_review":
        review = True
    elif gr.get("status") != "pass":
        problems.append("gr")
    gp = by.get("gp", {})
    if gp.get("noise_state") != "defined" or gp.get("normal_defined") is not True or gp.get("d_p2") is not True \
            or not gp.get("passes_ok"):
        problems.append("gp")
    h1 = by.get("h1", {})
    if not finite(h1.get("max")) or h1["max"] > H1_LIMIT:
        problems.append("h1")
    rp = by.get("replay", {})
    if rp.get("regions") != windows or rp.get("per_window_ops") != expected or rp.get("all_replayed") is not True \
            or rp.get("all_verified") is not True or rp.get("truncated") != 0 or rp.get("logits_equal") is not True \
            or rp.get("loss_equal") is not True or rp.get("entry_points_restored") is not True:
        problems.append("replay")
    pr = by.get("production", {})
    if pr.get("grads_complete") is not True or pr.get("entry_points_restored") is not True:
        problems.append("production")
    for neg in NEGATIVES:
        result = by.get(neg, {}).get("detection_test")
        if result != "detected":
            problems.append(f"{neg}:{result}")
    status = "not_pass" if problems else ("needs_review" if review else "pass")
    return {"status": status, "problems": problems}


def judge_capacity(rows: list[dict[str, Any]], preset: str, sources: dict[str, Any] | None) -> dict[str, Any]:
    problems: list[str] = []
    if [r.get("seq") for r in rows] != list(range(len(rows))):
        problems.append("seq")
    if not rows or rows[0].get("kind") != "header" or rows[0].get("schema") != SCHEMA \
            or rows[0].get("part") != "capacity" or rows[0].get("preset") != preset:
        return {"status": "not_pass", "problems": problems + ["header"]}
    if sources is not None and rows[0].get("sources_sha256") != sources:
        problems.append("sources_differ")
    caps = [r for r in rows if r.get("kind") == "stage" and r.get("stage") == "capacity"]
    if len(caps) != 1 or any(r.get("kind") == "failure" for r in rows) or rows[-1].get("status") != "completed":
        problems.append("capacity_rows")
    else:
        c = caps[0]
        margins = group_margins(c.get("groups") or [])
        if not margins["defined"] or len(margins["rows"]) != CAPACITY_GROUPS \
                or margins["min_fraction"] < CAPACITY_MARGIN \
                or any(g.get("grads_complete_before_step") is not True for g in c.get("groups") or [{}]) \
                or c.get("grads_complete") is not True or c.get("memo_finalized") != 2 * CAPACITY_GROUPS \
                or c.get("groups_completed") != CAPACITY_GROUPS or c.get("updates") != CAPACITY_GROUPS \
                or c.get("optimizer_state_created") is not True:
            problems.append("capacity")
    return {"status": "not_pass" if problems else "pass", "problems": problems}


def judge_g2(rows: list[dict[str, Any]], preset: str, sources: dict[str, Any] | None) -> dict[str, Any]:
    """VB-G2 (memo plan 3.2, report 326.3): the training entry with the memo, the S4-6 restore and the next F/G of a
    memo run, the pre-update gradients m1 vs memo under G-P; the post-update difference is a record only."""
    problems: list[str] = []
    if [r.get("seq") for r in rows] != list(range(len(rows))):
        problems.append("seq")
    if not rows or rows[0].get("kind") != "header" or rows[0].get("schema") != SCHEMA \
            or rows[0].get("part") != "g2" or rows[0].get("preset") != preset:
        return {"status": "not_pass", "problems": problems + ["header"]}
    if sources is not None and rows[0].get("sources_sha256") != sources:
        problems.append("sources_differ")
    stages = [r.get("stage") for r in rows if r.get("kind") == "stage"]
    if stages != list(G2_STAGES):
        problems.append("stages_missing_duplicated_or_out_of_order")
    if any(r.get("kind") == "failure" for r in rows) or rows[-1].get("kind") != "end" \
            or rows[-1].get("status") != "completed":
        problems.append("failure_or_end")
    by = {r["stage"]: r for r in rows if r.get("kind") == "stage" and stages.count(r.get("stage")) == 1}
    new, resume, refused = by.get("cli_new", {}), by.get("cli_resume", {}), by.get("cli_mode_refused", {})
    if new.get("exit") != 0 or new.get("recompute_recorded") is not True or new.get("entry_points_restored") is not True:
        problems.append("cli_new")
    if resume.get("exit") != 0 or not (type(resume.get("updates")) is int and resume["updates"] > 0) \
            or resume.get("recompute_recorded") is not True:
        problems.append("cli_resume")
    if refused.get("refused") is not True or refused.get("files_unchanged") is not True:
        problems.append("cli_mode_refused")
    restore = by.get("restore", {}).get("state_checks")
    if not isinstance(restore, dict) or not restore or not all(v is True for v in restore.values()):
        problems.append("restore")
    review = False
    fg = by.get("next_fg", {})
    gr, gpr = fg.get("gr", {}), fg.get("gp", {})
    if fg.get("u23_met") is not True:
        problems.append("next_fg:u23")
    if gr.get("status") == "needs_review":
        review = True
    elif gr.get("status") != "pass":
        problems.append("next_fg:gr")
    if gr.get("passes_ok") is not True or gr.get("config_restored") is not True \
            or gr.get("r_repeats_identical") is not True or gr.get("q_repeats_identical") is not True:
        problems.append("next_fg:gr_setting_or_repeats")
    if gpr.get("noise_state") != "defined" or gpr.get("d_p2") is not True or gpr.get("passes_ok") is not True:
        problems.append("next_fg:gp")
    if not finite(fg.get("h1_max")) or fg["h1_max"] > H1_LIMIT:
        problems.append("next_fg:h1")
    if fg.get("forward", {}).get("status") != "pass":
        problems.append("next_fg:forward")
    pre = by.get("pre_update", {})
    if pre.get("noise_state") != "defined" or pre.get("d_p2") is not True or pre.get("entry_points_restored") is not True \
            or pre.get("passes") != len(ORDER):
        problems.append("pre_update")
    post = by.get("post_update", {})
    if post.get("recorded") is not True:
        problems.append("post_update")
    status = "not_pass" if problems else ("needs_review" if review else "pass")
    return {"status": status, "problems": problems}


def aggregate(files: dict[str, Path], capacity: dict[str, Path], sources: dict[str, Any],
              g2: dict[str, Path] | None = None) -> dict[str, Any]:
    """Every preset exactly once (g1) and every capacity file given, each judged on its own lines; one source set."""
    problems: list[str] = []
    if sorted(files) != sorted(PRESETS):
        problems.append("presets_not_exactly_the_nine")
    per: dict[str, Any] = {}
    for preset, path in sorted(files.items()):
        try:
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        except (OSError, ValueError) as error:
            per[preset] = {"status": "not_pass", "problems": [f"unreadable:{type(error).__name__}"]}
            continue
        per[preset] = judge_preset(rows, preset, sources)
    caps: dict[str, Any] = {}
    for preset, path in sorted(capacity.items()):
        try:
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        except (OSError, ValueError) as error:
            caps[preset] = {"status": "not_pass", "problems": [f"unreadable:{type(error).__name__}"]}
            continue
        caps[preset] = judge_capacity(rows, preset, sources)
    if sorted(capacity) != sorted(PRESETS):
        problems.append("capacity_presets_not_exactly_the_nine")       # report 326 MB-G2
    g2 = g2 or {}
    if sorted(g2) != sorted(PRESETS):
        problems.append("g2_presets_not_exactly_the_nine")
    seconds: dict[str, Any] = {}
    for preset, path in sorted(g2.items()):
        try:
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        except (OSError, ValueError) as error:
            seconds[preset] = {"status": "not_pass", "problems": [f"unreadable:{type(error).__name__}"]}
            continue
        seconds[preset] = judge_g2(rows, preset, sources)
    states = [v["status"] for v in [*per.values(), *caps.values(), *seconds.values()]]
    if problems or "not_pass" in states:
        status = "not_pass"
    elif "needs_review" in states:
        status = "needs_review"
    else:
        status = "pass"
    return {"status": status, "problems": problems, "presets": per, "capacity": caps, "g2": seconds}


# ----------------------------------------------------------------------------------------------- GPU helpers
@contextlib.contextmanager
def counting(model, targets):
    """Condition 3: count the geometry calls inside each checkpoint region of the M-1 path. The region function is
    wrapped on the instance (C0: _c0_window, C1/C2: adapter.region_a) to mark 'inside window k'; calls outside a
    region are counted apart. Everything is restored and the restoration checked by identity."""
    from stage5.s519 import geometry_memo as gm

    state = {"window": None, "next": 0}
    per_window: list[dict[str, int]] = []
    outside = {name: 0 for name in gm.OP_NAMES}
    region_owner, region_name = (model, "_c0_window") if model.method == "none" else (model.adapter, "region_a")
    original_region = getattr(region_owner, region_name)
    sa = [m for m in model.modules() if isinstance(m, targets.sa_class) and hasattr(m, "sample_fn")]
    originals = {"ball_query": targets.group.ball_query, "three_nn": targets.upsampling.three_nn,
                 "sample_fn": [m.sample_fn for m in sa]}

    def region(*args, **kwargs):
        state["window"] = state["next"]
        state["next"] += 1
        per_window.append({name: 0 for name in gm.OP_NAMES})
        try:
            return original_region(*args, **kwargs)
        finally:
            state["window"] = None

    def counted(name, fn):
        def wrapper(*args):
            if state["window"] is None:
                outside[name] += 1
            else:
                per_window[state["window"]][name] += 1
            return fn(*args)
        return wrapper

    setattr(region_owner, region_name, region)
    for module, fn in zip(sa, originals["sample_fn"]):
        module.sample_fn = counted("fps", fn)
    targets.group.ball_query = counted("ball_query", originals["ball_query"])
    targets.upsampling.three_nn = counted("three_nn", originals["three_nn"])
    result = {"per_window": per_window, "outside": outside}
    try:
        yield result
    finally:
        delattr(region_owner, region_name)
        for module, fn in zip(sa, originals["sample_fn"]):
            module.sample_fn = fn
        targets.group.ball_query = originals["ball_query"]
        targets.upsampling.three_nn = originals["three_nn"]
        result["restored"] = (getattr(region_owner, region_name) == original_region
                              and region_name not in vars(region_owner)
                              and targets.group.ball_query is originals["ball_query"]
                              and targets.upsampling.three_nn is originals["three_nn"]
                              and all(m.sample_fn is f for m, f in zip(sa, originals["sample_fn"])))


def production_setting() -> dict[str, Any]:
    """Condition 1: back to the production setting (cudnn deterministic / benchmark False), read back."""
    import torch

    import s5_19_v2_g_path as gp

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    return gp.check_default_config()     # raises if anything else is in effect


@contextlib.contextmanager
def d1_setting():
    """Condition 1: D1 (cudnn deterministic True, benchmark False) for the G-R passes only; the production setting is
    put back and read back on every exit, also on exceptions."""
    import torch

    import s5_19_v2_g_path as gp

    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        d1 = gp.actual_config()
        if any(d1.get(k) != v for k, v in gp.D1_CONFIG.items()):
            raise RuntimeError("D1 not in effect")
        yield d1
    finally:
        production_setting()


def in_production_setting() -> bool:
    import s5_19_v2_g_path as gp

    config = gp.actual_config()
    return all(config.get(k) == v for k, v in gp.DEFAULT_CONFIG.items())


def clean_points(model, targets) -> dict[str, str]:
    from stage5.s519 import geometry_memo as gm

    return gm.entry_points_state(model, targets)


ORIGINAL = {"fps": "original", "ball_query": "original", "three_nn": "original"}
M1_MEMO = {"R": "m1", "Q": "memo"}      # g1 / G-P of the pre-update: R is the original path, Q the memo
MEMO_MEMO = {"R": "memo", "Q": "memo"}  # next F/G (report 349): unsaved vs resumed, both with the memo


def pass_on(model, snap, video, targets, *, memo: bool, verify: bool = False, mutate: Callable | None = None,
            value_check: bool = True) -> dict[str, Any]:
    """One video pass from a snapshot and the verification seed. memo False: R (the original entry points, checked);
    memo True: Q (installed for this pass only, finalized after the backward as the trainer does)."""
    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519 import geometry_memo as gm
    from stage5.s519.loss import video_loss

    if not memo:
        if gm.Installation._active is not None or clean_points(model, targets) != ORIGINAL:
            raise RuntimeError("R pass with replaced geometry entry points")
        gx.restore(model, snap)
        fx.seed_verification_rng()
        out = gx.video_pass(model, video, use_checkpoint=True)
        out["entry_points"] = clean_points(model, targets)
        return out
    gx.restore(model, snap)
    fx.seed_verification_rng()
    model.zero_grad(set_to_none=True)
    with gm.installed(model, targets):
        during = clean_points(model, targets)
        session = gm.GeometryMemoSession(verify=verify)
        if not value_check:
            session.add_value_check = lambda where, flag: None   # N-M2b only: check 5 off for this pass
        try:
            logits = model.forward_video(video, use_checkpoint=True, geometry_memo=session)
            loss = video_loss(logits, video)
            injected = mutate(session) if mutate is not None else None
            loss.s_v.backward()
            summary = session.finalize()
        except BaseException as error:
            session.release()
            session.reraise(error)
            raise
    out = {"logits": [t.detach().to("cpu") for t in logits], "s": loss.s_value, "z": loss.z_v,
           "grads": gx.named_grads(model), "memo": summary, "injected": injected,
           "entry_points_during": during, "entry_points_after": clean_points(model, targets)}
    del logits, loss
    return out


def timed_step(model, snap, video, targets, device, *, memo: bool) -> float:
    """Report 335 MB-V3-4: the seconds of the formal step only -- forward, video loss, backward and (memo) finalize, as
    the trainer runs them. The snapshot restore, the verification seed, the install / restore of the entry points (once
    per epoch in training) and every diagnostic copy to the CPU are outside the timed interval."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519 import geometry_memo as gm
    from stage5.s519.loss import video_loss

    gx.restore(model, snap)
    fx.seed_verification_rng()
    model.zero_grad(set_to_none=True)
    context = gm.installed(model, targets) if memo else contextlib.nullcontext()
    with context:
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        session = gm.GeometryMemoSession() if memo else None
        try:
            if session is None:
                logits = model.forward_video(video, use_checkpoint=True)
            else:
                logits = model.forward_video(video, use_checkpoint=True, geometry_memo=session)
            loss = video_loss(logits, video)
            loss.s_v.backward()
            if session is not None:
                session.finalize()
        except BaseException as error:
            if session is not None:
                session.release()
                session.reraise(error)
            raise
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
    del logits, loss
    model.zero_grad(set_to_none=True)
    return seconds


def u23_check(model, window, reset, device) -> dict[str, Any]:
    """The reference backward of the ops this condition calls (reused from V2: forward_maintained, capture_calls,
    op_check); only accepted ops may be installed for G-R."""
    import s5_19_v2_g_path as gp

    maintained = gp.forward_maintained(model, window, reset)
    reset()
    captured, calls = gp.capture_calls(model, window)
    rows: dict[str, list] = {}
    for kind in gp.OPS:
        rows[kind] = []
        for index, args in enumerate(captured[kind]):
            row: dict[str, Any] = {"call": index}
            rows[kind].append(row)
            gp.op_check(kind, args, gp.UPSTREAM_SEED + 100 * gp.OPS.index(kind) + index, device, row, {})
    verified = [k for k in gp.OPS if rows[k] and all(r.get("accepted") for r in rows[k])]
    rejected = [k for k in gp.OPS if rows[k] and k not in verified]
    return {"forward_maintained": maintained.get("met"), "calls_in_one_forward": calls, "verified_ops": verified,
            "not_accepted_ops": rejected, "met": bool(maintained.get("met")) and not rejected and bool(verified)}


def g_compare(r_pass: Callable[[], dict], q_pass: Callable[[], dict], names, groups, verified,
              modes: dict[str, str] = M1_MEMO) -> dict[str, Any]:
    """G-R (D1 + reference backward) then G-P (production) with the fixed order, as spec A2.2 / A2.3; H1 included."""
    import s5_19_v2_g_path as gp
    import s5_19_v2_reference_backward as rb
    import s5_19_verify_common as vc

    gr_out: dict[str, list] = {"R": [], "Q": []}
    records_r = []
    with d1_setting(), rb.install("reference", allowed=frozenset(verified)):
        for side in ORDER:
            out = r_pass() if side == "R" else q_pass()
            gr_out[side].append(out["grads"])
            records_r.append(pass_record(side, out))
    gr_cmp = vc.compare_exact(gr_out["R"][0], gr_out["Q"][0], names, groups)
    gp_result, gp_out, first = gp_compare(r_pass, q_pass, names, modes)
    h1 = [vc.rel_pair(gr_out[side][0], gp_out[side][0], names)["value"] for side in ("R", "Q")]
    return {"gr": {"status": gr_cmp["status"], "comparison": gr_cmp, "passes_ok": passes_ok(records_r, gp.D1_CONFIG, modes),
                   "config_restored": in_production_setting(),
                   "r_repeats_identical": not gp.not_identical([grads_hash(g) for g in gr_out["R"]]),
                   "q_repeats_identical": not gp.not_identical([grads_hash(g) for g in gr_out["Q"]])},
            "gp": gp_result,
            "h1_max": max(h1) if all(v is not None for v in h1) else None,
            "forward": vc.compare_forward(first["R"]["logits"], first["Q"]["logits"], first["R"]["s"], first["Q"]["s"])}


def gp_compare(r_pass: Callable[[], dict], q_pass: Callable[[], dict], names,
               modes: dict[str, str] = M1_MEMO) -> tuple[dict, dict, dict]:
    """G-P only (spec A2.3): the production setting (checked), fixed order, noise of both sides' first three,
    threshold, normal comparison, D_P2. Returns (result, the gradients by side, the first pass of each side)."""
    import s5_19_v2_g_path as gp
    import s5_19_v2_reference_backward as rb
    import s5_19_verify_common as vc

    gp_out: dict[str, list] = {"R": [], "Q": []}
    records_p = []
    first: dict[str, Any] = {}
    with rb.install("production"):
        gp.check_default_config()
        for side in ORDER:
            out = r_pass() if side == "R" else q_pass()
            gp_out[side].append(out["grads"])
            records_p.append(pass_record(side, out))
            first.setdefault(side, out)
    noise_r, noise_q = vc.noise_of(gp_out["R"][:3], names), vc.noise_of(gp_out["Q"][:3], names)
    noise_state = "defined" if noise_r["state"] == noise_q["state"] == "defined" else \
        ("error" if "error" in (noise_r["state"], noise_q["state"]) else "undefined")
    noise = max(noise_r["value"], noise_q["value"]) if noise_state == "defined" else None
    threshold = vc.dp_threshold(noise) if noise is not None else None
    normal = vc.rel_pair(gp_out["R"][0], gp_out["Q"][0], names)
    result = {"noise_state": noise_state, "noise": noise, "threshold": threshold, "normal": normal,
              "normal_defined": normal["value"] is not None,
              "d_p2": bool(normal["value"] is not None and threshold is not None
                           and vc.d_p2_met(normal["value"], threshold)),
              "passes_ok": passes_ok(records_p, gp.DEFAULT_CONFIG, modes)}
    return result, gp_out, first


class Bench:
    """One condition on the GPU: model, snapshot, synthetic video, expected names and groups."""

    def __init__(self, preset: str, device, video_sizes, video_seed: int) -> None:
        import s5_19_v1_fixtures as fx
        import s5_19_v2_fixtures as gx
        import s5_19_v2_g_path as gp
        from stage5.s519 import geometry_memo as gm

        self.fx, self.gx, self.gp, self.gm = fx, gx, gp, gm
        self.preset, self.device = preset, device
        self.model = gx.build_gpu(preset, device).train()
        gx.set_g_fixture(self.model)
        self.snap = gx.snapshot(self.model)
        self.video = gx.gpu_video(video_sizes, video_seed, device)
        self.names = [n for n, _ in self.model.named_parameters()]
        self.groups = {n: gp.group_of(n) for n in self.names}
        self.targets = gm.default_targets()

    def reset(self) -> None:
        self.gx.restore(self.model, self.snap)
        self.fx.seed_verification_rng()

    def m1_pass(self) -> dict[str, Any]:
        """R: the original entry points (checked), no session."""
        return pass_on(self.model, self.snap, self.video, self.targets, memo=False)

    def memo_pass(self, *, verify: bool = False, mutate: Callable | None = None,
                  value_check: bool = True) -> dict[str, Any]:
        """Q: installed for this pass only; finalized after the backward (as the trainer does)."""
        return pass_on(self.model, self.snap, self.video, self.targets, memo=True, verify=verify, mutate=mutate,
                       value_check=value_check)


def grads_hash(grads) -> dict[str, str | None]:
    import s5_19_v2_g_path as gp

    return gp.hash_grads(grads)


def pass_record(side: str, out: dict[str, Any]) -> dict[str, Any]:
    import s5_19_v2_g_path as gp

    # report 349: the kind of pass is read from the pass itself (next F/G compares two memo passes in the R/Q slots)
    mode = "memo" if "entry_points_during" in out else "m1"
    rec = {"side": side, "mode": mode, "config": gp.actual_config(), "grads_sha256": grads_hash(out["grads"])}
    if mode == "m1":
        rec["entry_points"] = out["entry_points"]
    else:
        rec.update(entry_points_during=out["entry_points_during"], entry_points_after=out["entry_points_after"],
                   memo={k: v for k, v in out["memo"].items() if k != "per_region"})
    return rec


def passes_ok(records: list[dict[str, Any]], want_config: dict[str, Any],
              modes: dict[str, str] = M1_MEMO) -> bool:
    for rec in records:
        if any(rec["config"].get(k) != v for k, v in want_config.items()):
            return False
        mode = rec.get("mode", "memo" if "entry_points_during" in rec else "m1")
        if mode != modes[rec["side"]]:
            return False                  # a pass of the other kind in this slot
        if mode == "m1" and rec["entry_points"] != ORIGINAL:
            return False
        if mode == "memo" and (rec["entry_points_after"] != ORIGINAL
                               or set(rec["entry_points_during"].values()) != {"memo_wrapper"}):
            return False
    return True


def shift_fps(session) -> dict[str, Any]:
    """N-M2a/b: shift the first recorded FPS output of window 0 by one position (indices stay valid). Evidence of the
    injection is recorded; an ineffective shift (equal tensor) is a not_evaluated negative."""
    import torch

    region = session.regions[0]
    for index, call in enumerate(region.calls):
        if call.name == "fps":
            before = call.output
            call.output = torch.roll(before, shifts=1, dims=1).contiguous()
            return {"window": 0, "call": index, "op": "fps", "changed": not torch.equal(before, call.output),
                    "range_ok": bool(call.output.min() >= 0)}
    return {"window": 0, "op": "fps", "changed": False, "reason": "no_fps_record"}


def swap_regions(session) -> dict[str, Any]:
    keys = [r.key for r in session.regions]
    if len(keys) < 2:
        return {"swapped": False}
    session.regions[1].key = keys[0]
    return {"swapped": True, "regions": len(keys)}


# ----------------------------------------------------------------------------------------------- g1
def run_g1(rec: Recorder, preset: str) -> None:
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    import s5_19_v2_g_path as gp
    import s5_19_v2_reference_backward as rb
    import s5_19_verify_common as vc
    from stage5.s519.errors import S519Error

    device = gx.require_cuda()
    production_setting()
    bench = Bench(preset, device, gx.S_VIDEO, gx.S_INPUT + VIDEO_SEED_OFFSET)
    names, groups = bench.names, bench.groups

    # count (condition 3) -- before any memo pass, the wrappers restored before anything is timed
    bench.reset()
    with counting(bench.model, bench.targets) as counted, torch.no_grad():
        bench.model.forward_video(bench.video, use_checkpoint=False)
    expected = counted["per_window"]
    rec.write({"kind": "stage", "stage": "count", "windows": len(bench.video), "per_window": expected,
               "outside_regions": counted["outside"], "wrappers_restored": counted["restored"]})

    # u23 (reused from V2)
    u23 = u23_check(bench.model, bench.video[0], bench.reset, device)
    verified = u23["verified_ops"]
    rec.write({"kind": "stage", "stage": "u23", **u23})
    if not u23["met"]:
        raise RuntimeError("u23 not met")

    # gr (D1 + reference backward; left on every path -- condition 1)
    gr_out: dict[str, list] = {"R": [], "Q": []}
    records = []
    with d1_setting(), rb.install("reference", allowed=frozenset(verified)):
        for side in ORDER:
            out = bench.m1_pass() if side == "R" else bench.memo_pass()
            gr_out[side].append(out["grads"])
            records.append(pass_record(side, out))
        neg = bench.memo_pass(mutate=shift_fps, value_check=False)           # N-M2b under G-R
        neg_gr = {"grads": neg["grads"], "injected": neg["injected"]}
    gr_cmp = vc.compare_exact(gr_out["R"][0], gr_out["Q"][0], names, groups)
    rec.write({"kind": "stage", "stage": "gr", "status": gr_cmp["status"], "comparison": gr_cmp,
               "passes": records, "passes_ok": passes_ok(records, gp.D1_CONFIG),
               "r_repeats_identical": not gp.not_identical([grads_hash(g) for g in gr_out["R"]]),
               "q_repeats_identical": not gp.not_identical([grads_hash(g) for g in gr_out["Q"]]),
               "config_restored": in_production_setting()})

    # gp (production setting, checked)
    gp_out: dict[str, list] = {"R": [], "Q": []}
    records = []
    with rb.install("production"):
        gp.check_default_config()
        for side in ORDER:
            out = bench.m1_pass() if side == "R" else bench.memo_pass()
            gp_out[side].append(out["grads"])
            records.append(pass_record(side, out))
        neg = bench.memo_pass(mutate=shift_fps, value_check=False)           # N-M2b under G-P
        neg_gp = {"grads": neg["grads"], "injected": neg["injected"]}
    noise_r, noise_q = vc.noise_of(gp_out["R"][:3], names), vc.noise_of(gp_out["Q"][:3], names)
    noise_state = "defined" if noise_r["state"] == noise_q["state"] == "defined" else \
        ("error" if "error" in (noise_r["state"], noise_q["state"]) else "undefined")
    noise = max(noise_r["value"], noise_q["value"]) if noise_state == "defined" else None
    threshold = vc.dp_threshold(noise) if noise is not None else None
    normal = vc.rel_pair(gp_out["R"][0], gp_out["Q"][0], names)
    normal_defined = normal["value"] is not None
    rec.write({"kind": "stage", "stage": "gp", "noise_R": noise_r, "noise_Q": noise_q, "noise_state": noise_state,
               "noise": noise, "threshold": threshold, "normal": normal, "normal_defined": normal_defined,
               "d_p2": bool(normal_defined and threshold is not None and vc.d_p2_met(normal["value"], threshold)),
               "passes": records, "passes_ok": passes_ok(records, gp.DEFAULT_CONFIG)})

    # h1
    h1_rows = {}
    for side in ("R", "Q"):
        whole = vc.rel_pair(gr_out[side][0], gp_out[side][0], names)["value"]
        per_group = {}
        for group in sorted(set(groups.values())):
            members = [n for n in names if groups[n] == group]
            per_group[group] = vc.rel_pair(gr_out[side][0], gp_out[side][0], members)["value"]
        h1_rows[side] = {"whole": whole, "groups": per_group}
    values = [v for side in h1_rows.values() for v in [side["whole"], *side["groups"].values()]]
    rec.write({"kind": "stage", "stage": "h1", "rows": h1_rows,
               "max": max(values) if values and all(v is not None for v in values) else None})

    # replay (full replay, verify on, early stop off; compared with M-1 in the same setting)
    from torch.utils.checkpoint import set_checkpoint_early_stop
    with set_checkpoint_early_stop(False):
        ref = bench.m1_pass()
        full = bench.memo_pass(verify=True)
    per_region = full["memo"]["per_region"]
    rec.write({"kind": "stage", "stage": "replay", "regions": len(per_region),
               "per_window_ops": [{name: r["ops"].get(name, 0) for name in bench.gm.OP_NAMES} for r in per_region],
               "all_replayed": all(r["replayed"] == [r["recorded"]] for r in per_region),
               "all_verified": full["memo"]["verified"] == full["memo"]["recorded"] > 0,
               "truncated": full["memo"]["truncated"], "not_recomputed": full["memo"]["not_recomputed"],
               "logits_equal": len(ref["logits"]) == len(full["logits"]) and all(
                   torch.equal(a, b) for a, b in zip(ref["logits"], full["logits"])),
               "loss_equal": ref["s"] == full["s"], "entry_points_restored": full["entry_points_after"] == ORIGINAL})

    # production (memo as in formal training) -- time and peak recorded only
    timing = {}
    for side in ("R", "Q"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        seconds = timed_step(bench.model, bench.snap, bench.video, bench.targets, device, memo=side == "Q")
        timing[side] = {"step_seconds": seconds, "timed": "forward, loss, backward, finalize (MB-V3-4)",
                        "peak_reserved": torch.cuda.max_memory_reserved(device),
                        "peak_allocated": torch.cuda.max_memory_allocated(device)}
    out = bench.memo_pass()
    grads = out["grads"]
    rec.write({"kind": "stage", "stage": "production", "timing": timing,
               "grads_complete": list(grads) == names and all(
                   g is not None and bool(torch.isfinite(g).all()) for g in grads.values()),
               "memo": {k: v for k, v in out["memo"].items() if k != "per_region"},
               "entry_points_restored": out["entry_points_after"] == ORIGINAL})

    # negatives
    def expect_stop(mutate) -> dict[str, Any]:
        injected: dict[str, Any] = {}

        def wrapped(session):
            injected.update(mutate(session))
            return injected
        try:
            bench.memo_pass(mutate=wrapped)
        except S519Error as error:
            if error.code == "geometry_memo_invalid":
                return {"stopped": True, "reason": error.details.get("reason"), "injected": injected}
            return {"stopped": False, "error": f"S519Error:{error.code}", "injected": injected}
        return {"stopped": False, "injected": injected}

    m1 = expect_stop(swap_regions)
    rec.write({"kind": "stage", "stage": "N-M1", **m1, **vc.classify_detection(
        error=m1.get("error"), prerequisites={"swapped": m1["injected"].get("swapped")}, evidence=m1["stopped"])})
    m2a = expect_stop(shift_fps)
    rec.write({"kind": "stage", "stage": "N-M2a", **m2a, **vc.classify_detection(
        error=m2a.get("error"), prerequisites={"changed": m2a["injected"].get("changed"),
                                               "range_ok": m2a["injected"].get("range_ok")}, evidence=m2a["stopped"])})
    gr_neg = vc.compare_exact(gr_out["R"][0], neg_gr["grads"], names, groups)
    gp_neg = vc.rel_pair(gp_out["R"][0], neg_gp["grads"], names)
    prerequisites = {"changed_gr": neg_gr["injected"].get("changed"), "changed_gp": neg_gp["injected"].get("changed"),
                     "gr_normal_pass": gr_cmp["status"] == "pass", "noise_defined": noise_state == "defined",
                     "d_p2": bool(normal_defined and threshold is not None
                                  and vc.d_p2_met(normal["value"], threshold))}
    evidence = gr_neg["status"] == "fail" and vc.d_p1_met(gp_neg["value"], threshold)
    rec.write({"kind": "stage", "stage": "N-M2b", "gr": {"status": gr_neg["status"], "numeric": gr_neg["numeric"]},
               "gp_value": gp_neg["value"], "threshold": threshold, "injected": neg_gr["injected"],
               **vc.classify_detection(error=None, prerequisites=prerequisites, evidence=evidence)})


# ----------------------------------------------------------------------------------------------- g2
class _StopAtStep(Exception):
    pass


def memo_cli_run(root: Path):
    """The V2 GPU CLI run (real backbone, synthetic inputs) with --recompute chosen per instance."""
    import s5_19_v2_fixtures as gx

    class MemoRun(gx.GpuRun):
        recompute = "m1_geometry_memo"

        def argv(self, *args, **kwargs):
            argv = super().argv(*args, **kwargs)
            argv[argv.index("--recompute") + 1] = self.recompute
            return argv
    return MemoRun(root)


def run_g2(rec: Recorder, preset: str, work: Path) -> None:
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    import s5_19_v2_g_path as gp
    import s5_19_verify_common as vc
    import train_stage5_s5_19 as cli
    from stage5.s519 import geometry_memo as gm
    from stage5.s519.errors import S519Error
    from stage5.s519.init import state_sha256
    from stage5.s519.run_state import resume_run
    from stage5.s519.trainer import train_epoch
    from stage5.s519.video_data import VideoEpochSampler, VideoIndex

    device = gx.require_cuda()
    production_setting()
    from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable
    _ensure_openpoints_importable()   # report 345: no model is built before default_targets() here (unlike g1/capacity)
    targets = gm.default_targets()
    srun = memo_cli_run(work / "inputs")
    out = work / "out"
    want = gm.contract_recompute("m1_geometry_memo")

    # cli_new: epoch 1 with the memo, the state captured when the checkpoint payload is built (as V-SR-2)
    captured: dict[str, Any] = {}
    original_payload, original_record = cli.checkpoint_payload, cli.s519_epoch_record

    def capture_record(**kwargs):
        captured["raw_rng"] = gp._raw_rng()
        record = original_record(**kwargs)
        sampler, epoch = kwargs["sampler"], kwargs["epoch"]
        captured.update(sampler_state=sampler.state_dict(next_epoch=epoch + 1), epoch_record=sampler.epoch_record(epoch),
                        next_order=sampler.order(epoch + 1))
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
        code = srun.main(preset, SR2_SEED, "new", 1, out)
    run = fx.run_dir(out, preset, SR2_SEED)
    checkpoint = fx.load_checkpoint(run.epoch_dir(1) / "checkpoint.pt") if code == 0 else {}
    s519 = checkpoint.get("s519", {})
    rec.write({"kind": "stage", "stage": "cli_new", "exit": code,
               "recompute_recorded": s519.get("training_contract", {}).get("recompute") == want
               and s519.get("requested", {}).get("recompute") == "m1_geometry_memo",
               "entry_points_restored": clean_points(gx.build_gpu(preset, device), targets) == ORIGINAL
               and gm.Installation._active is None})
    if code != 0:
        raise RuntimeError("cli_new failed")
    keep = work / "epoch1_copy"
    fx.copy_run(run.root, keep / run.root.name)
    refused_root = work / "epoch1_refused"
    fx.copy_run(run.root, refused_root / run.root.name)

    # cli_resume: epoch 2 with the memo
    code = srun.main(preset, SR2_SEED, "resume", 2, out)
    metrics = json.loads((run.epoch_dir(2) / "metrics.json").read_text(encoding="utf-8")) if code == 0 else {}
    ck2 = fx.load_checkpoint(run.epoch_dir(2) / "checkpoint.pt") if code == 0 else {}
    rec.write({"kind": "stage", "stage": "cli_resume", "exit": code,
               "updates": (metrics.get("train") or {}).get("updates"),
               "recompute_recorded": ck2.get("s519", {}).get("training_contract", {}).get("recompute") == want})

    # cli_mode_refused: the epoch-1 copy resumed with m1 must stop before anything is written
    srun.recompute = "m1"
    before = tree_hashes(refused_root)
    try:
        srun.main(preset, SR2_SEED, "resume", 2, refused_root)
        refused, code_seen = False, None
    except S519Error as error:
        refused, code_seen = error.code in ("run_identity_mismatch", "resume_contract_mismatch"), error.code
    after = tree_hashes(refused_root)
    srun.recompute = "m1_geometry_memo"
    rec.write({"kind": "stage", "stage": "cli_mode_refused", "refused": refused, "code": code_seen,
               "files_unchanged": before == after})

    # restore (S4-6): resume_run on the epoch-1 copy, every restored part against the captured state
    krun = fx.run_dir(keep, preset, SR2_SEED)
    kcheck = fx.load_checkpoint(krun.epoch_dir(1) / "checkpoint.pt")
    info = json.loads(krun.run_json.read_text(encoding="utf-8"))
    resumed = resume_run(run=krun, identity=srun.identity(preset, SR2_SEED, keep),
                         requested_active_sha256=info["active_sha256"],
                         requested_contract=kcheck["s519"]["training_contract"], requested_settings=info["settings"],
                         make_optimizer=fx.make_optimizer, num_videos=2,
                         index_fingerprint=srun.inputs()["base_index_fingerprint"], device=device)
    after_resume = gp._raw_rng()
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
        "contract_recompute": kcheck["s519"]["training_contract"].get("recompute") == want,
        **{f"rng_saved_equals_live_{k}": v for k, v in gp._saved_matches_raw(captured["saved_rng"], captured["raw_rng"]).items()},
        **{f"rng_resumed_equals_live_{k}": v for k, v in gp._same_raw_rng(after_resume, captured["raw_rng"]).items()}}
    rec.write({"kind": "stage", "stage": "restore", "state_checks": state_checks})

    # next_fg: the next forward / backward of the memo run, unsaved (captured state) vs resumed, G-R / G-P / F
    unsaved = gx.build_gpu(preset, device)
    unsaved.load_state_dict({k: v.to(device) for k, v in captured["model"].items()}, strict=True)
    unsaved.train()
    resumed.model.train()
    batch = gx.gpu_video(gp.SR2_BATCH[0], gx.S_INPUT + gp.SR2_BATCH[1], device)
    usnap = gx.snapshot(unsaved)
    rstate = {k: v.detach().to("cpu").clone() for k, v in resumed.model.state_dict().items()}
    rsnap = {"state": rstate, "sha256": state_sha256(rstate)}
    names = [n for n, _ in unsaved.named_parameters()]
    groups = {n: gp.group_of(n) for n in names}

    def ureset():
        gx.restore(unsaved, usnap)
        fx.seed_verification_rng()
    u23 = u23_check(unsaved, batch[0], ureset, device)
    fg = g_compare(lambda: pass_on(unsaved, usnap, batch, targets, memo=True),
                   lambda: pass_on(resumed.model, rsnap, batch, targets, memo=True), names, groups,
                   u23["verified_ops"], MEMO_MEMO) if u23["met"] else {}
    rec.write({"kind": "stage", "stage": "next_fg", "u23_met": u23["met"], "verified_ops": u23["verified_ops"], **fg})

    # pre_update: train_epoch's first group, m1 (R) vs memo (Q), gradients captured at the step and stopped there
    data = fx.dataset(srun.train)
    index = VideoIndex(data)
    fingerprint = srun.inputs()["base_index_fingerprint"]
    model = gx.build_gpu(preset, device).train()
    msnap = gx.snapshot(model)

    def first_group(memo: bool, *, step: bool) -> dict[str, Any]:
        gx.restore(model, msnap)
        fx.seed_verification_rng()
        optimizer = fx.make_optimizer(model)
        sampler = VideoEpochSampler(run_seed=SR2_SEED, num_videos=len(index), index_fingerprint=fingerprint)
        got: dict[str, Any] = {}
        real_step = optimizer.step

        def at_step(*args, **kwargs):
            got["grads"] = gx.named_grads(model)
            if step:
                real_step(*args, **kwargs)
                got["params"] = {n: p.detach().to("cpu").clone() for n, p in model.named_parameters()}
                got["state_entries"] = len(optimizer.state)
            raise _StopAtStep()
        optimizer.step = at_step
        try:
            train_epoch(model=model, optimizer=optimizer, dataset=data, index=index, sampler=sampler, epoch=1,
                        device=device, geometry_memo=memo)
        except _StopAtStep:
            pass
        got["entry_points_after"] = clean_points(model, targets)
        return got

    runs = {"R": [], "Q": []}
    restored_all = True
    for side in ORDER:
        got = first_group(side == "Q", step=False)
        runs[side].append(got["grads"])
        restored_all = restored_all and got["entry_points_after"] == ORIGINAL and gm.Installation._active is None
    noise_r, noise_q = vc.noise_of(runs["R"][:3], names), vc.noise_of(runs["Q"][:3], names)
    noise_state = "defined" if noise_r["state"] == noise_q["state"] == "defined" else "undefined"
    noise = max(noise_r["value"], noise_q["value"]) if noise_state == "defined" else None
    threshold = vc.dp_threshold(noise) if noise is not None else None
    normal = vc.rel_pair(runs["R"][0], runs["Q"][0], names)
    rec.write({"kind": "stage", "stage": "pre_update", "passes": len(runs["R"]) + len(runs["Q"]),
               "noise_R": noise_r, "noise_Q": noise_q, "noise_state": noise_state, "threshold": threshold,
               "normal": normal, "d_p2": bool(normal["value"] is not None and threshold is not None
                                              and vc.d_p2_met(normal["value"], threshold)),
               "entry_points_restored": restored_all})

    # post_update: one real step each side; the parameter difference is recorded only (never a criterion)
    r_after, q_after = first_group(False, step=True), first_group(True, step=True)
    diff = vc.rel_pair(r_after["params"], q_after["params"], names)
    rec.write({"kind": "stage", "stage": "post_update", "recorded": True, "params_rel_l2": diff,
               "optimizer_state_entries": [r_after.get("state_entries"), q_after.get("state_entries")],
               "note": "record only; the G-P threshold of the gradients is not applied to parameters"})


# ----------------------------------------------------------------------------------------------- capacity
def run_capacity(rec: Recorder, preset: str) -> None:
    """Report 326 MB-G1: whole K = 2 update groups as in formal training -- both videos forward/backward with the memo
    (finalized after each backward), then the Z_G division, the clip and the AdamW step of the fixed contract, then
    zero_grad. Group 1 creates the optimizer state at its step; group 2 runs with that state held. The peak of each
    group is taken from a reset at its start (the measured interval: from the start of a group's first forward to the
    end of its step); the judged margin is the smallest of the groups' margins (MB-G4), each with that group's own
    non-allocator use. Before the step: every expected gradient present and finite, Z_G > 0, finite clipped norm."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519 import geometry_memo as gm
    from stage5.s519.loss import video_loss
    from stage5.s519.trainer import GRAD_CLIP_NORM

    device = gx.require_cuda()
    production_setting()
    model = gx.build_gpu(preset, device).train()
    videos = [gx.gpu_video(gx.L_VIDEO, seed, device) for seed in gx.L_SEEDS]
    fx.seed_verification_rng()
    record = update_groups(model, [videos] * CAPACITY_GROUPS, device)
    rec.write({"kind": "stage", "stage": "capacity", "video_sizes": list(gx.L_VIDEO), "videos": len(videos), **record})


def update_groups(model, group_videos: list[list], device, *, resident: bool = True) -> dict[str, Any]:
    """Whole update groups with the memo as in formal training (shared by capacity and VB-G3 r3): each group's videos
    forward/backward (finalized after each), the pre-step checks, the Z_G division, the clip, the AdamW step of the fixed
    contract; each group's peak from a reset at its start; the smallest margin of the groups decides (MB-G1, MB-G4)."""
    import torch

    import s5_19_v1_fixtures as fx
    import s5_19_v2_fixtures as gx
    from stage5.s519 import geometry_memo as gm
    from stage5.s519.loss import video_loss
    from stage5.s519.trainer import GRAD_CLIP_NORM

    optimizer = fx.make_optimizer(model)                  # the AdamW of the fixed training contract
    targets = gm.default_targets()
    names = [n for n, _ in model.named_parameters()]
    groups = []
    finalized = 0
    state_created = False
    with gm.installed(model, targets):
        for group, videos in enumerate(group_videos):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            had_state = bool(optimizer.state)
            sum_z = 0.0
            for item in videos:
                video = item() if callable(item) else item     # a loader moves one video to the GPU (as the trainer)
                session = gm.GeometryMemoSession()
                try:
                    loss = video_loss(model.forward_video(video, use_checkpoint=True, geometry_memo=session), video)
                    loss.s_v.backward()
                    session.finalize()
                    finalized += 1
                except BaseException as error:
                    session.release()
                    session.reraise(error)
                    raise
                sum_z += loss.z_v
                del loss
                if callable(item):
                    del video                                    # freed before the next video, as the trainer
            check_before_step({n: p.grad for n, p in model.named_parameters()}, names, sum_z)   # MB-G4
            for parameter in model.parameters():
                parameter.grad.div_(sum_z)
            norm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()), GRAD_CLIP_NORM))
            check_before_step({n: p.grad for n, p in model.named_parameters()}, names, sum_z, norm)
            optimizer.step()
            torch.cuda.synchronize(device)
            boundary = gx.memory_boundary(device)
            groups.append({"group": group, "optimizer_state_before": had_state, "sum_z_positive": sum_z > 0,
                           "grads_complete_before_step": True,
                           "grad_norm_finite": math.isfinite(norm),
                           "peak_reserved": torch.cuda.max_memory_reserved(device),
                           "peak_allocated": torch.cuda.max_memory_allocated(device), **boundary})
            state_created = state_created or (not had_state and bool(optimizer.state))
    optimizer.zero_grad(set_to_none=True)
    margins = group_margins(groups)
    worst = next(g for g in groups if g["group"] == margins["min_group"])
    margin = worst["total"] - worst["peak_reserved"] - worst["non_allocator"]
    complete = all(g["sum_z_positive"] and g["grad_norm_finite"] for g in groups) and all(
        bool(torch.isfinite(p).all()) for p in model.parameters())
    return {"groups": groups, "groups_completed": len(groups), "updates": len(groups),
            "inputs": "all videos resident on the GPU (conservative)" if resident else
            "one video on the GPU at a time (as the trainer)",
            "optimizer_state_created": state_created and not groups[0]["optimizer_state_before"]
            and groups[-1]["optimizer_state_before"],
            "group_margins": margins["rows"], "judged_group": worst["group"],
            "peak_reserved": worst["peak_reserved"], "total": worst["total"],
            "non_allocator": worst["non_allocator"], "margin_effective": margin,
            "margin_effective_fraction": margin / worst["total"], "memo_finalized": finalized,
            "grads_complete": complete}


# ----------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("g1", "g2", "capacity"))
    ap.add_argument("--work", help="g2: a new directory for the synthetic CLI runs")
    ap.add_argument("--preset", choices=PRESETS)
    ap.add_argument("--out")
    ap.add_argument("--aggregate", nargs="*", help="preset=path of every g1 record (no GPU)")
    ap.add_argument("--capacity", nargs="*", default=[], help="preset=path of the capacity records (no GPU)")
    ap.add_argument("--g2", nargs="*", default=[], help="preset=path of the g2 records (no GPU)")
    args = ap.parse_args(argv)
    if args.aggregate is not None:
        try:
            files = dict(item.split("=", 1) for item in args.aggregate)
            caps = dict(item.split("=", 1) for item in args.capacity)
            seconds = dict(item.split("=", 1) for item in args.g2)
        except ValueError:
            print("usage: preset=path", file=sys.stderr)
            return EXIT["usage"]
        if len(files) != len(args.aggregate) or len(caps) != len(args.capacity) or len(seconds) != len(args.g2):
            print("usage: a preset given twice", file=sys.stderr)
            return EXIT["usage"]
        result = aggregate({k: Path(v) for k, v in files.items()}, {k: Path(v) for k, v in caps.items()},
                           sources_sha256(), {k: Path(v) for k, v in seconds.items()})
        print(json.dumps(result, sort_keys=True))
        return {"pass": EXIT["pass"], "needs_review": EXIT["not_pass"], "not_pass": EXIT["not_pass"]}[result["status"]]
    if not (args.part and args.preset and args.out) or (args.part == "g2") != bool(args.work):
        print("--part, --preset and --out are required (and --work for g2 only)", file=sys.stderr)
        return EXIT["usage"]
    if args.part == "g2" and Path(args.work).exists():
        print("the --work directory must be new", file=sys.stderr)
        return EXIT["usage"]
    try:
        rec = Recorder(Path(args.out))
    except OSError as error:
        print(f"cannot create the output (it must be new): {type(error).__name__}", file=sys.stderr)
        return EXIT["usage"]
    status = "error"
    try:
        sources = sources_sha256()
        rec.write({"kind": "header", "schema": SCHEMA, "part": args.part, "preset": args.preset,
                   "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources_sha256": sources,
                   "video": {"g1": "S_VIDEO + offset 31", "g2": "V-SR-2 synthetic CLI run and SR2_BATCH",
                             "capacity": "L_VIDEO x 2 (L_SEEDS)"}[args.part]})
        if None in sources.values():
            raise RuntimeError("a source hash is unavailable")
        if args.part == "g2":
            run_g2(rec, args.preset, Path(args.work))
        else:
            (run_g1 if args.part == "g1" else run_capacity)(rec, args.preset)
        status = "completed"
    except BaseException as error:  # noqa: BLE001 - recorded; the exit code says error
        rec.write({"kind": "failure", "type": type(error).__name__, "message": str(error)[:400].replace(str(STAGE5), "<stage5>"),
                   "trace_tail": traceback.format_exc().splitlines()[-1][:300].replace(str(STAGE5), "<stage5>")})
    rec.write({"kind": "end", "status": status})
    rec.close()
    if status != "completed":
        return EXIT["error"]
    rows = [json.loads(x) for x in Path(args.out).read_text(encoding="utf-8").splitlines()]
    verdict = {"g1": judge_preset, "g2": judge_g2, "capacity": judge_capacity}[args.part](rows, args.preset, None)
    print(json.dumps({"part": args.part, "preset": args.preset, **verdict}))
    return {"pass": EXIT["pass"], "needs_review": EXIT["not_pass"], "not_pass": EXIT["not_pass"]}[verdict["status"]]


if __name__ == "__main__":
    sys.exit(main())
