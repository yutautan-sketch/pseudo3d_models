"""S5-19 geometry memo, VB-G3: the limited real-data check (memo plan v7 3.2; reports 329.1, 330.4, 330.6).

Scope (approved by the user, report 330.6): the SAME three validation videos that V3's E2 froze (the record is read
from V3's private directory and must have the frozen SHA-256), the keys the existing loader reads, and the GT
(label, valid_mask) used for loss and backward, the logits / loss equality, gradient completeness and G-P only. Shared:
per-condition numerical verification records only (equality flags, counts, relative differences, noise, threshold,
time, peak, hashes). Never shared: loss values, gradients, any per-video value. No AP or other performance metric is
computed. No other video, no new key, no internal_test.

Per preset, in a child process (real data only in the child; s5_19_real_common supervises, as V3):
  u23  the reference backward ops of this condition (reused from VB-G1) on the m_median video's first window
  r1   every one of the three videos: full replay (verify, early stop off) against M-1 in the same setting: regions =
       windows, the per-region op counts = the M-1 counts, replayed = recorded = verified, nothing truncated, logits and
       loss bitwise equal -- shared as flags and totals over the three videos
  r2   every one of the three videos: the memo as in formal training: every expected gradient present and finite
  r3   capacity: two whole update groups (m_max + m_median), step included; the smallest group margin >= 10 %
  r4   time on m_median: M-1 and memo, rep 0..3; the medians of rep 1..3 and their ratio (recorded, no criterion; the
       9-condition median >= 0.9 is flagged for the management, never an automatic failure)
  r5   G-P (M-1 vs memo) on the m_median video only (report 330.4: a representative video; not a claim for all three)

The parent writes only enumerated values to .tmp/s5_19_speed/vbg3/<run>/; everything else stays in the private run
directory. Exit 0 = every condition passed; 4 = collected but not all passed; 2 = could not run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(HERE.parent / "dummy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_real_common as rc  # noqa: E402

SCHEMA = "s5_19_memo_vbg3_v1"
PRESETS = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")
ROLES = ("m_min", "m_median", "m_max")
V3_RUN_ID = "20261109T173211Z"
FROZEN_SELECTION_SHA256 = "a3679ce2e4c106d6bdea487ca7e3da37363bd9f9495c319e01e4608c4f5f8c98"   # V3 selection.json
EXPECTED_M = {"m_min": 2, "m_median": 3, "m_max": 15}                                          # V3 selection.json
V3_SHARED_SELECTION = STAGE5.parent / ".tmp" / "s5_19_verify" / "v3_runs" / V3_RUN_ID / "selection.json"
PRIVATE_ROOT = Path("/mnt/data/3d_projects/stage5_private_work/s5_19_memo_vbg3")
SHARED_ROOT = STAGE5.parent / ".tmp" / "s5_19_speed" / "vbg3"
KB, MB = 1024, 1024 * 1024
PRESET_LIMITS = rc.Limits(1100.0, 1 * MB)
TOTAL_SECONDS = 10500.0        # default only; the launcher passes the deadline it computed (MB-V3-3)
SHARED_LIMIT = 200 * KB
CAPACITY_MARGIN = 0.10
RATIO_REVIEW = 0.9
OPS = ("grouping", "gather_group", "gather_subsample", "three_interpolate")


# ----------------------------------------------------------------------------------------------- shared schema
NUM = rc.number(-1e9, 1e9)
FRACTION = rc.number(-1.0, 1.0)
COUNT = rc.integer(0, 10 ** 9)
BYTES = rc.integer(0, 10 ** 13)    # device memory in bytes (a 32 GiB GPU is 3.4e10)
RESULT_SCHEMA = rc.fields({
    "schema": rc.member(SCHEMA), "kind": rc.member("preset"), "preset": rc.member(*PRESETS),
    "status": rc.member("pass", "not_pass", "stopped"), "problems": rc.list_of(rc.pattern(r"[a-z0-9_:]{1,60}"), max_items=40),
    "failure_code": rc.FAILURE_CODE, "seconds": rc.number(0.0, 1e6),
    "u23_met": rc.maybe(rc.boolean), "verified_ops": rc.maybe(rc.list_of(rc.member(*OPS), max_items=4)),
    "r1": rc.maybe(rc.fields({"all_ok": rc.boolean, "regions_equal_windows": rc.boolean, "counts_equal": rc.boolean,
                              "replayed_all": rc.boolean, "verified_all": rc.boolean, "truncated": COUNT,
                              "logits_equal": rc.boolean, "loss_equal": rc.boolean, "records_total": COUNT})),
    "r2": rc.maybe(rc.fields({"grads_complete": rc.boolean, "videos": COUNT})),
    "r3": rc.maybe(rc.fields({"min_margin_fraction": FRACTION, "groups_completed": COUNT, "updates": COUNT,
                              "state_created": rc.boolean, "grads_complete": rc.boolean, "peak_reserved": BYTES,
                              "inputs": rc.member("one_video_at_a_time")})),
    "r4": rc.maybe(rc.fields({"m1_median_s": NUM, "memo_median_s": NUM, "ratio": NUM,
                              "timed": rc.member("forward_loss_backward_finalize")})),
    "fixture": rc.maybe(rc.fields({"g_fixture_applied": rc.boolean, "state_sha256": rc.sha256_value,
                                   "init_artifact_sha256": rc.sha256_value,
                                   "applies_to": rc.member("u23_r1_r2_r3_r4_r5")})),
    "r5": rc.maybe(rc.fields({"noise_state": rc.member("defined", "undefined", "error"), "noise": rc.maybe(NUM),
                              "threshold": rc.maybe(NUM), "normal": rc.maybe(NUM), "d_p2": rc.boolean,
                              "passes_ok": rc.boolean})),
})
GATE_SCHEMA = rc.fields({"schema": rc.member(SCHEMA), "kind": rc.member("gate"), "status": rc.member("pass", "fail"),
                         "checks": rc.mapping_of(("pins", "selection_frozen", "vbg12_aggregate_sha256",
                                                  "vbg12_recomputed_pass", "vbg12_saved_pass", "sources"), rc.boolean),
                         "vbg12_aggregate_sha256": rc.maybe(rc.sha256_value)})
SUMMARY_SCHEMA = rc.fields({
    "schema": rc.member(SCHEMA), "kind": rc.member("summary"), "run_id": rc.UTC_RUN_ID,
    "status": rc.member("pass", "not_pass", "not_run", "stopped"), "presets_passed": COUNT, "presets_expected": COUNT,
    "ratio_median": rc.maybe(NUM), "ratio_review": rc.boolean, "seconds": rc.number(0.0, 1e6),
    "sources_sha256": rc.mapping_of(("verifier", "vbg12_verifier", "geometry_memo", "model", "trainer", "real_common",
                                     "v3"), rc.sha256_value)})


# ----------------------------------------------------------------------------------------------- pure judgement
def judge(result: Mapping[str, Any]) -> list[str]:
    """Problems of one condition's result (empty = pass). r4 is a record; its ratio never fails a condition."""
    problems: list[str] = []
    if result.get("failure_code") is not None:
        return [f"stopped:{result['failure_code']}"]
    if result.get("u23_met") is not True:
        problems.append("u23")
    r1 = result.get("r1") or {}
    if r1.get("all_ok") is not True or r1.get("truncated") != 0 or not r1.get("records_total"):
        problems.append("r1")
    r2 = result.get("r2") or {}
    if r2.get("grads_complete") is not True or r2.get("videos") != len(ROLES):
        problems.append("r2")
    r3 = result.get("r3") or {}
    if not (type(r3.get("min_margin_fraction")) in (int, float) and r3["min_margin_fraction"] >= CAPACITY_MARGIN) \
            or r3.get("groups_completed") != 2 or r3.get("updates") != 2 or r3.get("state_created") is not True \
            or r3.get("grads_complete") is not True:
        problems.append("r3")
    r4 = result.get("r4") or {}
    if not all(type(r4.get(k)) in (int, float) and math.isfinite(r4[k]) and r4[k] > 0
               for k in ("m1_median_s", "memo_median_s", "ratio")):
        problems.append("r4_not_recorded")
    r5 = result.get("r5") or {}
    if r5.get("noise_state") != "defined" or r5.get("d_p2") is not True or r5.get("passes_ok") is not True:
        problems.append("r5")
    return problems


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every preset exactly once and passed; the ratio median over the nine conditions is flagged at >= 0.9."""
    names = [r.get("preset") for r in results]
    passed = sum(1 for r in results if r.get("status") == "pass")
    complete = sorted(names) == sorted(PRESETS) and len(set(names)) == len(names)
    ratios = [r["r4"]["ratio"] for r in results if isinstance(r.get("r4"), dict) and type(r["r4"].get("ratio")) in (int, float)]
    median = statistics.median(ratios) if complete and len(ratios) == len(PRESETS) else None
    return {"status": "pass" if complete and passed == len(PRESETS) else ("not_run" if not results else "not_pass"),
            "presets_passed": passed, "presets_expected": len(PRESETS), "ratio_median": median,
            "ratio_review": median is not None and median >= RATIO_REVIEW}


def remaining_ok(spent: float, limit: rc.Limits, total: float = TOTAL_SECONDS) -> bool:
    """A child starts only if its whole budget and the stop grace still fit in the total."""
    return spent + limit.walltime_seconds + limit.term_grace_seconds <= total


def vbg12_gate(aggregate_path: Path, expected_sha256: str, *, sources_fn=None, aggregate_fn=None) -> dict[str, bool]:
    """Report 335 MB-V3-1: the VB-G1/G2 pass is the approved run's aggregate (its SHA-256 given by the approval), and
    it is recomputed here from that run's own g1 / g2 / capacity records of the nine presets against the CURRENT
    sources; a saved "pass" alone, another run, an old source or a missing case does not pass."""
    import check_dummy_s5_19_memo_gpu as vbg

    sources_fn = sources_fn or vbg.sources_sha256
    aggregate_fn = aggregate_fn or vbg.aggregate
    path = Path(aggregate_path)
    try:
        data = path.read_bytes()
        saved = json.loads(data.decode("utf-8"))
    except (OSError, ValueError):
        return {"vbg12_aggregate_sha256": False, "vbg12_recomputed_pass": False, "vbg12_saved_pass": False}
    run = path.parent
    files = {p: run / f"g1_{p}.jsonl" for p in PRESETS}
    caps = {p: run / f"capacity_{p}.jsonl" for p in PRESETS}
    seconds = {p: run / f"g2_{p}.jsonl" for p in PRESETS}
    recomputed = aggregate_fn(files, caps, sources_fn(), seconds)
    return {"vbg12_aggregate_sha256": hashlib.sha256(data).hexdigest() == expected_sha256,
            "vbg12_recomputed_pass": isinstance(recomputed, dict) and recomputed.get("status") == "pass",
            "vbg12_saved_pass": isinstance(saved, dict) and saved.get("status") == "pass"}


# ---- MB-V3-2: the running child is reaped when the parent stops --------------------------------------------------
CURRENT: dict[str, Any] = {"process": None}


class _TrackedPopen(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        CURRENT["process"] = self


class ParentStopped(Exception):
    pass


def run_child_tracked(*args, **kwargs) -> rc.ChildResult:
    """rc.run_child with the child's Popen remembered, so that a stop of the parent can reach the child's own group
    (rc.run_child starts it in a new session). The shared function itself is not changed."""
    original = rc.subprocess.Popen
    rc.subprocess.Popen = _TrackedPopen
    try:
        result = rc.run_child(*args, **kwargs)
    finally:
        rc.subprocess.Popen = original     # CURRENT is kept on an exception, so that the stop can still reap it
    CURRENT["process"] = None
    return result


def reap_current(grace: float = rc.TERM_GRACE_SECONDS) -> bool:
    """TERM to the running child's process group, the grace, KILL; True if a child was reaped."""
    process = CURRENT.get("process")
    if process is None or process.poll() is not None:
        return False
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            process.wait(timeout=grace if sig == signal.SIGTERM else None)
            if sig == signal.SIGTERM:
                try:
                    os.killpg(process.pid, signal.SIGKILL)          # anything left in its group
                except (ProcessLookupError, PermissionError):
                    pass
            break
        except subprocess.TimeoutExpired:
            continue
    return True


def install_stop_handlers() -> None:
    def stop(signum, _frame):
        raise ParentStopped(signum)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)


def frozen_selection_ok(path: Path = V3_SHARED_SELECTION) -> bool:
    """V3's SHARED selection record names the frozen hash and the expected M of the three roles."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (record.get("status") == "pass" and record.get("selection_record_sha256") == FROZEN_SELECTION_SHA256
            and all(record.get(role) == m for role, m in EXPECTED_M.items()))


# ----------------------------------------------------------------------------------------------- the child
def stage_preset(preset: str, private_dir: Path) -> dict[str, Any]:
    import torch
    from torch.utils.checkpoint import set_checkpoint_early_stop

    import check_dummy_s5_19_memo_gpu as M
    import check_stage5_s5_19_v3 as v3
    import s5_19_v2_fixtures as gx
    from stage5.s519 import geometry_memo as gm
    from stage5.s519.model import build_initial_model
    from stage5.s519.state import load_initial_artifact
    from stage5.s519.trainer import move_window_batch
    from stage5.s519.video_data import VideoIndex, load_video, make_s519_dataset

    if not torch.cuda.is_available():
        raise rc.RealCheckError("cuda_unavailable")
    device = torch.device("cuda")
    M.production_setting()
    cfg = v3.Config()
    record_path = Path(v3.PRIVATE_ROOT) / V3_RUN_ID / "e2" / v3.SELECTION_NAME
    selected = v3.load_selection(cfg, record_path, FROZEN_SELECTION_SHA256)   # contract, seal, role and the frozen bytes
    try:
        data = make_s519_dataset([str(selected[role]) for role in ROLES])
        index = VideoIndex(data)
        cpu = {role: [w.batch for w in load_video(data, index.videos[i]).windows] for i, role in enumerate(ROLES)}
    except (OSError, ValueError, KeyError):
        raise rc.RealCheckError("h5_unreadable") from None
    if any(len(cpu[role]) != EXPECTED_M[role] for role in ROLES):
        raise rc.RealCheckError("selection_record_changed")

    def on_device(role):     # one video moved to the GPU when it is used, as the trainer does (report 335.3)
        return [move_window_batch(batch, device) for batch in cpu[role]]
    model = build_initial_model(preset, 42)
    load_initial_artifact(model, v3.INIT_ARTIFACT, expected_sha256=v3.INIT_SHA256)
    model = model.to(device).train()
    gx.set_g_fixture(model)           # verification fixture (fusion.conv2 non-zero, as V2/VB-G1): not the formal init
    snap = gx.snapshot(model)
    targets = gm.default_targets()
    names = [n for n, _ in model.named_parameters()]

    def reset():
        gx.restore(model, snap)
        import s5_19_v1_fixtures as fx
        fx.seed_verification_rng()

    out: dict[str, Any] = {"preset": preset,
                           "fixture": {"g_fixture_applied": True, "state_sha256": snap["sha256"],
                                       "init_artifact_sha256": v3.INIT_SHA256, "applies_to": "u23_r1_r2_r3_r4_r5"}}
    median = on_device("m_median")
    u23 = M.u23_check(model, median[0], reset, device)
    out.update(u23_met=u23["met"], verified_ops=list(u23["verified_ops"]))
    rc.write_outcome(private_dir, code=None, result=out)

    # r1, r2: the three videos
    flags = {"regions_equal_windows": True, "counts_equal": True, "replayed_all": True, "verified_all": True,
             "logits_equal": True, "loss_equal": True}
    truncated = records = 0
    complete = True
    for role in ROLES:
        video = median if role == "m_median" else on_device(role)
        reset()
        with M.counting(model, targets) as counted, torch.no_grad():
            model.forward_video(video, use_checkpoint=False)
        if not counted["restored"]:
            raise RuntimeError("counting wrappers not restored")
        with set_checkpoint_early_stop(False):
            ref = M.pass_on(model, snap, video, targets, memo=False)
            full = M.pass_on(model, snap, video, targets, memo=True, verify=True)
        per = full["memo"]["per_region"]
        flags["regions_equal_windows"] &= len(per) == len(video)
        flags["counts_equal"] &= [{n: r["ops"].get(n, 0) for n in gm.OP_NAMES} for r in per] == counted["per_window"]
        flags["replayed_all"] &= all(r["replayed"] == [r["recorded"]] for r in per)
        flags["verified_all"] &= full["memo"]["verified"] == full["memo"]["recorded"] > 0
        flags["logits_equal"] &= len(ref["logits"]) == len(full["logits"]) and all(
            torch.equal(a, b) for a, b in zip(ref["logits"], full["logits"]))
        flags["loss_equal"] &= ref["s"] == full["s"]
        truncated += full["memo"]["truncated"]
        records += full["memo"]["recorded"]
        prod = M.pass_on(model, snap, video, targets, memo=True)
        complete &= list(prod["grads"]) == names and all(
            g is not None and bool(torch.isfinite(g).all()) for g in prod["grads"].values())
        del ref, full, prod
        if role != "m_median":
            del video
    out["r1"] = {**flags, "all_ok": all(flags.values()), "truncated": truncated, "records_total": records}
    out["r2"] = {"grads_complete": bool(complete), "videos": len(ROLES)}
    rc.write_outcome(private_dir, code=None, result=out)

    # r3: two whole update groups of the largest and the median video
    reset()
    del median
    torch.cuda.empty_cache()
    cap = M.update_groups(model, [[lambda: on_device("m_max"), lambda: on_device("m_median")]] * 2, device,
                          resident=False)
    out["r3"] = {"min_margin_fraction": cap["margin_effective_fraction"], "groups_completed": cap["groups_completed"],
                 "updates": cap["updates"], "state_created": cap["optimizer_state_created"],
                 "grads_complete": cap["grads_complete"], "peak_reserved": cap["peak_reserved"],
                 "inputs": "one_video_at_a_time"}
    median = on_device("m_median")
    gx.restore(model, snap)
    rc.write_outcome(private_dir, code=None, result=out)

    # r4: time on the median video, rep 0 is a warm-up
    times: dict[str, list] = {"R": [], "Q": []}
    for _rep in range(4):
        for side in ("R", "Q"):
            times[side].append(M.timed_step(model, snap, median, targets, device, memo=side == "Q"))
    m1, memo = statistics.median(times["R"][1:]), statistics.median(times["Q"][1:])
    out["r4"] = {"m1_median_s": m1, "memo_median_s": memo, "ratio": memo / m1,
                 "timed": "forward_loss_backward_finalize"}
    rc.write_outcome(private_dir, code=None, result=out)

    # r5: G-P on the median video only
    gp_result, _, _ = M.gp_compare(lambda: M.pass_on(model, snap, median, targets, memo=False),
                                   lambda: M.pass_on(model, snap, median, targets, memo=True), names)
    out["r5"] = {"noise_state": gp_result["noise_state"], "noise": gp_result["noise"],
                 "threshold": gp_result["threshold"], "normal": gp_result["normal"]["value"],
                 "d_p2": gp_result["d_p2"], "passes_ok": gp_result["passes_ok"]}
    return out


# ----------------------------------------------------------------------------------------------- the parent
def sources() -> dict[str, str]:
    files = {"verifier": HERE / "check_stage5_s5_19_memo_v3.py",
             "vbg12_verifier": HERE.parent / "dummy" / "check_dummy_s5_19_memo_gpu.py",
             "geometry_memo": STAGE5 / "stage5" / "s519" / "geometry_memo.py",
             "model": STAGE5 / "stage5" / "s519" / "model.py", "trainer": STAGE5 / "stage5" / "s519" / "trainer.py",
             "real_common": HERE / "s5_19_real_common.py", "v3": HERE / "check_stage5_s5_19_v3.py"}
    import hashlib
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}


def shared_result(preset: str, child: rc.ChildResult) -> dict[str, Any]:
    result = dict(child.result or {})
    keep = {k: result.get(k) for k in ("u23_met", "verified_ops", "r1", "r2", "r3", "r4", "r5", "fixture")}
    row = {"schema": SCHEMA, "kind": "preset", "preset": preset, "failure_code": child.code,
           "seconds": round(child.seconds, 3), **keep}
    problems = judge(row)
    row.update(status="stopped" if child.code else ("pass" if not problems else "not_pass"), problems=problems)
    return row


def supervise(*, run_id: str, approved_pins_sha256: str, v1_summary: Path, v2_summary: Path,
              vbg12_aggregate: Path, vbg12_aggregate_sha256: str, deadline_seconds: float, python: str) -> int:
    import check_stage5_s5_19_v3 as v3

    start = time.monotonic()
    shared = rc.SharedWriter(SHARED_ROOT / run_id, SHARED_LIMIT)      # the launcher fixed run_id (MB-V3-3)
    private_run = PRIVATE_ROOT / run_id
    private_run.mkdir(parents=True, exist_ok=False, mode=0o700)
    srcs = sources()
    results: list[dict[str, Any]] = []
    stopped = False
    install_stop_handlers()
    try:
        cfg = v3.Config(approved_pins_sha256=approved_pins_sha256)
        vbg12 = vbg12_gate(vbg12_aggregate, vbg12_aggregate_sha256)
        checks = {"pins": v3.gate_pins(cfg, v1_summary=v1_summary, v2_summary=v2_summary)["status"] == "pass",
                  "selection_frozen": frozen_selection_ok(), **vbg12, "sources": len(srcs) == 7}
        gate = {"schema": SCHEMA, "kind": "gate", "status": "pass" if all(checks.values()) else "fail",
                "checks": checks, "vbg12_aggregate_sha256": vbg12_aggregate_sha256 if rc.sha256_value(
                    vbg12_aggregate_sha256) else None}
        shared.write_json("gate.json", gate, GATE_SCHEMA)
        if gate["status"] == "pass":
            env = rc.child_environment()
            for preset in PRESETS:
                if not remaining_ok(time.monotonic() - start, PRESET_LIMITS, deadline_seconds):
                    break
                rc.progress("vbg3", f"{preset} start")
                child = run_child_tracked([python, str(Path(__file__).resolve()), "--worker", preset, "--private",
                                           str(private_run / preset)], env=env, cwd=STAGE5,
                                          private_dir=private_run / preset, limits=PRESET_LIMITS)
                row = shared_result(preset, child)
                shared.append_line("results.jsonl", row, RESULT_SCHEMA)
                results.append(row)
                rc.progress("vbg3", f"{preset} {row['status']}")
                if row["status"] != "pass":
                    break                     # no later condition after a failure (no retry, no skip)
    except ParentStopped:
        stopped = True
        reap_current()
        rc.progress("vbg3", "stopped")
    finally:
        reap_current()
    summary = {"schema": SCHEMA, "kind": "summary", "run_id": run_id, **summarize(results),
               "seconds": round(time.monotonic() - start, 3), "sources_sha256": srcs}
    if stopped:
        summary["status"] = "stopped"
    elif not results and summary["status"] == "not_run":
        summary["status"] = "not_run"
    shared.write_json("summary.json", summary, SUMMARY_SCHEMA)
    shared.seal()
    rc.progress("vbg3", f"summary {summary['status']}")
    return {"pass": 0, "not_run": 2, "stopped": 6}.get(summary["status"], 4)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=PRESETS)
    ap.add_argument("--private")
    ap.add_argument("--approved_pins_sha256")
    ap.add_argument("--v1_summary")
    ap.add_argument("--v2_summary")
    ap.add_argument("--vbg12_aggregate")
    ap.add_argument("--vbg12_aggregate_sha256")
    ap.add_argument("--run_id")
    ap.add_argument("--deadline_seconds", type=float)
    args = ap.parse_args(argv)
    if args.worker:
        private = Path(args.private)
        return rc.worker_guard(private, lambda: stage_preset(args.worker, private))
    if not all((args.approved_pins_sha256, args.v1_summary, args.v2_summary, args.vbg12_aggregate,
                args.vbg12_aggregate_sha256, args.run_id, args.deadline_seconds)) \
            or not rc.UTC_RUN_ID(args.run_id) or not 0 < args.deadline_seconds <= 10800:
        rc.progress("vbg3", "usage")
        return 2
    return supervise(run_id=args.run_id, approved_pins_sha256=args.approved_pins_sha256,
                     v1_summary=Path(args.v1_summary), v2_summary=Path(args.v2_summary),
                     vbg12_aggregate=Path(args.vbg12_aggregate), vbg12_aggregate_sha256=args.vbg12_aggregate_sha256,
                     deadline_seconds=args.deadline_seconds, python=sys.executable)


if __name__ == "__main__":
    sys.exit(main())
