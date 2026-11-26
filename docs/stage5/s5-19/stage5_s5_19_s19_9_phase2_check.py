#!/usr/bin/env python3
"""S5-19 S19-9 phase 2: checks of stage5_s5_19_s19_9_phase2_run.sh (report 284). Standard library only.

Run from Stage5/. Never imports Stage5 code, never touches the GPU, never changes a file and never opens the private
area: it reads the SHARED session of the accepted phase 1 and the files the outer script wrote into its shared session.
Each subcommand prints one JSON line and exits 0 (ok) or 1 (not ok); the acceptance is the management chat's.

  phase1_baseline --session D      the accepted phase-1 session (report 284.1): its name, and its nine run extracts
                                   with the hashes they had when it was accepted
  untouched --extract F --preset P --session D
                                   the phase-1 extract read again before the resume is byte for byte the accepted one
                                   (report 284.4: no other run, no epoch 1 made again)
  budget --used U --remaining-runs N --estimate E --budget B
                                   U + N x E <= B: the remaining runs fit the approved phase-2 time (report 284.4)
  phase2_run --extract F --preset P --approved D --head H --limit-seconds S --session D
                                   one run of phase 2: a001 then a002, a002 resumed epoch 2 to 20 under the accepted E4
                                   record and the pins D at HEAD H, clean; epoch 1 the accepted one (manifest,
                                   checkpoint, seconds, resources, input check, git); 20 epochs, the fixed ones flagged,
                                   no resource_stops in any, every resource recorded; run_complete with aux status
                                   "selected"; the three fixed-epoch evaluations verified against the evaluation
                                   contract (privately, by the extract); times within S; the exact keys, no metric,
                                   nothing path-like
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s19_9_check", _HERE / "stage5_s5_19_s19_9_check.py")
c9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c9)
s8 = c9.s8

PHASE1_SESSION = "20261110T050843Z_phase1"
PHASE1_EXTRACTS = {   # report 283.1 / 284.1: the session files as accepted
    "C0": "e85599cb5547d482e1719ee09c545c75e9d080b0a2f50497336e5246a335ea20",
    "C1-1": "41715a97df12c5e53e74cb90f9d3ce9e0f3fdfa5a72dcd76a940b586c96c39c5",
    "C2-1": "eefb03c31123c86ce9ccc5db69a2e6bf99ff2aea4a7ee7be67e014ea13da9b16",
    "C1-2": "80c7b4d59f2c677dc4a812ffc08d94b9036591ea49ea92ed268e6f218af3d4fa",
    "C2-2": "ec0e08612e71c5cc9262239a2a290ad6ec908a8162b303c20647c409e05c5ddd",
    "C1-3": "d09fe454aa5d5d7fa1fb492b31db91cac394a0cd9f3cda36113f5269cedb9c6f",
    "C2-3": "c2ab6e447c39ae0f706d2c45466842b5a3592637d6e6809b1031fea993996749",
    "C1-4": "ce6b25568a84f19dd8f7d488aa37d2a693b8de4f2de53db8fbb98d01b7032034",
    "C2-4": "6809ef07194b0d0285d9e70db1c830f4483c491809531aa8b5bc1738c82b85d8",
}
SEED = 42   # report 356: seed 42 here; stage5_s5_19_formal_check.py sets 100 or 200 on its own loaded copy
TOTAL, FIXED = 20, (5, 10, 20)
EXTRACT_SCHEMA = "s5_19_phase2_extract_v1"
KEYS = {"schema", "logical_run_id", "preset", "seed", "output_dir_is_the_run_root", "init_artifact_sha256", "attempts",
        "attempt_ids", "attempt_end", "stop_records", "a001", "a002", "status", "epochs", "fixed_evaluations_verified",
        "aux_status",
        "aux_best_sha256", "finalize_seconds", "attempt_seconds", "run_dir_bytes"}
EPOCH_KEYS = {"epoch", "attempt_id", "fixed", "manifest_sha256", "checkpoint_sha256", "checkpoint_bytes", "seconds",
              "resources", "resource_stops", "disk_need_remaining_bytes"}
START_KEYS = {"input_check", "startup_seconds", "git"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _one_json(path: Path):
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    try:
        return json.loads(lines[0]) if len(lines) == 1 else None
    except ValueError:
        return None


def _baseline(session: Path, preset: str) -> tuple[dict | None, list[str]]:
    if Path(session).name != PHASE1_SESSION:
        return None, ["phase1_session_not_the_accepted_one"]
    path = Path(session) / f"run_{preset}.json"
    if preset not in PHASE1_EXTRACTS or not path.is_file() or _sha(path) != PHASE1_EXTRACTS[preset]:
        return None, [f"phase1_extract_differs:{preset}"]
    return _one_json(path), []


def cmd_phase1_baseline(a) -> dict:
    problems = []
    for preset in PHASE1_EXTRACTS:
        base, more = _baseline(Path(a.session), preset)
        problems += more
        if base is not None and base.get("status") != "epoch_1_complete":
            problems.append(f"phase1_not_complete:{preset}")
    return {"check": "phase1_baseline", "session": PHASE1_SESSION, "runs": len(PHASE1_EXTRACTS), "problems": problems}


def cmd_untouched(a) -> dict:
    where = f"untouched:{a.preset}"
    base, problems = _baseline(Path(a.session), a.preset)
    if base is None:
        return {"check": where, "problems": problems}
    now = Path(a.extract).read_bytes()
    if now != (Path(a.session) / f"run_{a.preset}.json").read_bytes():
        problems.append("run_differs_from_the_accepted_phase1")
    return {"check": where, "problems": problems}


def cmd_budget(a) -> dict:
    problems = []
    if min(a.used, a.remaining_runs, a.estimate, a.budget) < 0:
        problems.append("negative_value")
    projected = a.used + a.remaining_runs * a.estimate
    if projected > a.budget:
        problems.append("budget_projection_exceeded")
    return {"check": "budget", "used": a.used, "remaining_runs": a.remaining_runs, "estimate": a.estimate,
            "projected": projected, "budget": a.budget, "problems": problems}


def _start_ok(x, where: str) -> list[str]:
    if not isinstance(x, dict) or set(x) != START_KEYS or not isinstance(x["input_check"], dict) \
            or not isinstance(x["git"], dict):
        return [f"{where}:keys"]
    return []


def cmd_phase2_run(a) -> dict:
    where = f"phase2_run:{a.preset}"
    x = _one_json(Path(a.extract))
    if not isinstance(x, dict):
        return {"check": where, "problems": ["extract_not_one_json_line"]}
    problems = s8.path_like(x, where)
    if x.get("status") != "phase2_complete":
        end = x.get("attempt_end") if isinstance(x.get("attempt_end"), dict) else {}
        return {"check": where, "status": x.get("status"),
                "failure_code": x.get("failure_code") if isinstance(x.get("failure_code"), str) else None,
                "attempt_end": {k: end.get(k) for k in ("attempt_id", "status", "type", "code", "epoch",
                                                         "last_complete_epoch")},
                "problems": problems + [f"not_complete:{x.get('status')}"]}
    if set(x) != KEYS:
        return {"check": where, "problems": problems + ["extract_keys"]}
    base, more = _baseline(Path(a.session), a.preset)
    problems += more
    if base is None:
        return {"check": where, "problems": problems}
    run_id = f"s519_{a.preset}_seed{SEED}"
    if (x["schema"], x["logical_run_id"], x["preset"], x["seed"]) != (EXTRACT_SCHEMA, run_id, a.preset, SEED) \
            or type(x["seed"]) is not int:
        problems.append("identity")
    if x["output_dir_is_the_run_root"] is not True or x["init_artifact_sha256"] != s8.INIT_SHA256:
        problems.append("output_dir_or_init_artifact")
    if x["attempts"] != 2 or x["attempt_ids"] != ["a001", "a002"] or x["stop_records"] != 0:
        problems.append("not_a001_then_a002")
    end = x["attempt_end"]
    if not isinstance(end, dict) or set(end) != c9.END_KEYS or end["attempt_id"] != "a002" \
            or end["status"] != "completed" or end["last_complete_epoch"] != TOTAL or end["type"] is not None \
            or end["code"] is not None:
        problems.append("attempt_end")
    problems += _start_ok(x["a001"], "a001") + _start_ok(x["a002"], "a002")
    if not problems:
        # a001: the phase-1 attempt as accepted
        if x["a001"]["input_check"] != base["input_check"] or x["a001"]["git"] != base["git"] \
                or x["a001"]["startup_seconds"] != base["startup_seconds"]:
            problems.append("a001_not_the_accepted_phase1_attempt")
        ic, git = x["a002"]["input_check"], x["a002"]["git"]
        if ic.get("record_sha256") != c9.E4_RECORD_SHA256 or ic.get("input_content_fingerprint") != c9.E4_FINGERPRINT:
            problems.append("a002_input_check_not_the_accepted_e4")
        if ic.get("pins_sha256") != a.approved:
            problems.append("a002_pins_not_the_approved_digest")
        if not c9._seconds(ic.get("recompute_seconds"), a.limit_seconds) \
                or not c9._seconds(x["a002"]["startup_seconds"], a.limit_seconds):
            problems.append("a002_seconds")
        if git.get("head") != a.head or git.get("dirty") is not False:
            problems.append("a002_git_state")
    epochs = x["epochs"]
    if not isinstance(epochs, list) or len(epochs) != TOTAL or not all(isinstance(e, dict) and set(e) == EPOCH_KEYS
                                                                       for e in epochs):
        return {"check": where, "problems": problems + ["epochs_keys"]}
    for i, e in enumerate(epochs, start=1):
        tag = f"epoch_{i}"
        if e["epoch"] != i or type(e["epoch"]) is not int or e["attempt_id"] != ("a001" if i == 1 else "a002") \
                or e["fixed"] is not (i in FIXED):
            problems.append(f"{tag}:identity")
        if not (c8_hex(e["manifest_sha256"]) and c8_hex(e["checkpoint_sha256"]) and c9._count(e["checkpoint_bytes"])
                and e["checkpoint_bytes"] > 0):
            problems.append(f"{tag}:hashes_or_size")
        sec = e["seconds"]
        if not isinstance(sec, dict) or set(sec) != set(c9.SECONDS) \
                or not all(c9._seconds(sec[k], a.limit_seconds) for k in c9.SECONDS):
            problems.append(f"{tag}:seconds")
        elif sec["epoch_total"] + 1e-6 < sec["train"] + sec["validation"] + sec["save"]:
            problems.append(f"{tag}:seconds_parts_exceed_the_total")
        res = e["resources"]
        if not isinstance(res, dict) or set(res) != set(c9.RESOURCES) or not all(c9._count(res[k]) for k in c9.RESOURCES):
            problems.append(f"{tag}:resources_not_all_recorded")
        if e["resource_stops"] != []:
            problems.append(f"{tag}:resource_stops")
        if not c9._count(e["disk_need_remaining_bytes"]):
            problems.append(f"{tag}:disk_need")
    first = epochs[0]
    if (first["manifest_sha256"], first["checkpoint_sha256"], first["checkpoint_bytes"], first["seconds"],
            first["resources"], first["resource_stops"], first["disk_need_remaining_bytes"]) != \
            (base["manifest_sha256"], base["checkpoint_sha256"], base["checkpoint_bytes"], base["seconds"],
             base["resources"], base["resource_stops"], base["disk_need_remaining_bytes"]):
        problems.append("epoch_1_not_the_accepted_one")
    if x["fixed_evaluations_verified"] != len(FIXED) or type(x["fixed_evaluations_verified"]) is not int:
        problems.append("fixed_evaluations_not_verified")
    if x["aux_status"] != "selected" or not c8_hex(x["aux_best_sha256"]):
        problems.append("aux_best")
    if not c9._seconds(x["finalize_seconds"], a.limit_seconds) or not c9._seconds(x["attempt_seconds"], a.limit_seconds):
        problems.append("attempt_or_finalize_seconds")
    elif sum(e["seconds"]["epoch_total"] for e in epochs[1:]) > x["attempt_seconds"] + 1:
        problems.append("epochs_longer_than_the_attempt")
    if not c9._count(x["run_dir_bytes"]) or x["run_dir_bytes"] < sum(e["checkpoint_bytes"] for e in epochs):
        problems.append("run_dir_bytes")
    out = {"check": where, "status": x["status"], "problems": problems}
    if problems:   # the summary below only from records that passed every check (no crash on a refused one)
        return out
    totals = [e["seconds"]["epoch_total"] for e in epochs[1:]]
    return {**out, "attempt_seconds": x["attempt_seconds"], "finalize_seconds": x["finalize_seconds"],
            "epoch_seconds_min_max": [min(totals), max(totals)],
            # seconds.validation at a fixed epoch is validation AND sanity3 together (report 288.4), not sanity3 alone
            "fixed_epoch_validation_and_sanity3_seconds": {str(e["epoch"]): e["seconds"]["validation"]
                                                           for e in epochs if e["fixed"]},
            "gpu_peak_reserved_max": max(e["resources"]["gpu_peak_reserved_bytes"] for e in epochs),
            "run_dir_bytes": x["run_dir_bytes"]}


def c8_hex(value) -> bool:
    return s8._hex(value)


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("phase1_baseline").add_argument("--session", required=True)
    u = sub.add_parser("untouched")
    for name in ("--extract", "--preset", "--session"):
        u.add_argument(name, required=True)
    b = sub.add_parser("budget")
    for name in ("--used", "--remaining-runs", "--estimate", "--budget"):
        b.add_argument(name, required=True, type=int)
    q = sub.add_parser("phase2_run")
    for name in ("--extract", "--preset", "--approved", "--head", "--session"):
        q.add_argument(name, required=True)
    q.add_argument("--limit-seconds", required=True, type=int)
    a = p.parse_args()
    run = {"phase1_baseline": cmd_phase1_baseline, "untouched": cmd_untouched, "budget": cmd_budget,
           "phase2_run": cmd_phase2_run}
    try:
        out = run[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration) as exc:
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
