#!/usr/bin/env python3
"""S5-19 S19-9 parallel pilot (P1): the shared checks and the verdict (pilot plan v3; report 292, 294). Standard library.

Run from Stage5/. Never imports Stage5 code, never touches the GPU, never opens the private area: it reads the files the
outer script wrote into its SHARED session (launcher intervals, the phase-1 form extracts of the four runs, the 5-second
monitor samples, the owned groups, the stop reason, the private comparison's enumerated output) and the phase-1 checker (by path).

  verdict --session D --approved X --head H --limit-seconds S [--baseline-session B]
      The verdict of one pilot (or of a limited parallel retry against the sequential baseline of B):
        invalid                   a stop (monitor, launcher, time limit, interruption), a launcher not exiting 0, a run
                                  record that does not pass, a comparison that could not be made
        undetermined              the comparison's premises differ, a value cannot be compared (non-finite, a missing
                                  norm, a negative value), or a numeric warning is exceeded: 1e-3 in the relative
                                  branch, 1e-12 in the absolute branch (report 294.3 PP2-A, 298.4, plan §6)
        return_to_sequential      S < 1.30 or f > 1.9 for a condition; the GPU device maximum over 90 % or the sum of the
                                  two peaks reserved over 90 % of the total; RAM available under 20 % at an observation
                                  point; the runs not independent (plan §5, report 294.3 PP2-C)
        candidate_for_additional_verification   every criterion met (never the adoption of parallel training)
      S = (sequential C0 + sequential C2-3 launcher intervals) / parallel group interval; f = parallel / sequential per
      condition; launcher intervals only (no extract or check), as the outer script recorded them.
  retry_allowed --baseline-session B --sessions-root R --head H --now T
      The one limited retry of the parallel part (plan §6): only when B's verdict is invalid by an external GPU process or
      a monitor failure during the parallel part, its sequential part is valid, the HEAD is the same, at most 6 hours
      after the sequential end, and no retry of B exists yet.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s19_9_check", _HERE / "stage5_s5_19_s19_9_check.py")
c9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c9)
s8 = c9.s8

PRESETS = ("C0", "C2-3")
S_MIN, F_MAX, GPU_MAX, RAM_MIN = 1.30, 1.9, 90, 20
RETRY_REASONS = ("external_gpu_process", "monitor_failure")
RETRY_MAX_SECONDS = 6 * 3600
SAMPLE_KEYS = ("t", "gpu_used_mib", "gpu_total_mib", "gpu_util", "ram_total_kib", "ram_avail_kib", "cpu_busy",
               "cpu_total", "disk_read_sectors", "disk_write_sectors", "disk_io_ms", "disk_found", "owned_rss_kib",
               "owned_read_bytes", "owned_write_bytes", "owned_read_failures", "apps", "external", "procs")
PROC = re.compile(r"^([0-9]+):([0-9]+):([0-9]+)$")   # pid:pgid:MiB of one GPU process (report 298.5)
LINE = re.compile(r"^(sequential|parallel) (C0|C2-3) ([0-9]+) ([0-9]+) ([0-9]+)$")
WORD = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _launchers(session: Path, phase: str) -> dict:
    out = {}
    path = Path(session) / "launchers.txt"
    for line in (path.read_text().splitlines() if path.is_file() else []):
        m = LINE.match(line.strip())
        if not m:
            raise ValueError("launcher line malformed")
        if m.group(1) == phase:
            if m.group(2) in out:
                raise ValueError("launcher repeated")
            out[m.group(2)] = {"start": int(m.group(3)), "end": int(m.group(4)), "rc": int(m.group(5))}
    return out


def _stop(session: Path) -> tuple[str | None, str | None]:
    path = Path(session) / "stop_reason.txt"
    if not path.is_file():
        return None, None
    text = path.read_text().split()
    phase = text[0] if text and text[0] in ("sequential", "parallel", "between") else None
    reason = text[1] if len(text) > 1 and WORD.match(text[1]) else "malformed_stop_record"
    return phase, reason


def _samples(session: Path) -> list[dict]:
    rows = []
    path = Path(session) / "monitor.txt"
    for line in (path.read_text().splitlines() if path.is_file() else []):
        if not line.strip():
            continue
        fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
        procs = fields.pop("procs", None)
        if set(fields) | {"procs"} != set(SAMPLE_KEYS) or not all(v.isdigit() for v in fields.values()) or procs is None:
            raise ValueError("monitor sample malformed")
        row = {k: int(v) for k, v in fields.items()}
        row["procs"] = []
        for item in ([] if procs == "-" else procs.split(",")):
            m = PROC.match(item)
            if not m:
                raise ValueError("monitor sample malformed")
            row["procs"].append(tuple(int(x) for x in m.groups()))
        if len(row["procs"]) != row["apps"]:
            raise ValueError("monitor sample malformed")
        rows.append(row)
    return rows


def _owned(*sessions: Path) -> dict:
    """pgid -> 'phase_name' from owned_pgids.txt (pgid phase name registered ended|-) of the given sessions."""
    out = {}
    for session in sessions:
        path = Path(session) / "owned_pgids.txt"
        for line in (path.read_text().splitlines() if path.is_file() else []):
            f = line.split()
            if len(f) != 5 or not f[0].isdigit() or f[1] not in ("sequential", "parallel") or f[2] not in PRESETS:
                raise ValueError("owned record malformed")
            out[int(f[0])] = f"{f[1]}_{f[2]}"
    return out


def _process_max(samples: list[dict], owned: dict) -> dict:
    """Per run, the largest GPU memory (MiB) its processes held together at one observation point (report 298.5)."""
    best = {}
    for s in samples:
        per = {}
        for _pid, pgid, mib in s["procs"]:
            name = owned.get(pgid, "external")
            per[name] = per.get(name, 0) + mib
        for name, mib in per.items():
            best[name] = max(best.get(name, 0), mib)
    return dict(sorted(best.items()))


def _run_ok(extract: Path, preset: str, a) -> bool:
    if not Path(extract).is_file():   # a run stopped before its extract: no record, not an error of the verdict
        return False
    ns = argparse.Namespace(extract=str(extract), preset=preset, approved=a.approved, head=a.head,
                            limit_seconds=a.limit_seconds)
    return not c9.cmd_phase1_run(ns)["problems"]


def cmd_verdict(a) -> dict:
    session = Path(a.session)
    base = Path(a.baseline_session) if a.baseline_session else session
    seq, par = _launchers(base, "sequential"), _launchers(session, "parallel")
    phase, stop = _stop(session)
    reasons, out = [], {"check": "verdict"}
    if stop is not None:
        reasons.append(f"stopped:{phase}:{stop}")
    if set(seq) != set(PRESETS) or set(par) != set(PRESETS) or any(v["rc"] != 0 for v in [*seq.values(), *par.values()]):
        reasons.append("launchers_not_all_exit_0")
    for phase_name, root, launched in (("sequential", base, seq), ("parallel", session, par)):
        for p in PRESETS:
            if p in launched and not _run_ok(root / f"{phase_name}_{p}.json", p, a):
                reasons.append(f"record_not_ok:{phase_name}:{p}")
    compared = json.loads((session / "compare.json").read_text()) if (session / "compare.json").is_file() else None
    if not isinstance(compared, dict) or compared.get("schema") != "s5_19_pilot_compare_v2" or "conditions" not in compared:
        reasons.append("comparison_not_made")
    out["retry_eligible"] = bool(stop in RETRY_REASONS and phase == "parallel" and set(seq) == set(PRESETS)
                                 and all(v["rc"] == 0 for v in seq.values())
                                 and all(_run_ok(base / f"sequential_{p}.json", p, a) for p in PRESETS))
    if reasons:
        return {**out, "verdict": "invalid", "reasons": reasons, "problems": []}

    # times (launcher intervals only)
    l_seq = sum(seq[p]["end"] - seq[p]["start"] for p in PRESETS)
    l_par = max(par[p]["end"] for p in PRESETS) - min(par[p]["start"] for p in PRESETS)
    if l_par <= 0 or any(seq[p]["end"] <= seq[p]["start"] for p in PRESETS):
        return {**out, "verdict": "invalid", "reasons": ["intervals_not_positive"], "problems": []}
    speed = l_seq / l_par
    slow = {p: (par[p]["end"] - par[p]["start"]) / (seq[p]["end"] - seq[p]["start"]) for p in PRESETS}
    # resources: the observation points of the monitor, and the conservative sum of the two peaks reserved
    samples = _samples(session)
    gpu_max = max((100.0 * s["gpu_used_mib"] / s["gpu_total_mib"] for s in samples if s["gpu_total_mib"]), default=None)
    ram_min = min((100.0 * s["ram_avail_kib"] / s["ram_total_kib"] for s in samples if s["ram_total_kib"]), default=None)
    extracts = {p: json.loads((session / f"parallel_{p}.json").read_text()) for p in PRESETS}
    peak_sum = sum(extracts[p]["resources"]["gpu_peak_reserved_bytes"] for p in PRESETS)
    total = extracts["C0"]["resources"]["gpu_total_bytes"]
    peak_percent = 100.0 * peak_sum / total
    external = sum(s["external"] for s in samples)
    out.update(speedup=round(speed, 4), slowdown={p: round(v, 4) for p, v in slow.items()},
               launcher_seconds={"sequential_sum": l_seq, "parallel_group": l_par,
                                 **{f"{ph}_{p}": d[p]["end"] - d[p]["start"] for ph, d in (("sequential", seq),
                                                                                          ("parallel", par))
                                    for p in PRESETS}},
               resources={"samples": len(samples), "gpu_device_max_percent": gpu_max,
                          "peak_reserved_sum_percent": round(peak_percent, 3), "ram_available_min_percent": ram_min,
                          "owned_rss_max_kib": max((s["owned_rss_kib"] for s in samples), default=None),
                          "owned_read_bytes_max": max((s["owned_read_bytes"] for s in samples), default=None),
                          "owned_write_bytes_max": max((s["owned_write_bytes"] for s in samples), default=None),
                          "disk_device_found_in_every_sample": all(s["disk_found"] == 1 for s in samples),
                          "gpu_process_max_mib": _process_max(samples, _owned(base, session)),
                          "owned_read_failures": {"samples_with_failures": sum(s["owned_read_failures"] > 0
                                                                                for s in samples),
                                                  "total": sum(s["owned_read_failures"] for s in samples)},
                          "note": "observation points every 5 s; a peak between them can be missed"},
               overlap=compared.get("overlap"), comparison=compared["conditions"])
    if not samples or gpu_max is None or ram_min is None:
        return {**out, "verdict": "invalid", "reasons": ["no_monitor_samples"], "problems": []}
    if external:
        return {**out, "verdict": "invalid", "reasons": ["external_gpu_process_in_samples"], "problems": []}
    undetermined = []
    for p in PRESETS:
        c = compared["conditions"].get(p) or {}
        if c.get("comparison_valid") is not True:
            undetermined.append(f"premises_differ:{p}")
        elif c.get("invalid"):
            undetermined.append(f"values_not_comparable:{p}")
    if undetermined:
        return {**out, "verdict": "undetermined", "reasons": undetermined, "problems": []}
    back = []
    if speed < S_MIN:
        back.append("speedup_under_1.30")
    back += [f"slowdown_over_1.9:{p}" for p in PRESETS if slow[p] > F_MAX]
    if gpu_max > GPU_MAX:
        back.append("gpu_device_over_90")
    if peak_percent > GPU_MAX:
        back.append("peak_reserved_sum_over_90")
    if ram_min < RAM_MIN:
        back.append("ram_available_under_20")
    if compared.get("independent") is not True:
        back.append("runs_not_independent")
    if back:
        return {**out, "verdict": "return_to_sequential", "reasons": back, "problems": []}
    warnings = [f"numeric_warning:{p}" for p in PRESETS if compared["conditions"][p].get("warning_exceeded") is not False]
    if warnings:
        return {**out, "verdict": "undetermined", "reasons": warnings, "problems": []}
    return {**out, "verdict": "candidate_for_additional_verification", "reasons": [], "problems": []}


def cmd_retry_allowed(a) -> dict:
    base = Path(a.baseline_session)
    problems = []
    path = base / "verdict.json"
    verdict = json.loads(path.read_text().splitlines()[0]) if path.is_file() else {}
    if verdict.get("verdict") != "invalid" or verdict.get("retry_eligible") is not True:
        problems.append("baseline_not_eligible")
    if (base / "head.txt").is_file() and (base / "head.txt").read_text().strip() != a.head:
        problems.append("head_differs")
    elif not (base / "head.txt").is_file():
        problems.append("baseline_head_missing")
    seq = _launchers(base, "sequential")
    if set(seq) != set(PRESETS) or a.now - max(v["end"] for v in seq.values()) > RETRY_MAX_SECONDS:
        problems.append("sequential_baseline_too_old_or_missing")
    for other in Path(a.sessions_root).iterdir():
        marker = other / "baseline.txt"
        if other.name.endswith("_retry_parallel") and marker.is_file() and marker.read_text().strip() == base.name:
            problems.append("a_retry_already_exists")
    return {"check": "retry_allowed", "baseline": base.name, "problems": problems}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verdict")
    for name in ("--session", "--approved", "--head"):
        v.add_argument(name, required=True)
    v.add_argument("--limit-seconds", required=True, type=int)
    v.add_argument("--baseline-session", default="")
    r = sub.add_parser("retry_allowed")
    for name in ("--baseline-session", "--sessions-root", "--head"):
        r.add_argument(name, required=True)
    r.add_argument("--now", required=True, type=int)
    a = p.parse_args()
    try:
        out = {"verdict": cmd_verdict, "retry_allowed": cmd_retry_allowed}[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration, ZeroDivisionError) as exc:
        out = {"check": a.cmd, "verdict": "invalid", "reasons": [f"exception:{type(exc).__name__}"],
               "problems": [f"exception:{type(exc).__name__}"]}
    out["problems"] = out.get("problems", []) + s8.path_like({k: v for k, v in out.items() if k != "problems"}, a.cmd)
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
