"""S5-19 S19-9 parallel pilot (P1): the private comparison of the sequential and the parallel runs (pilot plan v3 §3, §6;
report 294.3 PP2-A, PP2-B).

Standard library only; run by stage5_s5_19_s19_9_pilot_run.sh on the machine, never by a chat. It reads, in the PRIVATE
pilot roots, the run.json, ledger.jsonl and epochs/epoch_0001/metrics.json of C0 and C2-3 (seed 42), every file resolved
inside its run directory (the reading rules of stage5_s5_19_s19_9_extract.py, loaded by path), and prints ONE JSON line:

  per condition    whether the comparison is valid (the same initial state, artifact, identity, seed, input order and
                   counts, and group by group the same index, videos, visits, update, remainder and denominator), else the
                   fixed codes of what differs; the relative differences of the epoch-1 train and validation losses; per
                   group sum_s and the gradient norm before clipping, SEPARATELY per branch (report 298.4): relative
                   branch (max(|a|,|b|) >= 1e-12, warning 1e-3) and absolute branch (below it, warning 1e-12), each
                   with count, maximum, median, 95th percentile and the number over its warning value; groups left out
                   because both sides legitimately hold no norm (sum_z == 0, not updated, None on both sides), and the
                   invalid cases (non-finite, negative, None on one side only, None for an updated group); whether a
                   warning value is exceeded. The group records must be exactly train.groups, indexed 0..n-1
  overlap          the ESTIMATED overlap of the train / validation / save / remainder intervals of the two parallel runs
                   (start = epoch_complete UTC - epoch_total, then train, validation, save in this order; the remainder
                   after them is apart), with the cases that are uncertain (under 2 s, or a save interval) or that cannot
                   be estimated (a negative remainder)
  independence     each pilot root holds exactly the two logical runs and nothing else

NEVER printed: a loss, an AP, a gradient norm, a path, an identity. Only differences, counts, seconds and fixed codes.

    Exit 0 = read and compared (the JSON says whether the comparison is valid); 4 = stopped with a fixed code.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s19_9_extract", _HERE / "stage5_s5_19_s19_9_extract.py")
p1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p1)
Stop, Run, is_int, is_bool, is_hex = p1.Stop, p1.Run, p1.is_int, p1.is_bool, p1.is_hex

SCHEMA = "s5_19_pilot_compare_v2"
PRESETS = ("C0", "C2-3")
SEED = 42
WARNING = 1e-3          # relative branch (report 294.3 PP2-A)
TINY = 1e-12            # the branch boundary, and the warning value of the absolute branch (report 298.4)
WARNINGS = {"relative": WARNING, "absolute": TINY}
UNCERTAIN_SECONDS = 2.0
TRAIN_COUNTS = ("order_sha256", "visits", "windows", "groups", "updates", "zero_denominator_skips", "remainder_groups",
                "empty_videos", "supervised_videos")
GROUP_SAME = ("index", "videos", "visits", "updated", "remainder", "sum_z", "supervised_videos", "empty_videos")


def finite(x) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def difference(a, b) -> tuple[str, float | None]:
    """('relative'|'absolute', value) or ('invalid', None). |a-b| / max(|a|, |b|); below 1e-12 the absolute difference.
    General: any sign. The quantities compared here are never negative; that is checked apart (measured)."""
    if not (finite(a) and finite(b)):
        return "invalid", None
    m = max(abs(a), abs(b))
    if m < TINY:
        return "absolute", abs(a - b)
    return "relative", abs(a - b) / m


def summary(values: list[float], limit: float) -> dict:
    if not values:
        return {"count": 0, "max": None, "median": None, "p95": None, "exceeded": 0}
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return {"count": len(ordered), "max": ordered[-1], "median": statistics.median(ordered), "p95": p95,
            "exceeded": sum(v > limit for v in ordered)}


def measured(a, b) -> tuple[str, float | None]:
    """difference() of a loss, sum_s or gradient norm: a negative value is invalid as well (report 298.4)."""
    if (finite(a) and a < 0) or (finite(b) and b < 0):
        return "invalid", None
    return difference(a, b)


def over(kind: str, value) -> bool:
    return kind in WARNINGS and value is not None and value > WARNINGS[kind]


def load(root: Path, preset: str) -> dict:
    run = Run(Path(root), f"s519_{preset}_seed{SEED}")
    meta = run.json("run.json", "run_json_unreadable")
    metrics = run.json("epochs/epoch_0001/metrics.json", "metrics_unreadable")
    try:
        events = [json.loads(l) for l in run.inside("ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    except (OSError, ValueError):
        raise Stop("ledger_unreadable") from None
    if not isinstance(meta, dict) or not isinstance(metrics, dict) or not isinstance(metrics.get("train"), dict) \
            or not isinstance(metrics.get("validation"), dict):
        raise Stop("records_malformed")
    return {"meta": meta, "metrics": metrics, "events": events}


def compare_condition(seq: dict, par: dict) -> dict:
    mismatch = []
    ms, mp = seq["meta"], par["meta"]
    bs, bp = ms.get("base") if isinstance(ms.get("base"), dict) else {}, mp.get("base") if isinstance(mp.get("base"), dict) else {}
    for key in ("initial_state_hashes", "init_artifact"):
        if key not in bs or key not in bp or bs[key] != bp[key]:
            mismatch.append(f"base.{key}")
    for key in ("active_sha256", "training_contract_sha256", "split_manifest_sha256", "preset"):
        if ms.get(key) != mp.get(key) or ms.get(key) is None:
            mismatch.append(key)
    if not (is_int(ms.get("run_seed"), SEED) and is_int(mp.get("run_seed"), SEED)):
        mismatch.append("run_seed")
    ts, tp = seq["metrics"]["train"], par["metrics"]["train"]
    for key in TRAIN_COUNTS:
        if key not in ts or key not in tp or ts[key] != tp[key] or type(ts[key]) is not type(tp[key]):
            mismatch.append(f"train.{key}")
    gs, gp = ts.get("group_records"), tp.get("group_records")
    if not isinstance(gs, list) or not isinstance(gp, list) or len(gs) != len(gp) \
            or not (is_int(ts.get("groups")) and is_int(tp.get("groups")) and ts["groups"] == len(gs) == tp["groups"]):
        mismatch.append("train.group_records_count")     # exactly train.groups records on both sides (report 298.4)
        gs, gp = [], []
    for i, (a, b) in enumerate(zip(gs, gp)):
        if not isinstance(a, dict) or not isinstance(b, dict) or any(k not in a or k not in b for k in GROUP_SAME) \
                or "sum_s" not in a or "sum_s" not in b or "grad_norm_before_clip" not in a \
                or "grad_norm_before_clip" not in b:
            mismatch.append(f"group_{i}:keys")
            continue
        if any(a[k] != b[k] or type(a[k]) is not type(b[k]) for k in GROUP_SAME) or a["index"] != i:
            mismatch.append(f"group_{i}:not_the_same_group")
    out = {"comparison_valid": not mismatch, "mismatch": sorted(set(mismatch))[:50]}
    if mismatch:
        return out
    invalid = []
    kind_t, train = measured(ts.get("loss"), tp.get("loss"))
    kind_v, val = measured(seq["metrics"]["validation"].get("loss"), par["metrics"]["validation"].get("loss"))
    if kind_t == "invalid":
        invalid.append("train_loss_not_finite_or_negative")
    if kind_v == "invalid":
        invalid.append("validation_loss_not_finite_or_negative")
    measures = {}
    for name in ("sum_s", "grad_norm_before_clip"):
        values, skipped = {"relative": [], "absolute": []}, 0
        for i, (a, b) in enumerate(zip(gs, gp)):
            x, y = a[name], b[name]
            if name == "grad_norm_before_clip" and x is None and y is None:
                if a["sum_z"] == 0 and a["updated"] is False:
                    skipped += 1        # legitimately no norm on both sides (report 294.3 PP2-A)
                else:
                    invalid.append(f"group_{i}:{name}_none_for_an_updated_group")
                continue
            if x is None or y is None:
                invalid.append(f"group_{i}:{name}_none_on_one_side")
                continue
            kind, value = measured(x, y)
            if kind == "invalid":
                invalid.append(f"group_{i}:{name}_not_finite_or_negative")
                continue
            values[kind].append(value)
        measures[name] = {"compared": len(values["relative"]) + len(values["absolute"]),
                          "relative": summary(values["relative"], WARNINGS["relative"]),
                          "absolute": summary(values["absolute"], WARNINGS["absolute"]),
                          "left_out_none_both_not_updated": skipped}
    exceeded = over(kind_t, train) or over(kind_v, val) or any(
        measures[n][k]["exceeded"] > 0 for n in measures for k in WARNINGS)
    out.update(train_loss={"branch": kind_t, "difference": train}, validation_loss={"branch": kind_v, "difference": val},
               groups=len(gs), sum_s=measures["sum_s"], grad_norm=measures["grad_norm_before_clip"],
               invalid=sorted(set(invalid))[:50], warning_exceeded=exceeded)
    return out


def intervals(data: dict) -> dict:
    """Estimated [start, end] of train, validation, save, remainder of epoch 1 (report 294.3 PP2-B), in seconds UTC."""
    done = [e for e in data["events"] if isinstance(e, dict) and e.get("event") == "epoch_complete" and e.get("epoch") == 1]
    if len(done) != 1:
        raise Stop("epoch_complete_not_once")
    sec = done[0].get("seconds") if isinstance(done[0].get("seconds"), dict) else {}
    try:
        end = datetime.fromisoformat(done[0].get("utc")).timestamp()
    except (TypeError, ValueError):
        raise Stop("ledger_time") from None
    if not all(finite(sec.get(k)) and sec.get(k) >= 0 for k in p1.SECONDS):
        raise Stop("epoch_seconds")
    start = end - sec["epoch_total"]
    a = start + sec["train"]
    b = a + sec["validation"]
    c = b + sec["save"]
    remainder = sec["epoch_total"] - (sec["train"] + sec["validation"] + sec["save"])
    return {"train": (start, a), "validation": (a, b), "save": (b, c), "remainder": (c, end),
            "estimable": remainder >= 0}


def overlap(par: dict) -> dict:
    first, second = intervals(par["C0"]), intervals(par["C2-3"])
    if not (first["estimable"] and second["estimable"]):
        return {"estimated": False, "reason": "negative_remainder"}
    pairs, uncertain = {}, []
    for k1 in ("train", "validation", "save", "remainder"):
        for k2 in ("train", "validation", "save", "remainder"):
            (s1, e1), (s2, e2) = first[k1], second[k2]
            seconds = max(0.0, min(e1, e2) - max(s1, s2))
            pairs[f"C0.{k1}|C2-3.{k2}"] = round(seconds, 3)
            if 0 < seconds < UNCERTAIN_SECONDS or (seconds > 0 and "save" in (k1, k2)) \
                    or abs(min(e1, e2) - max(s1, s2)) < UNCERTAIN_SECONDS:
                uncertain.append(f"C0.{k1}|C2-3.{k2}")
    return {"estimated": True, "method": "start=utc-epoch_total, then train, validation, save; 1 s clock", "pairs": pairs,
            "uncertain": uncertain}


def independent(root: Path) -> bool:
    names = sorted(p.name for p in Path(root).iterdir()) if Path(root).is_dir() else []
    return names == sorted(f"s519_{p}_seed{SEED}" for p in PRESETS) and \
        not any((Path(root) / n).is_symlink() for n in names)


def compare(sequential_root: Path, parallel_root: Path) -> dict:
    if Path(sequential_root).resolve() == Path(parallel_root).resolve():
        raise Stop("roots_not_distinct")
    seq = {p: load(sequential_root, p) for p in PRESETS}
    par = {p: load(parallel_root, p) for p in PRESETS}
    return {"schema": SCHEMA, "conditions": {p: compare_condition(seq[p], par[p]) for p in PRESETS},
            "overlap": overlap(par), "independent": independent(sequential_root) and independent(parallel_root)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sequential-root", default="")
    parser.add_argument("--parallel-root", default="")
    try:
        a = parser.parse_known_args(argv)[0]
    except SystemExit:
        a = None
    try:
        if a is None or not a.sequential_root or not a.parallel_root:
            raise Stop("arguments")
        out, rc = compare(Path(a.sequential_root), Path(a.parallel_root)), 0
    except Stop as stop:
        out, rc = {"schema": SCHEMA, "status": "stopped", "failure_code": stop.code}, 4
    except BaseException:  # noqa: BLE001 - no path or exception text may reach the output
        out, rc = {"schema": SCHEMA, "status": "stopped", "failure_code": "compare_failed"}, 4
    print(json.dumps(out, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
