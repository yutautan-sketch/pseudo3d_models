#!/usr/bin/env python3
"""S5-19 S19-11 (report 363): the helpers of stage5_s5_19_s19_11_run.sh. Standard library only (the comparison rules
module stage5.s519.comparison is stdlib-only and is imported by path). Run from Stage5/. Never touches the GPU.

The 27 runs are taken from the EXPLICIT run correspondence (memo plan 4.3), never by listing a directory:
  seed 42    s519_<condition>_seed42 under s5_19_formal (the accepted phase-2 session, report 284-289)
  seed 100   the run map of the accepted session 20261126T155841Z_memo_seed100 (report 361), by its fixed SHA-256
  seed 200   the run map of the accepted session 20261129T092217Z_memo_seed200 (report 363), by its fixed SHA-256

  view_plan --sessions-root D --phase2-session D
                    one line per run: run name, run root label, seed, condition (tab separated); the run maps are
                    checked by hash and content, seed 42's accepted phase-2 extracts as complete
  targets --run-dir D --preset P --seed S
                    the geometry targets of one run (private; tab separated): label, epoch, checkpoint SHA-256 from the
                    epoch manifest, the evaluation directory relative to the run, kind (fixed | aux_best). The aux best
                    is the run's aux_best.json; at a fixed epoch it is an alias and has no target of its own
  tables --comparison F --out F
                    from the comparison's PRIVATE result: per condition and seed the APs of the fixed epochs, the
                    degradation onset (Policy 6.5, stage5.s519.comparison.degradation_onset), the aux best epoch,
                    its AP and whether it is a fixed epoch (D-05, D-06, J-12); per condition the seed summary. Written
                    as a NEW shared JSON of aggregates only: no video, identity, h5 index or path (report 363.3)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_STAGE5 = _HERE.parents[2] / "Stage5"
if str(_STAGE5) not in sys.path:
    sys.path.insert(0, str(_STAGE5))
from stage5.s519 import comparison as cmp  # noqa: E402  (stdlib-only rules)

PRESETS = cmp.PRESETS
SEEDS = cmp.SEEDS
FIXED = cmp.FIXED_EPOCHS
RUN_MAPS = {   # seed -> (accepted session, SHA-256 of its run_map.json)
    100: ("20261126T155841Z_memo_seed100", "96e523a549552e2ff78cd3bfbdea23b12a20f4ef45181b12532669d7d8fe48ca"),
    200: ("20261129T092217Z_memo_seed200", "3c9f051ac93f0eef56c30fdf212d7292ce0db54492f67a40545001665d7a2875"),
}
PHASE2_SESSION = "20261110T224836Z_phase2"
SEED42_ROOT = "s5_19_formal"
SCHEMA = "stage5_s5_19_s19_11_tables_v1"


class Refused(ValueError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _one_json(path: Path):
    lines = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) != 1:
        raise Refused(f"not_one_json_line:{Path(path).name}")
    return json.loads(lines[0])


def view_plan(sessions_root: Path, phase2_session: Path) -> list[tuple[str, str, int, str]]:
    rows = []
    if Path(phase2_session).name != PHASE2_SESSION:
        raise Refused("phase2_session_not_the_accepted_one")
    for p in PRESETS:
        x = _one_json(Path(phase2_session) / f"run_{p}.json")
        if x.get("status") != "phase2_complete" or x.get("logical_run_id") != f"s519_{p}_seed42":
            raise Refused(f"seed42_not_complete:{p}")
        rows.append((f"s519_{p}_seed42", SEED42_ROOT, 42, p))
    for seed, (session, digest) in RUN_MAPS.items():
        path = Path(sessions_root) / session / "run_map.json"
        if not path.is_file() or sha256(path) != digest:
            raise Refused(f"run_map_not_the_accepted_one:seed{seed}")
        got = _one_json(path).get("rows") or []
        conditions = [r.get("condition") for r in got]   # the run map is in the arm order of the launcher
        if len(got) != 9 or sorted(conditions) != sorted(PRESETS) \
                or any((r.get("seed"), r.get("branch"), r.get("run_name")) != (seed, "memo", f"s519_{r.get('condition')}_seed{seed}")
                       for r in got):
            raise Refused(f"run_map_rows:seed{seed}")
        rows += [(r["run_name"], r["run_root"], seed, r["condition"]) for r in got]
    names = [r[0] for r in rows]
    if len(rows) != 27 or len(set(names)) != 27 or set(names) != {f"s519_{p}_seed{s}" for p in PRESETS for s in SEEDS}:
        raise Refused("not_the_27_runs")
    return rows


def targets(run_dir: Path, preset: str, seed: int) -> list[tuple[str, int, str, str, str]]:
    def checkpoint(epoch: int) -> str:
        m = json.loads((Path(run_dir) / "manifests" / f"epoch_{epoch:04d}_complete.json").read_text(encoding="utf-8"))
        value = (m.get("checkpoint") or {}).get("sha256")
        if not (isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)):
            raise Refused(f"checkpoint_hash:epoch{epoch}")
        return value
    out = [(f"{preset}_s{seed:03d}_e{e:02d}", e, checkpoint(e), f"epochs/epoch_{e:04d}/evaluation", "fixed")
           for e in FIXED]
    aux = json.loads((Path(run_dir) / "aux_best.json").read_text(encoding="utf-8"))
    epoch = aux.get("epoch")
    if aux.get("status") != "selected" or type(epoch) is not int or not 1 <= epoch <= cmp.TOTAL_EPOCHS:
        raise Refused("aux_best_not_selected")
    alias = epoch in FIXED
    if aux.get("alias_of_fixed_epoch") is not alias:
        raise Refused("aux_best_alias_flag")
    label = f"{preset}_s{seed:03d}_e{epoch:02d}" + ("" if alias else "_best")
    if aux.get("evaluation_label") != label:
        raise Refused("aux_best_label")
    if not alias:
        out.append((label, epoch, checkpoint(epoch), f"epochs/epoch_{epoch:04d}/evaluation", "aux_best"))
    return out


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _summary(values: list) -> dict:
    vals = [v for v in values if _finite(v)]
    if len(vals) != len(values) or not vals:
        return {"values": values, "mean": None, "sd": None, "min": None, "max": None}
    return {"values": values, "mean": statistics.fmean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else None,
            "min": min(vals), "max": max(vals)}


def tables(comparison: dict) -> dict:
    results = comparison["results"]
    rows, per_condition = [], {}
    for p in PRESETS:
        onsets, aux_epochs, aux_aps = [], [], []
        for s in SEEDS:
            run = results[p][str(s)]
            epochs = {int(k): v for k, v in (run.get("epochs") or {}).items()}
            aps = [epochs.get(e, {}).get("ap") for e in range(1, cmp.TOTAL_EPOCHS + 1)]
            onset = cmp.degradation_onset(aps) if all(_finite(a) for a in aps) else None
            aux = run.get("aux_best") or {}
            rows.append({"condition": p, "seed": s, "complete": bool(run.get("complete")),
                         "ap_fixed": {str(e): epochs.get(e, {}).get("ap") for e in FIXED},
                         "ap_all_epochs_finite": all(_finite(a) for a in aps),
                         "degradation_onset_epoch": onset,
                         "aux_best_epoch": aux.get("epoch"), "aux_best_ap": aux.get("ap"),
                         "aux_best_is_fixed_epoch": aux.get("alias_of_fixed_epoch")})
            onsets.append(onset)
            aux_epochs.append(aux.get("epoch"))
            aux_aps.append(aux.get("ap"))
        per_condition[p] = {"degradation_onset_epochs": onsets,
                            "degradation_observed_seeds": sum(o is not None for o in onsets),
                            "aux_best_epochs": aux_epochs, "aux_best_ap": _summary(aux_aps)}
    return {"schema": SCHEMA, "rows": rows, "per_condition": per_condition,
            "rule": "degradation: validation AP >= 0.005 below the best so far for 3 epochs running, onset = the first "
                    "of the 3 (Policy 6.5); aux best: largest pooled AP over epochs 1-20, earliest on a tie (Policy 6.3)",
            "limits": ["Validation is a development set (18 videos); seeds are not independent patients.",
                       "An onset that was not observed is null, never given a number (Policy 6.5).",
                       "Seed 42 ran M-1 and seeds 100 / 200 ran the geometry memo (user decision, report 313)."]}


def _no_private(value) -> None:
    text = json.dumps(value)
    if "/" in text.replace("6.3", "").replace("6.5", "") and any(m in text for m in ("/mnt", "/home", ".h5")):
        raise Refused("path_like_value")
    if "h5_index" in text or "identity" in text or "per_video" in text:
        raise Refused("video_level_value")


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("view_plan")
    v.add_argument("--sessions-root", required=True)
    v.add_argument("--phase2-session", required=True)
    t = sub.add_parser("targets")
    t.add_argument("--run-dir", required=True)
    t.add_argument("--preset", required=True, choices=PRESETS)
    t.add_argument("--seed", required=True, type=int, choices=SEEDS)
    b = sub.add_parser("tables")
    b.add_argument("--comparison", required=True)
    b.add_argument("--out", required=True)
    a = p.parse_args()
    try:
        if a.cmd == "view_plan":
            for row in view_plan(Path(a.sessions_root), Path(a.phase2_session)):
                print("\t".join(map(str, row)))
        elif a.cmd == "targets":
            for row in targets(Path(a.run_dir), a.preset, a.seed):
                print("\t".join(map(str, row)))
        else:
            out = Path(a.out)
            if out.exists():
                raise Refused("output_exists")
            shared = tables(json.loads(Path(a.comparison).read_text(encoding="utf-8")))
            _no_private(shared)
            out.write_text(json.dumps(shared, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"tables: {len(shared['rows'])} rows")
    except Refused as r:
        print(f"STOP: {r}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"STOP: {type(exc).__name__}", file=sys.stderr)   # no path or text of a private record
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
