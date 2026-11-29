#!/usr/bin/env python3
"""S5-19 seeds 100 and 200 (memo plan 4.2, 5.1; report 355.3 2c, report 356): the gates and run checks of
stage5_s5_19_formal_run.sh, for its two branches. Standard library only. Run from Stage5/. Never imports Stage5 code,
never touches the GPU. Each subcommand prints one JSON line and exits 0 (ok) or 1 (not ok); the extract subcommands
print what the seed-42 extracts print and exit as they do (0 = read, 4 = stopped with a fixed code).

The reading rules and the run checks are the ACCEPTED seed-42 ones (stage5_s5_19_s19_9_extract.py,
stage5_s5_19_s19_9_phase2_extract.py, stage5_s5_19_s19_9_check.py phase1_run, stage5_s5_19_s19_9_phase2_check.py
phase2_run), loaded here by path with their SEED constant set to 100 or 200 on these loaded copies only. Each run is
made as seed 42's were: segment 1 (MODE=new, stop after epoch 1), then segment 2 (MODE=resume, stop after epoch 20),
so its records have the same structure as seed 42's. The baseline of segment 2 is the segment-1 extract of THIS
session (seed 42's was the accepted phase-1 session).

Branches (memo plan 4.2):
  memo        Stage5 = R_B (rb_source_gate), --recompute m1_geometry_memo; the recorded requested.recompute is
              m1_geometry_memo; the R_B records: V1 at R_B, P3 (VB-G1/G2) aggregate, P4 (VB-G3) summary, as accepted
  m1_legacy   Stage5 = 75b794d but the pins (the seed-42 gate), no --recompute (the entry of 75b794d has none);
              requested.recompute is absent (the schema before the mode existed)

  memo_records --v1 F --p3 F --p4 F          the accepted R_B records by fixed hash and content (reports 338, 353, 355)
  seed100_accepted --branch B --sessions-root D
                                             the accepted seed-100 session of this branch (SEED100_ACCEPTED; none yet ->
                                             not ok): D/<session>/run_map.json by hash, nine rows of seed 100
  root --listing F --seed S --branch B       the run root before a seed: none of the seed's nine runs exists; nothing
                                             else than the allowed runs (m1_legacy: seed 42's nine; seed 200: also
                                             seed 100's nine, which must all be there)
  extract1 / extract2 --run-root R --preset P --seed S
                                             the seed-42 extracts with SEED = S
  recompute --run-root R --preset P --seed S the recorded requested.recompute of the run, enumerated
                                             ("m1_geometry_memo", "m1", "absent" or "other"); never a path
  recompute_ok --record F --branch B         memo: m1_geometry_memo; m1_legacy: absent
  phase1_run --extract F --preset P --seed S --approved D --head H --limit-seconds N
                                             the seed-42 phase1_run with SEED = S
  untouched --extract F --baseline F         the run read again is byte for byte its segment-1 extract of this session
  phase2_run --extract F --preset P --seed S --approved D --head H --limit-seconds N --baseline F
                                             the seed-42 phase2_run with SEED = S and this session's segment-1 extract
  budget --used N --remaining-runs N --estimate N --budget N
  run_map_ok --record F --branch B --seed S --revision H --done P...
                                             the saved run map is one ok line with exactly these rows (FORMAL-R2)
  run_map --branch B --seed S --revision H --done P...
                                             the run correspondence rows (memo plan 4.3): seed, condition, branch, mode,
                                             source revision, run root label, run name
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SEEDS = (100, 200)
PRESETS = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")
BRANCHES = {
    "memo": {"recompute": "m1_geometry_memo", "root_label": "s5_19_formal_memo"},
    "m1_legacy": {"recompute": "absent", "root_label": "s5_19_formal"},
}
RB_V1_RUN_ID = "20261124T050845Z"   # report 338: V1 at R_B
RB_V1_SUMMARY_SHA256 = "934fc7cce306bf3102ab305eb7c16374dc20760a8c1e1f39c62d8eee6e980981"
P3_RUN_ID = "20261125T151300Z"      # report 353: the accepted VB-G1/G2 run and aggregate
P3_AGGREGATE_SHA256 = "f2ec17e65802669561039917d5fd2927f75d618458c1ad0bbd152a8f48526858"
P4_RUN_ID = "20261125T160308Z"      # report 355: the accepted VB-G3 run and summary
P4_SUMMARY_SHA256 = "9bd5853dbbe0672adafeb49686991d890b7631f5c0296d4402777075559d4b8c"
# memo plan 4.1 / 5.2: seed 200 only after seed 100 is accepted. Written here, per branch, after that acceptance (the
# session name of seed 100 and the SHA-256 of its run_map.json); until then None and seed 200 is refused.
SEED100_ACCEPTED: dict[str, tuple[str, str] | None] = {
    "memo": ("20261126T155841Z_memo_seed100", "96e523a549552e2ff78cd3bfbdea23b12a20f4ef45181b12532669d7d8fe48ca"),   # 361
    "m1_legacy": None}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _with_seed(seed: int, *, strict: bool = True):
    """The four seed-42 modules, loaded afresh, with SEED = seed on these copies (the files are not changed). Not
    strict (the extracts only): another seed sets SEED = -1, so the extract itself refuses it with its fixed code."""
    if seed not in SEEDS:
        if strict:
            raise ValueError("seed")
        seed = -1
    p1 = _load("s19_9_extract", "stage5_s5_19_s19_9_extract.py")
    p2 = _load("s19_9_phase2_extract", "stage5_s5_19_s19_9_phase2_extract.py")
    c9 = _load("s19_9_check", "stage5_s5_19_s19_9_check.py")
    c10 = _load("s19_9_phase2_check", "stage5_s5_19_s19_9_phase2_check.py")
    for module in (p1, p2, p2.p1, c9, c10, c10.c9):
        module.SEED = seed
    return p1, p2, c9, c10


def run_names(seed: int) -> list[str]:
    return [f"s519_{p}_seed{seed}" for p in PRESETS]


# ---- gates ---------------------------------------------------------------------------------------------------------
def cmd_memo_records(a) -> dict:
    problems = []
    v1, p3, p4 = Path(a.v1), Path(a.p3), Path(a.p4)
    if sha256(v1) != RB_V1_SUMMARY_SHA256 or v1.parent.name != RB_V1_RUN_ID:
        problems.append("v1_at_rb_not_the_accepted_one")
    s = _json(v1)
    if s.get("stage") != "V1" or s.get("run_id") != RB_V1_RUN_ID or s.get("all_required_pass") is not True:
        problems.append("v1_at_rb_content")
    if sha256(p3) != P3_AGGREGATE_SHA256 or p3.parent.name != P3_RUN_ID:
        problems.append("p3_aggregate_not_the_accepted_one")
    g = _json(p3)
    if g.get("status") != "pass" or g.get("problems") != []:
        problems.append("p3_aggregate_content")
    if sha256(p4) != P4_SUMMARY_SHA256 or p4.parent.name != P4_RUN_ID:
        problems.append("p4_summary_not_the_accepted_one")
    s = _json(p4)
    if s.get("status") != "pass" or s.get("run_id") != P4_RUN_ID or s.get("presets_passed") != 9 \
            or s.get("presets_expected") != 9 or s.get("ratio_review") is not False:
        problems.append("p4_summary_content")
    return {"check": "memo_records", "v1": RB_V1_RUN_ID, "p3": P3_RUN_ID, "p4": P4_RUN_ID, "problems": problems}


def cmd_seed100_accepted(a, accepted=None) -> dict:
    where = f"seed100_accepted:{a.branch}"
    fixed = (SEED100_ACCEPTED if accepted is None else accepted).get(a.branch)
    if fixed is None:
        return {"check": where, "problems": ["seed100_not_accepted_yet"]}
    session, digest = fixed
    path = Path(a.sessions_root) / session / "run_map.json"
    problems = [] if path.is_file() and sha256(path) == digest else ["run_map_not_the_accepted_one"]
    rows = (_json(path).get("rows") or []) if path.is_file() else []
    if [(r.get("seed"), r.get("condition"), r.get("branch")) for r in rows] != [(100, p, a.branch) for p in PRESETS]:
        problems.append("not_nine_seed100_rows_of_this_branch")
    return {"check": where, "session": session, "problems": problems}


def cmd_root(a) -> dict:
    where = f"root:{a.branch}:seed{a.seed}"
    if a.branch not in BRANCHES or a.seed not in SEEDS:
        return {"check": where, "problems": ["branch_or_seed"]}
    names = [x for x in Path(a.listing).read_text(encoding="utf-8").splitlines() if x.strip()]
    allowed = set(run_names(42)) if a.branch == "m1_legacy" else set()
    if a.seed == 200:
        allowed |= set(run_names(100))
    problems = [f"exists:{n}" for n in run_names(a.seed) if n in names]
    problems += ["not_allowed_in_the_root"] * any(n not in allowed for n in names if n not in run_names(a.seed))
    if a.branch == "m1_legacy" and not set(run_names(42)) <= set(names):
        problems.append("seed42_runs_not_all_there")
    if a.seed == 200 and not set(run_names(100)) <= set(names):
        problems.append("seed100_runs_not_all_there")
    return {"check": where, "entries": len(names), "problems": problems}


# ---- extracts and run checks ---------------------------------------------------------------------------------------
def extract(module, a) -> int:
    return module.main(["--run-root", a.run_root, "--preset", a.preset, "--seed", a.seed])


def cmd_recompute(a) -> dict:
    p1, _p2, _c9, _c10 = _with_seed(a.seed)
    run = p1.Run(Path(a.run_root), f"s519_{a.preset}_seed{a.seed}")
    try:
        meta = run.json("run.json", "run_json_unreadable")
    except p1.Stop as stop:
        return {"check": "recompute", "problems": [f"stopped:{stop.code}"]}
    base = meta.get("base") if isinstance(meta, dict) and isinstance(meta.get("base"), dict) else {}
    requested = base.get("requested") if isinstance(base.get("requested"), dict) else None
    if requested is None:
        return {"check": "recompute", "problems": ["requested_missing"]}
    value = requested.get("recompute", None) if "recompute" in requested else "absent"
    if value not in ("m1_geometry_memo", "m1", "absent"):
        value = "other"
    return {"check": "recompute", "preset": a.preset, "seed": a.seed, "recompute": value, "problems": []}


def cmd_recompute_ok(a) -> dict:
    lines = [x for x in Path(a.record).read_text().splitlines() if x.strip()]
    rec = json.loads(lines[0]) if len(lines) == 1 else {}
    want = BRANCHES.get(a.branch, {}).get("recompute")
    problems = [] if rec.get("ok") is True and want is not None and rec.get("recompute") == want \
        else [f"recompute_not_{want}"]
    return {"check": f"recompute_ok:{a.branch}", "recompute": rec.get("recompute"), "problems": problems}


def cmd_phase1_run(a) -> dict:
    _p1, _p2, c9, _c10 = _with_seed(a.seed)
    return c9.cmd_phase1_run(a)


def cmd_untouched(a) -> dict:
    same = Path(a.extract).read_bytes() == Path(a.baseline).read_bytes()
    return {"check": "untouched", "problems": [] if same else ["run_differs_from_its_segment1_extract"]}


def cmd_phase2_run(a) -> dict:
    _p1, _p2, _c9, c10 = _with_seed(a.seed)
    baseline = Path(a.baseline)

    def this_session(_session, preset):   # replaces the accepted seed-42 phase-1 session (this session's segment 1)
        base = c10._one_json(baseline)
        if preset != a.preset or not isinstance(base, dict) or base.get("status") != "epoch_1_complete":
            return None, ["segment1_extract_not_complete"]
        return base, []
    c10._baseline = this_session
    return c10.cmd_phase2_run(argparse.Namespace(extract=a.extract, preset=a.preset, approved=a.approved,
                                                 head=a.head, limit_seconds=a.limit_seconds, session=str(baseline)))


def cmd_budget(a) -> dict:
    _p1, _p2, _c9, c10 = _with_seed(100)
    return c10.cmd_budget(a)


def cmd_run_map(a) -> dict:
    problems = [] if a.branch in BRANCHES and a.seed in SEEDS and all(p in PRESETS for p in a.done) else ["arguments"]
    rows = [{"seed": a.seed, "condition": p, "branch": a.branch,
             "recompute": BRANCHES.get(a.branch, {}).get("recompute"), "source_revision": a.revision,
             "run_root": BRANCHES.get(a.branch, {}).get("root_label"), "run_name": f"s519_{p}_seed{a.seed}"}
            for p in a.done]
    return {"check": "run_map", "rows": rows, "problems": problems}


def cmd_run_map_ok(a) -> dict:
    lines = [x for x in Path(a.record).read_text(encoding="utf-8").splitlines() if x.strip()]
    try:
        saved = json.loads(lines[0]) if len(lines) == 1 else None
    except ValueError:
        saved = None
    want = cmd_run_map(a)
    ok = isinstance(saved, dict) and saved.get("ok") is True and saved.get("problems") == [] and not want["problems"] \
        and saved.get("rows") == want["rows"] and saved.get("check") == "run_map"
    return {"check": "run_map_ok", "rows": len(want["rows"]), "problems": [] if ok else ["run_map_not_as_expected"]}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("memo_records")
    for name in ("--v1", "--p3", "--p4"):
        m.add_argument(name, required=True)
    k = sub.add_parser("seed100_accepted")
    k.add_argument("--branch", required=True)
    k.add_argument("--sessions-root", required=True)
    r = sub.add_parser("root")
    r.add_argument("--listing", required=True)
    r.add_argument("--seed", required=True, type=int)
    r.add_argument("--branch", required=True)
    for name in ("extract1", "extract2"):   # as the seed-42 extracts: any value reaches them and they refuse it
        e = sub.add_parser(name)
        e.add_argument("--run-root", default="")
        e.add_argument("--preset", default="")
        e.add_argument("--seed", default="")
    e = sub.add_parser("recompute")
    e.add_argument("--run-root", required=True)
    e.add_argument("--preset", required=True, choices=PRESETS)
    e.add_argument("--seed", required=True, type=int, choices=SEEDS)
    k = sub.add_parser("recompute_ok")
    k.add_argument("--record", required=True)
    k.add_argument("--branch", required=True)
    for name in ("phase1_run", "phase2_run"):
        q = sub.add_parser(name)
        for arg in ("--extract", "--preset", "--approved", "--head"):
            q.add_argument(arg, required=True)
        q.add_argument("--seed", required=True, type=int, choices=SEEDS)
        q.add_argument("--limit-seconds", required=True, type=int)
        if name == "phase2_run":
            q.add_argument("--baseline", required=True)
    u = sub.add_parser("untouched")
    u.add_argument("--extract", required=True)
    u.add_argument("--baseline", required=True)
    b = sub.add_parser("budget")
    for name in ("--used", "--remaining-runs", "--estimate", "--budget"):
        b.add_argument(name, required=True, type=int)
    for name in ("run_map", "run_map_ok"):
        j = sub.add_parser(name)
        if name == "run_map_ok":
            j.add_argument("--record", required=True)
        j.add_argument("--branch", required=True)
        j.add_argument("--seed", required=True, type=int)
        j.add_argument("--revision", required=True)
        j.add_argument("--done", nargs="*", default=[])
    a = p.parse_args()
    if a.cmd in ("extract1", "extract2"):
        seed = int(a.seed) if a.seed.isdigit() else -1
        p1, p2, _c9, _c10 = _with_seed(seed, strict=False)
        return extract(p1 if a.cmd == "extract1" else p2, a)
    run = {"memo_records": cmd_memo_records, "seed100_accepted": cmd_seed100_accepted, "root": cmd_root, "recompute": cmd_recompute,
           "recompute_ok": cmd_recompute_ok, "phase1_run": cmd_phase1_run, "untouched": cmd_untouched,
           "phase2_run": cmd_phase2_run, "budget": cmd_budget, "run_map": cmd_run_map, "run_map_ok": cmd_run_map_ok}
    try:
        with redirect_stdout(io.StringIO()):   # nothing of a loaded module is printed but the one result line
            out = run[a.cmd](a)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration) as exc:
        out = {"check": a.cmd, "problems": [f"exception:{type(exc).__name__}"]}
    out["ok"] = not out["problems"]
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
