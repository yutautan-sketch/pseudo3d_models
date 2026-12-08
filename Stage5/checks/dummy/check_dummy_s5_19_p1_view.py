from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import analyze_stage5_s5_19_p1 as cli  # noqa: E402
import view_stage5_s5_19_p1 as viewer  # noqa: E402
from stage5.s519p1 import review as rv  # noqa: E402
from stage5.s519p1 import shared_schema as ss  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 synthetic checks of the visual review (viewer spec v2 9.2; report 19.3). Synthetic data only, in a
# temporary directory that is removed. No window is opened; [10] renders off screen if pyvista is importable.
#
#   [1] coordinates: the common transform on a known layout; zero range; non-finite stops; A / B share one array
#   [2] point order: prepare-view through the existing NPZ checks (a permuted / short NPZ stops, CLI world)
#   [3] layers: stage 1 has no GT and no annotation-dependent layer; stage 2 has GT, overlay, ignore layers
#   [4] fairness: A / B one style; the background never hides a positive point (offscreen, [10])
#   [5] blinding: no condition, seed, epoch, alias or path in the pair files, the manifest or the viewer source
#   [6] view data checks: hash, dtype, shape, extra array, non-finite and 0/1 masks stop before drawing
#   [7] log: stage order, resume after stage 1 / between stage 1 and gt_reveal / during stage 2 never returns to
#       GT hidden; q1 correction is a separate record; lock; fsync failure stops before GT; a cut-off tail stops and
#       is recovered with the original kept; broken chain, duplicate, missing, reversed, other plan / manifest /
#       version, blank answer, session mismatch are refused
#   [8] findings and unblind (CLI world): incomplete refused; fixed files 0400 with printed hashes; unblind
#       refuses wrong hashes, an edited table, another plan's sidecar; outcomes recounted independently
#   [9] shared output: the unblind schema passes; extra keys, a pair id, counts that do not add up are refused
#  [10] offscreen render (pyvista): actor names per stage, one A / B style, a positive visible over the background
#  [11] static: the viewer imports no network module and no Stage5 module
# Run on the real machine (Policy 6.2).
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def raises(fn, exc, label: str) -> None:
    try:
        fn()
    except exc:
        check(True, label)
        return
    except Exception as error:  # noqa: BLE001
        check(False, f"{label} (raised {error.__class__.__name__}: {error})")
        return
    check(False, f"{label} (no error)")


def synthetic_arrays(n: int = 600, frames: int = 20, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(n, 3)) * np.array([5.0, 3.0, 1.0]) + np.array([100.0, -20.0, 7.0])
    frame = np.sort(rng.integers(0, frames, size=n))
    label = rng.choice([-1, 0, 1], size=n, p=[0.1, 0.7, 0.2])
    valid = label != -1
    gt = valid & (label == 1)
    a = (gt & (rng.random(n) > 0.3)) | (rng.random(n) < 0.03)
    b = (gt & (rng.random(n) > 0.1)) | (rng.random(n) < 0.05)
    transform = rv.video_transform(points)
    return rv.pair_arrays(points, frame, gt, valid, a, b, transform)


def make_view(root: Path, n_pairs: int = 3, plan_sha: str = "1" * 64) -> Path:
    view = root / "view"
    view.mkdir(mode=0o700, parents=True)
    entries = [rv.write_pair(view, f"pair_{i:03d}", synthetic_arrays(seed=i)) for i in range(1, n_pairs + 1)]
    rv.write_exclusive(view / viewer.MANIFEST_NAME, rv.manifest_bytes(plan_sha, entries))
    return view


class Script:
    """Scripted answers; `fail_at` raises KeyboardInterrupt at the n-th prompt (a crash at that point)."""

    def __init__(self, *, choice="A", correction_for=(), fail_at=None):
        self.choice, self.correction_for, self.fail_at = choice, set(correction_for), fail_at
        self.prompts: list[str] = []
        self.current = None

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.fail_at is not None and len(self.prompts) == self.fail_at:
            raise KeyboardInterrupt
        if prompt.startswith("A: femur"):
            return "possible"
        if prompt.startswith("B: femur"):
            return "difficult"
        if prompt.startswith("GT itself"):
            return "no"
        if prompt.startswith("note"):
            return "synthetic note"
        if prompt.startswith("correct q1"):
            return "B" if self.current in self.correction_for else "no"
        if prompt.startswith("reason"):
            return "seen GT"
        return self.choice


class Shows:
    def __init__(self, script: Script | None = None):
        self.calls: list[tuple[str, int]] = []
        self.script = script

    def __call__(self, arrays, *, stage, title, camera):
        display_id = title.split(" ")[0]
        self.calls.append((display_id, stage))
        if self.script is not None:
            self.script.current = display_id
        return ("camera", display_id) if stage == 1 else None


def open_log(log_dir: Path, view: Path) -> viewer.FindingsLog:
    viewer.private_log_dir(log_dir)                  # as main() does before the log is opened
    manifest, digest = viewer.verify_view_dir(view)
    return viewer.FindingsLog(log_dir, plan_sha256=manifest["plan_sha256"], manifest_sha256=digest)


def session(log_dir: Path, view: Path, script: Script, shows: Shows, max_pairs=None) -> int:
    manifest, _ = viewer.verify_view_dir(view)
    log = open_log(log_dir, view)
    log.append("session_start", None)
    try:
        return viewer.run_pairs(view, log, manifest, show=shows, ask=script, say=lambda _m: None,
                                max_pairs=max_pairs)
    except KeyboardInterrupt:
        return -1


# ----------------------------------------------------------------------------
# [1] [3] [5] [6]
# ----------------------------------------------------------------------------


def test_arrays(root: Path) -> None:
    points = np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0], [2.0, 1.0, 0.5]])
    t = rv.video_transform(points)
    check(t["centre"] == [2.0, 1.0, 0.5] and t["scale"] == 0.25 and not t["zero_range"], "[1] transform on a known layout")
    arrays = rv.pair_arrays(points, np.array([0, 1, 2]), np.array([1, 0, 0]), np.array([1, 1, 0]),
                            np.array([1, 1, 0]), np.array([0, 1, 1]), t)
    check(np.allclose(arrays["xyz"], [[-0.5, -0.25, -0.125], [0.5, 0.25, 0.125], [0.0, 0.0, 0.0]]),
          "[1] transformed coordinates equal the formula")
    check(arrays["a"].tolist() == [1, 1, 0] and arrays["b"].tolist() == [0, 1, 1] and "xyz" in arrays
          and set(arrays) == set(viewer.PAIR_ARRAYS), "[1] A / B masks on one shared coordinate array")
    same = rv.video_transform(np.ones((4, 3)))
    check(same["scale"] == 1.0 and same["zero_range"], "[1] zero range: scale 1, recorded")
    raises(lambda: rv.video_transform(np.array([[0.0, np.nan, 0.0]])), rv.ReviewError, "[1] non-finite stops")
    raises(lambda: rv.pair_arrays(points, np.array([0, 1, 2]), np.array([1, 0]), np.array([1, 1, 0]),
                                  np.array([1, 1, 0]), np.array([0, 1, 1]), t), rv.ReviewError,
           "[2] a mask of another length stops")
    check(viewer.BYTES_PER_POINT == 20, "[V4] bytes per point from the fixed dtypes (xyz 12, frame 4, 4 masks)")

    # [3] layers
    a = synthetic_arrays(seed=5)
    flags = {"background": True, "gt_overlay": True, "ignore": True}
    stage1 = viewer.layer_masks(a, 1, 0, 100, flags)
    check(not any("gt" in name or "ignore" in name for _p, name, _s, _m in stage1),
          "[3] stage 1: no GT, overlay or ignore layer even with the flags on")
    other = dict(a, gt=np.zeros_like(a["gt"]), valid=np.ones_like(a["valid"]))
    check(all(np.array_equal(m1, m2) for (_, _, _, m1), (_, _, _, m2)
              in zip(stage1, viewer.layer_masks(other, 1, 0, 100, flags))),
          "[3] stage 1 layers do not depend on the annotation")
    stage2 = {name: m for _p, name, _s, m in viewer.layer_masks(a, 2, 0, 100, flags)}
    gt, valid = a["gt"].astype(bool), a["valid"].astype(bool)
    check(np.array_equal(stage2["gt_0"], gt) and np.array_equal(stage2["gt_overlay_1"], gt)
          and np.array_equal(stage2["prediction_1"], a["a"].astype(bool) & valid)
          and np.array_equal(stage2["prediction_ignore_2"], a["b"].astype(bool) & ~valid),
          "[3] stage 2 layer point sets (GT, overlay, valid / ignore predictions)")
    narrow = {name: m for _p, name, _s, m in viewer.layer_masks(a, 2, 3, 5, flags)}
    check(np.array_equal(narrow["gt_0"], gt & (a["frame"] >= 3) & (a["frame"] <= 5)), "[3] frame range applies")
    check(viewer.STYLE["prediction"] == {"color": "orangered", "opacity": 1.0, "point_size": 5}
          and all(s == "prediction" for _p, n, s, _m in stage1 if n.startswith("prediction_")),
          "[4] one prediction style for A and B")

    # [5] [6] view data
    view = make_view(root / "v6")
    manifest, digest = viewer.verify_view_dir(view)
    check(manifest["n_pairs"] == 3 and digest == file_sha256(view / viewer.MANIFEST_NAME), "[6] view data verified")
    for path in view.iterdir():
        check(stat.S_IMODE(path.stat().st_mode) == 0o600, f"[6] {path.name} 0600")
    text = (view / viewer.MANIFEST_NAME).read_text(encoding="utf-8")
    check(not re.search(r"C0|C1-1|seed|epoch|validation_\d|train_core|/", text.replace('"/"', "")),
          "[5] the manifest names no condition, seed, epoch, alias or path")
    with np.load(view / "pair_001.npz") as payload:
        check(sorted(payload.files) == sorted(viewer.PAIR_ARRAYS), "[5] a pair file holds only the six arrays")

    def tampered(name: str, mutate) -> None:
        target = root / f"v6_{name}"
        copy = make_view(target)
        mutate(copy)
        raises(lambda: viewer.verify_view_dir(copy), viewer.ViewerStop, f"[6] {name} stops before drawing")

    def rewrite(copy: Path, change) -> None:
        with np.load(copy / "pair_002.npz") as payload:
            arrays = {k: payload[k] for k in payload.files}
        change(arrays)
        (copy / "pair_002.npz").unlink()
        manifest = json.loads((copy / viewer.MANIFEST_NAME).read_text(encoding="utf-8"))
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        (copy / "pair_002.npz").write_bytes(buffer.getvalue())
        manifest["pairs"][1]["sha256"] = file_sha256(copy / "pair_002.npz")
        (copy / viewer.MANIFEST_NAME).unlink()
        (copy / viewer.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    tampered("hash", lambda c: (c / "pair_003.npz").write_bytes((c / "pair_003.npz").read_bytes()[:-3] + b"xyz"))
    tampered("dtype", lambda c: rewrite(c, lambda a: a.update(xyz=a["xyz"].astype(np.float64))))
    tampered("shape", lambda c: rewrite(c, lambda a: a.update(a=a["a"][:-1])))
    tampered("extra array", lambda c: rewrite(c, lambda a: a.update(name=np.zeros(1))))
    tampered("non-finite", lambda c: rewrite(c, lambda a: a["xyz"].__setitem__((0, 0), np.inf)))
    tampered("mask value", lambda c: rewrite(c, lambda a: a["b"].__setitem__(0, 2)))
    tampered("missing file", lambda c: (c / "pair_001.npz").unlink())


# ----------------------------------------------------------------------------
# [7] log, stages, resume, lock, recovery
# ----------------------------------------------------------------------------


def kinds(log_dir: Path) -> list[tuple[str, str | None]]:
    records, _, _ = viewer.parse_log(log_dir / viewer.LOG_NAME)
    return [(r["kind"], r["display_id"]) for r in records]


def test_log(root: Path) -> None:
    view = make_view(root / "v7")
    ids = ["pair_001", "pair_002", "pair_003"]
    # a complete run with a q1 correction
    logs = root / "logs_full"
    script = Script(correction_for={"pair_002"})
    shows = Shows(script)
    check(session(logs, view, script, shows) == 3, "[7] three pairs completed")
    check(shows.calls == [(i, s) for i in ids for s in (1, 2)], "[7] each pair: stage 1 window, then stage 2")
    seq = [k for k in kinds(logs) if k[1] is not None]
    check(seq[:3] == [("stage1", "pair_001"), ("gt_reveal", "pair_001"), ("stage2", "pair_001")]
          and ("q1_correction", "pair_002") in seq, "[7] stage1 -> gt_reveal -> stage2; correction apart")
    records, _, _ = viewer.parse_log(logs / viewer.LOG_NAME)
    first = next(r for r in records if r["kind"] == "stage1" and r["display_id"] == "pair_002")
    check(first["answers"]["q1_presence_position"] == "A", "[7] the stage-1 q1 answer is kept after a correction")
    check(stat.S_IMODE((logs / viewer.LOG_NAME).stat().st_mode) == 0o600, "[7] log 0600")
    check(viewer.progress(records, ids)["done"] == 3, "[7] progress done 3")
    t = viewer.timing(records)
    check(t["pairs_timed"] == 3 and t["median_seconds"] is not None and t["total_seconds"] >= 0,
          "[7] timing summary (numbers only)")
    synthetic = root / "synthetic_view"
    digest = viewer.make_synthetic(synthetic, 2, 1000)
    manifest_s, digest_s = viewer.verify_view_dir(synthetic)
    check(digest == digest_s and manifest_s["plan_sha256"] == viewer.SYNTHETIC_PLAN and manifest_s["n_pairs"] == 2,
          "[7] synthetic view data for the operation check passes the viewer checks (marked as not a plan)")

    # crash in the stage-2 questions -> resume at stage 2, never stage 1
    logs = root / "logs_crash2"
    prompts_stage1 = len(viewer.STAGE1_FIELDS)
    check(session(logs, view, Script(fail_at=prompts_stage1 + 2), Shows()) == -1, "[7] crash during stage 2")
    check(kinds(logs)[-1] == ("window_close", None) and ("gt_reveal", "pair_001") in kinds(logs), "[7] crash state")
    shows = Shows()
    session(logs, view, Script(), shows)
    check(shows.calls[0] == ("pair_001", 2), "[7] resume after GT was shown starts at stage 2")

    # crash in the stage-1 questions -> nothing saved, stage 1 again (GT never shown)
    logs = root / "logs_crash1"
    shows = Shows()
    session(logs, view, Script(fail_at=2), shows)
    check(shows.calls == [("pair_001", 1)] and ("stage1", "pair_001") not in kinds(logs),
          "[7] crash in stage-1 questions: nothing saved, GT not shown")
    shows = Shows()
    session(logs, view, Script(), shows, max_pairs=1)
    check(shows.calls == [("pair_001", 1), ("pair_001", 2)], "[7] resume repeats stage 1 only if it was not saved")

    # stage 1 saved but stopped before gt_reveal (e.g. power loss): resume reveals and goes to stage 2
    logs = root / "logs_crash_reveal"
    log = open_log(logs, view)
    log.append("session_start", None)
    log.append("stage1", "pair_001", {"q1_presence_position": "B", "a_localizable": "possible",
                                      "b_localizable": "possible"})
    shows = Shows()
    session(logs, view, Script(), shows, max_pairs=1)
    check(shows.calls == [("pair_001", 2)] and kinds(logs)[3] == ("gt_reveal", "pair_001"),
          "[7] stage 1 saved, gt_reveal missing: resume writes gt_reveal, then stage 2")

    # fsync failure while saving stage 1: stop before GT
    logs = root / "logs_fsync"
    shows = Shows()
    original = viewer.os.fsync
    calls = {"n": 0}

    def failing(fd):
        calls["n"] += 1
        if calls["n"] == 4:                       # session_start, window_open, window_close, stage1
            raise OSError("synthetic fsync failure")
        return original(fd)
    viewer.os.fsync = failing
    try:
        raises(lambda: session(logs, view, Script(), shows), OSError, "[7] an fsync failure stops the viewer")
    finally:
        viewer.os.fsync = original
    check(shows.calls == [("pair_001", 1)], "[7] after an fsync failure GT is not shown")

    # cut-off tail: stop, then recovery keeps the original
    logs = root / "logs_tail"
    session(logs, view, Script(), Shows(), max_pairs=1)
    path = logs / viewer.LOG_NAME
    before = path.read_bytes()
    with open(path, "ab") as handle:
        handle.write(b'{"kind":"stage1","display_id":"pair_0')
    raises(lambda: open_log(logs, view), viewer.ViewerStop, "[7] a cut-off tail stops the viewer")
    result = viewer.recover_tail(logs)
    kept = logs / result["kept_as"]
    check(path.read_bytes() == before and kept.is_file() and kept.read_bytes().startswith(before)
          and stat.S_IMODE(kept.stat().st_mode) == 0o600, "[7] recovery keeps the original and the complete lines")
    raises(lambda: viewer.recover_tail(logs), viewer.ViewerStop, "[7] recovery refuses a log without a cut-off tail")

    # refusals of a damaged log
    base = (root / "logs_full" / viewer.LOG_NAME).read_bytes().split(b"\n")[:-1]
    manifest, digest = viewer.verify_view_dir(view)

    def refused(lines: list[bytes], label: str) -> None:
        target = root / f"bad_{len(FAILURES)}_{CHECKS}"
        target.mkdir()
        (target / viewer.LOG_NAME).write_bytes(b"\n".join(lines) + b"\n")
        raises(lambda: viewer.FindingsLog(target, plan_sha256=manifest["plan_sha256"], manifest_sha256=digest)
               and viewer.pair_states(viewer.parse_log(target / viewer.LOG_NAME)[0], ids), viewer.ViewerStop,
               f"[7] {label}")

    def rechain(records: list[dict]) -> list[bytes]:
        prev, out = viewer.GENESIS, []
        for r in records:
            r = dict(r, prev_sha256=prev)
            line = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            out.append(line)
            prev = viewer.line_sha256(line)
        return out

    recs = [json.loads(x) for x in base]
    refused(base[:3] + base[4:], "a removed line breaks the chain")
    i = next(k for k, r in enumerate(recs) if r["kind"] == "stage1")
    changed = dict(recs[i], answers=dict(recs[i]["answers"], q1_presence_position="B"))
    refused(base[:i] + [json.dumps(changed, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()]
            + base[i + 1:], "an edited answer breaks the chain")
    dup = recs[:i + 1] + [recs[i]] + recs[i + 1:]
    refused(rechain(dup), "a duplicate stage 1 (re-chained)")
    j = next(k for k, r in enumerate(recs) if r["kind"] == "gt_reveal")
    refused(rechain(recs[:j] + recs[j + 1:]), "stage 2 without gt_reveal (re-chained)")
    rev = recs[:]
    rev[i], rev[j] = rev[j], rev[i]
    refused(rechain(rev), "gt_reveal before stage 1 (re-chained)")
    refused(rechain([dict(r, plan_sha256="2" * 64) for r in recs]), "another plan hash")
    refused(rechain([dict(r, manifest_sha256="3" * 64) for r in recs]), "another manifest hash")
    refused(rechain([dict(r, viewer_version="other") for r in recs]), "another viewer version")
    refused(rechain([dict(r, answers=dict(r["answers"], q1_presence_position="")) if r["kind"] == "stage1" else r
                     for r in recs]), "a blank answer (blank is not undecidable)")
    refused(rechain([dict(r, display_id="pair_999") if r["kind"] == "stage1" else r for r in recs]),
            "a display id outside the plan")
    refused(rechain([dict(r, session=2) if r["kind"] == "stage2" else r for r in recs]), "a record outside its session")
    refused(rechain([dict(r, answers={"q1_corrected": "B", "q1_correction_reason": " "})
                     if r["kind"] == "q1_correction" else r for r in recs]), "a correction without a reason")

    # lock
    lock = viewer.acquire_lock(root / "logs_full")
    raises(lambda: viewer.acquire_lock(root / "logs_full"), viewer.ViewerStop, "[7] a second viewer is refused")
    check(stat.S_IMODE(lock.stat().st_mode) == 0o600, "[7] lock 0600")
    lock.unlink()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = viewer.main(["--view_dir", str(view), "--log_dir", str(root / "logs_full"), "--status"])
    check(code == 0, "[7] --status")


# ----------------------------------------------------------------------------
# [2] [8] [9] CLI world: prepare-view, findings, unblind
# ----------------------------------------------------------------------------


def test_cli(root: Path) -> None:
    from checks.dummy import check_dummy_s5_19_p1_cli as world_cli
    from checks.dummy import check_dummy_geometry_cli_guard as base

    (root / "world").mkdir()
    world = base.World(root / "world")
    runs = world_cli.Runs(root, world)
    out = root / "private"
    run = world_cli.run
    code, stdout, err = run(runs.args("decompose", out, root / "shared" / "decompose.json"))
    check(code == 0, f"[8] decompose for the review: {err.strip()}")
    digest = world_cli.printed(stdout, "decompose_record_sha256")
    code, stdout, _ = run(["sample", "--decompose_record", str(out / cli.PRIVATE_NAME["decompose"]),
                           "--decompose_record_sha256", digest, "--private_out_dir", str(out),
                           "--shared_json", str(root / "shared" / "sample.json")])
    sample = out / cli.PRIVATE_NAME["sample"]
    sample_sha = file_sha256(sample)
    plan = json.loads(sample.read_text(encoding="utf-8"))["plan"]

    def prepare(dest: Path, *extra: str, plan_sha: str | None = None) -> tuple[int, str, str]:
        argv = runs.args("prepare-view", dest, root / "unused.json")
        argv = argv[:argv.index("--shared_json")]
        return run(argv + ["--sample_record", str(sample), "--sample_record_sha256", sample_sha,
                           "--expected_plan_sha256", plan_sha or plan["plan_sha256"], *extra])

    code, _o, err = prepare(root / "pv_full", "--require_full_plan")
    check(code == 2 and not (root / "pv_full" / cli.VIEW_DIR).exists(), "[8] a plan with a shortfall is refused")
    code, _o, err = prepare(root / "pv_plan", plan_sha="4" * 64)
    check(code == 2 and not (root / "pv_plan" / cli.VIEW_DIR).exists(), "[8] another plan hash is refused")
    code, _o, _e = prepare(root / "pv_budget", "--private_budget_bytes", "1000")
    check(code == 2 and not (root / "pv_budget" / cli.VIEW_DIR).exists(), "[V4] over the private budget: nothing written")
    pv_dir = root / "pv"
    code, stdout, err = prepare(pv_dir)
    check(code == 0, f"[8] prepare-view exit {code}: {err.strip()}")
    manifest_sha = world_cli.printed(stdout, "view_manifest_sha256")
    view = pv_dir / cli.VIEW_DIR
    check(manifest_sha == file_sha256(view / viewer.MANIFEST_NAME) and len(list(view.glob("pair_*.npz"))) == 27,
          "[8] 27 pair files and the manifest hash")
    check(not contains_video_identity(stdout + err) and str(root) not in stdout + err
          and not re.search(r"validation_\d{2}", stdout), "[5] prepare-view prints no identity, alias or path")
    manifest_text = (view / viewer.MANIFEST_NAME).read_text(encoding="utf-8")
    check(not re.search(r"C0|C1-1|validation_\d{2}|_s\d{3}_e\d{2}|seed|epoch", manifest_text)
          and not contains_video_identity(manifest_text) and str(root) not in manifest_text,
          "[5] the manifest names no condition, seed, epoch, alias, identity or path")
    names = set()
    for p in view.glob("pair_*.npz"):
        with np.load(p) as payload:
            names |= set(payload.files)
    check(names == set(viewer.PAIR_ARRAYS), "[5] the pair files hold only the fixed arrays")
    prepare_record = json.loads((pv_dir / cli.PRIVATE_NAME["prepare_view"]).read_text(encoding="utf-8"))
    # [2] the A / B masks are the saved predictions of the assigned conditions
    for pair in plan["pairs"]:
        entry = prepare_record["pairs"][pair["display_id"]]
        check(entry["A"] == pair["A"] and entry["labels"][pair["A"]].startswith(pair["A"] + "_s"),
              f"[2] {pair['display_id']}: the private record maps A to the plan's condition")
    check(prepare_record["view_manifest_sha256"] == manifest_sha and len(prepare_record["transforms"]) == 3,
          "[1] one transform per video in the private record")

    # [2] a permuted point order in a saved NPZ stops prepare-view (the existing NPZ checks)
    npz = next(p for p in runs.roots["m1"].rglob("predictions/validation/*.npz") if "epoch_0005" in str(p))
    original, mode = npz.read_bytes(), stat.S_IMODE(npz.stat().st_mode)
    os.chmod(npz, 0o600)                             # the synthetic writer may leave it read-only
    with np.load(npz) as payload:
        arrays = {k: payload[k] for k in payload.files}
    arrays["point_indices"] = arrays["point_indices"][::-1].copy()
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    npz.write_bytes(buffer.getvalue())
    code, _o, _e = prepare(root / "pv_perm")
    check(code == 2, "[2] a permuted point order in a saved NPZ stops")
    npz.write_bytes(original)
    os.chmod(npz, mode)

    # viewer session on the synthetic view (scripted), then findings
    manifest, _ = viewer.verify_view_dir(view)
    ids = [p["display_id"] for p in manifest["pairs"]]
    logs = root / "mac_logs"
    script = Script(choice="A", correction_for={ids[0]})
    session(logs, view, script, Shows(script), max_pairs=5)
    log_path = logs / viewer.LOG_NAME

    def findings(dest: Path, log: Path, log_sha: str | None = None) -> tuple[int, str, str]:
        return run(["findings", "--sample_record", str(sample), "--sample_record_sha256", sample_sha,
                    "--view_manifest", str(view / viewer.MANIFEST_NAME), "--view_manifest_sha256", manifest_sha,
                    "--findings_log", str(log), "--findings_log_sha256", log_sha or file_sha256(log),
                    "--private_out_dir", str(dest)])

    code, stdout, _e = findings(root / "f_incomplete", log_path)
    check(code == 2 and not (root / "f_incomplete" / "findings_final.csv").exists(),
          "[8] incomplete findings are not fixed")
    session(logs, view, script, Shows(script))
    code, _o, _e = findings(root / "f_wrong_hash", log_path, log_sha="5" * 64)
    check(code == 2, "[8] a log that differs from the hash taken on the viewing machine stops")
    fdir = root / "findings"
    code, stdout, err = findings(fdir, log_path)
    check(code == 0, f"[8] findings exit {code}: {err.strip()}")
    hashes = {k: world_cli.printed(stdout, f"findings_{k}_sha256") for k in ("csv", "meta", "log")}
    for name in cli.FINDINGS_FILES:
        check(stat.S_IMODE((fdir / name).stat().st_mode) == 0o400, f"[8] {name} 0400")
    check(hashes["csv"] == file_sha256(fdir / "findings_final.csv") and hashes["log"] == file_sha256(log_path),
          "[8] printed hashes")
    meta = json.loads((fdir / "findings_meta.json").read_text(encoding="utf-8"))
    check(meta["n_q1_corrections"] == 1 and meta["plan_sha256"] == plan["plan_sha256"]
          and meta["manifest_sha256"] == manifest_sha and meta["csv_sha256"] == hashes["csv"],
          "[8] the sidecar binds plan, manifest, log and table")
    code, _o, _e = findings(fdir, log_path)
    check(code == 2, "[8] fixed findings are not overwritten")

    def unblind(folder: Path, dest: Path, shared: Path, h: dict, manifest_sha_: str = manifest_sha):
        return run(["unblind", "--sample_record", str(sample), "--sample_record_sha256", sample_sha,
                    "--view_manifest", str(view / viewer.MANIFEST_NAME), "--view_manifest_sha256", manifest_sha_,
                    "--findings_dir", str(folder), "--findings_csv_sha256", h["csv"],
                    "--findings_meta_sha256", h["meta"], "--findings_log_sha256", h["log"],
                    "--private_out_dir", str(dest), "--shared_json", str(shared)])

    code, _o, _e = unblind(fdir, root / "u_bad", root / "u_bad.json", dict(hashes, csv="6" * 64))
    check(code == 2 and not (root / "u_bad.json").exists(), "[8] unblind refuses a wrong table hash")
    edited = root / "findings_edited"
    edited.mkdir()
    for name in cli.FINDINGS_FILES:
        (edited / name).write_bytes((fdir / name).read_bytes())
    text = (edited / "findings_final.csv").read_text(encoding="utf-8").replace(",A,", ",B,", 1)
    (edited / "findings_final.csv").write_text(text, encoding="utf-8")
    meta_e = json.loads((edited / "findings_meta.json").read_text(encoding="utf-8"))
    meta_e["csv_sha256"] = file_sha256(edited / "findings_final.csv")
    (edited / "findings_meta.json").write_text(json.dumps(meta_e), encoding="utf-8")
    code, _o, _e = unblind(edited, root / "u_edit", root / "u_edit.json",
                           dict(hashes, csv=meta_e["csv_sha256"], meta=file_sha256(edited / "findings_meta.json")))
    check(code == 2 and not (root / "u_edit.json").exists(), "[8] unblind refuses a table not derived from the log")
    other = root / "findings_other"
    other.mkdir()
    for name in cli.FINDINGS_FILES:
        (other / name).write_bytes((fdir / name).read_bytes())
    meta_o = dict(meta, plan_sha256="7" * 64)
    (other / "findings_meta.json").write_text(json.dumps(meta_o), encoding="utf-8")
    code, _o, _e = unblind(other, root / "u_other", root / "u_other.json",
                           dict(hashes, meta=file_sha256(other / "findings_meta.json")))
    check(code == 2 and not (root / "u_other.json").exists(), "[8] unblind refuses a sidecar of another plan")
    shared_path = root / "shared" / "unblind.json"
    code, stdout, err = unblind(fdir, root / "unblind", shared_path, hashes)
    check(code == 0, f"[8] unblind exit {code}: {err.strip()}")
    shared = json.loads(shared_path.read_text(encoding="utf-8"))
    # independent recount: every q answered "A" -> the A condition is better; a = possible, b = difficult
    for group, epoch in (("epoch_05", 5), ("epoch_10", 10), ("epoch_20", 20)):
        members = [p for p in plan["pairs"] if p["epoch"] == epoch]
        a_c0 = sum(1 for p in members if p["A"] == "C0")
        q1 = shared["basic"][group]["q1_presence_position"]
        check(q1["C0_better"] == a_c0 and q1["C1-1_better"] == len(members) - a_c0 and q1["n"] == len(members),
              f"[8] {group}: outcomes recounted from the plan")
        check(shared["localizable"][group]["C0"]["possible"] == a_c0
              and shared["localizable"][group]["C1-1"]["difficult"] == a_c0, f"[8] {group}: localizable per condition")
    check(shared["a_answers"]["q5_overall"]["A"] == len(plan["pairs"]) and shared["q1_corrections"] == 1,
          "[8] A answers and q1 corrections (q1 uses the stage-1 answer)")
    world_cli.shared_clean(shared_path, "unblind")
    check(not re.search(r"pair_\d{3}|synthetic note|seen GT", shared_path.read_text(encoding="utf-8")),
          "[9] the shared JSON names no pair and carries no free text")

    # [9] the schema refuses extra keys and counts that do not add up
    cells = tuple(sorted({p["cell"] for p in plan["pairs"]}))
    context = ss.SharedContext(n_videos=0, labels=(), fixed_cells=cells, aux_cells=(),
                               seeds=tuple(sorted({p["run_seed"] for p in plan["pairs"]})), limits=cli.UNBLIND_LIMITS)
    ss.validate("unblind", shared, context, cli.SCHEMA["unblind"])
    check(True, "[9] the unblind JSON passes its schema")
    bad = json.loads(json.dumps(shared))
    bad["per_pair"] = {}
    raises(lambda: ss.validate("unblind", bad, context, cli.SCHEMA["unblind"]), ss.SharedSchemaError,
           "[9] an extra top-level key is refused")
    bad = json.loads(json.dumps(shared))
    bad["basic"]["epoch_05"]["q2_gt_agreement"]["same"] += 1
    raises(lambda: ss.validate("unblind", bad, context, cli.SCHEMA["unblind"]), ss.SharedSchemaError,
           "[9] counts that do not add up are refused")
    bad = json.loads(json.dumps(shared))
    bad["gt_doubt"]["pair_001"] = 1
    raises(lambda: ss.validate("unblind", bad, context, cli.SCHEMA["unblind"]), ss.SharedSchemaError,
           "[9] a pair id key is refused")


# ----------------------------------------------------------------------------
# [10] offscreen render, [11] static
# ----------------------------------------------------------------------------


def test_render() -> None:
    try:
        import pyvista as pv
    except ImportError:
        print("  pyvista not importable: [10] skipped (run on the viewing machine)")
        return
    a = synthetic_arrays(seed=9)
    plotter, names = viewer.build_plotter(pv, a, stage=1, title="t", off_screen=True)
    check(not any(n.startswith("gt") for n in names) and {"prediction_1", "prediction_2"} <= names,
          "[10] stage 1 actors: no GT")
    props = [plotter.renderers[k].actors[f"prediction_{k}"].GetProperty() for k in (1, 2)]   # per panel
    check(props[0].GetColor() == props[1].GetColor() and props[0].GetOpacity() == props[1].GetOpacity()
          and props[0].GetPointSize() == props[1].GetPointSize(), "[10] A and B drawn with one style")
    plotter.close()
    plotter, names = viewer.build_plotter(pv, a, stage=2, title="t", off_screen=True)
    check("gt_0" in names, "[10] stage 2 actors include GT")
    plotter.close()
    # a single positive behind a dense background stays visible
    n = 4000
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-1, 1, size=(n, 3)).astype(np.float32)
    xyz[0] = [0.0, 0.0, -1.0]                        # the positive at the back
    one = np.zeros(n, dtype=np.uint8)
    one[0] = 1
    arrays = {"xyz": xyz, "frame": np.zeros(n, dtype=np.int32), "gt": np.zeros(n, dtype=np.uint8),
              "valid": np.ones(n, dtype=np.uint8), "a": one, "b": one.copy()}
    plotter, _ = viewer.build_plotter(pv, arrays, stage=1, title="t", off_screen=True)
    plotter.view_xy()
    image = plotter.screenshot(return_img=True)       # in memory only, synthetic
    plotter.close()
    red = (image[..., 0] > 200) & (image[..., 1] < 120) & (image[..., 2] < 80)
    check(int(red.sum()) > 0, "[4][10] the positive is visible through the background")


def test_static() -> None:
    source = (REPO_ROOT / "view_stage5_s5_19_p1.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
    network = {"socket", "urllib", "http", "requests", "ssl", "ftplib", "smtplib", "xmlrpc", "asyncio", "webbrowser"}
    check(not modules & network, "[11] the viewer imports no network module")
    check(modules <= {"__future__", "argparse", "datetime", "hashlib", "io", "json", "os", "sys", "pathlib", "typing",
                      "numpy", "pyvista"}, f"[11] the viewer imports only the allowed modules ({sorted(modules)})")
    check(not re.search(r"C1-1|\bC0\b|validation_\d", source), "[5] the viewer source names no condition or alias")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="s5_19_p1_view_") as tmp:
        root = Path(tmp)
        print("- arrays, layers, view data")
        test_arrays(root)
        print("- log, stages, resume, lock, recovery")
        test_log(root)
        print("- prepare-view, findings, unblind (CLI world)")
        test_cli(root)
        print("- offscreen render")
        try:
            test_render()
        except Exception as error:  # noqa: BLE001 -- a render failure is a check failure, not a crash
            check(False, f"[10] offscreen render raised {error.__class__.__name__}")
        print("- static")
        test_static()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-19.1 view checks passed.")
    return 0


if __name__ == "__main__":
    os.umask(0o022)
    raise SystemExit(main())
