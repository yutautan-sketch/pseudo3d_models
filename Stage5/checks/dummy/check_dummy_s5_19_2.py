from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import inspect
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

import prepare_stage5_s5_19_2_view as prep  # noqa: E402
import view_stage5_s5_19_2 as viewer  # noqa: E402
from stage5.s519p1 import diag as dg  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.2 synthetic checks (display plan v3, 6.1; the numbers are those of its table). Synthetic data only, in a
# temporary directory that is removed. No window is opened; [12] renders off screen. Run on the real machine.
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
STOPS = (prep.PrepareStop, viewer.ViewerStop)
CAP = 32
WINDOWS = [3, 2, 4, 2, 3, 2, 2, 3, 2, 4, 2, 2, 3, 2, 2, 3, 2, 2]           # per video


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def raises(fn, label: str, text: str = "") -> None:
    try:
        fn()
    except STOPS as error:
        check(text in str(error), f"{label} (stopped for another reason: {error})")
        return
    except Exception as error:  # noqa: BLE001
        check(False, f"{label} (raised {error.__class__.__name__}: {error})")
        return
    check(False, f"{label} (no stop)")


# ----------------------------------------------------------------------------
# a synthetic D2 world: the 41 arrays, the two JSONs, and the contract that pins them
# ----------------------------------------------------------------------------


def world_arrays(windows=WINDOWS, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {"fps_all_equal": np.asarray(True)}
    for prefix in ("E", "E_sa2", "E_sa4", "T", "T_sa2", "T_sa4"):
        per_video = np.array(windows) * (6 if prefix.endswith("sa4") else CAP)
        group = np.repeat(np.arange(len(windows)), per_video).astype(np.int16)
        n = group.size
        positive = rng.random(n) < 0.2
        data[f"{prefix}__group"], data[f"{prefix}__positive"] = group, positive
        data[f"{prefix}__input"] = rng.random((n, 5)).astype(np.float32)
        if prefix.startswith("E"):
            data[f"{prefix}__gt_frame"] = positive | (rng.random(n) < 0.5)
            data[f"{prefix}__head"] = rng.random(n).astype(np.float32)
        suffix = prefix[1:]
        for layer, dim in {"": (("stem", 32), ("decoder_final", 32)), "_sa2": (("sa2", 128),),
                           "_sa4": (("sa4", 512),)}[suffix]:
            for net in ("trained", "random"):
                latent = rng.normal(size=(n, 4)) * np.array([3.0, 2.0, 1.0, 0.5])
                x = latent @ rng.normal(size=(4, dim)) + rng.normal(0, 0.1, (n, dim))
                if layer == "stem":
                    x = data[f"{prefix}__input"][:, 3:] @ rng.normal(size=(2, dim)) + rng.normal(size=dim)
                data[f"{prefix}__{net}_{layer}"] = x.astype(np.float16)
    return data


def seal(root: Path, data: dict[str, np.ndarray], *, windows=None, edit_extract=None, edit_probe=None, **changes
         ) -> dict:
    """Write the world and pin it, so that a changed column reaches the check that is meant for it."""
    root.mkdir(parents=True)
    npz = root / "d2.npz"
    np.savez(npz, **data)
    sha = viewer.sha256_bytes(npz.read_bytes())
    counts = {p: tuple(int(v) for v in (data[f"{p}__group"].size, data[f"{p}__positive"].sum(),
                                        data[f"{p}__gt_frame"].sum())) for p in prep.SETS}
    ones = np.ones(int(max(data["E__group"].max() + 1, 18)))
    point = {}
    for p, position in prep.AP_POSITION.items():
        head = np.nan_to_num(data[f"{p}__head"])
        gt, group, frame = (data[f"{p}__{c}"] for c in ("positive", "group", "gt_frame"))
        point[position] = {name: {"head": {"ap": dg.weighted_ap(dg.rank(head[k], gt[k], group[k]), ones)}}
                           for name, k in (("all_frames", np.ones(gt.size, bool)), ("gt_frames", frame))}
    extract = {"npz_sha256": sha, "fps": {"all_equal": True, "windows": 226, "equal": 226},
               "points": {p.lower(): c[0] for p, c in counts.items()},
               "positives": {p.lower(): c[1] for p, c in counts.items()}}
    probe = {"npz_sha256": sha, "fps_all_equal": True, "point": point}
    for payload, edit in ((extract, edit_extract), (probe, edit_probe)):
        if edit:
            edit(payload)
    paths = {}
    for name, payload in (("extract", extract), ("probe", probe)):
        paths[name] = root / f"{name}.json"
        paths[name].write_text(json.dumps(payload))
    contract = prep.Contract(npz_sha256=sha, npz_bytes=npz.stat().st_size, videos=18,
                             extract_sha256=viewer.sha256_bytes(paths["extract"].read_bytes()),
                             probe_sha256=viewer.sha256_bytes(paths["probe"].read_bytes()),
                             windows=sum(windows or WINDOWS), cap=CAP, counts=counts)
    return {"npz": npz, "private_root": root / "private", "shared_dir": root / "shared",
            "contract": dataclasses.replace(contract, **changes), "extract_json": paths["extract"],
            "probe_json": paths["probe"], "synthetic": True}


def run(world: dict, **extra):
    return prep.run_prepare(**{**world, **extra})


def stops_without_output(world: dict, label: str, text: str) -> None:
    raises(lambda: run(world), label, text)
    root = world["private_root"]
    present = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    check(present in ([], ["attempts.jsonl"]) and not world["shared_dir"].exists(), f"{label}: nothing is written")


# ----------------------------------------------------------------------------
# [1] [2] [3] [7] [8] [10] prepare end to end, and its stops
# ----------------------------------------------------------------------------


def test_prepare(tmp: Path) -> dict:
    data = world_arrays()
    world = seal(tmp / "ok", data)
    result = run(world)
    view, sha = result["transfer_dir"], result["manifest_sha256"]
    manifest, arrays = viewer.verify_view(view, sha)

    order = [int(g) for g in np.random.default_rng(20261229).permutation(18)][:3]
    offsets = np.r_[0, np.cumsum(WINDOWS)]
    for i, g in enumerate(order):
        video, sets = manifest["videos"][i], arrays[f"v{i + 1}"]
        check(video["windows"] == WINDOWS[g], "[7] the videos follow the fixed permutation")
        rows = np.flatnonzero(data["E__group"] == g)
        check(np.array_equal(sets["e"]["window"], rows // CAP - offsets[g]), "[1] windows are renumbered from 0")
        check(bool(np.all(sets["e_sa4"]["window"] == -1)), "[1] the windows of SA4 stay unknown")
        per = [int(data["E__positive"][offsets[g] * CAP + k * CAP:][:CAP].sum()) for k in range(WINDOWS[g])]
        check(video["primary_window"] == per.index(max(per)), "[7] primary window: most GT positives in E, first tie")
        for prefix, name in prep.SETS.items():
            keep = data[f"{prefix}__group"] == g
            same = np.array_equal(sets[name]["xyz"], data[f"{prefix}__input"][keep, :3]) \
                and np.array_equal(sets[name]["prob"], data[f"{prefix}__head"][keep]) \
                and np.array_equal(sets[name]["gt"].astype(bool), data[f"{prefix}__positive"][keep]) \
                and np.array_equal(sets[name]["intensity"], data[f"{prefix}__input"][keep, 3]) \
                and np.array_equal(sets[name]["confidence"], data[f"{prefix}__input"][keep, 4])
            check(same, f"[2] {name}: the common columns are the rows of this video")
            for layer in viewer.SET_LAYERS[name]:
                norm = np.linalg.norm(data[f"{prefix}__trained_{layer}"][keep].astype(np.float64), axis=1)
                check(np.allclose(sets[name][f"{layer}__norm"], norm, rtol=1e-6),
                      f"[2] {layer}: from the trained features of {prefix}")
    check(manifest["layers"]["stem"]["pc3"]["reason"] == "rank_limit", "[5] stem PC3 is not displayed")

    expanded = prep.expanded_columns(world["contract"])
    loaded = prep.load_npz(world["npz"], world["contract"], prep.Deadline())
    check(len(prep.array_names()) == 41 and set(data) == prep.array_names(), "[2] the 41 column names")
    check(set(loaded) == set(expanded) and len(expanded) == 20
          and not any(k.startswith("T") or "random" in k for k in loaded), "[2] only the 20 planned arrays are expanded")
    again = seal(tmp / "again", data)
    check(run(again)["manifest_sha256"] == sha, "[7] the same input gives the same view data")

    # [4] the colours do not depend on GT
    other = {**loaded, **{f"{p}__positive": ~loaded[f"{p}__positive"] for p in prep.SETS}}
    contract = world["contract"]
    blocks = prep.window_structure(loaded, contract)
    chosen = prep.select(loaded["E__positive"], blocks[0], contract)
    layers = [prep.compute(d, *blocks, chosen, contract, prep.Deadline())[1] for d in (loaded, other)]
    check(layers[0] == layers[1], "[4] the colour ranges and components do not depend on GT")

    # [10] permissions and content of the transferred part
    modes = {stat.S_IMODE(p.stat().st_mode) for p in world["private_root"].rglob("*") if p.is_file()}
    dirs = {stat.S_IMODE(p.stat().st_mode) for p in [world["private_root"], *world["private_root"].rglob("*")]
            if p.is_dir()}
    check(modes == {0o600} and dirs == {0o700}, "[10] private files 0600, directories 0700")
    text = (view / viewer.MANIFEST_NAME).read_text()
    check(not re.search(r"group|ordinal|skipped|first_window|alias|/", text), "[10] no ordinal or path in the manifest")
    widest = max(a.shape[1] if a.ndim > 1 else 1 for v in arrays.values() for s in v.values() for a in s.values())
    names = {k for v in arrays.values() for s in v.values() for k in s}
    check(widest == 3 and not any("trained" in n or "group" in n for n in names),
          "[10] no high-dimensional feature and no ordinal is transferred")
    check((view.parent / "local_only" / "mapping.json").is_file(), "[10] the mapping stays in local_only")
    shared = json.loads(result["shared"].read_text())
    check(set(shared) == set(prep.prepare_spec()), "[11] shared keys")

    # [13] attempts
    raises(lambda: run(world), "[13] a second attempt needs its flag", "--second_attempt")
    run(world, second=True)
    raises(lambda: run(world, second=True), "[13] a third attempt is refused", "both prepare attempts")
    return {"view": view, "sha": sha}


def test_stops(tmp: Path) -> None:
    base = world_arrays()
    n = 0

    def case(label: str, text: str, change=None, windows=None, data=None, **kwargs) -> None:
        nonlocal n
        n += 1
        d = {k: v.copy() for k, v in (data or base).items()}
        if change:
            change(d)
        stops_without_output(seal(tmp / f"stop{n}", d, windows=windows, **kwargs), label, text)

    def put(name, index, value):
        return lambda d: d[name].__setitem__(index, value)

    case("[8] NPZ hash", "pinned SHA-256", npz_sha256="0" * 64)
    case("[8] NPZ size", "size", npz_bytes=1)
    case("[8] reference JSON hash", "shared S5-19.1 JSON", probe_sha256="0" * 64)
    case("[8] missing column", "columns", lambda d: d.pop("T_sa4__random_sa4"))
    case("[8] extra column", "columns", lambda d: d.__setitem__("E__frame", np.zeros(3)))
    case("[8] dtype", "dtype", lambda d: d.__setitem__("E__trained_stem", d["E__trained_stem"].astype(np.float32)))
    case("[8] shape", "dtype or shape", lambda d: d.__setitem__("E__trained_stem", d["E__trained_stem"][:, :31]))
    case("[8] NaN feature", "non-finite", put("E_sa2__trained_sa2", (5, 7), np.nan))
    case("[8] infinite input", "non-finite", put("E__input", (5, 1), np.inf))
    case("[8] positive count", "counts differ", edit_extract=lambda e: e["positives"].__setitem__("e", 1))
    case("[8] FPS record of the JSON", "FPS", edit_extract=lambda e: e["fps"].__setitem__("equal", 225))
    case("[8] FPS record of the NPZ", "FPS", lambda d: d.__setitem__("fps_all_equal", np.asarray(False)))
    case("[8] AP", "head AP", edit_probe=lambda p: p["point"]["sa4"]["gt_frames"]["head"].__setitem__("ap", 0.123))
    case("[6] probability above 1", "outside [0, 1]", put("E__head", 3, 1.01))
    case("[6] probability below 0", "outside [0, 1]", put("E_sa4__head", 3, -0.01))

    first = WINDOWS[0] * CAP                                 # the first row of video 1
    case("[1] the video changes inside a block", "inside a window block", put("E__group", first, 0))
    def shift_block(d):                                      # E_sa2 only: one whole window moves to video 0
        d["E_sa2__group"][first:first + CAP] = 0
    case("[1] E and E_sa2 disagree", "different videos", shift_block)
    case("[1] rows are not windows x cap", "windows x cap", windows=[*WINDOWS[:-1], WINDOWS[-1] + 1])
    def drop_video(d):
        keep = d["E_sa4__group"] != 4
        for k in [k for k in d if k.startswith("E_sa4__")]:
            d[k] = d[k][keep]
    case("[7] a video is missing from one set", "all videos in order", drop_video)
    def unordered(d):
        d["E_sa4__group"][:2] = [1, 0]
    case("[7] the order of the videos", "all videos in order", unordered)

    def only_two(d):
        d["E__positive"][:] = np.isin(d["E__group"], [2, 5])
        d["E__gt_frame"][:] = True
    case("[7] fewer than three eligible videos", "fewer than three", only_two)
    many = [2] * 18
    for g in np.random.default_rng(prep.SELECT_SEED).permutation(18)[:3]:
        many[g] = 14
    case("[7] more than 40 windows", "exceed 40", windows=many, data=world_arrays(many))

    order = [int(g) for g in np.random.default_rng(prep.SELECT_SEED).permutation(18)]
    d = {k: v.copy() for k, v in base.items()}
    d["E__positive"][d["E__group"] == order[1]] = False
    d["E_sa4__positive"][d["E_sa4__group"] == order[0]] = False         # no reason to skip a video
    world = seal(tmp / "skip", d)
    result = run(world)
    mapping = json.loads((result["transfer_dir"].parent / "local_only" / "mapping.json").read_text())
    check([v["video_ordinal"] for v in mapping["display_ids"].values()] == [order[0], order[2], order[3]]
          and mapping["skipped_videos"] == 1, "[7] a video without a positive in E is skipped; SA4 does not matter")

    # capacity, time limit, existing output
    for name, value, text in (("TRANSFER_LIMIT", 1000, "capacity"), ("PRIVATE_LIMIT", 1000, "capacity"),
                              ("SHARED_LIMIT", 10, "50 KB")):
        old = getattr(prep, name)
        setattr(prep, name, value)
        try:
            world = seal(tmp / name, base)
            raises(lambda: run(world), f"[8] {name}", text)
            if name != "SHARED_LIMIT":
                check(not (world["private_root"] / "run_01").exists(), f"[8] {name}: no display data")
        finally:
            setattr(prep, name, old)
    raises(lambda: prep.Deadline(-1.0).check(), "[8] the wall limit", "wall limit")
    existing = tmp / "existing"
    existing.mkdir()
    try:
        viewer.write_view(existing, {viewer.MANIFEST_NAME: b"{}"})
        check(False, "[8] an existing output directory is refused")
    except FileExistsError:
        check(True, "")
    log = (tmp / "stop1" / "private" / "attempts.jsonl").read_text()
    check('"start"' in log and "failed:PrepareStop" in log, "[13] a failed attempt is recorded")
    with contextlib.redirect_stderr(io.StringIO()):
        rc = prep.main(["prepare", "--npz", "x", "--private_dir", str(prep.REPO_ROOT / "x"), "--shared_dir", "x"])
    check(rc == 2 and not (prep.REPO_ROOT / "x").exists(), "[10] a private directory in the work tree is refused")


# ----------------------------------------------------------------------------
# [3] duplicates, [4] [5] PCA and ranges, [6] judgement
# ----------------------------------------------------------------------------


def test_numbers() -> None:
    xyz = np.array([[0, 0, 0], [-0.0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
    check(prep.excess_rows(xyz, np.array([0, 0, 0, 1, 1, 1])) == 2, "[3] same coordinates are counted inside a video")
    check(prep.excess_rows(np.zeros((3, 3), np.float32), np.arange(3)) == 0, "[3] never across videos")

    a, b = np.tile([1.0, 1, -1, -1], 50), np.tile([1.0, -1, 1, -1], 50)
    x = np.stack([5 + 2 * a, 1 + 3 * a, -b, np.full(200, 7.0)], axis=1).astype(np.float16)
    fit = prep.fit_pca(x, "sa2")
    c = fit["components"]
    check(np.allclose([c["pc1"]["ratio"], c["pc2"]["ratio"]], [2 / 3, 1 / 3]) and c["pc1"]["status"] == "shown",
          "[4] explained variance of a known design")
    check(np.allclose(fit["coefficients"][:, 0], [2 ** -0.5, 2 ** -0.5, 0, 0], atol=1e-9)
          and np.allclose(fit["coefficients"][:, 1], [0, 0, 1, 0], atol=1e-9), "[4] axes and signs")
    check(fit["zero_variance_channels"] == 1, "[5] one constant channel is counted")
    check((c["pc3"]["status"], c["pc3"]["reason"]) == ("undefined", "low_variance"), "[5] rank 2: PC3 undefined")
    scores = prep.project(x, fit)
    check(set(scores) == {"norm", "pc1", "pc2"} and np.allclose(scores["pc1"], 2 ** 0.5 * a)
          and np.allclose(scores["norm"], np.linalg.norm(x.astype(np.float64), axis=1)), "[4] projection and norm")

    rng = np.random.default_rng(3)
    y = (rng.normal(size=(500, 5)) @ rng.normal(size=(5, 12)) + rng.normal(size=(500, 12)) * 0.1).astype(np.float16)
    one, many = prep.fit_pca(y, "sa2", chunk=10_000), prep.fit_pca(y, "sa2", chunk=7)
    check(np.allclose(one["coefficients"], many["coefficients"], atol=1e-8)
          and np.allclose(prep.project(y, one, chunk=7)["pc1"], prep.project(y, one, chunk=10_000)["pc1"]),
          "[4] chunked and whole computations agree")
    check(prep.fit_pca(y, "stem")["components"]["pc3"]["reason"] == "rank_limit", "[5] stem PC3 whatever its share")
    check("positive" not in inspect.signature(prep.fit_pca).parameters, "[4] the fit takes no label")

    flat = prep.fit_pca(np.full((50, 4), 2.0, np.float16), "sa4")
    check(all(v == {"status": "undefined", "reason": "no_variance", "ratio": None} for v in flat["components"].values())
          and set(prep.project(np.full((50, 4), 2.0, np.float16), flat)) == {"norm"}, "[5] all channels constant")
    tied = prep.fit_pca(np.stack([a, b, a * b], axis=1).astype(np.float16), "sa2")
    check({v["reason"] for v in tied["components"].values()} == {"tied_eigenvalues"}, "[5] equal eigenvalues")
    status = lambda v, k: prep.component_status(np.array(v), k, float(sum(v)), "sa2")[:2]  # noqa: E731
    check(status([3, 2, 1, 1], 2) == ("undefined", "tied_eigenvalues") and status([3, 2, 1, 1], 1) == ("shown", None),
          "[5] a tie between PC3 and PC4 removes PC3 only")
    check(status([1.0, 0.995, 0.5], 0)[0] == status([1.0, 0.995, 0.5], 1)[0] == "near_tie"
          and status([1.0, 0.995, 0.5], 2)[0] == "shown", "[5] near ties are shown with a note")
    check(prep.clean_eigenvalues(np.array([1.0, -1e-12]), 1.0)[1] == 0, "[5] a tiny negative eigenvalue is zero")
    raises(lambda: prep.clean_eigenvalues(np.array([1.0, -1e-3]), 1.0), "[5] a clear negative stops", "negative")
    check(prep.fix_sign(np.array([-0.5, 0.5]))[0] == 0.5 and prep.fix_sign(np.array([0.1, -0.9]))[1] == 0.9,
          "[4] the sign rule and its tie")

    r = prep.colour_range(np.arange(101.0), centred=False)
    check((r["lo"], r["hi"], r["flat"]) == (1.0, 99.0, False) and np.isclose(r["outside"], 2 / 101), "[4] 1-99% range")
    r = prep.colour_range(np.arange(101.0), centred=True)
    check((r["lo"], r["hi"]) == (-99.0, 99.0) and np.isclose(r["outside"], 1 / 101), "[4] the centred range")
    r = prep.colour_range(np.full(9, 0.3), centred=False)
    check(r["flat"] and r["outside"] is None and r["lo"] == r["hi"], "[5] equal ends stay equal")
    rgb = viewer.colour(np.array([-9.0, 0.0, 1.0, 9.0]), 0.0, 1.0, viewer.SEQUENTIAL, False)
    check(np.array_equal(rgb[0], rgb[1]) and np.array_equal(rgb[2], rgb[3]) and not np.array_equal(rgb[1], rgb[2]),
          "[4] values outside take the end colours")
    check(len(np.unique(viewer.colour(np.array([0.3, 0.3]), 0.3, 0.3, viewer.SEQUENTIAL, True), axis=0)) == 1,
          "[5] a flat range is one colour")

    j = viewer.judge(np.array([0.5, 0.5, 0.500001, 0.6, 0.0]), np.array([1, 0, 1, 0, 0]))
    check([int(np.flatnonzero([j[k][i] for k in ("TP", "FP", "FN", "TN")])[0]) for i in range(5)] == [2, 3, 0, 1, 3],
          "[6] TP / FP / FN / TN, and 0.5 is negative")


# ----------------------------------------------------------------------------
# [9] modified view data
# ----------------------------------------------------------------------------


def test_tamper(tmp: Path) -> None:
    def fresh(name: str) -> tuple[Path, str]:
        return tmp / name, viewer.make_synthetic(tmp / name, windows=5, per_window=60)

    view, sha = fresh("t0")
    viewer.verify_view(view, sha)
    (view / ".DS_Store").write_bytes(b"x")
    viewer.verify_view(view, sha)
    raises(lambda: viewer.verify_view(view, "0" * 64), "[9] another manifest hash", "given SHA-256")
    with open(view / viewer.MANIFEST_NAME, "ab") as handle:
        handle.write(b" ")
    raises(lambda: viewer.verify_view(view, sha), "[9] a changed manifest", "given SHA-256")
    view, sha = fresh("t1")
    raw = bytearray((view / "v2_e.npz").read_bytes())
    raw[len(raw) // 2] ^= 1
    (view / "v2_e.npz").write_bytes(raw)
    raises(lambda: viewer.verify_view(view, sha), "[9] a changed array", "differs from the manifest")
    view, sha = fresh("t2")
    (view / "v1_e.npz").rename(view / "v1_x.npz")
    raises(lambda: viewer.verify_view(view, sha), "[9] a renamed file", "missing or an unknown")
    view, sha = fresh("t3")
    (view / "extra.txt").write_text("x")
    raises(lambda: viewer.verify_view(view, sha), "[9] an extra file", "missing or an unknown")
    manifest, data = viewer.verify_view(*fresh("t4"))
    entry = {"display_id": "v1", "windows": 5, "primary_window": 3, "sets": copy.deepcopy(data["v1"])}
    entry["sets"]["e_sa2"]["prob"][0] = 1.5
    raises(lambda: viewer.build_view([entry], manifest["layers"], synthetic=True), "[6] viewer: probability",
           "outside [0, 1]")


# ----------------------------------------------------------------------------
# [13] time, log, lock; answers and [11] shared schemas
# ----------------------------------------------------------------------------


class FakeClock(viewer.Clock):
    def __init__(self) -> None:
        self.t = 1_800_000_000.0
        self.reboot = 0.0

    def wall(self) -> float:
        return self.t

    def mono(self) -> float:
        return self.t - self.reboot

    def go(self, minutes: float) -> None:
        self.t += 60 * minutes


def test_time(tmp: Path) -> None:
    manifest, data = viewer.verify_view(tmp / "time_view", viewer.make_synthetic(tmp / "time_view", windows=5,
                                                                                per_window=60))
    sha = "a" * 64
    clock = FakeClock()

    def opened(log: viewer.ViewLog, layer: str = "sa2") -> viewer.Session:
        display = viewer.Display(manifest["videos"][0], data["v1"], manifest["layers"], layer)
        return viewer.Session(log, display, sha)

    def minutes(log) -> float:
        return round(viewer.viewing_summary(log.records)["seconds"] / 60, 6)

    log = viewer.ViewLog(tmp / "log1", clock)
    raises(lambda: viewer.ViewLog(tmp / "log1", clock), "[13] one viewer per log", "another viewer")
    s = opened(log)
    clock.go(10)
    s.toggle_pause()
    check(s.display.actors() == [], "[13] nothing is drawn while paused")
    mode = s.display.mode
    s.act(lambda: s.display.step_mode(1))
    check(s.display.mode == mode, "[13] no operation while paused")
    clock.go(500)
    s.tick()
    s.toggle_pause()
    clock.go(5)
    s.close()
    check(minutes(log) == 15, "[13] a pause is not counted")
    clock.go(1000)
    s = opened(log)
    clock.go(20)
    s.close()
    check(minutes(log) == 35, "[13] sessions add up")

    # a window that is lost (no window_close): last record + 5 min, then a supplement or the accepted estimate
    s = opened(log)
    clock.go(3)
    s.tick()
    check(log.records[-1]["kind"] == "tick", "[13] the time is recorded periodically")
    log.close()
    clock.reboot = clock.t                                     # another process, even another boot
    clock.go(60)
    log = viewer.ViewLog(tmp / "log1", clock)
    check(minutes(log) == 43 and viewer.viewing_summary(log.records)["unresolved"] == [3], "[13] a lost end: + 5 min")
    raises(lambda: opened(log), "[13] no viewing while a lost end is open", "was not recorded")
    raises(lambda: viewer.fix_lost_window(log, 1, 5), "[13] a recorded end is not supplemented", "recorded end")
    viewer.fix_lost_window(log, 3, 12)
    part = viewer.segments(log.records)[-1]
    check((part["recorded"], part["estimate"], part["supplement"], part["adopted"]) == (180, 480, 720, 720),
          "[13] recorded, estimated, supplemented and adopted values are kept apart")
    check(minutes(log) == 47, "[13] the supplement is adopted")
    viewer.fix_lost_window(log, 3, 1)
    check(viewer.segments(log.records)[-1]["adopted"] == 180, "[13] never below the recorded time")
    viewer.fix_lost_window(log, 3, None)
    summary = viewer.viewing_summary(log.records)
    check(summary["seconds"] == 43 * 60 and summary["estimated"] == 1 and not summary["unresolved"],
          "[13] an accepted estimate stays marked as an estimate")

    # paused when lost; the next window bounds the estimate
    s = opened(log)
    clock.go(1)
    s.toggle_pause()
    lost = viewer.segments(log.records)[-1]
    check(lost["lost"] and lost["estimate"] == 60, "[13] lost while paused: until the pause")
    s.close()
    opens = [{"kind": "window_open", "window": 1, "wall": 0.0, "mono": 0.0},
             {"kind": "window_open", "window": 2, "wall": 100.0, "mono": 5.0},
             {"kind": "window_close", "window": 2, "wall": 160.0, "mono": 65.0}]
    check([p["estimate"] for p in viewer.segments(opens)] == [100.0, 60.0], "[13] the estimate ends at the next window")

    # the cap: opened just below it, reached while open
    left = 118 - minutes(log)                                  # before opening: an open window reads as a lost one
    s = opened(log)
    clock.go(left)
    s.close()
    check(minutes(log) == 118, "[13] 118 minutes used")
    s = opened(log)
    check("min left" in s.clock_text(), "[13] the remaining time is shown from 105 minutes")
    clock.go(1)
    s.tick()
    check(not s.display.blocked, "[13] still open below the cap")
    clock.go(1)
    s.tick()
    check(s.display.blocked and s.display.actors() == [] and log.records[-1]["kind"] == "cap_reached",
          "[13] at 120 minutes the display is emptied while the window is open")
    before = s.display.describe()
    s.act(lambda: s.display.step_mode(1))
    check(s.display.describe() == before, "[13] no operation after the cap")
    clock.go(30)
    s.close()
    check(minutes(log) == 120, "[13] an emptied window is not viewing time")
    raises(lambda: opened(log), "[13] no new window after the cap", "viewing cap")
    log.close()

    path = tmp / "log1" / viewer.LOG_NAME
    size = path.stat().st_size
    with open(path, "ab") as handle:
        handle.write(b'{"cut')
    raises(lambda: viewer.ViewLog(tmp / "log1", clock), "[13] a cut-off line stops", "cut off")
    check(viewer.recover_tail(tmp / "log1") == 5 and path.stat().st_size == size
          and len(list((tmp / "log1").glob("*.original-*"))) == 1, "[13] recovery keeps the original")
    viewer.ViewLog(tmp / "log1", clock).close()


class Answers:
    """Scripted terminal: fixed keys by prompt; `end_at` leaves the run at that cell."""

    def __init__(self, end_at: int | None = None) -> None:
        self.cells, self.end_at, self.prompts = 0, end_at, []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt.startswith("a:"):
            self.cells += 1
            return "e" if self.cells == self.end_at else "a"
        if prompt.startswith("補助"):
            return "d" if "pc2" in prompt else "s"
        if prompt.startswith("保存"):
            return "y"
        if "y:はい" in prompt:
            return "u" if prompt.startswith("o4") else "y"
        if "理由 1" in prompt:
            return "3"
        return "private note"


def run_answers(manifest, data, sha, log, end_at=None, minutes=1.0, explore=False) -> Answers:
    ask = Answers(end_at)

    def show(session, camera):
        if explore and session.window == 1:
            session.act(lambda: session.display.step_window(1))
            session.act(lambda: session.display.step_mode(1))
        log.clock.go(minutes)
        session.tick()
        return [(1, 2, 3), (0, 0, 0), (0, 0, 1)]

    with contextlib.redirect_stdout(io.StringIO()):
        viewer.run_cells(manifest, data, sha, log, show=show, ask=ask)
    return ask


def test_findings(tmp: Path) -> None:
    view = tmp / "find_view"
    sha = viewer.make_synthetic(view, windows=5, per_window=400)
    manifest, data = viewer.verify_view(view, sha)

    log = viewer.ViewLog(tmp / "log2", FakeClock())
    run_answers(manifest, data, sha, log, end_at=6, explore=True)
    log_sha = viewer.sha256_bytes(log.path.read_bytes())
    path, part = prep.run_summarize(view, sha, log.path, log_sha, tmp / "s1", allow_synthetic=True)
    done = {k: v["videos_done"] for k, v in part["layers"].items()}
    check(not part["complete"] and done == {"decoder_final": 2, "sa2": 1, "sa4": 1, "stem": 1},
          "[11] an interrupted review keeps done and not-done cells apart")
    check(part["exploration_views"] == 1, "[11] one exploration view is counted once")
    check("private note" not in path.read_text(), "[11] notes are not shared")
    run_answers(manifest, data, sha, log)
    raw = log.path.read_bytes()
    _path, full = prep.run_summarize(view, sha, log.path, viewer.sha256_bytes(raw), tmp / "s2", allow_synthetic=True)
    check(full["complete"] and all(v["videos_done"] == 3 for v in full["layers"].values()), "[11] resumed to the end")
    stem = full["layers"]["stem"]
    check(stem["questions"]["o1"]["yes"] == 3 and stem["questions"]["o4"]["undecidable_reasons"]["overlap"] == 3,
          "[11] answers and reasons are counted")
    check((stem["support"]["pc3"]["not_applicable"], stem["support"]["pc3"]["compared"]) == (3, 0)
          and (stem["support"]["pc2"]["different"], stem["support"]["norm"]["same"]) == (3, 3),
          "[11] support: not applicable is apart from same / different")
    raises(lambda: prep.run_summarize(view, sha, log.path, viewer.sha256_bytes(raw), tmp / "s3"),
           "[11] synthetic answers are not findings", "synthetic")
    raises(lambda: prep.run_summarize(view, sha, log.path, "0" * 64, tmp / "s3", allow_synthetic=True),
           "[11] a returned log with another hash", "returned log")

    def broken(edit, label: str) -> None:
        payload = copy.deepcopy(full)
        edit(payload)
        raises(lambda: prep.check_findings(payload), f"[11] findings: {label}")
    broken(lambda p: p.__setitem__("note", "x"), "an extra key")
    broken(lambda p: p["layers"]["sa2"].__setitem__("videos_done", [1, 1, 1]), "a list")
    broken(lambda p: p["layers"]["sa2"].__setitem__("v1", 1), "a per-video value")
    broken(lambda p: p["layers"]["sa2"]["questions"]["o1"].__setitem__("yes", 4), "a value out of range")
    broken(lambda p: p["layers"]["sa2"].update(videos_done=2, videos_not_done=1), "counts that do not add up")
    broken(lambda p: p.__setitem__("complete", False), "a wrong 'complete'")
    log.close()

    # P2-3: PC1 undefined -> norm answers; norm is compared with itself nowhere
    layers = copy.deepcopy(manifest["layers"])
    for pc in ("pc1", "pc2"):
        layers["sa2"][pc].update(status="undefined", reason="tied_eigenvalues", lo=None, hi=None)
    arrays = copy.deepcopy(data["v1"])
    for pc in ("pc1", "pc2"):
        del arrays["e_sa2"][f"sa2__{pc}"]
    display = viewer.Display(manifest["videos"][0], arrays, layers, "sa2")
    check(display.modes() == ["norm", "pc3", "intensity", "confidence"], "[12] an undefined component is not selectable")
    with contextlib.redirect_stdout(io.StringIO()):
        a = viewer.ask_answers(Answers(), display)
    check(a["main_mode"] == "norm" and a["support"]["norm"] == {"answer": "not_applicable", "reason": "main_mode"}
          and a["support"]["pc2"] == {"answer": "not_applicable", "reason": "undefined"}
          and a["support"]["pc3"]["answer"] == "same", "[11] the support answers refer to the real main mode")
    viewer.check_answer({"layer": "sa2", **a}, layers)
    raises(lambda: viewer.check_answer({"layer": "sa2", **a, "main_mode": "pc1"}, layers), "[11] another main mode")

    # no such points, and a one-colour main mode, are never answered as an observation
    arrays["e_sa2"]["gt"][:] = 0
    reasons = viewer.automatic_reasons(viewer.Display(manifest["videos"][0], arrays, layers, "sa2"))
    check(reasons == {"o1": "no_points", "o2": "no_points", "o3": "no_points", "o4": None}, "[11] no GT point")
    with contextlib.redirect_stdout(io.StringIO()):
        a = viewer.ask_answers(Answers(), viewer.Display(manifest["videos"][0], arrays, layers, "sa2"))
    check(a["support"]["pc3"] == {"answer": "undecidable", "reason": "no_points"}, "[11] nothing to compare")
    layers["sa2"]["norm"].update(lo=1.0, hi=1.0, flat=True)
    reasons = viewer.automatic_reasons(viewer.Display(manifest["videos"][0], arrays, layers, "sa2"))
    check(set(reasons.values()) == {"constant"}, "[11] a one-colour main mode")

    # the cap inside a cell: that cell is 'not done', not 'undecidable'
    log = viewer.ViewLog(tmp / "log3", FakeClock())
    raises(lambda: run_answers(manifest, data, sha, log, minutes=50), "[13] the run stops at the cap", "not done")
    capped = prep.findings(log.records, manifest, sha)
    check(sum(v["videos_done"] for v in capped["layers"].values()) == 2 and not capped["complete"]
          and capped["viewing"]["minutes"] == 150.0, "[13] cells after the cap stay not done; the overrun is reported")
    log.close()


def test_prepare_schema(tmp: Path) -> None:
    good = json.loads(next((tmp / "ok" / "shared").glob("*_prepare.json")).read_text())
    prep.check_shared(good, prep.prepare_spec())
    check(not re.search(r"/|\bv[1-3]\b|primary|\"range\"|\"lo\"", json.dumps(good)), "[11] no path, video or range value")
    for label, edit in {
        "an extra key": lambda p: p.__setitem__("selected_windows", 9),
        "a missing key": lambda p: p.pop("videos"),
        "a list": lambda p: p["explained_variance"]["sa2"]["pc1"].__setitem__("ratio", [0.1, 0.2]),
        "a per-video value": lambda p: p["same_coordinate"]["e"].__setitem__("v1", 3),
        "free text": lambda p: p["checks"].__setitem__("head_ap", "passed, see v2"),
        "a value out of range": lambda p: p["outside_colour_range"]["sa2"].__setitem__("norm", 1.5),
        "NaN": lambda p: p["outside_colour_range"]["sa2"].__setitem__("norm", float("nan")),
        "a bool as a number": lambda p: p.__setitem__("videos", True),
    }.items():
        payload = copy.deepcopy(good)
        edit(payload)
        raises(lambda: prep.check_shared(payload, prep.prepare_spec()), f"[11] prepare: {label}")


# ----------------------------------------------------------------------------
# [12] display and offscreen rendering, [14] imports
# ----------------------------------------------------------------------------


def test_display(tmp: Path) -> None:
    sha = viewer.make_synthetic(tmp / "draw_view", windows=5, per_window=300)
    manifest, data = viewer.verify_view(tmp / "draw_view", sha)
    video, layers = manifest["videos"][0], manifest["layers"]
    d = viewer.Display(video, data["v1"], layers, "decoder_final")
    check(d.window == video["primary_window"] and d.left == "probability"
          and not any("gt" in a["name"] or "judgement" in a["name"] for a in d.actors()),
          "[12] starts at the primary window with P, without GT")
    check(not d.deviates, "[12] the start view is the planned one")
    check("Overlapping" not in d.texts()[2], "[12] no overlap note for one window")
    d.toggle_all()
    check(d.window is None and "Overlapping" in d.texts()[2] and d.deviates, "[12] all windows: overlap note")
    d.toggle_all()
    d.set_layer("stem")
    seen = {d.mode for _ in range(12) if d.step_mode(1) is None}
    check("pc3" not in seen and {"norm", "pc1", "pc2", "intensity", "confidence"} == seen,
          "[12] an undefined component is not reached")
    d.set_layer("sa4")
    d.step_window(1)
    d.toggle_all()
    check(d.window is None and "window unknown" in d.texts()[0], "[12] SA4 has only 'all'")
    s4 = viewer.Display(video, data["v1"], layers, "sa4")
    check(not s4.deviates, "[12] 'all' is the planned view of SA4")
    check(all(t.isascii() for t in (*d.texts(), viewer.KEY_HELP)), "[12] the window texts are ASCII")

    try:
        import pyvista as pv
    except ImportError:
        check(False, "[12] pyvista is not importable: the offscreen check did not run")
        return
    log = viewer.ViewLog(tmp / "log4", FakeClock())
    session = viewer.Session(log, viewer.Display(video, data["v1"], layers, "decoder_final"), sha)
    plotter, names, guard, keys = viewer.build_plotter(pv, session, off_screen=True)
    check("probability_0" in names and "feature_1" in names and not any(n.startswith("gt") for n in names),
          "[12] actors at the start")
    plotter.camera_position = [(2.0, 1.0, 1.5), (0.1, 0.0, 0.0), (0.0, 0.0, 1.0)]
    before = [viewer.camera_list(r.camera_position) for r in plotter.renderers]
    check(None not in before and before[0] == before[1], "[12] the two panels share one readable view")
    image = plotter.screenshot(return_img=True)                 # in memory, synthetic
    check(int((image.min(axis=2) < 200).sum()) > 500, "[12] something is drawn")
    for key in ("m", "g", "g", "n", "l", "6", "u", "7", "8", "k", "5", "h"):
        guard(lambda k=key: session.act(keys[k]))()
        after = [viewer.camera_list(r.camera_position) for r in plotter.renderers]
        check(after == before, f"[12] the view does not move (key {key})")
    check(session.error is None, "[12] no error in the callbacks")
    left = plotter.renderers[0].actors
    check({"header_0", "keys", "clock", "legend_0"} <= set(left), "[12] texts and legend")
    guard(session.toggle_pause)()
    check(not names, "[12] the window is empty while paused")
    guard(session.toggle_pause)()

    def fail() -> None:
        raise OSError("synthetic")
    guard(fail)()
    check(isinstance(session.error, OSError) and not names and "ERROR" in session.display.texts()[0],
          "[12] a failing callback empties the window and is kept")
    plotter.close()
    session.close()
    log.close()


def test_static() -> None:
    source = (REPO_ROOT / "view_stage5_s5_19_2.py").read_text(encoding="utf-8")
    modules = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
    check(modules <= {"__future__", "argparse", "datetime", "fcntl", "hashlib", "io", "json", "os", "sys", "time",
                      "pathlib", "typing", "numpy", "pyvista"}, f"[14] only the allowed modules ({sorted(modules)})")
    pinned = prep.Contract()
    check(prep.S519P1_SHARED.is_dir() and all(viewer.sha256_bytes(p.read_bytes()) == h for p, h in (
        (prep.EXTRACT_JSON, pinned.extract_sha256), (prep.PROBE_JSON, pinned.probe_sha256))),
          "[8] the pinned shared JSONs are the ones in the repository")
    extract, probe = json.loads(prep.EXTRACT_JSON.read_text()), json.loads(prep.PROBE_JSON.read_text())
    rows = {p: (extract["points"][p.lower()], extract["positives"][p.lower()],
                probe["point"][prep.AP_POSITION[p]]["gt_frames"]["points"]) for p in prep.SETS}
    check(rows == dict(pinned.counts) and extract["npz_bytes"] == pinned.npz_bytes
          and extract["npz_sha256"] == pinned.npz_sha256 and pinned.windows * pinned.cap == rows["E"][0],
          "[8] the pinned counts follow the shared records")


def main() -> int:
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="s5_19_2_") as name:
        tmp = Path(name)
        for title, test in (("prepare end to end", lambda: test_prepare(tmp)), ("stops", lambda: test_stops(tmp)),
                            ("PCA, ranges, counts", test_numbers), ("modified view data", lambda: test_tamper(tmp)),
                            ("viewing time", lambda: test_time(tmp)), ("findings", lambda: test_findings(tmp)),
                            ("prepare schema", lambda: test_prepare_schema(tmp)),
                            ("display", lambda: test_display(tmp)), ("static", test_static)):
            print(f"- {title}")
            try:
                test()
            except Exception as error:  # noqa: BLE001 -- one broken group is a failure, not the end of the run
                import traceback
                traceback.print_exc()
                check(False, f"{title}: raised {error.__class__.__name__}")
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    for label in FAILURES:
        print(f"  FAILED: {label}")
    if not FAILURES:
        print("All S5-19.2 synthetic checks passed.")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
