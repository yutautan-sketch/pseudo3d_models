from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import analyze_stage5_s5_19_p1 as cli  # noqa: E402
import evaluate_stage5_geometry as geo  # noqa: E402
from checks.dummy import check_dummy_geometry_cli_guard as base  # noqa: E402  (synthetic world builders only)
from stage5.s519.evaluation import SplitPrediction, VideoPrediction  # noqa: E402
from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory  # noqa: E402
from stage5.s519p1 import sampling as smp  # noqa: E402
from stage5.s519p1 import shared_schema as ss  # noqa: E402
from stage5.utils import geometry_inputs as gi  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 synthetic end-to-end check of analyze_stage5_s5_19_p1.py on the S5-17 synthetic world (3 validation
# videos): 6 runs (C0 / C1-1 x seeds 42 / 100 / 200) under two run roots, 24 evaluation directories written by
# the S5-19 writer, metrics.json, manifests, aux_best.json, pins, and the 24 S19-11-style geometry records made
# by the existing diagnose-s519. numpy / h5py / torch import (the S5-19 writer); no real data, no GPU.
#
#   [1] check-inputs, decompose, sample, distances succeed (sample: exit 4, 3 per cell with 3 videos)
#   [2] decompose values equal an independent recount from the predictions written
#   [3] distances: the FP-subset classes equal the existing records (else it would stop)
#   [4] shared JSONs: no identity, alias, absolute path; private files 0600 in a 0700 directory
#   [5] refusals with nothing shared: tampered manifest pin, aux best pin, missing geometry record, missing
#       run, wrong decompose hash, an existing private record; scrubbed stderr
#   [6] the privacy gate refuses an alias in a shared payload
#   [7] shared schema (report 9.3 S191-R4): the four shared JSONs pass their schema bound to the verified inputs;
#       unknown top-level / nested keys, per-video rows, coordinate arrays, wrong schema and types are refused by
#       write_shared with nothing written
#   [9] sample supersede (report 13.2): balanced per cell; an independent_v1 record of the same decompose record is
#       replaced with the same pairs; a wrong hash, a tampered record or a record of the current rule stop
#   [8] private files (report 9.3 S191-R6): records and the traceback of an unexpected error are 0600 under a
#       permissive umask (022); the label-wide AP is kept apart from the common-video counts (S191-R5)
# Run on the real machine (Policy 6.2).
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
SEEDS = (42, 100, 200)
AUX = {("C0", 42): 11, ("C0", 100): 16, ("C0", 200): 16, ("C1-1", 42): 17, ("C1-1", 100): 14, ("C1-1", 200): 13}


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_seed(label: str) -> int:
    return int(sha_text(label)[:8], 16)


def make_prediction(arrays, label: str, k: int, h5_index: int) -> VideoPrediction:
    rng = np.random.default_rng(label_seed(label) + k)
    labels = arrays["point_label"].astype(np.int64)
    prob = base.prediction(arrays, seed=label_seed(label) % 1000 + k)["prob_femur"].astype(np.float64)
    gt = np.flatnonzero(labels == 1)
    background = np.flatnonzero(labels == 0)
    prob[rng.choice(gt, size=int(len(gt) * rng.uniform(0.05, 0.3)), replace=False)] = 0.2
    prob[rng.choice(background, size=int(len(background) * rng.uniform(0.005, 0.03)), replace=False)] = 0.9
    prob = prob.astype(np.float32)
    pred = (prob > 0.5).astype(np.uint8)
    votes = gi.expected_vote_count(arrays["frame_order"], window_size=16, stride=8, include_tail=True).astype(np.int32)
    supervised = arrays["valid_mask"].astype(bool) & (labels != -1)
    return VideoPrediction(h5_index=h5_index, num_windows=1, prob_femur=prob, pred_label=pred, vote_count=votes,
                           labels=labels, supervised=supervised, window_min=prob, window_max=prob,
                           window_pos=pred == 1, window_neg=pred == 0)


class Runs:
    def __init__(self, root: Path, world: base.World) -> None:
        self.root, self.world = root, world
        self.roots = {"m1": root / "runs_m1", "memo": root / "runs_memo"}
        self.val_paths = [world.teacher[i] for i in base.VAL_IDS]
        self.sanity_paths = [world.teacher[i] for i in base.SANITY_IDS]
        self.truth: dict[str, dict[str, dict[str, int]]] = {}
        pins = {"schema": cli.PINS_SCHEMA, "meaning": "synthetic", "presets": list(cli.PRESETS),
                "seeds": list(SEEDS), "fixed_epochs": list(cli.FIXED_EPOCHS), "runs": {}}
        for preset in cli.PRESETS:
            for seed in SEEDS:
                pins["runs"][f"s519_{preset}_seed{seed}"] = self._run(preset, seed)
        self.pins = root / "pins.json"
        self.pins.write_text(json.dumps(pins, indent=2), encoding="utf-8")
        self.geometry = root / "geometry_private"
        for run in pins["runs"].values():
            for item in run["labels"]:
                self._diagnose(run, item)

    def _run(self, preset: str, seed: int) -> dict:
        name = f"s519_{preset}_seed{seed}"
        role = "m1" if seed == 42 else "memo"
        directory = self.roots[role] / name
        identity = RunIdentity(name, "a001", preset, seed, sha_text("active" + preset), sha_text(f"contract{seed}"),
                               "synthetic", file_sha256(self.world.pins.parent / "manifest.json"),
                               list_identity_sha256([self.world.teacher[i] for i in base.TRAIN_IDS]),
                               list_identity_sha256(self.val_paths))
        labels = []
        for epoch, kind in [(e, "fixed") for e in cli.FIXED_EPOCHS] + [(AUX[(preset, seed)], "aux_best")]:
            label = f"{preset}_s{seed:03d}_e{epoch:02d}" + ("_best" if kind == "aux_best" else "")
            epoch_dir = directory / "epochs" / f"epoch_{epoch:04d}"
            epoch_dir.mkdir(parents=True)
            checkpoint = epoch_dir / "checkpoint.pt"
            checkpoint.write_bytes(f"synthetic {label}".encode())
            sha = file_sha256(checkpoint)
            validation = [make_prediction(self.world.arrays, label, k, k) for k in range(len(self.val_paths))]
            splits = [SplitInput("validation", SplitPrediction(videos=validation), self.val_paths)]
            if kind == "fixed":
                sanity = [make_prediction(self.world.arrays, label, 50 + k, k) for k in range(len(self.sanity_paths))]
                splits.insert(0, SplitInput("train_sanity", SplitPrediction(videos=sanity), self.sanity_paths))
            write_evaluation_directory(
                epoch_dir / "evaluation", label=label, epoch=epoch, checkpoint_path=checkpoint, checkpoint_sha256=sha,
                run=identity, splits=splits,
                sanity_list_sha256=file_sha256(self.world.sanity_list) if kind == "fixed" else None,
                window={"size_frames": 16, "stride_frames": 8, "include_tail": True},
                git={"head": "synthetic", "dirty": False}, generation="training_retained")
            per_video, truth = [], {}
            for k, v in enumerate(validation):
                counts = gi.confusion_counts(v.labels, v.supervised, v.pred_label.astype(bool))
                entry = {"h5_index": k, "tp": counts["true_positive_count"], "fp": counts["false_positive_count"],
                         "fn": counts["false_negative_count"], "tn": counts["true_negative_count"],
                         "ap": {"value": 0.1 + 0.01 * k + (label_seed(label) % 97) / 1000.0}}
                per_video.append(entry)
                truth[base.VAL_IDS[k]] = {x: entry[x] for x in ("tp", "fp", "fn")}
            self.truth[label] = truth
            metrics = epoch_dir / "metrics.json"
            metrics.write_text(json.dumps({"validation": {"per_video": per_video, "overall": {"pooled": {
                "ap": {"value": 0.05}, "recall_at_fpr": {"0.10": {"value": 0.5}}}}}}), encoding="utf-8")
            manifest = directory / "manifests" / f"epoch_{epoch:04d}_complete.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({"checkpoint": {"sha256": sha}, "files": {"permanent": {
                str(Path("epochs") / f"epoch_{epoch:04d}" / "metrics.json"): file_sha256(metrics)}}}), encoding="utf-8")
            labels.append({"label": label, "epoch": epoch, "kind": kind, "checkpoint_sha256": sha,
                           "manifest_sha256": file_sha256(manifest)})
        best = labels[-1]
        aux = directory / "aux_best.json"
        aux.write_text(json.dumps({"status": "selected", "epoch": best["epoch"], "evaluation_label": best["label"],
                                   "alias_of_fixed_epoch": False}), encoding="utf-8")
        return {"preset": preset, "run_seed": seed, "run_root_role": role, "aux_best_sha256": file_sha256(aux),
                "source_record": {"path": "synthetic", "sha256": "0" * 64}, "labels": labels}

    def _diagnose(self, run: dict, item: dict) -> None:
        directory = self.roots[run["run_root_role"]] / f"s519_{run['preset']}_seed{run['run_seed']}"
        evaluation = directory / "epochs" / f"epoch_{item['epoch']:04d}" / "evaluation"
        argv = ["diagnose-s519", *self.world.common(), "--intermediate_root", str(self.world.root / "inter"),
                "--intermediate_suffix", base.INTER_SUFFIX, "--evaluation_dir", str(evaluation),
                "--checkpoint_label", item["label"], "--expected_epoch", str(item["epoch"]),
                "--expected_checkpoint_sha256", item["checkpoint_sha256"], "--coordinate_mode", "pixel",
                "--private_out_dir", str(self.geometry),
                "--shared_json", str(self.root / "geometry_shared" / f"{item['label']}.json"),
                "--min_validation_evaluable", "1"]
        with contextlib.redirect_stdout(io.StringIO()):
            code = geo.main(argv)
        if code != 0:
            raise RuntimeError(f"synthetic diagnose-s519 failed for {item['label']}")

    def args(self, command: str, out: Path, shared: Path, *, pins: Path | None = None,
             geometry: Path | None = None, m1: Path | None = None) -> list[str]:
        argv = [command, *self.world.common(), "--pins", str(pins or self.pins),
                "--run_root_m1", str(m1 or self.roots["m1"]), "--run_root_memo", str(self.roots["memo"]),
                "--geometry_private_dir", str(geometry or self.geometry),
                "--intermediate_root", str(self.world.root / "inter"), "--intermediate_suffix", base.INTER_SUFFIX,
                "--private_out_dir", str(out), "--shared_json", str(shared)]
        if command == "distances":
            argv += ["--coordinate_mode", "pixel"]
        return argv


def run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def printed(stdout: str, key: str) -> str | None:
    match = re.search(rf"^{key} ([0-9a-f]{{64}})$", stdout, flags=re.MULTILINE)
    return match.group(1) if match else None


def shared_clean(path: Path, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    check(not contains_video_identity(text), f"{label}: no video identity in the shared JSON")
    check(not re.search(r"validation_\d{2}|train_core_\d{3}", text), f"{label}: no alias in the shared JSON")
    check("/tmp" not in text and str(Path(tempfile.gettempdir())) not in text and '"/' not in text,
          f"{label}: no absolute path in the shared JSON")


def private_modes(directory: Path, label: str) -> None:
    check(stat.S_IMODE(directory.stat().st_mode) == 0o700, f"{label}: private directory 0700")
    for path in directory.glob("*.json"):
        check(stat.S_IMODE(path.stat().st_mode) == 0o600, f"{label}: {path.name} 0600")


def stderr_clean(err: str, root: Path, label: str) -> None:
    check(not contains_video_identity(err) and str(root) not in err, f"{label}: stderr scrubbed")


def refused(runs: Runs, root: Path, label: str, argv_fn, expect: int = 2) -> None:
    out, shared = root / f"refuse_{label}", root / f"refuse_{label}.json"
    code, _stdout, err = run(argv_fn(out, shared))
    check(code == expect, f"refusal {label}: exit {code} (expected {expect})")
    check(not shared.exists(), f"refusal {label}: nothing shared")
    stderr_clean(err, root, f"refusal {label}")


def test_success(runs: Runs, root: Path) -> None:
    # [1] check-inputs
    out = root / "private"
    code, stdout, err = run(runs.args("check-inputs", out, root / "shared" / "check.json"))
    check(code == 0, f"check-inputs exit {code}: {err.strip()}")
    shared = json.loads((root / "shared" / "check.json").read_text(encoding="utf-8"))
    check(shared["runs_verified"] == 6 and shared["labels_verified"] == {"fixed": 18, "aux_best": 6}
          and shared["geometry_records_verified"] == 24 and shared["validation_videos"]["loaded"] == 3,
          "check-inputs counts")
    private = json.loads((out / cli.PRIVATE_NAME["check_inputs"]).read_text(encoding="utf-8"))
    sizes = private["video_sizes"]
    check(len(sizes) == 3 and all(v["frames"] == base.N_FRAMES and 0 < v["max_frame_points"] <= v["points"]
                                  and v["max_frame_gt_points"] <= v["gt_points"] for v in sizes.values())
          and private["prediction_reads_for_distances"] == 2 * 12 * 3,
          "check-inputs keeps video sizes and the prediction read count private")
    check("video_sizes" not in json.dumps(shared) and "max_frame_points" not in json.dumps(shared),
          "check-inputs shares no size statistic")
    shared_clean(root / "shared" / "check.json", "check-inputs")
    # [1][2] decompose
    code, stdout, err = run(runs.args("decompose", out, root / "shared" / "decompose.json"))
    check(code == 0, f"decompose exit {code}: {err.strip()}")
    digest = printed(stdout, "decompose_record_sha256")
    record = out / cli.PRIVATE_NAME["decompose"]
    check(digest == file_sha256(record), "decompose prints its record hash")
    shared = json.loads((root / "shared" / "decompose.json").read_text(encoding="utf-8"))
    check(len(shared["fixed"]) == 9 and len(shared["aux_best"]) == 3, "decompose cells: 9 fixed, 3 aux best")
    for name, cell in shared["fixed"].items():
        seed, epoch = int(name[1:4]), int(name[6:8])
        for preset in cli.PRESETS:
            truth = runs.truth[f"{preset}_s{seed:03d}_e{epoch:02d}"]
            pooled = cell["pooled_common_videos"][preset]
            check(pooled["tp"] == sum(v["tp"] for v in truth.values())
                  and pooled["n_pred_valid"] == sum(v["tp"] + v["fp"] for v in truth.values()),
                  f"decompose {name} {preset}: pooled counts equal the recount")
    check(all(c["label_overall"]["same_videos_as_common"] and c["label_overall"]["C0"]["ap"] == 0.05
              and c["label_overall"]["ap_difference"] == 0.0 for c in shared["fixed"].values()),
          "decompose: label-wide AP apart from the common-video counts (no empty video: same sets)")
    check(set(shared["seed_means"]) == {"epoch_05", "epoch_10", "epoch_20", "aux_best"}, "decompose seed means")
    check(shared["seed_means"]["epoch_05"]["point_recall"]["videos_by_defined_seed_count"]["3"] == 3,
          "decompose seed means use all three seeds")
    shared_clean(root / "shared" / "decompose.json", "decompose")
    # [1] sample
    refused(runs, root, "sample_wrong_hash", lambda o, s: ["sample", "--decompose_record", str(record),
                                                          "--decompose_record_sha256", "0" * 64,
                                                          "--private_out_dir", str(o), "--shared_json", str(s)])
    code, stdout, err = run(["sample", "--decompose_record", str(record), "--decompose_record_sha256", digest,
                             "--private_out_dir", str(out), "--shared_json", str(root / "shared" / "sample.json")])
    sample = json.loads((root / "shared" / "sample.json").read_text(encoding="utf-8"))
    check(code == 4 and sample["n_pairs"] == 27 and sample["expected_pairs"] == 54,
          f"sample with 3 videos: exit 4, 27 of 54 ({code}, {sample.get('n_pairs')})")
    check(all(c["shortfall_reason"] == "fewer_than_6_finite_candidates" for c in sample["cells"].values()),
          "sample shortfall recorded per cell")
    check(sample["assignment_rule"] == "balanced_per_cell_v2" and sample["supersedes"] is None
          and all(abs(v["A_is_C0"] - v["A_is_C1-1"]) <= 1 for v in sample["assignment_counts_per_cell"].values()),
          "sample: balanced per cell (3 pairs: 2 / 1)")
    plan = json.loads((out / cli.PRIVATE_NAME["sample"]).read_text(encoding="utf-8"))["plan"]
    check(printed(stdout, "plan_sha256") == plan["plan_sha256"] == sample["plan_sha256"], "sample plan hash printed")
    shared_clean(root / "shared" / "sample.json", "sample")
    # [1][3] distances
    code, stdout, err = run(runs.args("distances", out, root / "shared" / "distances.json"))
    check(code == 0, f"distances exit {code}: {err.strip()}")
    shared = json.loads((root / "shared" / "distances.json").read_text(encoding="utf-8"))
    check(len(shared["fixed"]) == 9 and len(shared["aux_best"]) == 3, "distances cells")
    cell = shared["fixed"]["s042_e05"]
    check(cell["videos"] == 3 and sum(cell["conditions"]["C0"]["frames"].values()) == 3 * base.N_FRAMES,
          "distances frame states cover every frame")
    shared_clean(root / "shared" / "distances.json", "distances")
    private_modes(out, "private outputs")
    check(stat.S_IMODE(os.stat(root / "shared" / "decompose.json").st_mode) == 0o644,
          "the CLI creates the shared JSON by the umask (022 here; the launcher sets 0444 afterwards)")
    # [5] an existing private record is not overwritten
    code, _stdout, err = run(runs.args("decompose", out, root / "shared" / "decompose_again.json"))
    check(code == 2 and not (root / "shared" / "decompose_again.json").exists(), "an existing record stops")


def test_refusals(runs: Runs, root: Path) -> None:
    pins = json.loads(runs.pins.read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(pins))
    bad["runs"]["s519_C1-1_seed100"]["labels"][1]["manifest_sha256"] = "f" * 64
    bad_manifest = root / "pins_bad_manifest.json"
    bad_manifest.write_text(json.dumps(bad), encoding="utf-8")
    refused(runs, root, "manifest_pin", lambda o, s: runs.args("check-inputs", o, s, pins=bad_manifest))
    bad = json.loads(json.dumps(pins))
    bad["runs"]["s519_C0_seed200"]["aux_best_sha256"] = "e" * 64
    bad_aux = root / "pins_bad_aux.json"
    bad_aux.write_text(json.dumps(bad), encoding="utf-8")
    refused(runs, root, "aux_pin", lambda o, s: runs.args("decompose", o, s, pins=bad_aux))
    partial = root / "geometry_partial"
    shutil.copytree(runs.geometry, partial)
    for path in partial.glob("geometry_diagnosis_C1-1_s042_e10*"):
        path.unlink()
    refused(runs, root, "geometry_missing", lambda o, s: runs.args("distances", o, s, geometry=partial))
    empty_root = root / "runs_empty"
    empty_root.mkdir()
    refused(runs, root, "run_missing", lambda o, s: runs.args("check-inputs", o, s, m1=empty_root))
    # [6]
    try:
        cli.write_shared(root / "alias.json", {"schema": "x", "limits": [], "git": {}, "rows": {"validation_01": 1}},
                         "decompose", ss.SharedContext(3, (), (), (), (42,), ()))
        check(False, "an alias in a shared payload is refused")
    except geo.PrivacyError:
        check(not (root / "alias.json").exists(), "an alias in a shared payload is refused")


def sample_cells(record: dict) -> dict:
    """The CLI's candidate lists, restated for the synthetic superseded record."""
    cells = {}
    for name, cell in record["cells"].items():
        match = re.fullmatch(r"s(\d{3})_e(\d{2})", name)
        if match:
            seed, epoch = int(match.group(1)), int(match.group(2))
            diffs = cell["differences"][smp.EPOCH_METRIC[epoch][0]]
            cells[(seed, epoch)] = [(a, diffs.get(a)) for a in record["order"]]
    return cells


def test_supersede(root: Path) -> None:
    # [9]
    out = root / "private"
    record = out / cli.PRIVATE_NAME["decompose"]
    digest = file_sha256(record)
    cells = sample_cells(json.loads(record.read_text(encoding="utf-8")))
    old_plan = smp.build_plan(cells, assignment_rule=smp.ASSIGNMENT_V1)
    old_dir = root / "old_sample"
    old_dir.mkdir()
    old = old_dir / "old.json"
    old.write_text(json.dumps({"plan": old_plan, "labels": {}, "decompose_record_sha256": digest}), encoding="utf-8")
    old_sha = file_sha256(old)

    def argv(o, s, path=old, sha=None):
        return ["sample", "--decompose_record", str(record), "--decompose_record_sha256", digest,
                "--supersedes_sample_record", str(path), "--supersedes_sample_record_sha256", sha or file_sha256(path),
                "--private_out_dir", str(o), "--shared_json", str(s)]
    new_out, new_shared = root / "supersede_ok", root / "shared" / "sample_supersede.json"
    code, stdout, err = run(argv(new_out, new_shared))
    shared = json.loads(new_shared.read_text(encoding="utf-8")) if new_shared.exists() else {}
    new_plan = json.loads((new_out / cli.PRIVATE_NAME["sample"]).read_text(encoding="utf-8"))["plan"] \
        if (new_out / cli.PRIVATE_NAME["sample"]).exists() else {}
    check(code == 4 and (shared.get("supersedes") or {}).get("plan_sha256") == old_plan["plan_sha256"]
          and shared["supersedes"]["before_viewing"] is True and printed(stdout, "supersedes_plan_sha256"),
          f"supersede: recorded with the old plan hash ({code}: {err.strip()})")
    check({(p["cell"], p["key"]) for p in new_plan.get("pairs", [])} == {(p["cell"], p["key"]) for p in old_plan["pairs"]},
          "supersede: same selected pairs")
    check(old.is_file() and file_sha256(old) == old_sha, "supersede: the old record is kept unchanged")
    refused_sample = lambda label, fn: refused(None, root, label, fn)  # noqa: E731
    refused_sample("supersede_wrong_hash", lambda o, s: argv(o, s, sha="0" * 64))
    bad = json.loads(old.read_text(encoding="utf-8"))
    bad["plan"]["pairs"][0]["key"] = "validation_99"
    tampered = old_dir / "tampered.json"
    tampered.write_text(json.dumps(bad), encoding="utf-8")
    refused_sample("supersede_tampered", lambda o, s: argv(o, s, path=tampered))
    current = new_out / cli.PRIVATE_NAME["sample"]
    refused_sample("supersede_current_rule", lambda o, s: argv(o, s, path=current))


def contexts(runs: Runs, root: Path) -> dict[str, ss.SharedContext]:
    args = cli.parse_args(runs.args("decompose", root / "ctx_private", root / "ctx.json"))
    verified = cli.verify_all(args)
    decompose = json.loads((root / "private" / cli.PRIVATE_NAME["decompose"]).read_text(encoding="utf-8"))
    sample_cells = tuple(sorted(k for k in decompose["cells"] if re.fullmatch(r"s\d{3}_e\d{2}", k)))
    return {"check_inputs": cli.shared_context(verified, args),
            "decompose": cli.shared_context(verified, args, rules=cli.decompose_rules()),
            "sample": ss.SharedContext(n_videos=len(decompose["order"]), labels=(), fixed_cells=sample_cells,
                                       aux_cells=(), seeds=SEEDS, limits=cli.SAMPLE_LIMITS),
            "distances": cli.shared_context(verified, args, rules=cli.distance_rules())}


def test_schema(runs: Runs, root: Path) -> None:
    # [7]
    files = {"check_inputs": "check.json", "decompose": "decompose.json", "sample": "sample.json",
             "distances": "distances.json"}
    ctx = contexts(runs, root)
    payloads = {c: json.loads((root / "shared" / f).read_text(encoding="utf-8")) for c, f in files.items()}
    for command, payload in payloads.items():
        try:
            ss.validate(command, payload, ctx[command], cli.SCHEMA[command])
            check(True, f"{command}: the shared JSON passes its schema")
        except ss.SharedSchemaError as error:
            check(False, f"{command}: the shared JSON passes its schema ({error})")
    first = {"decompose": "s042_e05", "distances": "s042_e05"}

    def cases(command: str) -> dict:
        out = {"wrong schema": lambda v: v.update(schema="stage5_other_v1"),
               "unknown top-level key": lambda v: v.update(extra=1),
               "bool as a count": None,
               "limits changed": lambda v: v.update(limits=["free text"])}
        if command == "check_inputs":
            out["bool as a count"] = lambda v: v.update(runs_verified=True)
            out["per-video map"] = lambda v: v["validation_videos"].update(sizes={"v1": 10})
        elif command == "sample":
            out["bool as a count"] = lambda v: v.update(n_pairs=True)
            out["keys in a cell"] = lambda v: next(iter(v["cells"].values())).update(keys=["k"])
        else:
            cell = first[command]
            out["bool as a count"] = lambda v: v["fixed"][cell].update(videos=True)
            out["per-video rows"] = lambda v: v["fixed"][cell].update(rows={"k": {"tp": 1}})
            out["coordinate array"] = lambda v: v["fixed"][cell]["conditions" if command == "distances"
                                                                else "pooled_common_videos"]["C0"].update(
                xy=[[0.0, 0.0], [1.0, 1.0]])
            out["unknown cell"] = lambda v: v["fixed"].update(s999_e05=v["fixed"][cell])
        return out

    for command, payload in payloads.items():
        for index, (name, fn) in enumerate(cases(command).items()):
            value = json.loads(json.dumps(payload))
            fn(value)
            target = root / "schema_refused" / f"{command}_{index:02d}.json"
            try:
                cli.write_shared(target, value, command, ctx[command])
                check(False, f"{command}: refused {name}")
            except ss.SharedSchemaError:
                check(not target.exists(), f"{command}: refused {name}, nothing written")
    target = root / "schema_ok" / "decompose.json"
    cli.write_shared(target, payloads["decompose"], "decompose", ctx["decompose"])
    check(target.is_file(), "write_shared writes a payload that passes privacy and schema")


def test_private_modes(runs: Runs, root: Path) -> None:
    # [8] an unexpected error under umask 022: the traceback is 0600 from creation
    out = root / "unexpected"
    original = cli.verify_all

    def boom(args):
        raise RuntimeError(f"synthetic failure near {root}")
    cli.verify_all = boom
    try:
        code, _stdout, err = run(runs.args("check-inputs", out, root / "unexpected.json"))
    finally:
        cli.verify_all = original
    trace = out / "error_traceback_DO_NOT_SHARE.txt"
    check(code == 3 and trace.is_file() and stat.S_IMODE(trace.stat().st_mode) == 0o600,
          "an unexpected error leaves a 0600 traceback under umask 022")
    check(str(root) not in err and not (root / "unexpected.json").exists(), "the unexpected error shares nothing")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="s5_19_p1_") as tmp:
        root = Path(tmp)
        (root / "world").mkdir()
        world = base.World(root / "world")
        runs = Runs(root, world)
        print("- success path")
        test_success(runs, root)
        print("- refusals")
        test_refusals(runs, root)
        print("- shared schema")
        test_schema(runs, root)
        print("- sample supersede")
        test_supersede(root)
        print("- private modes")
        test_private_modes(runs, root)
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-19.1 CLI checks passed.")
    return 0


if __name__ == "__main__":
    os.umask(0o022)
    raise SystemExit(main())
