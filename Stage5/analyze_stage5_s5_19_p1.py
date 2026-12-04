from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import evaluate_stage5_geometry as geo  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.geometry import metrics as mt  # noqa: E402
from stage5.geometry.frame_geometry import group_by_frame  # noqa: E402
from stage5.geometry.types import GeometryContractError, InputUnevaluable  # noqa: E402
from stage5.s519 import evaluation_records as er  # noqa: E402
from stage5.s519p1 import decompose as dc  # noqa: E402
from stage5.s519p1 import distance as dist  # noqa: E402
from stage5.s519p1 import sampling as smp  # noqa: E402
from stage5.s519p1 import shared_schema as ss  # noqa: E402
from stage5.utils.file_list_mode import FixedListError  # noqa: E402
from stage5.utils.geometry_inputs import InputContractError, single_identity  # noqa: E402
from stage5.utils.split_contract import SplitContractError  # noqa: E402
from stage5.utils.split_identity import ArtifactCoverage, IdentityError, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19.1 S19.1-1 / S19.1-2: C0 vs C1-1 from the predictions the S5-19 trainer kept. CPU only; no training, no
# GPU, no re-inference, no image is read. Rules: docs/stage5/s5-19.1/stage5_s5_19_1_investigation_policy.md
# (version 3) 3.1, 6.1-6.4, 10, 11.
#
#   check-inputs  report 1.3.2 items 1-4: the 6 runs (manifest and aux-best hashes against the pins copied from
#                 the shared run records), the 24 evaluation directories (verify_evaluation_directory, roles,
#                 h5_metrics / summary membership), each label's metrics.json (hash listed in the manifest), the
#                 24 S19-11 private geometry records (generation coverage, label, checkpoint), and the 18
#                 validation videos (teacher H5, intermediate attrs, crop transform)
#   decompose     B: per-video counts, remote FP classes, positive volume and AP; cell aggregates, concentration
#                 (k = 3) and 3-seed means; fixed epochs (9 cells, 162 pairs) and aux best (3 cells, 54 pairs)
#                 apart
#   sample        C: the 54-pair visual sample from the decompose record (whose SHA-256 must be given), A/B
#                 assignment and display order from a fixed seed; the plan hash is printed before any viewing
#   distances     G: two-direction nearest distances on the common frames, states, transitions, uncovered GT,
#                 coverage, FP-subset consistency with the S19-11 records (a difference stops)
#
# Every input is verified before use and a failed check stops (exit 2); a missing value is never counted as
# done. Inputs are named explicitly (two run roots and the S19-11 geometry directory); nothing is found by
# listing a directory. Private outputs (0700 / 0600, never overwritten) hold per-video rows and aliases;
# shared JSONs hold cell aggregates only; before they are written they pass the privacy check (no identity,
# alias, path) and the command's shared schema (stage5/s519p1/shared_schema.py: exact keys, types, ranges, closed
# key sets, no free text, report 9.3 S191-R4). stdout carries counts and hashes; errors are scrubbed and tracebacks go to the private directory.
# ----------------------------------------------------------------------------

PINS_SCHEMA = "stage5_s5_19_p1_pins_v1"
DEFAULT_PINS = REPO_ROOT / "checks" / "real_h5" / "s5_19_p1_pins.json"
SCHEMA = {name: f"stage5_s5_19_1_{name}_v1" for name in ("check_inputs", "decompose", "sample", "distances")}
SCHEMA["sample"] = "stage5_s5_19_1_sample_v2"     # report 13.2: assignment rule, per-cell counts, supersedes
PRIVATE_NAME = {name: f"s5_19_p1_{name}_DO_NOT_SHARE.json" for name in SCHEMA}
FIXED_EPOCHS = (5, 10, 20)
PRESETS = ("C0", "C1-1")
SEEDS = (42, 100, 200)
# Report 7.2: a sign is read through the metric's own better direction; "none" = no direction (a volume).
DECOMPOSE_DIRECTION = {"point_recall": "higher", "ap": "higher", "tp": "higher", "fn": "lower", "fp": "lower",
                       "remote_fp": "lower", "n_gt_frame_far": "lower", "n_gt_absent_frame": "lower",
                       "n_gt_near": "none", "n_gt_scale_undefined": "none", "n_pred_valid": "none"}
DISTANCE_DIRECTION = {"pred_to_gt": "lower", "gt_to_pred": "lower", "uncovered_points": "lower",
                      "coverage_rate": "higher", "n_pred_valid": "none"}
_ALIAS = re.compile(r"\b(?:validation_\d{2}|train_core_\d{3})\b")
LIMITS = (
    "Exploratory decomposition for S5-19.1; it does not change the S5-19 decision (C0 kept).",
    "Validation is a development set of 18 videos; seeds are not independent patients (seed 42 M-1, 100/200 memo).",
    "Raw-frame pixels; not mm and not FL accuracy. Cross-video raw-px aggregates are descriptive only.",
    "Signs are signs: the improving direction depends on the metric.",
)
SAMPLE_LIMITS = LIMITS + ("A result-based stratified sample: its counts are not an improvement rate and the 54 pairs "
                          "are not 54 independent cases.",)


def decompose_rules() -> dict[str, Any]:
    return {"remote_fp": "n_gt_frame_far + n_gt_absent_frame (P0)", "difference": "C1-1 - C0",
            "quantile": "linear type 7", "concentration_k": 3,
            "seed_mean": "all seeds finite, else undefined; population = every validation video in manifest order",
            "signs": "positive / negative / zero are signs of C1-1 - C0, not wins or losses",
            "pooled_common_videos": "counts summed over the videos analysed under both conditions",
            "label_overall": "each label's metrics.json pooled AP / Recall@FPR over the videos that label predicted; "
                             "ap_difference only when both sets equal the common videos, else null",
            "better_direction": dict(DECOMPOSE_DIRECTION)}


def distance_rules() -> dict[str, Any]:
    return {"coordinates": "raw frame px (S5-17 CropTransform)", "near_factor": dist.NEAR_FACTOR,
            "main_frames": "common: GT and a prediction under both conditions",
            "point_statistics": list(dist.POINT_STATISTICS), "quantile": "linear type 7",
            "max_pairs_per_block": dist.MAX_PAIRS_PER_BLOCK,
            "seed_mean": "all seeds finite, else undefined; population = every validation video in manifest order",
            "signs": "positive / negative / zero are signs of C1-1 - C0, not wins or losses",
            "better_direction": dict(DISTANCE_DIRECTION)}


class P1Stop(ValueError):
    """An S5-19.1 input or output check failed; the command stops."""


# ----------------------------------------------------------------------------
# pins and targets
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    label: str
    preset: str
    seed: int
    epoch: int
    kind: str                 # fixed | aux_best
    checkpoint_sha256: str
    manifest_sha256: str
    run_name: str


def load_pins(path: Path) -> tuple[dict[str, Any], list[Target]]:
    pins = json.loads(Path(path).read_text(encoding="utf-8"))
    if pins.get("schema") != PINS_SCHEMA:
        raise P1Stop("the pins file has another schema")
    if tuple(pins.get("presets") or ()) != PRESETS or tuple(pins.get("fixed_epochs") or ()) != FIXED_EPOCHS:
        raise P1Stop("the pins name other presets or fixed epochs")
    seeds = tuple(pins.get("seeds") or ())
    if not seeds or len(set(seeds)) != len(seeds):
        raise P1Stop("the pins name no seed or repeat one")
    targets: list[Target] = []
    expected_runs = {f"s519_{p}_seed{s}" for p in PRESETS for s in seeds}
    if set(pins.get("runs") or {}) != expected_runs:
        raise P1Stop("the pins do not name exactly the C0 / C1-1 runs of their seeds")
    for run_name, run in sorted(pins["runs"].items()):
        if run_name != f"s519_{run['preset']}_seed{run['run_seed']}" or run.get("run_root_role") not in ("m1", "memo"):
            raise P1Stop("a pinned run's name, preset, seed or root role is inconsistent")
        kinds = []
        for item in run["labels"]:
            try:
                parsed = er.parse_label(item["label"])
            except er.S519RecordError as error:
                raise P1Stop(f"a pinned label is not an S5-19 label: {error}") from error
            if (parsed["preset"], parsed["run_seed"], parsed["epoch"]) != (run["preset"], run["run_seed"], item["epoch"]) \
                    or parsed["best"] != (item["kind"] == "aux_best"):
                raise P1Stop("a pinned label disagrees with its run, epoch or kind")
            for key in ("checkpoint_sha256", "manifest_sha256"):
                if not re.fullmatch(r"[0-9a-f]{64}", str(item.get(key))):
                    raise P1Stop("a pinned hash is not a SHA-256")
            kinds.append((item["kind"], item["epoch"]))
            targets.append(Target(item["label"], run["preset"], run["run_seed"], item["epoch"], item["kind"],
                                  item["checkpoint_sha256"], item["manifest_sha256"], run_name))
        if sorted(e for k, e in kinds if k == "fixed") != list(FIXED_EPOCHS) or \
                sum(1 for k, _ in kinds if k == "aux_best") != 1:
            raise P1Stop("a pinned run lacks a fixed epoch or does not have exactly one aux best")
    return pins, targets


def run_root(args: argparse.Namespace, pins: dict[str, Any], run_name: str) -> Path:
    role = pins["runs"][run_name]["run_root_role"]
    root = Path(args.run_root_m1 if role == "m1" else args.run_root_memo)
    directory = root / run_name
    if not directory.is_dir():
        raise P1Stop(f"{run_name}: the run directory is not under the named {role} root")
    return directory


# ----------------------------------------------------------------------------
# verification of one run and one label
# ----------------------------------------------------------------------------


def verify_run(directory: Path, run_name: str, pin: dict[str, Any], targets: Sequence[Target]) -> dict[str, Any]:
    aux = directory / "aux_best.json"
    if not aux.is_file() or file_sha256(aux) != pin["aux_best_sha256"]:
        raise P1Stop(f"{run_name}: aux_best.json is missing or differs from the shared run record")
    record = json.loads(aux.read_text(encoding="utf-8"))
    best = [t for t in targets if t.kind == "aux_best"]
    if record.get("status") != "selected" or record.get("evaluation_label") != best[0].label \
            or record.get("epoch") != best[0].epoch or record.get("alias_of_fixed_epoch") is not False:
        raise P1Stop(f"{run_name}: aux_best.json names another best than the pins")
    out: dict[str, Any] = {"aux_best_sha256": pin["aux_best_sha256"], "labels": {}}
    for target in targets:
        manifest = directory / "manifests" / f"epoch_{target.epoch:04d}_complete.json"
        if not manifest.is_file() or file_sha256(manifest) != target.manifest_sha256:
            raise P1Stop(f"{target.label}: the epoch manifest is missing or differs from the shared run record")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if (payload.get("checkpoint") or {}).get("sha256") != target.checkpoint_sha256:
            raise P1Stop(f"{target.label}: the manifest names another checkpoint than the pins")
        metrics_name = str(Path("epochs") / f"epoch_{target.epoch:04d}" / "metrics.json")
        listed = ((payload.get("files") or {}).get("permanent") or {}).get(metrics_name)
        metrics = directory / metrics_name
        if not listed or not metrics.is_file() or file_sha256(metrics) != listed:
            raise P1Stop(f"{target.label}: metrics.json is not the file the manifest lists")
        out["labels"][target.label] = {"manifest_sha256": target.manifest_sha256, "metrics_sha256": listed,
                                       "metrics_path": metrics}
    return out


@dataclass
class Label:
    target: Target
    directory: Path
    ctx: Any                      # geo.Context with this evaluation's generation coverage
    run: Any                      # geo.EvaluationRun
    empty: set
    record: dict[str, Any]
    metrics_path: Path


def verify_label(ctx, target: Target, run_dir: Path, metrics_path: Path) -> Label:
    directory = run_dir / "epochs" / f"epoch_{target.epoch:04d}" / "evaluation"
    try:
        record = er.verify_evaluation_directory(directory, label=target.label, expected_epoch=target.epoch,
                                                expected_checkpoint_sha256=target.checkpoint_sha256)
        collection = er.parse_label(target.label)["collection"]
    except er.S519RecordError as error:
        raise P1Stop(f"{target.label}: {error}") from error
    geo._check_s519_record_roles(ctx, record, collection)
    coverage = ArtifactCoverage.from_json(directory / prov.EVALUATION_COVERAGE_NAME)
    lctx = dataclasses.replace(ctx, contract=dataclasses.replace(ctx.contract, coverage=coverage))
    splits = ["validation"] + (["train_sanity"] if collection == er.COLLECTION_WITH_SANITY else [])
    run, empty = geo.load_evaluation_run_s519(lctx, directory, target.label, target.epoch, target.checkpoint_sha256,
                                              record, splits)
    if run.hash_state["checkpoint"] not in ("match", "unknown"):
        raise P1Stop(f"{target.label}: checkpoint hash state {run.hash_state['checkpoint']}")
    return Label(target, directory, lctx, run, set(empty["validation"]), record, metrics_path)


def geometry_record(ctx, root: Path, label: Label) -> dict[str, Any]:
    """The S19-11 private diagnosis of this label, through its generation coverage, bound to this evaluation."""
    name = label.target.label
    path = root / f"geometry_diagnosis_{name}_DO_NOT_SHARE.json"
    coverage_path = root / geo.geometry_coverage_name(name)
    if not path.is_file() or not coverage_path.is_file():
        raise P1Stop(f"{name}: the S19-11 geometry record or its coverage is missing")
    coverage = ArtifactCoverage.from_json(coverage_path)
    gctx = dataclasses.replace(ctx, contract=dataclasses.replace(ctx.contract, coverage=coverage))
    geo.guard(gctx, [path], geo.PURPOSE_RUN_ARTIFACT)
    record = json.loads(path.read_text(encoding="utf-8"))
    evaluation = record.get("evaluation_provenance") or {}
    if evaluation.get("label") != name or (evaluation.get("checkpoint") or {}).get("sha256") != \
            label.target.checkpoint_sha256 or evaluation.get("generation") != "training_retained":
        raise P1Stop(f"{name}: the geometry record belongs to another evaluation")
    inventory = (record.get("inventory") or {}).get("validation") or {}
    expected = [ctx.alias_of[ctx.identity_of[str(p)]] for p in ctx.validation]
    if inventory.get("listed") != expected:
        raise P1Stop(f"{name}: the geometry inventory is not the fixed validation set")
    if inventory.get("input_failure"):
        raise P1Stop(f"{name}: the geometry record has {len(inventory['input_failure'])} input failure(s)")
    empty_aliases = {ctx.alias_of[i] for i in label.empty}
    if set(inventory.get("empty_no_window") or []) != empty_aliases or \
            set(inventory.get("analysed") or []) != set(expected) - empty_aliases or \
            set(record["prediction_records"]["validation"]) != set(expected) - empty_aliases:
        raise P1Stop(f"{name}: the geometry inventory does not match the evaluation's analysed videos")
    rows = {}
    for alias, item in record["prediction_records"]["validation"].items():
        p0 = item["postprocess"]["P0"]
        rows[alias] = {"fp_classes": {k: int(p0["fp_classes"][k]) for k in dc.FP_CLASSES},
                       "n_fp": int(p0["fp_classes"]["n_fp"]),
                       "presence": {k: int(p0["presence"][k]) for k in ("tp", "fp", "fn")}}
    return {"sha256": file_sha256(path), "rows": rows}


def per_video_metrics(ctx, label: Label) -> dict[str, Any]:
    """Per-video AP from metrics.json, mapped through summary.json's validation order and checked by the counts."""
    metrics = json.loads(label.metrics_path.read_text(encoding="utf-8"))
    files = label.run.summary["validation_files"]
    validation = metrics.get("validation") or {}
    if not isinstance(validation.get("per_video"), list) or "pooled" not in (validation.get("overall") or {}):
        raise P1Stop(f"{label.target.label}: metrics.json has no validation per_video / overall")
    out: dict[str, Any] = {}
    for entry in validation["per_video"]:
        index = int(entry["h5_index"])
        if not 0 <= index < len(files):
            raise P1Stop(f"{label.target.label}: a per-video h5_index is outside the validation list")
        identity = single_identity(Path(files[index]).name, what=f"{label.target.label} metrics #{index}")
        row = label.run.rows.get(("validation", identity))
        if row is None or identity in out:
            raise P1Stop(f"{label.target.label}: metrics.json per_video does not match h5_metrics.csv")
        counts = {"tp": "true_positive_count", "fp": "false_positive_count", "fn": "false_negative_count"}
        if any(int(entry[k]) != int(float(row[c])) for k, c in counts.items()):
            raise P1Stop(f"{label.target.label}: metrics.json per-video counts differ from h5_metrics.csv")
        ap = entry.get("ap")
        out[identity] = {"counts": {k: int(entry[k]) for k in counts},
                         "ap": ap.get("value") if isinstance(ap, dict) else None}
    if set(out) != {i for s, i in label.run.rows if s == "validation"}:
        raise P1Stop(f"{label.target.label}: metrics.json per_video does not cover the predicted videos")
    pooled = validation["overall"]["pooled"]
    overall = {"ap": (pooled.get("ap") or {}).get("value"),
               "recall_at_fpr": {k: (v or {}).get("value") for k, v in (pooled.get("recall_at_fpr") or {}).items()}}
    return {"videos": out, "overall": overall}


# ----------------------------------------------------------------------------
# shared verification of all targets
# ----------------------------------------------------------------------------


@dataclass
class Verified:
    ctx: Any
    pins: dict[str, Any]
    pins_sha256: str
    targets: list[Target]
    labels: dict[str, Label]
    runs: dict[str, Any]
    order: list[str]              # validation aliases in manifest order
    identity_of_alias: dict[str, str]


def verify_all(args: argparse.Namespace) -> Verified:
    pins_path = Path(args.pins)
    pins, targets = load_pins(pins_path)
    ctx = geo.load_context(args, coverage_path=None)
    geo.guard(ctx, ctx.validation, geo.PURPOSE_PRED)
    runs: dict[str, Any] = {}
    labels: dict[str, Label] = {}
    for run_name in sorted(pins["runs"]):
        directory = run_root(args, pins, run_name)
        run_targets = [t for t in targets if t.run_name == run_name]
        runs[run_name] = verify_run(directory, run_name, pins["runs"][run_name], run_targets)
        for target in run_targets:
            labels[target.label] = verify_label(ctx, target, directory,
                                                runs[run_name]["labels"][target.label]["metrics_path"])
    order = [ctx.alias_of[ctx.identity_of[str(p)]] for p in ctx.validation]
    identity_of_alias = {ctx.alias_of[i]: i for i in (ctx.identity_of[str(p)] for p in ctx.validation)}
    return Verified(ctx, pins, file_sha256(pins_path), targets, labels, runs, order, identity_of_alias)


def pairs_of(verified: Verified) -> list[dict[str, Any]]:
    """Fixed pairs (seed x epoch) and one aux-best pair per seed, C0 first."""
    out = []
    seeds = sorted({t.seed for t in verified.targets})
    for seed in seeds:
        for epoch in FIXED_EPOCHS:
            names = {p: f"{p}_s{seed:03d}_e{epoch:02d}" for p in PRESETS}
            out.append({"cell": f"s{seed:03d}_e{epoch:02d}", "kind": "fixed", "seed": seed, "epoch": epoch,
                        "labels": names})
        best = {t.preset: t.label for t in verified.targets if t.seed == seed and t.kind == "aux_best"}
        out.append({"cell": f"s{seed:03d}_aux_best", "kind": "aux_best", "seed": seed, "epoch": None,
                    "labels": best})
    return out


def label_provenance(verified: Verified, name: str) -> dict[str, Any]:
    label = verified.labels[name]
    return {"label": name, "kind": label.target.kind, "epoch": label.target.epoch,
            "checkpoint_sha256_16": label.target.checkpoint_sha256[:16],
            "manifest_sha256_16": label.target.manifest_sha256[:16],
            "evaluation_verified": True, "generation": label.record["generation"],
            "empty_no_window": len(label.empty)}


# ----------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------


def assert_no_alias(text: str) -> None:
    if _ALIAS.search(text):
        raise geo.PrivacyError("the shareable payload contains a per-video alias; nothing was written")


def shared_context(verified: Verified, args: argparse.Namespace, limits: Sequence[str] = LIMITS,
                   rules: dict[str, Any] | None = None) -> ss.SharedContext:
    """The schema binding from the verified inputs (never from the payload)."""
    cells = pairs_of(verified)
    return ss.SharedContext(n_videos=len(verified.order), labels=tuple(sorted(verified.labels)),
                            fixed_cells=tuple(c["cell"] for c in cells if c["kind"] == "fixed"),
                            aux_cells=tuple(c["cell"] for c in cells if c["kind"] == "aux_best"),
                            seeds=tuple(sorted({t.seed for t in verified.targets})), limits=tuple(limits),
                            rules=_jsonable(rules) if rules is not None else None,
                            split_manifest=getattr(args, "split_manifest", None))


def write_shared(path: Path, payload: dict[str, Any], command: str, context: ss.SharedContext) -> str:
    """Privacy check (identity, alias, path), then the command's shared schema; only then is the file written."""
    payload = _jsonable(payload)
    text = geo.assert_shareable(payload)
    assert_no_alias(text)
    ss.validate(command, payload, context, SCHEMA[command])
    path = Path(path)
    if path.exists():
        raise P1Stop("the shared JSON exists; it is not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:      # never replaces a file created meanwhile
        handle.write(text + "\n")
    return file_sha256(path)


def write_private(directory: Path, name: str, payload: dict[str, Any]) -> Path:
    """Exclusive create, 0600 from creation whatever the umask (report 9.3 S191-R6); never overwrites."""
    target = geo.private_dir(Path(directory)) / name
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=geo._json_default, allow_nan=False) + "\n"
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise P1Stop(f"{name} exists; private records are not overwritten") from error
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    return target


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=geo._json_default, allow_nan=False))


# ----------------------------------------------------------------------------
# check-inputs
# ----------------------------------------------------------------------------


def video_size(video) -> dict[str, int]:
    """Point and frame counts of one video (private): what the nearest-neighbour blocks will see."""
    teacher = video.teacher
    frames, counts = np.unique(np.asarray(teacher.frame_order), return_counts=True)
    gt = np.asarray(teacher.valid_mask, dtype=bool) & (np.asarray(teacher.point_label) == 1)
    gt_frames = np.unique(np.asarray(teacher.frame_order)[gt], return_counts=True)[1]
    return {"points": int(counts.sum()), "frames": int(frames.size), "max_frame_points": int(counts.max(initial=0)),
            "gt_points": int(gt.sum()), "max_frame_gt_points": int(gt_frames.max(initial=0))}


def cmd_check_inputs(args: argparse.Namespace) -> int:
    out_dir = geo.private_dir(Path(args.private_out_dir))
    verified = verify_all(args)
    geometry = {name: geometry_record(verified.ctx, Path(args.geometry_private_dir), label)
                for name, label in verified.labels.items()}
    metrics = {name: per_video_metrics(verified.ctx, label) for name, label in verified.labels.items()}
    videos = {"listed": len(verified.order), "loaded": 0, "input_failure": 0}
    failures: dict[str, str] = {}
    sizes: dict[str, Any] = {}           # report 9.4: private only, for the distances time / memory estimate
    for alias in verified.order:
        video = geo.load_video(verified.ctx, verified.identity_of_alias[alias], geo.PURPOSE_PRED, args)
        videos["loaded"] += 1
        if video.input_failure is not None:
            videos["input_failure"] += 1
            failures[alias] = str(video.input_failure)
            continue
        sizes[alias] = video_size(video)
    kinds = [t.kind for t in verified.targets]
    shared = {
        "schema": SCHEMA["check_inputs"],
        "pins_sha256": verified.pins_sha256,
        "runs_verified": len(verified.runs),
        "labels_verified": {"fixed": kinds.count("fixed"), "aux_best": kinds.count("aux_best")},
        "evaluation_directories_verified": len(verified.labels),
        "metrics_verified": len(metrics),
        "geometry_records_verified": len(geometry),
        "empty_no_window_by_label": {n: len(l.empty) for n, l in sorted(verified.labels.items())},
        "validation_videos": videos,
        "contract": {"manifest": args.split_manifest,
                     "validation_identity16": verified.ctx.contract.manifest.lists["validation"]["identity_sha256"][:16]},
        "provenance": {n: label_provenance(verified, n) for n in sorted(verified.labels)},
        "limits": list(LIMITS),
        "git": {"dirty": geo.git_state()["dirty"]},
    }
    private = {"alias_map": {a: {"identity": i, "path": str(verified.ctx.path_of[i])}
                             for a, i in verified.identity_of_alias.items()},
               "geometry_record_sha256": {n: g["sha256"] for n, g in geometry.items()},
               "runs": _jsonable(verified.runs), "input_failure": failures, "video_sizes": sizes,
               "prediction_reads_for_distances": 2 * len(pairs_of(verified)) * len(verified.order),
               "shared": shared}
    record = write_private(out_dir, PRIVATE_NAME["check_inputs"], _jsonable(private))
    digest = write_shared(Path(args.shared_json), shared, "check_inputs", shared_context(verified, args))
    if videos["input_failure"]:
        print(f"check-inputs: STOP {videos['input_failure']} validation video(s) not evaluable")
        return 2
    print(f"check-inputs complete: runs {len(verified.runs)}, labels {len(verified.labels)}, geometry records "
          f"{len(geometry)}, videos {videos['loaded']}/{videos['listed']}")
    print(f"private_record_sha256 {file_sha256(record)}")
    print(f"shared_json_sha256 {digest}")
    return 0


# ----------------------------------------------------------------------------
# decompose
# ----------------------------------------------------------------------------


def cmd_decompose(args: argparse.Namespace) -> int:
    out_dir = geo.private_dir(Path(args.private_out_dir))
    verified = verify_all(args)
    rows: dict[str, dict[str, Any]] = {}
    overall: dict[str, Any] = {}
    input_hashes: dict[str, Any] = {}
    for name, label in verified.labels.items():
        geometry = geometry_record(verified.ctx, Path(args.geometry_private_dir), label)
        metrics = per_video_metrics(verified.ctx, label)
        overall[name] = metrics["overall"]
        input_hashes[name] = {"geometry_record_sha256": geometry["sha256"],
                              "metrics_sha256": verified.runs[label.target.run_name]["labels"][name]["metrics_sha256"]}
        rows[name] = {}
        for alias in verified.order:
            identity = verified.identity_of_alias[alias]
            if identity in label.empty:
                continue
            item = metrics["videos"][identity]
            g = geometry["rows"][alias]
            if g["n_fp"] != item["counts"]["fp"]:
                raise P1Stop(f"{name}: the geometry FP count differs from h5_metrics.csv")
            rows[name][alias] = dc.video_row(counts=item["counts"], fp_classes=g["fp_classes"],
                                             presence=g["presence"], ap=item["ap"])
    cells_shared: dict[str, Any] = {}
    cells_private: dict[str, Any] = {}
    excluded: dict[str, int] = {}
    per_seed: dict[str, dict[int, Any]] = {}
    for pair in pairs_of(verified):
        a, b = pair["labels"]["C0"], pair["labels"]["C1-1"]
        common = [k for k in verified.order if k in rows[a] and k in rows[b]]
        excluded[pair["cell"]] = len(verified.order) - len(common)
        same = verified.labels[a].empty == verified.labels[b].empty      # then each label's set is `common`
        result = dc.cell(common, {k: rows[a][k] for k in common}, {k: rows[b][k] for k in common},
                         {"C0": overall[a], "C1-1": overall[b]}, overall_same_videos=same)
        cells_shared[pair["cell"]] = {"kind": pair["kind"], "seed": pair["seed"], "epoch": pair["epoch"],
                                      "provenance": {"C0": label_provenance(verified, a),
                                                     "C1-1": label_provenance(verified, b)},
                                      "videos_excluded_empty": excluded[pair["cell"]], **result["shared"]}
        cells_private[pair["cell"]] = {"labels": pair["labels"], "common": common, **result["private"]}
        group = f"epoch_{pair['epoch']:02d}" if pair["kind"] == "fixed" else "aux_best"
        per_seed.setdefault(group, {})[pair["seed"]] = result["private"]["differences"]
    seeds = sorted({t.seed for t in verified.targets})
    seed_means = {group: dc.seed_means(by_seed, seeds, verified.order) for group, by_seed in per_seed.items()}
    shared = {"schema": SCHEMA["decompose"], "pins_sha256": verified.pins_sha256,
              "fixed": {k: v for k, v in cells_shared.items() if v["kind"] == "fixed"},
              "aux_best": {k: v for k, v in cells_shared.items() if v["kind"] == "aux_best"},
              "seed_means": seed_means, "rules": decompose_rules(),
              "limits": list(LIMITS), "git": {"dirty": geo.git_state()["dirty"]}}
    private = {"order": verified.order, "rows": rows, "cells": cells_private, "input_hashes": input_hashes,
               "pins_sha256": verified.pins_sha256, "shared": shared}
    record = write_private(out_dir, PRIVATE_NAME["decompose"], _jsonable(private))
    digest = write_shared(Path(args.shared_json), shared, "decompose",
                          shared_context(verified, args, rules=decompose_rules()))
    print(f"decompose complete: cells fixed {len(shared['fixed'])}, aux best {len(shared['aux_best'])}")
    print(f"decompose_record_sha256 {file_sha256(record)}")
    print(f"shared_json_sha256 {digest}")
    return 0


# ----------------------------------------------------------------------------
# sample
# ----------------------------------------------------------------------------


def superseded_plan(args: argparse.Namespace, cells: dict, plan: dict[str, Any]) -> dict[str, Any] | None:
    """Report 13.2: a new plan may replace an earlier one only before any viewing, with the same selected pairs.
    The earlier record must have the given SHA-256, come from the same decompose record, be re-derivable by its own
    rule and differ from the new plan in the assignment only. The earlier file is kept (never overwritten)."""
    if not args.supersedes_sample_record:
        if args.supersedes_sample_record_sha256:
            raise P1Stop("a superseded record hash was given without its record")
        return None
    source = Path(args.supersedes_sample_record)
    if not re.fullmatch(r"[0-9a-f]{64}", args.supersedes_sample_record_sha256 or "") or not source.is_file() \
            or file_sha256(source) != args.supersedes_sample_record_sha256:
        raise P1Stop("the superseded sample record is missing or is not the one whose SHA-256 was given")
    old = json.loads(source.read_text(encoding="utf-8"))
    old_plan = old.get("plan") or {}
    old_rule = old_plan.get("assignment_rule", smp.ASSIGNMENT_V1)
    if old.get("decompose_record_sha256") != args.decompose_record_sha256:
        raise P1Stop("the superseded plan was made from another decompose record")
    if old_rule == plan["assignment_rule"]:
        raise P1Stop("the superseded plan already uses the current assignment rule")
    rederived = smp.build_plan(cells, seed=old_plan.get("seed", -1), assignment_rule=old_rule)
    if rederived["plan_sha256"] != old_plan.get("plan_sha256") or _jsonable(rederived) != old_plan:
        raise P1Stop("the superseded plan cannot be re-derived from the decompose record by its own rule")
    same = {(p["cell"], p["key"]) for p in old_plan["pairs"]} == {(p["cell"], p["key"]) for p in plan["pairs"]}
    if not same or old_plan["cells"] != plan["cells"] or old_plan["rule"] != plan["rule"] \
            or old_plan["seed"] != plan["seed"] or old_plan["n_pairs"] != plan["n_pairs"]:
        raise P1Stop("the new plan does not keep the superseded plan's selected pairs")
    return {"plan_sha256": old_plan["plan_sha256"], "sample_record_sha256": args.supersedes_sample_record_sha256,
            "assignment_rule": old_rule, "reason": smp.SUPERSEDE_REASON, "before_viewing": True}


def cmd_sample(args: argparse.Namespace) -> int:
    out_dir = geo.private_dir(Path(args.private_out_dir))
    source = Path(args.decompose_record)
    if not re.fullmatch(r"[0-9a-f]{64}", args.decompose_record_sha256 or "") or not source.is_file() \
            or file_sha256(source) != args.decompose_record_sha256:
        raise P1Stop("the decompose record is missing or is not the one whose SHA-256 was given")
    record = json.loads(source.read_text(encoding="utf-8"))
    order = record["order"]
    cells: dict[tuple[int, int], list[tuple[str, float | None]]] = {}
    labels: dict[str, Any] = {}
    for name, cell in record["cells"].items():
        match = re.fullmatch(r"s(\d{3})_e(\d{2})", name)
        if not match:
            continue                                  # aux best: numeric only (Policy 3.1)
        seed, epoch = int(match.group(1)), int(match.group(2))
        metric = smp.EPOCH_METRIC[epoch][0]
        differences = cell["differences"][metric]
        cells[(seed, epoch)] = [(alias, differences.get(alias)) for alias in order]
        labels[name] = cell["labels"]
    plan = smp.build_plan(cells)
    supersedes = superseded_plan(args, cells, plan)
    plan_record = {"plan": plan, "labels": labels, "decompose_record_sha256": args.decompose_record_sha256,
                   "supersedes": supersedes,
                   "meaning": "Fixed before any viewing. The keys are validation aliases; the alias map is in the "
                              "check-inputs record. Do not show this file to the reviewer before the findings are "
                              "fixed (Policy 5)."}
    written = write_private(out_dir, PRIVATE_NAME["sample"], _jsonable(plan_record))
    shared = {"schema": SCHEMA["sample"], **smp.shared_view(plan),
              "decompose_record_sha256": args.decompose_record_sha256, "supersedes": supersedes,
              "limits": list(SAMPLE_LIMITS), "git": {"dirty": geo.git_state()["dirty"]}}
    context = ss.SharedContext(n_videos=len(order), labels=(), fixed_cells=tuple(sorted(labels)), aux_cells=(),
                               seeds=tuple(sorted({s for s, _ in cells})), limits=SAMPLE_LIMITS)
    digest = write_shared(Path(args.shared_json), shared, "sample", context)
    print(f"sample complete: pairs {plan['n_pairs']}/{plan['expected_pairs']}")
    print(f"plan_sha256 {plan['plan_sha256']}")
    if supersedes:
        print(f"supersedes_plan_sha256 {supersedes['plan_sha256']}")
    print(f"sample_record_sha256 {file_sha256(written)}")
    print(f"shared_json_sha256 {digest}")
    return 0 if plan["n_pairs"] == plan["expected_pairs"] else 4


# ----------------------------------------------------------------------------
# distances
# ----------------------------------------------------------------------------


def cmd_distances(args: argparse.Namespace) -> int:
    if args.coordinate_mode != "pixel":
        raise GeometryContractError("mm mode stops: the mm/pixel contract is not fixed")
    out_dir = geo.private_dir(Path(args.private_out_dir))
    verified = verify_all(args)
    geometry = {name: geometry_record(verified.ctx, Path(args.geometry_private_dir), label)
                for name, label in verified.labels.items()}
    videos: dict[str, Any] = {}
    for alias in verified.order:
        video = geo.load_video(verified.ctx, verified.identity_of_alias[alias], geo.PURPOSE_PRED, args)
        if video.input_failure is not None:
            raise P1Stop(f"{alias}: the video is not evaluable ({video.input_failure})")
        videos[alias] = video
    rows: dict[str, dict[str, Any]] = {}
    shared_cells: dict[str, Any] = {}
    per_group: dict[str, dict[int, Any]] = {}
    for pair in pairs_of(verified):
        a, b = pair["labels"]["C0"], pair["labels"]["C1-1"]
        rows[pair["cell"]] = {}
        for alias in verified.order:
            video = videos[alias]
            identity = verified.identity_of_alias[alias]
            if identity in verified.labels[a].empty or identity in verified.labels[b].empty:
                continue
            teacher = video.teacher
            masks = {}
            for preset, name in (("C0", a), ("C1-1", b)):
                label = verified.labels[name]
                pred = geo.load_prediction(label.ctx, label.run, video, "validation", geo.PURPOSE_PRED)
                masks[preset] = pred.pred_label
            gt_frames = geo._gt_frames(video, teacher.gt_positive)
            gt_groups = group_by_frame(teacher.frame_order, teacher.gt_positive)
            scale = {f: mt._gt_scale(gt_frames[f]) for f in gt_groups}
            result = dist.analyze_video(frame_order=teacher.frame_order, point_label=teacher.point_label,
                                        valid_mask=teacher.valid_mask, raw_xy=video.raw.xy, pred=masks,
                                        scale=scale, universe=video.universe)
            for preset, name in (("C0", a), ("C1-1", b)):
                dist.check_fp_classes(result["conditions"][preset]["fp_classes"],
                                      geometry[name]["rows"][alias]["fp_classes"])
            rows[pair["cell"]][alias] = result
        aggregate = dist.aggregate_cell(rows[pair["cell"]])
        shared_cells[pair["cell"]] = {"kind": pair["kind"], "seed": pair["seed"], "epoch": pair["epoch"],
                                      "provenance": {"C0": label_provenance(verified, a),
                                                     "C1-1": label_provenance(verified, b)},
                                      "videos_excluded_empty": len(verified.order) - len(rows[pair["cell"]]),
                                      **aggregate}
        group = f"epoch_{pair['epoch']:02d}" if pair["kind"] == "fixed" else "aux_best"
        per_group.setdefault(group, {})[pair["seed"]] = rows[pair["cell"]]
    seeds = sorted({t.seed for t in verified.targets})
    seed_means = {group: dist.seed_mean_summary(by_seed, seeds, ss.SEED_MEAN_DISTANCE_KEYS, verified.order)
                  for group, by_seed in per_group.items()}
    shared = {"schema": SCHEMA["distances"], "pins_sha256": verified.pins_sha256,
              "fixed": {k: v for k, v in shared_cells.items() if v["kind"] == "fixed"},
              "aux_best": {k: v for k, v in shared_cells.items() if v["kind"] == "aux_best"},
              "seed_means": seed_means,
              "fp_subset_consistency": "every pair and video equal to the S19-11 P0 classes (else stopped)",
              "rules": distance_rules(),
              "limits": list(LIMITS), "git": {"dirty": geo.git_state()["dirty"]}}
    private = {"order": verified.order, "rows": rows, "pins_sha256": verified.pins_sha256,
               "geometry_record_sha256": {n: g["sha256"] for n, g in geometry.items()}, "shared": shared}
    record = write_private(out_dir, PRIVATE_NAME["distances"], _jsonable(private))
    digest = write_shared(Path(args.shared_json), shared, "distances",
                          shared_context(verified, args, rules=distance_rules()))
    print(f"distances complete: cells fixed {len(shared['fixed'])}, aux best {len(shared['aux_best'])}")
    print(f"distances_record_sha256 {file_sha256(record)}")
    print(f"shared_json_sha256 {digest}")
    return 0


# ----------------------------------------------------------------------------
# arguments and entry point
# ----------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-19.1: C0 vs C1-1 decomposition, sample and distances (CPU).")
    sub = parser.add_subparsers(dest="command", required=True)

    def verified_inputs(cmd: argparse.ArgumentParser) -> None:
        geo._common(cmd)
        cmd.add_argument("--pins", default=str(DEFAULT_PINS))
        cmd.add_argument("--run_root_m1", required=True, help="holds the seed-42 runs (s519_<preset>_seed42)")
        cmd.add_argument("--run_root_memo", required=True, help="holds the seed-100/200 runs")
        cmd.add_argument("--geometry_private_dir", required=True, help="the S19-11 diagnose-s519 private directory")
        cmd.add_argument("--intermediate_root", required=True)
        cmd.add_argument("--intermediate_suffix", default="_pseudo3d.h5")

    for name, func in (("check-inputs", cmd_check_inputs), ("decompose", cmd_decompose),
                       ("distances", cmd_distances)):
        cmd = sub.add_parser(name)
        verified_inputs(cmd)
        if name == "distances":
            cmd.add_argument("--coordinate_mode", choices=("pixel", "mm"), required=True)
        cmd.add_argument("--private_out_dir", required=True)
        cmd.add_argument("--shared_json", required=True)
        cmd.set_defaults(func=func)
    sample = sub.add_parser("sample")
    sample.add_argument("--decompose_record", required=True)
    sample.add_argument("--decompose_record_sha256", required=True)
    sample.add_argument("--supersedes_sample_record", default=None,
                        help="report 13.2: the earlier private sample record this plan replaces (kept)")
    sample.add_argument("--supersedes_sample_record_sha256", default=None)
    sample.add_argument("--private_out_dir", required=True)
    sample.add_argument("--shared_json", required=True)
    sample.set_defaults(func=cmd_sample)
    return parser.parse_args(argv)


STOPS = (P1Stop, SplitContractError, InputContractError, GeometryContractError, IdentityError, FixedListError,
         geo.PrivacyError, prov.ProvenanceError, InputUnevaluable, smp.SamplingError, dist.DistanceBudgetError,
         dist.DistanceConsistencyError, ss.SharedSchemaError)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return int(args.func(args))
    except STOPS as error:
        print(f"STOP ({error.__class__.__name__}): {geo.scrub(str(error))}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 -- the traceback may carry paths or names; keep it private
        where = "suppressed"
        destination = getattr(args, "private_out_dir", None)
        if destination:
            try:
                target = geo.private_dir(Path(destination)) / "error_traceback_DO_NOT_SHARE.txt"
                # 0600 from creation, whatever the umask (report 9.3 S191-R6)
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as handle:
                    handle.write(traceback.format_exc())
                where = "written to the private directory"
            except OSError:
                pass
        print(f"STOP (unexpected {error.__class__.__name__}); traceback {where}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
