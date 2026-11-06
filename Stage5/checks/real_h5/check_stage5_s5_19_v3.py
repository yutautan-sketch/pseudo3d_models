"""S5-19 S19-4e-4: stage V3 of the S6-4 verification matrix (real data; a separate approval).

    gate   the V3 self-check, the V1 gate, the V2 gate with its G records, the approved pins, the GPU record. No real data
           is opened until every one holds; otherwise every case is not_run.
    E1     V-KEY-2:real_initial_artifact: the production load of the real initial artifact under all nine presets, as one
           case. Reads the artifact only.
    E2     the R-4 selection (Policy 7.5.5): M of the 18 validation videos from point_cloud/frame_order only, minimum,
           nearest to the median, maximum. The record is frozen in the private directory; its hash is the gate of E3.
    E3     V-INF-2:m_min / m_median / m_max: the fixed S5-18 arm A epoch-20 checkpoint on predict_split (C0), predict_h5
           and predict_frame_windows, once per video and path. Parity only: never an initial state of a formal run.

A stage that does not pass leaves the later ones not_run, and nothing is repeated. The process supervises (s5_19_real_common):
the stages run in children with every output in the private directory; only enumerated values reach the shared directory
and only fixed codes reach the terminal. all_required_pass is not the acceptance.

    Exit 0 = every required case passed, 4 = collected but not all passed, 2 = collection incomplete or could not run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(HERE.parent / "dummy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import s5_19_real_common as rc  # noqa: E402
import s5_19_verify_common as vc  # noqa: E402
from stage5.s519 import input_check as ic  # noqa: E402
from stage5.s519.errors import ERROR_CODES, S519Error  # noqa: E402

STAGE = "V3"
SPLIT_DIR = Path("/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime")
PRIVATE_ROOT = Path("/mnt/data/3d_projects/stage5_private_work/s5_19_v3")
SHARED_ROOT = STAGE5.parent / ".tmp" / "s5_19_verify" / "v3_runs"
S5_18_RUN = Path("/mnt/data/3d_projects/stage5_runs/261005/"
                 "pointnext_s_EX261005_s5_18_a_ce_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad")
INIT_ARTIFACT = Path("/mnt/data/3d_projects/models/Stage5/work_dirs/_s3dis_to_stage5_pointnext_s_transfer/"
                     "stage5_pointnext_s_s3dis_partial_init_groupnorm.pt")
INIT_SHA256 = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"  # Policy 7.2.4, all 64 digits
S5_18_EPOCH, S5_18_FILE_NAME = 20, "checkpoint_epoch_0020.pt"
EXPECTED_SUM_M, EXPECTED_VIDEOS = 87, 18  # S18-4; a difference is reported, never adopted
SELECTION_SCHEMA = "s5_19_r4_selection_v1"
SELECTION_NAME = "selection_DO_NOT_SHARE.json"
ROLES = ("m_min", "m_median", "m_max")
READ_ONLY_KEY = "point_cloud/frame_order"
METADATA_ALLOWED = frozenset({"config", "transfer"})  # written by the transfer script; others are counted, not named
F_FEATURES = ("intensity", "confidence")
# S5-18 settings that must equal S5-19's before the parity means anything (a difference stops, it is not adapted).
S5_18_CONFIG = {"model": "pointnext_s", "num_classes": 2, "width": 32, "expansion": 4, "dropout": 0.0,
                "pointnext_radius": 0.1, "pointnext_nsample": 32, "pointnext_sa_layers": 2,
                "pointnext_sa_use_res": True, "pointnext_norm": "groupnorm", "pointnext_norm_groups": 8,
                "window_size_frames": 16, "window_stride_frames": 8, "include_tail_window": True,
                "no_normalize_points": False, "ignore_index": -1}
KB, MB = 1024, 1024 * 1024
LIMITS = {"selftest": rc.Limits(1800.0, 200 * MB), "E1": rc.Limits(600.0, 100 * KB),
          "E2": rc.Limits(600.0, 100 * KB), "E3": rc.Limits(3600.0, 1 * MB)}
SHARED_BYTES = 1229 * KB  # plan 6.7: one total for the one shared directory of a run, not a limit per stage
SOURCE_FILES = (
    "checks/real_h5/check_stage5_s5_19_v3.py", "checks/real_h5/check_stage5_s5_19_v3.sh",
    "checks/real_h5/s5_19_real_common.py", "checks/real_h5/s5_19_real_pins.json",
    "checks/real_h5/check_stage5_s5_19_video_scale.py", "checks/dummy/check_dummy_s5_19_v3_selftest.py",
    "checks/dummy/s5_19_real_read_guard.py",
    "checks/dummy/s5_19_verify_common.py", "checks/dummy/s5_19_v2_g_path.py", "checks/dummy/check_dummy_s5_19_v2.py",
    "stage5/s519/input_check.py", "stage5/s519/state.py", "stage5/s519/model.py", "stage5/s519/init.py",
    "stage5/s519/evaluation.py", "stage5/s519/video_data.py", "stage5/s519/errors.py", "stage5/s519/config.py",
    "stage5/evaluation/provenance.py", "stage5/evaluation/roles.py", "stage5/utils/split_contract.py",
    "stage5/utils/split_identity.py", "stage5/utils/frame_windows.py", "stage5/utils/h5_io.py",
    "stage5/utils/feature_normalization.py", "stage5/models/pointnext_s_segmentor.py", "stage5/models/model_factory.py",
    "evaluate_stage5.py", "infer_stage5.py", "external/PointNeXt/openpoints/models/backbone/pointnext.py",
)


@dataclass
class Config:
    val_list: Path = SPLIT_DIR / "validation_18.txt"
    split_manifest: str = "s5_16_bprime"
    split_pins: Path = STAGE5 / "stage5" / "config" / "split_contract_pins.json"
    real_pins: Path = ic.PINS_PATH
    approved_pins_sha256: str = ""  # from the approval record, by argument; there is no default and no derivation
    init_artifact: Path = INIT_ARTIFACT
    init_sha256: str = INIT_SHA256
    s5_18_run: Path = S5_18_RUN
    private_root: Path = PRIVATE_ROOT
    shared_root: Path = SHARED_ROOT
    python: str = sys.executable
    device: str = "cuda"
    presets: Sequence[str] = vc.PRESETS
    expected_sum_m: int = EXPECTED_SUM_M
    expected_videos: int = EXPECTED_VIDEOS
    selftest_argv: Sequence[str] | None = (sys.executable, str(HERE.parent / "dummy" / "check_dummy_s5_19_v3_selftest.py"))
    gpu_preflight_argv: Sequence[str] | None = ("nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                                                "--format=csv")
    source_root: Path = STAGE5
    limits: Mapping[str, rc.Limits] = field(default_factory=lambda: dict(LIMITS))
    # A self-check replaces these; the real run has no way to set them.
    current_hash: Callable[[str], str] | None = field(default=None, repr=False)
    model_hook: Callable[[str, Any], None] | None = field(default=None, repr=False)


# ---- the gate --------------------------------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return vc.file_sha256(path)


def _safe_run_id(value: Any) -> str | None:
    """A run id read from a file reaches the shared side only in the form a run id has."""
    return value if rc.pattern(r"[0-9]{8}T[0-9]{6}Z|selftest")(value) else None


def gate_v1(summary_path: Path) -> dict[str, Any]:
    """The V1 gate as V2 used it; the shared side takes its status, booleans and run id, never its path or text."""
    import check_dummy_s5_19_v2 as v2

    try:
        record = v2.gate_v1(Path(summary_path))
    except Exception:  # noqa: BLE001 - e.g. a summary that is not an object: the gate fails with a boolean
        return {"status": "fail", "checks": {"readable": False}, "run_id": None}
    return {"status": "pass" if record.get("status") == "pass" else "fail",
            "checks": {k: bool(v) for k, v in (record.get("checks") or {}).items()},
            "run_id": _safe_run_id(record.get("v1_run_id"))}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def gate_v2(summary_path: Path, *, current_hash: Callable[[str], str] | None = None) -> dict[str, Any]:
    """The V2 gate (report 157 R1). vc.summarize alone cannot see the G records, so recheck_summary runs over the G files
    next to the summary as well: record hashes, G evidence, case lines. review_required must equal what the records give.
    H4 rows are NOT a refusal: whether they are acceptable is the management chat's, tied to the run id through the pins."""
    import s5_19_v2_g_path as gp

    def now(name: str) -> str:
        path = STAGE5 / name
        return _sha(path) if path.is_file() else "missing"

    current = current_hash or now
    directory = Path(summary_path).parent
    results, invocations = directory / "results.jsonl", directory / "invocations.jsonl"
    records, g_invocations = directory / "g_records.jsonl", directory / "g_invocations.jsonl"
    try:
        summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        lines, problems = vc.read_lines(results)
    except (OSError, ValueError):
        return {"status": "fail", "checks": {"readable": False}, "run_id": None}
    if not isinstance(summary, dict):
        return {"status": "fail", "checks": {"readable": False}, "run_id": None}
    seen = {json.dumps(line.get("source_sha256"), sort_keys=True) for line in lines if isinstance(line, dict)}
    recorded = json.loads(next(iter(seen))) if len(seen) == 1 else None
    one_source = isinstance(recorded, dict) and bool(recorded)
    run_id = str(summary.get("run_id"))
    checks = {
        "readable": True, "summary_schema": summary.get("schema") == vc.SUMMARY_SCHEMA and summary.get("stage") == "V2",
        "catalog": summary.get("catalog_sha256") == vc.catalog_sha256(), "lines_readable": not problems,
        "one_source_record": one_source,
        "sources_unchanged_now": one_source and all(current(name) == value for name, value in recorded.items()),
        "g_files_present": records.is_file() and g_invocations.is_file(),
    }
    again = None
    if one_source:
        again = vc.summarize(results, invocations, run_id=run_id, stage="V2", sources=recorded)
        if checks["g_files_present"]:
            try:
                again = gp.recheck_summary(again, results, records, g_invocations, run_id, recorded)
            except Exception:  # noqa: BLE001 - unreadable G files: the gate fails with a boolean
                again = None
                checks["g_files_present"] = False
    evidence = (again or {}).get("g_evidence") or {}
    measurement = evidence.get("measurement") if isinstance(evidence.get("measurement"), dict) else {}
    checks.update({
        "recomputed_collection_complete": bool(again and again["collection_complete"]),
        "recomputed_all_required_pass": bool(again and again["all_required_pass"]),
        "recomputed_cases": bool(again and again["expected_cases"] == len(vc.expected_cases("V2"))
                                 == again["received_cases"]),
        "summary_agrees": summary.get("collection_complete") is True and summary.get("all_required_pass") is True,
        "g_evidence_ok": evidence.get("ok") is True,
        "g_started": bool(again) and measurement.get("not_started") is not True,
        "g_evidence_agrees": bool(again) and isinstance(summary.get("g_evidence"), dict)
        and all(summary["g_evidence"].get(k) == evidence.get(k) for k in ("ok", "records_sha256", "invocations_sha256")),
        "review_required_agrees": bool(again) and "review_required" in again
        and "review_required" in summary and _canonical(summary["review_required"]) == _canonical(again["review_required"]),
    })
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks, "run_id": _safe_run_id(run_id)}


def gate_pins(cfg: Config, *, v1_summary: Path, v2_summary: Path) -> dict[str, Any]:
    """The run the management chat accepted is tied to this execution here. Read only; nothing is filled in."""
    try:
        pins, pins_sha = ic.load_pins(cfg.real_pins, require=("v1", "v2", "s5_18_checkpoint"),
                                      approved_sha256=cfg.approved_pins_sha256)
    except S519Error:
        return {"status": "fail", "checks": {"pins_valid": False}, "pins_sha256": None}

    def same(section: str, path: Path) -> bool:
        try:
            summary = json.loads(Path(path).read_text(encoding="utf-8"))
            return summary.get("run_id") == pins[section]["run_id"] and _sha(path) == pins[section]["summary_sha256"]
        except (OSError, ValueError, AttributeError):
            return False

    checks = {"pins_valid": True, "v1_run_accepted": same("v1", v1_summary), "v2_run_accepted": same("v2", v2_summary),
              "s5_18_fixed": pins["s5_18_checkpoint"]["epoch"] == S5_18_EPOCH
              and pins["s5_18_checkpoint"]["file_name"] == S5_18_FILE_NAME}
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks, "pins_sha256": pins_sha}


# ---- E1: the real initial artifact ----------------------------------------------------------------------------------


def stage_e1(cfg: Config) -> dict[str, Any]:
    import torch

    from stage5.s519.init import state_sha256
    from stage5.s519.model import build_initial_model
    from stage5.s519.state import load_initial_artifact

    start = time.perf_counter()
    reasons: list[str] = []
    presets: dict[str, dict[str, bool]] = {}
    state_hash: str | None = None
    info: dict[str, Any] | None = None
    for preset in cfg.presets:
        model = build_initial_model(preset, 42)
        try:
            loaded = load_initial_artifact(model, cfg.init_artifact, expected_sha256=cfg.init_sha256)
        except S519Error as error:
            presets[preset] = {"strict_load": False, "pointnext_state_matches": False}
            if error.code not in reasons:
                reasons.append(error.code)
            continue
        if info is None:     # the file's hash has been checked by the production entry before this torch.load
            payload = torch.load(cfg.init_artifact, map_location="cpu", weights_only=True)
            state_hash = state_sha256(payload["model"], prefix="pointnext.")
            names = sorted(str(key) for key in payload if key != "model")
            info = {"artifact_sha256": loaded["artifact_sha256"], "key_count": len(payload["model"]),
                    "key_set_sha256": ic.text_sha256(_canonical(sorted(payload["model"]))),
                    "metadata_key_count": len(names),
                    "metadata_keys_allowed": [n for n in names if n in METADATA_ALLOWED],
                    "metadata_keys_unlisted": sum(1 for n in names if n not in METADATA_ALLOWED),
                    "metadata_names_sha256": ic.text_sha256(_canonical(names))}
        matches = state_sha256(model.pointnext.state_dict()) == state_hash
        presets[preset] = {"strict_load": True, "pointnext_state_matches": matches}
        if not matches and "state_mismatch" not in reasons:
            reasons.append("state_mismatch")
    values = {"artifact_sha256": None, "key_count": None, "key_set_sha256": None, "metadata_key_count": None,
              "metadata_keys_allowed": None, "metadata_keys_unlisted": None, "metadata_names_sha256": None,
              **(info or {}), "state_sha256": state_hash, "presets": presets,
              "seconds": round(time.perf_counter() - start, 3)}
    return {"status": "pass" if not reasons else "fail", "reasons": reasons, "values": values}


# ---- E2: the selection ----------------------------------------------------------------------------------------------


def select_videos(rows: Sequence[tuple[str, int]]) -> dict[str, dict[str, Any]]:
    """Policy 7.5.5, mechanically. `rows` are (identity, M) in manifest order. Minimum -> nearest to the median of all
    videos -> maximum; a tie goes to the first in the manifest; a video already taken gives way to that role's next
    candidate. No ground truth, prediction or score takes part."""
    median = statistics.median(m for _identity, m in rows)
    keys: dict[str, Callable[[int, int], tuple]] = {
        "m_min": lambda i, m: (m, i), "m_median": lambda i, m: (abs(m - median), i), "m_max": lambda i, m: (-m, i)}
    chosen: dict[str, dict[str, Any]] = {}
    taken: set[str] = set()
    for role in ROLES:
        order = sorted(range(len(rows)), key=lambda i: keys[role](i, rows[i][1]))
        pick = next(i for i in order if rows[i][0] not in taken)
        taken.add(rows[pick][0])
        chosen[role] = {"identity": rows[pick][0], "m": rows[pick][1], "manifest_index": pick}
    return chosen


def _validation_contract(cfg: Config) -> tuple[Any, list[Path], list[str]]:
    """Contract, seal, the validation role: before any H5 is opened (E2), and once more at the start of E3."""
    from stage5.evaluation import roles
    from stage5.utils.h5_io import read_path_list
    from stage5.utils.split_contract import SplitContractError, resolve_active_contract

    try:
        paths = read_path_list(cfg.val_list)
    except Exception:
        raise rc.RealCheckError("list_unreadable") from None
    try:
        contract = resolve_active_contract(manifest_key=cfg.split_manifest, pins_path=cfg.split_pins, coverage_path=None)
    except Exception:
        raise rc.RealCheckError("contract_unresolved") from None
    try:
        contract.assert_paths_allowed(paths, purpose="V3 validation")
    except SplitContractError:
        raise rc.RealCheckError("sealed_or_unidentified_input") from None
    try:
        roles.assert_list_is_role(contract, paths, "validation", label="V3 validation")
        identities = roles.list_identities(paths, label="V3 validation")
    except SplitContractError:
        raise rc.RealCheckError("role_identity_mismatch") from None
    if len(paths) != cfg.expected_videos:
        raise rc.RealCheckError("input_set_mismatch")
    return contract, paths, identities


def stage_e2(cfg: Config, private_dir: Path) -> dict[str, Any]:
    """Reads point_cloud/frame_order of the validation videos, with the same functions as R-1, and nothing else."""
    import check_stage5_s5_19_video_scale as r1

    contract, paths, identities = _validation_contract(cfg)
    rows: list[tuple[str, int]] = []
    try:
        for identity, path in zip(identities, paths):
            rows.append((identity, int(r1.video_stats(r1.read_frame_order(Path(path), split="validation"))["m_nonempty"])))
    except r1.R1Error:
        raise rc.RealCheckError("h5_unreadable") from None
    sum_m = sum(m for _identity, m in rows)
    if sum_m != cfg.expected_sum_m:      # reported and stopped: neither selected nor adopted as a new expectation
        return {"status": "needs_review", "reason": "sum_m_mismatch", "sum_m": sum_m, "selection_record_sha256": None,
                "m_min": None, "m_median": None, "m_max": None}
    chosen = select_videos(rows)
    record = {"schema": SELECTION_SCHEMA, "split_manifest": cfg.split_manifest,
              "split_manifest_sha256": contract.manifest.sha256, "read_keys": [READ_ONLY_KEY],
              "median": statistics.median(m for _identity, m in rows), "sum_m": sum_m, "selected": chosen,
              "m_by_video": [{"identity": i, "m": m} for i, m in rows]}
    target = Path(private_dir) / SELECTION_NAME
    with target.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, sort_keys=True)
    return {"status": "pass", "reason": None, "sum_m": sum_m, "selection_record_sha256": _sha(target),
            "m_min": chosen["m_min"]["m"], "m_median": chosen["m_median"]["m"], "m_max": chosen["m_max"]["m"]}


# ---- E3: V-INF-2 ----------------------------------------------------------------------------------------------------


def load_selection(cfg: Config, record_path: Path, frozen_sha256: str) -> dict[str, Path]:
    """E3's gate: contract, seal and role again; the record is byte for byte the one E2 froze; it names three different
    videos of this validation list under this manifest. Returns role -> path."""
    contract, paths, identities = _validation_contract(cfg)
    try:
        if _sha(record_path) != frozen_sha256:
            raise rc.RealCheckError("selection_record_changed")
        record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise rc.RealCheckError("selection_record_changed") from None
    by_identity = dict(zip(identities, paths))
    selected = record.get("selected") if isinstance(record, dict) else None
    if not isinstance(selected, dict) or set(selected) != set(ROLES) \
            or record.get("split_manifest_sha256") != contract.manifest.sha256:
        raise rc.RealCheckError("selection_record_changed")
    names = [selected[role].get("identity") for role in ROLES]
    if len(set(names)) != len(ROLES) or not all(name in by_identity for name in names):
        raise rc.RealCheckError("selection_record_changed")
    return {role: Path(by_identity[selected[role]["identity"]]) for role in ROLES}


def check_s5_18_config(config: Mapping[str, Any]) -> None:
    from infer_stage5 import parse_feature_list

    for key, value in S5_18_CONFIG.items():
        if key not in config or config[key] != value or type(config[key]) is not type(value):
            raise rc.RealCheckError("checkpoint_config_mismatch")
    if "feature_names" not in config:
        raise rc.RealCheckError("checkpoint_config_mismatch")
    try:
        features = tuple(parse_feature_list(config["feature_names"]))
    except Exception:  # noqa: BLE001
        raise rc.RealCheckError("checkpoint_config_mismatch") from None
    if features != F_FEATURES:
        raise rc.RealCheckError("checkpoint_config_mismatch")


def load_s5_18_checkpoint(cfg: Config, contract: Any) -> tuple[dict[str, Any], str]:
    """The approved file only: provenance hash, S5-18's own epoch / file name / SHA-256 contract and run contract, all
    before torch.load. An S5-19 checkpoint or another format stops; the reader is not relaxed."""
    from infer_stage5 import checkpoint_config, load_checkpoint

    from stage5.evaluation import provenance as prov
    from stage5.evaluation import roles
    from stage5.s519.config import SCHEMA_VERSION

    try:
        # The approved digest again, not what the gate read: a file changed after the gate stops here (report 161 E4-R3).
        pins, _sha_all = ic.load_pins(cfg.real_pins, require=("s5_18_checkpoint",),
                                      approved_sha256=cfg.approved_pins_sha256)
    except S519Error:
        raise rc.RealCheckError("pins_invalid") from None
    pinned = pins["s5_18_checkpoint"]
    if pinned["epoch"] != S5_18_EPOCH or pinned["file_name"] != S5_18_FILE_NAME:
        raise rc.RealCheckError("pins_invalid")
    provenance_path = Path(cfg.s5_18_run) / prov.RUN_PROVENANCE_NAME
    checkpoint_path = Path(cfg.s5_18_run) / S5_18_FILE_NAME
    try:
        if _sha(provenance_path) != pinned["provenance_sha256"]:
            raise rc.RealCheckError("provenance_rejected")
        provenance = prov.load_run_provenance(provenance_path)
        digest = _sha(checkpoint_path)
        if digest != pinned["sha256"]:
            raise rc.RealCheckError("checkpoint_rejected")
        prov.verify_checkpoint(provenance, checkpoint_sha256=digest, file_name=S5_18_FILE_NAME, epoch=S5_18_EPOCH)
        prov.verify_run_contract(provenance, manifest_sha256=contract.manifest.sha256,
                                 train_identity_sha256=roles.manifest_identity(contract, "train_core"),
                                 val_identity_sha256=roles.manifest_identity(contract, "validation"))
    except (OSError, prov.ProvenanceError, ValueError):
        raise rc.RealCheckError("provenance_rejected") from None
    try:
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    except Exception:  # noqa: BLE001
        raise rc.RealCheckError("checkpoint_rejected") from None
    if "s519" in checkpoint or checkpoint.get("schema") == SCHEMA_VERSION:
        raise rc.RealCheckError("s5_19_checkpoint_refused")
    if int(checkpoint.get("epoch", -1)) != S5_18_EPOCH:
        raise rc.RealCheckError("checkpoint_rejected")
    check_s5_18_config(checkpoint_config(checkpoint))
    return checkpoint, digest


@contextlib.contextmanager
def _patched(owner: Any, name: str, value: Any) -> Iterator[None]:
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _route_values(comparison: Mapping[str, Any]) -> dict[str, Any]:
    return {"status": comparison["status"], "prob_max_abs": comparison.get("L_a_prob_max_abs"),
            "label_differences": comparison.get("L_c_differences", 0),
            "near_threshold_only": comparison.get("L_c_all_in_band")}


def compare_one_video(path: Path, models: Mapping[str, Any], device: Any) -> dict[str, Any]:
    """One video, once on each of the three paths. The predictions stay in memory and are dropped on return. Ground truth
    is loaded by the existing loaders only; nothing below reads it for a decision or a shared value."""
    import numpy as np

    import evaluate_stage5 as legacy_eval
    import infer_stage5 as legacy_infer
    from stage5.s519 import evaluation as s519_evaluation
    from stage5.s519.evaluation import predict_split
    from stage5.s519.video_data import VideoIndex, make_s519_dataset
    from stage5.utils.feature_normalization import normalize_xyz
    from stage5.utils.h5_io import load_pointcloud_for_inference, load_stage5_pointcloud_h5

    logs: dict[str, list[Any]] = {"aggregation": [], "frame_windows": [], "predict_h5": []}
    original_add = s519_evaluation._VideoAccumulator.add

    def logged_add(self, probabilities, indices, labels, valid):
        logs["aggregation"].append(np.asarray(indices).copy())
        return original_add(self, probabilities, indices, labels, valid)

    def logging(name: str, original: Callable) -> Callable:
        def wrapped(order, window):
            indices = original(order, window)
            logs[name].append(np.asarray(indices).copy())
            return indices
        return wrapped

    dataset = make_s519_dataset([str(path)])
    with _patched(s519_evaluation._VideoAccumulator, "add", logged_add):
        ours = predict_split(models["predict_split"], dataset, VideoIndex(dataset), device).videos[0]
    raw = load_stage5_pointcloud_h5(path)
    with _patched(legacy_eval, "point_indices_for_window",
                  logging("predict_h5", legacy_eval.point_indices_for_window)):
        prob_h5, pred_h5, votes_h5, rows_h5 = legacy_eval.predict_h5(
            model=models["predict_h5"], data=raw, features=F_FEATURES, normalize_points=True, device=device,
            window_size_frames=16, window_stride_frames=8, include_tail_window=True, ignore_index=-1,
            metadata={"h5_path": str(path)})
    del raw
    inference = load_pointcloud_for_inference(path)
    with _patched(legacy_infer, "point_indices_for_window",
                  logging("frame_windows", legacy_infer.point_indices_for_window)):
        _logits, _prob_class, prob_fw, pred_fw, votes_fw, summary = legacy_infer.predict_frame_windows(
            model=models["predict_frame_windows"], points=normalize_xyz(inference["points"].astype(np.float32)),
            features=legacy_infer.build_features(inference, F_FEATURES), frame_order=inference["frame_order"],
            window_size_frames=16, window_stride_frames=8, include_tail_window=True, device=device, num_classes=2,
            save_logits=False)

    def nonempty(name: str) -> list[Any]:
        return [indices for indices in logs[name] if indices.size]

    def same(a: Sequence[Any], b: Sequence[Any]) -> bool:
        return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))

    ours_windows = [(r["window_id"], r["window_start"], r["window_end"], r["num_points"]) for r in ours.window_rows]
    fw_windows = [(int(w["window_id"]), int(w["start_frame"]), int(w["end_frame"]), int(w["num_points"]))
                  for w in summary if int(w["num_points"]) > 0]
    h5_windows = [(r["window_id"], r["window_start"], r["window_end"]) for r in rows_h5]
    aggregation = nonempty("aggregation")
    frame_windows = nonempty("frame_windows")  # predict_frame_windows asks twice: its prediction loop, its summary
    half = len(frame_windows) // 2
    checks = {
        "windows_match": ours_windows == fw_windows and [w[:3] for w in ours_windows] == h5_windows,
        "point_indices_match": same(aggregation, nonempty("predict_h5")) and same(aggregation, frame_windows[:half])
        and same(aggregation, frame_windows[half:]) and len(frame_windows) == 2 * half,
        "votes_match": np.array_equal(ours.vote_count, votes_h5) and np.array_equal(ours.vote_count, votes_fw),
    }
    comparisons = {"predict_h5": vc.compare_labels(ours.prob_femur, prob_h5, ours.pred_label, pred_h5),
                   "predict_frame_windows": vc.compare_labels(ours.prob_femur, prob_fw, ours.pred_label, pred_fw)}
    reasons = [f"{name}_mismatch" for name, ok in checks.items() if not ok]
    reasons += [f"{route}:{reason}" for route, comparison in comparisons.items() for reason in comparison["reasons"]]
    statuses = [comparison["status"] for comparison in comparisons.values()] + ["pass" if all(checks.values()) else "fail"]
    return {"status": vc.worst_status(statuses), "reasons": reasons,
            "values": {**{k: bool(v) for k, v in checks.items()},
                       **{route: _route_values(comparison) for route, comparison in comparisons.items()}}}


def stage_e3(cfg: Config, private_dir: Path, frozen_sha256: str, record_path: Path) -> dict[str, Any]:
    import torch

    import evaluate_stage5 as legacy_eval
    from stage5.models.model_factory import _extract_state_dict
    from stage5.s519.init import state_sha256
    from stage5.s519.model import build_initial_model

    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise rc.RealCheckError("cuda_unavailable")
    selected = load_selection(cfg, record_path, frozen_sha256)
    contract, _paths, _identities = _validation_contract(cfg)
    checkpoint, digest = load_s5_18_checkpoint(cfg, contract)
    runtime = {"torch": str(torch.__version__), "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
               "gpu_name": str(torch.cuda.get_device_properties(0).name) if device.type == "cuda" else None}
    try:
        new_model = build_initial_model("C0", 42)
        new_model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
        models: dict[str, Any] = {"predict_split": new_model.to(device).eval()}
        for route in ("predict_h5", "predict_frame_windows"):
            model, _config, features, normalize = legacy_eval.model_from_checkpoint(checkpoint, device=device, strict=True)
            if tuple(features) != F_FEATURES or normalize is not True:
                raise rc.RealCheckError("checkpoint_config_mismatch")
            models[route] = model
    except (RuntimeError, ValueError, KeyError) as error:
        if "out of memory" in str(error).lower():
            raise
        raise rc.RealCheckError("checkpoint_rejected") from None
    if cfg.model_hook is not None:
        cfg.model_hook("before_state_check", models)
    hashes = {route: state_sha256(model.state_dict()) for route, model in models.items()}
    if len(set(hashes.values())) != 1:     # different weights mean no parity: nothing is inferred
        outcome = {"status": "fail", "reasons": ["state_mismatch"], "values": None}
        return {"cases": {role: outcome for role in ROLES}, "completed": True, "checkpoint_sha256": digest,
                "runtime": runtime}
    if cfg.model_hook is not None:
        cfg.model_hook("after_state_check", models)
    cases: dict[str, Any] = {}
    for role in ROLES:
        start = time.perf_counter()
        with torch.no_grad():
            outcome = compare_one_video(selected[role], models, device)
        outcome["values"]["seconds"] = round(time.perf_counter() - start, 3)
        cases[role] = outcome
        rc.write_outcome(private_dir, code=None, result={"cases": cases, "completed": False,
                                                         "checkpoint_sha256": digest, "runtime": runtime})
    return {"cases": cases, "completed": True, "checkpoint_sha256": digest, "runtime": runtime}


def worker_main(cfg: Config, stage: str, private_dir: Path, *, frozen_sha256: str | None = None,
                selection_record: Path | None = None) -> int:
    os.umask(0o077)
    private_dir = Path(private_dir)
    if stage == "E1":
        return rc.worker_guard(private_dir, lambda: stage_e1(cfg))
    if stage == "E2":
        return rc.worker_guard(private_dir, lambda: stage_e2(cfg, private_dir))
    return rc.worker_guard(private_dir, lambda: stage_e3(cfg, private_dir, str(frozen_sha256), Path(selection_record)))


# ---- the shared schema -------------------------------------------------------------------------------------------


def one_of(*checks: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: any(check(value) for check in checks)


NOTHING = rc.fields({})
ROUTES = ("predict_h5", "predict_frame_windows")
COMPARATOR_REASONS = ("shape", "non_finite", "probability", "label", "label_difference_only_near_threshold")
REASONS = frozenset(rc.FAILURE_CODES | ERROR_CODES | {f"{r}:{c}" for r in ROUTES for c in COMPARATOR_REASONS}
                    | {"windows_match_mismatch", "point_indices_match_mismatch", "votes_match_mismatch"})
CASE_IDS = frozenset(vc.expected_cases(STAGE))
ROUTE_VALUES = rc.fields({"status": rc.member("pass", "fail", "error", "needs_review"),
                          "prob_max_abs": rc.maybe(rc.number(0.0, 1.0)), "label_differences": rc.integer(0, 10 ** 10),
                          "near_threshold_only": rc.maybe(rc.boolean)})
KEY_VALUES = rc.fields({
    "artifact_sha256": rc.maybe(rc.sha256_value), "key_count": rc.maybe(rc.integer(0, 100000)),
    "key_set_sha256": rc.maybe(rc.sha256_value), "state_sha256": rc.maybe(rc.sha256_value),
    "metadata_key_count": rc.maybe(rc.integer(0, 1000)),
    "metadata_keys_allowed": rc.maybe(rc.list_of(rc.member_of(METADATA_ALLOWED), max_items=len(METADATA_ALLOWED))),
    "metadata_keys_unlisted": rc.maybe(rc.integer(0, 1000)), "metadata_names_sha256": rc.maybe(rc.sha256_value),
    "presets": rc.mapping_of(vc.PRESETS, rc.fields({"strict_load": rc.boolean, "pointnext_state_matches": rc.boolean})),
    "seconds": rc.number(0, 86400)})
INF_VALUES = rc.fields({"windows_match": rc.boolean, "point_indices_match": rc.boolean, "votes_match": rc.boolean,
                        "predict_h5": ROUTE_VALUES, "predict_frame_windows": ROUTE_VALUES, "seconds": rc.number(0, 86400),
                        "checkpoint_sha256": rc.sha256_value})
RUNTIME = rc.fields({"python": rc.VERSION, "torch": rc.VERSION, "cuda": rc.VERSION, "device": rc.member("cuda", "cpu"),
                     "gpu_name": rc.GPU_NAME})
RESULT_LINE = rc.fields({
    "schema": rc.member(vc.RESULT_SCHEMA), "harness": rc.member(vc.HARNESS),
    "harness_version": rc.member(vc.HARNESS_VERSION), "catalog_sha256": rc.member(vc.catalog_sha256()),
    "run_id": rc.UTC_RUN_ID, "stage": rc.member(STAGE), "id": rc.member_of(CASE_IDS),
    "verification_id": rc.member(*vc.V3_CASES), "status": rc.member(*vc.STATUSES),
    "reasons": rc.list_of(rc.member_of(REASONS), max_items=20), "values": one_of(NOTHING, KEY_VALUES, INF_VALUES),
    "source_sha256": rc.mapping_of(SOURCE_FILES, one_of(rc.sha256_value, rc.member("missing"))),
    "fixture_sha256": rc.sha256_value, "runtime": RUNTIME})
INVOCATION_LINE = rc.fields({"label": rc.member(*vc.V3_CASES), "expected_ids": rc.list_of(rc.member_of(CASE_IDS), max_items=4),
                             "line_start": rc.integer(0, 100), "line_end": rc.integer(0, 100), "exit_code": rc.integer(0, 10)})
GATE_RUN_ID = rc.maybe(rc.pattern(r"[0-9]{8}T[0-9]{6}Z|selftest"))
GATE_NAMES = frozenset({
    "readable", "summary_schema", "catalog", "lines_readable", "one_source_record", "sources_unchanged_now",
    "g_files_present", "recomputed_collection_complete", "recomputed_all_required_pass", "recomputed_cases",
    "summary_agrees", "g_evidence_ok", "g_started", "g_evidence_agrees", "review_required_agrees", "pins_valid",
    "v1_run_accepted", "v2_run_accepted", "s5_18_fixed"})
GATE_PART = rc.fields({"status": rc.member("pass", "fail"), "checks": rc.mapping_of(GATE_NAMES, rc.boolean),
                       "run_id": GATE_RUN_ID})
GATE_RECORD = rc.fields({
    "schema": rc.member("s5_19_v3_gate_v1"), "selftest_passed": rc.boolean, "v1": rc.maybe(GATE_PART),
    "v2": rc.maybe(GATE_PART), "gpu_preflight_recorded": rc.maybe(rc.boolean),
    "pins": rc.maybe(rc.fields({"status": rc.member("pass", "fail"), "checks": rc.mapping_of(GATE_NAMES, rc.boolean),
                                "pins_sha256": rc.maybe(rc.sha256_value)})), "passed": rc.boolean})
SELECTION_RECORD = rc.fields({
    "schema": rc.member("s5_19_v3_selection_v1"), "status": rc.member("pass", "needs_review", "stopped"),
    "failure_code": rc.FAILURE_CODE, "sum_m": rc.maybe(rc.integer(0, 100000)),
    "selection_record_sha256": rc.maybe(rc.sha256_value), "m_min": rc.maybe(rc.integer(0, 100000)),
    "m_median": rc.maybe(rc.integer(0, 100000)), "m_max": rc.maybe(rc.integer(0, 100000))})
SUMMARY = rc.fields({
    "schema": rc.member(vc.SUMMARY_SCHEMA), "harness_version": rc.member(vc.HARNESS_VERSION),
    "catalog_sha256": rc.member(vc.catalog_sha256()), "run_id": rc.UTC_RUN_ID, "stage": rc.member(STAGE),
    "expected_cases": rc.integer(0, 10), "received_cases": rc.integer(0, 100), "collection_complete": rc.boolean,
    "all_required_pass": rc.boolean, "missing": rc.list_of(rc.member_of(CASE_IDS), max_items=4),
    "duplicated": rc.list_of(rc.member_of(CASE_IDS), max_items=4),
    "unknown": rc.list_of(rc.pattern(r"[0-9A-Za-z_:.-]{1,120}"), max_items=20),
    "invalid_lines": rc.list_of(rc.member_of(CASE_IDS), max_items=4),
    "status_counts": rc.mapping_of(vc.STATUSES, rc.integer(0, 100)),
    "not_passed": rc.mapping_of(vc.STATUSES, rc.list_of(rc.member_of(CASE_IDS), max_items=4)),
    "record_only": rc.list_of(rc.member_of(CASE_IDS), max_items=4),
    "problems": rc.list_of(rc.pattern(r"[0-9A-Za-z_:.-]{1,120}"), max_items=200),
    "meaning": rc.pattern(r"[A-Za-z0-9_ =;.,-]{1,300}")})


# ---- the parent -----------------------------------------------------------------------------------------------------


def sources(cfg: Config) -> dict[str, str]:
    root = Path(cfg.source_root)
    return {name: _sha(root / name) if (root / name).is_file() else "missing" for name in SOURCE_FILES}


def _torch_version() -> str | None:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


class Cases:
    """results.jsonl and invocations.jsonl, one invocation per verification ID, written only by the parent."""

    def __init__(self, shared: rc.SharedWriter, *, run_id: str, srcs: Mapping[str, str], fixture: str,
                 runtime: dict[str, Any]) -> None:
        self.shared, self.run_id, self.srcs, self.fixture, self.runtime = shared, run_id, srcs, fixture, runtime
        self.lines = 0
        shared.touch("results.jsonl")
        shared.touch("invocations.jsonl")

    def write(self, verification_id: str, outcomes: Mapping[str, Mapping[str, Any]]) -> None:
        start, statuses, ids = self.lines, [], []
        for condition in vc.V3_CASES[verification_id]:
            case_id, outcome = f"{verification_id}:{condition}", outcomes[condition]
            line = vc.make_record(run_id=self.run_id, stage=STAGE, case_id=case_id, status=outcome["status"],
                                  reasons=outcome["reasons"], values=outcome["values"] or {}, sources=self.srcs,
                                  fixture_sha256=self.fixture, runtime=self.runtime)
            self.shared.append_line("results.jsonl", line, RESULT_LINE)
            self.lines += 1
            statuses.append(outcome["status"])
            ids.append(case_id)
        self.shared.append_line("invocations.jsonl", {
            "label": verification_id, "expected_ids": ids, "line_start": start, "line_end": self.lines,
            "exit_code": vc.exit_code(statuses)}, INVOCATION_LINE)

    def not_run(self, verification_id: str, reason: str) -> None:
        self.write(verification_id, {c: {"status": "not_run", "reasons": [reason], "values": {}}
                                     for c in vc.V3_CASES[verification_id]})

    def error(self, verification_id: str, code: str) -> None:
        self.write(verification_id, {c: {"status": "error", "reasons": [code], "values": {}}
                                     for c in vc.V3_CASES[verification_id]})


def run_gates(cfg: Config, private_run: Path, *, v1_summary: Path, v2_summary: Path) -> dict[str, Any]:
    env = rc.child_environment({"CUDA_VISIBLE_DEVICES": ""})
    selftest_passed = True
    if cfg.selftest_argv:
        outcome = rc.run_child(cfg.selftest_argv, env=env, cwd=STAGE5, private_dir=private_run / "selftest",
                               limits=cfg.limits["selftest"], expect_outcome=False)
        selftest_passed = outcome.code is None
    record: dict[str, Any] = {"schema": "s5_19_v3_gate_v1", "selftest_passed": selftest_passed, "v1": None, "v2": None,
                              "pins": None, "gpu_preflight_recorded": None, "passed": False}
    if not selftest_passed:
        return record
    record["v1"] = gate_v1(v1_summary)
    record["v2"] = gate_v2(v2_summary, current_hash=cfg.current_hash)
    record["pins"] = gate_pins(cfg, v1_summary=v1_summary, v2_summary=v2_summary)
    passed = all(record[part]["status"] == "pass" for part in ("v1", "v2", "pins"))
    if passed and cfg.gpu_preflight_argv:
        target = private_run / "gpu_preflight_DO_NOT_SHARE.txt"
        try:
            with target.open("wb") as handle:
                done = subprocess.run(list(cfg.gpu_preflight_argv), stdin=subprocess.DEVNULL, stdout=handle,
                                      stderr=subprocess.STDOUT, env=env, timeout=60, check=False)
            record["gpu_preflight_recorded"] = done.returncode == 0
        except (OSError, subprocess.SubprocessError):
            record["gpu_preflight_recorded"] = False
        passed = record["gpu_preflight_recorded"]
    record["passed"] = bool(passed)
    return record


WorkerArgv = Callable[[str, Path, "str | None", "Path | None"], Sequence[str]]


def supervise(cfg: Config, *, run_id: str, v1_summary: Path, v2_summary: Path, worker_argv: WorkerArgv) -> int:
    shared = rc.SharedWriter(Path(cfg.shared_root) / run_id, SHARED_BYTES)
    private_run = Path(cfg.private_root) / run_id
    private_run.mkdir(parents=True, exist_ok=False, mode=0o700)
    srcs = sources(cfg)
    runtime = {"python": platform.python_version(), "torch": _torch_version(), "cuda": None, "device": cfg.device,
               "gpu_name": None}
    fixture = srcs["checks/real_h5/s5_19_real_pins.json"]
    if not rc.sha256_value(fixture):
        fixture = hashlib.sha256(b"no pins file").hexdigest()
    try:
        cases = Cases(shared, run_id=run_id, srcs=srcs, fixture=fixture, runtime=runtime)
        gate = run_gates(cfg, private_run, v1_summary=v1_summary, v2_summary=v2_summary)
        shared.write_json("gate.json", gate, GATE_RECORD)
        rc.progress("v3", "gate passed" if gate["passed"] else "gate failed")
        if not gate["passed"]:
            reason = "selftest_failed" if not gate["selftest_passed"] else "gate_failed"
            cases.not_run("V-KEY-2", reason)
            cases.not_run("V-INF-2", reason)
        else:
            _run_stages(cfg, shared, cases, private_run, runtime, worker_argv)
        summary = vc.summarize(shared.root / "results.jsonl", shared.root / "invocations.jsonl", run_id=run_id,
                               stage=STAGE, sources=srcs)
        shared.write_json("summary.json", summary, SUMMARY)
    except (rc.RealCheckError, KeyError, TypeError, ValueError) as error:
        # A value that does not fit the record is a stop, like one outside the schema: nothing of it is written.
        code = error.code if isinstance(error, rc.RealCheckError) else "shared_schema_violation"
        shared.write_failure(code)
        shared.seal()
        rc.progress("v3", f"stopped {code}")
        return 2
    shared.seal()
    rc.progress("v3", "collected" if summary["collection_complete"] else "collection incomplete")
    if not summary["collection_complete"]:
        return 2
    return 0 if summary["all_required_pass"] else 4


def _run_stages(cfg: Config, shared: rc.SharedWriter, cases: Cases, private_run: Path, runtime: dict[str, Any],
                worker_argv: WorkerArgv) -> None:
    cpu_env = rc.child_environment({"CUDA_VISIBLE_DEVICES": ""})

    # E1
    rc.progress("v3", "E1 start")
    e1 = rc.run_child(worker_argv("E1", private_run / "e1", None, None), env=cpu_env, cwd=STAGE5,
                      private_dir=private_run / "e1", limits=cfg.limits["E1"])
    if e1.code is not None or not e1.result:
        cases.error("V-KEY-2", e1.code or "child_failed")
        cases.not_run("V-INF-2", "earlier_stage_failed")
        return
    condition = vc.V3_CASES["V-KEY-2"][0]
    cases.write("V-KEY-2", {condition: {"status": e1.result["status"], "reasons": e1.result["reasons"],
                                        "values": e1.result["values"]}})
    if e1.result["status"] != "pass":
        cases.not_run("V-INF-2", "earlier_stage_failed")
        return

    # E2: the selection is frozen here; its hash is the gate of E3
    rc.progress("v3", "E2 start")
    e2 = rc.run_child(worker_argv("E2", private_run / "e2", None, None), env=cpu_env, cwd=STAGE5,
                      private_dir=private_run / "e2", limits=cfg.limits["E2"])
    result = e2.result or {}
    selected_ok = e2.code is None and result.get("status") == "pass"
    frozen = None
    if selected_ok:
        record_path = private_run / "e2" / SELECTION_NAME
        frozen = _sha(record_path) if record_path.is_file() else None
        selected_ok = frozen is not None and frozen == result.get("selection_record_sha256")
    status = "pass" if selected_ok else ("needs_review" if e2.code is None and result.get("status") == "needs_review"
                                         else "stopped")
    failure = None if status != "stopped" else (e2.code or "selection_failed")
    shared.write_json("selection.json", {
        "schema": "s5_19_v3_selection_v1", "status": status, "failure_code": failure,
        **{key: result.get(key) for key in ("sum_m", "selection_record_sha256", "m_min", "m_median", "m_max")}},
        SELECTION_RECORD)
    if not selected_ok:
        cases.not_run("V-INF-2", "sum_m_mismatch" if status == "needs_review" else "earlier_stage_failed")
        return

    # E3
    rc.progress("v3", "E3 start")
    record_path = private_run / "e2" / SELECTION_NAME
    e3 = rc.run_child(worker_argv("E3", private_run / "e3", frozen, record_path), env=rc.child_environment(), cwd=STAGE5,
                      private_dir=private_run / "e3", limits=cfg.limits["E3"])
    result = e3.result or {}
    if isinstance(result.get("runtime"), dict):
        runtime.update({key: result["runtime"].get(key) for key in ("torch", "cuda", "gpu_name")})
    finished = result.get("cases") if isinstance(result.get("cases"), dict) else {}
    # What was measured is kept, and whether the stage ended well is judged apart (report 161 E4-R1): a stage that did
    # not finish makes every case an error carrying its fixed code, whatever was saved before it stopped.
    stage_code = e3.code
    if stage_code is None and result.get("completed") is not True:
        stage_code = "child_failed"
    outcomes: dict[str, dict[str, Any]] = {}
    for role in ROLES:
        if role in finished:
            outcome = finished[role]
            values = outcome.get("values")
            if values is not None:
                values = {**values, "checkpoint_sha256": result.get("checkpoint_sha256")}
            outcomes[role] = {"status": outcome.get("status"), "reasons": outcome.get("reasons"), "values": values}
            if stage_code is not None:
                outcomes[role] = {**outcomes[role], "status": "error",
                                  "reasons": [*outcome.get("reasons", []), stage_code]}
        else:
            outcomes[role] = {"status": "error", "reasons": [stage_code or "child_failed"], "values": {}}
    cases.write("V-INF-2", outcomes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5-19 V3 (no option changes an input, a rule, a limit or a threshold)")
    parser.add_argument("--v1_summary", default=None)
    parser.add_argument("--v2_summary", default=None)
    parser.add_argument("--approved_pins_sha256", default="", help="the pins digest fixed by the approval record")
    parser.add_argument("--worker", default=None, choices=("E1", "E2", "E3"), help=argparse.SUPPRESS)
    parser.add_argument("--private", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--frozen", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--selection", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cfg = Config(approved_pins_sha256=args.approved_pins_sha256)
    if args.worker:
        return worker_main(cfg, args.worker, Path(args.private), frozen_sha256=args.frozen,
                           selection_record=Path(args.selection) if args.selection else None)
    if not args.v1_summary or not args.v2_summary or not ic.is_sha256(args.approved_pins_sha256):
        rc.progress("v3", "stopped gate_failed")
        return 2
    script = str(Path(__file__).resolve())

    def worker(stage: str, private: Path, frozen: str | None, selection: Path | None) -> list[str]:
        extra = ["--frozen", frozen, "--selection", str(selection)] if frozen else []
        return [cfg.python, script, "--worker", stage, "--private", str(private),
                "--approved_pins_sha256", args.approved_pins_sha256, *extra]

    try:
        return supervise(cfg, run_id=rc.utc_stamp(), v1_summary=Path(args.v1_summary), v2_summary=Path(args.v2_summary),
                         worker_argv=worker)
    except BaseException:  # noqa: BLE001 - a path in a traceback must not reach the terminal
        rc.progress("v3", "stopped parent_failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
