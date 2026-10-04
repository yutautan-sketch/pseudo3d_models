from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: A/B parity of the two training runs (management document 6).
#
# Reads only the two runs' config.json and run_provenance.json, their launch
# manifests, and (for the run-internal checks) the epoch checkpoints -- no H5,
# no metrics CSV, no video data. Every key and every launch token is put into
# exactly one of four categories, fixed in the tables below:
#
#   learning      must be identical in both runs (data, initial weights, model,
#                 inputs, optimisation, class weight, execution, git revision)
#   loss          may differ between the arms, but only as the approved arm
#                 schema says: A = cross_entropy with no Dice key at all,
#                 B = ce_dice with lambda 1.0, eps 1.0, negative-only exclude
#   run_internal  differs between the arms by nature (config hash, checkpoint
#                 hashes): checked inside each run against its own artifacts
#   management    names and times of the run: not compared across the arms,
#                 but checked for consistency inside each run
#
# A key or token in no category, or one present in only one run outside the
# arm schema, is refused. The launch command and environment are compared as
# token lists, never by string substitution. The shared JSON carries key
# names, counts and booleans only.
# ----------------------------------------------------------------------------

SHARED_SCHEMA = "stage5_s5_18_parity_v1"

CONFIG_LOSS = {"loss", "dice_lambda", "dice_epsilon", "dice_negative_only", "loss_history_definition"}
CONFIG_MANAGEMENT = {"output_dir"}
CONFIG_LEARNING = {
    # data and contract
    "split_manifest", "split_contract_pins", "artifact_coverage", "train_list", "train_dir", "val_list", "val_dir",
    "h5_pattern", "val_fraction", "max_train_files", "max_val_files", "num_train_files", "num_val_files",
    "num_train_samples", "num_val_samples", "label_policy", "label_policy_diagnostics",
    # initial weights
    "checkpoint", "strict_checkpoint",
    # model
    "model", "num_classes", "width", "depth", "expansion", "dropout", "no_global_context", "pointnext_radius",
    "pointnext_nsample", "pointnext_sa_layers", "pointnext_sa_use_res", "pointnext_norm", "pointnext_norm_groups",
    # inputs and windows
    "features", "feature_names", "feature_dim", "num_points", "sampling_mode", "frame_window_size",
    "exclude_ignore_in_sampling", "positive_oversample_ratio", "window_mode", "window_size_frames",
    "window_stride_frames", "include_tail_window", "no_normalize_points", "cache_data",
    # optimisation
    "lr", "weight_decay", "grad_clip_norm", "batch_size", "gradient_accumulation_steps", "epochs", "seed",
    "augmentation", "augmentation_rotation_degrees", "augmentation_seed", "augmentation_info",
    # class weight and targets
    "class_weight", "class_weight_info", "auto_class_weight_epsilon", "normalize_auto_class_weight",
    "ignore_index", "label_smoothing",
    # execution, saving and selection
    "num_workers", "device", "val_every", "best_metric", "save_every", "run_profile", "preflight_updates",
}

PROVENANCE_LEARNING = {"schema", "split_manifest", "manifest_sha256", "train_identity_sha256",
                       "val_identity_sha256", "init_checkpoint_sha256", "git"}
PROVENANCE_LOSS = {"loss_spec"}
PROVENANCE_RUN_INTERNAL = {"config_sha256", "checkpoints", "aux_best"}
PROVENANCE_MANAGEMENT = {"created_utc"}

MANIFEST_LEARNING = {"schema", "mode", "split_manifest", "manifest_sha256", "train_list", "val_list",
                     "init_checkpoint", "command", "planned_optimizer_steps_per_epoch", "git", "environment",
                     "launch_env_verified_equal_to_process_environment", "python_locale_coercion_ignored"}
MANIFEST_MANAGEMENT = {"created_utc", "arm", "output_dir", "experiment_name"}
MANIFEST_TOKENS = {"launch_env"}

ENV_LOSS = {"LOSS", "DICE_LAMBDA", "DICE_EPSILON", "DICE_NEGATIVE_ONLY"}
# The system variables a launcher passes through `env -i` (s5_18_launch_env.sh). Compared like learning
# tokens: same presence and value in both arms.
ENV_SYSTEM = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "CUDA_VISIBLE_DEVICES"}
ENV_MANAGEMENT = {"OUTPUT_DIR", "EXPERIMENT_NAME", "EX_DATE"}
ENV_LEARNING = {"TRAIN_LIST", "VAL_LIST", "SPLIT_MANIFEST", "TEACHER_EXPECTED_JSON", "EXPECTED_INPUT_FILES",
                "INIT_CHECKPOINT", "POINTNEXT_NORM", "POINTNEXT_NORM_GROUPS", "CLASS_WEIGHT", "LABEL_POLICY",
                "AUGMENTATION", "EPOCHS", "SAVE_EVERY", "SEED", "GRAD_CLIP_NORM", "BATCH_SIZE",
                "GRADIENT_ACCUMULATION_STEPS", "NUM_WORKERS", "DEVICE", "RUN_PROFILE", "GPU_PREFLIGHT_UPDATES",
                "PREFLIGHT_ONLY", "PRIVATE_WORK_DIR", "PYTHON"}

ARM_SCHEMA = {
    "a": {"config": {"loss": "cross_entropy"}, "env": {"LOSS": "cross_entropy"},
          "loss_spec": {"loss": "cross_entropy"}},
    "b": {"config": {"loss": "ce_dice", "dice_lambda": 1.0, "dice_epsilon": 1.0, "dice_negative_only": "exclude"},
          "env": {"LOSS": "ce_dice", "DICE_LAMBDA": "1.0", "DICE_EPSILON": "1.0", "DICE_NEGATIVE_ONLY": "exclude"},
          "loss_spec": {"loss": "ce_dice", "dice_lambda": 1.0, "dice_epsilon": 1.0, "dice_negative_only": "exclude"}},
}
FIXED_INIT_SHA256 = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
EXPECTED_EPOCHS = 20


class ParityError(ValueError):
    """An input could not be read as the parity check needs it."""


def _load(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ParityError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ParityError(f"{label} is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ParityError(f"{label} is not a JSON object")
    return payload


def _classify(keys: set[str], tables: dict[str, set[str]]) -> tuple[dict[str, set[str]], set[str]]:
    placed = {name: keys & table for name, table in tables.items()}
    unknown = keys - set().union(*tables.values())
    return placed, unknown


def _env_dict(tokens: list[str], problems: list[str], label: str) -> tuple[dict[str, str], list[str]]:
    values, order = {}, []
    for token in tokens:
        if "=" not in token:
            problems.append(f"{label}: a launch_env token is not KEY=VALUE")
            continue
        key, value = token.split("=", 1)
        if key in values:
            problems.append(f"{label}: launch_env key {key} appears twice")
        values[key] = value
        order.append(key)
    return values, order


def compare_runs(run: dict[str, Path], manifest: dict[str, Path], *, check_checkpoint_epoch) -> dict[str, Any]:
    """Return {'passed': bool, 'problems': [...], 'summary': {...}}; problems carry key names only."""
    problems: list[str] = []
    data = {}
    for arm in ("a", "b"):
        data[arm] = {
            "config": _load(run[arm] / "config.json", f"arm {arm} config.json"),
            "provenance": _load(run[arm] / prov.RUN_PROVENANCE_NAME, f"arm {arm} run_provenance.json"),
            "manifest": _load(manifest[arm], f"arm {arm} launch manifest"),
        }

    # ---- config.json ----------------------------------------------------------------------------------
    tables = {"learning": CONFIG_LEARNING, "loss": CONFIG_LOSS, "management": CONFIG_MANAGEMENT}
    config_placed = {}
    for arm in ("a", "b"):
        placed, unknown = _classify(set(data[arm]["config"]), tables)
        config_placed[arm] = placed
        problems += [f"config: key {k} is in no category (arm {arm})" for k in sorted(unknown)]
    learning_keys = config_placed["a"]["learning"] | config_placed["b"]["learning"]
    for key in sorted(learning_keys):
        if key not in data["a"]["config"] or key not in data["b"]["config"]:
            problems.append(f"config: learning key {key} is present in one run only")
        elif data["a"]["config"][key] != data["b"]["config"][key]:
            problems.append(f"config: learning key {key} differs")
    for arm in ("a", "b"):
        config = data[arm]["config"]
        expected = ARM_SCHEMA[arm]["config"]
        present_loss = {k for k in CONFIG_LOSS if k in config} - {"loss_history_definition"}
        if present_loss != set(expected):
            problems.append(f"config: arm {arm} loss keys {sorted(present_loss)} differ from its schema")
        for key, value in expected.items():
            if config.get(key) != value:
                problems.append(f"config: arm {arm} {key} differs from its schema value")
        if ("loss_history_definition" in config) != (arm == "b"):
            problems.append(f"config: arm {arm} loss_history_definition presence differs from its schema")

    # ---- run_provenance.json ---------------------------------------------------------------------------
    ptables = {"learning": PROVENANCE_LEARNING, "loss": PROVENANCE_LOSS, "run_internal": PROVENANCE_RUN_INTERNAL,
               "management": PROVENANCE_MANAGEMENT}
    for arm in ("a", "b"):
        _placed, unknown = _classify(set(data[arm]["provenance"]), ptables)
        problems += [f"run_provenance: key {k} is in no category (arm {arm})" for k in sorted(unknown)]
    for key in sorted(PROVENANCE_LEARNING):
        pa, pb = data["a"]["provenance"].get(key), data["b"]["provenance"].get(key)
        if pa is None or pb is None:
            problems.append(f"run_provenance: learning key {key} is missing")
        elif pa != pb:
            problems.append(f"run_provenance: learning key {key} differs")
    for arm in ("a", "b"):
        provenance = data[arm]["provenance"]
        if provenance.get("init_checkpoint_sha256") != FIXED_INIT_SHA256:
            problems.append(f"run_provenance: arm {arm} initial weights are not the fixed SHA-256")
        git = provenance.get("git") or {}
        if not git.get("head") or git.get("dirty") is not False:
            problems.append(f"run_provenance: arm {arm} git revision is missing or the tree was dirty")
        if provenance.get("loss_spec") != ARM_SCHEMA[arm]["loss_spec"]:
            problems.append(f"run_provenance: arm {arm} loss_spec differs from its schema")

    # ---- run-internal consistency -------------------------------------------------------------------------
    epoch_sets = {}
    for arm in ("a", "b"):
        provenance, config = data[arm]["provenance"], data[arm]["config"]
        if provenance.get("config_sha256") != prov.config_sha256(config):
            problems.append(f"run_internal: arm {arm} config hash differs from its config.json")
        epochs = []
        for entry in provenance.get("checkpoints") or []:
            path = run[arm] / str(entry.get("file_name", ""))
            epochs.append(int(entry.get("epoch", -1)))
            if not path.is_file():
                problems.append(f"run_internal: arm {arm} checkpoint for epoch {entry.get('epoch')} is missing")
                continue
            if file_sha256(path) != entry.get("sha256"):
                problems.append(f"run_internal: arm {arm} checkpoint epoch {entry.get('epoch')} hash differs")
            if check_checkpoint_epoch(path) != int(entry.get("epoch", -1)):
                problems.append(f"run_internal: arm {arm} checkpoint epoch {entry.get('epoch')} records another epoch")
        epoch_sets[arm] = sorted(epochs)
        aux = provenance.get("aux_best") or {}
        if aux.get("status") == "selected":
            try:
                if prov.checkpoint_entry(provenance, int(aux["epoch"]))["sha256"] != aux.get("checkpoint_sha256"):
                    problems.append(f"run_internal: arm {arm} auxiliary best hash differs from its checkpoint entry")
            except prov.ProvenanceError:
                problems.append(f"run_internal: arm {arm} auxiliary best epoch has no checkpoint entry")
    if epoch_sets["a"] != epoch_sets["b"] or epoch_sets["a"] != list(range(1, EXPECTED_EPOCHS + 1)):
        problems.append("run_internal: the saved epoch sets are not both 1..20")

    # ---- launch manifests ---------------------------------------------------------------------------------
    mtables = {"learning": MANIFEST_LEARNING, "management": MANIFEST_MANAGEMENT, "tokens": MANIFEST_TOKENS}
    envs = {}
    for arm in ("a", "b"):
        m = data[arm]["manifest"]
        _placed, unknown = _classify(set(m), mtables)
        problems += [f"manifest: key {k} is in no category (arm {arm})" for k in sorted(unknown)]
        if m.get("arm") != arm:
            problems.append(f"manifest: arm {arm} manifest names another arm")
        if m.get("mode") != "training":
            problems.append(f"manifest: arm {arm} is not a training launch")
        if Path(str(m.get("output_dir"))) != Path(str(data[arm]["config"].get("output_dir"))):
            problems.append(f"management: arm {arm} manifest and config.json name different output directories")
        envs[arm] = _env_dict(list(m.get("launch_env") or []), problems, f"arm {arm}")
    for key in sorted(MANIFEST_LEARNING):
        if data["a"]["manifest"].get(key) != data["b"]["manifest"].get(key):
            problems.append(f"manifest: learning key {key} differs")
    for arm in ("a", "b"):
        values, _order = envs[arm]
        unknown = set(values) - (ENV_LOSS | ENV_MANAGEMENT | ENV_LEARNING | ENV_SYSTEM)
        problems += [f"launch_env: token {k} is in no category (arm {arm})" for k in sorted(unknown)]
        loss_tokens = {k: v for k, v in values.items() if k in ENV_LOSS}
        if loss_tokens != ARM_SCHEMA[arm]["env"]:
            problems.append(f"launch_env: arm {arm} loss tokens differ from its schema")
        if values.get("OUTPUT_DIR") is not None and \
                Path(values["OUTPUT_DIR"]) != Path(str(data[arm]["manifest"].get("output_dir"))):
            problems.append(f"management: arm {arm} OUTPUT_DIR token and manifest output_dir differ")
        if values.get("EXPERIMENT_NAME") != data[arm]["manifest"].get("experiment_name"):
            problems.append(f"management: arm {arm} EXPERIMENT_NAME token and manifest experiment_name differ")
    learning_seq = {arm: [(k, envs[arm][0][k]) for k in envs[arm][1] if k in ENV_LEARNING] for arm in ("a", "b")}
    if learning_seq["a"] != learning_seq["b"]:
        problems.append("launch_env: the learning tokens differ in value or order")
    system = {arm: {k: v for k, v in envs[arm][0].items() if k in ENV_SYSTEM} for arm in ("a", "b")}
    if system["a"] != system["b"]:
        problems.append("launch_env: the system variables passed to the child differ")
    for arm in ("a", "b"):
        if data[arm]["manifest"].get("launch_env_verified_equal_to_process_environment") is not True:
            problems.append(f"manifest: arm {arm} does not record a verified child environment")

    summary = {
        "schema": SHARED_SCHEMA,
        "passed": not problems,
        "n_problems": len(problems),
        "problems": problems,
        "categories": {"config_learning_keys": len(learning_keys), "config_loss_keys": sorted(CONFIG_LOSS),
                       "launch_env_learning_tokens": len(learning_seq["a"])},
        "epochs": {"a": len(epoch_sets["a"]), "b": len(epoch_sets["b"])},
        "git": {arm: {"head16": str((data[arm]["provenance"].get("git") or {}).get("head") or "")[:16],
                      "dirty": (data[arm]["provenance"].get("git") or {}).get("dirty")} for arm in ("a", "b")},
    }
    return summary


_PATH_LIKE = re.compile(r"(?:^|[\s\"'])/(?:mnt|home|tmp|root|data)\b")


def assert_shareable(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if contains_video_identity(text) or _PATH_LIKE.search(text):
        raise ParityError("the parity summary would carry a video identity or a path; nothing was written")
    return text


def _checkpoint_epoch(path: Path) -> int:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(checkpoint.get("epoch", -1))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="S5-18: A/B parity of the two training runs.")
    parser.add_argument("--run_a", required=True)
    parser.add_argument("--run_b", required=True)
    parser.add_argument("--manifest_a", required=True)
    parser.add_argument("--manifest_b", required=True)
    parser.add_argument("--shared_json", required=True)
    args = parser.parse_args(argv)
    try:
        summary = compare_runs({"a": Path(args.run_a), "b": Path(args.run_b)},
                               {"a": Path(args.manifest_a), "b": Path(args.manifest_b)},
                               check_checkpoint_epoch=_checkpoint_epoch)
        text = assert_shareable(summary)
    except (ParityError, prov.ProvenanceError) as error:
        print(f"STOP ({error.__class__.__name__}): {error}", file=sys.stderr)
        return 2
    out = Path(args.shared_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"parity: {'passed' if summary['passed'] else 'FAILED'} ({summary['n_problems']} problem(s))")
    for problem in summary["problems"]:
        print(f"  - {problem}")
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
