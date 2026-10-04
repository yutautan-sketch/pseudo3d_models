from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_stage5 as ts  # noqa: E402
from checks.real_h5 import check_stage5_s5_18_parity as parity  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: the A/B parity checker (management document 6, "parity").
#
#   [1] the category tables cover every key train_stage5.py writes to config.json
#       (so a new CLI option cannot slip past the checker unclassified);
#   [2] a normal pair -- differing only in the loss (per the arm schema) and in
#       run-management names, with run-internal hashes that differ by nature --
#       passes;
#   [3] refusals, one change at a time: B lacking a required Dice key, A carrying
#       a Dice key, a Dice value off the schema, a learning key that differs, a key
#       in no category, a learning key present in one run only, a launch token
#       differing in value, in order, or unknown, a differing command, a config
#       hash that does not match config.json, a checkpoint whose bytes or recorded
#       epoch differ, epoch sets other than 1..20, initial weights off the fixed
#       hash, a dirty tree, output directories that disagree inside a run;
#   [4] the shared summary carries no path and no video identity.
#
# Synthetic run directories only (config / provenance / manifests / small files).
# ----------------------------------------------------------------------------

FAILURES: list[str] = []
CHECKS = 0
BASE = ["--train_list", "/lists/train_core_144.txt", "--val_list", "/lists/validation_18.txt",
        "--split_manifest", "s5_16_bprime", "--model", "pointnext_s", "--checkpoint", "/weights/init.pt",
        "--strict_checkpoint", "--pointnext_norm", "groupnorm", "--window_mode", "overlap",
        "--window_size_frames", "16", "--window_stride_frames", "8", "--batch_size", "1",
        "--gradient_accumulation_steps", "8", "--epochs", "20", "--save_every", "1",
        "--class_weight", "0.06023312732577324,1.9397668838500977", "--grad_clip_norm", "10",
        "--run_profile", "s5_18"]
DICE = ["--loss", "ce_dice", "--dice_lambda", "1.0", "--dice_epsilon", "1.0", "--dice_negative_only", "exclude"]
LEARNING_TOKENS = ["TRAIN_LIST=/lists/train_core_144.txt", "VAL_LIST=/lists/validation_18.txt",
                   "SPLIT_MANIFEST=s5_16_bprime", "SEED=42", "EPOCHS=20", "PYTHON=/python"]


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def parse(argv: list[str]):
    saved = sys.argv
    try:
        sys.argv = ["train_stage5.py", *argv]
        return ts.parse_args()
    finally:
        sys.argv = saved


def config_for(arm: str, run_dir: Path) -> dict:
    args = parse(BASE + ["--output_dir", str(run_dir)] + (DICE if arm == "b" else []))
    config = ts.build_config(args, feature_dim=2, class_weight_info={"mode": "manual", "resolved": [0.06, 1.94]},
                             augmentation=ts.AugmentationConfig.resolve(mode="none", train_seed=42))
    config.update({"num_train_files": 144, "num_val_files": 18, "num_train_samples": 640, "num_val_samples": 80,
                   "label_policy_diagnostics": {"train": {"policy": "bbox_noncontour_ignore"}}})
    return json.loads(json.dumps(config))


def build_world(root: Path) -> dict:
    runs, manifests = {}, {}
    for arm in ("a", "b"):
        run_dir = root / f"run_{arm}"
        run_dir.mkdir(parents=True)
        config = config_for(arm, run_dir)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        record = prov.build_run_provenance(
            split_manifest="s5_16_bprime", manifest_sha256="1" * 64, train_identity_sha256="2" * 64,
            val_identity_sha256="3" * 64, init_checkpoint_sha256=parity.FIXED_INIT_SHA256, config=config,
            loss_spec=parity.ARM_SCHEMA[arm]["loss_spec"], git={"head": "4" * 40, "dirty": False})
        for epoch in range(1, 21):
            path = run_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            path.write_bytes(f"arm {arm} epoch {epoch}".encode())
            prov.record_checkpoint(record, path, epoch=epoch)
        record["aux_best"] = {"status": "selected", "epoch": 7, "ap": 0.1,
                              "checkpoint_sha256": prov.checkpoint_entry(record, 7)["sha256"]}
        prov.write_private_json(run_dir / prov.RUN_PROVENANCE_NAME, record)
        env = ["PATH=/usr/bin:/bin", "LANG=C.UTF-8"] + list(LEARNING_TOKENS) + [
            f"{k}={v}" for k, v in parity.ARM_SCHEMA[arm]["env"].items()] + [
            f"OUTPUT_DIR={run_dir}", f"EXPERIMENT_NAME=exp_{arm}", "EX_DATE=260930"]
        manifest = {"schema": "stage5_s5_18_launch_manifest_v1", "created_utc": f"2026-09-30T0{arm == 'b':d}:00:00",
                    "arm": arm, "mode": "training", "output_dir": str(run_dir), "experiment_name": f"exp_{arm}",
                    "split_manifest": "s5_16_bprime", "manifest_sha256": "1" * 64,
                    "train_list": {"identity_sha256": "2" * 64}, "val_list": {"identity_sha256": "3" * 64},
                    "init_checkpoint": {"sha256": parity.FIXED_INIT_SHA256}, "launch_env": env,
                    "launch_env_verified_equal_to_process_environment": True, "python_locale_coercion_ignored": False,
                    "command": ["bash", "/repo/train_stage5.sh"], "planned_optimizer_steps_per_epoch": None,
                    "git": {"head": "4" * 40, "dirty": False}, "environment": {"python": "3.11"}}
        manifests[arm] = root / f"manifest_{arm}.json"
        manifests[arm].write_text(json.dumps(manifest), encoding="utf-8")
        runs[arm] = run_dir
    return {"runs": runs, "manifests": manifests}


def epoch_from_bytes(path: Path) -> int:
    """Stand-in for reading the epoch stored in a checkpoint: the number after the word 'epoch'."""
    words = path.read_bytes().decode().split()
    return int(words[words.index("epoch") + 1])


def compare(world: dict) -> dict:
    return parity.compare_runs(world["runs"], world["manifests"], check_checkpoint_epoch=epoch_from_bytes)


def edit_json(path: Path, mutate: Callable[[dict], None]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def refresh_config_hash(world: dict, arm: str) -> None:
    config = json.loads((world["runs"][arm] / "config.json").read_text(encoding="utf-8"))
    edit_json(world["runs"][arm] / prov.RUN_PROVENANCE_NAME, lambda p: p.update(config_sha256=prov.config_sha256(config)))


def test_tables() -> None:
    print("[1] the category tables cover every config key")
    keys = set(config_for("b", Path("/tmp/x"))) | set(config_for("a", Path("/tmp/x")))
    classified = parity.CONFIG_LEARNING | parity.CONFIG_LOSS | parity.CONFIG_MANAGEMENT
    check(keys <= classified, f"every config key is classified ({sorted(keys - classified)})")
    check(not (parity.CONFIG_LEARNING & parity.CONFIG_LOSS) and not (parity.CONFIG_LEARNING & parity.CONFIG_MANAGEMENT),
          "the categories do not overlap")
    for table in ("CONFIG_LEARNING", "CONFIG_LOSS", "ENV_LEARNING", "ENV_LOSS", "ENV_MANAGEMENT", "MANIFEST_LEARNING"):
        check(isinstance(getattr(parity, table), set), f"{table} is a fixed table in the code")


def test_pass(root: Path) -> None:
    print("[2] a normal pair passes")
    world = build_world(root / "normal")
    summary = compare(world)
    check(summary["passed"], f"normal A/B passes ({summary['problems'][:3]})")
    text = parity.assert_shareable(summary)
    check(str(root) not in text and "/lists/" not in text, "the summary carries no path")


CASES: list[tuple[str, Callable[[dict], None], str]] = []


def case(label: str, expect: str):
    def register(fn):
        CASES.append((label, fn, expect))
        return fn
    return register


@case("B lacks a required Dice key", "arm b loss keys")
def _(w):
    edit_json(w["runs"]["b"] / "config.json", lambda c: c.pop("dice_epsilon"))
    refresh_config_hash(w, "b")


@case("A carries a Dice key", "arm a loss keys")
def _(w):
    edit_json(w["runs"]["a"] / "config.json", lambda c: c.update(dice_lambda=1.0))
    refresh_config_hash(w, "a")


@case("a Dice value off the schema", "arm b dice_lambda differs from its schema")
def _(w):
    edit_json(w["runs"]["b"] / "config.json", lambda c: c.update(dice_lambda=0.5))
    refresh_config_hash(w, "b")


@case("a learning key differs (lr)", "learning key lr differs")
def _(w):
    edit_json(w["runs"]["b"] / "config.json", lambda c: c.update(lr=2e-3))
    refresh_config_hash(w, "b")


@case("a key in no category", "is in no category")
def _(w):
    edit_json(w["runs"]["b"] / "config.json", lambda c: c.update(brand_new_option=1))
    refresh_config_hash(w, "b")


@case("a learning key in one run only", "present in one run only")
def _(w):
    edit_json(w["runs"]["a"] / "config.json", lambda c: c.pop("seed"))
    refresh_config_hash(w, "a")


@case("a launch token value differs", "learning tokens differ")
def _(w):
    edit_json(w["manifests"]["b"], lambda m: m.update(
        launch_env=[t if not t.startswith("SEED=") else "SEED=43" for t in m["launch_env"]]))


@case("the system variables passed to the child differ", "system variables passed to the child differ")
def _(w):
    edit_json(w["manifests"]["b"], lambda m: m["launch_env"].append("CUDA_VISIBLE_DEVICES=1"))


@case("a manifest without a verified child environment", "does not record a verified child environment")
def _(w):
    edit_json(w["manifests"]["a"], lambda m: m.update(launch_env_verified_equal_to_process_environment=False))


@case("launch tokens in another order", "learning tokens differ")
def _(w):
    def swap(m):
        env = m["launch_env"]
        i, j = env.index(next(t for t in env if t.startswith("TRAIN_LIST="))), env.index(
            next(t for t in env if t.startswith("VAL_LIST=")))
        env[i], env[j] = env[j], env[i]
    edit_json(w["manifests"]["b"], swap)


@case("an unknown launch token", "token BRAND_NEW is in no category")
def _(w):
    edit_json(w["manifests"]["b"], lambda m: m["launch_env"].append("BRAND_NEW=1"))


@case("B's loss token off the schema", "arm b loss tokens")
def _(w):
    edit_json(w["manifests"]["b"], lambda m: m.update(
        launch_env=[t if not t.startswith("DICE_NEGATIVE_ONLY=") else "DICE_NEGATIVE_ONLY=smooth" for t in m["launch_env"]]))


@case("a differing command", "learning key command differs")
def _(w):
    edit_json(w["manifests"]["b"], lambda m: m.update(command=["bash", "/repo/train_stage5.sh", "--extra"]))


@case("a config hash that does not match config.json", "config hash differs")
def _(w):
    edit_json(w["runs"]["a"] / prov.RUN_PROVENANCE_NAME, lambda p: p.update(config_sha256="0" * 64))


@case("checkpoint bytes changed after recording", "hash differs")
def _(w):
    (w["runs"]["b"] / "checkpoint_epoch_0005.pt").write_bytes(b"arm b epoch 5 changed")


@case("a checkpoint that records another epoch", "records another epoch")
def _(w):
    path = w["runs"]["a"] / "checkpoint_epoch_0004.pt"
    path.write_bytes(b"arm a epoch 9")
    edit_json(w["runs"]["a"] / prov.RUN_PROVENANCE_NAME,
              lambda p: [e.update(sha256=prov.file_sha256(path)) for e in p["checkpoints"] if e["epoch"] == 4])


@case("epoch sets other than 1..20", "saved epoch sets")
def _(w):
    edit_json(w["runs"]["b"] / prov.RUN_PROVENANCE_NAME,
              lambda p: p.update(checkpoints=[e for e in p["checkpoints"] if e["epoch"] != 20]))


@case("initial weights off the fixed hash", "initial weights")
def _(w):
    for arm in ("a", "b"):
        edit_json(w["runs"][arm] / prov.RUN_PROVENANCE_NAME, lambda p: p.update(init_checkpoint_sha256="5" * 64))


@case("a dirty tree", "dirty")
def _(w):
    for arm in ("a", "b"):
        edit_json(w["runs"][arm] / prov.RUN_PROVENANCE_NAME, lambda p: p.update(git={"head": "4" * 40, "dirty": True}))


@case("output directories that disagree inside a run", "different output directories")
def _(w):
    edit_json(w["manifests"]["a"], lambda m: m.update(output_dir="/elsewhere"))


@case("a manifest for another arm", "names another arm")
def _(w):
    edit_json(w["manifests"]["a"], lambda m: m.update(arm="b"))


def test_refusals(root: Path) -> None:
    print("[3] refusals, one change at a time")
    template = build_world(root / "template")
    for index, (label, mutate, expect) in enumerate(CASES):
        target = root / f"case_{index:02d}"
        shutil.copytree(root / "template", target)
        world = {"runs": {a: target / f"run_{a}" for a in ("a", "b")},
                 "manifests": {a: target / f"manifest_{a}.json" for a in ("a", "b")}}
        # manifests and configs name the template's run directories: re-point them to this copy
        for arm in ("a", "b"):
            edit_json(world["manifests"][arm], lambda m, arm=arm: m.update(
                output_dir=str(world["runs"][arm]),
                launch_env=[t if not t.startswith("OUTPUT_DIR=") else f"OUTPUT_DIR={world['runs'][arm]}"
                            for t in m["launch_env"]]))
            edit_json(world["runs"][arm] / "config.json", lambda c, arm=arm: c.update(output_dir=str(world["runs"][arm])))
            refresh_config_hash(world, arm)
        check(compare(world)["passed"], f"{label}: the copy passes before the change")
        mutate(world)
        summary = compare(world)
        check(not summary["passed"] and any(expect in p for p in summary["problems"]),
              f"refused: {label} ({summary['problems'][:2]})")
    del template


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="s5_18_parity_") as tmp:
        root = Path(tmp)
        test_tables()
        test_pass(root)
        test_refusals(root)
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 parity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
