from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.models import build_stage5_model  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import ArtifactCoverage, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-1: evaluate_stage5.py, S5-18 profile (management document 3.2 / 4.1).
#
#   [1] success: role allow-lists pass, the checkpoint is tied to the run's
#       provenance, generation-time coverage and evaluation_provenance.json are
#       written (0600), and the consumer-side verification accepts them;
#   [2] refusals, each before any evaluation output is written: validation /
#       train / sanity lists that are not the manifest's roles, a checkpoint whose
#       hash or epoch the run did not record, a run under another manifest, PLY
#       output, missing arguments, a non-empty output directory, another window;
#   [3] a sealed video is refused (seal registry first);
#   [4] the legacy profile is unchanged: no provenance records, no extra checks.
#
# Synthetic contract, synthetic teacher H5s, a tiny mlp_baseline checkpoint on
# CPU. No production pins, no real data, no CUDA.
# ----------------------------------------------------------------------------

TOOL = REPO_ROOT / "evaluate_stage5.py"
SUFFIX = "_pointcloud_annotated_foreground_combined_v2_bboxrank_v7.h5"
TRAIN_IDS = ["20250101_100000_1", "20250101_100000_1_02", "1-2_34_56", "20250102_110000_3", "20250103_120000_4"]
SANITY_IDS = ["20250101_100000_1", "1-2_34_56", "20250102_110000_3"]
VAL_IDS = ["20250201_090000_7", "20250201_090000_7_03", "3-4_56"]
SEALED_IDS = ["20250301_080000_9", "5-6_78"]
EPOCH = 5
N_FRAMES = 20

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def write_teacher(path: Path, identity: str, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    n = N_FRAMES * 40
    frame_order = np.repeat(np.arange(N_FRAMES), 40).astype(np.int32)
    labels = rng.choice([-1, 0, 1], size=n, p=[0.05, 0.75, 0.20]).astype(np.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        pc = f.create_group("point_cloud")
        pc["points"] = rng.normal(size=(n, 3)).astype(np.float32)
        pc["intensity"] = rng.integers(0, 256, size=n, dtype=np.uint8)
        pc["alpha"] = rng.integers(0, 256, size=n, dtype=np.uint8)
        pc["confidence"] = rng.random(n).astype(np.float32)
        pc["frame_order"] = frame_order
        pc["pixel_xy"] = rng.integers(0, 256, size=(n, 2)).astype(np.float32)
        an = f.create_group("annotation")
        an["point_label"] = labels
        an["valid_mask"] = labels != -1
        f.attrs["video_name"] = identity
    return path


class World:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.teacher = {i: write_teacher(root / "teacher" / f"{i}{SUFFIX}", i, k)
                        for k, i in enumerate(TRAIN_IDS + VAL_IDS)}
        self.train_list = self.write_list("train_core.txt", TRAIN_IDS)
        self.val_list = self.write_list("validation.txt", VAL_IDS)
        self.sanity_list = self.write_list("sanity.txt", SANITY_IDS)
        self.pins, self.manifest = self.contract("pins.json")
        self.run_dir = root / "run"
        self.config = {"model": "mlp_baseline", "num_classes": 2, "feature_names": ["intensity", "confidence"],
                       "feature_dim": 2, "width": 16, "depth": 2, "expansion": 2, "dropout": 0.0,
                       "no_global_context": False, "no_normalize_points": False, "ignore_index": -1,
                       "window_size_frames": 16, "window_stride_frames": 8, "include_tail_window": True}
        self.checkpoint = self.write_checkpoint(self.run_dir / f"checkpoint_epoch_{EPOCH:04d}.pt", EPOCH)
        self.run_provenance = self.write_run_provenance(self.run_dir / prov.RUN_PROVENANCE_NAME)
        self.outputs = root / "outputs"

    def write_list(self, name: str, ids: list[str], *, paths: list[Path] | None = None) -> Path:
        path = self.root / "lists" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        items = paths if paths is not None else [self.teacher[i] for i in ids]
        path.write_text("\n".join(str(p) for p in items) + "\n", encoding="utf-8")
        return path

    def contract(self, name: str) -> tuple[Path, Path]:
        directory = self.root / "contract"
        directory.mkdir(parents=True, exist_ok=True)
        registry = directory / "registry.json"
        registry.write_text(json.dumps({"schema": "stage5_seal_registry_v1", "sealed_video_identities": SEALED_IDS,
                                        "sealed_list_identity_sha256": "sealed-list-hash",
                                        "sealed_until": "S5-20c"}), encoding="utf-8")
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({
            "schema": "stage5_split_contract_v1", "name": "synthetic",
            "lists": {"train_core": {"identity_sha256": list_identity_sha256([self.teacher[i] for i in TRAIN_IDS])},
                      "validation": {"identity_sha256": list_identity_sha256([self.teacher[i] for i in VAL_IDS])},
                      "internal_test": {"identity_sha256": "sealed-list-hash"}},
            "sealed_splits": ["internal_test"], "seal_registry_required": True,
            "allows_new_training": True, "allows_directory_mode": False,
            "input_sha256": {"sanity_list": file_sha256(self.sanity_list)},
        }), encoding="utf-8")
        pins = directory / name
        pins.write_text(json.dumps({"schema": "stage5_split_contract_pins_v1", "pins": {
            "seal_registry": {"path": str(registry), "expected_sha256": file_sha256(registry)},
            "synthetic": {"path": str(manifest), "expected_sha256": file_sha256(manifest)},
        }}), encoding="utf-8")
        return pins, manifest

    def write_checkpoint(self, path: Path, epoch: int, *, seed: int = 0) -> Path:
        torch.manual_seed(seed)
        model = build_stage5_model("mlp_baseline", num_classes=2, feature_dim=2, width=16, depth=2, expansion=2,
                                   dropout=0.0, use_global_context=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": epoch, "model": model.state_dict(), "config": self.config, "best_score": 0.0}, path)
        return path

    def write_run_provenance(self, path: Path, *, manifest_sha256: str | None = None, epoch: int = EPOCH,
                             checkpoint: Path | None = None) -> Path:
        record = prov.build_run_provenance(
            split_manifest="synthetic",
            manifest_sha256=manifest_sha256 or file_sha256(self.manifest),
            train_identity_sha256=list_identity_sha256([self.teacher[i] for i in TRAIN_IDS]),
            val_identity_sha256=list_identity_sha256([self.teacher[i] for i in VAL_IDS]),
            init_checkpoint_sha256=None, config=self.config, loss_spec={"loss": "cross_entropy"},
            git={"head": None, "dirty": False})
        prov.record_checkpoint(record, checkpoint or self.checkpoint, epoch=epoch)
        if path.exists():
            path.unlink()
        prov.write_private_json(path, record)
        return path

    def args(self, out: Path, **overrides) -> list[str]:
        values = {"--checkpoint": self.checkpoint, "--split_manifest": "synthetic", "--split_contract_pins": self.pins,
                  "--train_list": self.train_list, "--val_list": self.val_list,
                  "--selected_train_list": self.sanity_list, "--output_dir": out, "--device": "cpu",
                  "--evaluation_profile": "s5_18", "--run_provenance": self.run_provenance}
        values.update(overrides)
        argv = []
        for key, value in values.items():
            if value is not None:
                argv += [key, str(value)]
        return argv


def run(argv: list[str], *, flags: tuple[str, ...] = ("--no_write_ply", "--strict_checkpoint")
        ) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *argv, *flags], capture_output=True, text=True)


def test_success(world: World) -> Path:
    print("[1] S5-18 profile: success and generation-time records")
    out = world.outputs / "ok"
    result = run(world.args(out))
    check(result.returncode == 0, f"evaluation completes (exit {result.returncode}: {result.stderr[-300:]})")
    record_path = out / prov.EVALUATION_PROVENANCE_NAME
    coverage_path = out / prov.EVALUATION_COVERAGE_NAME
    check(record_path.is_file() and coverage_path.is_file(), "evaluation_provenance.json and coverage are written")
    if not record_path.is_file():
        return out
    for path in (record_path, coverage_path):
        check(stat.S_IMODE(os.stat(path).st_mode) == 0o600, f"{path.name} is 0600")
    checkpoint_sha = file_sha256(world.checkpoint)
    record = prov.verify_evaluation_directory(out, expected_epoch=EPOCH, expected_checkpoint_sha256=checkpoint_sha)
    check(record["checkpoint"]["file_name"] == world.checkpoint.name, "the record names the checkpoint file")
    check(record["run_provenance_sha256"] == file_sha256(world.run_provenance), "the record binds the run provenance")
    check(record["roles"]["validation"]["identity_sha256"] ==
          list_identity_sha256([world.teacher[i] for i in VAL_IDS]), "validation role identity recorded")
    check(record["roles"]["train_sanity"]["identity_set_fingerprint"] == prov.identity_set_fingerprint(SANITY_IDS),
          "sanity3 fingerprint recorded")
    check(record["window"] == {"size": 16, "stride": 8, "include_tail": True}, "window recorded")
    check(record["ply_written"] is False and not (out / "ply").exists(), "no PLY output")
    coverage = ArtifactCoverage.from_json(coverage_path)
    for name in prov.EVALUATION_ARTIFACTS:
        ids = coverage.lookup(out / name)
        check(sorted(ids) == sorted(SANITY_IDS + VAL_IDS), f"coverage of {name} is exactly sanity3 + validation")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    check([Path(p).name for p in summary["selected_train_files"]] == [world.teacher[i].name for i in SANITY_IDS],
          "sanity3 is the Step 0 list, in its order (no random selection)")
    shared = prov.shared_summary(record)
    text = json.dumps(shared)
    check(not any(i in text for i in TRAIN_IDS + VAL_IDS) and str(world.root) not in text,
          "the shareable provenance summary carries no identity and no path")
    check(all(len(v) == 16 for role in shared["roles"].values() for k, v in role.items() if k.endswith("16")),
          "role hashes are truncated to 16 digits in the shareable summary")

    # consumer side: tampering is detected
    tampered = world.outputs / "tampered"
    shutil.copytree(out, tampered)
    with (tampered / "h5_metrics.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    try:
        prov.verify_evaluation_directory(tampered, expected_epoch=EPOCH, expected_checkpoint_sha256=checkpoint_sha)
        check(False, "a changed artifact is detected by the consumer")
    except prov.ProvenanceError:
        check(True, "a changed artifact is detected by the consumer")
    for kwargs, label in (({"expected_epoch": EPOCH + 1, "expected_checkpoint_sha256": checkpoint_sha}, "epoch"),
                          ({"expected_epoch": EPOCH, "expected_checkpoint_sha256": "0" * 64}, "checkpoint hash")):
        try:
            prov.verify_evaluation_directory(out, **kwargs)
            check(False, f"the consumer refuses another expected {label}")
        except prov.ProvenanceError:
            check(True, f"the consumer refuses another expected {label}")
    return out


def refused(world: World, label: str, argv: list[str], expect: str, *,
            flags: tuple[str, ...] = ("--no_write_ply", "--strict_checkpoint")) -> None:
    out = Path(argv[argv.index("--output_dir") + 1])
    result = run(argv, flags=flags)
    check(result.returncode != 0, f"{label}: refused (exit {result.returncode})")
    check(expect in result.stderr, f"{label}: the reason is named ({expect!r})")
    check(not (out / "summary.json").exists() and not (out / prov.EVALUATION_PROVENANCE_NAME).exists(),
          f"{label}: nothing was evaluated or recorded")


def test_refusals(world: World) -> None:
    print("[2] refusals before evaluation")
    o = world.outputs
    reordered = world.write_list("validation_reordered.txt", list(reversed(VAL_IDS)))
    refused(world, "validation in another order", world.args(o / "r1", **{"--val_list": reordered}),
            "not the manifest's validation list")
    swapped = world.write_list("train_with_val.txt", TRAIN_IDS[:-1] + [VAL_IDS[0]])
    wrong_val = world.write_list("val_with_train.txt", [TRAIN_IDS[-1]] + VAL_IDS[1:])
    refused(world, "train list is not train_core", world.args(o / "r2", **{"--train_list": swapped,
                                                                            "--val_list": wrong_val}),
            "not the manifest's train_core list")
    sanity_other_order = world.write_list("sanity_other.txt", list(reversed(SANITY_IDS)))
    refused(world, "sanity list is not the Step 0 file", world.args(o / "r3", **{"--selected_train_list":
                                                                                  sanity_other_order}),
            "not the Step 0 sanity list")

    other_checkpoint = world.write_checkpoint(world.root / "other" / world.checkpoint.name, EPOCH, seed=1)
    refused(world, "checkpoint the run did not record", world.args(o / "r4", **{"--checkpoint": other_checkpoint}),
            "SHA-256 differs from the run's record")
    epoch4 = world.write_run_provenance(world.root / "rp_epoch4.json", epoch=4)
    refused(world, "epoch not recorded", world.args(o / "r5", **{"--run_provenance": epoch4}),
            "records 0 checkpoint(s) for epoch 5")
    other_manifest = world.write_run_provenance(world.root / "rp_manifest.json", manifest_sha256="f" * 64)
    refused(world, "run under another manifest", world.args(o / "r6", **{"--run_provenance": other_manifest}),
            "differs from the active contract")
    refused(world, "PLY output requested", world.args(o / "r7"), "--no_write_ply", flags=("--strict_checkpoint",))
    refused(world, "run provenance missing", world.args(o / "r8", **{"--run_provenance": None}), "--run_provenance")
    refused(world, "sanity list missing", world.args(o / "r9", **{"--selected_train_list": None}),
            "--selected_train_list")
    busy = o / "r10"
    busy.mkdir(parents=True)
    (busy / "left_over.txt").write_text("x", encoding="utf-8")
    refused(world, "non-empty output directory", world.args(busy), "must be new or empty")
    refused(world, "another window", world.args(o / "r11", **{"--window_size_frames": 12}), "evaluation window")


def test_sealed(world: World) -> None:
    print("[3] a sealed video is refused")
    sealed = write_teacher(world.root / "teacher" / f"{SEALED_IDS[0]}{SUFFIX}", SEALED_IDS[0], 99)
    val_with_sealed = world.write_list("val_sealed.txt", [], paths=[world.teacher[VAL_IDS[0]], sealed])
    refused(world, "sealed video in the validation list", world.args(world.outputs / "s1", **{"--val_list":
                                                                                           val_with_sealed}),
            "sealed video")


def test_legacy(world: World) -> None:
    print("[4] legacy profile unchanged")
    out = world.outputs / "legacy"
    argv = world.args(out, **{"--evaluation_profile": None, "--run_provenance": None})
    result = run(argv)
    check(result.returncode == 0, f"legacy evaluation completes (exit {result.returncode}: {result.stderr[-300:]})")
    check((out / "summary.json").is_file(), "legacy writes its usual outputs")
    check(not (out / prov.EVALUATION_PROVENANCE_NAME).exists() and not (out / prov.EVALUATION_COVERAGE_NAME).exists(),
          "legacy writes no S5-18 records")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="s5_18_eval_") as tmp:
        world = World(Path(tmp))
        test_success(world)
        test_refusals(world)
        test_sealed(world)
        test_legacy(world)
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 evaluator provenance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
