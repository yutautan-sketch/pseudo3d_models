from __future__ import annotations

import csv
import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import evaluate_stage5_geometry as cli  # noqa: E402
from checks.dummy import check_dummy_geometry_cli_guard as base  # noqa: E402  (synthetic world builders only)
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.evaluation import shared_schema as ss  # noqa: E402
from stage5.utils import geometry_inputs as gi  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import contains_video_identity, file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-1: geometry CLI, producer-record profile (management document 4.1-4.4).
#
#   [1] verify-constants: the constants' inputs equal analyze_gt_video's; it
#       passes only with the full train_core, no input-unevaluable video, the
#       S5-17 derivation counts (defined / undefined-length / GT-positive frames)
#       and equal constants -- a missing video with unchanged medians does not
#       pass; a difference is reported (shared JSON, exit 2), never substituted;
#   [2] diagnose success: provenance/coverage from generation, fixed constants
#       and representations, the shared JSON conforms to the item table and
#       carries no identity or path, the private record is 0600;
#   [3] diagnose refusals, each with nothing shared: label format/epoch,
#       expected hash/epoch, tampered coverage/artifact, missing provenance, a
#       checkpoint changed after evaluation, another validation role or window,
#       a missing NPZ (no fallback), mm mode;
#   [4] a shared JSON that misses a specified item is not written.
#
# The legacy (S5-15) profile is covered, unchanged, by check_dummy_geometry_cli_guard.
# numpy/h5py and git (through the reused synthetic world). No torch, no real data.
# ----------------------------------------------------------------------------

EPOCH = 5
LABEL = "a_e05"
FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def producer_evaluation(world: base.World, directory: Path, *, window=(16, 8, True),
                        validation_identity: str | None = None) -> Path:
    """An evaluation directory as evaluate_stage5.py (S5-18 profile) writes it, from synthetic predictions."""
    checkpoint = directory.parent / "run" / f"checkpoint_epoch_{EPOCH:04d}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        checkpoint.write_bytes(b"synthetic checkpoint epoch 5")
    rows = []
    for split, ids in (("train_sanity", base.SANITY_IDS), ("validation", base.VAL_IDS)):
        for k, identity in enumerate(ids):
            pred = base.prediction(world.arrays, seed=500 + k)
            target = directory / "predictions" / split / f"{identity}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **pred)
            counts = gi.confusion_counts(world.arrays["point_label"].astype(np.int64), world.arrays["valid_mask"],
                                         pred["pred_label"].astype(bool))
            rows.append({"checkpoint": checkpoint.stem, "split": split, "video_name": identity,
                         "h5_path": str(world.teacher[identity]), **counts})
    (directory / "summary.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "checkpoint_epoch": EPOCH,
        "selected_train_files": [str(world.teacher[i]) for i in base.SANITY_IDS],
        "validation_files": [str(world.teacher[i]) for i in base.VAL_IDS],
        "window_size_frames": 16, "window_stride_frames": 8, "include_tail_window": True,
    }), encoding="utf-8")
    with (directory / "h5_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "window_metrics.csv").write_text("checkpoint,split\n", encoding="utf-8")
    manifest = world.pins.parent / "manifest.json"
    prov.write_evaluation_records(
        directory, checkpoint_epoch=EPOCH, checkpoint_sha256=file_sha256(checkpoint),
        checkpoint_file_name=checkpoint.name, run_provenance_sha256="1" * 64, split_manifest="synthetic",
        manifest_sha256=file_sha256(manifest),
        train_core_identity_sha256=list_identity_sha256([world.teacher[i] for i in base.TRAIN_IDS]),
        validation_identity_sha256=validation_identity or list_identity_sha256([world.teacher[i] for i in base.VAL_IDS]),
        val_ids=base.VAL_IDS, sanity_ids=base.SANITY_IDS, sanity_list_sha256=file_sha256(world.sanity_list),
        window=window, git={"head": "synthetic", "dirty": False}, producer="synthetic S5-18 evaluator")
    return checkpoint


def diagnose_args(world: base.World, evaluation: Path, shared: Path, **overrides) -> list[str]:
    values = {"--intermediate_root": world.root / "inter", "--intermediate_suffix": base.INTER_SUFFIX,
              "--evaluation_dir": evaluation, "--checkpoint_label": LABEL, "--expected_epoch": EPOCH,
              "--expected_checkpoint_sha256": None, "--coordinate_mode": "pixel",
              "--private_out_dir": world.root / "private_s18", "--shared_json": shared,
              "--min_validation_evaluable": 1}
    values.update(overrides)
    argv = ["diagnose", *world.common()]
    for key, value in values.items():
        argv += [key, str(value)]
    return argv


EXPECTATION_NAMES = ("S5_17_TRAIN_CORE_VIDEOS", "S5_17_P2_SOURCE_FRAMES", "S5_17_P2_UNDEFINED_FRAMES",
                     "S5_17_P3_SOURCE_FRAMES", "S5_17_P2_DISTANCE_RAW_PX", "S5_17_P3_TOP_K")


def _expect(**values) -> dict:
    saved = {name: getattr(cli, name) for name in EXPECTATION_NAMES}
    for name, value in values.items():
        setattr(cli, name, value)
    return saved


def _verify(argv: list[str], shared: Path) -> tuple[int, dict]:
    shared.unlink(missing_ok=True)
    code = cli.main(argv)
    return code, (json.loads(shared.read_text(encoding="utf-8")) if shared.is_file() else {})


def test_verify_constants(world: base.World) -> None:
    print("[1] verify-constants")
    shared = world.shared / "constants.json"
    argv = ["verify-constants", *world.common(), "--intermediate_root", str(world.root / "inter"),
            "--intermediate_suffix", base.INTER_SUFFIX, "--private_out_dir", str(world.private),
            "--shared_json", str(shared)]
    args = cli.parse_args(argv)
    ctx = cli.load_context(args, coverage_path=None)
    identity = base.TRAIN_IDS[0]
    video = cli.load_video(ctx, identity, cli.PURPOSE_GT, args)
    check(cli.constants_inputs(video) == cli.analyze_gt_video(video)["constants_inputs"],
          "constants_inputs equals analyze_gt_video's constants inputs")

    # (a) the real S5-17 expectations: the synthetic world differs, so it stops and reports
    result = base.cli_run(*argv)
    base.stops(world, result, "synthetic constants differ from the S5-17 record", expect="did not pass")
    payload = json.loads(shared.read_text(encoding="utf-8")) if shared.is_file() else {}
    check(payload.get("passed") is False and "p2_distance_raw_px" in payload.get("failed_checks", []),
          "the difference is reported")
    check(payload.get("authority", {}).get("p2_distance_raw_px") == 15.459296601619856
          and payload.get("authority", {}).get("p3_top_k") == 230
          and payload.get("authority", {}).get("p2_source_frames") == 2143
          and payload.get("authority", {}).get("p2_frames_length_undefined") == 3
          and payload.get("authority", {}).get("p3_source_frames") == 2146, "the stored record stays the authority")
    check(cli.s5_17_constants().p2_distance_raw_px == 15.459296601619856, "the diagnosis constants are not replaced")
    observed = {k: v["observed"] for k, v in payload.get("checks", {}).items()}
    check(observed.get("input_unevaluable_videos") == 1, "the world's one input-unevaluable train_core video is counted")

    # (b) a missing target with every value and count equal: every synthetic video carries the same GT, so the
    #     medians do not move when one is missing -- it must still not pass (report 14.11-2)
    saved = _expect(S5_17_TRAIN_CORE_VIDEOS=observed["train_core_videos_processed"],
                    S5_17_P2_SOURCE_FRAMES=observed["p2_source_frames"],
                    S5_17_P2_UNDEFINED_FRAMES=observed["p2_frames_length_undefined"],
                    S5_17_P3_SOURCE_FRAMES=observed["p3_source_frames"],
                    S5_17_P2_DISTANCE_RAW_PX=observed["p2_distance_raw_px"], S5_17_P3_TOP_K=observed["p3_top_k"])
    fallback = world.root / "inter" / f"{base.FALLBACK_ID}{base.INTER_SUFFIX}"
    original = fallback.read_bytes()
    try:
        code, payload = _verify(argv, shared)
        check(code == 2 and payload.get("failed_checks") == ["input_unevaluable_videos"],
              f"equal constants and counts with a missing target do not pass ({payload.get('failed_checks')})")

        # (c) every video evaluable, same constants (same GT), but more frames than the expected counts: refused
        base.write_intermediate(fallback)
        code, payload = _verify(argv, shared)
        failed = payload.get("failed_checks", [])
        check(code == 2 and {"p2_source_frames", "p3_source_frames"} <= set(failed)
              and not {"input_unevaluable_videos", "p2_distance_raw_px", "p3_top_k"} & set(failed),
              f"equal constants with different derivation counts do not pass ({failed})")
        full = {k: v["observed"] for k, v in payload.get("checks", {}).items()}
        check(full.get("p2_distance_raw_px") == observed["p2_distance_raw_px"],
              "the median is indeed unchanged by the missing video (the case (b) guards against)")

        # (d) complete input, matching counts and constants: passes
        _expect(S5_17_P2_SOURCE_FRAMES=full["p2_source_frames"], S5_17_P3_SOURCE_FRAMES=full["p3_source_frames"],
                S5_17_P2_UNDEFINED_FRAMES=full["p2_frames_length_undefined"])
        code, payload = _verify(argv, shared)
        check(code == 0 and payload.get("passed") is True and payload.get("failed_checks") == [],
              "complete input with equal counts and constants passes")

        # (e) the undefined-length count is checked as its own item, apart from input failures
        _expect(S5_17_P2_UNDEFINED_FRAMES=full["p2_frames_length_undefined"] + 3)
        code, payload = _verify(argv, shared)
        check(code == 2 and payload.get("failed_checks") == ["p2_frames_length_undefined"],
              "a different count of undefined-length frames is reported as that item only")
    finally:
        fallback.write_bytes(original)
        for name, value in saved.items():
            setattr(cli, name, value)


def test_diagnose_success(world: base.World) -> Path:
    print("[2] diagnose: success")
    evaluation = world.root / "s18_eval" / "ok"
    checkpoint = producer_evaluation(world, evaluation)
    shared = world.shared / "diag_ok.json"
    result = base.cli_run(*diagnose_args(world, evaluation, shared,
                                         **{"--expected_checkpoint_sha256": file_sha256(checkpoint)}))
    check(result.returncode == 0, f"diagnose completes (exit {result.returncode}: {result.stderr[-300:]})")
    base.clean_output(world, result, "diagnose success")
    if not shared.is_file():
        return evaluation
    payload = json.loads(shared.read_text(encoding="utf-8"))
    check(ss.problems(payload, ss.S5_18_GEOMETRY_SPEC) == [], "the shared JSON conforms to the item table")
    check(payload["schema"] == cli.S5_18_SCHEMA and payload["arm"] == "a", "schema _v2 and arm")
    check(payload["constants"]["p2_distance_raw_px"] == 15.459296601619856 and payload["constants"]["p3_top_k"] == 230,
          "the S5-17 stored constants are used")
    check(payload["representations"] == ["c_axis", "b_obb", "d_bestframe"] and payload["primary_representation"] ==
          "c_axis", "fixed representations, (c) primary")
    check(payload["provenance"]["checkpoint_file_hash_state"] == "match", "the checkpoint file is re-hashed: match")
    text = shared.read_text(encoding="utf-8")
    check(not contains_video_identity(text) and str(world.root) not in text, "no identity and no path in the shared JSON")
    private = world.root / "private_s18" / f"geometry_diagnosis_{LABEL}_DO_NOT_SHARE.json"
    check(private.is_file() and stat.S_IMODE(os.stat(private).st_mode) == 0o600, "private record written 0600")
    return evaluation


def refusal(world: base.World, label: str, argv: list[str], expect: str) -> None:
    shared = Path(argv[argv.index("--shared_json") + 1])
    result = base.cli_run(*argv)
    base.stops(world, result, label, expect=expect)
    check(not shared.exists(), f"{label}: nothing shared")


def test_diagnose_refusals(world: base.World, good: Path) -> None:
    print("[3] diagnose: refusals")
    checkpoint = good.parent / "run" / f"checkpoint_epoch_{EPOCH:04d}.pt"
    sha = file_sha256(checkpoint)
    s = world.shared
    ok = {"--expected_checkpoint_sha256": sha}
    refusal(world, "label format", diagnose_args(world, good, s / "r1.json", **ok, **{"--checkpoint_label": "x_e05"}),
            "--checkpoint_label")
    refusal(world, "label epoch", diagnose_args(world, good, s / "r2.json", **ok, **{"--checkpoint_label": "a_e10"}),
            "different epoch")
    refusal(world, "fixed label outside {5,10,20}",
            diagnose_args(world, good, s / "r3.json", **ok, **{"--checkpoint_label": "a_e07", "--expected_epoch": 7}),
            "fixed-epoch label")
    refusal(world, "expected hash", diagnose_args(world, good, s / "r4.json", **{"--expected_checkpoint_sha256": "0" * 64}),
            "SHA-256 differs from the expected")
    refusal(world, "expected epoch",
            diagnose_args(world, good, s / "r5.json", **ok, **{"--checkpoint_label": "a_e10", "--expected_epoch": 10}),
            "epoch differs")

    def variant(name: str, mutate) -> Path:
        target = world.root / "s18_eval" / name
        shutil.copytree(good, target)
        mutate(target)
        return target

    refusal(world, "coverage tampered",
            diagnose_args(world, variant("cov", lambda d: open(d / prov.EVALUATION_COVERAGE_NAME, "a").write(" ")),
                          s / "r6.json", **ok), "coverage record")
    refusal(world, "artifact tampered",
            diagnose_args(world, variant("art", lambda d: open(d / "h5_metrics.csv", "a").write("\n")),
                          s / "r7.json", **ok), "hash recorded at generation")
    refusal(world, "provenance missing",
            diagnose_args(world, variant("noprov", lambda d: (d / prov.EVALUATION_PROVENANCE_NAME).unlink()),
                          s / "r8.json", **ok), "is missing")
    refusal(world, "NPZ missing (no fallback)",
            diagnose_args(world, variant("npz", lambda d: (d / "predictions" / "validation" /
                                                           f"{base.VAL_IDS[0]}.npz").unlink()),
                          s / "r9.json", **ok), "no fallback")
    refusal(world, "mm mode", diagnose_args(world, good, s / "r10.json", **ok, **{"--coordinate_mode": "mm"}),
            "mm mode stops")

    other_role = world.root / "s18_eval" / "role"
    other_role.mkdir(parents=True)
    producer_evaluation(world, other_role, validation_identity="2" * 64)
    refusal(world, "another validation role", diagnose_args(world, other_role, s / "r11.json", **ok), "validation role")
    other_window = world.root / "s18_eval" / "window"
    other_window.mkdir(parents=True)
    producer_evaluation(world, other_window, window=(16, 8, False))
    refusal(world, "another window", diagnose_args(world, other_window, s / "r12.json", **ok), "window")

    changed = world.root / "s18_eval" / "changed_ckpt"
    changed.mkdir(parents=True)
    ckpt = producer_evaluation(world, changed)
    original = ckpt.read_bytes()
    try:
        ckpt.write_bytes(original + b" changed after evaluation")
        refusal(world, "checkpoint changed after evaluation", diagnose_args(world, changed, s / "r13.json", **ok),
                "does not match the current file")
    finally:
        ckpt.write_bytes(original)


def test_schema_gate(world: base.World, good: Path) -> None:
    print("[4] a payload missing a specified item is not written")
    shared = world.shared / "gate.json"
    sha = file_sha256(good.parent / "run" / f"checkpoint_epoch_{EPOCH:04d}.pt")
    spec = ss.S5_18_GEOMETRY_SPEC
    stricter = ss.Spec(spec.name, spec.vocabulary, spec.items + (ss.Item("synthetic.extra", "not_in_payload", "number"),))
    saved = cli.shared_schema.S5_18_GEOMETRY_SPEC
    try:
        cli.shared_schema.S5_18_GEOMETRY_SPEC = stricter
        code = cli.main(diagnose_args(world, good, shared, **{"--expected_checkpoint_sha256": sha}))
    finally:
        cli.shared_schema.S5_18_GEOMETRY_SPEC = saved
    check(code == 2, "the diagnosis stops on a specification problem")
    check(not shared.exists(), "nothing is shared")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="s5_18_geo_") as tmp:
        world = base.World(Path(tmp))
        test_verify_constants(world)
        good = test_diagnose_success(world)
        test_diagnose_refusals(world, good)
        test_schema_gate(world, good)
    checks = CHECKS + base.CHECKS
    failures = FAILURES + base.FAILURES
    print(f"checks: {checks}, failures: {len(failures)}")
    if failures:
        return 1
    print("All S5-18 geometry producer checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
