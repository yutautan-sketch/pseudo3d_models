from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from stage5.evaluation import roles  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402
from stage5.s519.inference import infer_split, load_s519_checkpoint, saved_window  # noqa: E402
from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory  # noqa: E402
from stage5.s519.run_state import RunDirectory, load_manifest, verify_run  # noqa: E402
from stage5.s519.runtime import code_record  # noqa: E402
from stage5.s519.state import s519_record  # noqa: E402
from stage5.s519.video_data import make_s519_dataset  # noqa: E402
from stage5.utils.h5_io import read_path_list  # noqa: E402
from stage5.utils.split_contract import resolve_active_contract  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19 S19-4c: inference from a recorded epoch of an S5-19 run into a new
# evaluation directory (same layout as the trainer's). Used only where a
# re-inference is separately approved (Q1: the normal path keeps the
# trainer's own predictions and never re-infers for the best).
#
# The checkpoint and its expected SHA-256 come from the run's verified epoch
# manifest. The model is rebuilt from the saved preset (whole-model strict
# load), the window is the saved one. Inputs are the validation list, plus the
# Step 0 sanity list when --with_sanity is given; both are checked against the
# split manifest and the seal before any H5 is opened.
# ----------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-19 inference of one recorded epoch.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output_dir", required=True, help="new directory")
    parser.add_argument("--train_list", required=True)
    parser.add_argument("--val_list", required=True)
    parser.add_argument("--sanity_list", default=None)
    parser.add_argument("--with_sanity", action="store_true")
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run = RunDirectory(Path(args.run_dir))
    if args.with_sanity and not args.sanity_list:  # before any list is read (report 31.2)
        raise S519Error("config_invalid", "--with_sanity needs --sanity_list")
    train_paths, val_paths = read_path_list(args.train_list), read_path_list(args.val_list)
    sanity_paths = read_path_list(args.sanity_list) if args.with_sanity else []
    contract = resolve_active_contract(manifest_key=args.split_manifest, pins_path=args.split_contract_pins,
                                       coverage_path=None)
    contract.assert_paths_allowed(val_paths, purpose="inference inputs")
    contract.assert_paths_allowed(sanity_paths, purpose="inference inputs")
    roles.assert_list_is_role(contract, val_paths, "validation", label="validation inputs")
    if args.with_sanity:
        roles.assert_step0_sanity(contract, Path(args.sanity_list), sanity_paths, train_paths)

    manifest = load_manifest(run, args.epoch)
    identity = {key: manifest[key] for key in ("logical_run_id", "preset", "run_seed", "active_sha256",
                                               "training_contract_sha256", "split_manifest_sha256")}
    verify_run(run, identity)
    if identity["split_manifest_sha256"] != contract.manifest.sha256:
        raise S519Error("run_identity_mismatch", "the run was trained under another split manifest")
    checkpoint_path = run.root / manifest["checkpoint"]["path"]
    checkpoint_sha = manifest["checkpoint"]["sha256"]
    checkpoint = load_s519_checkpoint(checkpoint_path, expected_sha256=checkpoint_sha)
    record = s519_record(checkpoint)
    device = torch.device(args.device)

    splits = [SplitInput("validation", infer_split(checkpoint, make_s519_dataset(val_paths), device), val_paths)]
    if args.with_sanity:
        splits.insert(0, SplitInput("train_sanity", infer_split(checkpoint, make_s519_dataset(sanity_paths), device),
                                    sanity_paths))
    split = record["training_contract"]["split"]
    run_identity = RunIdentity(identity["logical_run_id"], "inference", identity["preset"], identity["run_seed"],
                               identity["active_sha256"], identity["training_contract_sha256"], split["manifest"],
                               split["manifest_sha256"], split["train_core_identity_sha256"],
                               split["validation_identity_sha256"])
    write_evaluation_directory(
        Path(args.output_dir), label=args.label, epoch=args.epoch, checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha, run=run_identity, splits=splits,
        sanity_list_sha256=file_sha256(args.sanity_list) if args.with_sanity else None,
        window=saved_window(checkpoint), git=code_record()["git"], generation="approved_reinference")
    print(f"inference written: {args.label} (epoch {args.epoch})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
