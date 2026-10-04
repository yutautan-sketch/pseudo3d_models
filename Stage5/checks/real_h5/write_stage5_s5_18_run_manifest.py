from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.evaluation import roles  # noqa: E402
from stage5.utils.file_list_mode import list_content_sha256, list_identity_sha256, read_file_list  # noqa: E402
from stage5.utils.split_contract import SplitContractError, resolve_active_contract  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: the launch manifest of one arm (management document 3.1 / 6).
#
# Written by run_stage5_s5_18_arm.sh BEFORE anything is launched, and it is
# also the launcher's last gate: the train / validation lists must be the
# pinned manifest's train_core / validation (full identity SHA-256), and the
# initial weights must have the fixed SHA-256. A failure writes nothing and
# exits non-zero, so the launcher stops.
#
# The manifest records the launch environment as a list of KEY=VALUE tokens --
# the child's complete environment, which the writer checks against its own
# (it is started with env -i and the same tokens) -- and the command as a
# token list (not a free-form string), so that
# check_stage5_s5_18_parity.py can classify every token of the two arms'
# launches. It holds real paths and is written 0600 to the private work area,
# outside the run directory (the launcher refuses a non-empty run directory).
# ----------------------------------------------------------------------------

MANIFEST_SCHEMA = "stage5_s5_18_launch_manifest_v1"
ARMS = ("a", "b")
MODES = ("dry_run", "input_check", "gpu_preflight", "training")
PEP538_COERCION_VALUES = ("C.UTF-8", "C.utf8", "UTF-8")


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    contract = resolve_active_contract(manifest_key=args.split_manifest, pins_path=args.split_contract_pins)
    train = read_file_list(args.train_list, label="train_core")
    val = read_file_list(args.val_list, label="validation")
    roles.assert_training_roles(contract, train_paths=train, val_paths=val)
    init = Path(args.init_checkpoint)
    if not init.is_file():
        raise SplitContractError("the initial checkpoint is missing")
    init_sha = file_sha256(init)
    if init_sha != args.expected_init_sha256.lower():
        raise SplitContractError("the initial checkpoint SHA-256 differs from the fixed value")
    env_tokens = list(args.env)
    for token in env_tokens:
        if "=" not in token or not token.split("=", 1)[0].isidentifier():
            raise ValueError("every --env value must be KEY=VALUE")
    keys = [t.split("=", 1)[0] for t in env_tokens]
    if len(set(keys)) != len(keys):
        raise ValueError("an environment key is given more than once")
    # The launcher starts this writer with `env -i` and the very tokens it records, exactly as it will start
    # the child (report 14.11-1). Anything else in the environment means the record would not describe the
    # child's real settings, so nothing is written.
    recorded = dict(t.split("=", 1) for t in env_tokens)
    actual = dict(os.environ)
    # The one variable Python itself may add at start-up: PEP 538 C-locale coercion sets LC_CTYPE when no
    # locale is configured. It is ignored only when it was not among the tokens and holds a coercion value;
    # the manifest records that it happened.
    coerced = ("LC_CTYPE" not in recorded and actual.get("LC_CTYPE") in PEP538_COERCION_VALUES)
    if coerced:
        actual.pop("LC_CTYPE")
    if actual != recorded:
        extra = sorted(set(actual) - set(recorded))
        missing = sorted(set(recorded) - set(actual))
        differing = sorted(k for k in set(actual) & set(recorded) if actual[k] != recorded[k])
        raise ValueError(f"the writer's environment differs from the recorded tokens "
                         f"(extra {extra}, missing {missing}, differing {differing})")
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": prov.utc_now(),
        "arm": args.arm,
        "mode": args.mode,
        "output_dir": str(Path(args.output_dir)),
        "experiment_name": args.experiment_name,
        "split_manifest": args.split_manifest,
        "manifest_sha256": contract.manifest.sha256,
        "train_list": {"path": str(Path(args.train_list)), "identity_sha256": list_identity_sha256(train),
                       "content_sha256": list_content_sha256(train), "n": len(train)},
        "val_list": {"path": str(Path(args.val_list)), "identity_sha256": list_identity_sha256(val),
                     "content_sha256": list_content_sha256(val), "n": len(val)},
        "init_checkpoint": {"path": str(init), "sha256": init_sha},
        "launch_env": env_tokens,
        "launch_env_verified_equal_to_process_environment": True,
        "python_locale_coercion_ignored": coerced,
        "command": shlex.split(args.command),
        "planned_optimizer_steps_per_epoch": args.planned_steps_per_epoch,
        "git": prov.git_state(Path(args.repo_dir)),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-18: gate and record one arm's launch (private manifest).")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument("--train_list", required=True)
    parser.add_argument("--val_list", required=True)
    parser.add_argument("--init_checkpoint", required=True)
    parser.add_argument("--expected_init_sha256", required=True)
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE, repeated, in launch order")
    parser.add_argument("--command", required=True, help="the launch command as one shell string")
    parser.add_argument("--planned_steps_per_epoch", type=int, default=None)
    parser.add_argument("--repo_dir", default=str(REPO_ROOT))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_manifest(args)
    except (SplitContractError, ValueError) as error:
        # Positions and reasons only; no path or video identity.
        print(f"STOP ({error.__class__.__name__}): {error}", file=sys.stderr)
        return 2
    directory = Path(args.manifest_dir)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    stamp = manifest["created_utc"].replace(":", "").replace("-", "")
    target = directory / f"s5_18_{args.arm}_{args.mode}_{stamp}_DO_NOT_SHARE.json"
    prov.write_private_json(target, manifest)
    print(f"launch manifest written ({args.arm}, {args.mode}); roles and initial weights verified")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
