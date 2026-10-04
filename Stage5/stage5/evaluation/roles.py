from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from stage5.utils.file_list_mode import list_identity_sha256
from stage5.utils.split_contract import ActiveContract, SplitContractError
from stage5.utils.split_identity import extract_video_identities, file_sha256

# ----------------------------------------------------------------------------
# S5-18 S18-1: purpose allow-lists by ROLE (management document 3.2).
#
# The seal guard (ActiveContract.assert_paths_allowed) only refuses sealed
# videos; it does not check that a list used as "validation" IS the manifest's
# validation, or that training reads train_core only. These checks do, by the
# FULL identity SHA-256 recorded in the pinned manifest, before any listed file
# is opened. The sanity list is tied to Step 0 by its file SHA-256 in the
# manifest's input record, never selected at random.
#
# stdlib only.
# ----------------------------------------------------------------------------

SANITY_COUNT = 3


def _single_identity(path: Path, *, label: str, index: int) -> str:
    found = extract_video_identities(Path(path).name)
    if len(found) != 1:
        raise SplitContractError(f"{label} #{index}: the file name does not carry exactly one video identity")
    return found[0]


def list_identities(paths: Sequence[str | Path], *, label: str) -> list[str]:
    ids = [_single_identity(Path(p), label=label, index=i) for i, p in enumerate(paths)]
    if len(set(ids)) != len(ids):
        raise SplitContractError(f"{label} names the same video identity more than once")
    return ids


def manifest_identity(contract: ActiveContract, role: str) -> str:
    expected = (contract.manifest.lists.get(role) or {}).get("identity_sha256")
    if not expected:
        raise SplitContractError(f"the manifest records no full identity SHA-256 for {role!r}")
    return str(expected)


def assert_list_is_role(contract: ActiveContract, paths: Sequence[str | Path], role: str, *, label: str) -> None:
    """The list must be exactly the manifest's `role` list: same videos, same order (full identity SHA-256)."""
    if not paths:
        raise SplitContractError(f"{label} is empty")
    list_identities(paths, label=label)
    if list_identity_sha256([Path(p) for p in paths]) != manifest_identity(contract, role):
        raise SplitContractError(f"{label} is not the manifest's {role} list (full identity SHA-256 differs)")


def assert_step0_sanity(contract: ActiveContract, sanity_list: Path, sanity_paths: Sequence[str | Path],
                        train_core_paths: Sequence[str | Path]) -> list[str]:
    """The sanity list is the Step 0 file (hash in the manifest's input record): 3 videos inside train_core."""
    source = contract.manifest.source_path
    if file_sha256(source) != contract.manifest.sha256:
        raise SplitContractError("the split manifest changed after it was verified against its pin")
    recorded = (json.loads(source.read_text(encoding="utf-8")).get("input_sha256") or {}).get("sanity_list")
    if not recorded:
        raise SplitContractError("the manifest records no Step 0 sanity-list hash, so sanity3 cannot be confirmed")
    if not Path(sanity_list).is_file() or file_sha256(sanity_list) != recorded:
        raise SplitContractError("the train_sanity list is not the Step 0 sanity list (file SHA-256 differs)")
    sanity_ids = list_identities(sanity_paths, label="train_sanity")
    core_ids = list_identities(train_core_paths, label="train_core")
    if len(sanity_ids) != SANITY_COUNT or not set(sanity_ids) <= set(core_ids):
        raise SplitContractError("train_sanity must be exactly 3 videos, all inside train_core")
    return sanity_ids


def assert_training_roles(contract: ActiveContract, *, train_paths: Sequence[str | Path],
                          val_paths: Sequence[str | Path]) -> None:
    """New S5-18 training: train is train_core, validation is validation. Checked before any H5 is opened."""
    assert_list_is_role(contract, train_paths, "train_core", label="training inputs")
    assert_list_is_role(contract, val_paths, "validation", label="validation inputs")


def assert_evaluation_roles(contract: ActiveContract, *, train_core_paths: Sequence[str | Path],
                            val_paths: Sequence[str | Path], sanity_list: Path,
                            sanity_paths: Sequence[str | Path]) -> list[str]:
    """S5-18 evaluation: validation18 and the Step 0 sanity3 (inside train_core), nothing else."""
    assert_list_is_role(contract, train_core_paths, "train_core", label="evaluation train list")
    assert_list_is_role(contract, val_paths, "validation", label="evaluation validation list")
    return assert_step0_sanity(contract, sanity_list, sanity_paths, train_core_paths)
