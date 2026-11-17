from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from stage5.evaluation.provenance import canonical_sha256
from stage5.utils.split_identity import file_sha256

from .config import INIT_ARTIFACT_SHA256, SCHEMA_VERSION, active_record, fixed_training_contract
from .errors import S519Error
from .presets import ContextSpec, check_run_seed, spec_from_mapping

# ----------------------------------------------------------------------------
# S5-19 S19-3: state contracts (Policy 3.6, 7.2.4, 7.2.5).
#
# Three separate entries, never mixed:
#   1. load_initial_artifact   -- new start from the S3DIS-transfer GroupNorm
#      init. File SHA-256 first (before torch.load), then the state key set must
#      equal "pointnext." + model.pointnext keys exactly, shapes / dtypes equal,
#      values finite; then a strict load into model.pointnext only. Optimizer,
#      epoch and RNG of the artifact are never used. The new modules keep their
#      own s519-init-v1 values. No random fallback.
#   2. build_model_from_checkpoint -- an S5-19 checkpoint (resume / inference):
#      the saved spec passes the same validator as a new one; the initial entry
#      refuses experimental specs and re-checks the fixed preset and seed
#      (42/100/200) and the empty override record; the model is rebuilt from
#      the SAVED spec, its recomputed structure hash must equal the saved one,
#      every saved tensor is checked (type, shape, dtype, finite) and the whole
#      model is loaded with strict=True.
#   3. resume checks -- structure hash and training-contract hash compared
#      separately with the request; the saved contract must still carry the
#      fixed initial values; only the output directory and the log verbosity may
#      change; the optimizer must match the contract and the model's parameters.
# Writing checkpoints, the epoch-complete manifest and the restore order of
# counters / sampler / RNG are S19-4.
# ----------------------------------------------------------------------------

S519_RECORD_KEYS = frozenset(
    {"schema", "requested", "active", "active_sha256", "parameter_counts", "training_contract",
     "training_contract_sha256"}
)
RESUME_MUTABLE_SETTINGS: tuple[str, ...] = ("output_dir", "verbosity")


def load_initial_artifact(model: nn.Module, path: str | Path, *,
                          expected_sha256: str = INIT_ARTIFACT_SHA256) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise S519Error("init_artifact_missing", "the initial artifact is missing; no random fallback")
    digest = file_sha256(path)
    if digest != expected_sha256:
        raise S519Error("init_artifact_hash_mismatch", "the initial artifact SHA-256 differs from the fixed value")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise S519Error("init_artifact_format_invalid", "the artifact has no 'model' state dict")
    state = payload["model"]
    expected = {f"pointnext.{key}": value for key, value in model.pointnext.state_dict().items()}
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        # Unknown keys (an s519_context.* key included) are a stop, never dropped.
        raise S519Error(
            "init_artifact_keys_mismatch",
            f"{len(missing)} missing and {len(unexpected)} unexpected keys",
            missing=missing[:10], unexpected=unexpected[:10],
        )
    for key, reference in expected.items():
        value = state[key]
        if not torch.is_tensor(value):
            raise S519Error("init_artifact_format_invalid", f"{key} is not a tensor")
        if tuple(value.shape) != tuple(reference.shape) or value.dtype != reference.dtype:
            raise S519Error("init_artifact_tensor_mismatch", f"{key}: shape/dtype differ", key=key)
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise S519Error("init_artifact_non_finite", f"{key} holds NaN or Inf", key=key)
    stripped = {key[len("pointnext."):]: value for key, value in state.items()}
    model.pointnext.load_state_dict(stripped, strict=True)
    return {
        "artifact_sha256": digest,
        "num_keys": len(state),
        "metadata_keys": sorted(str(key) for key in payload if key != "model"),
    }


def s519_record(checkpoint: Any) -> Mapping[str, Any]:
    """The `s519` record of an S5-19 checkpoint, after format and schema checks."""
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("model"), Mapping):
        raise S519Error("checkpoint_format_invalid", "not an S5-19 checkpoint (no model state)")
    if checkpoint.get("schema") != SCHEMA_VERSION:
        raise S519Error("checkpoint_schema_mismatch", f"checkpoint schema {checkpoint.get('schema')!r}")
    record = checkpoint.get("s519")
    if not isinstance(record, Mapping) or not S519_RECORD_KEYS <= set(record):
        raise S519Error("checkpoint_format_invalid", "the s519 record is missing or incomplete")
    if record["schema"] != SCHEMA_VERSION:
        raise S519Error("checkpoint_schema_mismatch", f"s519 record schema {record['schema']!r}")
    # The stored hashes must describe the stored records (a tampered record is not a mismatch of the request).
    if canonical_sha256(record["active"]) != record["active_sha256"] or \
            canonical_sha256(record["training_contract"]) != record["training_contract_sha256"]:
        raise S519Error("checkpoint_format_invalid", "a stored hash does not match its stored record")
    return record


def spec_from_record(record: Mapping[str, Any], *, allow_experimental: bool = False) -> tuple[ContextSpec, int]:
    """Saved spec and run seed after the same validation as a new start.

    The initial entry (allow_experimental=False) refuses experimental specs, re-checks the seed range and
    requires the requested record to name the same preset and seed with no override."""
    active = record["active"]
    if not isinstance(active, Mapping):
        raise S519Error("checkpoint_spec_invalid", "the saved active record is not a mapping")
    try:
        spec = spec_from_mapping(active.get("spec"))
    except S519Error as error:
        raise S519Error("checkpoint_spec_invalid", f"saved spec rejected: {error}") from error
    run_seed = record["training_contract"].get("run_seed") if isinstance(record["training_contract"], Mapping) else None
    if isinstance(run_seed, bool) or not isinstance(run_seed, int):
        raise S519Error("checkpoint_spec_invalid", f"saved run seed {run_seed!r} is not an int")
    if spec.experimental and not allow_experimental:
        raise S519Error("checkpoint_experimental_refused", "an experimental checkpoint cannot enter the initial runs")
    if not spec.experimental:
        try:
            check_run_seed(run_seed)
        except S519Error as error:
            raise S519Error("checkpoint_spec_invalid", f"saved run seed rejected: {error}") from error
        requested = record["requested"]
        requested_seed = requested.get("run_seed") if isinstance(requested, Mapping) else None
        # Exact int for the requested seed too: a saved 42.0 or True never equals the run seed 42.
        if not isinstance(requested, Mapping) or requested.get("preset") != spec.preset \
                or isinstance(requested_seed, bool) or not isinstance(requested_seed, int) \
                or requested_seed != run_seed or requested.get("overrides") != {}:
            raise S519Error("checkpoint_spec_invalid", "the requested record does not match an initial preset run")
        # Policy I-7a: the recompute mode is requested and contracted together (both absent in records written
        # before the mode existed, i.e. the M-1 runs of the fixed source 75b794d).
        saved_recompute = record["training_contract"].get("recompute")
        saved_mode = saved_recompute.get("mode") if isinstance(saved_recompute, Mapping) else saved_recompute
        if requested.get("recompute") != saved_mode:
            raise S519Error("checkpoint_spec_invalid", "requested and contracted recompute modes differ")
    return spec, run_seed


def _check_saved_tensors(state: Mapping[str, Any], reference: Mapping[str, torch.Tensor]) -> None:
    """strict=True alone would cast dtypes and accept NaN / Inf, so every saved tensor is checked first."""
    for key, expected in reference.items():
        value = state[key]
        if not torch.is_tensor(value):
            raise S519Error("checkpoint_tensor_mismatch", f"{key} is not a tensor", key=key)
        if tuple(value.shape) != tuple(expected.shape) or value.dtype != expected.dtype:
            raise S519Error("checkpoint_tensor_mismatch", f"{key}: shape/dtype differ", key=key)
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise S519Error("checkpoint_non_finite", f"{key} holds NaN or Inf", key=key)


def build_model_from_checkpoint(checkpoint: Mapping[str, Any], *, allow_experimental: bool = False) -> nn.Module:
    """Rebuild the saved preset and load the WHOLE model with strict=True (resume and inference)."""
    from .model import S519Segmentor

    record = s519_record(checkpoint)
    spec, run_seed = spec_from_record(record, allow_experimental=allow_experimental)
    model = S519Segmentor(spec, run_seed=run_seed)
    rebuilt = active_record(spec, model)
    if rebuilt["active_sha256"] != record["active_sha256"]:
        raise S519Error("checkpoint_structure_mismatch",
                        "the rebuilt structure (incl. resolved backbone) differs from the saved one")
    state = checkpoint["model"]
    reference = model.state_dict()
    expected = set(reference)
    if set(state) != expected:
        raise S519Error("checkpoint_keys_mismatch", "saved model keys differ from the rebuilt model",
                        missing=sorted(expected - set(state))[:10], unexpected=sorted(set(state) - expected)[:10])
    _check_saved_tensors(state, reference)
    model.load_state_dict(state, strict=True)
    return model


def check_resume_request(record: Mapping[str, Any], *, requested_active_sha256: str,
                         requested_training_contract: Mapping[str, Any]) -> None:
    """Structure and training contract are compared separately (Policy 7.2.1, 7.2.5)."""
    if record["active_sha256"] != requested_active_sha256:
        raise S519Error("resume_structure_mismatch", "the requested structure differs from the checkpoint")
    saved = record["training_contract"]
    for key, value in fixed_training_contract().items():
        # The fixed initial conditions stay a start check at resume too.
        if saved.get(key) != value:
            raise S519Error("resume_contract_mismatch", f"saved contract differs from the fixed value in {key!r}")
    if canonical_sha256(dict(requested_training_contract)) != record["training_contract_sha256"]:
        differing = sorted(key for key in set(saved) | set(requested_training_contract)
                           if saved.get(key) != requested_training_contract.get(key))
        raise S519Error("resume_contract_mismatch", f"training contract differs in {differing}")


def check_resume_settings(saved: Mapping[str, Any], requested: Mapping[str, Any]) -> list[str]:
    """Only the output directory and the log verbosity may change; returns the changed ones for provenance."""
    keys = set(saved) | set(requested)
    changed = sorted(key for key in keys if saved.get(key) != requested.get(key))
    refused = [key for key in changed if key not in RESUME_MUTABLE_SETTINGS]
    if refused:
        raise S519Error("resume_change_refused", f"settings that may not change at resume: {refused}")
    return changed


# AdamW param-group options compared with the contract. Any other option present in the group stops, so a
# torch version that adds an option is reviewed instead of silently accepted. `decoupled_weight_decay`
# (present in some torch versions' AdamW groups) must be True when present.
OPTIMIZER_GROUP_OPTIONS: tuple[str, ...] = ("lr", "weight_decay", "betas", "eps", "amsgrad", "maximize", "foreach",
                                            "capturable", "differentiable", "fused")
OPTIMIZER_GROUP_OPTIONAL_FIXED: dict[str, Any] = {"decoupled_weight_decay": True}


def check_optimizer(optimizer: torch.optim.Optimizer, model: nn.Module, contract: Mapping[str, Any]) -> None:
    """AdamW with one group over all model parameters in model order, every group option equal to the contract.

    Called after a new optimizer is built and again after optimizer.load_state_dict at resume (the loaded
    param_group options replace the constructed ones, so a checkpoint saved with other settings is caught)."""
    settings = contract["optimizer"]
    if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1:
        raise S519Error("resume_contract_mismatch", "the optimizer must be AdamW with one parameter group")
    group = optimizer.param_groups[0]
    present = set(group) - {"params"}
    unknown = sorted(present - set(OPTIMIZER_GROUP_OPTIONS) - set(OPTIMIZER_GROUP_OPTIONAL_FIXED))
    missing = sorted(set(OPTIMIZER_GROUP_OPTIONS) - present)
    if unknown or missing:
        raise S519Error("resume_contract_mismatch", f"optimizer options unknown {unknown} / missing {missing}")
    observed = {key: (list(group[key]) if key == "betas" else group[key]) for key in OPTIMIZER_GROUP_OPTIONS}
    wanted = {key: settings[key] for key in OPTIMIZER_GROUP_OPTIONS}
    if observed != wanted:
        differing = sorted(key for key in observed if observed[key] != wanted[key])
        raise S519Error("resume_contract_mismatch", f"optimizer options differ from the contract in {differing}")
    for key, value in OPTIMIZER_GROUP_OPTIONAL_FIXED.items():
        if key in group and group[key] != value:
            raise S519Error("resume_contract_mismatch", f"optimizer option {key}={group[key]!r}, expected {value!r}")
    model_parameters = list(model.parameters())
    if len(group["params"]) != len(model_parameters) or any(
            a is not b for a, b in zip(group["params"], model_parameters)):
        raise S519Error("resume_contract_mismatch", "optimizer parameters differ from the model's parameters")
    if any(not p.requires_grad for p in model_parameters):
        raise S519Error("resume_contract_mismatch", "every parameter must be trainable (no freezing)")
