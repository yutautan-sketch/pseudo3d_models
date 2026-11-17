from __future__ import annotations

import copy
from typing import Any, Mapping

from torch import nn

from stage5.evaluation.provenance import canonical_sha256

from .errors import S519Error
from .init import STATE_HASH_METHOD
from .presets import ARM_ORDER, CHECKPOINT_REGIONS, ContextSpec, check_run_seed, theoretical_parameter_counts
from .rng import INIT_SPEC_VERSION
from .video_data import (
    INCLUDE_TAIL_WINDOW,
    SAMPLER_VERSION,
    VISITS_PER_GROUP,
    VIDEOS_PER_VISIT,
    WINDOW_SIZE_FRAMES,
    WINDOW_STRIDE_FRAMES,
)

# ----------------------------------------------------------------------------
# S5-19 Policy 7.2.1 / 7.2.5: requested and active configuration, the resolved
# backbone, the training contract and their hashes (schema "s519-state-v1").
#
# Hashes use stage5.evaluation.provenance.canonical_sha256: sorted keys, no
# whitespace, UTF-8, non-finite values refused. The structure hash
# (`s519.active_sha256`) and the training-contract hash are separate and are
# checked separately at resume. `s519.active.backbone` is read from the BUILT
# modules (not from the configuration that asked for them), so a radius or
# nsample difference with identical weight shapes changes the hash.
# ----------------------------------------------------------------------------

SCHEMA_VERSION = "s519-state-v1"
INIT_ARTIFACT_NAME = "stage5_pointnext_s_s3dis_partial_init_groupnorm.pt"
INIT_ARTIFACT_SHA256 = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
CLASS_WEIGHT = (0.06023312732577324, 1.9397668838500977)

# Fixed part of the training contract (Policy 3.2-3.5, 7.2.5, 7.4). Run-specific entries are added by
# build_training_contract; nothing here is a CLI option of the initial runs. Never handed out directly:
# fixed_training_contract() returns an independent deep copy each time, so a caller that edits its
# contract cannot change the reference or another run's contract.
_FIXED_TRAINING_CONTRACT: dict[str, Any] = {
    "teacher": "v7",
    "label_policy": "bbox_noncontour_ignore",
    "features": ["intensity", "confidence"],
    "normalize_points": "video_xyz",
    "window": {"size_frames": WINDOW_SIZE_FRAMES, "stride_frames": WINDOW_STRIDE_FRAMES,
               "include_tail": INCLUDE_TAIL_WINDOW, "padding": "none", "windows_per_forward": 1},
    "loss": {"name": "weighted_cross_entropy", "class_weight": list(CLASS_WEIGHT), "ignore_index": -1,
             "label_smoothing": 0.0, "normalization": "A", "video_sum_then_group_division": True},
    "batch": {"videos_per_visit": VIDEOS_PER_VISIT, "visits_per_group": VISITS_PER_GROUP,
              "remainder": "real_size", "zero_denominator": "skip"},
    "update": {"grad_clip_global_norm": 10.0, "clip_per_group": 1, "scheduler": None, "warmup": None},
    # Every AdamW param-group option is fixed and compared (state.check_optimizer); torch's defaults written out.
    "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8,
                  "amsgrad": False, "maximize": False, "foreach": None, "capturable": False,
                  "differentiable": False, "fused": None, "param_groups": "single_all_trainable"},
    "precision": {"dtype": "float32", "amp": False},
    "augmentation": "none",
    "dropout": 0.0,
    "gradient": "full",
    "epochs": 20,
    "sampler": {"version": SAMPLER_VERSION, "replacement": False},
    "init": {"artifact_name": INIT_ARTIFACT_NAME, "artifact_sha256": INIT_ARTIFACT_SHA256,
             "spec_version": INIT_SPEC_VERSION, "weights_only": True},
    "global_rng": "run_seed_at_new_start_restored_last_at_resume",
    "num_workers": 0,
    "cache_data": False,
}


def fixed_training_contract() -> dict[str, Any]:
    """An independent deep copy of the fixed training-contract part."""
    return copy.deepcopy(_FIXED_TRAINING_CONTRACT)


def _module_entry(name: str, module: nn.Module) -> dict[str, Any] | None:
    """Resolved attributes of one leaf / structural module (JSON-serialisable)."""
    entry: dict[str, Any] = {"path": name, "class": type(module).__name__}
    if isinstance(module, nn.MultiheadAttention):
        entry.update(embed_dim=module.embed_dim, num_heads=module.num_heads, head_dim=module.head_dim,
                     dropout=module.dropout, batch_first=module.batch_first,
                     packed_qkv=bool(module._qkv_same_embed_dim), kdim=module.kdim, vdim=module.vdim,
                     in_proj_bias=module.in_proj_bias is not None, out_proj_bias=module.out_proj.bias is not None,
                     bias_kv=module.bias_k is not None, add_zero_attn=module.add_zero_attn)
        return entry
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        weight = module.weight
        entry.update(shape=list(weight.shape), bias=module.bias is not None)
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            entry.update(kernel_size=list(module.kernel_size), stride=list(module.stride),
                         padding=list(module.padding), groups=module.groups)
    elif isinstance(module, nn.GroupNorm):
        entry.update(num_groups=module.num_groups, num_channels=module.num_channels, eps=module.eps,
                     affine=module.affine)
    elif isinstance(module, nn.LayerNorm):
        entry.update(normalized_shape=list(module.normalized_shape), eps=module.eps,
                     affine=module.elementwise_affine)
    elif isinstance(module, (nn.ReLU, nn.GELU, nn.LeakyReLU)):
        entry.update(inplace=getattr(module, "inplace", None), approximate=getattr(module, "approximate", None))
    elif isinstance(module, nn.modules.dropout._DropoutNd):
        entry.update(p=module.p)
    elif hasattr(module, "radius") and hasattr(module, "nsample"):  # OpenPoints grouper
        entry.update({key: getattr(module, key) for key in (
            "radius", "nsample", "normalize_dp", "normalize_by_std", "normalize_by_allstd",
            "normalize_by_allstd2", "relative_xyz", "return_only_idx") if hasattr(module, key)})
    elif hasattr(module, "feature_type") and hasattr(module, "stride"):  # SetAbstraction
        entry.update(stride=module.stride, is_head=module.is_head, all_aggr=module.all_aggr,
                     use_res=module.use_res, feature_type=module.feature_type)
    elif hasattr(module, "gelu_approximate"):  # S5-19 FeedForward / Fusion (functional GELU)
        entry.update(gelu_approximate=module.gelu_approximate)
        for attr in ("target_channels", "token_dim"):
            if hasattr(module, attr):
                entry[attr] = getattr(module, attr)
    elif hasattr(module, "use_ffn"):  # S5-19 C2Block
        entry.update(token_dim=module.token_dim, num_heads=module.num_heads, residual=module.residual,
                     layer_norm=module.layer_norm, use_ffn=module.use_ffn)
    elif hasattr(module, "source_channels") and hasattr(module, "token_dim"):  # S5-19 Tokenizer
        entry.update(source_channels=module.source_channels, token_dim=module.token_dim)
    elif hasattr(module, "token_dim"):  # S5-19 MeanContext
        entry.update(token_dim=module.token_dim)
    elif hasattr(module, "method"):  # S5-19 S519Context
        entry.update(method=module.method)
    elif list(module.children()):
        return None  # plain containers carry no own setting
    return entry


def resolve_context(model: nn.Module) -> list[dict[str, Any]]:
    """Resolved attributes of every module under `s519_context` (empty for C0)."""
    context = getattr(model, "s519_context", None)
    if context is None:
        return []
    return [entry for name, module in context.named_modules()
            if (entry := _module_entry(name or "<root>", module)) is not None]


def _expected_context(spec: ContextSpec) -> list[dict[str, Any]]:
    """The context modules the spec and the fixed design (Policy 5.1-5.4) require, in named_modules order."""
    from .context import GELU_APPROXIMATE, LN_EPS

    if spec.method == "none":
        return []
    d, h, ds, dt = spec.token_dim, spec.fusion_hidden, spec.source_channels, spec.target_channels

    def ln(path: str) -> dict[str, Any]:
        return {"path": path, "class": "LayerNorm", "normalized_shape": [d], "eps": LN_EPS, "affine": True}

    def linear(path: str, out_f: int, in_f: int) -> dict[str, Any]:
        return {"path": path, "class": "Linear", "shape": [out_f, in_f], "bias": True}

    def conv(path: str, out_c: int, in_c: int) -> dict[str, Any]:
        return {"path": path, "class": "Conv1d", "shape": [out_c, in_c, 1], "bias": True, "kernel_size": [1],
                "stride": [1], "padding": [0], "groups": 1}

    entries: list[dict[str, Any]] = [
        {"path": "<root>", "class": "S519Context", "method": spec.method},
        {"path": "tokenizer", "class": "Tokenizer", "source_channels": ds, "token_dim": d},
        linear("tokenizer.proj", d, 2 * ds),
        ln("tokenizer.norm"),
    ]
    if spec.method == "mean":
        entries.append({"path": "context", "class": "MeanContext", "token_dim": d})
    else:
        entries += [
            {"path": "block", "class": "C2Block", "token_dim": d, "num_heads": spec.num_heads,
             "residual": spec.residual, "layer_norm": spec.layer_norm, "use_ffn": spec.ffn},
            {"path": "block.attn", "class": "MultiheadAttention", "embed_dim": d, "num_heads": spec.num_heads,
             "head_dim": spec.head_dim, "dropout": 0.0, "batch_first": True, "packed_qkv": True, "kdim": d,
             "vdim": d, "in_proj_bias": True, "out_proj_bias": True, "bias_kv": False, "add_zero_attn": False},
            linear("block.attn.out_proj", d, d) | {"class": "NonDynamicallyQuantizableLinear"},
        ]
        if spec.layer_norm:
            entries.append(ln("block.norm1"))
        if spec.ffn:
            entries += [
                {"path": "block.ffn", "class": "FeedForward", "gelu_approximate": GELU_APPROXIMATE},
                linear("block.ffn.fc1", spec.ffn_dim, d),
                linear("block.ffn.fc2", d, spec.ffn_dim),
            ]
            if spec.layer_norm:
                entries.append(ln("block.norm2"))
    entries += [
        {"path": "fusion", "class": "Fusion", "gelu_approximate": GELU_APPROXIMATE, "target_channels": dt,
         "token_dim": d},
        conv("fusion.conv1", h, dt + d),
        conv("fusion.conv2", dt, h),
    ]
    return entries


def check_context_structure(spec: ContextSpec, model: nn.Module) -> list[dict[str, Any]]:
    """The BUILT context must equal what the spec and the fixed design require, attribute by attribute.

    Catches structure changes that keep shapes and parameter counts (head count, dropout, LN eps, residual,
    GELU form, extra or missing modules)."""
    resolved = resolve_context(model)
    expected = _expected_context(spec)
    if resolved != expected:
        observed = {entry["path"]: entry for entry in resolved}
        wanted = {entry["path"]: entry for entry in expected}
        differing = sorted(path for path in set(observed) | set(wanted) if observed.get(path) != wanted.get(path))
        raise S519Error("construction_invalid", f"{spec.preset}: built context differs from the spec at {differing}")
    return resolved


def resolve_backbone(model: nn.Module) -> dict[str, Any]:
    """`s519.active.backbone`: the resolved backbone / decoder / head of the BUILT model (Policy 2.1, 7.2.1)."""
    base = model.pointnext
    encoder, decoder, head = base.encoder, base.decoder, base.head
    norm_args = dict(encoder.norm_args)
    norm = norm_args.pop("norm")
    return {
        "model": "pointnext_s",
        "classes": {"base": type(base).__name__, "encoder": type(encoder).__name__,
                    "decoder": type(decoder).__name__, "head": type(head).__name__},
        "wrapper": {key: value for key, value in model.get_config().items() if key not in ("name", "s519_preset")},
        "encoder": {
            "blocks": list(encoder.blocks), "strides": list(encoder.strides), "channel_list": list(encoder.channel_list),
            "radii": [list(r) for r in encoder.radii], "nsample": [list(n) for n in encoder.nsample],
            "sa_layers": encoder.sa_layers, "sa_use_res": encoder.sa_use_res, "use_res": encoder.use_res,
            "expansion": encoder.expansion, "sampler": encoder.sampler, "aggr_args": dict(encoder.aggr_args),
            "act_args": dict(encoder.act_args), "conv_args": dict(encoder.conv_args or {}),
            "norm": getattr(norm, "__name__", str(norm)), "norm_args": norm_args,
        },
        "decoder": {"stages": len(decoder.decoder), "out_channels": decoder.out_channels},
        "head": {"global_feat": head.global_feat},
        "modules": [entry for name, module in base.named_modules()
                    if (entry := _module_entry(name, module)) is not None],
    }


def module_parameter_counts(model: nn.Module) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if not name.startswith("s519_context."):
            continue
        parts = name.split(".")
        group = parts[1] if parts[1] != "block" else f"block.{parts[2]}"
        counts[group] = counts.get(group, 0) + parameter.numel()
    counts["total"] = sum(counts.values())
    return counts


def active_record(spec: ContextSpec, model: nn.Module) -> dict[str, Any]:
    """`s519.active`, `s519.active_sha256` and `s519.parameter_counts` of a built model."""
    context = getattr(model, "s519_context", None)
    created: list[str] = []
    if context is not None:
        for child, module in context.named_children():
            if child == "block":
                created += [f"block.{name}" for name, _ in module.named_children()]
            else:
                created.append(child)
    created.sort()
    block_order = None
    if spec.method == "attention":
        block_order = ["attn", "residual" if spec.residual else None, "norm1" if spec.layer_norm else None,
                       "ffn" if spec.ffn else None, "residual" if (spec.ffn and spec.residual) else None,
                       "norm2" if (spec.ffn and spec.layer_norm) else None]
        block_order = [step for step in block_order if step is not None]
    active = {
        "schema": SCHEMA_VERSION,
        "spec": spec.to_record(),
        "created_modules": created,
        "block_order": block_order,
        "init_spec_version": INIT_SPEC_VERSION,
        "checkpoint": {"mode": spec.checkpoint_mode, "region": CHECKPOINT_REGIONS[spec.checkpoint_mode],
                       "use_reentrant": False},
        # Read from the built modules and checked against the spec, so the hash covers the real structure.
        "context": check_context_structure(spec, model),
        "backbone": resolve_backbone(model),
    }
    measured = module_parameter_counts(model)
    theory = theoretical_parameter_counts(spec)
    if measured != theory:
        raise S519Error("construction_invalid", f"parameter counts {measured} differ from Policy 5.5 {theory}")
    return {
        "active": active,
        "active_sha256": canonical_sha256(active),
        "parameter_counts": {"measured": measured, "theory": theory, "match": True},
    }


def requested_record(*, preset: str, run_seed: int, recompute: str,
                     overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """`s519.requested`: exactly what the launch asked for (overrides kept so a refusal can be reported).
    recompute is the execution mode of the M-1 recompute (Policy I-7a): m1 or m1_geometry_memo."""
    from .geometry_memo import check_recompute_mode

    return {"schema": SCHEMA_VERSION, "preset": preset, "run_seed": run_seed,
            "recompute": check_recompute_mode(recompute), "overrides": dict(overrides or {})}


def build_training_contract(
    *,
    run_seed: int,
    split_manifest: str,
    split_manifest_sha256: str,
    train_identity_sha256: str,
    validation_identity_sha256: str,
    base_index_fingerprint: str,
    recompute: str,
) -> dict[str, Any]:
    """`s519.training_contract` (Policy 7.2.5): the fixed part plus the run-specific identities, and the
    execution mode of the M-1 recompute (Policy I-7a; part of the contract hash, so resume cannot change it)."""
    from .geometry_memo import MEMO_VERSION, check_recompute_mode

    check_run_seed(run_seed)
    check_recompute_mode(recompute)
    for name, value in (("split_manifest_sha256", split_manifest_sha256),
                        ("train_identity_sha256", train_identity_sha256),
                        ("validation_identity_sha256", validation_identity_sha256),
                        ("base_index_fingerprint", base_index_fingerprint)):
        if not isinstance(value, str) or len(value) != 64 or not set(value) <= set("0123456789abcdef"):
            raise S519Error("config_invalid", f"{name} must be a lowercase SHA-256 hex digest")
    if not isinstance(split_manifest, str) or not split_manifest:
        raise S519Error("config_invalid", "split_manifest must be the pinned manifest name")
    contract = fixed_training_contract()
    contract.update(
        schema=SCHEMA_VERSION,
        run_seed=run_seed,
        seed_derivation=INIT_SPEC_VERSION,
        split={"manifest": split_manifest, "manifest_sha256": split_manifest_sha256,
               "train_core_identity_sha256": train_identity_sha256,
               "validation_identity_sha256": validation_identity_sha256,
               "base_index_fingerprint": base_index_fingerprint},
        arm_order=list(ARM_ORDER),
        state_hash_method=STATE_HASH_METHOD,
        recompute={"mode": recompute, "memo_version": MEMO_VERSION if recompute == "m1_geometry_memo" else None},
    )
    return {"training_contract": contract, "training_contract_sha256": canonical_sha256(contract)}
