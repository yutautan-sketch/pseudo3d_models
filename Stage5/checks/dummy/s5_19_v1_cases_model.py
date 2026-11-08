"""S5-19 S19-4e-2: V1 cases for Config / key / initialisation, the adapter and the video-level forward
(matrix 3.1, 3.2, 3.3 V-GRAD-5, 3.4). CPU only; forward passes use FX-STUB (s5_19_v1_fixtures)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

import s5_19_v1_fixtures as fx
import s5_19_verify_common as vc
from s5_19_v1_support import (Registry, combine, from_comparator, g_compare, raises, result, stop_code, stops,
                              verdict)

REGISTRY = Registry()
case = REGISTRY.case
SEEDS = (42, 100, 200)
PRESETS = vc.PRESETS
CONTEXT = vc.CONTEXT

# Policy 4.1 / 5.1-5.5, written out here independently of stage5.s519.presets.
POLICY_POSITIONS = {1: ("decoder_final", "decoder_final", 32, 32), 2: ("sa4", "sa4", 512, 512),
                    3: ("fp1", "fp1", 256, 256), 4: ("sa3", "fp1", 256, 256)}
D, H, HEADS, FFN = 32, 32, 4, 128


def policy_spec(preset: str) -> dict[str, Any]:
    if preset == "C0":
        return dict(preset="C0", method="none", position=None, source=None, target=None, source_channels=None,
                    target_channels=None, token_dim=None, fusion_hidden=None, num_heads=None, head_dim=None,
                    ffn_dim=None, residual=None, layer_norm=None, ffn=None, checkpoint_mode="full",
                    experimental=False)
    k = int(preset[-1])
    source, target, ds, dt = POLICY_POSITIONS[k]
    spec = dict(preset=preset, position=k, source=source, target=target, source_channels=ds, target_channels=dt,
                token_dim=D, fusion_hidden=H, checkpoint_mode="A", experimental=False)
    if preset.startswith("C1-"):
        spec.update(method="mean", num_heads=None, head_dim=None, ffn_dim=None, residual=None, layer_norm=None,
                    ffn=None)
    else:
        spec.update(method="attention", num_heads=HEADS, head_dim=D // HEADS, ffn_dim=FFN, residual=True,
                    layer_norm=True, ffn=True)
    return spec


def policy_parameter_count(preset: str) -> int:
    """Policy 5.5, independently: tokenizer 2DsD + 3D, fusion (Dt+D)H + H + HDt + Dt, C2 block MHA 4D^2 + 4D,
    two LN 2D each, FFN DF + F + FD + D."""
    if preset == "C0":
        return 0
    spec = policy_spec(preset)
    ds, dt = spec["source_channels"], spec["target_channels"]
    total = (2 * ds * D + D + 2 * D) + ((dt + D) * H + H + H * dt + dt)
    if spec["method"] == "attention":
        total += 4 * D * D + 4 * D + 2 * D + (D * FFN + FFN + FFN * D + D) + 2 * D
    return total


def created_modules(preset: str) -> list[str]:
    if preset == "C0":
        return []
    if preset.startswith("C1-"):
        return ["context", "fusion", "tokenizer"]
    return ["block.attn", "block.ffn", "block.norm1", "block.norm2", "fusion", "tokenizer"]


# ---- V-CFG -------------------------------------------------------------------------------------------------


@case("V-CFG-1", fixture=False)
def cfg_1(_shared, preset):
    from stage5.s519.config import active_record
    from stage5.s519.presets import initial_spec

    spec = initial_spec(preset)
    record = active_record(spec, fx.build(preset))
    active, want = record["active"], policy_spec(preset)
    got = spec.to_record()
    block_order = ["attn", "residual", "norm1", "ffn", "residual", "norm2"] if want["method"] == "attention" else None
    return verdict({
        "spec_equals_policy": got == want,
        "active_spec_equals_policy": active["spec"] == want,
        "checkpoint_mode": active["checkpoint"]["mode"] == want["checkpoint_mode"]
        and active["checkpoint"]["use_reentrant"] is False,
        "created_modules": active["created_modules"] == created_modules(preset),
        "block_order": active["block_order"] == block_order,
        "init_spec_version": active["init_spec_version"] == "s519-init-v1",
    }, spec=got, differing=sorted(k for k in want if got.get(k) != want[k]),
        created_modules=active["created_modules"])


def _grouper(model):
    return next(m for m in model.pointnext.modules() if hasattr(m, "radius") and hasattr(m, "nsample"))


def _shapes(model) -> dict[str, list[int]]:
    return {k: list(v.shape) for k, v in model.state_dict().items()}


def _same_shape_backbone_change(attribute: str, value_of) -> Any:
    from stage5.s519.config import active_record

    model = fx.build("C0")
    before = active_record(model.spec, model)["active_sha256"]
    shapes = _shapes(model)
    grouper = _grouper(model)
    old = getattr(grouper, attribute)
    setattr(grouper, attribute, value_of(old))
    after = active_record(model.spec, model)["active_sha256"]
    return verdict({"hash_changes": before != after, "weight_shapes_unchanged": _shapes(model) == shapes},
                   attribute=attribute, old=old, new=getattr(grouper, attribute))


@case("V-CFG-2", fixture=False)
def cfg_2(_shared, condition):
    from stage5.evaluation.provenance import canonical_sha256
    from stage5.s519.config import active_record
    from stage5.s519.model import build_initial_model
    from stage5.s519.presets import check_run_seed, experimental_spec, initial_spec, validate_spec

    if condition == "unknown_preset":
        return stops({"C3-1": (lambda: initial_spec("C3-1"), "config_unknown_preset"),
                      "lowercase": (lambda: initial_spec("c1-1"), "config_unknown_preset")})
    if condition == "override_equal_value":
        return stops({"token_dim_32": (lambda: initial_spec("C2-1", overrides={"token_dim": 32}),
                                       "config_override_refused"),
                      "model_entry": (lambda: build_initial_model("C2-1", 42, overrides={"num_heads": 4}),
                                      "config_override_refused")})
    if condition == "override_other_value":
        return stops({"num_heads_8": (lambda: initial_spec("C2-1", overrides={"num_heads": 8}),
                                      "config_override_refused"),
                      "position": (lambda: initial_spec("C1-1", overrides={"position": 3}), "config_override_refused")})
    if condition == "seed_outside_range":
        return stops({"seed_7": (lambda: build_initial_model("C0", 7), "config_invalid_seed"),
                      "seed_43": (lambda: check_run_seed(43), "config_invalid_seed")})
    if condition == "seed_bool":
        return stops({"true": (lambda: check_run_seed(True), "config_invalid_seed"),
                      "float": (lambda: check_run_seed(42.0), "config_invalid_seed")})
    if condition == "experimental_heads_indivisible":
        return stops({"heads_5": (lambda: experimental_spec("C2-1", token_dim=32, num_heads=5, ffn_dim=128,
                                                            residual=True, layer_norm=True, ffn=True),
                                  "config_invalid")})
    if condition == "backbone_radius_same_shape":
        return _same_shape_backbone_change("radius", lambda r: float(r) * 2)
    if condition == "backbone_nsample_same_shape":
        return _same_shape_backbone_change("nsample", lambda n: int(n) // 2)
    if condition == "spec_field_type":
        spec = initial_spec("C2-1")
        return stops({"token_dim_float": (lambda: validate_spec(dataclasses.replace(spec, token_dim=32.0)),
                                          "config_invalid"),
                      "residual_int": (lambda: validate_spec(dataclasses.replace(spec, residual=1)), "config_invalid"),
                      "heads_bool": (lambda: validate_spec(dataclasses.replace(spec, num_heads=True)),
                                     "config_invalid"),
                      "not_initial": (lambda: validate_spec(dataclasses.replace(spec, ffn_dim=64)), "config_invalid")})
    if condition == "active_hash_contains_backbone":
        model = fx.build("C0")
        record = active_record(model.spec, model)
        active = record["active"]
        backbone = active["backbone"]
        wrapper = backbone["wrapper"]
        changed = json.loads(json.dumps(active))
        changed["backbone"]["wrapper"]["radius"] = 0.2
        return verdict({
            "hash_is_canonical": canonical_sha256(active) == record["active_sha256"],
            "encoder_fields": all(k in backbone["encoder"] for k in ("blocks", "strides", "channel_list", "radii",
                                                                     "nsample", "norm", "norm_args", "sa_layers")),
            "modules_listed": bool(backbone["modules"]),
            "decoder_head": "decoder" in backbone and "head" in backbone,
            "inherited_values": wrapper.get("radius") == 0.1 and wrapper.get("nsample") == 32
            and wrapper.get("dropout") == 0.0 and wrapper.get("width") == 32,
            "backbone_change_changes_hash": canonical_sha256(changed) != record["active_sha256"],
        }, wrapper=wrapper)
    raise KeyError(condition)


# ---- V-KEY -------------------------------------------------------------------------------------------------


def _s5_18_reference():
    """The S5-18 model with the inherited values written out (Policy 2.1), independent of BACKBONE_KWARGS."""
    from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor

    return PointNeXtSSegmentor(num_classes=2, feature_dim=2, width=32, expansion=4, dropout=0.0, radius=0.1,
                               nsample=32, sa_layers=2, sa_use_res=True, pointnext_norm="groupnorm",
                               pointnext_norm_groups=8)


@case("V-KEY-1", setup=lambda: {k: (list(v.shape), str(v.dtype)) for k, v in _s5_18_reference().state_dict().items()},
      fixture=False)
def key_1(reference, preset):
    model = fx.build(preset)
    state = model.state_dict()
    existing = OrderedDict((k, (list(v.shape), str(v.dtype))) for k, v in state.items() if k.startswith("pointnext."))
    new = [k for k in state if not k.startswith("pointnext.")]
    measured = sum(p.numel() for n, p in model.named_parameters() if n.startswith("s519_context."))
    buffers = [n for n, _ in model.named_buffers() if n.startswith("s519_context.")]
    keys = verdict({
        "pointnext_keys_shapes_dtypes": list(existing.items()) == list(reference.items()),
        "new_keys_only_s519_context": all(k.startswith("s519_context.") for k in new),
        "c0_has_no_new_key": preset != "C0" or not new,
        "parameter_count_policy": measured == policy_parameter_count(preset),
        "no_context_buffers": not buffers,
    }, new_keys=len(new), measured=measured, policy=policy_parameter_count(preset))
    if preset != "C2-1":
        return keys
    # Report 207.2 (R5-6): the future r/n/f switch (Policy 5.6, 7.3.1; matrix 7.2) on its own synthetic fixture.
    return combine({"keys": keys, **rnf_switch_parts(model)})


# ---- the future r/n/f switch (Policy 5.6), independent of the initial presets ------------------------------

RNF = tuple((r, n, f) for r in (True, False) for n in (True, False) for f in (True, False))


def _rnf_name(r: bool, n: bool, f: bool) -> str:
    return f"r{int(r)}n{int(n)}f{int(f)}"


def rnf_expected_keys(n: bool, f: bool) -> dict[str, list[int]]:
    """s519_context.block.* state keys and shapes, written out from Policy 5.1 / 5.6 (r has no parameter)."""
    keys = {"attn.in_proj_weight": [3 * D, D], "attn.in_proj_bias": [3 * D],
            "attn.out_proj.weight": [D, D], "attn.out_proj.bias": [D]}
    if n:
        keys.update({"norm1.weight": [D], "norm1.bias": [D]})
    if f:
        keys.update({"ffn.fc1.weight": [FFN, D], "ffn.fc1.bias": [FFN], "ffn.fc2.weight": [D, FFN],
                     "ffn.fc2.bias": [D]})
        if n:
            keys.update({"norm2.weight": [D], "norm2.bias": [D]})
    return keys


def rnf_expected_order(r: bool, n: bool, f: bool) -> list[str]:
    """Policy 5.6: U = N1_n(MHA(T,T,T) + rT); f = 1: C = N2_n(FFN(U) + rU), f = 0: C = U."""
    order = ["attn"] + (["residual"] if r else []) + (["norm1"] if n else [])
    if f:
        order += ["ffn"] + (["residual"] if r else []) + (["norm2"] if n else [])
    return order


def _reference_layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * weight + bias


def rnf_reference(block, tokens: torch.Tensor, r: bool, n: bool, f: bool) -> torch.Tensor:
    """The block written out from Policy 5.1 / 5.6 in float64 with the block's own parameters: packed QKV, 4 heads of
    width 8, scores Q K^T / sqrt(8), softmax over the keys, O projection, exact GELU, post-norm LN (eps 1e-5)."""
    s = {k: v.detach().double() for k, v in block.state_dict().items()}
    t = tokens.double()
    w, b = s["attn.in_proj_weight"], s["attn.in_proj_bias"]
    q, k, v = (t @ w[i * D:(i + 1) * D].T + b[i * D:(i + 1) * D] for i in range(3))
    width = D // HEADS
    heads = []
    for h in range(HEADS):
        sl = slice(h * width, (h + 1) * width)
        scores = (q[:, sl] @ k[:, sl].T) / math.sqrt(width)
        heads.append(torch.softmax(scores, dim=-1) @ v[:, sl])
    mha = torch.cat(heads, dim=-1) @ s["attn.out_proj.weight"].T + s["attn.out_proj.bias"]
    u = mha + t if r else mha
    if n:
        u = _reference_layer_norm(u, s["norm1.weight"], s["norm1.bias"])
    if not f:
        return u
    hidden = u @ s["ffn.fc1.weight"].T + s["ffn.fc1.bias"]
    hidden = 0.5 * hidden * (1.0 + torch.erf(hidden / math.sqrt(2.0)))
    c = hidden @ s["ffn.fc2.weight"].T + s["ffn.fc2.bias"]
    c = c + u if r else c
    if n:
        c = _reference_layer_norm(c, s["norm2.weight"], s["norm2.bias"])
    return c


def rnf_switch_parts(initial_model) -> dict[str, Any]:
    """One sub-result per combination (a failure of one is never folded into a pass of the whole), plus the
    controls: all on equals the initial C2-1 block, r changes the output, the initial entry refuses the switch."""
    from stage5.s519.config import active_record
    from stage5.s519.model import S519Segmentor
    from stage5.s519.presets import experimental_spec, initial_spec

    generator = torch.Generator().manual_seed(20261108)
    tokens = torch.randn(3, D, generator=generator)   # M = 3 non-empty windows of one video
    outputs: dict[tuple[bool, bool, bool], torch.Tensor] = {}
    hashes: dict[tuple[bool, bool, bool], str] = {}
    parts: dict[str, Any] = {}
    for r, n, f in RNF:
        spec = experimental_spec("C2-1", token_dim=D, num_heads=HEADS, ffn_dim=FFN, residual=r, layer_norm=n, ffn=f)
        model = S519Segmentor(spec, run_seed=42)
        block = model.s519_context.block
        state = {k[len("s519_context.block."):]: list(v.shape) for k, v in model.state_dict().items()
                 if k.startswith("s519_context.block.")}
        named = {k[len("s519_context.block."):] for k, _ in model.named_parameters()
                 if k.startswith("s519_context.block.")}
        expected = rnf_expected_keys(n, f)
        created = {name for name, _ in block.named_children()}
        record = active_record(model.spec, model)
        active = record["active"]
        with torch.no_grad():
            out = block(tokens)
        outputs[(r, n, f)], hashes[(r, n, f)] = out.detach(), record["active_sha256"]
        reference = rnf_reference(block, tokens, r, n, f)
        block_parameters = sum(p.numel() for k, p in model.named_parameters() if k.startswith("s519_context.block."))
        expected_parameters = (4 * D * D + 4 * D + (2 * D if n else 0)
                               + ((D * FFN + FFN + FFN * D + D) + (2 * D if n else 0) if f else 0))
        comparison = vc.compare_forward([reference.float()], [out])
        parts[_rnf_name(r, n, f)] = combine({
            "structure": verdict({
                "modules_created": created == {"attn"} | ({"norm1"} if n else set())
                | ({"ffn"} if f else set()) | ({"norm2"} if f and n else set()),
                "state_keys_and_shapes": state == expected,
                "effective_parameters_are_saved": named == set(expected),
                "parameter_count": block_parameters == expected_parameters,
                "tokenizer_ln_kept": {"s519_context.tokenizer.norm.weight", "s519_context.tokenizer.norm.bias"}
                <= set(model.state_dict()),
                "fusion_kept": "s519_context.fusion.conv2.weight" in model.state_dict(),
                "requested_flags_kept": (spec.residual, spec.layer_norm, spec.ffn) == (r, n, f)
                and (active["spec"]["residual"], active["spec"]["layer_norm"], active["spec"]["ffn"]) == (r, n, f),
                "block_order": active["block_order"] == rnf_expected_order(r, n, f),
                "created_modules_recorded": [m for m in active["created_modules"] if m.startswith("block.")]
                == sorted(f"block.{m}" for m in created),
                "marked_experimental": active["spec"]["experimental"] is True,
                "still_attention": model.method == "attention" and created >= {"attn"},
            }, parameters=block_parameters, expected_parameters=expected_parameters),
            "forward_F_against_policy_formula": from_comparator("forward", comparison)})
    initial_block = initial_model.s519_context.block
    with torch.no_grad():
        initial_out = initial_block(tokens)
    all_on = (True, True, True)
    all_off = (False, False, False)
    identity = vc.compare_forward([tokens], [outputs[all_off]])["status"]
    mean = vc.compare_forward([tokens.mean(dim=0, keepdim=True).expand_as(tokens)], [outputs[all_off]])["status"]
    parts["controls"] = verdict({
        "all_on_equals_initial_c2_1": torch.equal(initial_out, outputs[all_on]),
        "r_changes_the_output": all(vc.compare_forward([outputs[(True, n, f)]], [outputs[(False, n, f)]])["status"]
                                    == "fail" for n in (True, False) for f in (True, False)),
        "all_off_is_not_identity_or_mean": identity == "fail" and mean == "fail",
        "eight_distinct_structure_hashes": len(set(hashes.values())) == 8
        and active_record(initial_model.spec, initial_model)["active_sha256"] not in hashes.values(),
        "initial_entry_refuses_the_switch": stop_code(initial_spec, "C2-1", overrides={"residual": False})
        == "config_override_refused"})
    return parts


def _key2_setup():
    root = fx.work_dir("key2")
    path, sha = fx.write_init_artifact(root / "good.pt")
    return {"root": root, "good": path, "sha": sha}


def _artifact_variant(shared, name, *, transform=None, extra=None, drop_model=False):
    from stage5.utils.split_identity import file_sha256

    payload = torch.load(shared["good"], map_location="cpu", weights_only=True)
    state = dict(payload["model"])
    if transform is not None:
        state = transform(state)
    payload = {"state": state} if drop_model else {"model": state}
    payload.update(extra or {})
    path = shared["root"] / f"{name}.pt"
    torch.save(payload, path)
    return path, file_sha256(path)


def _first_matrix(state):
    return next(k for k, v in state.items() if v.is_floating_point() and v.ndim >= 2)


@case("V-KEY-2", setup=_key2_setup)
def key_2(shared, condition):
    model = fx.build("C1-1")
    before = fx.state_items(model)

    def refused(path, sha, code):
        observed = stop_code(fx.load_artifact, model, path, sha)
        return verdict({"stops_with_code": observed == code,
                        "model_unchanged_no_partial_load": fx.states_equal(before, fx.state_items(model))},
                       observed=observed, expected=code)

    if condition == "synthetic_ok":
        info = fx.load_artifact(model, shared["good"], shared["sha"])
        artifact = torch.load(shared["good"], map_location="cpu", weights_only=True)["model"]
        loaded = fx.state_items(model, "pointnext.")
        context_before = {k: v for k, v in before.items() if k.startswith("s519_context.")}
        return verdict({"pointnext_equals_artifact": fx.states_equal(loaded, {k: artifact[k] for k in loaded}),
                        "key_sets_equal": set(loaded) == set(artifact),
                        "context_untouched": fx.states_equal(context_before, fx.state_items(model, "s519_context.")),
                        "hash_recorded": info["artifact_sha256"] == shared["sha"]}, num_keys=info["num_keys"])
    if condition == "missing_file":
        return refused(shared["root"] / "absent.pt", shared["sha"], "init_artifact_missing")
    if condition == "hash_mismatch":
        return refused(shared["good"], "0" * 64, "init_artifact_hash_mismatch")
    if condition == "missing_key":
        path, sha = _artifact_variant(shared, "missing_key", transform=lambda s: dict(list(s.items())[1:]))
        return refused(path, sha, "init_artifact_keys_mismatch")
    if condition == "extra_s519_key":
        path, sha = _artifact_variant(shared, "extra", transform=lambda s: {
            **s, "s519_context.tokenizer.proj.weight": torch.zeros(32, 64)})
        return refused(path, sha, "init_artifact_keys_mismatch")
    if condition == "shape_mismatch":
        path, sha = _artifact_variant(shared, "shape", transform=lambda s: {
            **s, _first_matrix(s): s[_first_matrix(s)].reshape(-1)})
        return refused(path, sha, "init_artifact_tensor_mismatch")
    if condition == "dtype_mismatch":
        path, sha = _artifact_variant(shared, "dtype", transform=lambda s: {
            **s, _first_matrix(s): s[_first_matrix(s)].double()})
        return refused(path, sha, "init_artifact_tensor_mismatch")
    if condition == "non_finite":
        def nan(s):
            key = _first_matrix(s)
            value = s[key].clone()
            value.view(-1)[0] = float("nan")
            return {**s, key: value}
        path, sha = _artifact_variant(shared, "nan", transform=nan)
        return refused(path, sha, "init_artifact_non_finite")
    if condition == "metadata_not_a_key":
        path, sha = _artifact_variant(shared, "meta", extra={"epoch": 3, "optimizer": {"state": {}}, "note": "x"})
        info = fx.load_artifact(model, path, sha)
        return verdict({"metadata_listed_not_loaded": info["metadata_keys"] == ["epoch", "note", "optimizer"],
                        "only_model_keys": info["num_keys"] == len(fx.state_items(model, "pointnext."))},
                       metadata_keys=info["metadata_keys"])
    if condition == "no_random_fallback":
        path, sha = _artifact_variant(shared, "format", drop_model=True)
        return combine({"missing": refused(shared["root"] / "absent.pt", shared["sha"], "init_artifact_missing"),
                        "format": refused(path, sha, "init_artifact_format_invalid")})
    raise KeyError(condition)


# ---- V-INIT ------------------------------------------------------------------------------------------------

FIXED_SUFFIXES = ("fusion.conv2.weight", "fusion.conv2.bias", "block.attn.in_proj_bias", "block.attn.out_proj.bias",
                  "tokenizer.norm.weight", "tokenizer.norm.bias", "block.norm1.weight", "block.norm1.bias",
                  "block.norm2.weight", "block.norm2.bias")
RANDOM_SUFFIXES = ("tokenizer.proj.weight", "tokenizer.proj.bias", "fusion.conv1.weight", "fusion.conv1.bias",
                   "block.attn.in_proj_weight", "block.attn.out_proj.weight", "block.ffn.fc1.weight",
                   "block.ffn.fc1.bias", "block.ffn.fc2.weight", "block.ffn.fc2.bias")


def _subset_hash(model, suffixes) -> str | None:
    from stage5.s519.init import state_sha256

    prefix = "s519_context."
    state = {k[len(prefix):]: v for k, v in model.state_dict().items()
             if k.startswith(prefix) and k[len(prefix):] in suffixes}
    return state_sha256(state) if state else None


def _fixed_values_exact(model) -> bool:
    for key, value in model.state_dict().items():
        name = key[len("s519_context."):] if key.startswith("s519_context.") else None
        if name is None or name not in FIXED_SUFFIXES:
            continue
        want = torch.ones_like(value) if name.endswith("norm.weight") or name.endswith(("norm1.weight", "norm2.weight")) \
            else torch.zeros_like(value)
        if not torch.equal(value, want):
            return False
    return True


def _init_1a_setup():
    from stage5.s519.init import initial_state_hashes

    hashes = {}
    for seed in SEEDS:
        for preset in CONTEXT:
            hashes[(seed, preset)] = initial_state_hashes(fx.build(preset, seed))
    return hashes


@case("V-INIT-1a", setup=_init_1a_setup, fixture=False)
def init_1a(hashes, condition):
    seed = int(condition[len("seed"):])
    h = {p: hashes[(seed, p)] for p in CONTEXT}
    checks = {}
    for k in range(1, 5):
        for module in ("tokenizer", "fusion"):
            key = f"s519_context.{module}"
            checks[f"C1-{k}_C2-{k}_{module}"] = h[f"C1-{k}"][key] == h[f"C2-{k}"][key]
    for family in ("C1", "C2"):
        for module in ("tokenizer", "fusion"):
            key = f"s519_context.{module}"
            checks[f"{family}_pos3_pos4_{module}"] = h[f"{family}-3"][key] == h[f"{family}-4"][key]
    blocks = {h[f"C2-{k}"]["s519_context.block"] for k in range(1, 5)}
    checks["c2_block_four_positions"] = len(blocks) == 1
    # Not vacuous: a different Ds gives a different tokenizer.
    checks["control_pos1_pos2_differ"] = h["C1-1"]["s519_context.tokenizer"] != h["C1-2"]["s519_context.tokenizer"]
    return verdict(checks)


def _init_1b_setup():
    from stage5.s519.init import state_sha256

    root = fx.work_dir("init1b")
    path, sha = fx.write_init_artifact(root / "artifact.pt")
    artifact = torch.load(path, map_location="cpu", weights_only=True)["model"]
    reference = state_sha256(artifact, prefix="pointnext.")
    rows = {}
    for seed in SEEDS:
        for preset in PRESETS:
            model = fx.build(preset, seed)
            fx.load_artifact(model, path, sha)
            rows[(seed, preset)] = {"pointnext": state_sha256(model.state_dict(), prefix="pointnext."),
                                    "fixed": _subset_hash(model, FIXED_SUFFIXES),
                                    "fixed_exact": _fixed_values_exact(model)}
    return {"reference": reference, "rows": rows}


@case("V-INIT-1b", setup=_init_1b_setup)
def init_1b(shared, condition):
    seed = int(condition[len("seed"):])
    rows = shared["rows"]
    return verdict({
        "pointnext_equals_artifact": all(rows[(seed, p)]["pointnext"] == shared["reference"] for p in PRESETS),
        "fixed_values_exact": all(rows[(seed, p)]["fixed_exact"] for p in PRESETS),
        "fixed_subset_equals_seed42": all(rows[(seed, p)]["fixed"] == rows[(42, p)]["fixed"] for p in PRESETS),
    })


def _init_1c_setup():
    return {(seed, preset): _subset_hash(fx.build(preset, seed), RANDOM_SUFFIXES)
            for seed in SEEDS for preset in CONTEXT}


@case("V-INIT-1c", setup=_init_1c_setup, fixture=False)
def init_1c(hashes, _condition):
    checks = {f"{preset}_three_seeds_differ": len({hashes[(s, preset)] for s in SEEDS}) == 3 for preset in CONTEXT}
    return verdict(checks)


def _context_hashes(model) -> dict[str, Any]:
    from stage5.s519.init import initial_state_hashes

    return {k: v for k, v in initial_state_hashes(model).items() if k.startswith("s519_context.")}


def _rng_states():
    return (torch.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())


def _same_rng(a, b) -> bool:
    return torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


@case("V-INIT-2", fixture=False)
def init_2(_shared, condition):
    if condition == "reverse_build_order":
        first = {"C1-1": _context_hashes(fx.build("C1-1")), "C2-4": _context_hashes(fx.build("C2-4"))}
        second = {"C2-4": _context_hashes(fx.build("C2-4")), "C1-1": _context_hashes(fx.build("C1-1"))}
        return verdict({"C1-1": first["C1-1"] == second["C1-1"], "C2-4": first["C2-4"] == second["C2-4"]})
    if condition == "after_other_presets":
        alone = _context_hashes(fx.build("C1-3"))
        for preset in PRESETS:
            fx.build(preset)
        return verdict({"C1-3_unchanged": _context_hashes(fx.build("C1-3")) == alone})
    if condition == "global_rng_untouched":
        from stage5.s519.context import S519Context
        from stage5.s519.presets import initial_spec

        def seeded_build(preset):
            torch.manual_seed(5)
            np.random.seed(5)
            random.seed(5)
            fx.build(preset)
            return _rng_states()

        c0, c24 = seeded_build("C0"), seeded_build("C2-4")
        before = _rng_states()
        S519Context(initial_spec("C2-3"), run_seed=42)
        return verdict({"context_presets_draw_like_c0": _same_rng(c0, c24),
                        "context_construction_draws_nothing": _same_rng(before, _rng_states())})
    raise KeyError(condition)


def normative_seed(run_seed: int, role: str, dims) -> int:
    """Policy 7.2.3 written out again (not stage5.s519.rng)."""
    text = json.dumps(["s519-init-v1", run_seed, role, list(dims)], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") % (2 ** 63)


def normative_uniform(shape, bound, generator) -> torch.Tensor:
    values = torch.empty(shape, dtype=torch.float32)
    values.uniform_(-bound, bound, generator=generator)
    return values


def _generator(run_seed, role, dims):
    return torch.Generator(device="cpu").manual_seed(normative_seed(run_seed, role, dims))


@case("V-INIT-3", fixture=False)
def init_3(_shared, condition):
    channel_preset = {32: "C1-1", 256: "C1-3", 512: "C1-2"}
    if condition.startswith("tokenizer_"):
        ds = int(condition.split("_")[1])
        tokenizer = fx.build(channel_preset[ds]).s519_context.tokenizer
        g = _generator(42, "tokenizer", [ds])
        bound = 1.0 / math.sqrt(2 * ds)
        weight, bias = normative_uniform((D, 2 * ds), bound, g), normative_uniform((D,), bound, g)
        return verdict({"proj_weight": torch.equal(tokenizer.proj.weight.detach(), weight),
                        "proj_bias": torch.equal(tokenizer.proj.bias.detach(), bias),
                        "range_aux": bool(weight.abs().max() <= bound)})
    if condition.startswith("fusion_"):
        dt = int(condition.split("_")[1])
        fusion = fx.build(channel_preset[dt]).s519_context.fusion
        g = _generator(42, "fusion", [dt])
        bound = 1.0 / math.sqrt(dt + D)
        weight, bias = normative_uniform((H, dt + D), bound, g), normative_uniform((H,), bound, g)
        return verdict({"conv1_weight_out_in_view": torch.equal(fusion.conv1.weight.detach().view(H, dt + D), weight),
                        "conv1_bias": torch.equal(fusion.conv1.bias.detach(), bias)})
    if condition == "c2_block_packed_qkv":
        block = fx.build("C2-1").s519_context.block
        g = _generator(42, "c2_block", [])
        in_proj = normative_uniform((3 * D, D), math.sqrt(6.0 / (D + 3 * D)), g)
        out_proj = normative_uniform((D, D), 1.0 / math.sqrt(D), g)
        fc1_w, fc1_b = normative_uniform((FFN, D), 1.0 / math.sqrt(D), g), normative_uniform((FFN,), 1.0 / math.sqrt(D), g)
        fc2_w, fc2_b = normative_uniform((D, FFN), 1.0 / math.sqrt(FFN), g), normative_uniform((D,), 1.0 / math.sqrt(FFN), g)
        return verdict({"packed_in_proj_xavier": torch.equal(block.attn.in_proj_weight.detach(), in_proj),
                        "out_proj_weight": torch.equal(block.attn.out_proj.weight.detach(), out_proj),
                        "ffn_fc1": torch.equal(block.ffn.fc1.weight.detach(), fc1_w)
                        and torch.equal(block.ffn.fc1.bias.detach(), fc1_b),
                        "ffn_fc2": torch.equal(block.ffn.fc2.weight.detach(), fc2_w)
                        and torch.equal(block.ffn.fc2.bias.detach(), fc2_b)})
    if condition == "conv1d_out_in_view":
        weight = fx.build("C1-1").s519_context.fusion.conv1.weight.detach()
        g = _generator(42, "fusion", [32])
        drawn = normative_uniform((H, 32 + D), 1.0 / math.sqrt(32 + D), g)
        return verdict({"canonical_shape": tuple(weight.shape) == (H, 32 + D, 1),
                        "contiguous": weight.is_contiguous(),
                        "view_is_kernel_slice": torch.equal(weight.view(H, 32 + D), weight[:, :, 0]),
                        "same_memory_values": torch.equal(drawn.view(H, 32 + D, 1), weight)})
    raise KeyError(condition)


# ---- V-ADP (shapes, small windows) -------------------------------------------------------------------------

N_ADP = 1024


def _stub_setup():
    fx.install_stub_backbone()
    return {}


@case("V-ADP-2", setup=_stub_setup)
def adp_2(_shared, condition):
    from stage5.s519.adapter import REGION_A_LENGTH, SLOT_SA3

    k = int(condition[3])
    model = fx.build(f"C1-{k}")
    adapter = model.adapter
    batch = fx.window_batch(N_ADP, seed=k)
    with torch.no_grad():
        pos, x = adapter.prepare(batch)
        outputs = adapter.region_a(k, pos, x)
        source, target, rest = adapter.split_region_a(k, outputs)
        resumed = adapter.resume(k, target, pos, rest)
        staged = adapter.run_staged(batch)["logits"]
        p, f = adapter.encode(pos, x)
        sa3, fp1 = f[SLOT_SA3], adapter.fp_stage(1, p, f)
    n = N_ADP
    expected = {1: ((1, 32, n), (1, 32, n)), 2: ((1, 512, n // 256), (1, 512, n // 256)),
                3: ((1, 256, n // 64), (1, 256, n // 64)), 4: ((1, 256, n // 64), (1, 256, n // 64))}[k]
    checks = {"source_shape": tuple(source.shape) == expected[0], "target_shape": tuple(target.shape) == expected[1],
              "region_a_length": len(outputs) == REGION_A_LENGTH[k],
              "logits_shape": tuple(resumed.shape) == (1, n, 2)}
    if k == 4:
        checks["source_is_sa3_before_fp1"] = torch.equal(source, sa3)
        checks["target_is_fp1"] = torch.equal(target, fp1)
        checks["source_differs_from_target"] = not torch.equal(source, target)
    parity = vc.compare_forward([resumed], [staged])
    checks["staged_resume_parity"] = parity["status"] == "pass"
    return verdict(checks, source=list(source.shape), target=list(target.shape), parity=parity,
                   stub=fx.stub_record())


@case("V-ADP-4", setup=lambda: {"models": {}, **_stub_setup()})
def adp_4(shared, condition):
    preset, n = condition.rsplit("_N", 1)
    n = int(n)
    model = shared["models"].setdefault(preset, fx.build(preset))
    before = fx.stub_calls()
    code = stop_code(model.forward_video, [fx.window_batch(n, seed=n)], use_checkpoint=False)
    expected = {255: "window_internal_stage_empty", 767: "window_too_few_fp_neighbors"}[n]
    return verdict({"stops_with_code": code == expected, "before_backbone": fx.stub_calls() == before},
                   observed=code, expected=expected)


# ---- V-GRAD-5 ----------------------------------------------------------------------------------------------


@case("V-GRAD-5", setup=_stub_setup)
def grad_5(_shared, condition):
    from stage5.s519.loss import video_loss
    from stage5.s519.trainer import train_epoch

    batch = fx.window_batch(800, seed=1)
    if condition == "non_finite_input":
        bad = dict(batch)
        bad["features"] = batch["features"].clone()
        bad["features"][0, 0, 0] = float("nan")
        before = fx.stub_calls()
        model = fx.build("C2-1")
        return verdict({"stops": stop_code(model.forward_video, [bad], use_checkpoint=False) == "non_finite_input",
                        "before_backbone": fx.stub_calls() == before})
    if condition == "non_finite_logits":
        logits = torch.zeros(1, 800, 2)
        logits[0, 3, 1] = float("inf")
        return stops({"inf_logit": (lambda: video_loss([logits], [batch]), "non_finite_logits")})
    if condition == "non_finite_loss":
        positive = fx.window_batch(1000, seed=2, labels="positive")
        logits = torch.zeros(1, 1000, 2)
        logits[..., 0], logits[..., 1] = 1e38, -1e38
        finite = bool(torch.isfinite(logits).all())
        outcome = stops({"overflowing_sum": (lambda: video_loss([logits], [positive]), "non_finite_loss")})
        outcome["values"]["logits_finite"] = finite
        return outcome if finite else result("error", ["fixture_logits_not_finite"])
    if condition == "non_finite_gradient":
        setup = fx.training_setup("C0", [(8, "mixed"), (8, "mixed")])
        parameter = next(setup["model"].pointnext.head.parameters())
        parameter.register_hook(lambda grad: grad * float("inf"))
        code = stop_code(train_epoch, model=setup["model"], optimizer=setup["optimizer"], dataset=setup["dataset"],
                         index=setup["index"], sampler=setup["sampler"], epoch=1, device=torch.device("cpu"))
        return verdict({"stops": code == "non_finite_gradient"}, observed=code)
    if condition == "comparator_non_finite_first":
        ref = OrderedDict([("w", torch.ones(3))])
        bad = OrderedDict([("w", torch.tensor([1.0, float("nan"), 1.0]))])
        g = vc.compare_gradients(ref, bad, vc.T_MAX)
        f = vc.compare_forward([torch.zeros(1, 4, 2)], [torch.full((1, 4, 2), float("inf"))])
        return verdict({"gradient_error": g["status"] == "error", "forward_error": f["status"] == "error"},
                       gradient=g, forward=f)
    raise KeyError(condition)


# ---- V-VID -------------------------------------------------------------------------------------------------


def _named_grads(model, loss) -> "OrderedDict[str, torch.Tensor | None]":
    names, params = zip(*model.named_parameters())
    grads = torch.autograd.grad(loss, list(params), allow_unused=True)
    return OrderedDict((n, None if g is None else g.detach().clone()) for n, g in zip(names, grads))


@case("V-VID-1", setup=_stub_setup)
def vid_1(_shared, preset):
    from stage5.s519.loss import video_loss

    model = fx.build(preset)
    fx.set_nonzero_fusion(model)
    video_a = [fx.window_batch(800, seed=11), fx.window_batch(1024, seed=12)]
    variants = {"B1": [fx.window_batch(800, seed=21), fx.window_batch(900, seed=22), fx.window_batch(1000, seed=23)],
                "B2": [fx.window_batch(1200, seed=31)]}

    def visit(video_b, video=video_a, *, use_checkpoint=True):
        model.zero_grad(set_to_none=True)
        logits_b = model.forward_video(video_b, use_checkpoint=use_checkpoint)
        loss_b = video_loss(logits_b, video_b)
        logits_a = model.forward_video(video, use_checkpoint=use_checkpoint)
        loss_a = video_loss(logits_a, video)
        return [t.detach() for t in logits_a], _named_grads(model, loss_a.s_v), loss_a.z_v + loss_b.z_v

    # L-1 noise: the same state and input (A after B1), three checkpoint-free repeats; the comparison itself runs on
    # the training path (M-1 checkpointing), B1 against B2.
    repeats = [visit(variants["B1"], use_checkpoint=False)[1] for _ in range(3)]
    first, other = visit(variants["B1"]), visit(variants["B2"])
    forward = vc.compare_forward(first[0], other[0])
    gradient = g_compare(first[1], other[1], repeats, comparison_path="checkpoint (M-1), A after B1 vs A after B2")
    changed_a = [dict(video_a[0]), video_a[1]]
    changed_a[0]["features"] = video_a[0]["features"] + 0.5
    sensitivity = visit(variants["B1"], changed_a)[0]
    sensitive = vc.compare_forward(first[0], sensitivity)["status"] == "fail"
    return combine({"forward_F": from_comparator("forward", forward),
                    "gradient_G": gradient,
                    "sensitivity": verdict({"changing_A_changes_A": sensitive}),
                    "group_denominator": verdict({"group_Z_differs_with_B": first[2] != other[2]})})


class _Counter:
    def __init__(self) -> None:
        self.calls = 0
        self.shapes: list[list[int]] = []


def _counting(original, counter: _Counter):
    def wrapped(self, *args, **kwargs):
        counter.calls += 1
        if args and torch.is_tensor(args[0]):
            counter.shapes.append(list(args[0].shape))
        return original(self, *args, **kwargs)
    return wrapped


@case("V-VID-2", setup=_stub_setup)
def vid_2(_shared, condition):
    from stage5.s519.context import S519Context
    from stage5.s519.evaluation import predict_split
    from stage5.s519.loss import video_loss
    from stage5.s519.trainer import train_epoch
    from stage5.s519.video_data import VideoIndex, load_video

    if condition == "all_videos_empty":
        root = fx.work_dir("allempty")
        paths = fx.write_videos(root, [(0, "mixed"), (0, "mixed")])
        fake = SimpleNamespace(window_mode="overlap", window_size_frames=16, window_stride_frames=8,
                               include_tail_window=True, h5_paths=list(paths), samples=[])
        return verdict({"dataset_refuses": raises(fx.dataset, ValueError, paths) is None,
                        "index_stops": stop_code(VideoIndex, fake) == "video_all_empty"})
    setup = fx.training_setup(condition, [(8, "mixed"), (0, "mixed"), (24, "mixed")])
    model, index = setup["model"], setup["index"]
    empty = load_video(setup["dataset"], index.videos[1])
    counter = _Counter()
    with fx.patched(S519Context, "mix", _counting(S519Context.mix, counter)):
        logits = model.forward_video([], use_checkpoint=False)
    loss = video_loss([], [])
    result_epoch = train_epoch(model=model, optimizer=setup["optimizer"], dataset=setup["dataset"], index=index,
                               sampler=setup["sampler"], epoch=1, device=torch.device("cpu"))
    group = next(g for g in result_epoch.group_records if 1 in g.videos)
    prediction = predict_split(model, setup["dataset"], index, torch.device("cpu"))
    return verdict({
        "empty_in_index": index.videos[1].num_windows == 0 and index.empty_videos == 1,
        "empty_window_list": empty.num_windows == 0 and empty.h5_index == 1,
        "no_forward_no_softmax": logits == [] and counter.calls == 0,
        "zero_contribution": loss.s_v is None and loss.z_v == 0.0 and loss.supervised_points == 0,
        "visited_in_its_group": result_epoch.visits == 3 and result_epoch.empty_videos == 1 and group.empty_videos == 1,
        "prediction_records_empty": prediction.empty_h5_indices == [1] and len(prediction.videos) == 2,
    }, groups=[g.videos for g in result_epoch.group_records])


@case("V-VID-3", setup=_stub_setup)
def vid_3(_shared, preset):
    from stage5.s519.adapter import exists_mask
    from stage5.s519.context import Fusion, S519Context

    k = int(preset[-1])
    model = fx.build(preset)
    fx.set_nonzero_fusion(model)
    batch = fx.window_batch(1024, seed=9)
    mix, fusion = _Counter(), _Counter()
    with torch.no_grad():
        with fx.patched(S519Context, "mix", _counting(S519Context.mix, mix)), \
                fx.patched(Fusion, "forward", _counting(Fusion.forward, fusion)):
            logits = model.forward_video([batch], use_checkpoint=False)
        adapter, context = model.adapter, model.s519_context
        pos, x = adapter.prepare(batch)
        source, target, rest = adapter.split_region_a(k, adapter.region_a(k, pos, x))
        token = context.tokenizer(source, exists_mask(source))
        mixed = context.mix(torch.stack([token], dim=0))
        reference = adapter.resume(k, context.fusion(target, mixed[0]), pos, rest)
        bypass = adapter.resume(k, target, pos, rest)
    parity = vc.compare_forward(logits, [reference])
    checks = {"mix_called_once_with_M1": mix.calls == 1 and mix.shapes == [[1, D]],
              "fusion_called_once": fusion.calls == 1,
              "manual_path_parity": parity["status"] == "pass",
              "fusion_not_bypassed": vc.compare_forward([bypass], logits)["status"] == "fail"}
    if preset.startswith("C1-"):
        checks["mean_of_one_is_token"] = torch.equal(mixed[0], token)
    return verdict(checks, parity=parity)


@case("V-VID-4", setup=_stub_setup)
def vid_4(_shared, preset):
    model = fx.build(preset)
    fx.set_nonzero_fusion(model)
    video = [fx.window_batch(800, seed=41), fx.window_batch(1000, seed=42)]
    changed = []
    for window in video:
        other = dict(window)
        other["labels"] = torch.full_like(window["labels"], -1)
        other["valid_mask"] = torch.zeros_like(window["valid_mask"])
        changed.append(other)
    with torch.no_grad():
        a = model.forward_video(video, use_checkpoint=False)
        b = model.forward_video(changed, use_checkpoint=False)
    difference = max(float((x - y).abs().max()) for x, y in zip(a, b))
    return verdict({"logits_identical": difference == 0.0}, max_abs_difference=difference)


class _MetaShift:
    """Dataset proxy whose samples claim another window id (video_window_metadata_mismatch)."""

    def __init__(self, base) -> None:
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)

    def __getitem__(self, index):
        sample = dict(self._base[index])
        sample["meta"] = dict(sample["meta"], window_id=int(sample["meta"]["window_id"]) + 100)
        return sample


@case("V-VID-5", setup=_stub_setup)
def vid_5(_shared, condition):
    import h5py

    from stage5.s519.trainer import train_epoch
    from stage5.s519.video_data import VideoIndex, load_video
    from stage5.utils.frame_windows import generate_frame_order_windows, point_indices_for_window

    if condition == "index_inconsistent":
        window = SimpleNamespace(window_id=0)
        base = dict(window_mode="overlap", window_size_frames=16, window_stride_frames=8, include_tail_window=True)
        outside = SimpleNamespace(**base, h5_paths=["a"], samples=[{"h5_index": 5, "window": window}])
        repeated = SimpleNamespace(**base, h5_paths=["a"], samples=[{"h5_index": 0, "window": window},
                                                                     {"h5_index": 0, "window": window}])
        root = fx.work_dir("vid5")
        data = fx.dataset(fx.write_videos(root, [(8, "mixed")]))
        index = VideoIndex(data)
        return stops({"h5_index_outside": (lambda: VideoIndex(outside), "video_index_inconsistent"),
                      "window_id_repeated": (lambda: VideoIndex(repeated), "video_index_inconsistent"),
                      "metadata_mismatch": (lambda: load_video(_MetaShift(data), index.videos[0]),
                                            "video_window_metadata_mismatch")})
    setup = fx.training_setup("C0", [(24, "mixed"), (0, "mixed"), (8, "mixed")])
    data, index = setup["dataset"], setup["index"]
    if condition == "empty_video_visited":
        epoch = train_epoch(model=setup["model"], optimizer=setup["optimizer"], dataset=data, index=index,
                            sampler=setup["sampler"], epoch=1, device=torch.device("cpu"))
        return verdict({"index_keeps_empty_video": len(index) == 3 and index.videos[1].num_windows == 0,
                        "order_covers_every_video": sorted(setup["sampler"].order(1)) == [0, 1, 2],
                        "visited": epoch.visits == 3 and epoch.empty_videos == 1})
    # dataset_expansion: the S5-19 video view against the Dataset's own window expansion
    checks = {}
    for entry in index.videos:
        with h5py.File(setup["paths"][entry.h5_index], "r") as handle:
            frame_order = handle["point_cloud/frame_order"][:]
        windows = [w for w in generate_frame_order_windows(frame_order, window_size_frames=16, window_stride_frames=8,
                                                           include_tail_window=True)
                   if point_indices_for_window(frame_order, w).size]
        video = load_video(data, entry)
        name = f"video{entry.h5_index}"
        checks[f"{name}_window_ids"] = list(entry.window_ids) == [w.window_id for w in windows]
        checks[f"{name}_dataset_samples"] = list(entry.sample_indices) == [
            i for i, s in enumerate(data.samples) if int(s["h5_index"]) == entry.h5_index]
        checks[f"{name}_ordinals"] = [w.ordinal for w in video.windows] == list(range(len(windows)))
        checks[f"{name}_point_indices"] = all(
            np.array_equal(w.batch["point_indices"][0].numpy(), point_indices_for_window(frame_order, ref))
            and w.num_points == point_indices_for_window(frame_order, ref).size
            and (w.start_frame, w.end_frame) == (ref.start_frame, ref.end_frame)
            for w, ref in zip(video.windows, windows))
    return verdict(checks, windows=[v.num_windows for v in index.videos])


CASES = REGISTRY.cases
