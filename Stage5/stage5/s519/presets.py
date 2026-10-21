from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 Policy 4.1 / 5.1-5.6 / 7.2.1: the nine initial presets and the
# context specification derived from them.
#
# The initial entry (`initial_spec`) takes ONLY a preset name and a run seed;
# any individual setting -- even one equal to the preset value -- is refused.
# Width / heads / FFN width / r-n-f remain configurable for future independent
# experiments through `experimental_spec`, which the initial CLI never calls.
# ----------------------------------------------------------------------------

RUN_SEEDS: tuple[int, ...] = (42, 100, 200)
PRESETS: tuple[str, ...] = ("C0", "C1-1", "C1-2", "C1-3", "C1-4", "C2-1", "C2-2", "C2-3", "C2-4")
# Policy 7.5.2 arm order (also the fixed condition-number order used by the tie-break of Policy 6.6).
ARM_ORDER: tuple[str, ...] = ("C0", "C1-1", "C2-1", "C1-2", "C2-2", "C1-3", "C2-3", "C1-4", "C2-4")

# position -> (source, target, Ds, Dt)  (Policy 4.1 / 5.2)
POSITIONS: dict[int, tuple[str, str, int, int]] = {
    1: ("decoder_final", "decoder_final", 32, 32),
    2: ("sa4", "sa4", 512, 512),
    3: ("fp1", "fp1", 256, 256),
    4: ("sa3", "fp1", 256, 256),
}
TOKEN_DIM = 32
NUM_HEADS = 4
FFN_DIM = 128
FUSION_HIDDEN = 32
CHECKPOINT_REGIONS = {
    "full": "C0: every window, input -> logits as one non-reentrant checkpoint region",
    "A": "C1/C2: every window, input -> token source and fusion target (region A); region B not checkpointed",
}


@dataclass(frozen=True)
class ContextSpec:
    """The structure one model is built from. `method` is none (C0), mean (C1) or attention (C2)."""

    preset: str
    method: str
    position: int | None
    source: str | None
    target: str | None
    source_channels: int | None
    target_channels: int | None
    token_dim: int | None
    fusion_hidden: int | None
    num_heads: int | None
    head_dim: int | None
    ffn_dim: int | None
    residual: bool | None
    layer_norm: bool | None
    ffn: bool | None
    checkpoint_mode: str
    experimental: bool = False

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


def _strict_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise S519Error("config_invalid", f"{what} must be a positive int, got {value!r}")
    return value


def _strict_bool(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise S519Error("config_invalid", f"{what} must be a bool, got {value!r}")
    return value


def check_run_seed(run_seed: Any) -> int:
    if isinstance(run_seed, bool) or not isinstance(run_seed, int) or run_seed not in RUN_SEEDS:
        raise S519Error("config_invalid_seed", f"run seed must be one of {RUN_SEEDS}, got {run_seed!r}")
    return run_seed


def _method_position(preset: Any) -> tuple[str, int | None]:
    if not isinstance(preset, str) or preset not in PRESETS:
        raise S519Error("config_unknown_preset", f"unknown preset {preset!r}; expected one of {PRESETS}")
    if preset == "C0":
        return "none", None
    return ("mean" if preset.startswith("C1-") else "attention"), int(preset[-1])


def _build(preset: str, *, token_dim: int, num_heads: int, ffn_dim: int, residual: bool, layer_norm: bool,
           ffn: bool, experimental: bool) -> ContextSpec:
    method, position = _method_position(preset)
    if method == "none":
        return ContextSpec(preset, method, None, None, None, None, None, None, None, None, None, None, None, None,
                           None, "full", experimental)
    source, target, ds, dt = POSITIONS[position]
    token_dim = _strict_int(token_dim, "token_dim")
    if method == "mean":
        return ContextSpec(preset, method, position, source, target, ds, dt, token_dim, FUSION_HIDDEN, None, None,
                           None, None, None, None, "A", experimental)
    num_heads = _strict_int(num_heads, "num_heads")
    if token_dim % num_heads != 0:
        raise S519Error("config_invalid", f"token_dim {token_dim} is not divisible by num_heads {num_heads}")
    return ContextSpec(
        preset, method, position, source, target, ds, dt, token_dim, FUSION_HIDDEN, num_heads,
        token_dim // num_heads, _strict_int(ffn_dim, "ffn_dim"), _strict_bool(residual, "residual"),
        _strict_bool(layer_norm, "layer_norm"), _strict_bool(ffn, "ffn"), "A", experimental,
    )


def initial_spec(preset: Any, *, overrides: Mapping[str, Any] | None = None) -> ContextSpec:
    """The initial-experiment entry: preset only. Any override, equal value included, stops (Policy 7.2.1)."""
    if overrides:
        raise S519Error(
            "config_override_refused",
            f"individual settings are not accepted for the initial presets: {sorted(map(str, overrides))}",
        )
    return _build(preset, token_dim=TOKEN_DIM, num_heads=NUM_HEADS, ffn_dim=FFN_DIM, residual=True,
                  layer_norm=True, ffn=True, experimental=False)


def experimental_spec(preset: Any, *, token_dim: int, num_heads: int, ffn_dim: int, residual: bool,
                      layer_norm: bool, ffn: bool) -> ContextSpec:
    """Future independent experiments only (Policy 5.6); never reachable from the initial CLI. Marked
    experimental, so its active record and hash differ from every initial preset."""
    return _build(preset, token_dim=token_dim, num_heads=num_heads, ffn_dim=ffn_dim, residual=residual,
                  layer_norm=layer_norm, ffn=ffn, experimental=True)


def theoretical_parameter_counts(spec: ContextSpec) -> dict[str, int]:
    """Policy 5.5 formulas per created module (absent modules are absent, not 0)."""
    if spec.method == "none":
        return {"total": 0}
    d, h = spec.token_dim, spec.fusion_hidden
    ds, dt = spec.source_channels, spec.target_channels
    counts = {
        "tokenizer": 2 * ds * d + 3 * d,
        "fusion": (dt + d) * h + h + h * dt + dt,
    }
    if spec.method == "attention":
        counts["block.attn"] = 4 * d * d + 4 * d
        if spec.layer_norm:
            counts["block.norm1"] = 2 * d
        if spec.ffn:
            counts["block.ffn"] = d * spec.ffn_dim + spec.ffn_dim + spec.ffn_dim * d + d
            if spec.layer_norm:
                counts["block.norm2"] = 2 * d
    counts["total"] = sum(counts.values())
    return counts

_SPEC_TYPES: dict[str, tuple[type, ...]] = {
    "preset": (str,), "method": (str,), "position": (int, type(None)), "source": (str, type(None)),
    "target": (str, type(None)), "source_channels": (int, type(None)), "target_channels": (int, type(None)),
    "token_dim": (int, type(None)), "fusion_hidden": (int, type(None)), "num_heads": (int, type(None)),
    "head_dim": (int, type(None)), "ffn_dim": (int, type(None)), "residual": (bool, type(None)),
    "layer_norm": (bool, type(None)), "ffn": (bool, type(None)), "checkpoint_mode": (str,), "experimental": (bool,),
}


def validate_spec(spec: Any) -> ContextSpec:
    """Common validator for every spec, whether built here or read back from a checkpoint (Policy 7.2.1).

    Field types are exact (bool is not an int, an int is not a bool); the spec must be exactly what _build
    produces for its preset and settings; a non-experimental spec must equal the initial preset."""
    if not isinstance(spec, ContextSpec):
        raise S519Error("config_invalid", "a ContextSpec is required")
    for name, types in _SPEC_TYPES.items():
        value = getattr(spec, name)
        if bool in types:
            ok = isinstance(value, bool) or (value is None and type(None) in types)
        else:
            ok = not isinstance(value, bool) and isinstance(value, types)
        if not ok:
            raise S519Error("config_invalid", f"spec field {name} has type {type(value).__name__}")
    if not spec.experimental:
        if spec != initial_spec(spec.preset):
            raise S519Error("config_invalid", f"{spec.preset}: spec differs from the initial preset")
        return spec
    if spec.method == "none":
        rebuilt = _build(spec.preset, token_dim=TOKEN_DIM, num_heads=NUM_HEADS, ffn_dim=FFN_DIM, residual=True,
                         layer_norm=True, ffn=True, experimental=True)
    elif spec.method == "mean":
        rebuilt = _build(spec.preset, token_dim=spec.token_dim, num_heads=NUM_HEADS, ffn_dim=FFN_DIM,
                         residual=True, layer_norm=True, ffn=True, experimental=True)
    else:
        rebuilt = _build(spec.preset, token_dim=spec.token_dim, num_heads=spec.num_heads, ffn_dim=spec.ffn_dim,
                         residual=spec.residual, layer_norm=spec.layer_norm, ffn=spec.ffn, experimental=True)
    if spec != rebuilt:
        raise S519Error("config_invalid", f"{spec.preset}: experimental spec is not consistent with its preset")
    return spec


def spec_from_mapping(record: Any) -> ContextSpec:
    """ContextSpec from a saved record: exactly the dataclass fields, then validate_spec."""
    fields = set(_SPEC_TYPES)
    if not isinstance(record, Mapping) or set(record) != fields:
        missing = sorted(fields - set(record)) if isinstance(record, Mapping) else sorted(fields)
        unknown = sorted(set(record) - fields) if isinstance(record, Mapping) else []
        raise S519Error("config_invalid", f"spec record fields differ (missing {missing}, unknown {unknown})")
    return validate_spec(ContextSpec(**{name: record[name] for name in _SPEC_TYPES}))
