from __future__ import annotations

import hashlib
import json
from typing import Sequence

from .errors import S519Error

# ----------------------------------------------------------------------------
# S5-19 Policy 7.2.3: module- and sampler-specific seeds.
#
#   seed = int.from_bytes(SHA-256(JSON(["s519-init-v1", run_seed, role, dims]))[:8], "big") mod 2**63
#
# JSON without whitespace, UTF-8. Independent of Python's hash() and of how much
# of the global RNG has been consumed. The same derivation feeds the sampler
# (role "sampler", dims [epoch]) and, from S19-3, the new-module initialisation.
# ----------------------------------------------------------------------------

INIT_SPEC_VERSION = "s519-init-v1"
ROLES: tuple[str, ...] = ("tokenizer", "fusion", "c2_block", "sampler")
_MOD = 2**63


def _require_int(value: object, *, code: str, what: str) -> int:
    # bool is a subclass of int; a True/False seed or dimension is a caller error.
    if isinstance(value, bool) or not isinstance(value, int):
        raise S519Error(code, f"{what} must be an int, got {type(value).__name__}")
    return value


def derive_seed(run_seed: int, role: str, dimensions: Sequence[int]) -> int:
    """The Policy 7.2.3 seed for one role; deterministic across processes and platforms."""
    _require_int(run_seed, code="rng_invalid_seed", what="run_seed")
    if role not in ROLES:
        raise S519Error("rng_invalid_role", f"role must be one of {ROLES}, got {role!r}")
    if isinstance(dimensions, (str, bytes)):
        raise S519Error("rng_invalid_dimensions", "dimensions must be a sequence of ints")
    dims = [_require_int(d, code="rng_invalid_dimensions", what="dimension") for d in dimensions]
    payload = json.dumps([INIT_SPEC_VERSION, run_seed, role, dims], separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % _MOD


def make_generator(seed: int):
    """A fresh CPU torch.Generator seeded with ``seed`` (never the global RNG)."""
    import torch

    _require_int(seed, code="rng_invalid_seed", what="seed")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator
