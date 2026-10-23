from __future__ import annotations

import math

import torch
from torch import nn

from .errors import S519Error
from .rng import derive_seed, make_generator

# ----------------------------------------------------------------------------
# S5-19 Policy 3.6 / 5.4 / 7.2.3: explicit initialisation of the new modules
# with dedicated CPU generators (spec "s519-init-v1"). Nothing here touches the
# global RNG. The tokenizer and the fusion are shared by C1 and C2; the C2
# block has its own role.
#
#   tokenizer: generator derive_seed(seed, "tokenizer", [Ds]);
#              proj.weight [32, 2Ds] then proj.bias [32], both U(+-1/sqrt(2Ds));
#              norm.weight = 1, norm.bias = 0 (no random draw).
#   fusion:    generator derive_seed(seed, "fusion", [Dt]);
#              conv1.weight [32, Dt+32, 1] then conv1.bias [32], both
#              U(+-1/sqrt(Dt+32)) (fan_in = input channels x kernel 1);
#              conv2.weight / conv2.bias = 0 (zero-init, no random draw).
#   c2_block:  generator derive_seed(seed, "c2_block", []);
#              attn.in_proj_weight [3d, d] Xavier uniform (fan_in d, fan_out 3d),
#              then attn.out_proj.weight [d, d] U(+-1/sqrt(d)),
#              then ffn.fc1.weight, ffn.fc1.bias U(+-1/sqrt(d)),
#              then ffn.fc2.weight, ffn.fc2.bias U(+-1/sqrt(F));
#              attn.in_proj_bias = attn.out_proj.bias = 0, LN 1 / 0 (no draw).
#              A module switched off (future r/n/f) is skipped in the order.
# Values are drawn on CPU in float32 in the canonical [out, in, 1] layout; the
# [out, in] view of the same memory holds the same values (I-8).
#
# Initial-state hash "s519-state-hash-v1": SHA-256 over the keys in sorted
# order, each contributing key, dtype, shape and the CPU-contiguous little-
# endian bytes of its value. Module hashes use keys RELATIVE to the module, so
# the same tokenizer in C1-k and C2-k gives the same hash.
# ----------------------------------------------------------------------------

STATE_HASH_METHOD = "s519-state-hash-v1"


def _uniform_(tensor: torch.Tensor, bound: float, generator: torch.Generator) -> None:
    values = torch.empty(tensor.shape, dtype=torch.float32, device="cpu")
    values.uniform_(-bound, bound, generator=generator)
    with torch.no_grad():
        tensor.copy_(values)


def init_tokenizer_(tokenizer: nn.Module, *, run_seed: int, source_channels: int) -> None:
    generator = make_generator(derive_seed(run_seed, "tokenizer", [source_channels]))
    fan_in = 2 * source_channels
    if tuple(tokenizer.proj.weight.shape) != (tokenizer.proj.out_features, fan_in):
        raise S519Error("construction_invalid", "tokenizer.proj does not take 2*Ds inputs")
    bound = 1.0 / math.sqrt(fan_in)
    _uniform_(tokenizer.proj.weight, bound, generator)   # draw order: weight, then bias
    _uniform_(tokenizer.proj.bias, bound, generator)
    with torch.no_grad():
        tokenizer.norm.weight.fill_(1.0)
        tokenizer.norm.bias.zero_()


def init_fusion_(fusion: nn.Module, *, run_seed: int, target_channels: int) -> None:
    generator = make_generator(derive_seed(run_seed, "fusion", [target_channels]))
    weight = fusion.conv1.weight
    if weight.ndim != 3 or weight.shape[-1] != 1:
        raise S519Error("construction_invalid", "fusion.conv1 must be a kernel-1 Conv1d")
    fan_in = weight.shape[1] * weight.shape[2]
    bound = 1.0 / math.sqrt(fan_in)
    _uniform_(fusion.conv1.weight, bound, generator)    # draw order: weight, then bias
    _uniform_(fusion.conv1.bias, bound, generator)
    with torch.no_grad():
        fusion.conv2.weight.zero_()
        fusion.conv2.bias.zero_()


def init_c2_block_(block: nn.Module, *, run_seed: int) -> None:
    generator = make_generator(derive_seed(run_seed, "c2_block", []))
    attn = block.attn
    d = attn.embed_dim
    in_proj = attn.in_proj_weight
    if in_proj is None or tuple(in_proj.shape) != (3 * d, d):
        raise S519Error("construction_invalid", "C2 attention must use the packed [3d, d] in_proj_weight")
    fan_in, fan_out = in_proj.shape[1], in_proj.shape[0]
    _uniform_(in_proj, math.sqrt(6.0 / (fan_in + fan_out)), generator)          # Xavier uniform, gain 1
    _uniform_(attn.out_proj.weight, 1.0 / math.sqrt(attn.out_proj.weight.shape[1]), generator)
    if hasattr(block, "ffn"):
        bound1 = 1.0 / math.sqrt(block.ffn.fc1.weight.shape[1])
        _uniform_(block.ffn.fc1.weight, bound1, generator)
        _uniform_(block.ffn.fc1.bias, bound1, generator)
        bound2 = 1.0 / math.sqrt(block.ffn.fc2.weight.shape[1])
        _uniform_(block.ffn.fc2.weight, bound2, generator)
        _uniform_(block.ffn.fc2.bias, bound2, generator)
    with torch.no_grad():
        attn.in_proj_bias.zero_()
        attn.out_proj.bias.zero_()
        for name in ("norm1", "norm2"):
            if hasattr(block, name):
                getattr(block, name).weight.fill_(1.0)
                getattr(block, name).bias.zero_()


def state_sha256(state: dict[str, torch.Tensor], *, prefix: str = "") -> str:
    """s519-state-hash-v1 over the entries whose key starts with `prefix` (keys hashed relative to it)."""
    import hashlib

    digest = hashlib.sha256()
    items = sorted((key[len(prefix):], value) for key, value in state.items() if key.startswith(prefix))
    if not items:
        raise S519Error("construction_invalid", f"no state entry under {prefix!r}")
    for key, value in items:
        tensor = value.detach().to("cpu").contiguous()
        header = f"{key}\0{tensor.dtype}\0{list(tensor.shape)}\0"
        digest.update(header.encode("utf-8"))
        digest.update(tensor.numpy().tobytes() if tensor.numel() else b"")
    return digest.hexdigest()


def initial_state_hashes(model: nn.Module) -> dict[str, object]:
    """Existing part, each new module and the whole model (Policy 7.2.3), with the method and runtime."""
    state = model.state_dict()
    hashes: dict[str, object] = {
        "method": STATE_HASH_METHOD,
        "torch_version": str(torch.__version__),  # TorchVersion is not a builtin type
        "pointnext": state_sha256(state, prefix="pointnext."),
        "model": state_sha256(state),
    }
    for module in ("tokenizer", "block", "fusion"):
        prefix = f"s519_context.{module}."
        if any(key.startswith(prefix) for key in state):
            hashes[f"s519_context.{module}"] = state_sha256(state, prefix=prefix)
    return hashes
