from __future__ import annotations

import math

import torch
from torch import nn

from .errors import S519Error
from .rng import derive_seed, make_generator

# ----------------------------------------------------------------------------
# S5-19 Policy 3.6 / 5.4 / 7.2.3: explicit initialisation of the new modules
# with dedicated CPU generators (spec "s519-init-v1"). Nothing here touches the
# global RNG. S19-2 covers the tokenizer and the fusion (C1 and, later, C2
# share them); the C2 block ("c2_block") and the initial-state hashes follow
# in S19-3.
#
#   tokenizer: generator derive_seed(seed, "tokenizer", [Ds]);
#              proj.weight [32, 2Ds] then proj.bias [32], both U(+-1/sqrt(2Ds));
#              norm.weight = 1, norm.bias = 0 (no random draw).
#   fusion:    generator derive_seed(seed, "fusion", [Dt]);
#              conv1.weight [32, Dt+32, 1] then conv1.bias [32], both
#              U(+-1/sqrt(Dt+32)) (fan_in = input channels x kernel 1);
#              conv2.weight / conv2.bias = 0 (zero-init, no random draw).
# Values are drawn on CPU in float32 in the canonical [out, in, 1] layout; the
# [out, in] view of the same memory holds the same values (I-8).
# ----------------------------------------------------------------------------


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
