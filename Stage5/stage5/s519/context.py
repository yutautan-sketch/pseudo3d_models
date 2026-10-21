from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import skip_init

from .errors import S519Error
from .init import init_fusion_, init_tokenizer_

# ----------------------------------------------------------------------------
# S5-19 S19-2: the common tokenizer, the C1 mean context and the residual
# fusion (Policy 4, 5.4, 6.1, 7.1 I-3/I-8, 7.2.2).
#
# Saved keys under the segmentor (Policy 7.2.2):
#   s519_context.tokenizer.{proj,norm}.*   s519_context.fusion.{conv1,conv2}.*
# C1 has no `block` (its mean has no parameter); C2's block comes in S19-3.
#
# Modules are built with skip_init (no draw from the global RNG) and then
# initialised by stage5.s519.init with dedicated generators.
# ----------------------------------------------------------------------------

TOKEN_DIM = 32
FUSION_HIDDEN = 32
LN_EPS = 1e-5


class Tokenizer(nn.Module):
    """t = LN(W [mean_i S_i ; max_i S_i] + b) over the EXISTING points of one window (one token per window)."""

    def __init__(self, source_channels: int) -> None:
        super().__init__()
        self.source_channels = int(source_channels)
        self.proj = skip_init(nn.Linear, 2 * self.source_channels, TOKEN_DIM, bias=True)
        self.norm = skip_init(nn.LayerNorm, TOKEN_DIM, eps=LN_EPS, elementwise_affine=True)

    def forward(self, feature: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        """feature [1, Ds, Ns], exists [1, Ns] bool from the stage shape (never labels / valid_mask) -> [32]."""
        if feature.ndim != 3 or feature.shape[0] != 1 or feature.shape[1] != self.source_channels:
            raise S519Error("window_shape_invalid", f"tokenizer source must be [1, {self.source_channels}, Ns]")
        if exists.dtype != torch.bool or tuple(exists.shape) != (1, feature.shape[-1]):
            raise S519Error("window_shape_invalid", "existence mask must be bool [1, Ns]")
        count = exists.sum(dim=-1)
        if int(count.min()) < 1:
            raise S519Error("window_internal_stage_empty", "no existing point to pool")
        mask = exists.unsqueeze(1)
        # Mean denominator = number of existing points; padding (none in the first runs) excluded from both.
        mean = feature.masked_fill(~mask, 0.0).sum(dim=-1) / count.to(feature.dtype).unsqueeze(-1)
        maximum = feature.masked_fill(~mask, float("-inf")).amax(dim=-1)
        token = self.norm(self.proj(torch.cat([mean, maximum], dim=-1)))
        return token.squeeze(0)


class MeanContext(nn.Module):
    """C1: the same context c = (1/M) sum_j t_j for every window, the window itself included (no parameters)."""

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[0] < 1 or tokens.shape[1] != TOKEN_DIM:
            raise S519Error("window_shape_invalid", f"tokens must be [M >= 1, {TOKEN_DIM}]")
        # M = 1 runs the same arithmetic (c = t); there is no bypass.
        return tokens.mean(dim=0, keepdim=True).expand(tokens.shape[0], TOKEN_DIM)


class Fusion(nn.Module):
    """F~ = F + W2 GELU(W1 [F ; c] + b1) + b2, point-wise as kernel-1 Conv1d (I-8), out-of-place residual."""

    def __init__(self, target_channels: int) -> None:
        super().__init__()
        self.target_channels = int(target_channels)
        self.conv1 = skip_init(nn.Conv1d, self.target_channels + TOKEN_DIM, FUSION_HIDDEN, kernel_size=1, bias=True)
        self.conv2 = skip_init(nn.Conv1d, FUSION_HIDDEN, self.target_channels, kernel_size=1, bias=True)

    def forward(self, feature: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """feature [1, Dt, Nt], context [32] -> [1, Dt, Nt]."""
        if feature.ndim != 3 or feature.shape[0] != 1 or feature.shape[1] != self.target_channels:
            raise S519Error("window_shape_invalid", f"fusion target must be [1, {self.target_channels}, Nt]")
        if tuple(context.shape) != (TOKEN_DIM,):
            raise S519Error("window_shape_invalid", f"context must be [{TOKEN_DIM}]")
        expanded = context.view(1, TOKEN_DIM, 1).expand(1, TOKEN_DIM, feature.shape[-1])
        update = self.conv2(F.gelu(self.conv1(torch.cat([feature, expanded], dim=1))))
        # Out of place: the target is a saved (in-place ReLU) activation and must not be modified.
        return feature + update


class S519Context(nn.Module):
    """Registered as `s519_context` on the segmentor. C1: tokenizer + fusion (the mean has no module)."""

    def __init__(self, *, method: str, source_channels: int, target_channels: int, run_seed: int) -> None:
        super().__init__()
        if method != "mean":
            raise S519Error("preset_not_implemented", f"context method {method!r} is not implemented yet")
        self.method = method
        self.tokenizer = Tokenizer(source_channels)
        self.fusion = Fusion(target_channels)
        self.context = MeanContext()  # no parameters, so no state key
        init_tokenizer_(self.tokenizer, run_seed=run_seed, source_channels=source_channels)
        init_fusion_(self.fusion, run_seed=run_seed, target_channels=target_channels)


def c1_parameter_count(source_channels: int, target_channels: int) -> int:
    """Policy 5.5: P_tok = 2 Ds d + 3 d, P_fus = (Dt + d) h + h + h Dt + Dt with d = h = 32."""
    d, h = TOKEN_DIM, FUSION_HIDDEN
    return (2 * source_channels * d + 3 * d) + ((target_channels + d) * h + h + h * target_channels + target_channels)
