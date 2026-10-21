from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import skip_init

from .errors import S519Error
from .init import init_c2_block_, init_fusion_, init_tokenizer_
from .presets import ContextSpec

# ----------------------------------------------------------------------------
# S5-19 S19-2/S19-3: the common tokenizer, the C1 mean context, the C2 token
# block and the residual fusion (Policy 4, 5.1-5.6, 6.1, 7.1 I-3/I-8, 7.2.2).
#
# Saved keys under the segmentor (Policy 7.2.2):
#   s519_context.tokenizer.{proj,norm}.*        C1 and C2
#   s519_context.block.{attn,norm1,ffn.fc1,ffn.fc2,norm2}.*   C2 only; a module
#       switched off by r/n/f (future experiments) is not created at all
#   s519_context.fusion.{conv1,conv2}.*         C1 and C2
# C1's mean context is a registered module without parameters or buffers, so
# it adds no state key.
#
# Every module is built with skip_init (no draw from the global RNG) and then
# initialised by stage5.s519.init with dedicated generators.
# ----------------------------------------------------------------------------

LN_EPS = 1e-5
GELU_APPROXIMATE = "none"  # exact GELU in the FFN and the fusion (recorded in the active structure)


def _check_tokens(tokens: torch.Tensor, token_dim: int) -> None:
    if tokens.ndim != 2 or tokens.shape[0] < 1 or tokens.shape[1] != token_dim:
        raise S519Error("window_shape_invalid", f"tokens must be [M >= 1, {token_dim}]")


class Tokenizer(nn.Module):
    """t = LN(W [mean_i S_i ; max_i S_i] + b) over the EXISTING points of one window (one token per window)."""

    def __init__(self, source_channels: int, token_dim: int) -> None:
        super().__init__()
        self.source_channels = int(source_channels)
        self.token_dim = int(token_dim)
        self.proj = skip_init(nn.Linear, 2 * self.source_channels, self.token_dim, bias=True)
        self.norm = skip_init(nn.LayerNorm, self.token_dim, eps=LN_EPS, elementwise_affine=True)

    def forward(self, feature: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        """feature [1, Ds, Ns], exists [1, Ns] bool from the stage shape (never labels / valid_mask) -> [d]."""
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
    """C1: the same context c = (1/M) sum_j t_j for every window, the window itself included.

    A registered module without parameters or buffers (no state key)."""

    def __init__(self, token_dim: int) -> None:
        super().__init__()
        self.token_dim = int(token_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _check_tokens(tokens, self.token_dim)
        # M = 1 runs the same arithmetic (c = t); there is no bypass.
        return tokens.mean(dim=0, keepdim=True).expand(tokens.shape[0], self.token_dim)


class FeedForward(nn.Module):
    """Token-wise FFN: Linear(d -> F) -> GELU -> Linear(F -> d), biases on, dropout 0."""

    def __init__(self, token_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.fc1 = skip_init(nn.Linear, token_dim, ffn_dim, bias=True)
        self.fc2 = skip_init(nn.Linear, ffn_dim, token_dim, bias=True)
        self.gelu_approximate = GELU_APPROXIMATE

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(tokens), approximate=self.gelu_approximate))


class C2Block(nn.Module):
    """C2-F (Policy 5.1 / 5.6): one standard MHA over the video's tokens, the window itself included.

        U = N1_n(MHA(T, T, T) + r T)
        f = 1: C = N2_n(FFN(U) + r U)      f = 0: C = U
    Initial presets: r = n = f = on (post-norm, two LNs, FFN). Q/K/V/O biases on, attention dropout 0.
    No diagonal mask: every token attends to every token of the same video, itself included."""

    def __init__(self, *, token_dim: int, num_heads: int, ffn_dim: int, residual: bool, layer_norm: bool,
                 ffn: bool) -> None:
        super().__init__()
        if token_dim % num_heads != 0:
            raise S519Error("config_invalid", f"token_dim {token_dim} is not divisible by num_heads {num_heads}")
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.residual = bool(residual)
        self.layer_norm = bool(layer_norm)
        self.use_ffn = bool(ffn)
        self.attn = skip_init(nn.MultiheadAttention, token_dim, num_heads, dropout=0.0, bias=True, batch_first=True)
        if self.attn.head_dim * num_heads != token_dim:
            raise S519Error("config_invalid", "MHA head width does not equal token_dim / num_heads")
        # Modules switched off are not created (no state key, no optimizer entry).
        if self.layer_norm:
            self.norm1 = skip_init(nn.LayerNorm, token_dim, eps=LN_EPS, elementwise_affine=True)
        if self.use_ffn:
            self.ffn = FeedForward(token_dim, ffn_dim)
            if self.layer_norm:
                self.norm2 = skip_init(nn.LayerNorm, token_dim, eps=LN_EPS, elementwise_affine=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _check_tokens(tokens, self.token_dim)
        t = tokens.unsqueeze(0)  # [1, M, d]: one video, no padding token (b_w = 1, M >= 1)
        attended, _ = self.attn(t, t, t, need_weights=False)
        u = attended + t if self.residual else attended
        if self.layer_norm:
            u = self.norm1(u)
        if self.use_ffn:
            c = self.ffn(u) + u if self.residual else self.ffn(u)
            if self.layer_norm:
                c = self.norm2(c)
        else:
            c = u  # the second sub-layer is skipped entirely; U is not added twice
        return c.squeeze(0)


class Fusion(nn.Module):
    """F~ = F + W2 GELU(W1 [F ; c] + b1) + b2, point-wise as kernel-1 Conv1d (I-8), out-of-place residual."""

    def __init__(self, target_channels: int, token_dim: int, hidden: int) -> None:
        super().__init__()
        self.target_channels = int(target_channels)
        self.token_dim = int(token_dim)
        self.conv1 = skip_init(nn.Conv1d, self.target_channels + self.token_dim, hidden, kernel_size=1, bias=True)
        self.conv2 = skip_init(nn.Conv1d, hidden, self.target_channels, kernel_size=1, bias=True)
        self.gelu_approximate = GELU_APPROXIMATE

    def forward(self, feature: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """feature [1, Dt, Nt], context [d] -> [1, Dt, Nt]."""
        if feature.ndim != 3 or feature.shape[0] != 1 or feature.shape[1] != self.target_channels:
            raise S519Error("window_shape_invalid", f"fusion target must be [1, {self.target_channels}, Nt]")
        if tuple(context.shape) != (self.token_dim,):
            raise S519Error("window_shape_invalid", f"context must be [{self.token_dim}]")
        expanded = context.view(1, self.token_dim, 1).expand(1, self.token_dim, feature.shape[-1])
        update = self.conv2(F.gelu(self.conv1(torch.cat([feature, expanded], dim=1)), approximate=self.gelu_approximate))
        # Out of place: the target is a saved (in-place ReLU) activation and must not be modified.
        return feature + update


class S519Context(nn.Module):
    """Registered as `s519_context` on the segmentor: tokenizer, context (mean or C2 block) and fusion.

    C1's context is `context` (MeanContext, no state); C2's is `block` (state keys under `block.`)."""

    def __init__(self, spec: ContextSpec, *, run_seed: int) -> None:
        super().__init__()
        if spec.method not in ("mean", "attention"):
            raise S519Error("config_invalid", f"S519Context needs a context method, got {spec.method!r}")
        self.method = spec.method
        self.tokenizer = Tokenizer(spec.source_channels, spec.token_dim)
        if spec.method == "mean":
            self.context = MeanContext(spec.token_dim)
        else:
            self.block = C2Block(token_dim=spec.token_dim, num_heads=spec.num_heads, ffn_dim=spec.ffn_dim,
                                 residual=spec.residual, layer_norm=spec.layer_norm, ffn=spec.ffn)
        self.fusion = Fusion(spec.target_channels, spec.token_dim, spec.fusion_hidden)
        # Fixed generation order per role (Policy 7.2.3); each role has its own generator.
        init_tokenizer_(self.tokenizer, run_seed=run_seed, source_channels=spec.source_channels)
        if spec.method == "attention":
            init_c2_block_(self.block, run_seed=run_seed)
        init_fusion_(self.fusion, run_seed=run_seed, target_channels=spec.target_channels)

    def mix(self, tokens: torch.Tensor) -> torch.Tensor:
        """[M, d] tokens of one video -> [M, d] contexts (one per window)."""
        return self.context(tokens) if self.method == "mean" else self.block(tokens)
