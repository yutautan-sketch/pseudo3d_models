"""S5-19-0 R-3 measurement-only harness parts (plan: stage5_s5_19_0_r3_gpu_measurement_plan.md v3).

NOT part of the Stage 5 package or of any training / inference / evaluation path, and
nothing there imports this file. It is a prototype used only to measure memory/time and
checkpoint correctness on synthetic point clouds; the eventual S5-19 implementation is
written and verified separately (report B1-B4).

Contents:
* build_backbone / check_construction  -- PointNeXt-S as in train_stage5.sh / S5-18, I-9 checks
* PointNeXtAdapter                     -- staged encoder -> FP stage -> head calls (I-1), list copies
* Tokenizer / C2TokenBlock / Fusion    -- Policy 5.1 / 5.4 initial C2 structure (I-8: Conv1d fusion)
* VideoRunner                          -- one video: windows -> tokens -> context -> fusion -> resume,
                                          checkpoint regions none / full (C0) / A / AB (I-7)
* compare_results / perturbation helpers -- the fixed criteria of plan 7.4
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:  # torch >= 2.x
    from torch.utils.checkpoint import CheckpointError
except ImportError:  # pragma: no cover - kept so the module still imports for inspection
    class CheckpointError(RuntimeError):
        pass

OOM_ERRORS: tuple[type[BaseException], ...] = tuple(
    {getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError), torch.cuda.OutOfMemoryError}
)

# ---------------------------------------------------------------------------
# fixed values (plan 4.2, 5.2, 7.4)
# ---------------------------------------------------------------------------

CLASS_WEIGHT = (0.06023312732577324, 1.9397668838500977)
TOKEN_DIM = 32
FUSION_HIDDEN = 32
NUM_HEADS = 4
FFN_DIM = 128
LN_EPS = 1e-5
GRAD_CLIP_NORM = 10.0
MIN_WINDOW_POINTS = 768  # I-4: N_w < 768 stops before any custom op

S_BACKBONE = 20261017
S_CTX = 20261018
S_GFIX = 20261019
S_SENS = 20261020
S_INPUT_BASE = 20261100
GFIX_STD = 0.02

TOL_LOSS_REL = 1e-6
TOL_LOGITS_ABS = 1e-5
TOL_GRAD_TOTAL_REL = 1e-5
TOL_GRAD_PARAM_REL = 1e-3
NEAR_ZERO_REF = 1e-12
NEAR_ZERO_OTHER = 1e-10
NEG_TOTAL_REL = 1e-3
SENS_PARAM_FACTOR = 1e-2
SENS_PARAM_RANGE = (5e-3, 2e-2)
SENS_TOTAL_REL = 1e-3            # plan v6/v7: above the cap of T
SENS_TOTAL_RANGE = (5e-4, 2e-3)
# plan v6/v7 (L-1): the G-ckpt total criterion is derived from the measured repeat difference
NOISE_REPEATS = 3
NOISE_TOTAL_MAX = 1e-4           # noise_total above this -> G-ckpt inconclusive
T_FLOOR = 1e-5                   # never stricter than the v5 fixed value
T_CAP = 2e-4                     # 1/5 of the G-neg detection criterion (1e-3)
T_FACTOR = 2.0

# Site of the source/target features per architecture (Policy 4.1 / 5.2).
SITE = {"P1": "dec_final", "P2": "sa4"}
TARGET_CHANNELS = {"P1": 32, "P2": 512}


class R3Error(Exception):
    """A failure reported by fixed code only."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().to("cpu").contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def cpu_state(module: nn.Module) -> "OrderedDict[str, torch.Tensor]":
    return OrderedDict((k, v.detach().to("cpu").clone()) for k, v in module.state_dict().items())


# ---------------------------------------------------------------------------
# backbone (plan 4.2) and construction checks (I-9)
# ---------------------------------------------------------------------------


def build_backbone() -> nn.Module:
    """PointNeXt-S with the train_stage5.sh / S5-18 settings, random init, seeded first."""
    from stage5.models import build_stage5_model

    torch.manual_seed(S_BACKBONE)
    return build_stage5_model(
        "pointnext_s",
        num_classes=2,
        feature_dim=2,
        dropout=0.0,
        width=32,
        expansion=4,
        radius=0.1,
        nsample=32,
        sa_layers=2,
        sa_use_res=True,
        norm="groupnorm",
        norm_groups=8,
    )


def check_construction(segmentor: nn.Module, context: nn.Module | None) -> None:
    """I-9: dropout 0, GN8 only, every decoder stage a single FP, float32 parameters."""
    from openpoints.models.backbone.pointnext import FeaturePropogation

    from stage5.models.norm_layers import Stage5GroupNorm

    modules = list(segmentor.modules()) + (list(context.modules()) if context is not None else [])
    for module in modules:
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            raise R3Error("construction_batchnorm_present")
        if isinstance(module, nn.Dropout) and module.p != 0:
            raise R3Error("construction_dropout_nonzero")
        if isinstance(module, nn.MultiheadAttention) and module.dropout != 0:
            raise R3Error("construction_dropout_nonzero")
    group_norms = [m for m in segmentor.modules() if isinstance(m, nn.GroupNorm)]
    if not group_norms or any(not isinstance(m, Stage5GroupNorm) or m.num_groups != 8 for m in group_norms):
        raise R3Error("construction_not_gn8")
    decoder = segmentor.pointnext.decoder
    for stage in decoder.decoder:
        if len(stage) != 1 or not isinstance(stage[0], FeaturePropogation):
            raise R3Error("construction_decoder_stage_not_single_fp")
    for module in (segmentor, context):
        if module is None:
            continue
        if any(p.dtype != torch.float32 for p in module.parameters()):
            raise R3Error("construction_not_float32")


# ---------------------------------------------------------------------------
# adapter (I-1): staged calls on the existing modules, always on copied lists
# ---------------------------------------------------------------------------


class PointNeXtAdapter:
    """Not an nn.Module: holds a reference to the backbone without registering it twice."""

    def __init__(self, segmentor: nn.Module) -> None:
        self.segmentor = segmentor
        self.base = segmentor.pointnext
        self.n_stages = len(self.base.decoder.decoder)

    @staticmethod
    def check_window(n_points: int) -> None:
        if n_points < MIN_WINDOW_POINTS:
            raise R3Error("window_below_768_points")

    def encode(self, pos: torch.Tensor, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        p, f = self.base.encoder.forward_seg_feat({"pos": pos, "x": x})
        return list(p), list(f)

    def decode_from(self, p: list[torch.Tensor], f: list[torch.Tensor], start: int = -1) -> torch.Tensor:
        """FP stages start, start-1, ..., -n on a COPY of f; same arithmetic as PointNextDecoder.forward."""
        f = list(f)
        stages = self.base.decoder.decoder
        for i in range(start, -self.n_stages - 1, -1):
            f[i - 1] = stages[i][0]([p[i - 1], f[i - 1]], [p[i], f[i]])
        out = f[-self.n_stages - 1]
        if out.shape[-1] <= 1:
            raise R3Error("decoder_output_degenerate")
        return out

    def head_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.base.head(h).transpose(1, 2).contiguous()

    def run_full_official(self, pos: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """C0: the existing path (BaseSeg.forward with the official decoder.forward)."""
        return self.base({"pos": pos, "x": x}).transpose(1, 2).contiguous()

    def run_full_staged(self, pos: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        p, f = self.encode(pos, x)
        return self.head_logits(self.decode_from(p, f, -1))

    # --- position 1: site = decoder final -------------------------------------------------
    def p1_region_a(self, pos: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        p, f = self.encode(pos, x)
        return self.decode_from(p, f, -1)

    def p1_region_b(self, fused: torch.Tensor) -> torch.Tensor:
        return self.head_logits(fused)

    # --- position 2: site = SA4 --------------------------------------------------------------
    def p2_region_a(self, pos: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p, f = self.encode(pos, x)
        # p[0] and p[1] are the input positions themselves; only computed tensors are returned.
        return (p[2], p[3], p[4], p[5], f[1], f[2], f[3], f[4], f[5])

    def p2_region_b(self, fused: torch.Tensor, pos: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
                    p4: torch.Tensor, p5: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor,
                    f3: torch.Tensor, f4: torch.Tensor) -> torch.Tensor:
        p = [pos, pos, p2, p3, p4, p5]
        f = [None, f1, f2, f3, f4, fused]  # f[0] (raw input) is never read by the decoder
        return self.head_logits(self.decode_from(p, f, -1))


# ---------------------------------------------------------------------------
# context modules (Policy 5.1 / 5.4, 3.6)
# ---------------------------------------------------------------------------


class Tokenizer(nn.Module):
    """mean+max over existing points -> Linear(2Ds -> 32) -> LN(32): one token per window."""

    def __init__(self, source_channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(2 * source_channels, TOKEN_DIM, bias=True)
        self.norm = nn.LayerNorm(TOKEN_DIM, eps=LN_EPS)

    def forward(self, feat: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        # feat [1, Ds, Ns], exists [1, Ns] bool built from the shape (I-3), never from labels.
        mask = exists.unsqueeze(1).to(feat.dtype)
        count = mask.sum(dim=-1).clamp_min(1.0)
        mean = (feat * mask).sum(dim=-1) / count
        maxv = feat.masked_fill(~exists.unsqueeze(1), float("-inf")).amax(dim=-1)
        return self.norm(self.proj(torch.cat([mean, maxv], dim=-1))).squeeze(0)


class C2TokenBlock(nn.Module):
    """U = LN1(T + MHA(T,T,T)); C = LN2(U + FFN(U)); post-norm, 4 heads x 8, dropout 0."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(TOKEN_DIM, NUM_HEADS, dropout=0.0, bias=True, batch_first=True)
        self.norm1 = nn.LayerNorm(TOKEN_DIM, eps=LN_EPS)
        self.ffn = nn.Sequential(nn.Linear(TOKEN_DIM, FFN_DIM), nn.GELU(), nn.Linear(FFN_DIM, TOKEN_DIM))
        self.norm2 = nn.LayerNorm(TOKEN_DIM, eps=LN_EPS)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t = tokens.unsqueeze(0)  # [1, M, 32]; one video only, no padding tokens
        a, _ = self.attn(t, t, t, need_weights=False)
        u = self.norm1(t + a)
        return self.norm2(u + self.ffn(u)).squeeze(0)


class Fusion(nn.Module):
    """F~ = F + W2 GELU(W1 [F; c] + b1) + b2, point-wise as Conv1d(k=1) (I-8); out-of-place residual."""

    def __init__(self, target_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(target_channels + TOKEN_DIM, FUSION_HIDDEN, kernel_size=1, bias=True)
        self.conv2 = nn.Conv1d(FUSION_HIDDEN, target_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, feat: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        c = context.view(1, TOKEN_DIM, 1).expand(1, TOKEN_DIM, feat.shape[-1])
        return feat + self.conv2(F.gelu(self.conv1(torch.cat([feat, c], dim=1))))


class ContextModules(nn.Module):
    def __init__(self, arch: str) -> None:
        super().__init__()
        channels = TARGET_CHANNELS[arch]
        self.tokenizer = Tokenizer(channels)
        self.block = C2TokenBlock()
        self.fusion = Fusion(channels)


def build_context(arch: str) -> ContextModules | None:
    """New modules from their own seed, without consuming the global RNG state (plan 5.2)."""
    if arch == "C0":
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(S_CTX)
        return ContextModules(arch)


def set_nonzero_fusion_output(context: ContextModules) -> None:
    """G fixture only (plan 5.2 / 7.3): fusion last layer ~ N(0, 0.02^2) from S_GFIX."""
    generator = torch.Generator(device="cpu").manual_seed(S_GFIX)
    with torch.no_grad():
        for param in (context.fusion.conv2.weight, context.fusion.conv2.bias):
            param.copy_(torch.randn(param.shape, generator=generator) * GFIX_STD)


# ---------------------------------------------------------------------------
# synthetic inputs (plan 5.1 / 5.3)
# ---------------------------------------------------------------------------

CASES: dict[str, dict[str, Any]] = {
    "K0": {"videos": [("K0", 0, [189970])]},
    "G": {"videos": [("G", 1, [20000] * 3)]},
    "MED": {"videos": [("MED", 2, [162632] * 3)]},
    "P90": {"videos": [("P90", 3, [145781] * 4 + [145780] * 5)]},
    "L": {"videos": [("L-a", 4, [181628] + [163161] * 7 + [163160] * 7),
                     ("L-b", 5, [181628] + [163161] * 7 + [163160] * 7)]},
}


@dataclass
class WindowCPU:
    points: torch.Tensor    # [1, N, 3] float32
    features: torch.Tensor  # [1, N, 2] float32
    labels: torch.Tensor    # [N] int64


def make_video(input_number: int, sizes: list[int]) -> list[WindowCPU]:
    rng = np.random.default_rng(S_INPUT_BASE + input_number)
    centers = np.linspace(-0.8, 0.8, len(sizes)) if len(sizes) > 1 else np.zeros(1)
    windows = []
    for n, c in zip(sizes, centers):
        xy = rng.uniform(-0.5, 0.5, size=(n, 2))
        z = rng.uniform(c - 0.1, c + 0.1, size=(n, 1))
        points = np.concatenate([xy, z], axis=1).astype(np.float32)
        features = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
        labels = (rng.random(n) < 0.03).astype(np.int64)
        windows.append(WindowCPU(torch.from_numpy(points)[None], torch.from_numpy(features)[None],
                                 torch.from_numpy(labels)))
    return windows


# ---------------------------------------------------------------------------
# one video (I-6: one backward of S_v per video)
# ---------------------------------------------------------------------------


@dataclass
class VideoOutput:
    s_v: float
    z_v: float
    logits: list[torch.Tensor] = field(default_factory=list)  # CPU copies, only when requested
    timings: dict[str, float] = field(default_factory=dict)


def _maybe_ckpt(enabled: bool, fn: Callable[..., Any], *args: Any) -> Any:
    if enabled:
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


class VideoRunner:
    """Processes one video's windows on the GPU, sequentially with b_w = 1."""

    def __init__(self, segmentor: nn.Module, context: ContextModules | None, arch: str, ckpt: str,
                 device: torch.device, negative_control: bool = False) -> None:
        if arch == "C0" and ckpt not in ("none", "full"):
            raise R3Error("bad_condition")
        # "B" (region B only) exists solely for G-neg and its in-process control (report 22 G3):
        # with region A not checkpointed, region B is the only checkpoint frame in the graph.
        allowed = ("none", "A", "AB", "B") if arch == "P2" else ("none", "A", "AB")
        if arch in ("P1", "P2") and ckpt not in allowed:
            raise R3Error("bad_condition")
        if negative_control and not (arch == "P2" and ckpt == "B"):
            raise R3Error("bad_condition")
        self.adapter = PointNeXtAdapter(segmentor)
        self.context = context
        self.arch = arch
        self.ckpt = ckpt
        self.device = device
        self.negative_control = negative_control
        self.neg_calls = 0  # G-neg only: forward calls + recompute calls of region B
        self.class_weight = torch.tensor(CLASS_WEIGHT, dtype=torch.float32, device=device)

    # -- helpers ---------------------------------------------------------------------------
    def _to_device(self, window: WindowCPU) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = window.points.to(self.device).contiguous()
        x = window.features.to(self.device).transpose(1, 2).contiguous()
        labels = window.labels.to(self.device)
        return pos, x, labels

    def _loss_terms(self, logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = logits.reshape(-1, logits.shape[-1])
        s_w = F.cross_entropy(flat, labels, weight=self.class_weight, reduction="sum")
        z_w = self.class_weight[labels].sum()
        return s_w, z_w

    def _neg_region_b(self, p_list: list[torch.Tensor], f_list: list[torch.Tensor]) -> Callable[..., torch.Tensor]:
        """G-neg ONLY: closure over UNCOPIED lists; the official decoder.forward rewrites them."""
        base = self.adapter.base

        def fn(fused: torch.Tensor) -> torch.Tensor:
            self.neg_calls += 1
            f_list[-1] = fused
            h = base.decoder(p_list, f_list)
            return base.head(h).transpose(1, 2).contiguous()

        return fn

    # -- one video -------------------------------------------------------------------------
    def run_video(self, windows: list[WindowCPU], *, sync: Callable[[], None], keep_logits: bool = False,
                  backward: bool = True, phase: dict[str, str] | None = None) -> VideoOutput:
        """Forward all windows, form S_v, then one backward. Nothing GPU-side survives the call
        except parameter gradients (inputs, tokens, targets and graphs are locals)."""
        phase = phase if phase is not None else {}
        timings: dict[str, float] = {}

        sync()
        start = time.perf_counter()
        # Inputs move to the GPU one window at a time inside the forward phase, so a video's
        # inputs are never all transferred up front and nothing outlives this call.
        phase["stage"] = "forward"
        logits_all: list[torch.Tensor] = []
        s_terms: list[torch.Tensor] = []
        z_terms: list[torch.Tensor] = []

        if self.arch == "C0":
            for window in windows:
                pos, x, labels = self._to_device(window)
                self.adapter.check_window(pos.shape[1])
                if self.ckpt == "full":
                    logits = checkpoint(self.adapter.run_full_official, pos, x, use_reentrant=False)
                else:
                    logits = self.adapter.run_full_official(pos, x)
                s_w, z_w = self._loss_terms(logits, labels)
                s_terms.append(s_w)
                z_terms.append(z_w)
                if keep_logits:
                    logits_all.append(logits.detach().to("cpu"))
                del pos, x, labels, logits
        else:
            ckpt_a = self.ckpt in ("A", "AB")
            ckpt_b = self.ckpt in ("AB", "B")
            states: list[tuple[Any, ...]] = []
            tokens: list[torch.Tensor] = []
            for window in windows:
                pos, x, labels = self._to_device(window)
                self.adapter.check_window(pos.shape[1])
                if self.arch == "P1":
                    target = _maybe_ckpt(ckpt_a, self.adapter.p1_region_a, pos, x)
                    rest: tuple[Any, ...] = ()
                else:
                    outs = _maybe_ckpt(ckpt_a, self.adapter.p2_region_a, pos, x)
                    target, rest = outs[8], (pos,) + tuple(outs[:8])
                if target.shape[-1] < 1:
                    raise R3Error("internal_stage_empty")
                exists = torch.ones((1, target.shape[-1]), dtype=torch.bool, device=self.device)
                tokens.append(self.context.tokenizer(target, exists))
                states.append((target, rest, labels))
                del pos, x
            context = self.context.block(torch.stack(tokens, dim=0))  # M = len(windows) >= 1
            for index, (target, rest, labels) in enumerate(states):
                fused = self.context.fusion(target, context[index])
                if self.arch == "P1":
                    logits = _maybe_ckpt(ckpt_b, self.adapter.p1_region_b, fused)
                elif self.negative_control:
                    pos, p2, p3, p4, p5, f1, f2, f3, f4 = rest
                    p_list = [pos, pos, p2, p3, p4, p5]
                    f_list = [None, f1, f2, f3, f4, fused]
                    logits = checkpoint(self._neg_region_b(p_list, f_list), fused, use_reentrant=False)
                else:
                    logits = _maybe_ckpt(ckpt_b, self.adapter.p2_region_b, fused, *rest)
                s_w, z_w = self._loss_terms(logits, labels)
                s_terms.append(s_w)
                z_terms.append(z_w)
                if keep_logits:
                    logits_all.append(logits.detach().to("cpu"))
                del fused, logits
            del states, tokens, context

        s_v = torch.stack(s_terms).sum()
        z_v = torch.stack(z_terms).sum()
        if not bool(torch.isfinite(s_v)):
            raise R3Error("non_finite")
        sync()
        timings["forward_s"] = time.perf_counter() - start
        s_value, z_value = float(s_v.detach()), float(z_v.detach())
        if backward:
            phase["stage"] = "backward"
            start = time.perf_counter()
            if z_value > 0:
                s_v.backward()
            sync()
            timings["backward_s"] = time.perf_counter() - start
        del s_v, z_v, s_terms, z_terms
        return VideoOutput(s_value, z_value, logits_all, timings)


def all_parameters(segmentor: nn.Module, context: nn.Module | None) -> list[tuple[str, nn.Parameter]]:
    named = [("segmentor." + n, p) for n, p in segmentor.named_parameters()]
    if context is not None:
        named += [("context." + n, p) for n, p in context.named_parameters()]
    return named


def finish_group(named_params: list[tuple[str, nn.Parameter]], optimizer: torch.optim.Optimizer, z_group: float) -> None:
    """I-6 / Policy 3.4: divide once by Z_G, one clip at global norm 10, then one step."""
    params = [p for _, p in named_params]
    if z_group <= 0:
        raise R3Error("z_group_zero")
    for p in params:
        if p.grad is not None:
            p.grad.div_(z_group)
    total = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP_NORM)
    if not math.isfinite(float(total)):
        raise R3Error("non_finite")
    optimizer.step()


# ---------------------------------------------------------------------------
# comparison (plan 7.4) -- computed on CPU in float64
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    loss: float
    logits: list[torch.Tensor]
    grads: "OrderedDict[str, torch.Tensor | None]"


def collect_grads(named_params: list[tuple[str, nn.Parameter]]) -> "OrderedDict[str, torch.Tensor | None]":
    return OrderedDict((n, None if p.grad is None else p.grad.detach().to("cpu", torch.float32).clone())
                       for n, p in named_params)


def record_non_finite(record: "RunRecord") -> list[str]:
    """Where a record carries a non-finite loss / logit / gradient (report 22 G2). Checked BEFORE any
    comparison, so a non-finite input is an error, never a mismatch, noise result or detection."""
    found = []
    if not math.isfinite(record.loss):
        found.append("loss")
    if any(not bool(torch.isfinite(t).all()) for t in record.logits):
        found.append("logits")
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in record.grads.values()):
        found.append("grads")
    return found


def _norm64(t: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(t.to(torch.float64)))


def ckpt_total_threshold(noise_total: float) -> float:
    """T = min(T_CAP, max(T_FLOOR, T_FACTOR * noise_total)) (plan v6/v7 7.4)."""
    if not math.isfinite(noise_total) or noise_total < 0:
        raise R3Error("noise_total_invalid")
    return min(T_CAP, max(T_FLOOR, T_FACTOR * noise_total))


def noise_within_limit(noise_total: float) -> bool:
    return math.isfinite(noise_total) and 0 <= noise_total <= NOISE_TOTAL_MAX


def compare_records(ref: RunRecord, other: RunRecord, total_tol: float = TOL_GRAD_TOTAL_REL) -> dict[str, Any]:
    """Fixed procedure: keys/shapes -> None vs 0 -> finiteness -> zero reference -> numeric criteria.
    `total_tol` is the total-gradient criterion actually used; it is returned with the result."""
    out: dict[str, Any] = {"result": "match", "reasons": [], "grad_total_threshold_used": total_tol}

    def fail(reason: str) -> None:
        out["result"] = "mismatch"
        out["reasons"].append(reason)

    # loss
    if not (math.isfinite(ref.loss) and math.isfinite(other.loss)):
        fail("loss_non_finite")
        loss_rel = None
    elif ref.loss == 0:
        loss_rel = 0.0 if other.loss == 0 else math.inf
    else:
        loss_rel = abs(other.loss - ref.loss) / abs(ref.loss)
    out["loss_rel"] = loss_rel
    if loss_rel is not None and loss_rel > TOL_LOSS_REL:
        fail("loss")

    # logits
    if len(ref.logits) != len(other.logits) or any(a.shape != b.shape for a, b in zip(ref.logits, other.logits)):
        fail("logits_shape")
        out["logits_max_abs"] = None
    else:
        diffs = [float((a.to(torch.float64) - b.to(torch.float64)).abs().max()) if a.numel() else 0.0
                 for a, b in zip(ref.logits, other.logits)]
        finite = all(bool(torch.isfinite(t).all()) for t in ref.logits + other.logits)
        out["logits_max_abs"] = max(diffs) if diffs else 0.0
        if not finite:
            fail("logits_non_finite")
        elif out["logits_max_abs"] > TOL_LOGITS_ABS:
            fail("logits")

    # gradients: 1. keys and shapes
    if list(ref.grads) != list(other.grads):
        fail("grad_keys")
        return out
    for name in ref.grads:
        a, b = ref.grads[name], other.grads[name]
        if a is not None and b is not None and a.shape != b.shape:
            fail("grad_shape")
            return out
    # 2. None vs zero
    none_mismatch = [n for n in ref.grads if (ref.grads[n] is None) != (other.grads[n] is None)]
    if none_mismatch:
        fail("none_zero_mismatch")
        out["none_zero_mismatch"] = none_mismatch[:10]
    # 3. finiteness
    for grads in (ref.grads, other.grads):
        if any(g is not None and not bool(torch.isfinite(g).all()) for g in grads.values()):
            fail("grad_non_finite")
            return out
    # 4./5. total and per-parameter
    pairs = [(n, ref.grads[n], other.grads[n]) for n in ref.grads
             if ref.grads[n] is not None and other.grads[n] is not None]
    ref_sq = sum(_norm64(a) ** 2 for _, a, _ in pairs)
    diff_sq = sum(_norm64(a.to(torch.float64) - b.to(torch.float64)) ** 2 for _, a, b in pairs)
    other_sq = sum(_norm64(b) ** 2 for _, _, b in pairs)
    if ref_sq == 0:
        out["grad_total_rel"] = 0.0 if other_sq == 0 else math.inf
        if other_sq != 0:
            fail("grad_total_zero_reference")
    else:
        out["grad_total_rel"] = math.sqrt(diff_sq) / math.sqrt(ref_sq)
        if out["grad_total_rel"] > total_tol:
            fail("grad_total")
    worst_name, worst_rel, near_zero_fail = None, 0.0, []
    for name, a, b in pairs:
        ref_n = _norm64(a)
        if ref_n < NEAR_ZERO_REF:
            if _norm64(b) >= NEAR_ZERO_OTHER:
                near_zero_fail.append(name)
            continue
        rel = _norm64(a.to(torch.float64) - b.to(torch.float64)) / ref_n
        if rel > worst_rel:
            worst_name, worst_rel = name, rel
    out["grad_param_rel_max"] = worst_rel
    out["grad_param_rel_max_name"] = worst_name
    if worst_rel > TOL_GRAD_PARAM_REL:
        fail("grad_param")
    if near_zero_fail:
        fail("grad_param_near_zero")
        out["near_zero_fail"] = near_zero_fail[:10]
    return out


def perturb_param(ref: RunRecord) -> tuple[RunRecord | None, dict[str, Any]]:
    """G-sens (a): first parameter (fixed order) with ||g_ref|| >= 1e-12, scaled by (1 + 1e-2)."""
    for name, grad in ref.grads.items():
        if grad is not None and _norm64(grad) >= NEAR_ZERO_REF:
            grads = OrderedDict((k, None if v is None else v.clone()) for k, v in ref.grads.items())
            grads[name] = (grad.to(torch.float64) * (1.0 + SENS_PARAM_FACTOR)).to(torch.float32)
            actual = _norm64(grads[name].to(torch.float64) - grad.to(torch.float64)) / _norm64(grad)
            info = {"param": name, "actual_param_rel": actual,
                    "in_range": SENS_PARAM_RANGE[0] <= actual <= SENS_PARAM_RANGE[1]}
            return RunRecord(ref.loss, ref.logits, grads), info
    return None, {"param": None, "in_range": False}


def perturb_total(ref: RunRecord) -> tuple[RunRecord | None, dict[str, Any]]:
    """G-sens (b): S_SENS gaussian noise normalized to total relative L2 = SENS_TOTAL_REL (1e-3)."""
    names = [n for n, g in ref.grads.items() if g is not None]
    ref_norm = math.sqrt(sum(_norm64(ref.grads[n]) ** 2 for n in names))
    if ref_norm == 0:
        return None, {"in_range": False, "reason": "zero_reference"}
    generator = torch.Generator(device="cpu").manual_seed(S_SENS)
    noise = OrderedDict((n, torch.randn(ref.grads[n].shape, generator=generator, dtype=torch.float64)) for n in names)
    noise_norm = math.sqrt(sum(_norm64(t) ** 2 for t in noise.values()))
    scale = SENS_TOTAL_REL * ref_norm / noise_norm
    grads = OrderedDict((k, None if v is None else v.clone()) for k, v in ref.grads.items())
    for n in names:
        grads[n] = (ref.grads[n].to(torch.float64) + noise[n] * scale).to(torch.float32)
    diff = math.sqrt(sum(_norm64(grads[n].to(torch.float64) - ref.grads[n].to(torch.float64)) ** 2 for n in names))
    actual = diff / ref_norm
    return RunRecord(ref.loss, ref.logits, grads), {
        "actual_total_rel": actual, "in_range": SENS_TOTAL_RANGE[0] <= actual <= SENS_TOTAL_RANGE[1]}
