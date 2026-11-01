"""S5-19 D plan (report sections 76-78): a deterministic reference backward for the OpenPoints custom ops, for the
verification process only. Never imported by training / inference / evaluation; the production code is not changed.

The three production backward kernels are scatter-adds along the last dimension with an index shared by every
channel, accumulated by float32 atomicAdd in an undetermined order:

    grouping           grad_features[b, c, idx[b, p, s]] += grad_out[b, c, p, s]
    three_interpolate  grad_features[b, c, idx[b, n, k]] += float32(grad_out[b, c, n] * weight[b, n, k])
    gather             grad_features[b, c, idx[b, m]]    += grad_out[b, c, m]

The reference (`fixed_order_scatter`) keeps, for every destination, its contributions in their ORIGINAL order (the
flattened (p, s) / (n, k) / m order), lays them out as one row per destination (padded with an exact zero), and
sums each row in float64 with a fixed-shape reduction; the result is rounded to the output dtype once. There are no
atomics and no prefix sums (so no cancellation against other destinations' running totals). The batch and the
channels are handled separately; channels are processed in chunks bounded by a memory budget. three_interpolate's
products are formed in float64 from the float32 operands (exact) unless `rounded_product=True` (float32 products as
in production) -- the two variants separate the product rounding from the addition order.

`install(mode)` swaps only Function.backward (forward stays the production CUDA code; checked on entry) inside this
process, counts the calls per op and mode, and always restores the originals. In reference mode only the ops named in
`allowed` (those whose unit checks were accepted) get the reference backward; any other op raises
UnverifiedOperation when its backward is reached (report 79.2-REF-R5), so an unverified op is never swapped silently.
The two OpenPoints GatherOperation classes (group / subsample) are counted and allowed apart. Independent checks
of the reference live in check_dummy_s5_19_v2_reference_check.py: pure float64 forwards for gradcheck, a NumPy
long-double sequential accumulation, exact Fraction sums for hand-made cases, and GPU unit checks of every op class.
"""

from __future__ import annotations

import contextlib
from fractions import Fraction
from typing import Any, Iterator

import torch

MEMORY_BUDGET_BYTES = 256 * 1024 * 1024   # per chunk of the padded float64 rows (report 77.2-D-R6)
OPS = ("grouping", "gather_group", "gather_subsample", "three_interpolate")
CALLS: dict[str, dict[str, int]] = {}
LAST_LAYOUT: dict[str, Any] = {}


class UnverifiedOperation(RuntimeError):
    """The backward of an op outside `allowed` was reached in reference mode (report 79.2-REF-R5)."""


def _count(op: str, mode: str) -> None:
    CALLS.setdefault(op, {}).setdefault(mode, 0)
    CALLS[op][mode] += 1


def fixed_order_scatter(values, index, n_dest: int, *, out_dtype: torch.dtype,
                        budget: int = MEMORY_BUDGET_BYTES) -> torch.Tensor:
    """out[b, c, d] = sum over contributions k with index[b, k] == d of values[b, c, k], in a fixed order.

    values: (B, C, K) tensor or a callable (b, c0, c1) -> (c1 - c0, K) float64 tensor (to bound memory).
    index: (B, K) integer tensor with entries in [0, n_dest). Unreferenced destinations are exactly 0."""
    batches, k_total = index.shape
    channels = values.shape[1] if torch.is_tensor(values) else values.channels
    device = index.device
    out = torch.zeros((batches, channels, n_dest), dtype=torch.float64, device=device)
    layout = {"batches": batches, "channels": channels, "contributions": int(k_total), "destinations": n_dest}
    for b in range(batches):
        idx = index[b].to(torch.int64)
        if k_total == 0:
            continue
        if int(idx.min()) < 0 or int(idx.max()) >= n_dest:
            raise ValueError("index outside the destination range")
        order = torch.argsort(idx, stable=True)          # same destination together, original order kept
        dest = idx[order]
        counts = torch.bincount(dest, minlength=n_dest)
        max_count = int(counts.max())
        starts = torch.cumsum(counts, 0) - counts        # integer offsets only (exact)
        position = torch.arange(k_total, device=device) - starts[dest]
        rows = torch.full((n_dest, max_count), k_total, dtype=torch.int64, device=device)  # k_total -> the zero slot
        rows[dest, position] = order                     # unique (destination, position): no accumulation here
        per_channel = n_dest * max_count * 8 + k_total * 8
        chunk = max(1, min(channels, budget // max(1, per_channel)))
        layout.update(max_contributions_per_destination=max_count, channel_chunk=chunk)
        for c0 in range(0, channels, chunk):
            c1 = min(channels, c0 + chunk)
            v = values[b, c0:c1].to(torch.float64) if torch.is_tensor(values) else values(b, c0, c1)
            v = torch.cat([v, torch.zeros((c1 - c0, 1), dtype=torch.float64, device=device)], dim=1)
            out[b, c0:c1] = v[:, rows].sum(dim=-1)
    LAST_LAYOUT.clear()
    LAST_LAYOUT.update(layout)
    return out.to(out_dtype)


class _Values:
    """Lazily formed float64 contributions of three_interpolate, one channel chunk at a time."""

    def __init__(self, grad_out, weight, rounded_product: bool) -> None:
        self.grad_out, self.weight, self.rounded = grad_out, weight, rounded_product
        self.channels = grad_out.shape[1]

    def __call__(self, b, c0, c1):
        g = self.grad_out[b, c0:c1]                       # (Cc, n)
        w = self.weight[b]                                # (n, 3)
        if self.rounded:
            products = (g.unsqueeze(-1) * w.unsqueeze(0)).to(torch.float64)   # float32 products, as production
        else:
            products = g.to(torch.float64).unsqueeze(-1) * w.to(torch.float64).unsqueeze(0)  # exact products
        return products.reshape(c1 - c0, -1)


def grouping_backward(grad_out, idx, n_points, *, out_dtype=None):
    b, c, p, s = grad_out.shape
    return fixed_order_scatter(grad_out.reshape(b, c, p * s), idx.reshape(b, p * s), n_points,
                               out_dtype=out_dtype or grad_out.dtype)


def gather_backward(grad_out, idx, n_points, *, out_dtype=None):
    return fixed_order_scatter(grad_out, idx, n_points, out_dtype=out_dtype or grad_out.dtype)


def three_interpolate_backward(grad_out, idx, weight, m_points, *, rounded_product=False, out_dtype=None):
    b, n, three = idx.shape
    return fixed_order_scatter(_Values(grad_out, weight, rounded_product), idx.reshape(b, n * three), m_points,
                               out_dtype=out_dtype or grad_out.dtype)


# ---- pure float64 reference forwards (gradcheck, report 77.2-D-R1) ------------------------------------------


def grouping_forward(features, idx):
    b, c, _n = features.shape
    _b, p, s = idx.shape
    gathered = features.gather(2, idx.reshape(b, 1, p * s).expand(b, c, p * s).to(torch.int64))
    return gathered.reshape(b, c, p, s)


def gather_forward(features, idx):
    b, c, _n = features.shape
    return features.gather(2, idx.reshape(b, 1, -1).expand(b, c, idx.shape[1]).to(torch.int64))


def three_interpolate_forward(features, idx, weight):
    b, c, _m = features.shape
    _b, n, three = idx.shape
    out = 0
    for k in range(three):
        picked = features.gather(2, idx[:, :, k].reshape(b, 1, n).expand(b, c, n).to(torch.int64))
        out = out + weight[:, :, k].unsqueeze(1).to(features.dtype) * picked
    return out


class RefGrouping64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, idx):
        ctx.save_for_backward(idx)
        ctx.n = features.shape[-1]
        return grouping_forward(features, idx)

    @staticmethod
    def backward(ctx, grad_out):
        (idx,) = ctx.saved_tensors
        return grouping_backward(grad_out, idx, ctx.n, out_dtype=torch.float64), None


class RefGather64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, idx):
        ctx.save_for_backward(idx)
        ctx.n = features.shape[-1]
        return gather_forward(features, idx)

    @staticmethod
    def backward(ctx, grad_out):
        (idx,) = ctx.saved_tensors
        return gather_backward(grad_out, idx, ctx.n, out_dtype=torch.float64), None


class RefThreeInterpolate64(torch.autograd.Function):
    """Gradient to the features only, as production (no gradient to idx or weight)."""

    @staticmethod
    def forward(ctx, features, idx, weight):
        ctx.save_for_backward(idx, weight)
        ctx.m = features.shape[-1]
        return three_interpolate_forward(features, idx, weight)

    @staticmethod
    def backward(ctx, grad_out):
        idx, weight = ctx.saved_tensors
        return three_interpolate_backward(grad_out, idx, weight, ctx.m, out_dtype=torch.float64), None, None


# ---- independent high-precision accumulation (CPU) and exact sums --------------------------------------------


def numpy_longdouble_scatter(values, index, n_dest):
    """Sequential accumulation in the original contribution order, NumPy long double (np.add.at), on the CPU. An
    algorithm different from the GPU reference (row layout + fixed-shape float64 sums)."""
    import numpy as np

    v = values.detach().to("cpu").to(torch.float64).numpy().astype(np.longdouble)   # (B, C, K)
    idx = index.detach().to("cpu").to(torch.int64).numpy()                           # (B, K)
    out = np.zeros((v.shape[0], v.shape[1], n_dest), dtype=np.longdouble)
    for b in range(v.shape[0]):
        for c in range(v.shape[1]):
            np.add.at(out[b, c], idx[b], v[b, c])
    return out


def exact_scatter(values, index, n_dest):
    """Exact sums with Fraction (small hand-made cases only)."""
    v = values.detach().to("cpu").to(torch.float64).tolist()
    idx = index.detach().to("cpu").tolist()
    out = [[[Fraction(0)] * n_dest for _ in range(len(v[0]))] for _ in range(len(v))]
    for b in range(len(v)):
        for c in range(len(v[b])):
            for k, d in enumerate(idx[b]):
                out[b][c][d] += Fraction(v[b][c][k])
    return out


# ---- installing the reference backward in this process -----------------------------------------------------


def openpoints_layers():
    """The OpenPoints layer modules, made importable the way the model build does it (the production helper), so a
    process that builds no model (U0) imports the same package (report 86: the first run failed on this)."""
    from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable

    _ensure_openpoints_importable()
    from openpoints.models.layers import group, subsample, upsampling

    return group, subsample, upsampling


def owners() -> dict[str, Any]:
    group, subsample, upsampling = openpoints_layers()
    return {"grouping": group.GroupingOperation, "gather_group": group.GatherOperation,
            "gather_subsample": subsample.GatherOperation, "three_interpolate": upsampling.ThreeInterpolate}


def forward_attributes() -> dict[str, Any]:
    """The forward of each op class as stored on the class (identity is compared, never replaced)."""
    return {op: owner.__dict__["forward"] for op, owner in owners().items()}


def _patched_backwards(rounded_product: bool, allowed: frozenset):
    def grouping(ctx, grad_out):
        _count("grouping", "reference")
        idx, n = ctx.for_backwards
        return grouping_backward(grad_out.contiguous(), idx, n), None

    def gather_for(op):
        def gather(ctx, grad_out):
            _count(op, "reference")
            idx, _c, n = ctx.for_backwards
            return gather_backward(grad_out.contiguous(), idx, n), None
        return gather

    def three(ctx, grad_out):
        _count("three_interpolate", "reference")
        idx, weight, m = ctx.three_interpolate_for_backward
        return three_interpolate_backward(grad_out.contiguous(), idx, weight, m, rounded_product=rounded_product), \
            None, None

    def refused(op):
        def backward(ctx, *grads):
            _count(op, "refused_unverified")
            raise UnverifiedOperation(f"{op}: backward reached in reference mode without an accepted unit check")
        return backward

    functions = {"grouping": grouping, "gather_group": gather_for("gather_group"),
                 "gather_subsample": gather_for("gather_subsample"), "three_interpolate": three}
    return {(owner, "backward"): staticmethod(functions[op] if op in allowed else refused(op))
            for op, owner in owners().items()}


def _counting_production():
    wrapped = {}
    for name, owner in owners().items():
        original = owner.__dict__["backward"]
        function = original.__func__ if isinstance(original, staticmethod) else original

        def counted(ctx, *grads, _function=function, _name=name):
            _count(_name, "production")
            return _function(ctx, *grads)
        wrapped[(owner, "backward")] = staticmethod(counted)
    return wrapped


@contextlib.contextmanager
def install(mode: str, *, allowed=None, rounded_product: bool = False) -> Iterator[None]:
    """mode "reference": the reference backward for the ops in `allowed` (required; the others refuse);
    "production": the CUDA backward, counted. The forward is never replaced (checked after patching). The original
    class attributes are always restored."""
    if mode not in ("reference", "production"):
        raise ValueError(f"mode {mode!r}")
    if mode == "reference":
        if allowed is None:
            raise ValueError("reference mode needs the set of unit-verified ops")
        allowed = frozenset(allowed)
        unknown = allowed - set(OPS)
        if unknown:
            raise ValueError(f"unknown ops {sorted(unknown)}")
    forwards = forward_attributes()
    patches = _patched_backwards(rounded_product, allowed) if mode == "reference" else _counting_production()
    saved = {(owner, name): owner.__dict__[name] for owner, name in patches}
    try:
        for (owner, name), value in patches.items():
            setattr(owner, name, value)
        now = forward_attributes()
        if any(now[op] is not forwards[op] for op in OPS):
            raise RuntimeError("a forward changed while installing the backward")
        yield
    finally:
        for (owner, name), value in saved.items():
            setattr(owner, name, value)


def calls_snapshot() -> dict[str, dict[str, int]]:
    return {op: dict(modes) for op, modes in CALLS.items()}
