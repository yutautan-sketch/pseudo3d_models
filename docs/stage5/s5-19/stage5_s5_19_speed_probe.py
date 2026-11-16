"""S5-19 training-speed probe (DRAFT, survey T7). Synthetic input only; never reads private data.

NOT for use while any other GPU job runs (the formal phase II/III/IV runs). It refuses to start when
nvidia-smi lists another compute process, unless --allow-shared is given (do not give it during formal runs).

Status: draft written by the speed-survey chat. Only `python3 -m py_compile` was run on it. It has NOT been
executed, reviewed or approved. Running it needs a separate approval (survey T7).
Moved from .tmp/s5_19_speed/s5_19_speed_probe.py into docs (report 304); the only code change is the
repository-root depth of STAGE5 (parents[2] -> parents[3]).

What it measures (all on synthetic point clouds, model built from the fixed presets with random init; the
initial artifact is NOT loaded, so values are not the formal runs' values):
  micro   : CUDA time of the geometry-only custom ops (FPS, ball query, three_nn) at the window sizes given.
  step    : one video step (forward_video + video loss + backward) per mode, time and peak memory:
              m1      the formal path (model.forward_video, use_checkpoint=True)
              none    model.forward_video(use_checkpoint=False)          (memory-guarded)
              memo    prototype: checkpoint whose RECOMPUTE replays the geometry indices recorded in the
                      first forward (FPS / ball query / three_nn); learned-feature ops are recomputed.
              memo_verify  as memo, but the recompute also re-runs the geometry ops and checks torch.equal
  profile : torch.profiler table (top ops by CUDA time) for one m1 step.
  control : same mode twice from the same state -> relative L2 gradient difference (sequential-vs-sequential
            control at one step), and m1-vs-memo / m1-vs-none differences.

Synthetic point order is spatially random, unlike real windows (frame order), so ball-query scan lengths and
similar costs may differ: use the synthetic times ONLY to compare modes with each other, not as real-data times.

Checkpoint early stop is turned OFF by default (set_checkpoint_early_stop(False)) so every recompute runs to the
end and memo_verify checks every geometry op; --checkpoint-early-stop keeps torch's default (truncated recomputes
are then counted in memo_replays_truncated and the ops after the stop are not verified).

The memo prototype lives ONLY in this file (monkey-patching instance/module attributes at run time). It does
not modify Stage5 or OpenPoints files.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

STAGE5 = Path(__file__).resolve().parents[3] / "Stage5"  # docs/stage5/s5-19/<this file> -> repository root

BYTES_PER_POINT_NO_CKPT = 12_346  # R-3: 28.4 GiB / ~2.47M points (record value; an estimate, not a bound)


# ----------------------------------------------------------------------------------------------- safety
def other_gpu_processes() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=True)
    except Exception as error:  # noqa: BLE001 - any failure means we cannot prove the GPU is free
        return [f"nvidia-smi failed: {error!r}"]
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


# ----------------------------------------------------------------------------------------- synthetic data
def synthetic_video(torch: Any, sizes: list[int], seed: int, device: Any) -> list[dict[str, Any]]:
    """Windows [1, N, 3]/[1, N, 2] + labels/valid_mask. Points: a few anisotropic clusters in [-1, 1]^3."""
    g = torch.Generator().manual_seed(seed)
    windows = []
    for n in sizes:
        centers = torch.rand(8, 3, generator=g) * 1.6 - 0.8
        scales = torch.rand(8, 3, generator=g) * 0.25 + 0.05
        which = torch.randint(0, 8, (n,), generator=g)
        pts = centers[which] + torch.randn(n, 3, generator=g) * scales[which]
        pts = pts.clamp(-1.0, 1.0)
        feats = torch.rand(n, 2, generator=g)
        labels = (torch.rand(n, generator=g) < 0.05).long()
        valid = torch.rand(n, generator=g) < 0.9
        windows.append({
            "points": pts.unsqueeze(0).contiguous().to(device),
            "features": feats.unsqueeze(0).contiguous().to(device),
            "labels": labels.unsqueeze(0).to(device),
            "valid_mask": valid.unsqueeze(0).to(device),
        })
    return windows


# ------------------------------------------------------------------------------------- geometry memo
class GeometryMemo:
    """Per-window record/replay of geometry-only op outputs (they depend on input xyz only)."""

    def __init__(self, verify: bool) -> None:
        self.items: list[tuple[str, Any]] = []
        self.mode = "off"
        self.cursor = 0
        self.verify = verify
        self.mismatches = 0
        self.replays: list[dict[str, Any]] = []  # one entry per recompute: consumed / total / completed

    @contextlib.contextmanager
    def recording(self):
        self.mode, self.items = "record", []
        try:
            yield
        finally:
            self.mode = "off"

    @contextlib.contextmanager
    def replaying(self):
        """Count check ONLY on normal exit. An exception passing through (e.g. the non-reentrant checkpoint's
        early-stop signal, or any real error) is re-raised unchanged; the consumed count is recorded either way."""
        self.mode, self.cursor = "replay", 0
        try:
            yield
        except BaseException:
            self.replays.append({"consumed": self.cursor, "total": len(self.items), "completed": False})
            self.mode = "off"
            raise
        self.replays.append({"consumed": self.cursor, "total": len(self.items), "completed": True})
        self.mode = "off"
        if self.cursor != len(self.items):
            raise RuntimeError(f"memo replay consumed {self.cursor}/{len(self.items)} items")


ACTIVE: list[GeometryMemo] = []  # stack; the innermost memo is used


def _memoized(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(fn, "_s519_memo", False):  # already wrapped (module globals survive across presets)
        return fn

    def wrapper(*args: Any) -> Any:
        memo = ACTIVE[-1] if ACTIVE else None
        if memo is None or memo.mode == "off":
            return fn(*args)
        if memo.mode == "record":
            out = fn(*args)
            memo.items.append((name, out))
            return out
        recorded_name, recorded = memo.items[memo.cursor]
        memo.cursor += 1
        if recorded_name != name:
            raise RuntimeError(f"memo order mismatch: {recorded_name} != {name}")
        if memo.verify:
            fresh = fn(*args)
            pairs = zip(fresh, recorded) if isinstance(fresh, tuple) else [(fresh, recorded)]
            if not all(a.shape == b.shape and bool((a == b).all()) for a, b in pairs):
                memo.mismatches += 1
        return recorded
    wrapper._s519_memo = True  # type: ignore[attr-defined]
    return wrapper


def install_memo(model: Any) -> None:
    from openpoints.models.backbone.pointnext import SetAbstraction
    from openpoints.models.layers import group as group_mod
    from openpoints.models.layers import upsampling as up_mod

    for module in model.modules():
        if isinstance(module, SetAbstraction) and hasattr(module, "sample_fn"):
            module.sample_fn = _memoized("fps", module.sample_fn)
    group_mod.ball_query = _memoized("ball_query", group_mod.ball_query)
    up_mod.three_nn = _memoized("three_nn", up_mod.three_nn)


def memo_contexts(memo: GeometryMemo):
    @contextlib.contextmanager
    def fwd():
        ACTIVE.append(memo)
        try:
            with memo.recording():
                yield
        finally:
            ACTIVE.pop()

    @contextlib.contextmanager
    def rec():
        ACTIVE.append(memo)
        try:
            with memo.replaying():
                yield
        finally:
            ACTIVE.pop()

    return lambda: (fwd(), rec())


def forward_video_memo(model: Any, windows: list[dict[str, Any]], verify: bool) -> tuple[list[Any], list[GeometryMemo]]:
    """Replica of S519Segmentor.forward_video with M-1 checkpoint regions, plus the memo context_fn."""
    from torch.utils.checkpoint import checkpoint

    from stage5.s519.adapter import check_window_input, exists_mask

    memos: list[GeometryMemo] = []
    if model.method == "none":
        logits = []
        for w in windows:
            check_window_input(w["points"], w["features"], feature_dim=model.feature_dim)
            memo = GeometryMemo(verify)
            memos.append(memo)
            logits.append(checkpoint(model._c0_window, w["points"], w["features"], use_reentrant=False,
                                     context_fn=memo_contexts(memo)))
        return logits, memos
    import torch
    tokens, states = [], []
    for w in windows:
        pos, x = model.adapter.prepare(w)
        memo = GeometryMemo(verify)
        memos.append(memo)
        outputs = checkpoint(model.adapter.region_a, model.position, pos, x, use_reentrant=False,
                             context_fn=memo_contexts(memo))
        source, target, rest = model.adapter.split_region_a(model.position, outputs)
        tokens.append(model.s519_context.tokenizer(source, exists_mask(source)))
        states.append((pos, target, rest))
    context = model.s519_context.mix(torch.stack(tokens, dim=0))
    logits = [model.adapter.resume(model.position, model.s519_context.fusion(t, context[i]), p, r)
              for i, (p, t, r) in enumerate(states)]
    return logits, memos


# ------------------------------------------------------------------------------------------ measurement
def grads_of(model: Any) -> dict[str, Any]:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def rel_l2(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    if set(a) != set(b):
        return None
    num = sum(float(((a[k] - b[k]).double() ** 2).sum()) for k in a)
    den = sum(float((a[k].double() ** 2).sum()) for k in a)
    return math.sqrt(num) / math.sqrt(den) if den > 0 else (0.0 if num == 0 else math.inf)


def video_step(torch: Any, model: Any, windows: list[dict[str, Any]], mode: str, device: Any,
               early_stop: bool = False) -> dict[str, Any]:
    """early_stop=False (default): torch.utils.checkpoint.set_checkpoint_early_stop(False) around the whole
    step, so every recompute runs to the end and memo_verify covers every geometry op. With early_stop=True the
    recompute may stop after the last needed saved tensor; ops after that point are NOT verified (recorded as
    memo_replays_truncated). The flag is read when checkpoint() runs the forward, so the forward must be inside."""
    from torch.utils.checkpoint import set_checkpoint_early_stop

    with set_checkpoint_early_stop(early_stop):
        row = _video_step(torch, model, windows, mode, device)
    row["checkpoint_early_stop"] = early_stop
    return row


def _video_step(torch: Any, model: Any, windows: list[dict[str, Any]], mode: str, device: Any) -> dict[str, Any]:
    from stage5.s519.config import CLASS_WEIGHT
    from stage5.s519.loss import video_loss

    model.zero_grad(set_to_none=True)
    class_weight = torch.tensor(CLASS_WEIGHT, dtype=torch.float32, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    memos: list[GeometryMemo] = []
    if mode == "m1":
        logits = model.forward_video(windows, use_checkpoint=True)
    elif mode == "none":
        logits = model.forward_video(windows, use_checkpoint=False)
    elif mode in ("memo", "memo_verify"):
        logits, memos = forward_video_memo(model, windows, verify=(mode == "memo_verify"))
    else:
        raise ValueError(mode)
    loss = video_loss(logits, windows, class_weight=class_weight)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    if loss.z_v > 0:
        loss.s_v.backward()
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    return {
        "mode": mode, "forward_s": t1 - t0, "backward_s": t2 - t1, "total_s": t2 - t0,
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
        "s_value": loss.s_value, "z_v": loss.z_v,
        "memo_items": sum(len(m.items) for m in memos),
        "memo_bytes": sum(sum(t.numel() * t.element_size() for t in (o if isinstance(o, tuple) else (o,)))
                          for m in memos for _, o in m.items),
        "memo_mismatches": sum(m.mismatches for m in memos) if memos else None,
        "memo_replays": sum(len(m.replays) for m in memos) if memos else None,
        "memo_replays_truncated": sum(not r["completed"] for m in memos for r in m.replays) if memos else None,
        "memo_replay_consumed": sum(r["consumed"] for m in memos for r in m.replays) if memos else None,
        "memo_windows_not_replayed": sum(not m.replays for m in memos) if memos else None,
    }


def micro(torch: Any, sizes: list[int], device: Any, repeats: int) -> list[dict[str, Any]]:
    from openpoints.models.layers.group import ball_query
    from openpoints.models.layers.subsample import furthest_point_sample
    from openpoints.models.layers.upsampling import three_nn

    rows = []
    for n in sizes:
        pts = synthetic_video(torch, [n], 7, device)[0]["points"]
        m = n // 4
        for name, call in (
            ("fps_n_to_n/4", lambda: furthest_point_sample(pts, m)),
            ("ball_query_r0.1_k32", lambda: ball_query(0.1, 32, pts, pts[:, :m].contiguous())),
            ("three_nn_n_from_n/4", lambda: three_nn(pts, pts[:, :m].contiguous())),
        ):
            call()
            torch.cuda.synchronize(device)
            times = []
            for _ in range(repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                call()
                end.record()
                torch.cuda.synchronize(device)
                times.append(start.elapsed_time(end) / 1000.0)
            rows.append({"kind": "micro", "op": name, "n": n, "seconds": sorted(times)[len(times) // 2]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="new JSONL file for the results (must not exist)")
    ap.add_argument("--presets", default="C0,C2-1", help="comma-separated presets")
    ap.add_argument("--window-sizes", default="52266,120000,165000,189970",
                    help="points per window for micro and the default video")
    ap.add_argument("--video", action="append", default=None,
                    help="one synthetic video as comma-separated window sizes (repeatable)")
    ap.add_argument("--modes", default="m1,memo_verify,memo,none")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-ckpt-budget-gib", type=float, default=20.0,
                    help="skip mode none when sum(N) * 12.3 KB exceeds this (estimate from R-3)")
    ap.add_argument("--profile", action="store_true", help="torch.profiler table for one m1 step per video")
    ap.add_argument("--skip-micro", action="store_true")
    ap.add_argument("--allow-shared", action="store_true", help="do NOT use while formal runs are active")
    ap.add_argument("--checkpoint-early-stop", action="store_true",
                    help="keep torch's checkpoint early stop ON (default: OFF, so memo_verify covers every op)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2
    others = other_gpu_processes()
    if others and not args.allow_shared:
        print("other GPU compute processes are present; refusing to run:\n  " + "\n  ".join(others), file=sys.stderr)
        return 3

    sys.path.insert(0, str(STAGE5))
    import torch

    from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable
    from stage5.s519.model import build_initial_model

    _ensure_openpoints_importable()  # micro() imports openpoints before any model is built

    device = torch.device("cuda")
    flags = {"torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
             "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
             "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
             "float32_matmul_precision": torch.get_float32_matmul_precision(),
             "cudnn_benchmark": torch.backends.cudnn.benchmark,
             "cudnn_deterministic": torch.backends.cudnn.deterministic,
             "checkpoint_early_stop": args.checkpoint_early_stop,
             "gpu": torch.cuda.get_device_name(device)}
    sizes = [int(s) for s in args.window_sizes.split(",")]
    videos = [[int(s) for s in v.split(",")] for v in args.video] if args.video else [sizes]
    modes = args.modes.split(",")
    if modes[0] != "m1":
        print("--modes must start with m1 (the reference for the gradient comparisons)", file=sys.stderr)
        return 2
    rows: list[dict[str, Any]] = [{"kind": "runtime", **flags, "argv": sys.argv[1:]}]
    if not args.skip_micro:
        rows += micro(torch, sizes, device, args.repeats)

    for preset in args.presets.split(","):
        model = build_initial_model(preset, 42).to(device)
        model.train()
        install_memo(model)
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for v_index, video_sizes in enumerate(videos):
            windows = synthetic_video(torch, video_sizes, 1000 + v_index, device)
            reference: dict[str, Any] = {}
            for mode in modes:
                if mode == "none" and sum(video_sizes) * BYTES_PER_POINT_NO_CKPT > args.no_ckpt_budget_gib * 2**30:
                    rows.append({"kind": "step", "preset": preset, "video": v_index, "mode": mode,
                                 "skipped": "over_no_ckpt_budget", "sum_n": sum(video_sizes)})
                    continue
                for rep in range(args.repeats + 1):  # rep 0 = warm-up, recorded but flagged
                    model.load_state_dict(initial)
                    row = video_step(torch, model, windows, mode, device, args.checkpoint_early_stop)
                    grads = grads_of(model)
                    if mode == "m1" and rep == 1:
                        reference["m1"] = grads
                    if mode == "m1" and rep == 2:
                        row["rel_l2_vs_m1_rep1"] = rel_l2(grads, reference["m1"])  # seq-vs-seq control
                    elif "m1" in reference and mode != "m1":
                        row["rel_l2_vs_m1_rep1"] = rel_l2(grads, reference["m1"])
                    rows.append({"kind": "step", "preset": preset, "video": v_index, "sum_n": sum(video_sizes),
                                 "windows": len(video_sizes), "rep": rep, "warmup": rep == 0, **row})
                    del grads
                    torch.cuda.empty_cache()
            if args.profile:
                from torch.profiler import ProfilerActivity, profile
                model.load_state_dict(initial)
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    video_step(torch, model, windows, "m1", device, args.checkpoint_early_stop)
                try:
                    table = prof.key_averages().table(sort_by="device_time_total", row_limit=40)
                except Exception:  # noqa: BLE001 - older key name
                    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40)
                rows.append({"kind": "profile", "preset": preset, "video": v_index, "table": table})
        del model
        torch.cuda.empty_cache()

    with out.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
