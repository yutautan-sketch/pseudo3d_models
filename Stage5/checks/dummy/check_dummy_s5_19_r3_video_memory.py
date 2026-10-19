"""S5-19-0 R-3: video-level full-gradient GPU memory / time / checkpoint measurement (synthetic only).

Plan: .tmp/s5_19_0_codex_static_handoff_20261013/stage5_s5_19_0_r3_gpu_measurement_plan.md (v3).
Run through check_dummy_s5_19_r3_video_memory.sh, which starts one process per condition and
collects the lines into a per-run results.jsonl. Manual GPU measurement: not part of the dummy
test suite. Reads no H5, checkpoint or list; builds a randomly initialized model.

Modes (each prints JSON lines only on stdout; anything else goes to stderr):
  preflight                     git / environment / device record                 -> 1 line
  k0                            sanity check against the S5-18 peak               -> 1 line
  grad --arch C0|P1|P2          G-parity, G-noise, G-ckpt, G-sens for one arch    -> 4 or 5 lines
  negative --negative-control   G-neg (P2, A+B, deliberately uncopied list)      -> 1 line
  main --case --arch --ckpt     one main-matrix condition                         -> 1 line
  not-run --ids ...             not_run lines for conditions that were not started
  gate --stage ... --results    0 if the named gate passed (failed gate names on stdout)
  summarize --results           final summary line; exit 0 ok / 3 needs_review / 2 error
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HARNESS_VERSION = "2"  # plan v7 (L-1 thresholds, J1 inheritance)
CHECK = "s5_19_0_r3"
TIMED_REPEATS = 3
K0_REFERENCE_PEAK_ALLOCATED = 2_410_486_784  # S5-18 S18-4 preflight, report 14.18
K0_RANGE = (0.8, 1.25)
M_SAFE_FRACTION = 0.10

EXPECTED_HEADS = {
    "stage5_repo": "6cb39dc3ae2dd09818052003ada578c9dae10db5",
    "pointnext": "b7ec10fd8b9acdb1c3b18e557f0d3465eb919164",
    "openpoints": "c237b59d1f6ca65d66bb53abed19434a2aa09eee",
}
STAGE5_CODE_PATHS = ("stage5", "train_stage5.py", "train_stage5.sh", "infer_stage5.py", "evaluate_stage5.py")
HASHED_SOURCES = (
    "checks/dummy/s5_19_r3_harness_modules.py",
    "checks/dummy/check_dummy_s5_19_r3_video_memory.py",
    "checks/dummy/check_dummy_s5_19_r3_video_memory.sh",
    "stage5/models/pointnext_s_segmentor.py",
    "stage5/models/pointnext_decoder_patch.py",
    "stage5/models/norm_layers.py",
    "stage5/models/model_factory.py",
    "external/PointNeXt/openpoints/models/backbone/pointnext.py",
    "external/PointNeXt/openpoints/models/segmentation/base_seg.py",
)

MAIN_CASES = ("MED", "P90", "L")
MAIN_CONDITIONS = (("C0", "none"), ("C0", "full"), ("P1", "none"), ("P1", "A"), ("P1", "AB"),
                   ("P2", "none"), ("P2", "A"), ("P2", "AB"))
GRAD_VARIANTS = {"C0": ("full",), "P1": ("A", "AB"), "P2": ("A", "AB")}


def main_ids() -> list[str]:
    return [f"main:{c}:{a}:{k}" for c in MAIN_CASES for a, k in MAIN_CONDITIONS]


def grad_ids(arch: str) -> list[str]:
    return ([f"grad:{arch}:parity", f"grad:{arch}:noise"]
            + [f"grad:{arch}:ckpt:{v}" for v in GRAD_VARIANTS[arch]] + [f"grad:{arch}:sens"])


def expected_ids() -> list[str]:
    ids = ["preflight", "k0"]
    for arch in ("C0", "P1", "P2"):
        ids += grad_ids(arch)
    return ids + ["neg:P2:AB"] + main_ids()


# stdout carries JSON lines only; everything else printed by libraries goes to stderr.
_OUT = sys.stdout
sys.stdout = sys.stderr


def emit(record: dict[str, Any]) -> None:
    _OUT.write(json.dumps(record, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n")
    _OUT.flush()


def _json_default(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(type(value).__name__)


def _clean(value: Any) -> Any:
    """Non-finite floats become null so every line stays valid JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def private_diagnostic() -> None:
    if os.environ.get("S5_19_R3_PRIVATE_DIAGNOSTIC") == "1":
        print("[PRIVATE DIAGNOSTIC - DO NOT SHARE]", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def source_hashes() -> dict[str, str | None]:
    return {rel: _sha256_file(REPO_ROOT / rel) for rel in HASHED_SOURCES}


def base_record(record_id: str, check: str = CHECK) -> dict[str, Any]:
    return {"check": check, "id": record_id, "harness_version": HARNESS_VERSION,
            "run_id": os.environ.get("S5_19_R3_RUN_ID"), "source_sha256": source_hashes()}


# ---------------------------------------------------------------------------
# git (report 14.4 D2 applied from the start)
# ---------------------------------------------------------------------------


def _git(directory: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(directory), *args],
                              capture_output=True, text=True, timeout=30)
    except Exception:
        return None


def git_state(directory: Path, expected: str, code_paths: tuple[str, ...]) -> dict[str, Any]:
    head = _git(directory, "rev-parse", "HEAD")
    ancestor = _git(directory, "merge-base", "--is-ancestor", expected, "HEAD")
    diff = _git(directory, "diff", "--quiet", expected, "--", *code_paths)

    def tri(proc: subprocess.CompletedProcess | None, true_code: int) -> bool | None:
        if proc is None or proc.returncode not in (0, 1):  # signals / errors -> unknown
            return None
        return proc.returncode == true_code

    return {
        "head": head.stdout.strip() if head is not None and head.returncode == 0 and head.stdout.strip() else None,
        "audited_commit": expected,
        "audited_commit_is_ancestor": tri(ancestor, 0),
        "code_differs_from_audited_commit": tri(diff, 1),
    }


# ---------------------------------------------------------------------------
# device helpers
# ---------------------------------------------------------------------------


def device_or_fail():
    import torch

    if not torch.cuda.is_available():
        raise _Fixed("cuda_unavailable")
    torch.cuda.init()
    return torch.device("cuda", 0)


class _Fixed(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def boundary(name: str) -> dict[str, Any]:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"name": name, "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()), "free": int(free), "total": int(total)}


def sync() -> None:
    import torch

    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# model building
# ---------------------------------------------------------------------------


def build_models_cpu(arch: str, *, nonzero_fusion: bool = False):
    """Build on the CPU and fix the state hashes BEFORE any GPU transfer, so a later OOM during the
    transfer still has them (report 24 H2)."""
    import s5_19_r3_harness_modules as hm

    segmentor = hm.build_backbone()
    backbone_hash = hm.state_sha256(segmentor.state_dict())
    context = hm.build_context(arch)
    if context is not None and nonzero_fusion:
        hm.set_nonzero_fusion_output(context)
    context_hash = hm.state_sha256(context.state_dict()) if context is not None else None
    hm.check_construction(segmentor, context)
    return segmentor, context, backbone_hash, context_hash


def move_models(segmentor, context, device) -> None:
    segmentor.to(device).train()
    if context is not None:
        context.to(device).train()


def build_models(arch: str, device, *, nonzero_fusion: bool = False):
    segmentor, context, backbone_hash, context_hash = build_models_cpu(arch, nonzero_fusion=nonzero_fusion)
    move_models(segmentor, context, device)
    return segmentor, context, backbone_hash, context_hash


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------


def mode_preflight(_: argparse.Namespace) -> int:
    import torch

    record = base_record("preflight")
    pointnext = REPO_ROOT / "external" / "PointNeXt"
    record["git"] = {
        "stage5_repo": git_state(REPO_ROOT, EXPECTED_HEADS["stage5_repo"], STAGE5_CODE_PATHS),
        "pointnext": git_state(pointnext, EXPECTED_HEADS["pointnext"], (".", ":(exclude)openpoints")),
        "openpoints": git_state(pointnext / "openpoints", EXPECTED_HEADS["openpoints"], (".",)),
    }
    record["torch"] = torch.__version__
    record["alloc_conf"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    record["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    flags = []
    for name, state in record["git"].items():
        if state["head"] is None or state["audited_commit_is_ancestor"] is not True:
            flags.append(f"{name}_git_unknown_or_not_ancestor")
        if state["code_differs_from_audited_commit"] is not False:
            flags.append(f"{name}_code_differs_or_unknown")
    if any(v is None for v in record["source_sha256"].values()):
        flags.append("source_hash_unavailable")
    try:
        device_or_fail()
        record["boundaries"] = [boundary("B0")]
        record["device_total_bytes"] = record["boundaries"][0]["total"]
    except _Fixed as error:
        flags.append(error.code)
    record["review_flags"] = flags
    record["status"] = "needs_review" if flags else "ok"
    emit(record)
    return 3 if flags else 0


# ---------------------------------------------------------------------------
# memory / time measurement (main and k0)
# ---------------------------------------------------------------------------


def measure_condition(record_id: str, case: str, arch: str, ckpt: str) -> tuple[dict[str, Any], int]:
    import torch

    import s5_19_r3_harness_modules as hm

    record = base_record(record_id)
    videos_spec = hm.CASES[case]["videos"]
    record.update({"case": case, "arch": arch, "ckpt": ckpt, "videos_per_group": len(videos_spec),
                   "M": len(videos_spec[0][2]), "sum_N_w": sum(videos_spec[0][2]),
                   "max_N_w": max(videos_spec[0][2]), "status": "error", "error_code": None, "oom_at": None,
                   "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")})
    boundaries: list[dict[str, Any]] = []
    peaks_alloc: dict[str, Any] = {"warmup": None, "timed": []}
    peaks_res: dict[str, Any] = {"warmup": None, "timed": []}
    times: dict[str, list[float]] = {"forward": [], "backward": [], "step": []}
    phase: dict[str, str] = {"stage": "device_init"}
    label = "device_init"  # until B0 is recorded nothing about the device is known (report 24 H2)
    try:
        device = device_or_fail()
        record["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        boundaries.append(boundary("B0"))
        record["device_total_bytes"] = boundaries[0]["total"]
        label, phase["stage"] = "setup", "setup"
        segmentor, context, backbone_hash, context_hash = build_models_cpu(arch)
        record["backbone_state_sha256"] = backbone_hash
        record["new_modules_state_sha256"] = context_hash
        move_models(segmentor, context, device)  # an OOM from here on still carries both hashes
        named = hm.all_parameters(segmentor, context)
        optimizer = torch.optim.AdamW([p for _, p in named], lr=1e-3, weight_decay=1e-4,
                                      betas=(0.9, 0.999), eps=1e-8, amsgrad=False)
        runner = hm.VideoRunner(segmentor, context, arch, ckpt, device)
        videos = [hm.make_video(number, sizes) for _, number, sizes in videos_spec]  # CPU only
        boundaries.append(boundary("B1_baseline_init"))

        for label in ["warmup"] + [f"timed{i + 1}" for i in range(TIMED_REPEATS)]:
            segmentor.train()
            if context is not None:
                context.train()
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            sync()
            boundaries.append(boundary(f"{label}_pre"))
            torch.cuda.reset_peak_memory_stats()
            z_group, forward_s, backward_s = 0.0, 0.0, 0.0
            for video in videos:  # one video at a time; nothing of video 1 except grads survives
                out = runner.run_video(video, sync=sync, phase=phase)
                z_group += out.z_v
                forward_s += out.timings["forward_s"]
                backward_s += out.timings["backward_s"]
                del out
            phase["stage"] = "step"
            sync()
            start = time.perf_counter()
            hm.finish_group(named, optimizer, z_group)
            sync()
            step_s = time.perf_counter() - start
            peak_a, peak_r = int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
            boundaries.append(boundary(f"{label}_post"))
            if label == "warmup":
                peaks_alloc["warmup"], peaks_res["warmup"] = peak_a, peak_r
                boundaries[-1]["name"] = "warmup_post_baseline_opt"
            else:
                peaks_alloc["timed"].append(peak_a)
                peaks_res["timed"].append(peak_r)
                times["forward"].append(forward_s)
                times["backward"].append(backward_s)
                times["step"].append(step_s)
        record["status"] = "ok"
    except hm.OOM_ERRORS:
        record["status"] = "oom"
        record["oom_at"] = {"measurement": label, "stage": phase.get("stage")}
        # The peak at failure is kept separately (setup / warmup / timedN) and still counts for capacity.
        peaks_alloc["at_oom"] = int(torch.cuda.max_memory_allocated())
        peaks_res["at_oom"] = int(torch.cuda.max_memory_reserved())
    except hm.R3Error as error:
        record["error_code"] = error.code
    except _Fixed as error:
        record["error_code"] = error.code
    except Exception:
        private_diagnostic()
        record["error_code"] = "unexpected_failure"

    record["boundaries"] = boundaries
    record["peak_allocated_bytes"] = peaks_alloc
    record["peak_reserved_bytes"] = peaks_res
    all_reserved = [v for v in [peaks_res["warmup"], peaks_res.get("at_oom")] + peaks_res["timed"] if v is not None]
    total = record.get("device_total_bytes")
    if all_reserved and total:
        record["peak_reserved_max"] = max(all_reserved)
        record["margin_allocator"] = total - record["peak_reserved_max"]
        # Observed at sampled boundaries only; reported as-is, never clipped or reinterpreted.
        record["non_allocator_used"] = max(b["total"] - b["free"] - b["reserved"] for b in boundaries)
        record["margin_effective"] = record["margin_allocator"] - record["non_allocator_used"]
        record["m_safe_bytes"] = int(total * M_SAFE_FRACTION)
        # A negative non-allocator observation would ENLARGE the margin; the boolean is then withheld
        # (null) and the case goes to management review instead of being used as evidence (report 22.3).
        record["non_allocator_used_negative"] = record["non_allocator_used"] < 0
        record["margin_effective_ge_m_safe"] = (None if record["non_allocator_used_negative"]
                                                else record["margin_effective"] >= record["m_safe_bytes"])
    record["time_forward_s"] = times["forward"]
    record["time_backward_s"] = times["backward"]
    record["time_step_s"] = times["step"]
    if record["status"] == "ok" and len(times["forward"]) == TIMED_REPEATS:  # partial runs get no median
        totals = [f + b + st for f, b, st in zip(times["forward"], times["backward"], times["step"])]
        record["time_total_median_s"] = statistics.median(totals)
        record["time_forward_median_s"] = statistics.median(times["forward"])
        record["time_backward_median_s"] = statistics.median(times["backward"])
        record["time_step_median_s"] = statistics.median(times["step"])
    record["torch"] = torch.__version__
    return record, (2 if record["status"] == "error" else 0)


def mode_main(args: argparse.Namespace) -> int:
    if args.case not in MAIN_CASES or (args.arch, args.ckpt) not in MAIN_CONDITIONS:
        emit({**base_record(f"main:{args.case}:{args.arch}:{args.ckpt}"), "status": "error",
              "error_code": "bad_condition"})
        return 2
    record, code = measure_condition(f"main:{args.case}:{args.arch}:{args.ckpt}", args.case, args.arch, args.ckpt)
    emit(_clean(record))
    return code


def mode_k0(_: argparse.Namespace) -> int:
    record, code = measure_condition("k0", "K0", "C0", "none")
    if record["status"] == "ok":
        peaks = [v for v in [record["peak_allocated_bytes"]["warmup"]] + record["peak_allocated_bytes"]["timed"]
                 if v is not None]
        ratio = max(peaks) / K0_REFERENCE_PEAK_ALLOCATED
        record["k0_reference_peak_allocated"] = K0_REFERENCE_PEAK_ALLOCATED
        record["k0_ratio"] = ratio
        record["k0_in_range"] = K0_RANGE[0] <= ratio <= K0_RANGE[1]
        if not record["k0_in_range"]:
            record["status"] = "needs_review"
            code = 3
    emit(_clean(record))
    return code


# ---------------------------------------------------------------------------
# gradient checks
# ---------------------------------------------------------------------------


class GradFixture:
    """One model instance; every run restores the same CPU initial state and checks its hash."""

    def __init__(self, arch: str, device) -> None:
        import s5_19_r3_harness_modules as hm

        self.hm = hm
        self.arch = arch
        self.device = device
        self.segmentor, self.context, self.backbone_hash, _ = build_models(arch, device)
        self.state_zero = (hm.cpu_state(self.segmentor),
                           hm.cpu_state(self.context) if self.context is not None else None)
        if self.context is not None:
            hm.set_nonzero_fusion_output(self.context)  # G fixture only (plan 5.2)
        self.state_nz = (hm.cpu_state(self.segmentor),
                         hm.cpu_state(self.context) if self.context is not None else None)
        self.hash_zero = self._hash(self.state_zero)
        self.hash_nz = self._hash(self.state_nz)
        self.named = hm.all_parameters(self.segmentor, self.context)
        self.video = hm.make_video(1, hm.CASES["G"]["videos"][0][2])
        self.last_runner = None

    def _hash(self, state) -> str:
        seg, ctx = state
        merged = {"segmentor." + k: v for k, v in seg.items()}
        if ctx is not None:
            merged.update({"context." + k: v for k, v in ctx.items()})
        return self.hm.state_sha256(merged)

    def restore(self, state, expected_hash: str) -> None:
        seg, ctx = state
        self.segmentor.load_state_dict(seg)
        if ctx is not None:
            self.context.load_state_dict(ctx)
        current = (self.hm.cpu_state(self.segmentor), self.hm.cpu_state(self.context) if ctx is not None else None)
        if self._hash(current) != expected_hash:
            raise self.hm.R3Error("initial_state_hash_mismatch")
        for _, p in self.named:
            p.grad = None

    def run_once(self, ckpt: str, *, negative: bool = False, phase: dict[str, str] | None = None):
        """One forward + backward of S_v. A non-finite loss / logit / gradient raises error/non_finite
        here, before any comparison can turn it into a mismatch or a detection (report 22 G2)."""
        hm = self.hm
        self.restore(self.state_nz, self.hash_nz)
        runner = hm.VideoRunner(self.segmentor, self.context, self.arch, ckpt, self.device,
                                negative_control=negative)
        self.last_runner = runner
        out = runner.run_video(self.video, sync=sync, keep_logits=True, phase=phase)
        grads = hm.collect_grads(self.named)
        record = hm.RunRecord(out.s_v / out.z_v if out.z_v else math.nan, out.logits, grads)
        if hm.record_non_finite(record):
            raise hm.R3Error("non_finite")
        connected = None
        if self.context is not None:
            connected = all(grads["context." + n] is not None for n, _ in self.context.named_parameters())
        return record, connected


def _grad_line(fx: GradFixture | None, arch: str, line: dict[str, Any]) -> dict[str, Any]:
    record = {**base_record(line["id"], CHECK + "_grad"), "arch": arch, **line}
    if fx is not None:
        record["backbone_state_sha256"] = fx.backbone_hash
        record["fixture_state_sha256"] = fx.hash_nz
    return _clean(record)


def mode_grad(args: argparse.Namespace) -> int:
    """G-parity, G-noise (3 runs / 3 pairs), G-ckpt and G-sens for one arch (plan v7 7.3 / 7.4)."""
    import torch

    arch = args.arch
    ids = grad_ids(arch)
    fx = None
    try:
        device = device_or_fail()
        fx = GradFixture(arch, device)
        hm = fx.hm
        lines: list[dict[str, Any]] = []

        # G-parity: zero-init, forward only, staged/context path vs the existing segmentor.forward
        fx.restore(fx.state_zero, fx.hash_zero)
        with torch.no_grad():
            official = [fx.segmentor({"points": w.points.to(device), "features": w.features.to(device)})["logits"]
                        .detach().to("cpu") for w in fx.video]
            if arch == "C0":
                adapter = hm.PointNeXtAdapter(fx.segmentor)
                staged = [adapter.run_full_staged(w.points.to(device).contiguous(),
                                                  w.features.to(device).transpose(1, 2).contiguous()).detach().to("cpu")
                          for w in fx.video]
            else:
                runner = hm.VideoRunner(fx.segmentor, fx.context, arch, "none", device)
                staged = runner.run_video(fx.video, sync=sync, keep_logits=True, backward=False).logits
        if not all(bool(torch.isfinite(t).all()) for t in official + staged):
            raise hm.R3Error("non_finite")
        diff = max(float((a.double() - b.double()).abs().max()) for a, b in zip(official, staged))
        ok = diff <= hm.TOL_LOGITS_ABS
        lines.append({"id": ids[0], "comparison": "parity", "logits_max_abs": diff,
                      "result": "match" if ok else "mismatch", "status": "ok" if ok else "needs_review"})

        # G-noise: three no-checkpoint runs, each restored to the same CPU initial state (run_once).
        runs = []
        connected = None
        for k in range(hm.NOISE_REPEATS):
            record, conn = fx.run_once("none")  # non-finite raises error/non_finite here
            runs.append(record)
            connected = conn if k == 0 else connected
        pairs = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            # Structure / finiteness / loss / logits / per-parameter as before; the total is checked
            # against the noise limit 1e-4, NOT against the old fixed 1e-5 (report 30 J2).
            cmp = hm.compare_records(runs[a], runs[b], total_tol=hm.NOISE_TOTAL_MAX)
            pairs.append({"pair": f"r{a}-r{b}", "result": cmp["result"], "reasons": cmp["reasons"],
                          "grad_total_rel": cmp.get("grad_total_rel"),
                          "grad_param_rel_max": cmp.get("grad_param_rel_max"),
                          "loss_rel": cmp.get("loss_rel"), "logits_max_abs": cmp.get("logits_max_abs")})
        totals = [p["grad_total_rel"] for p in pairs]
        noise_total = max(totals) if all(isinstance(t, float) and math.isfinite(t) for t in totals) else None
        noise_ok = (noise_total is not None and hm.noise_within_limit(noise_total)
                    and all(p["result"] == "match" for p in pairs))
        graph_ok = connected is not False
        threshold = hm.ckpt_total_threshold(noise_total) if noise_ok else None
        lines.append({"id": ids[1], "comparison": "noise", "noise_pairs": pairs, "noise_total": noise_total,
                      "noise_total_limit": hm.NOISE_TOTAL_MAX, "ckpt_total_threshold": threshold,
                      "context_graph_connected": connected,
                      "result": ("match" if noise_ok else "noise_not_acceptable") if graph_ok else "graph_not_connected",
                      "status": "ok" if (noise_ok and graph_ok) else "needs_review"})

        # G-ckpt against r0, total criterion T of this arch (only when the noise is acceptable)
        ref = runs[0]
        for variant, record_id in zip(GRAD_VARIANTS[arch], ids[2:-1]):
            other, _ = fx.run_once(variant)
            cmp = hm.compare_records(ref, other, total_tol=threshold if threshold is not None else hm.T_FLOOR)
            if threshold is None:
                result, status = "inconclusive", "needs_review"
                cmp["grad_total_threshold_used"] = None  # T was not valid; nothing was judged with it
            else:
                result = cmp["result"]
                status = "ok" if result == "match" else "needs_review"
            lines.append({"id": record_id, "comparison": f"none_vs_{variant}", **cmp,
                          "ckpt_total_threshold_used": cmp["grad_total_threshold_used"],
                          "result": result, "status": status})

        # G-sens: (a) per-parameter reason, (b) TOTAL reason under this arch's T (report 30 J2)
        sens: dict[str, Any] = {}
        for key, maker, needed in (("a", hm.perturb_param, "grad_param"), ("b", hm.perturb_total, "grad_total")):
            if key == "b" and threshold is None:
                sens[key] = {"result": "inconclusive", "reason": "no_valid_threshold"}
                continue
            perturbed, info = maker(ref)
            if perturbed is None or not info.get("in_range"):
                sens[key] = {**info, "result": "inconclusive"}
                continue
            tol = threshold if threshold is not None else hm.T_CAP
            cmp = hm.compare_records(ref, perturbed, total_tol=tol)
            detected = needed in cmp["reasons"]
            sens[key] = {**info, "comparator": cmp["reasons"], "threshold_used": tol,
                         "required_reason": needed, "result": "detected" if detected else "insensitive"}
        sens_ok = all(v["result"] == "detected" for v in sens.values())
        lines.append({"id": ids[-1], "comparison": "sensitivity", **sens,
                      "result": "detected" if sens_ok else "not_detected",
                      "status": "ok" if sens_ok else "needs_review"})

        for line in lines:
            emit(_grad_line(fx, arch, line))
        return 3 if any(line["status"] != "ok" for line in lines) else 0
    except Exception as error:
        if not hasattr(error, "code"):
            private_diagnostic()
        code_name = getattr(error, "code", "unexpected_failure")
        for record_id in ids:  # keep the expected line count; each line carries the failure
            emit(_grad_line(fx, arch, {"id": record_id, "status": "error", "error_code": code_name}))
        return 2


def inherit_threshold(values: list[Any], run_id: str | None, fixture_hash: str,
                      sources: dict[str, str | None]) -> dict[str, Any]:
    """Report 30 J1: T for the normal region-B-only control comes ONLY from this run's passed
    grad:P2:noise line, after checking run_id, arch, fixture state hash, source hashes, uniqueness,
    status and that the recorded T follows from the recorded noise_total. Anything else raises."""
    import s5_19_r3_harness_modules as hm

    rows = [v for v in values if isinstance(v, dict) and v.get("id") == "grad:P2:noise"]
    if len(rows) != 1:
        raise hm.R3Error("inherited_noise_line_missing_or_duplicated")
    row = rows[0]
    if row.get("status") != "ok" or row.get("result") != "match":
        raise hm.R3Error("inherited_noise_not_passed")
    if run_id is None or row.get("run_id") != run_id:
        raise hm.R3Error("inherited_noise_other_run")
    if row.get("arch") != "P2" or row.get("fixture_state_sha256") != fixture_hash:
        raise hm.R3Error("inherited_noise_fixture_differs")
    if row.get("source_sha256") != sources:
        raise hm.R3Error("inherited_noise_source_differs")
    noise_total, threshold = row.get("noise_total"), row.get("ckpt_total_threshold")
    if not isinstance(noise_total, float) or not isinstance(threshold, float) or not hm.noise_within_limit(noise_total):
        raise hm.R3Error("inherited_noise_values_invalid")
    if hm.ckpt_total_threshold(noise_total) != threshold:
        raise hm.R3Error("inherited_threshold_inconsistent")
    return {"inherited_from_id": "grad:P2:noise", "inherited_noise_total": noise_total,
            "inherited_threshold": threshold}


def mode_negative(args: argparse.Namespace) -> int:
    """G-neg (plan v7 7.3). Only region B is checkpointed (ckpt "B"), so region B is the only
    checkpoint frame in the graph. The correct B-only control is judged with P2's T inherited from
    this run's passed G-noise (report 30 J1); the negative is judged with its own fixed criteria."""
    import s5_19_r3_harness_modules as hm

    record = {**base_record("neg:P2:AB", CHECK + "_grad"), "arch": "P2", "comparison": "negative_control",
              "fixture": "region_B_only_checkpoint"}
    if not args.negative_control:
        emit({**record, "status": "error", "error_code": "negative_flag_missing"})
        return 2
    fx = None
    try:
        if not args.results:
            raise _Fixed("results_path_missing")
        device = device_or_fail()
        fx = GradFixture("P2", device)
        record["backbone_state_sha256"] = fx.backbone_hash
        record["fixture_state_sha256"] = fx.hash_nz
        values, _ = read_lines(Path(args.results))
        inherited = inherit_threshold(values, os.environ.get("S5_19_R3_RUN_ID"), fx.hash_nz, source_hashes())
        record.update(inherited)
        threshold = inherited["inherited_threshold"]
        ref, _ = fx.run_once("none")
        control, _ = fx.run_once("B")  # same fixture, correct (copied-list) region B
        control_cmp = hm.compare_records(ref, control, total_tol=threshold)
        record["control"] = _clean(control_cmp)
        if control_cmp["result"] != "match":
            emit(_clean({**record, "result": "inconclusive", "status": "needs_review",
                         "note": "the correct region-B-only control did not match under the inherited T"}))
            return 3
        phase: dict[str, str] = {}
        try:
            neg, _ = fx.run_once("B", negative=True, phase=phase)
        except hm.CheckpointError:
            calls = fx.last_runner.neg_calls if fx.last_runner is not None else 0
            windows = len(fx.video)
            if phase.get("stage") == "backward" and calls > windows:
                emit({**record, "result": "detected", "criterion": 3, "status": "ok", "neg_calls": calls,
                      "windows": windows,
                      "detail": "CheckpointError during backward; region B is the only checkpoint frame"})
                return 0
            emit({**record, "status": "error", "error_code": "checkpoint_error_not_attributable",
                  "neg_calls": calls, "windows": windows, "stage": phase.get("stage")})
            return 2
        cmp = hm.compare_records(ref, neg, total_tol=threshold)
        total = cmp.get("grad_total_rel")
        logits = cmp.get("logits_max_abs")
        criteria = []  # the negative's own detection criteria are unchanged (report 30 J1)
        if total is not None and math.isfinite(total) and total >= hm.NEG_TOTAL_REL:
            criteria.append(1)
        if logits is not None and math.isfinite(logits) and logits > hm.TOL_LOGITS_ABS:
            criteria.append(2)
        if criteria:
            emit(_clean({**record, **cmp, "result": "detected", "criterion": criteria, "status": "ok"}))
            return 0
        emit(_clean({**record, **cmp, "result": "inconclusive", "status": "needs_review",
                     "note": ("mismatch under the inherited T only, below the detection criteria"
                              if cmp["result"] == "mismatch" else "no difference")}))
        return 3
    except Exception as error:
        if not hasattr(error, "code"):
            private_diagnostic()
        emit({**record, "status": "error", "error_code": getattr(error, "code", "unexpected_failure")})
        return 2


# ---------------------------------------------------------------------------
# run bookkeeping: not-run lines, invocation log, validation, gates, summary
# ---------------------------------------------------------------------------


def not_run_records(ids: list[str], reason: str | None, failed_gates: list[str]) -> list[dict[str, Any]]:
    """not_run lines with the check of their id kind (report 24 H1): grad / neg ids use the grad check."""
    return [{**base_record(record_id, CHECK_BY_KIND[_kind(record_id)]), "status": "not_run", "reason": reason,
             "failed_gates": list(failed_gates)} for record_id in ids]


def later_ids() -> list[str]:
    """Every id after the preflight, in run order (the shell's ALL_LATER_IDS)."""
    return [i for i in expected_ids() if i != "preflight"]


def mode_not_run(args: argparse.Namespace) -> int:
    if any(_kind(i) is None for i in args.ids):
        emit({**base_record("preflight"), "status": "error", "error_code": "not_run_unknown_id"})
        return 2
    for row in not_run_records(args.ids, args.reason, args.failed_gates or []):
        emit(row)
    return 0


ALLOWED_STATUS = {
    "preflight": {"ok", "needs_review", "error"},
    "k0": {"ok", "needs_review", "oom", "error", "not_run"},
    "grad": {"ok", "needs_review", "error", "not_run"},
    "neg": {"ok", "needs_review", "error", "not_run"},
    "main": {"ok", "oom", "error", "not_run"},
}
CHECK_BY_KIND = {"preflight": CHECK, "k0": CHECK, "grad": CHECK + "_grad", "neg": CHECK + "_grad", "main": CHECK}
EXIT_FOR_STATUS = {"error": 2, "needs_review": 3}  # anything else (ok / oom / not_run) -> 0


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def _kind(record_id: str) -> str | None:
    head = record_id.split(":", 1)[0]
    return head if head in ALLOWED_STATUS else None


_UNPARSED = object()  # placeholder for an empty / broken line; distinct from a JSON null


def read_lines(path: Path) -> tuple[list[Any], list[str]]:
    """Every line parsed strictly (NaN / Infinity rejected). Returns values and parse problems."""
    values, problems = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            problems.append(f"line{number}:empty")
            values.append(_UNPARSED)
            continue
        try:
            values.append(json.loads(line, parse_constant=_reject_constant))
        except ValueError:
            problems.append(f"line{number}:broken_json")
            values.append(_UNPARSED)
    return values, problems


def validate_record(value: Any, number: int, run_id: str | None) -> list[str]:
    """Report 22 G4: object, known id, allowed status, check/version/run_id, required hashes."""
    where = f"line{number}"
    if not isinstance(value, dict):
        return [f"{where}:not_an_object"]
    problems = []
    record_id = value.get("id")
    kind = _kind(record_id) if isinstance(record_id, str) else None
    if kind is None:
        return [f"{where}:unknown_id"]
    status = value.get("status")
    if not isinstance(status, str):
        return [f"{where}:{record_id}:status_not_a_string"]
    if status not in ALLOWED_STATUS[kind]:
        problems.append(f"{where}:{record_id}:status_not_allowed")
    if value.get("check") != CHECK_BY_KIND[kind]:
        problems.append(f"{where}:{record_id}:check")
    if value.get("harness_version") != HARNESS_VERSION:
        problems.append(f"{where}:{record_id}:harness_version")
    if run_id is None or value.get("run_id") != run_id:
        problems.append(f"{where}:{record_id}:run_id")
    sources = value.get("source_sha256")
    if not isinstance(sources, dict) or set(sources) != set(HASHED_SOURCES) or \
            any(not _is_sha256(v) for v in sources.values()):
        problems.append(f"{where}:{record_id}:source_sha256")
    # What a line must carry depends on how far it got (report 24 H2). An OOM before the device was
    # initialised has nothing measured; an OOM from setup on has the CPU hashes and a peak.
    oom_at = value.get("oom_at")
    oom_stage = oom_at.get("measurement") if isinstance(oom_at, dict) else None
    if kind in ("k0", "main") and status == "oom" and oom_stage not in (
            "device_init", "setup", "warmup", *[f"timed{i + 1}" for i in range(TIMED_REPEATS)]):
        problems.append(f"{where}:{record_id}:oom_at")
    before_device = status == "oom" and oom_stage == "device_init"
    measured = status in ("ok", "oom", "needs_review") and kind in ("k0", "grad", "neg", "main") and not before_device
    if measured and not _is_sha256(value.get("backbone_state_sha256")):
        problems.append(f"{where}:{record_id}:backbone_state_sha256")
    if kind == "preflight" and status == "ok" and not isinstance(value.get("device_total_bytes"), int):
        problems.append(f"{where}:{record_id}:device_total_bytes")
    # plan v7: the thresholds a passed line was judged with must be on the line (report 30 J2 / J1)
    if kind == "grad" and status == "ok":
        if record_id.endswith(":noise") and not (_is_number(value.get("noise_total"))
                                                 and _is_number(value.get("ckpt_total_threshold"))):
            problems.append(f"{where}:{record_id}:noise_threshold_fields")
        if ":ckpt:" in record_id and not _is_number(value.get("ckpt_total_threshold_used")):
            problems.append(f"{where}:{record_id}:ckpt_total_threshold_used")
    if kind == "neg" and status in ("ok", "needs_review") and not _is_number(value.get("inherited_threshold")):
        problems.append(f"{where}:{record_id}:inherited_threshold")
    if kind in ("k0", "main") and status in ("ok", "oom") and not before_device:
        if not isinstance(value.get("device_total_bytes"), int):
            problems.append(f"{where}:{record_id}:device_total_bytes")
        if not isinstance(value.get("peak_reserved_max"), int):
            problems.append(f"{where}:{record_id}:peak_reserved_max")
    return problems


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_run(results: Path, invocations: Path, run_id: str | None) -> dict[str, Any]:
    """Lines (G4) and child-process invocations (G1) together. Any problem makes the run an error."""
    values, problems = read_lines(results)
    for number, value in enumerate(values, start=1):
        if value is not _UNPARSED:
            problems += validate_record(value, number, run_id)
    records = {}
    for value in values:
        if isinstance(value, dict) and isinstance(value.get("id"), str):
            records.setdefault(value["id"], []).append(value)
    # consistency of hashes across the run
    sources = {json.dumps(v.get("source_sha256"), sort_keys=True) for v in values if isinstance(v, dict)}
    if len(sources) > 1:
        problems.append("source_sha256_differs_within_run")
    backbones = {v.get("backbone_state_sha256") for v in values
                 if isinstance(v, dict) and isinstance(v.get("backbone_state_sha256"), str)}
    if len(backbones) > 1:
        problems.append("backbone_state_sha256_differs_within_run")
    # invocations: expected ids, line range, exit code consistent with the statuses written
    inv_values, inv_problems = read_lines(invocations) if invocations.exists() else ([], ["invocations_missing"])
    problems += [f"invocations:{p}" for p in inv_problems]
    covered = 0
    for number, inv in enumerate(inv_values, start=1):
        where = f"invocation{number}"
        if not isinstance(inv, dict):
            problems.append(f"{where}:not_an_object")
            continue
        label, expected = inv.get("label"), inv.get("expected_ids")
        start, end, rc = inv.get("line_start"), inv.get("line_end"), inv.get("exit_code")
        if not (isinstance(expected, list) and isinstance(start, int) and isinstance(end, int) and isinstance(rc, int)):
            problems.append(f"{where}:{label}:malformed")
            continue
        if start != covered:
            problems.append(f"{where}:{label}:line_range_gap_or_overlap")
        covered = end
        written = values[start:end]
        written_ids = [v.get("id") if isinstance(v, dict) else None for v in written]
        if written_ids != expected:
            problems.append(f"{where}:{label}:ids_or_count_differ")
        if rc not in (0, 2, 3):
            problems.append(f"{where}:{label}:unexpected_exit_code_{rc}")
            continue
        statuses = [v.get("status") if isinstance(v, dict) else None for v in written]
        want = 2 if "error" in statuses else 3 if "needs_review" in statuses else 0
        if rc != want:
            problems.append(f"{where}:{label}:exit_code_{rc}_inconsistent_with_lines")
    if covered != len(values):
        problems.append("lines_outside_any_invocation")
    return {"problems": problems, "records": records}


GATE_IDS = {
    "preflight": ["preflight"],
    "pre-neg": ["grad:P2:ckpt:AB"],
    "pre-main": ["preflight", "k0"] + grad_ids("C0") + grad_ids("P1") + grad_ids("P2") + ["neg:P2:AB"],
}


def _paths(args: argparse.Namespace) -> tuple[Path, Path]:
    results = Path(args.results)
    return results, Path(args.invocations) if args.invocations else results.with_name("invocations.jsonl")


def gate_failures(results: Path, invocations: Path, stage: str, run_id: str | None) -> list[str]:
    check = validate_run(results, invocations, run_id)
    failed = ["structure_error"] if check["problems"] else []
    for gate_id in GATE_IDS[stage]:
        rows = check["records"].get(gate_id, [])
        if len(rows) != 1 or rows[0].get("status") != "ok":
            failed.append(gate_id)
    return failed


def mode_gate(args: argparse.Namespace) -> int:
    results, invocations = _paths(args)
    failed = gate_failures(results, invocations, args.stage, os.environ.get("S5_19_R3_RUN_ID"))
    _OUT.write(" ".join(failed) + "\n")
    _OUT.flush()
    return 1 if failed else 0


def summarize_run(results: Path, invocations: Path, run_id: str | None) -> tuple[dict[str, Any], int]:
    check = validate_run(results, invocations, run_id)
    records = check["records"]
    expected = expected_ids()
    missing = [i for i in expected if i not in records]
    duplicated = sorted(i for i, rows in records.items() if len(rows) > 1)
    unexpected = sorted(i for i in records if i not in expected)
    statuses = {i: rows[-1].get("status") for i, rows in records.items()}
    errors = sorted(i for i, s in statuses.items() if s == "error")
    reviews = sorted(i for i, s in statuses.items() if s in ("needs_review", "not_run"))
    ooms = sorted(i for i, s in statuses.items() if s == "oom")
    unknown = sorted(i for i, s in statuses.items() if s not in ("ok", "oom", "error", "needs_review", "not_run"))
    reasons = list(check["problems"])
    if missing or duplicated or unexpected:
        reasons.append("id_mismatch")
    if unknown:
        reasons.append("unknown_status")
    if errors or reasons:
        status, code = "error", 2
    elif reviews:
        status, code = "needs_review", 3
    else:
        status, code = "ok", 0
    # time ratio against the no-checkpoint condition of the same case/arch (report 22.3)
    ratios = {}
    for case in MAIN_CASES:
        for arch, ckpt in MAIN_CONDITIONS:
            row = (records.get(f"main:{case}:{arch}:{ckpt}") or [{}])[-1]
            base = (records.get(f"main:{case}:{arch}:none") or [{}])[-1]
            if row.get("status") != "ok" or base.get("status") != "ok":
                continue  # partial (OOM) runs are not mixed into speed comparisons
            t, t0 = row.get("time_total_median_s"), base.get("time_total_median_s")
            if isinstance(t, (int, float)) and isinstance(t0, (int, float)) and t0 > 0:
                ratios[f"{case}:{arch}:{ckpt}"] = t / t0
    summary = {"check": CHECK + "_summary", "id": "summary", "harness_version": HARNESS_VERSION,
               "run_id": run_id, "status": status,
               "meaning": "ok = the measurement completed as planned; it does NOT mean every condition fits in memory",
               "expected_lines": len(expected), "received_ids": len(records),
               "missing_ids": missing, "duplicated_ids": duplicated, "unexpected_ids": unexpected,
               "error_ids": errors, "review_or_not_run_ids": reviews, "unknown_status_ids": unknown,
               "oom_count": len(ooms), "oom_ids": ooms, "time_total_median_ratio_vs_none": ratios,
               "reasons": reasons[:200]}
    return _clean(summary), code


def mode_summarize(args: argparse.Namespace) -> int:
    results, invocations = _paths(args)
    try:
        summary, code = summarize_run(results, invocations, os.environ.get("S5_19_R3_RUN_ID"))
    except Exception:
        private_diagnostic()
        summary, code = {"check": CHECK + "_summary", "id": "summary", "status": "error",
                         "reasons": ["summary_failed"]}, 2
    emit(summary)
    return code


# ---------------------------------------------------------------------------
# self-test of the non-GPU paths (report 22.4): run on the real machine, CPU only
# ---------------------------------------------------------------------------


def mode_selftest(_: argparse.Namespace) -> int:
    """Fabricated runs for G1 / G4 / H1 / H2 and CPU tensors for G2. Uses the REAL not_run generator
    for the stop paths. Writes only to a temporary directory and prints one JSON line per case.
    Exit 0 if every case behaves as the plan requires, else 2."""
    import tempfile
    from collections import OrderedDict

    import torch

    import s5_19_r3_harness_modules as hm

    run_id = "SELFTEST"
    os.environ["S5_19_R3_RUN_ID"] = run_id  # base_record (used by the real not_run generator) reads it
    good_hash = "1" * 64

    def line(record_id: str, status: str = "ok", **extra: Any) -> dict[str, Any]:
        kind = _kind(record_id)
        row = {**base_record(record_id, CHECK_BY_KIND[kind]), "status": status}
        if kind in ("k0", "grad", "neg", "main") and status in ("ok", "oom", "needs_review"):
            row["backbone_state_sha256"] = good_hash
        if kind in ("preflight", "k0", "main") and status in ("ok", "oom"):
            row["device_total_bytes"] = 1
        if kind in ("k0", "main") and status in ("ok", "oom"):
            row["peak_reserved_max"] = 1
        if status == "oom":
            row["oom_at"] = {"measurement": "warmup", "stage": "backward"}
        if kind == "grad" and status == "ok" and record_id.endswith(":noise"):
            row.update(noise_total=5e-5, ckpt_total_threshold=1e-4, result="match", arch=record_id.split(":")[1])
        if kind == "grad" and status == "ok" and ":ckpt:" in record_id:
            row["ckpt_total_threshold_used"] = 1e-4
        if kind == "neg" and status in ("ok", "needs_review"):
            row["inherited_threshold"] = 1e-4
        row.update(extra)
        return {k: v for k, v in row.items() if v is not _DROP}

    def grad_invocations(overrides: dict[str, tuple[str, int]] | None = None):
        overrides = overrides or {}
        invs = []
        for arch in ("C0", "P1", "P2"):
            ids = grad_ids(arch)
            status, rc = overrides.get(arch, ("ok", 0))
            rows = [line(i, "ok") for i in ids]
            if status != "ok":
                rows[-2] = line(ids[-2], status)  # the last G-ckpt line of that arch
            invs.append((ids, rows, rc))
        return invs

    def full_run() -> list[tuple[list[str], list[Any], int]]:
        invs = [(["preflight"], [line("preflight")], 0), (["k0"], [line("k0")], 0)] + grad_invocations()
        invs.append((["neg:P2:AB"], [line("neg:P2:AB")], 0))
        for i in main_ids():
            invs.append(([i], [line(i)], 0))
        return invs

    def not_run_inv(ids: list[str], reason: str, failed: list[str]):
        return (ids, not_run_records(ids, reason, failed), 0)

    def write(tmp: Path, invs) -> tuple[Path, Path]:
        results, invocations = tmp / "results.jsonl", tmp / "invocations.jsonl"
        out, inv_out, n = [], [], 0
        for ids, rows, rc in invs:
            text = [r if isinstance(r, str) else json.dumps(r) for r in rows]
            out += text
            inv_out.append(json.dumps({"label": ids[0], "expected_ids": ids, "line_start": n,
                                       "line_end": n + len(text), "exit_code": rc}))
            n += len(text)
        results.write_text("\n".join(out) + "\n", encoding="utf-8")
        invocations.write_text("\n".join(inv_out) + "\n", encoding="utf-8")
        return results, invocations

    def outcome(invs, stage: str = "pre-main") -> tuple[list[str], str, int]:
        with tempfile.TemporaryDirectory() as d:
            results, invocations = write(Path(d), invs)
            failed = gate_failures(results, invocations, stage, run_id)
            summary, code = summarize_run(results, invocations, run_id)
            return failed, summary["status"], code

    cases: list[tuple[str, bool]] = []

    def expect(name: str, ok: bool) -> None:
        cases.append((name, ok))
        emit({"check": CHECK + "_selftest", "id": f"selftest:{name}", "result": "pass" if ok else "FAIL"})

    def prefix(invs):
        return [list(x) for x in invs[:6]]  # preflight, k0, 3x grad, neg

    clean = full_run()
    failed, status, code = outcome(clean)
    expect("clean_run_ok", failed == [] and status == "ok" and code == 0)
    expect("later_ids_match_expected", later_ids() == expected_ids()[1:])

    # G1: ok lines but exit 2 / signal-like 137; extra line; needs_review with 3; main OOM with 0
    for rc in (2, 137):
        invs = prefix(clean)
        invs[2][2] = rc
        failed, status, _ = outcome([tuple(x) for x in invs])
        expect(f"G1_ok_lines_exit_{rc}", "structure_error" in failed and status == "error")
    invs = prefix(clean)
    invs[1][1] = invs[1][1] + [line("k0")]
    failed, status, _ = outcome([tuple(x) for x in invs])
    expect("G1_extra_line", "structure_error" in failed and status == "error")
    invs = prefix(clean)
    invs[1] = (["k0"], [line("k0", "needs_review")], 3)
    failed, status, _ = outcome([tuple(x) for x in invs])
    expect("G1_needs_review_exit_3", "structure_error" not in failed and "k0" in failed)
    invs = list(clean)
    oom_id = main_ids()[-1]
    invs[-1] = ([oom_id], [line(oom_id, "oom")], 0)
    failed, status, _ = outcome(invs)
    expect("G1_main_oom_exit_0", failed == [] and status == "ok")

    # H1: the real not_run generator on both stop paths -> no structure error, needs_review / 3
    invs = [(["preflight"], [line("preflight", "needs_review")], 3),
            not_run_inv(later_ids(), "gate_failed", ["preflight"])]
    failed, status, code = outcome(invs, "preflight")
    expect("H1_preflight_review_then_all_not_run", "structure_error" not in failed
           and status == "needs_review" and code == 3)
    invs = [(["preflight"], [line("preflight")], 0), (["k0"], [line("k0")], 0)] + \
        grad_invocations({"P2": ("needs_review", 3)})
    invs.append(not_run_inv(["neg:P2:AB"], "normal_control_not_passed", ["grad:P2:ckpt:AB"]))
    invs.append(not_run_inv(main_ids(), "gate_failed", ["grad:P2:ckpt:AB", "neg:P2:AB"]))
    failed, status, code = outcome(invs)
    expect("H1_gckpt_review_then_neg_and_main_not_run", "structure_error" not in failed
           and status == "needs_review" and code == 3)
    invs[2] = (grad_ids("C0"), [line(i, "error", error_code="non_finite") for i in grad_ids("C0")], 2)
    failed, status, code = outcome(invs)
    expect("H1_earlier_real_error_stays_error", status == "error" and code == 2)

    # H2: OOM by stage
    def main_with(row: dict[str, Any]):
        invs = list(clean)
        invs[-1] = ([row["id"]], [row], 0)
        return invs

    setup_oom = line(oom_id, "oom", oom_at={"measurement": "setup", "stage": "setup"})
    expect("H2_setup_oom_with_cpu_hash_ok", outcome(main_with(setup_oom))[1] == "ok")
    device_oom = line(oom_id, "oom", oom_at={"measurement": "device_init", "stage": "device_init"},
                      backbone_state_sha256=_DROP, device_total_bytes=_DROP, peak_reserved_max=_DROP)
    expect("H2_device_init_oom_without_hash_ok", outcome(main_with(device_oom))[1] == "ok")
    warm_oom_no_hash = line(oom_id, "oom", backbone_state_sha256=_DROP)
    expect("H2_warmup_oom_missing_hash_error", outcome(main_with(warm_oom_no_hash))[1] == "error")
    ok_no_hash = line(oom_id, "ok", backbone_state_sha256=_DROP)
    expect("H2_ok_missing_hash_error", outcome(main_with(ok_no_hash))[1] == "error")
    invs = prefix(clean)
    invs[1] = (["k0"], [line("k0", "oom")], 0)
    invs = [tuple(x) for x in invs] + [not_run_inv(main_ids(), "gate_failed", ["k0"])]
    failed, status, code = outcome(invs)
    expect("H2_k0_oom_blocks_main", "k0" in failed and "structure_error" not in failed
           and status == "needs_review" and code == 3)

    # G4: null, array, missing / non-string / unknown status, missing hash, run_id, broken, NaN, non-hex
    k0 = line("k0")
    bad_rows = {
        "null": "null",
        "array": "[1, 2]",
        "missing_status": json.dumps({k: v for k, v in k0.items() if k != "status"}),
        "status_is_array": json.dumps({**k0, "status": ["ok"]}),
        "unknown_status": json.dumps({**k0, "status": "great"}),
        "missing_backbone_hash": json.dumps({k: v for k, v in k0.items() if k != "backbone_state_sha256"}),
        "non_hex_backbone_hash": json.dumps({**k0, "backbone_state_sha256": "z" * 64}),
        "other_run_id": json.dumps({**k0, "run_id": "OTHER"}),
        "broken_json": "{\"id\": \"k0\", ",
        "nan_literal": json.dumps(k0)[:-1] + ", \"x\": NaN}",
    }
    for name, raw in bad_rows.items():
        invs = prefix(clean)
        invs[1][1] = [raw]
        try:
            failed, status, _ = outcome([tuple(x) for x in invs])
            expect(f"G4_{name}", "structure_error" in failed and status == "error")
        except Exception:
            expect(f"G4_{name}", False)

    # J2: threshold T, noise limit, comparisons exactly at / just above T, parameter-only failure
    f32 = lambda x: float(torch.tensor(x, dtype=torch.float32))  # exactly representable in float32
    T = hm.ckpt_total_threshold
    expect("J2_T_noise_zero_is_floor", T(0.0) == hm.T_FLOOR)
    expect("J2_T_floor_switch", T(4e-6) == hm.T_FLOOR and T(5e-6) == hm.T_FLOOR and T(6e-6) == 2 * 6e-6)
    expect("J2_T_cap", T(1e-4) == hm.T_CAP and T(9e-5) == 2 * 9e-5)
    expect("J2_noise_limit_exact_ok", hm.noise_within_limit(1e-4))
    expect("J2_noise_limit_exceeded", not hm.noise_within_limit(math.nextafter(1e-4, 1.0)))
    # The boundary is tested on the comparator's OWN computed value r, so the inclusive rule
    # (difference <= T is a match) is checked exactly, independent of rounding in r itself.
    ref1 = hm.RunRecord(1.0, [torch.ones(2, 2)], OrderedDict(w=torch.tensor([1.0, 0.0])))
    near = hm.RunRecord(1.0, [torch.ones(2, 2)], OrderedDict(w=torch.tensor([1.0, f32(1e-4)])))
    r = hm.compare_records(ref1, near, total_tol=math.inf)["grad_total_rel"]
    expect("J2_total_exactly_T_matches", hm.compare_records(ref1, near, total_tol=r)["result"] == "match")
    cmp_above = hm.compare_records(ref1, near, total_tol=math.nextafter(r, 0.0))
    expect("J2_total_above_T_mismatch", cmp_above["result"] == "mismatch" and cmp_above["reasons"] == ["grad_total"])
    big = OrderedDict(w=torch.ones(10000), v=torch.tensor([1.0]))  # tiny parameter v inside a large total
    param_only = OrderedDict(w=torch.ones(10000), v=torch.tensor([1.01]))
    cmp_p = hm.compare_records(hm.RunRecord(1.0, [], big), hm.RunRecord(1.0, [], param_only), total_tol=2e-4)
    expect("J2_parameter_only_failure", cmp_p["result"] == "mismatch" and cmp_p["reasons"] == ["grad_param"])
    sens_ref = hm.RunRecord(1.0, [torch.ones(2, 2)], OrderedDict(w=torch.randn(1000, generator=torch.Generator().manual_seed(0))))
    pert, info = hm.perturb_total(sens_ref)
    cmp_s = hm.compare_records(sens_ref, pert, total_tol=hm.T_CAP)
    expect("J2_sens_b_detected_by_total_at_cap", info["in_range"] and "grad_total" in cmp_s["reasons"])

    # J1: inheritance of P2's T into the G-neg control
    fixture = "2" * 64
    src = source_hashes()

    def noise_row(**extra: Any) -> dict[str, Any]:
        return {**line("grad:P2:noise"), "fixture_state_sha256": fixture, **extra}

    good = noise_row()
    try:
        got = inherit_threshold([good], run_id, fixture, src)
        expect("J1_inherit_valid", got["inherited_threshold"] == 1e-4 and got["inherited_noise_total"] == 5e-5)
    except Exception:
        expect("J1_inherit_valid", False)
    bad_cases = {
        "missing": [],
        "duplicated": [good, good],
        "not_passed": [noise_row(status="needs_review", result="noise_not_acceptable")],
        "other_run": [noise_row(run_id="OTHER")],
        "fixture_differs": [noise_row(fixture_state_sha256="3" * 64)],
        "source_differs": [noise_row(source_sha256={k: "4" * 64 for k in src})],
        "values_missing": [noise_row(ckpt_total_threshold=None)],
        "noise_over_limit": [noise_row(noise_total=2e-4, ckpt_total_threshold=2e-4)],
        "threshold_inconsistent": [noise_row(ckpt_total_threshold=2e-4)],
    }
    for name, rows in bad_cases.items():
        try:
            inherit_threshold(rows, run_id, fixture, src)
            expect(f"J1_inherit_{name}_stops", False)
        except hm.R3Error:
            expect(f"J1_inherit_{name}_stops", True)
        except Exception:
            expect(f"J1_inherit_{name}_stops", False)
    # schema: a passed noise / ckpt / neg line without its threshold fields is a structure error
    for name, rid, drop in (("noise_without_threshold", "grad:P2:noise", "ckpt_total_threshold"),
                            ("ckpt_without_threshold", "grad:P2:ckpt:A", "ckpt_total_threshold_used")):
        invs = prefix(clean)
        idx = 4  # grad_P2 invocation
        invs[idx][1] = [({k: v for k, v in r.items() if k != drop} if r["id"] == rid else r) for r in invs[idx][1]]
        failed, status, _ = outcome([tuple(x) for x in invs])
        expect(f"J2_schema_{name}", "structure_error" in failed and status == "error")
    invs = prefix(clean)
    invs[5] = (["neg:P2:AB"], [{k: v for k, v in line("neg:P2:AB").items() if k != "inherited_threshold"}], 0)
    failed, status, _ = outcome([tuple(x) for x in invs])
    expect("J1_schema_neg_without_inherited_threshold", "structure_error" in failed and status == "error")

    # G2: non-finite inputs are detected before comparison; finite cases keep their normal meaning
    base = hm.RunRecord(1.0, [torch.ones(4, 2)], OrderedDict(w=torch.ones(3), b=None))
    for where in ("loss", "logits", "grads"):
        for bad in (math.nan, math.inf):
            rec = hm.RunRecord(bad if where == "loss" else 1.0,
                               [torch.full((4, 2), bad)] if where == "logits" else [torch.ones(4, 2)],
                               OrderedDict(w=torch.tensor([1.0, bad, 1.0]) if where == "grads" else torch.ones(3),
                                           b=None))
            expect(f"G2_non_finite_{where}_{bad}", hm.record_non_finite(rec) == [where])
    finite_mismatch = hm.compare_records(base, hm.RunRecord(1.0, [torch.ones(4, 2)],
                                                            OrderedDict(w=torch.ones(3) * 2, b=None)))
    expect("G2_finite_mismatch_stays_mismatch", finite_mismatch["result"] == "mismatch"
           and not hm.record_non_finite(base))
    zero_ref = hm.RunRecord(1.0, [torch.ones(4, 2)], OrderedDict(w=torch.zeros(3), b=None))
    cmp = hm.compare_records(zero_ref, base)
    expect("G2_zero_reference_finite_is_mismatch_not_non_finite",
           cmp["result"] == "mismatch" and "grad_total_zero_reference" in cmp["reasons"]
           and not hm.record_non_finite(zero_ref))
    return 0 if all(ok for _, ok in cases) else 2


_DROP = object()  # selftest helper: marks a field to remove from a fabricated row


# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["preflight", "k0", "grad", "negative", "main", "not-run", "gate",
                                         "summarize", "selftest"])
    parser.add_argument("--arch", choices=["C0", "P1", "P2"])
    parser.add_argument("--case", choices=list(MAIN_CASES))
    parser.add_argument("--ckpt", choices=["none", "full", "A", "AB"])
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--ids", nargs="*", default=[])
    parser.add_argument("--reason")
    parser.add_argument("--failed-gates", nargs="*", default=[])
    parser.add_argument("--stage", choices=list(GATE_IDS))
    parser.add_argument("--results")
    parser.add_argument("--invocations")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    handlers = {"preflight": mode_preflight, "k0": mode_k0, "grad": mode_grad, "negative": mode_negative,
                "main": mode_main, "not-run": mode_not_run, "gate": mode_gate, "summarize": mode_summarize,
                "selftest": mode_selftest}
    return handlers[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
