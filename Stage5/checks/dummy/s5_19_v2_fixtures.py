"""S5-19 S19-4e-3: V2 fixtures (GPU, the real PointNeXt-S, synthetic point clouds; matrix 3, stage V2).

NOT imported by any training / inference / evaluation path, and never together with FX-STUB: a V2 process
refuses to run when the V1 stub is installed (the real OpenPoints custom ops are used).

* FX-GPU-S: windows built as in the R-3 plan (version 7, section 5.3): x, y ~ U(-0.5, 0.5), z ~ U(c_w - 0.1,
  c_w + 0.1) with c_w evenly spaced in [-0.8, 0.8], intensity / confidence ~ U(0, 1), labels femur 3 % /
  background 97 %, all valid; NumPy default_rng with S_input = 20261100 + number. Asymmetric window sizes, M >= 2
  and M = 1 videos, supervised points present.
* FX-GPU-L: the R-3 maximum L (two videos of one K = 2 update group, 15 windows each: 181,628 x 1,
  163,161 x 7, 163,160 x 7), input seeds L-a = 20261104 and L-b = 20261105. Kept on the CPU and moved to the
  GPU one video at a time.
* The pointnext.* initial values come from the synthetic initial artifact of the V1 fixtures (identical for
  every preset); the new modules use their own s519-init-v1 generators. The G fixture (R-3 S_Gfix = 20261019)
  overwrites fusion.conv2 with N(0, 0.02^2) for the gradient checks only (matrix 7.2: never at a training start).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import s5_19_v1_fixtures as fx

HERE = Path(__file__).resolve().parent
FIXTURE_VERSION = "s5_19_v2_fixtures_v1"
S_INPUT = 20261100
S_GFIX = 20261019
G_FIX_STD = 0.02
FEMUR_FRACTION = 0.03
# FX-GPU-S video shapes (window point counts): asymmetric M = 3, and M = 1.
S_VIDEO = (20000, 17000, 14000)
S_SINGLE = (20000,)
# FX-GPU-L (R-3 plan 5.1, table "L"): 15 windows per video, two videos in one update group.
L_VIDEO = (181628,) + (163161,) * 7 + (163160,) * 7
L_SEEDS = (S_INPUT + 4, S_INPUT + 5)
V2_FILES = ("s5_19_v2_fixtures.py", "s5_19_v2_cases_model.py", "s5_19_v2_cases_run.py", "s5_19_v2_g_path.py",
            "check_dummy_s5_19_v2.py",
            "s5_19_v1_fixtures.py", "s5_19_v1_support.py")


def fixture_identity(verification_id: str) -> str:
    """Recipe hash: every fixture parameter is fixed in the V2 / shared V1 files."""
    files = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() if (HERE / name).is_file() else "missing"
             for name in V2_FILES}
    payload = {"fixture_version": FIXTURE_VERSION, "files": files, "verification_id": verification_id}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def require_cuda() -> torch.device:
    if fx._STUB["installed"]:
        raise RuntimeError("FX-STUB is installed in this process; V2 runs the real PointNeXt-S only")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; V2 needs the GPU")
    return torch.device("cuda")


# ---- synthetic point clouds --------------------------------------------------------------------------------


def window_arrays(n: int, seed: int, center: float) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    points = np.empty((n, 3), dtype=np.float32)
    points[:, 0] = rng.uniform(-0.5, 0.5, n)
    points[:, 1] = rng.uniform(-0.5, 0.5, n)
    points[:, 2] = rng.uniform(center - 0.1, center + 0.1, n)
    features = rng.uniform(0.0, 1.0, (n, 2)).astype(np.float32)
    labels = (rng.random(n) < FEMUR_FRACTION).astype(np.int64)
    labels[0], labels[1] = 1, 0  # both classes present
    return {"points": points, "features": features, "labels": labels}


def video_arrays(sizes: Sequence[int], seed: int) -> list[dict[str, np.ndarray]]:
    """One synthetic video on the CPU; window w uses seed * 100 + w (the video seed is S_input + number)."""
    centers = [0.0] if len(sizes) == 1 else list(np.linspace(-0.8, 0.8, len(sizes)))
    windows = [window_arrays(int(n), seed * 100 + w, float(c)) for w, (n, c) in enumerate(zip(sizes, centers))]
    digest = hashlib.sha256()
    for window in windows:
        for key in ("points", "features", "labels"):
            digest.update(window[key].tobytes())
    fx.record_content("gpu_video", f"seed{seed}_{list(sizes)}", digest.hexdigest())
    return windows


def to_device(window: Mapping[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    n = window["points"].shape[0]
    labels = torch.from_numpy(window["labels"]).to(device).unsqueeze(0)
    return {"points": torch.from_numpy(window["points"]).to(device).unsqueeze(0),
            "features": torch.from_numpy(window["features"]).to(device).unsqueeze(0),
            "labels": labels, "valid_mask": torch.ones_like(labels, dtype=torch.bool),
            "point_indices": torch.arange(n, device=device).unsqueeze(0)}


def gpu_video(sizes: Sequence[int], seed: int, device: torch.device) -> list[dict[str, Any]]:
    return [to_device(w, device) for w in video_arrays(sizes, seed)]


# ---- models ------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def artifact() -> tuple[Path, str]:
    return fx.write_init_artifact(fx.work_dir("v2_artifact") / "init_artifact.pt")


def build_gpu(preset: str, device: torch.device, *, run_seed: int = 42):
    """The preset with the synthetic initial artifact loaded strictly (as a new start), on the GPU."""
    from stage5.s519.init import state_sha256

    model = fx.build(preset, run_seed)          # records the state right after construction
    path, sha = artifact()
    fx.load_artifact(model, path, sha)
    # Report 51.3: the state the cases start from (after the strict artifact load), apart from the built state.
    fx.record_content("model_after_artifact", f"{preset}_seed{run_seed}", state_sha256(model.state_dict()))
    return model.to(device)


def set_g_fixture(model) -> None:
    """R-3 G fixture: fusion.conv2 ~ N(0, 0.02^2) from a dedicated generator (verification only)."""
    context = getattr(model, "s519_context", None)
    if context is None:
        return
    generator = torch.Generator(device="cpu").manual_seed(S_GFIX)
    with torch.no_grad():
        for tensor in (context.fusion.conv2.weight, context.fusion.conv2.bias):
            tensor.copy_((torch.randn(tensor.shape, generator=generator) * G_FIX_STD).to(tensor.device))
    from stage5.s519.init import state_sha256

    fx.record_content("model_after_g_fixture", model.preset,
                      state_sha256({k: v.detach().to("cpu") for k, v in model.state_dict().items()}))


def snapshot(model) -> dict[str, Any]:
    from stage5.s519.init import state_sha256

    state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    digest = state_sha256(state)
    fx.record_content("comparison_start_state", getattr(model, "preset", "model"), digest)  # report 51.3
    return {"state": state, "sha256": digest}


def restore(model, snap: Mapping[str, Any]) -> None:
    """Back to the saved state, and check it (R-3 7.3.1: the hash of the state before each compared run)."""
    from stage5.s519.init import state_sha256

    model.load_state_dict(snap["state"], strict=True)
    current = state_sha256({k: v.detach().to("cpu") for k, v in model.state_dict().items()})
    if current != snap["sha256"]:
        raise RuntimeError("the restored state differs from the snapshot")


def named_grads(model, prefix: str = "") -> "dict[str, torch.Tensor | None]":
    from collections import OrderedDict

    return OrderedDict((n, None if p.grad is None else p.grad.detach().to("cpu").clone())
                       for n, p in model.named_parameters() if n.startswith(prefix))


def video_pass(model, batches, *, use_checkpoint: bool, backward: bool = True) -> dict[str, Any]:
    """One video in one graph: logits, S_v / Z_v and (optionally) the S_v gradient, everything copied to the CPU."""
    from stage5.s519.loss import video_loss

    model.zero_grad(set_to_none=True)
    logits = model.forward_video(batches, use_checkpoint=use_checkpoint)
    loss = video_loss(logits, batches)
    if backward:
        loss.s_v.backward()
    out = {"logits": [t.detach().to("cpu") for t in logits], "s": loss.s_value, "z": loss.z_v,
           "grads": named_grads(model) if backward else None}
    del logits, loss
    return out


def restored_pass(model, snap, batches, *, use_checkpoint: bool) -> dict[str, Any]:
    restore(model, snap)
    return video_pass(model, batches, use_checkpoint=use_checkpoint)


def to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().to("cpu")
    if isinstance(value, Mapping):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_cpu(v) for v in value]
    return value


def memory_boundary(device: torch.device) -> dict[str, int]:
    """One sampled boundary (R-3 plan 8): device free / total, allocator reserved / allocated and the use outside
    the allocator, (total - free) - reserved."""
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    return {"free": int(free), "total": int(total), "reserved": int(reserved),
            "allocated": int(torch.cuda.memory_allocated(device)), "non_allocator": int(total - free - reserved)}


# ---- synthetic CLI runs on the GPU -------------------------------------------------------------------------


class GpuRun(fx.SyntheticRun):
    """SyntheticRun with the real backbone on the GPU (no FX-STUB); same synthetic inputs and replacements."""

    def argv(self, preset: str, seed: int, mode: str, stop: int, output_root: Path,
             verbosity: str = "quiet") -> list[str]:
        argv = super().argv(preset, seed, mode, stop, output_root, verbosity)
        argv[argv.index("--device") + 1] = "cuda"
        return argv

    def main(self, preset: str, seed: int, mode: str, stop: int, output_root: Path, *,
             verbosity: str = "quiet") -> int:
        require_cuda()
        import train_stage5_s5_19 as cli
        from stage5.s519.state import load_initial_artifact

        load = functools.partial(load_initial_artifact, expected_sha256=self.artifact_sha256)
        with fx.patched(cli, "_inputs", self.inputs), fx.patched(cli, "_input_check", self.input_check), \
                fx.patched(cli, "load_initial_artifact", load):
            return cli.main(self.argv(preset, seed, mode, stop, output_root, verbosity))


def deep_state(value: Any) -> Any:
    return copy.deepcopy(to_cpu(value))


def finite(value: float) -> bool:
    return value is not None and math.isfinite(value)
