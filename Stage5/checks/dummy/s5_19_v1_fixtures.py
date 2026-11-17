"""S5-19 S19-4e-2: V1 fixtures (CPU, synthetic only; matrix 3, stage V1; execution plan 1.4).

NOT imported by any training / inference / evaluation path. Four parts:

1. FX-STUB, the CPU stub backbone (matrix 3 "V1 = CPU synthetic, no PointNeXt body, a stub backbone"). The
   CUDA-only custom ops are NOT reimplemented on CPU (execution plan 1.4). Instead, inside this test process
   only, the two OpenPoints methods that reach them are replaced at class level:
     PointNextEncoder.forward_seg_feat -> index subsampling (the first N // 4 points per stage, the same counts
         as FPS) and fixed projections (dedicated CPU generator, never the global RNG; not registered, so no
         state key) to the stage widths 32 / 64 / 128 / 256 / 512. The stem output is scaled by a bounded
         function of the encoder's first parameter, so region A depends on a trainable parameter;
     FeaturePropogation.forward (interpolating branch) -> index upsampling instead of three_nn /
         three_interpolate, followed by the module's own convs.
   Everything else is the real code: S519Segmentor construction (OpenPoints modules, state keys, the S5-19
   context), the adapter, region A / B, fusion, decoder convs, SegHead, loss, trainer, run records. The custom
   op Functions are additionally made to raise if anything still reaches them. FX-STUB numbers are never
   PointNeXt results; V2 runs the real backbone.
2. Synthetic H5 videos in the teacher layout (point_cloud / annotation), with synthetic identities.
3. A synthetic initial artifact (pointnext.* of a deterministic build) for V-KEY-2 / new starts.
4. A synthetic training-CLI runner: train_stage5_s5_19.main with only `_inputs` (lists / split contract) and
   the initial-artifact hash replaced by synthetic values, on CPU.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

FIXTURE_VERSION = "s5_19_v1_fixtures_v1"
STUB_STAGE_CHANNELS = (32, 64, 128, 256, 512)
POINTS_PER_FRAME = 100          # 8 frames -> one window of 800 points (>= 768); 24 frames -> [0-15] and [8-23],
                                # 1600 points each (the window reaching the last frame is the last one)
SYNTHETIC_DATE = "20990101"     # synthetic identities 20990101_<6 digits>_1 (never a real video)
_STUB: dict[str, Any] = {"installed": False, "encoder_calls": 0, "fp_calls": 0}
_ORIGINAL: dict[str, Any] = {}
_PROJECTIONS: dict[tuple[int, int], torch.Tensor] = {}
# Global RNG seed of the verification process (report 47.3-R3). The runner re-seeds Python / NumPy / torch with it
# before the setup and before every case, so a backbone built by fx.build (OpenPoints draws its initial values from
# the global RNG) has the same initial state for the same recipe. The production initialisation is not changed.
VERIFICATION_SEED = 519
_CONTENT: list[dict[str, str]] = []


def seed_verification_rng(seed: int = VERIFICATION_SEED) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def reset_content() -> None:
    _CONTENT.clear()


def record_content(kind: str, name: str, digest: str) -> None:
    _CONTENT.append({"kind": kind, "name": name, "sha256": digest})


def content_record() -> dict[str, Any]:
    """What was actually built / written (initial states, H5 values), apart from the recipe hash."""
    combined = hashlib.sha256(json.dumps(_CONTENT, sort_keys=True).encode("utf-8")).hexdigest()
    return {"entries": len(_CONTENT), "sha256": combined, "items": list(_CONTENT)}


def _arrays_sha256(arrays: Mapping[str, np.ndarray], attrs: Mapping[str, Any]) -> str:
    """H5 content without h5py's creation metadata: every dataset's name, dtype, shape and bytes, plus attributes."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}\0{array.dtype.str}\0{list(array.shape)}\0".encode("utf-8"))
        digest.update(array.tobytes())
    digest.update(json.dumps({k: str(v) for k, v in attrs.items()}, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


V1_FILES = ("s5_19_v1_fixtures.py", "s5_19_v1_support.py", "s5_19_v1_cases_model.py", "s5_19_v1_cases_train.py",
            "s5_19_v1_cases_eval.py", "check_dummy_s5_19_v1.py")


def fixture_identity(verification_id: str) -> str:
    """Every fixture parameter is fixed in the V1 files, so their hashes plus the ID name the fixture (the H5
    bytes themselves are not hashed: h5py writes creation metadata)."""
    files = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() if (HERE / name).is_file() else "missing"
             for name in V1_FILES}
    payload = {"fixture_version": FIXTURE_VERSION, "files": files, "verification_id": verification_id}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ---- 1. FX-STUB -------------------------------------------------------------------------------------------------


def _projection(c_in: int, c_out: int, like: torch.Tensor) -> torch.Tensor:
    key = (c_in, c_out)
    if key not in _PROJECTIONS:
        generator = torch.Generator(device="cpu").manual_seed(7919 * c_in + c_out)
        _PROJECTIONS[key] = torch.randn(c_out, c_in, generator=generator, dtype=torch.float64) / math.sqrt(c_in)
    return _PROJECTIONS[key].to(device=like.device, dtype=like.dtype)


def _stub_forward_seg_feat(self, p0, f0=None):
    """Same list layout as PointNextEncoder.forward_seg_feat: p / f of length 6, p[1] is p[0] (the stem keeps the
    input positions), N // 4 points per SA stage."""
    _STUB["encoder_calls"] += 1
    if hasattr(p0, "keys"):
        p0, f0 = p0["pos"], p0.get("x", None)
    if f0 is None:
        f0 = p0.clone().transpose(1, 2).contiguous()
    x = torch.cat([p0.transpose(1, 2), f0], dim=1)
    anchor = next(self.parameters())
    scale = 1.0 + 0.01 * torch.tanh(anchor.mean())
    stem = torch.tanh(torch.einsum("oc,bcn->bon", _projection(x.shape[1], STUB_STAGE_CHANNELS[0], x), x)) * scale
    p, f = [p0, p0], [f0, stem]
    for channels in STUB_STAGE_CHANNELS[1:]:
        keep = p[-1].shape[1] // 4
        p.append(p[-1][:, :keep].contiguous())
        previous = f[-1][:, :, :keep]
        f.append(torch.tanh(torch.einsum("oc,bcn->bon", _projection(previous.shape[1], channels, previous),
                                         previous)))
    return p, f


def _stub_fp_forward(self, pf1, pf2=None):
    if pf2 is None:
        return _ORIGINAL["fp_forward"](self, pf1, pf2)
    _STUB["fp_calls"] += 1
    p1, f1 = pf1
    p2, f2 = pf2
    n1, n2 = p1.shape[1], p2.shape[1]
    index = torch.div(torch.arange(n1, device=f2.device) * n2, n1, rounding_mode="floor")
    up = f2.index_select(2, index)
    return self.convs(torch.cat((f1, up), dim=1) if f1 is not None else up)


def _custom_op_reached(*_args, **_kwargs):
    raise RuntimeError("FX-STUB: an OpenPoints CUDA custom op was reached; the stub does not cover this path")


def install_stub_backbone() -> dict[str, Any]:
    """Idempotent, this process only. Returns the record written into every FX-STUB result."""
    if not _STUB["installed"]:
        from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable

        _ensure_openpoints_importable()
        from openpoints.models.backbone.pointnext import FeaturePropogation, PointNextEncoder
        from openpoints.models.layers import group, subsample, upsampling

        _ORIGINAL["encoder"] = PointNextEncoder.forward_seg_feat
        _ORIGINAL["fp_forward"] = FeaturePropogation.forward
        PointNextEncoder.forward_seg_feat = _stub_forward_seg_feat
        FeaturePropogation.forward = _stub_fp_forward
        for owner, names in ((subsample, ("FurthestPointSampling", "GatherOperation")),
                             (group, ("GroupingOperation", "GatherOperation", "BallQuery")),
                             (upsampling, ("ThreeNN", "ThreeInterpolate"))):
            for name in names:
                setattr(getattr(owner, name), "forward", staticmethod(_custom_op_reached))
        _STUB["installed"] = True
    return stub_record()


def stub_record() -> dict[str, Any]:
    return {"fixture": "FX-STUB", "installed": bool(_STUB["installed"]),
            "replaced": ["PointNextEncoder.forward_seg_feat", "FeaturePropogation.forward (interpolating branch)"],
            "custom_ops": "raise if reached (not reimplemented on CPU)",
            "real": "S519Segmentor construction, state keys, context, adapter, decoder convs, SegHead, loss, trainer"}


def stub_calls() -> dict[str, int]:
    return {"encoder_calls": int(_STUB["encoder_calls"]), "fp_calls": int(_STUB["fp_calls"])}


# ---- 2. synthetic H5 videos -----------------------------------------------------------------------------------


def identity(k: int) -> str:
    return f"{SYNTHETIC_DATE}_{k:06d}_1"


def write_h5(path: Path, *, frames: int, seed: int, labels: str = "mixed", points_per_frame: int = POINTS_PER_FRAME,
             nan_feature: bool = False, name: str | None = None) -> Path:
    """Teacher layout. labels: mixed / unsupervised (all -1) / negative (all 0) / positive (all 1). frames = 0 is a
    video without any point (M = 0)."""
    import h5py

    rng = np.random.default_rng(seed)
    n = frames * points_per_frame
    frame_order = np.repeat(np.arange(frames, dtype=np.int32), points_per_frame)
    if labels == "mixed":
        values = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=n, p=[0.1, 0.6, 0.3])
        if n >= 2:
            values[0], values[1] = 1, 0  # both classes present
    elif labels in ("unsupervised", "negative", "positive"):
        values = np.full(n, {"unsupervised": -1, "negative": 0, "positive": 1}[labels], dtype=np.int8)
    else:
        raise ValueError(f"labels {labels!r}")
    confidence = rng.random(n).astype(np.float32)
    if nan_feature and n:
        confidence[0] = np.nan
    arrays = {"point_cloud/points": rng.normal(size=(n, 3)).astype(np.float32),
              "point_cloud/intensity": rng.integers(0, 256, size=n, dtype=np.uint8),
              "point_cloud/alpha": rng.integers(0, 256, size=n, dtype=np.uint8),
              "point_cloud/confidence": confidence, "point_cloud/frame_order": frame_order,
              "point_cloud/pixel_xy": rng.integers(0, 256, size=(n, 2)).astype(np.float32),
              "annotation/point_label": values, "annotation/valid_mask": values != -1}
    attrs = {"video_name": name or path.name.split("_s519", 1)[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(attrs)
        for key, value in arrays.items():
            handle.create_dataset(key, data=value)
    record_content("h5", path.name, _arrays_sha256(arrays, attrs))
    return path


def write_videos(root: Path, specs: Sequence[tuple[int, str]], *, first: int = 1, seed: int = 0,
                 nan_video: int | None = None) -> list[Path]:
    """specs: (frames, labels) per video, in Dataset (index) order."""
    paths = []
    for offset, (frames, labels) in enumerate(specs):
        k = first + offset
        paths.append(write_h5(Path(root) / f"{identity(k)}_s519_v1.h5", frames=frames, seed=seed * 1000 + k,
                              labels=labels, nan_feature=(nan_video == offset)))
    return paths


def dataset(paths: Sequence[Path]):
    from stage5.s519.video_data import make_s519_dataset

    return make_s519_dataset([str(p) for p in paths])


def epoch_order(run_seed: int, num_videos: int, epoch: int) -> list[int]:
    """The s519-sampler-v1 order (depends only on seed, epoch and the video count)."""
    from stage5.s519.video_data import VideoEpochSampler

    return VideoEpochSampler(run_seed=run_seed, num_videos=num_videos, index_fingerprint="0" * 64).order(epoch)


def window_batch(n: int, *, seed: int, dtype: torch.dtype = torch.float32, labels: str = "mixed") -> dict[str, Any]:
    """One window as forward_video takes it ([1, N, 3] / [1, N, 2]) with labels / valid_mask for the loss."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = torch.randn(1, n, 3, generator=generator, dtype=torch.float64).to(dtype)
    features = torch.rand(1, n, 2, generator=generator, dtype=torch.float64).to(dtype)
    if labels == "mixed":
        y = torch.randint(-1, 2, (1, n), generator=generator)
        y[0, 0], y[0, 1] = 1, 0
    else:
        y = torch.full((1, n), {"unsupervised": -1, "negative": 0, "positive": 1}[labels], dtype=torch.int64)
    return {"points": points, "features": features, "labels": y.long(), "valid_mask": y != -1,
            "point_indices": torch.arange(n).unsqueeze(0)}


def set_nonzero_fusion(model: torch.nn.Module, *, seed: int = 0, scale: float = 0.05) -> None:
    """Verification only (matrix 7.2: never at a training start): a non-zero fusion conv2, so the context reaches
    the logits. Dedicated generator; the global RNG is not consumed."""
    context = getattr(model, "s519_context", None)
    if context is None:
        return
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for tensor in (context.fusion.conv2.weight, context.fusion.conv2.bias):
            tensor.copy_(torch.randn(tensor.shape, generator=generator, dtype=torch.float64).to(tensor.dtype) * scale)


# ---- 3. models and the synthetic initial artifact ----------------------------------------------------------


def build(preset: str, run_seed: int = 42):
    from stage5.s519.init import state_sha256
    from stage5.s519.model import build_initial_model

    model = build_initial_model(preset, run_seed)
    record_content("model_initial_state", f"{preset}_seed{run_seed}", state_sha256(model.state_dict()))
    return model


def write_init_artifact(path: Path, *, extra: Mapping[str, Any] | None = None,
                        transform=None) -> tuple[Path, str]:
    """pointnext.* of a C0 build made under a fixed global seed (restored afterwards). `transform(state)` may
    change the state (negative fixtures); `extra` adds top-level metadata entries."""
    from stage5.s519.model import BACKBONE_KWARGS
    from stage5.models.pointnext_s_segmentor import PointNeXtSSegmentor
    from stage5.utils.split_identity import file_sha256

    saved = torch.get_rng_state()
    try:
        torch.manual_seed(20991231)
        reference = PointNeXtSSegmentor(**BACKBONE_KWARGS)
    finally:
        torch.set_rng_state(saved)
    state = {f"pointnext.{key}": value.detach().clone() for key, value in reference.pointnext.state_dict().items()}
    if transform is not None:
        state = transform(state)
    from stage5.s519.init import state_sha256

    record_content("init_artifact_state", Path(path).name, state_sha256(state))
    payload: dict[str, Any] = {"model": state}
    payload.update(extra or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path, file_sha256(path)


def load_artifact(model, path: Path, sha256: str) -> dict[str, Any]:
    from stage5.s519.state import load_initial_artifact

    return load_initial_artifact(model, path, expected_sha256=sha256)


def make_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    """AdamW exactly as the training contract fixes it (the CLI's _make_optimizer)."""
    from stage5.s519.config import fixed_training_contract

    settings = fixed_training_contract()["optimizer"]
    return torch.optim.AdamW(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]),
                             eps=settings["eps"], weight_decay=settings["weight_decay"], amsgrad=settings["amsgrad"])


def training_setup(preset: str, specs: Sequence[tuple[int, str]], *, run_seed: int = 42, root: Path | None = None,
                   nan_video: int | None = None, model=None) -> dict[str, Any]:
    """Model (FX-STUB), contract AdamW, Dataset, VideoIndex and sampler over synthetic videos."""
    from stage5.evaluation import roles
    from stage5.s519.video_data import VideoEpochSampler, VideoIndex, ordered_index_fingerprint

    install_stub_backbone()
    root = root or work_dir("train")
    paths = write_videos(root, specs, nan_video=nan_video)
    data = dataset(paths)
    index = VideoIndex(data)
    model = model if model is not None else build(preset, run_seed)
    sampler = VideoEpochSampler(run_seed=run_seed, num_videos=len(index), index_fingerprint=ordered_index_fingerprint(
        roles.list_identities(paths, label="train_core")))
    return {"model": model, "optimizer": make_optimizer(model), "dataset": data, "index": index, "sampler": sampler,
            "paths": paths, "root": root}


def state_items(model: torch.nn.Module, prefix: str = "") -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(prefix)}


def states_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    if list(a) != list(b):
        return False
    for key in a:
        x, y = a[key], b[key]
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (torch.is_tensor(x) and torch.is_tensor(y)) or x.shape != y.shape or x.dtype != y.dtype \
                    or not torch.equal(x, y):
                return False
        elif isinstance(x, Mapping) and isinstance(y, Mapping):
            if not states_equal(x, y):
                return False
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y) or not states_equal(dict(enumerate(x)), dict(enumerate(y))):
                return False
        elif x != y:
            return False
    return True


# ---- 4. synthetic training-CLI runs -----------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def patched(owner: Any, name: str, value: Any) -> Iterator[None]:
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


class SyntheticRun:
    """Synthetic train_core / validation / sanity videos, list files, an initial artifact and a CLI launcher.

    train_core: one M = 1 video and one M = 2 video (both supervised); validation: one M = 2 video; sanity: the
    M = 1 train video. The split contract, the role allow-lists, the input_check record and the fixed artifact hash
    are the only parts replaced (train_stage5_s5_19._inputs, ._input_check and the expected artifact hash); they are
    V3 / real-data concerns. The comparison with earlier attempts (check B) is not replaced: every attempt carries
    the same synthetic values of the new contract."""

    def __init__(self, root: Path, *, train_specs: Sequence[tuple[int, str]] = ((8, "mixed"), (24, "mixed")),
                 val_specs: Sequence[tuple[int, str]] = ((24, "mixed"),)) -> None:
        self.root = Path(root)
        data = self.root / "data"
        self.train = write_videos(data / "train", train_specs, first=1)
        self.val = write_videos(data / "val", val_specs, first=101)
        self.sanity = self.train[:1]
        self.lists = {}
        for name, paths in (("train", self.train), ("val", self.val), ("sanity", self.sanity)):
            target = data / f"{name}.txt"
            target.write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
            self.lists[name] = target
        self.artifact, self.artifact_sha256 = write_init_artifact(data / "init_artifact.pt")

    def inputs(self, _args=None) -> dict[str, Any]:
        from stage5.evaluation import roles
        from stage5.s519.video_data import ordered_index_fingerprint
        from stage5.utils.split_identity import file_sha256

        return {
            "train_paths": list(self.train), "val_paths": list(self.val), "sanity_paths": list(self.sanity),
            "split_manifest": "synthetic_s5_19_v1", "split_manifest_sha256": _sha("s5_19_v1 split manifest"),
            "train_identity_sha256": _sha("s5_19_v1 train_core"),
            "validation_identity_sha256": _sha("s5_19_v1 validation"),
            "sanity_list_sha256": file_sha256(self.lists["sanity"]),
            "base_index_fingerprint": ordered_index_fingerprint(roles.list_identities(self.train, label="train_core")),
        }

    def input_check(self, _args=None, _inputs=None) -> dict[str, Any]:
        return {"record_sha256": _sha("s5_19 synthetic input_check record"),
                "input_content_fingerprint": _sha("s5_19 synthetic input content"),
                "pins_sha256": _sha("s5_19 synthetic pins"), "recompute_seconds": 0.0}

    def argv(self, preset: str, seed: int, mode: str, stop: int, output_root: Path,
             verbosity: str = "quiet") -> list[str]:
        return ["--preset", preset, "--seed", str(seed), "--mode", mode, "--stop_after_epoch", str(stop),
                "--recompute", "m1",
                "--output_root", str(output_root), "--train_list", str(self.lists["train"]),
                "--val_list", str(self.lists["val"]), "--sanity_list", str(self.lists["sanity"]),
                "--split_manifest", "synthetic_s5_19_v1", "--init_artifact", str(self.artifact),
                "--input_check_record", str(self.root / "data" / "synthetic_input_check_not_read.json"),
                "--approved_pins_sha256", _sha("s5_19 synthetic pins"),
                "--device", "cpu", "--verbosity", verbosity]

    def main(self, preset: str, seed: int, mode: str, stop: int, output_root: Path, *,
             verbosity: str = "quiet") -> int:
        install_stub_backbone()
        import train_stage5_s5_19 as cli
        from stage5.s519.state import load_initial_artifact

        load = functools.partial(load_initial_artifact, expected_sha256=self.artifact_sha256)
        with patched(cli, "_inputs", self.inputs), patched(cli, "_input_check", self.input_check), \
                patched(cli, "load_initial_artifact", load):
            return cli.main(self.argv(preset, seed, mode, stop, output_root, verbosity))

    def identity(self, preset: str, seed: int, output_root: Path) -> dict[str, Any]:
        from stage5.s519.run_state import logical_run_id

        run_json = Path(output_root) / logical_run_id(preset, seed) / "run.json"
        info = json.loads(run_json.read_text(encoding="utf-8"))
        return {key: info[key] for key in ("logical_run_id", "preset", "run_seed", "active_sha256",
                                           "training_contract_sha256", "split_manifest_sha256")}


def run_dir(output_root: Path, preset: str, seed: int):
    from stage5.s519.run_state import RunDirectory, logical_run_id

    return RunDirectory(Path(output_root) / logical_run_id(preset, seed))


def copy_run(source: Path, target: Path) -> Path:
    """Copy a run directory; checkpoints (never rewritten) are hard links, every other file is copied (the ledger
    and retention log are appended to, pointers are replaced)."""
    def copy(src: str, dst: str) -> None:
        if src.endswith("checkpoint.pt"):
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)

    shutil.copytree(source, target, copy_function=copy)
    return target


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def work_dir(name: str) -> Path:
    """A fresh directory under S5_19_VERIFY_WORK (the run directory's work/), else under the system temp dir."""
    import tempfile

    base = os.environ.get("S5_19_VERIFY_WORK")
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{name}_", dir=base or None))
