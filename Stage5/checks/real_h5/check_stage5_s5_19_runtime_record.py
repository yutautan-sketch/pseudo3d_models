"""S5-19-0 R-2: runtime record before R-3 (no data, no GPU computation).

Records what a Stage 5 PointNeXt-S run would actually load, through the same
import path as the model wrapper (`_ensure_openpoints_importable` then
`from openpoints.models import build_model_from_cfg`):

* Python / torch / CUDA / cuDNN / numpy / h5py versions and torch's arch list;
* CUDA availability and device 0 properties (name, capability, total memory).
  This initializes the CUDA context only: no tensor is allocated and no kernel
  is launched;
* where `openpoints` and the `pointnet2_batch_cuda` extension resolve from,
  and whether the loaded extension binary is byte-identical to the repo build;
* the signature of `torch.utils.checkpoint.checkpoint` (introspection only,
  for J-3/R-3 planning; checkpoint behaviour itself is not exercised);
* git HEADs and tracked-change counts of Stage5, PointNeXt and OpenPoints.

No H5, checkpoint, list or other data file is opened, no model is built and no
forward is run. Paths are reported only as `repo:`/`env:` relative forms or a
bare file name. Prints one JSON document to stdout; writes nothing.
S5_19_R2_PRIVATE_DIAGNOSTIC=1 prints raw exceptions to stderr (do not share).

Exit codes: 0 = ok, 2 = error, 3 = needs_review (recorded, but a loaded
component does not match the expected repo source).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_VERSION = "1"
CHECK_NAME = "s5_19_0_r2_runtime_record"
POINTNEXT_DIR = REPO_ROOT / "external" / "PointNeXt"
OPENPOINTS_DIR = POINTNEXT_DIR / "openpoints"
REPO_BUILD_GLOB = "cpp/pointnet2_batch/build/lib*/pointnet2_batch_cuda*.so"
# Commits recorded in the S5-19-0 static audit (report section 1.2).
EXPECTED_HEADS = {
    "stage5_repo": "6cb39dc3ae2dd09818052003ada578c9dae10db5",
    "pointnext": "b7ec10fd8b9acdb1c3b18e557f0d3465eb919164",
    "openpoints": "c237b59d1f6ca65d66bb53abed19434a2aa09eee",
}


class R2Error(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _private_diagnostic() -> None:
    if os.environ.get("S5_19_R2_PRIVATE_DIAGNOSTIC") == "1":
        print("[PRIVATE DIAGNOSTIC - DO NOT SHARE]", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def masked(path: str | Path | None) -> str | None:
    """`repo:<rel>` under Stage5, `env:<rel>` under the Python prefix, else the bare name."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    for label, root in (("repo", REPO_ROOT), ("env", Path(sys.prefix).resolve())):
        try:
            return f"{label}:{resolved.relative_to(root).as_posix()}"
        except ValueError:
            continue
    return f"other:{resolved.name}"


# Stage5 code that a PointNeXt-S run executes. Docs and new check scripts may be committed
# after the audit; only a difference in these paths is a review flag.
STAGE5_CODE_PATHS = ("stage5", "train_stage5.py", "train_stage5.sh", "infer_stage5.py", "evaluate_stage5.py")


def _git(directory: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(directory), *args],
                              capture_output=True, text=True, timeout=30)
    except Exception:
        return None


def git_state(directory: Path, *, expected_head: str, code_paths: tuple[str, ...] = (".",)) -> dict[str, Any]:
    """HEAD, whether the audited commit is an ancestor, and whether code_paths differ from it.

    The diff compares the working tree with the audited commit, so it covers both later
    commits and uncommitted edits in those paths (untracked files are not included).
    """
    head = _git(directory, "rev-parse", "HEAD")
    ancestor = _git(directory, "merge-base", "--is-ancestor", expected_head, "HEAD")
    diff = _git(directory, "diff", "--quiet", expected_head, "--", *code_paths)
    return {
        "head": head.stdout.strip() if head and head.returncode == 0 else None,
        "audited_commit": expected_head,
        "audited_commit_is_ancestor": None if ancestor is None or ancestor.returncode > 1 else ancestor.returncode == 0,
        "code_paths": list(code_paths),
        "code_differs_from_audited_commit": None if diff is None or diff.returncode > 1 else diff.returncode == 1,
    }


def record_versions() -> dict[str, Any]:
    import h5py
    import numpy
    import torch

    record: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.machine(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "numpy": numpy.__version__,
        "h5py": h5py.__version__,
        "torch_location": masked(torch.__file__),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if record["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        record.update(
            {
                "torch_arch_list": torch.cuda.get_arch_list(),
                "device_count": int(torch.cuda.device_count()),
                "device0_name": props.name,
                "device0_capability": f"{props.major}.{props.minor}",
                "device0_total_memory_bytes": int(props.total_memory),
            }
        )
    return record


def record_extensions() -> dict[str, Any]:
    from stage5.models.pointnext_s_segmentor import _ensure_openpoints_importable

    _ensure_openpoints_importable()
    import openpoints
    from openpoints.models import build_model_from_cfg  # noqa: F401  -- same import as the wrapper
    from openpoints.cpp.pointnet2_batch import pointnet2_cuda

    loaded = getattr(pointnet2_cuda, "__file__", None)
    repo_builds = sorted(OPENPOINTS_DIR.glob(REPO_BUILD_GLOB))
    loaded_sha = _sha256(Path(loaded)) if loaded else None
    repo_sha = {masked(p): _sha256(p) for p in repo_builds}
    return {
        "openpoints_location": masked(getattr(openpoints, "__file__", None)),
        "openpoints_is_repo_checkout": Path(openpoints.__file__).resolve().parent == OPENPOINTS_DIR.resolve(),
        "pointnet2_batch_cuda_loaded": loaded is not None,
        "pointnet2_batch_cuda_location": masked(loaded),
        "pointnet2_batch_cuda_sha256": loaded_sha,
        "repo_build_sha256": repo_sha,
        "loaded_matches_repo_build": loaded_sha is not None and loaded_sha in repo_sha.values(),
    }


def record_checkpoint_api() -> dict[str, Any]:
    from torch.utils import checkpoint as torch_checkpoint

    signature = inspect.signature(torch_checkpoint.checkpoint)
    return {
        "parameters": [name for name in signature.parameters],
        "keyword_defaults": {
            name: repr(param.default)
            for name, param in signature.parameters.items()
            if param.default is not inspect.Parameter.empty
        },
        "has_set_checkpoint_debug_enabled": hasattr(torch_checkpoint, "set_checkpoint_debug_enabled"),
    }


def main() -> int:
    report: dict[str, Any] = {
        "check": CHECK_NAME,
        "script_version": SCRIPT_VERSION,
        "status": "error",
        "run_started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_read": "none",
        "gpu_use": "context initialization and device properties only",
    }
    exit_code = 2
    try:
        report["source_sha256"] = {
            "checks/real_h5/check_stage5_s5_19_runtime_record.py": _sha256(Path(__file__).resolve()),
            "stage5/models/pointnext_s_segmentor.py": _sha256(REPO_ROOT / "stage5/models/pointnext_s_segmentor.py"),
        }
        report["git"] = {
            "stage5_repo": git_state(REPO_ROOT, expected_head=EXPECTED_HEADS["stage5_repo"],
                                     code_paths=STAGE5_CODE_PATHS),
            # PointNeXt's own tracked tree is compared outside the openpoints submodule pointer,
            # whose drift from db31e0d to c237b59 is known and recorded in the audit.
            "pointnext": git_state(POINTNEXT_DIR, expected_head=EXPECTED_HEADS["pointnext"],
                                   code_paths=(".", ":(exclude)openpoints")),
            "openpoints": git_state(OPENPOINTS_DIR, expected_head=EXPECTED_HEADS["openpoints"]),
        }
        report["launch_env"] = {
            "CUDA_HOME_set": bool(os.environ.get("CUDA_HOME")),
            "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST"),
            "LD_LIBRARY_PATH_set": bool(os.environ.get("LD_LIBRARY_PATH")),
        }
        for key, func, code in (
            ("versions", record_versions, "torch_unavailable"),
            ("extensions", record_extensions, "openpoints_import_failed"),
            ("checkpoint_api", record_checkpoint_api, "checkpoint_api_unavailable"),
        ):
            try:
                report[key] = func()
            except Exception:
                _private_diagnostic()
                raise R2Error(code) from None

        flags: list[str] = []
        if not report["versions"]["cuda_available"]:
            flags.append("cuda_unavailable")
        for name in EXPECTED_HEADS:
            state = report["git"][name]
            if state["audited_commit_is_ancestor"] is not True:
                flags.append(f"{name}_audited_commit_not_ancestor_or_unknown")
            if state["code_differs_from_audited_commit"] is not False:
                flags.append(f"{name}_code_differs_from_audit_or_unknown")
        if not report["extensions"]["openpoints_is_repo_checkout"]:
            flags.append("openpoints_not_repo_checkout")
        if not report["extensions"]["loaded_matches_repo_build"]:
            flags.append("extension_binary_not_repo_build")
        report["review_flags"] = flags
        report["status"] = "needs_review" if flags else "ok"
        exit_code = 3 if flags else 0
    except R2Error as error:
        report["error_code"] = error.code
    except Exception:
        _private_diagnostic()
        report["error_code"] = "unexpected_failure"
    report["run_finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
