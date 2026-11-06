"""S5-19 S19-4e-4: what the real-data checks (input_check, V3) share: the parent process's limits and its shared output.

Report 157 R3 / R4, 159.3. Real data is only touched in a child process. The child's stdout and stderr go to the private
directory, and only the parent writes the shared directory, each value checked against an enumerated schema first.

Limits, and what they mean (report 159.3-2):
  - walltime: the time budget for treating a stage as successful. A monitor in the parent stops the child's process group at
    the limit, and a child that ended after the limit is walltime_exceeded even if it exited 0 (report 161 E4-R4). The grace
    period and the reaping of a stop are not part of the budget: they can only make a stop take longer, never a success.
  - private output, per file: RLIMIT_FSIZE in the child. Python ignores SIGXFSZ, so a child sees EFBIG; both are classified.
  - private output, directory total: polled by the parent, so the total can pass the limit for up to one poll interval.
    There is no guarantee that it never exceeds the limit by a byte.
  - shared output: the parent checks the total BEFORE each write and refuses. RESERVE_BYTES stay free for the fixed error,
    which is the only write allowed to use them.

Stdlib only; imports neither torch nor h5py.
"""

from __future__ import annotations

import datetime as dt
import errno
import json
import os
import re
import resource
import signal
import subprocess
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

RESERVE_BYTES = 4096
POLL_SECONDS = 2.0
TERM_GRACE_SECONDS = 10.0

# Every code that can reach the shared side. An exception text never does.
FAILURE_CODES = frozenset({
    # supervision
    "walltime_exceeded", "private_output_limit_exceeded", "private_file_limit_exceeded",
    "shared_output_limit_exceeded", "shared_schema_violation", "gpu_oom", "cuda_unavailable", "child_start_failed",
    "child_failed", "parent_failed",
    # contract and pins (nothing is opened before these pass)
    "contract_unresolved", "sealed_or_unidentified_input", "role_identity_mismatch", "input_set_mismatch",
    "list_unreadable", "pins_invalid",
    # input_check
    "forbidden_environment", "teacher_defaults_changed", "teacher_rules_mismatch", "teacher_expected_missing",
    "teacher_expected_mismatch", "input_unreadable", "teacher_rules_failed", "input_changed_during_check",
    "record_exists", "record_not_finalizable", "record_finalize_failed", "record_retract_failed",
    # V3
    "selftest_failed", "gate_failed", "state_mismatch", "selection_failed", "sum_m_mismatch",
    "selection_record_changed", "provenance_rejected", "checkpoint_rejected", "s5_19_checkpoint_refused",
    "checkpoint_config_mismatch", "h5_unreadable", "earlier_stage_failed",
})


class RealCheckError(Exception):
    """A stop reported by its fixed code only; the cause stays in the private directory."""

    def __init__(self, code: str) -> None:
        if code not in FAILURE_CODES:
            raise ValueError(f"unknown failure code {code!r}")
        super().__init__(code)
        self.code = code


_now = time.monotonic  # a name of its own, so that a self-check can decide what the clock says


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def directory_bytes(root: Path) -> int:
    total = 0
    for base, _dirs, names in os.walk(root):
        for name in names:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


def _largest_file(root: Path) -> int:
    largest = 0
    for base, _dirs, names in os.walk(root):
        for name in names:
            try:
                largest = max(largest, os.lstat(os.path.join(base, name)).st_size)
            except OSError:
                pass
    return largest


# ---- the child ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    walltime_seconds: float
    private_bytes: int
    poll_seconds: float = POLL_SECONDS
    term_grace_seconds: float = TERM_GRACE_SECONDS


@dataclass(frozen=True)
class ChildResult:
    code: str | None      # None = the child finished and reported success
    seconds: float
    result: dict[str, Any] | None   # the child's outcome; private until the parent has checked it against a schema


def outcome_path(private_dir: Path) -> Path:
    return Path(private_dir) / "outcome_DO_NOT_SHARE.json"


def write_outcome(private_dir: Path, *, code: str | None, result: Mapping[str, Any] | None) -> None:
    """Atomic: the parent never reads a half-written outcome, and partial results survive a later failure."""
    target = outcome_path(private_dir)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"code": code, "result": dict(result or {})}, allow_nan=False), encoding="utf-8")
    os.replace(temporary, target)


def worker_guard(private_dir: Path, work: Callable[[], Mapping[str, Any]]) -> int:
    """Runs one stage in the child. The traceback goes to stderr, which is private; the outcome carries a code."""
    code = "child_failed"
    try:
        write_outcome(private_dir, code=None, result=work())
        return 0
    except RealCheckError as error:
        code = error.code
    except BaseException as error:  # noqa: BLE001 - classified, never shown
        traceback.print_exc()
        if type(error).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(error):
            code = "gpu_oom"
        elif isinstance(error, OSError) and error.errno == errno.EFBIG:
            code = "private_file_limit_exceeded"
    try:
        previous = json.loads(outcome_path(private_dir).read_text(encoding="utf-8")).get("result")
    except (OSError, ValueError):
        previous = None
    try:
        write_outcome(private_dir, code=code, result=previous if isinstance(previous, dict) else None)
    except OSError:
        pass
    return 3


def _stop_group(process: subprocess.Popen, grace: float) -> None:
    """SIGTERM, a grace period, SIGKILL; then the child is reaped and nothing of its group remains."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def run_child(argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, private_dir: Path, limits: Limits,
              expect_outcome: bool = True) -> ChildResult:
    """One stage in its own process group. No retry here or in any caller. With expect_outcome=False the child is a
    plain program judged by its exit code (the self-check), not a stage writing an outcome."""
    private_dir = Path(private_dir)
    private_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    start = _now()

    def in_child() -> None:
        os.umask(0o077)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.private_bytes, limits.private_bytes))

    stopped_for: str | None = None
    try:
        with (private_dir / "stdout_DO_NOT_SHARE.txt").open("wb") as out, \
                (private_dir / "stderr_DO_NOT_SHARE.txt").open("wb") as err:
            process = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=dict(env),
                                       cwd=str(cwd), start_new_session=True, preexec_fn=in_child)
    except (OSError, subprocess.SubprocessError):
        return ChildResult("child_start_failed", _now() - start, None)
    while True:
        remaining = limits.walltime_seconds - (_now() - start)
        try:
            process.wait(timeout=max(0.0, min(limits.poll_seconds, remaining)))
            if _now() - start > limits.walltime_seconds:  # it ended, but after the budget: not a success
                stopped_for = "walltime_exceeded"
            break
        except subprocess.TimeoutExpired:
            pass
        if _now() - start >= limits.walltime_seconds:
            stopped_for = "walltime_exceeded"
        elif directory_bytes(private_dir) > limits.private_bytes:
            stopped_for = "private_output_limit_exceeded"
        if stopped_for:
            _stop_group(process, limits.term_grace_seconds)
            break
    if process.poll() is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)  # anything the child left behind in its group
        except (ProcessLookupError, PermissionError):
            pass
    seconds = _now() - start
    reported: Any = None
    result: dict[str, Any] | None = None
    if expect_outcome:
        try:
            outcome = json.loads(outcome_path(private_dir).read_text(encoding="utf-8"))
            reported, result = outcome.get("code"), outcome.get("result")
            result = result if isinstance(result, dict) else None
        except (OSError, ValueError, AttributeError):
            reported, result = "child_failed", None
    if stopped_for is not None:
        return ChildResult(stopped_for, seconds, result)
    if process.returncode == -signal.SIGXFSZ or _largest_file(private_dir) >= limits.private_bytes:
        return ChildResult("private_file_limit_exceeded", seconds, result)
    if directory_bytes(private_dir) > limits.private_bytes:
        return ChildResult("private_output_limit_exceeded", seconds, result)
    if process.returncode != 0 and reported is None:
        return ChildResult("child_failed", seconds, result)
    if reported is not None and reported not in FAILURE_CODES:
        return ChildResult("child_failed", seconds, result)
    return ChildResult(reported, seconds, result)


def child_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Only the variables a launcher passes through env -i; nothing can redirect an input or a rule by environment."""
    names = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "CUDA_VISIBLE_DEVICES",
             "LD_LIBRARY_PATH", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "CONDA_PREFIX")
    env = {name: os.environ[name] for name in names if name in os.environ}
    env.update(extra or {})
    return env


# ---- the shared side ---------------------------------------------------------------------------------------------

# A schema is a function from a value to bool. There is no free-text validator: every string is a hash, a member of an
# enumeration, or matches a pattern that cannot hold a path or a video identity.


def sha256_value(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def boolean(value: Any) -> bool:
    return value is True or value is False


def integer(low: int, high: int) -> Callable[[Any], bool]:
    return lambda value: type(value) is int and low <= value <= high


def number(low: float, high: float) -> Callable[[Any], bool]:
    def check(value: Any) -> bool:
        return type(value) in (int, float) and low <= value <= high  # NaN fails both comparisons
    return check


def member(*allowed: Any) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, (str, type(None), bool, int)) and value in allowed


def member_of(allowed: frozenset[str] | set[str]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, str) and value in allowed


def pattern(regex: str) -> Callable[[Any], bool]:
    compiled = re.compile(regex)
    return lambda value: isinstance(value, str) and compiled.fullmatch(value) is not None


def maybe(check: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: value is None or check(value)


def list_of(check: Callable[[Any], bool], *, max_items: int) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, list) and len(value) <= max_items and all(check(v) for v in value)


def fields(required: Mapping[str, Callable[[Any], bool]]) -> Callable[[Any], bool]:
    """An object with exactly these keys: an unlisted key is a violation, however harmless it looks."""
    def check(value: Any) -> bool:
        return isinstance(value, dict) and set(value) == set(required) and all(c(value[k]) for k, c in required.items())
    return check


def mapping_of(keys: Sequence[str] | frozenset[str], check: Callable[[Any], bool]) -> Callable[[Any], bool]:
    """An object whose keys come from the enumeration."""
    allowed = set(keys)
    return lambda value: isinstance(value, dict) and set(value) <= allowed and all(check(v) for v in value.values())


UTC_RUN_ID = pattern(r"[0-9]{8}T[0-9]{6}Z")
GIT_HEAD = maybe(pattern(r"[0-9a-f]{7,64}"))
VERSION = maybe(pattern(r"[0-9A-Za-z.+_-]{1,40}"))
GPU_NAME = maybe(pattern(r"[0-9A-Za-z ._-]{1,80}"))
FAILURE_CODE = maybe(member_of(FAILURE_CODES))
FAILURE_SCHEMA = fields({"schema": member("s5_19_real_failure_v1"), "code": member_of(FAILURE_CODES)})


class SharedWriter:
    """The only writer of a shared directory. Refused content is not written, not even in part."""

    def __init__(self, root: Path, limit_bytes: int) -> None:
        self.root = Path(root)
        self.limit = int(limit_bytes)
        self.root.mkdir(parents=True, exist_ok=False)

    def _used(self) -> int:
        return directory_bytes(self.root)

    def _encode(self, value: Any, schema: Callable[[Any], bool]) -> bytes:
        if not schema(value):
            raise RealCheckError("shared_schema_violation")
        try:
            return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        except (TypeError, ValueError):
            raise RealCheckError("shared_schema_violation") from None

    def _make_room(self, data: bytes) -> None:
        if self._used() + len(data) > self.limit - RESERVE_BYTES:
            raise RealCheckError("shared_output_limit_exceeded")

    def prepare(self, value: Any, schema: Callable[[Any], bool]) -> bytes:
        """The schema and the room are checked and nothing is written yet, for a caller with one more step to take."""
        data = self._encode(value, schema)
        self._make_room(data)
        return data

    def commit(self, name: str, data: bytes) -> Path:
        target = self.root / name
        with target.open("xb") as handle:
            handle.write(data)
        return target

    def write_json(self, name: str, value: Any, schema: Callable[[Any], bool]) -> Path:
        return self.commit(name, self.prepare(value, schema))

    def append_line(self, name: str, value: Any, schema: Callable[[Any], bool]) -> None:
        data = self._encode(value, schema)
        self._make_room(data)
        with (self.root / name).open("ab") as handle:
            handle.write(data)

    def touch(self, name: str) -> Path:
        target = self.root / name
        target.touch(exist_ok=False)
        return target

    def write_failure(self, code: str) -> None:
        """The fixed error, in the reserved space. If even that cannot be written, the exit code is the only trace."""
        if code not in FAILURE_CODES:
            code = "parent_failed"
        try:
            with (self.root / "failure.json").open("xb") as handle:
                handle.write((json.dumps({"schema": "s5_19_real_failure_v1", "code": code}) + "\n").encode("utf-8"))
        except OSError:
            pass

    def seal(self) -> None:
        for path in self.root.iterdir():
            if path.is_file():
                path.chmod(path.stat().st_mode & 0o555)


def progress(stage: str, message: str) -> None:
    """The terminal carries fixed progress lines only; `message` is a fixed word or a fixed code."""
    print(f"[{stage}] {message}", flush=True)
