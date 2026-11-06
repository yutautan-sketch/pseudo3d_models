"""S5-19 S19-4e-4: the guard of the entry cases (report 174 ACMP-R1). It refuses, before the read, what those cases must not reach.

What limits which path, and what is not limited:

    route                                       limited by
    Python open / os.open / scandir / listdir   audit hook here: refused before the call, recorded (parent and worker)
    h5py.File (native I/O, no audit event)      a wrapper here while active: refused before the call, recorded
    starting a process                          audit hook here: only the listed programs, no argument or cwd under a root
    the Config of a case                        outside(): every input, output, artifact and run path under the case's root
    the rules' child (`python -`)               not hooked. Its only inputs are the arguments above and the checked list
    a launcher's shell (cd, [[ -f ]])           not hooked. The interpreter is a stub, so only those shell tests run
    other native I/O of a library               NOT limited. This is no OS sandbox and is not described as one

A refusal is written to the record file before it is raised, so that a worker swallowing the exception, or ending on it, does not
lose it; a case fails on any recorded refusal. Tests of the guard use a synthetic root: real data is never opened to try it.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

REAL_ROOTS = (*(f"/mnt/data/3d_projects/{name}" for name in (
    "stage5_splits", "stage5_private_work", "pseudo3d_dataset", "stage5_runs", "stage5_evaluations")),
    "/mnt/data/3d_projects/models/Stage5/work_dirs")   # the real initial artifact


class RealReadRefused(PermissionError):
    pass


def _as_text(value: Any) -> str | None:
    if isinstance(value, (str, bytes, os.PathLike)):
        return os.fsdecode(value)
    return None    # a file descriptor or nothing: no path to judge


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


class Guard:
    def __init__(self, roots: Sequence[str] = REAL_ROOTS, *, record: str | Path | None = None, programs: Iterable[str] = (),
                 exempt_arguments: Iterable[str] = ()) -> None:
        self.roots = tuple(os.path.realpath(root) for root in roots)
        self.record = None if record is None else str(record)
        self.names: set[str] = set()
        self.paths: set[str] = set()
        for program in programs:
            self.allow(program)
        self.exempt = set(exempt_arguments)
        self.violations: list[str] = []
        self.enabled = False
        self._installed = False
        self._inside = False

    def allow(self, program: str | Path) -> None:
        text = os.fspath(program)
        (self.paths.add(os.path.realpath(text)) if os.sep in text else self.names.add(text))

    def covers(self, path: Any) -> bool:
        """Relative paths, `..` and symbolic links are resolved first; a sibling sharing a name prefix is not covered."""
        text = _as_text(path)
        if text is None:
            return False
        resolved = os.path.realpath(text)
        return any(_under(resolved, root) for root in self.roots)

    def _refuse(self, kind: str, target: Any) -> None:
        line = f"{kind} {target!r}"
        self.violations.append(line)
        if self.record is not None:
            descriptor = os.open(self.record, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(descriptor, (line + "\n").encode("utf-8", "backslashreplace"))
            finally:
                os.close(descriptor)
        raise RealReadRefused(f"{kind} refused by the test guard")

    def _audit(self, event: str, args: tuple) -> None:
        if not self.enabled or self._inside or not args:
            return
        self._inside = True
        try:
            if event in ("open", "os.scandir", "os.listdir"):
                if self.covers(args[0]):
                    self._refuse(event, args[0])
            elif event == "subprocess.Popen":
                self._check_process(*args[:3])
        finally:
            self._inside = False

    def _check_process(self, executable: Any, arguments: Any, cwd: Any) -> None:
        tokens = [arguments] if isinstance(arguments, (str, bytes, os.PathLike)) else list(arguments or [])
        program = _as_text(executable if executable is not None else (tokens[0] if tokens else None))
        if program is None or not (program in self.names or os.path.realpath(program) in self.paths):
            self._refuse("program", program)
        for token in tokens[1:]:
            if _as_text(token) not in self.exempt and self.covers(token):
                self._refuse("argument", token)
        if self.covers(cwd):
            self._refuse("cwd", cwd)

    @contextlib.contextmanager
    def active(self) -> Iterator["Guard"]:
        import h5py

        if not self._installed:
            sys.addaudithook(self._audit)
            self._installed = True
        real_file = h5py.File

        def guarded_file(name: Any, *args: Any, **kwargs: Any) -> Any:
            if self.covers(name):
                self._refuse("h5py.File", name)
            return real_file(name, *args, **kwargs)

        h5py.File = guarded_file
        self.enabled = True
        try:
            yield self
        finally:
            self.enabled = False
            h5py.File = real_file


def outside(root: str | Path, paths: Mapping[str, Any]) -> list[str]:
    """Names whose path is not under the case's root. Only the paths are compared; nothing is opened."""
    base = os.path.realpath(root)
    return [name for name, path in paths.items() if not _under(os.path.realpath(os.fspath(path)), base)]


def list_outside(root: str | Path, list_path: str | Path) -> list[str]:
    """Positions of the entries of a synthetic list that are not under the case's root."""
    lines = [line.strip() for line in Path(list_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [str(i) for i, line in enumerate(lines) if outside(root, {"entry": line})]
