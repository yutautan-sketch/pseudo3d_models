"""S5-19 report 185.5 (1): bind a draft's synthetic self-check result to the source it ran on.

loaded_sources() is called after every case has run. It hashes each Python file that this process imported from Stage5,
except Stage5/external (the backbone, recorded apart by J-1). A file used only by a child process, a shell script that the
check does not execute, or a file opened as data is not covered; the caller states such limits next to the result.

Limits (report 195.2): this is the module list of the process when it is called, and the files as they are on disk then.
It does not show that no file changed while the cases ran, and a module removed from sys.modules before the call is not in
it. Sources are not edited while a check runs. A worker that calls it itself and passes the result on (the prepare check's
entry workers) covers its own process the same way, and no more.
Stdlib only.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

STAGE5 = Path(__file__).resolve().parents[2]


def loaded_sources() -> dict[str, str]:
    external = STAGE5 / "external"
    files = set()
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        path = Path(name).resolve()
        if path.suffix == ".py" and path.is_file() and path.is_relative_to(STAGE5) and not path.is_relative_to(external):
            files.add(path)
    return {path.relative_to(STAGE5).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
