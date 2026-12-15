"""Where a run was measured: the git commit of the code that ran.

The grader version (:func:`.gate.grader_version`) pins only the code
that grades. The code that *produced* the runs (the loop, the tools,
the model adapter) is pinned by the commit recorded with every result
and baseline, read from git at run time.
"""


from __future__ import annotations

import subprocess
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent.parent


def _git(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(directory), *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def git_state(directory: Path | None = None) -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` of the checkout the package was imported from.

    ``commit`` is ``git rev-parse HEAD``; ``dirty`` is True when
    ``git status --porcelain`` lists anything (modified, staged or
    untracked files). Both are None when the code does not run from a
    git checkout: an installed wheel, git missing, or a package
    directory that the enclosing repository does not track (a virtual
    environment inside some other repository).
    """
    where = _PACKAGE_DIR if directory is None else directory
    try:
        head = _git(where, "rev-parse", "HEAD")
        if head.returncode != 0:
            return None, None
        tracked = _git(where, "ls-files", "--error-unmatch", "--", ".")
        if tracked.returncode != 0:
            return None, None
        status = _git(where, "status", "--porcelain")
        if status.returncode != 0:
            return head.stdout.strip(), None
    except (OSError, subprocess.SubprocessError):
        return None, None
    return head.stdout.strip(), bool(status.stdout.strip())
