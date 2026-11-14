"""Which files changed in a folder that is not a git repository.

The assign record names the files a helper changed by comparing two snapshots
of the tree. In a git repository those are commits (history.checkpoint);
anywhere else they are this: each file's size and modification time, which is
enough to see a file created, deleted or rewritten without reading any of them.
"""

from __future__ import annotations

import os
from typing import Optional

# Caches and tool internals a run rewrites on its own: pytest alone creates
# two of them. They are not the work.
_IGNORED_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".pytest_cache", ".mypy_cache", ".ruff_cache",
})

# Past this many files the answer is "unknown" rather than a slow walk: a
# helper works in a project, and a home directory is not one.
MAX_FILES = 20_000

Fingerprint = dict[str, tuple[int, int]]


def fingerprint(root: str) -> Optional[Fingerprint]:
    """Each file's (size, mtime_ns) by path relative to *root*; None if too many."""
    seen: Fingerprint = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in _IGNORED_DIRS)
        for name in filenames:
            path = os.path.join(dirpath, name)
            try:
                stat = os.lstat(path)
            except OSError:
                continue
            seen[os.path.relpath(path, root)] = (stat.st_size, stat.st_mtime_ns)
            if len(seen) > MAX_FILES:
                return None
    return seen


def files_changed(before: Fingerprint, after: Fingerprint) -> list[str]:
    """Paths created, deleted or rewritten between two fingerprints, sorted."""
    return sorted(
        path for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    )
