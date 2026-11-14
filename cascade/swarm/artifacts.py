"""What installing, building and testing a project leave in its tree.

One classifier for every place that must tell a worker's contribution from the
output of running it: the debris sweep and the candidate patch (worktree.py)
and the check that verification did not rewrite the candidate (verification.py).
"""
from __future__ import annotations

from pathlib import PurePosixPath

# Dependency and build output: never part of a candidate patch, but kept in
# the tree so dependencies stay warm between attempts.
BUILD_DIRS = ("node_modules", "dist", "build", ".next", "target")

# Deliverables when a worker changes them, churn when an install inside a
# check rewrites them.
LOCKFILES = frozenset({
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "bun.lockb", "bun.lock", "Cargo.lock", "poetry.lock", "uv.lock", "Pipfile.lock",
    "composer.lock", "Gemfile.lock", "go.sum",
})

_CACHE_DIRS = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis",
    ".tox", ".nox", "htmlcov",
})


def is_debris(path: str) -> bool:
    """Whether *path* is a cache or report a run wrote, safe to delete."""
    parsed = PurePosixPath(path)
    return (
        any(part in _CACHE_DIRS for part in parsed.parts)
        or parsed.suffix in {".pyc", ".pyo"}
        or parsed.name in {".coverage", ".DS_Store"}
        # pytest-cov's parallel mode writes .coverage.<host>.<pid>.<random>
        or parsed.name.startswith(".coverage.")
    )


def is_churn(path: str) -> bool:
    """Whether a check may rewrite *path* without rewriting the candidate."""
    parsed = PurePosixPath(path)
    return (
        is_debris(path)
        or parsed.name in LOCKFILES
        or any(part in BUILD_DIRS for part in parsed.parts[:-1])
    )
