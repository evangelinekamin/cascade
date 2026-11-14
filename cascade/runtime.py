"""Small runtime portability helpers shared by execution lanes."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import sys
from pathlib import Path

_PYTHON_MODULE_RE = re.compile(r"(?<!\S)python(?=\s+-m\s+)")


def user_cache_path(*parts: str) -> Path:
    """Return an XDG-aware path inside Cascade's user cache directory."""
    xdg_cache_home = os.getenv("XDG_CACHE_HOME", "").strip()
    cache_home = (
        Path(xdg_cache_home).expanduser()
        if xdg_cache_home
        else Path.home() / ".cache"
    )
    return cache_home / "cascade" / Path(*parts)


def state_roots() -> tuple[Path, ...]:
    """Cascade's per-user state roots: config, cache and data, in that order."""
    home = Path.home()
    return (
        home / ".config" / "cascade",
        user_cache_path(),
        home / ".local" / "share" / "cascade",
    )


def ensure_private_dir(path: Path) -> Path:
    """Create *path* readable only by its owner, tightening it if it is looser.

    Only *path* itself is made 0700. Missing parents get the default mode, as
    with ``mkdir -p``: they are the user's directories, not Cascade's.
    """
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_mode & 0o077:
        path.chmod(0o700)
    return path


def secure_state_roots() -> None:
    """Make Cascade's state roots owner-only, creating any that are missing.

    Everything Cascade keeps per user lives under one of these roots:
    conversations, the config and its API keys, command output, fetched pages,
    run logs, worktrees. A 0700 root keeps all of it private whatever mode each
    file beneath it is written with, including the files sqlite and git create
    themselves, so each entry point calls this before anything writes.
    """
    for root in state_roots():
        ensure_private_dir(root)


def portable_python_command(command: str) -> str:
    """Use Cascade's interpreter when a command assumes a missing ``python`` alias."""
    if not command or shutil.which("python") is not None:
        return command
    # Cascade is often installed with pipx: sys.executable then points at
    # Cascade's minimal private environment, which intentionally lacks a
    # project's dev dependencies. Prefer the system/active ``python3`` command
    # when present; fall back to our interpreter only where no such alias exists.
    executable = shlex.quote(shutil.which("python3") or sys.executable)
    return _PYTHON_MODULE_RE.sub(executable, command)


def python_invocation_hint() -> str:
    """Tell the model to use ``python3`` when this box has no ``python`` on PATH.

    The verify gate already rewrites commands via :func:`portable_python_command`,
    but the in-loop ``run_command`` does not -- so on an environment with only
    ``python3`` the model spends a whole tool round issuing ``python ...``, hits
    ``127 python: not found``, and self-corrects. Steering it up front avoids the
    wasted round. Detection, never a blanket assertion: an empty string on a box
    that does have ``python`` keeps the guidance correct everywhere.
    """
    if shutil.which("python") is not None:
        return ""
    return (
        "This environment has `python3` but no `python` on PATH; "
        "use `python3` for Python commands."
    )
