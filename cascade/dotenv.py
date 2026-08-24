"""Load secrets from a .env file into the environment.

Cascade resolves ``${VAR}`` references in config against the environment, which
until now meant every key had to be exported by hand in each shell -- so in
practice keys got pasted into config.yaml as literals instead, which is how a
config file ends up holding live OAuth tokens in plaintext.

A .env keeps the secret in one gitignored file that no tool prints, while the
config keeps only the ``${VAR}`` reference. Loading is deliberately quiet and
non-destructive: a variable already set in the real environment always wins, so
an export or a CI secret is never silently overridden by a stale file on disk.

The parser handles what a .env actually contains and nothing more: KEY=value,
blank lines, ``#`` comments, an optional ``export`` prefix, and single or double
quotes. No interpolation, no multiline values -- a secret needs none of it, and
a surprising parse of a credentials file is worse than an unsupported one.
"""

from __future__ import annotations

import os
from pathlib import Path

# Layered, highest precedence first: a repo-local .env wins over the user-level
# one, which serves every project as a baseline. BOTH are read -- an earlier file
# supplies a key, a later file only fills what is still missing -- so a project
# that needs its own key for one lane does not lose the rest of the user's file.
# (First-match-wins would mask the project file entirely whenever the user file
# existed, which is the opposite of overriding.)
_SEARCH_PATHS = (
    Path(".env"),
    Path("~/.config/cascade/.env"),
)


def parse_env(text: str) -> dict[str, str]:
    """Parse .env text into a mapping. Never raises; skips what it cannot read."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, separator, value = line.partition("=")
        if not separator:
            continue
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        # Strip one matched pair of quotes. An unmatched quote is left alone --
        # it is more likely part of the secret than a syntax error.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def load_dotenv(path: "str | Path | None" = None) -> dict[str, str]:
    """Load a .env into ``os.environ`` and return what it set.

    An explicit *path* is read directly; otherwise every search path is read in
    precedence order, each one filling only the keys still missing. Variables
    already present in the environment are left untouched, so an export always
    beats every file. A missing or unreadable file is not an error -- a .env is
    optional, and so is having only one of them.
    """
    candidates = (
        (Path(path).expanduser(),) if path is not None
        else tuple(candidate.expanduser() for candidate in _SEARCH_PATHS)
    )
    applied: dict[str, str] = {}
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        for key, value in parse_env(text).items():
            # A real environment variable, or a higher-precedence file, already
            # answered for this key.
            if key in os.environ or key in applied:
                continue
            applied[key] = value
    os.environ.update(applied)
    return applied
