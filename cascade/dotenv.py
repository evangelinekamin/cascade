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

# Searched in order; the first that exists wins. The config directory comes
# first so one .env can serve every project, with a repo-local file overriding
# it for work that needs its own keys.
_SEARCH_PATHS = (
    Path("~/.config/cascade/.env"),
    Path(".env"),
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

    An explicit *path* is read directly; otherwise the search paths are tried in
    order and the first that exists is used. Variables already present in the
    environment are left untouched, so an export always beats the file. A
    missing or unreadable file is not an error -- a .env is optional.
    """
    candidates = (
        (Path(path).expanduser(),) if path is not None
        else tuple(candidate.expanduser() for candidate in _SEARCH_PATHS)
    )
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        applied = {
            key: value
            for key, value in parse_env(text).items()
            if key not in os.environ
        }
        os.environ.update(applied)
        return applied
    return {}
