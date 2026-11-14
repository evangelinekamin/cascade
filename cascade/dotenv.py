"""Load secrets from a .env file into the environment.

Cascade resolves ``${VAR}`` references in config against the environment, which
until now meant every key had to be exported by hand in each shell -- so in
practice keys got pasted into config.yaml as literals instead, which is how a
config file ends up holding live OAuth tokens in plaintext.

A .env keeps the secret in one file that no tool prints, while the config keeps
only the ``${VAR}`` reference. Loading is deliberately quiet and
non-destructive: a variable already set in the real environment always wins, so
an export or a CI secret is never silently overridden by a stale file on disk.

Only the user's own file is read: ``~/.config/cascade/.env``, inside Cascade's
owner-only config dir. A .env in the launch directory belongs to whatever repo
Cascade was opened in, which is untrusted input -- loaded into ``os.environ``
it could set LD_PRELOAD, GIT_CONFIG_* or a provider base URL for every child
process, or swap in someone else's API key and read every prompt.

The parser handles what a .env actually contains and nothing more: KEY=value,
blank lines, ``#`` comments, an optional ``export`` prefix, and single or double
quotes. No interpolation, no multiline values -- a secret needs none of it, and
a surprising parse of a credentials file is worse than an unsupported one.
"""

from __future__ import annotations

import os
from pathlib import Path

# Highest precedence first; each later file only fills keys still missing. The
# default is the user's own file alone (see the module docstring for why a
# repo-local .env is never searched). _SEARCH_PATHS is what load_dotenv reads,
# so tests can point it elsewhere without losing the real default.
DEFAULT_SEARCH_PATHS = (Path("~/.config/cascade/.env"),)
_SEARCH_PATHS = DEFAULT_SEARCH_PATHS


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
