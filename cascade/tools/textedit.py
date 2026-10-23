"""Pure, root-agnostic file-editing and search primitives.

The one implementation of the surgical-edit match ladder and the literal
code search, shared by the swarm's worktree-scoped ``WorkspaceTools`` and the
chat agent's ``file_edit`` plugin. Everything here operates on plain text or an
already-resolved path and never decides *where* a file may live -- rooting and
permission gating stay with the caller -- so both the sandboxed worker lane and
the launch-directory chat lane run the exact same, cheap-model-tuned logic.
"""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

# Files above this size are skipped by the literal search: generated bundles and
# vendored blobs would otherwise flood a small model's context for no signal.
_SEARCH_MAX_FILE_BYTES = 1_000_000
# Directories the literal search always skips: git's object store and Python
# bytecode are never source, and a .pyc "match" is binary noise in a model's
# context. Kept deliberately narrow so search behaviour matches the swarm's.
_SEARCH_IGNORE_DIRS = frozenset({".git", "__pycache__"})


def _post_edit_check(path: Path) -> str:
    """Fast, dependency-free validity check for a just-written file.

    Returns "" when the file looks valid, else a one-line finding. Today this is a
    Python syntax parse only (milliseconds, in-process, no subprocess) -- the cheap
    first tier of "verify before moving on" that catches a broken edit immediately
    instead of letting it surface at the far more expensive full-suite gate. Other
    languages pass through silently.
    """
    if path.suffix != ".py":
        return ""
    try:
        import ast

        ast.parse(path.read_text(), filename=str(path))
        return ""
    except SyntaxError as exc:
        where = f" (line {exc.lineno})" if exc.lineno else ""
        return f"{exc.msg}{where}"
    except Exception:
        return ""


def _replace_in_text(content: str, old: str, new: str) -> "tuple[Optional[str], str]":
    """Replace *old* with *new* in *content* via a ladder of match strategies.

    Returns ``(new_content, note)``; ``new_content`` is None when *old* cannot be
    located uniquely. Cheap models rarely reproduce whitespace/indentation exactly,
    so an exact-match-only edit tool wastes /solve iterations -- this first tries an
    exact unique match, then falls back to a per-line whitespace-tolerant match.
    """
    if not old:
        return None, "old_string is empty"

    exact = content.count(old)
    if exact == 1:
        return content.replace(old, new, 1), "replaced (exact match)"
    if exact > 1:
        return None, f"old_string matches {exact} places -- add surrounding context to disambiguate"

    # Whitespace-tolerant: compare lines with leading/trailing whitespace stripped,
    # so the model need not reproduce indentation exactly.
    target = [ln.strip() for ln in old.split("\n")]
    lines = content.split("\n")
    stripped = [ln.strip() for ln in lines]
    span = len(target)
    hits = [
        i for i in range(len(stripped) - span + 1)
        if stripped[i:i + span] == target
    ]
    if len(hits) == 1:
        i = hits[0]
        merged = lines[:i] + new.split("\n") + lines[i + span:]
        return "\n".join(merged), "replaced (whitespace-tolerant match)"
    if len(hits) > 1:
        return None, f"old_string matches {len(hits)} places (whitespace-tolerant) -- add more context"
    return None, "old_string not found in the file"


def search_literal(
    search_root: Path,
    query: str,
    file_glob: str = "*",
    max_results: int = 100,
    checkpoint: Optional[Callable[[], None]] = None,
    display_root: Optional[Path] = None,
) -> list[str]:
    """Case-insensitive literal-substring search over text files under a root.

    No shell and no regular expressions: inputs come from a model, so search must
    have no command-execution side door. Results and per-file sizes are bounded to
    protect the model's context from generated/vendor trees and huge files. The
    walk descends *search_root*; matches are expressed and confined relative to
    *display_root* (an ancestor of *search_root*, defaulting to it) so a caller can
    search a subdirectory yet report project-relative paths. Returns
    ``path:line: excerpt`` lines, or a single-item diagnostic list. *checkpoint*, if
    given, is called during the walk so a caller can cancel cooperatively; whatever
    it raises propagates unchanged.
    """
    if not query:
        return ["Error: query is empty"]
    # Models fill optional arguments with "", and an empty glob matches no file,
    # which reads as a confident "No matches" for code that is right there.
    file_glob = (file_glob or "").strip() or "*"
    glob_path = PurePosixPath(file_glob.replace("\\", "/"))
    if glob_path.is_absolute() or ".." in glob_path.parts:
        return [f"Error: unsafe file_glob: {file_glob}"]
    try:
        limit = max(1, min(int(max_results), 200))
    except (TypeError, ValueError):
        return [f"Error: invalid max_results: {max_results!r}"]

    base = display_root if display_root is not None else search_root
    needle = query.casefold()
    matches: list[str] = []
    for candidate in search_root.rglob("*"):
        if checkpoint is not None:
            checkpoint()
        if len(matches) >= limit:
            break
        if not candidate.is_file():
            continue
        try:
            resolved = candidate.resolve()
            if resolved != base and base not in resolved.parents:
                continue
            relative = resolved.relative_to(base)
            relative_text = relative.as_posix()
            if _SEARCH_IGNORE_DIRS.intersection(relative.parts):
                continue
            if not (
                fnmatch(relative_text, file_glob)
                or fnmatch(relative.name, file_glob)
            ):
                continue
            if resolved.stat().st_size > _SEARCH_MAX_FILE_BYTES:
                continue
            lines = resolved.read_text(errors="replace").splitlines()
        except (OSError, UnicodeError, ValueError):
            continue
        for line_number, line in enumerate(lines, start=1):
            if needle in line.casefold():
                excerpt = line.strip()
                if len(excerpt) > 240:
                    excerpt = excerpt[:237] + "..."
                matches.append(f"{relative_text}:{line_number}: {excerpt}")
                if len(matches) >= limit:
                    break
    return matches or ["No matches"]
