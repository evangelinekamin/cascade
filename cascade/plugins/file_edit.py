"""Surgical edit, code-search, and recursive-glob tools for the chat agent.

Gives a direct-API chat model the same cheap-edit and recon machinery the swarm
workers already have: a whitespace-tolerant ``str_replace`` that edits an
existing file in place -- instead of a whole-file ``write_file`` rewrite that
drops code, burns tokens, and silently rewrites CRLF to LF -- plus
``search_code``, ``glob_files``, and ``search_semantic`` so the model greps,
finds files, and asks conceptual questions without shelling out. On by default
via ``tools.file_edit``; the permission engine gates ``str_replace`` as a
workspace write while the three read tools auto-approve.

``search_semantic`` supplements ``search_code``, it does not replace it: literal
search remains the right tool for an exact symbol, and retrieval that displaces
file reading loses real work. Its index is built explicitly by ``/index`` -- an
embedding pass over a repo costs real money, and a tool that silently spends it
on the first chat turn is a tool nobody trusts twice.
"""

import os
from pathlib import Path
from typing import Any

from .base import BasePlugin
from .registry import register_plugin
from ..tools.schema import ToolError
from ..tools.textedit import _post_edit_check, _replace_in_text, search_literal


# glob_files skips these noise trees and caps its output: the agent wants source
# files, not a vendored/generated dump that floods its context.
_GLOB_IGNORE_DIRS = frozenset({".git", "__pycache__", "node_modules"})
_GLOB_MAX_RESULTS = 1000


def _dominant_newline(text: str) -> str:
    """Return the file's prevailing line terminator (CRLF if it dominates, else LF)."""
    crlf = text.count("\r\n")
    lf_only = text.count("\n") - crlf
    return "\r\n" if crlf > lf_only else "\n"


@register_plugin("file_edit")
class FileEditPlugin(BasePlugin):
    """Surgical single-file edits, literal and semantic search, recursive glob."""

    @property
    def name(self) -> str:
        return "file_edit"

    @property
    def description(self) -> str:
        return "Edit an existing file surgically, search code, and glob for files"

    def get_tools(self) -> dict[str, Any]:
        return {
            "str_replace": self.str_replace,
            "search_code": self.search_code,
            "search_semantic": self.search_semantic,
            "glob_files": self.glob_files,
        }

    @staticmethod
    def str_replace(path: str, old_string: str, new_string: str) -> str:
        """Replace old_string with new_string in an EXISTING file, in place.

        PREFER this over write_file whenever you are editing a file that already
        exists: it is surgical (only the matched snippet changes), cheap (you do not
        resend the whole file), and it preserves everything else including the file's
        line endings. Reserve write_file for creating a NEW file or a deliberate full
        rewrite. Matching is whitespace-tolerant per line, so you need not reproduce
        exact indentation, but old_string must match exactly one place -- if it
        matches several, add surrounding lines until it is unique. Python files are
        syntax-checked after the edit and any break is reported so you can fix it.

        Args:
            path: Path to the existing file to edit, relative to the working directory.
            old_string: The snippet to replace; include enough surrounding lines that it matches exactly one place.
            new_string: The replacement text for that snippet.
        """
        target = Path(path).expanduser()
        try:
            raw = target.read_bytes()
        except FileNotFoundError:
            raise ToolError(f"{path} not found") from None
        except Exception as exc:
            raise ToolError(f"Error reading {path}: {exc}") from exc

        text = raw.decode("utf-8", errors="replace")
        newline = _dominant_newline(text)
        normalized = text.replace("\r\n", "\n")
        old_norm = old_string.replace("\r\n", "\n")
        new_norm = new_string.replace("\r\n", "\n")

        updated, note = _replace_in_text(normalized, old_norm, new_norm)
        if updated is None:
            raise ToolError(f"No change to {path}: {note}")

        payload = updated.replace("\n", newline) if newline == "\r\n" else updated
        try:
            target.write_bytes(payload.encode("utf-8"))
        except Exception as exc:
            raise ToolError(f"Error writing {path}: {exc}") from exc

        issue = _post_edit_check(target)
        if issue:
            raise ToolError(f"{note} in {path}, but a syntax check failed: {issue}. Fix it.")
        return f"{note} in {path}"

    @staticmethod
    def search_code(
        query: str,
        path: str = ".",
        file_glob: str = "*",
        max_results: int = 100,
    ) -> str:
        """Search the project's text files for a literal string (no shell, no regex).

        PREFER this over running grep/rg/ack through run_command: it needs no shell,
        bounds its own output, and cannot execute anything. The match is a
        case-insensitive literal substring, not a regular expression. Returns
        ``path:line: excerpt`` lines relative to the working directory, or "No
        matches". Narrow a large search with file_glob (e.g. "*.py") and path.

        Args:
            query: Literal text to find; matched case-insensitively as a substring, not a regex.
            path: Directory to search under, relative to the working directory (default the whole project).
            file_glob: Only search files whose path or name matches this glob, e.g. "*.py" (default every file).
            max_results: Maximum number of matching lines to return (default 100).
        """
        base = Path(os.getcwd()).resolve()
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = base / target
        target = target.resolve()
        under_base = target == base or base in target.parents
        matches = search_literal(
            target,
            query,
            file_glob,
            max_results,
            display_root=base if under_base else target,
        )
        return "\n".join(matches)

    @staticmethod
    def search_semantic(query: str, top_k: int = 5) -> str:
        """Find code by MEANING, as a supplement to search_code -- never a replacement.

        Ask it the questions a literal search cannot answer: "where is the code that
        paces retries", "how does this project decide which provider to use", "where
        does compaction happen". It returns the top matching chunks as
        ``path:start-end (score X.XXX)`` followed by the code itself, ranked by
        cosine similarity against a pre-built embedding index of this directory.

        PREFER search_code whenever you know the actual text: an exact symbol, an
        error message, a config key, an import. Similarity is also the wrong tool for
        "who calls this function?" -- callers rarely resemble the callee, so grep the
        name instead. Treat a hit as a pointer, not as an answer: read the file before
        you act on it. If no index has been built for this directory the tool says so
        and you should fall back to search_code rather than retrying.

        Args:
            query: A natural-language description of the code you are looking for.
            top_k: How many matching chunks to return (default 5).
        """
        from ..context.semantic_index import search_tool

        return search_tool(Path(os.getcwd()).resolve(), query, top_k)

    @staticmethod
    def glob_files(pattern: str, path: str = ".") -> str:
        """Recursively list files matching a glob pattern, project-relative.

        PREFER this over running find/ls through run_command. list_files shows only
        the immediate children of one directory; this descends the whole tree.
        Returns matching paths (one per line) relative to the working directory;
        .git, __pycache__, and node_modules are skipped. Use a specific pattern like
        "*.py" or "test_*.py" to keep the result focused.

        Args:
            pattern: Glob pattern to match against file names, e.g. "*.py" or "test_*.py".
            path: Directory to search under, relative to the working directory (default the whole project).
        """
        base = Path(os.getcwd()).resolve()
        root = Path(path).expanduser()
        if not root.is_absolute():
            root = base / root
        root = root.resolve()
        try:
            results: list[str] = []
            for candidate in root.rglob(pattern):
                under_root = candidate.relative_to(root)
                if any(part in _GLOB_IGNORE_DIRS for part in under_root.parts):
                    continue
                try:
                    display = candidate.relative_to(base)
                except ValueError:
                    display = under_root
                results.append(display.as_posix())
                if len(results) >= _GLOB_MAX_RESULTS:
                    break
        except Exception as exc:
            return f"Error: {exc}"
        if not results:
            return f"No files match {pattern!r} under {path}"
        results.sort()
        body = "\n".join(results)
        if len(results) >= _GLOB_MAX_RESULTS:
            body += f"\n[capped at {_GLOB_MAX_RESULTS} results -- narrow the pattern or path]"
        return body
