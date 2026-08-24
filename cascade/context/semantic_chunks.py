"""Split source files into retrievable chunks, by structure where possible.

Retrieval quality is decided here, not in the vector math: a chunk that starts
mid-function embeds as noise, and a chunk that swallows a whole file embeds as
an average of everything it contains. So the boundaries come from the code's own
structure -- Python from ``ast``, TS/JS from a declaration regex plus brace
matching -- and fixed overlapping windows are the fallback for everything else,
including a file whose syntax is currently broken.

The non-obvious piece is ``_gap_chunks``: the lines no definition covers
(imports, module constants, glue, the ``if __name__`` tail) become chunks in
their own right. Without it a query like "where is the retry backoff configured"
misses, because the answer is a module-level constant that belongs to no
function.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

WINDOW_LINES = 60
WINDOW_OVERLAP = 15
# Tunable, deliberately left alone: 8000 characters is larger than Mistral's
# ~3000 guidance, but the benchmark that chose the embedding model was run at
# this value, so changing it would invalidate that measurement.
MAX_CHUNK_CHARS = 8_000

PYTHON_SUFFIXES = frozenset({".py"})
TSJS_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})


@dataclass(frozen=True)
class Chunk:
    """One retrievable span of source: a function, a class, or a window."""

    path: str
    start_line: int
    end_line: int
    text: str


def _window_chunks(rel: str, lines: list[str], first_line: int = 1) -> list[Chunk]:
    """Fixed overlapping windows: the fallback when structure is unknown."""
    chunks: list[Chunk] = []
    stride = WINDOW_LINES - WINDOW_OVERLAP
    for offset in range(0, max(1, len(lines)), stride):
        window = lines[offset:offset + WINDOW_LINES]
        if "\n".join(window).strip():
            chunks.append(Chunk(
                path=rel,
                start_line=first_line + offset,
                end_line=first_line + offset + len(window) - 1,
                text="\n".join(window),
            ))
        if offset + WINDOW_LINES >= len(lines):
            break
    return chunks


def _split_oversize(chunk: Chunk) -> list[Chunk]:
    """Re-window any chunk too large to embed as a unit."""
    if len(chunk.text) <= MAX_CHUNK_CHARS:
        return [chunk]
    return _window_chunks(chunk.path, chunk.text.split("\n"), chunk.start_line)


def _gap_chunks(rel: str, lines: list[str], spans: list[tuple[int, int]]) -> list[Chunk]:
    """Chunks for the lines no definition covered: imports, constants, glue."""
    covered: set[int] = set()
    for start, end in spans:
        covered.update(range(start, end + 1))
    chunks: list[Chunk] = []
    run: list[int] = []
    for number in range(1, len(lines) + 2):
        if number <= len(lines) and number not in covered:
            run.append(number)
            continue
        if run:
            text = "\n".join(lines[n - 1] for n in run)
            if text.strip():
                chunks.append(Chunk(rel, run[0], run[-1], text))
            run = []
    return chunks


def _assemble(rel: str, lines: list[str], spans: list[tuple[int, int]]) -> list[Chunk]:
    """Definition chunks plus the gaps between them, in source order."""
    defs = [
        Chunk(rel, start, end, "\n".join(lines[start - 1:end]))
        for start, end in spans
    ]
    ordered = sorted(defs + _gap_chunks(rel, lines, spans), key=lambda c: c.start_line)
    return [piece for chunk in ordered for piece in _split_oversize(chunk)]


def _chunk_python(rel: str, text: str) -> list[Chunk]:
    """Chunk at top-level def/class boundaries, decorators included."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _window_chunks(rel, text.split("\n"))
    lines = text.split("\n")
    spans = [
        (
            min([node.lineno] + [d.lineno for d in node.decorator_list]),
            node.end_lineno or node.lineno,
        )
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    return _assemble(rel, lines, spans)


_TS_DECL = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?"
    r"(?:async\s+)?(?:function\s*\*?\s*\w+|class\s+\w+"
    r"|(?:const|let|var)\s+\w+\s*(?::[^=;]+)?=\s*(?:async\s*)?(?:function\b|\(|\w+\s*=>))"
)


def _ts_decl_end(lines: list[str], start: int) -> int:
    """Line where a declaration ends, found by brace depth (1-based, inclusive).

    Pragmatic, not a parser: braces inside strings or comments can fool it, in
    which case the chunk is merely longer than ideal, never lost.
    """
    depth = 0
    opened = False
    for number in range(start, len(lines) + 1):
        for char in lines[number - 1]:
            if char == "{":
                depth += 1
                opened = True
            elif char == "}":
                depth -= 1
        if opened and depth <= 0:
            return number
        if not opened and number - start >= 2:
            break
    return start if not opened else len(lines)


def _chunk_tsjs(rel: str, text: str) -> list[Chunk]:
    """Chunk at top-level function/class/arrow declarations via brace matching."""
    lines = text.split("\n")
    spans: list[tuple[int, int]] = []
    number = 1
    while number <= len(lines):
        if _TS_DECL.match(lines[number - 1]):
            end = _ts_decl_end(lines, number)
            spans.append((number, end))
            number = end + 1
        else:
            number += 1
    if not spans:
        return _window_chunks(rel, lines)
    return _assemble(rel, lines, spans)


def chunk_source(rel: str, text: str) -> list[Chunk]:
    """Split one file into retrievable chunks by the best structure available."""
    suffix = Path(rel).suffix.lower()
    if suffix in PYTHON_SUFFIXES:
        return _chunk_python(rel, text)
    if suffix in TSJS_SUFFIXES:
        return _chunk_tsjs(rel, text)
    return _window_chunks(rel, text.split("\n"))
