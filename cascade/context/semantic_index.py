"""Semantic code search: find code by what it means, not what it spells.

``search_code`` fails exactly when the model needs help most: it knows it wants
"where retries are paced" but the code says ``RateLimiter``, or it wants "cosine
scoring" and the file says ``matrix @ qvec``. Without meaning-level retrieval the
model brute-forces past this by reading whole files, which burns turns and
context. This module trades one cheap embedding pass at index-build time for
meaning-level retrieval at run time.

Scale dictated the storage: a repo of this size is ~1M tokens, so the index is a
single sqlite file of chunk rows with float32 embedding blobs, scored with one
numpy matmul. A vector database would be a dependency in search of a problem --
and numpy itself is imported lazily, so the base install stays as light as it is.

Retrieval is pure cosine top-k: no hybrid scoring, no BM25, no reranker. Those
were never measured here, and unmeasured machinery in a retrieval path is how a
search tool quietly gets worse.

The index lives OUTSIDE the indexed tree (under the XDG cache), because it
stores chunk *text* verbatim. In-tree it would be a leak risk in every diff, a
stale artifact in every worktree, and one forgotten .gitignore line away from
being committed.

Storing text verbatim also means indexing IS disclosure: every file the walk
admits is POSTed to a third-party embeddings API and persisted in plaintext.
So the walk is deny-by-default, three filters deep. First a hard blocklist of
credential-shaped names (.env, *.pem, id_rsa, credentials*.json, ...) that no
other rule can override -- not even git tracking the file, because people do
commit secrets. Then an allowlist of indexable content: source, docs, and
config extensions, plus a short list of well-known extensionless names; an
unrecognised extension is excluded, not risk-assessed. Finally, inside a git
repo, anything git ignores is excluded too, in one batched ``git ls-files``
call -- .gitignore is where people already declare "not part of the source".
Outside a repo the first two filters still stand on their own -- but inside a
repo a FAILED git listing refuses the build rather than falling back to them,
because "git broke" must never quietly mean ".gitignore stopped applying".

Name filters cannot see a token inside an ordinarily-named file, so admitted
text gets one last screen: a file containing high-confidence credential shapes
(private-key headers, AWS/OpenAI/GitHub/Slack/Google token formats) is dropped
whole and counted in the build stats. Whole-file, not redaction: a file that
holds one real secret is the wrong thing to ship the rest of.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import sqlite3
import subprocess
import time
from fnmatch import fnmatch
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from .cost_source import REPORTED, UNKNOWN, merge_cost_source
from .semantic_chunks import Chunk, chunk_source

EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_MODEL = "voyageai/voyage-4-large"

EMBED_BATCH = 64
EMBED_WORKERS = 8
CHUNK_WORKERS = 16
MAX_RETRIES = 5
BACKOFF_CAP = 60.0

MAX_FILE_BYTES = 1_000_000
DEFAULT_TOP_K = 5
MAX_RESULT_CHARS = 2_000

SKIP_PARTS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", ".tox",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", "dist", "build",
})

# Credential-shaped names, matched case-insensitively against every component
# of the relative path. This blocklist is absolute: it beats the extension
# allowlist AND git tracking, because a committed secret is still a secret.
SECRET_NAME_PATTERNS = (
    ".env", ".env.*",
    "*.pem", "*.key", "*.p12", "*.pfx",
    "id_rsa*", "id_ed25519*", "id_ecdsa*", "id_dsa*",
    "*key*.json", "credentials*.json", "secrets*",
)

# High-confidence credential shapes in file CONTENT. Deliberately narrow:
# each pattern is a documented, prefix-tagged token format, so a match is
# near-certain disclosure while ordinary code (hashes, UUIDs, base64 blobs)
# never trips it. A matching file is dropped whole and counted in the stats.
SECRET_CONTENT_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",   # PEM key material
        r"\bAKIA[0-9A-Z]{16}\b",                 # AWS access key id
        r"\bsk-[A-Za-z0-9_-]{20,}",              # OpenAI/Anthropic/OpenRouter
        r"\bgh[pousr]_[A-Za-z0-9]{30,}\b",       # GitHub tokens
        r"\bxox[baprs]-[A-Za-z0-9-]{10,}",       # Slack tokens
        r"\bAIza[0-9A-Za-z_-]{35}\b",            # Google API key
    )
)


def _looks_secret(text: str) -> bool:
    """True when *text* contains a high-confidence credential shape."""
    return any(pattern.search(text) for pattern in SECRET_CONTENT_PATTERNS)

# What the index is FOR: source code, prose docs, and config. Everything else
# -- data dumps, archives, unknown formats -- is excluded by default rather
# than risk-assessed, because a wrong guess here ships bytes to a third party.
INDEXABLE_SUFFIXES = frozenset({
    # source
    ".py", ".pyi", ".pyx", ".rs", ".go", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".cs", ".java", ".kt", ".kts", ".swift", ".rb", ".php", ".pl", ".pm",
    ".lua", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".sql", ".r", ".jl",
    ".scala", ".clj", ".ex", ".exs", ".erl", ".hs", ".ml", ".mli", ".elm",
    ".zig", ".nim", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue",
    ".svelte", ".astro",
    # docs
    ".md", ".rst", ".txt", ".adoc",
    # config and markup
    ".yaml", ".yml", ".toml", ".json", ".json5", ".ini", ".cfg", ".conf",
    ".xml", ".html", ".css", ".scss", ".less", ".tcss", ".graphql", ".gql",
    ".proto", ".tf", ".hcl",
})

# Extensionless files carry no format signal, so only well-known build and
# meta files are admitted by name (compared lowercased).
INDEXABLE_BARE_NAMES = frozenset({
    "makefile", "gnumakefile", "dockerfile", "containerfile", "justfile",
    "rakefile", "gemfile", "procfile", "vagrantfile", "license", "notice",
    "readme", "changelog", "authors", "codeowners",
    ".gitignore", ".gitattributes", ".dockerignore", ".editorconfig",
})

# Some embedding backends inspect their input for image data URIs and, on
# finding one, route the request to a VLM backend that is not enabled -- a hard
# 503 that kills the whole index build over a base64 blob in a test fixture.
# The payload carries no retrievable meaning anyway, so it is neutralised before
# it is sent. Only the embedding *input* is defused; the chunk text stored in
# the index stays byte-identical to the source the model will be shown.
DATA_URI = re.compile(r"data:image/[a-zA-Z.+-]+;base64,[A-Za-z0-9+/=]*")
DATA_URI_STANDIN = "data-image-base64-elided"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks (path);
"""


class SemanticUnavailable(RuntimeError):
    """Semantic search cannot run here; the caller degrades to advice."""


@dataclass(frozen=True)
class Hit:
    """One search result, ready to render as file:line plus the code itself."""

    path: str
    start_line: int
    end_line: int
    score: float
    text: str


class SupportsEmbed(Protocol):
    """Anything that maps a list of strings to a (n, dim) float array."""

    def embed(self, texts: list[str]) -> Any: ...


def defuse_data_uris(text: str) -> str:
    """Replace image data-URI payloads with a stand-in token."""
    return DATA_URI.sub(DATA_URI_STANDIN, text)


def load_numpy():
    """The numpy module, or None when it is not installed."""
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _require_numpy():
    numpy = load_numpy()
    if numpy is None:
        raise SemanticUnavailable(
            "numpy is not installed; install it with: pip install 'cascade-cli[semantic]'"
        )
    return numpy


def openrouter_key() -> str:
    """The live OpenRouter key, from the same config path every provider uses.

    Imported at call time: the config module pulls in the provider package, and
    the index has no business dragging that into every import of this module.
    """
    try:
        from ..config import ConfigManager

        provider = ConfigManager().get_provider_config("openrouter")
    except Exception:
        return ""
    return provider.api_key if provider is not None else ""


# ------------------------------------------------------------------- paths --


def semantic_root() -> Path:
    """Where indexes live. ``CASCADE_SEMANTIC_ROOT`` redirects the whole store."""
    override = os.environ.get("CASCADE_SEMANTIC_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache_home).expanduser() if xdg_cache_home else Path.home() / ".cache"
    return base / "cascade" / "semantic"


def index_path_for(root: Path) -> Path:
    """The index file for one directory, named readably but keyed by full path."""
    resolved = Path(root).expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    return semantic_root() / f"{resolved.name or 'root'}-{digest}.db"


# --------------------------------------------------------------- embedding --


@dataclass(frozen=True)
class OpenRouterEmbedder:
    """Batched, retrying client for OpenRouter's embeddings endpoint.

    ``input_type`` is honoured through the gateway -- encoding the same text as
    a document and as a query gives cosine 0.801, not 1.0 -- so indexing and
    searching must not share one instance. ``for_queries()` returns the sibling.
    """

    api_key: str
    model: str = DEFAULT_MODEL
    input_type: str = "document"
    # Receipts, one per batch: None where the response carried no usage.cost.
    receipts: list = field(default_factory=list, repr=False, compare=False)

    def for_queries(self) -> "OpenRouterEmbedder":
        return OpenRouterEmbedder(api_key=self.api_key, model=self.model, input_type="query")

    def reported_cost(self) -> tuple[float | None, str]:
        """What this embedder was billed, and whether that figure is a receipt."""
        if not self.receipts:
            return None, UNKNOWN
        total = sum(usd for usd in self.receipts if usd is not None)
        source = UNKNOWN
        for usd in self.receipts:
            source = merge_cost_source(source, REPORTED if usd is not None else UNKNOWN)
        return (total if source == REPORTED else None), source

    def embed(self, texts: list[str]) -> Any:
        """Embed every text, batched and in parallel. Returns (n, dim) float32."""
        numpy = _require_numpy()
        batches = [texts[i:i + EMBED_BATCH] for i in range(0, len(texts), EMBED_BATCH)]
        with httpx.Client(timeout=120.0) as client:
            with ThreadPoolExecutor(max_workers=EMBED_WORKERS) as pool:
                results = list(pool.map(lambda b: self._embed_batch(client, b), batches))
        return numpy.vstack(results).astype(numpy.float32)

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> Any:
        """POST one batch, retrying 429/5xx with capped exponential backoff."""
        numpy = _require_numpy()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body = {"model": self.model, "input": batch, "input_type": self.input_type}
        last = ""
        for attempt in range(MAX_RETRIES):
            try:
                response = client.post(EMBED_URL, json=body, headers=headers)
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {str(exc)[:160]}"
                time.sleep(min(BACKOFF_CAP, (2 ** attempt) + random.random()))
                continue
            if response.status_code == 200:
                payload = response.json()
                data = payload.get("data") or []
                if len(data) != len(batch):
                    raise httpx.HTTPError(
                        f"embeddings response returned {len(data)} vectors for "
                        f"{len(batch)} inputs"
                    )
                self.receipts.append(_response_cost(payload))
                return numpy.array([row["embedding"] for row in data], dtype=numpy.float32)
            if response.status_code in (429, 500, 502, 503, 504):
                last = f"{response.status_code}: {response.text[:160]}"
                time.sleep(min(BACKOFF_CAP, (2 ** attempt) + random.random()))
                continue
            raise httpx.HTTPStatusError(
                f"{response.status_code}: {response.text[:200]}",
                request=response.request,
                response=response,
            )
        raise httpx.HTTPError(f"exhausted {MAX_RETRIES} retries -- {last}")


def _response_cost(payload: dict) -> float | None:
    """The authoritative cost OpenRouter reports, or None if it reported none."""
    usage = payload.get("usage") or {}
    cost = usage.get("cost")
    try:
        return float(cost) if cost is not None else None
    except (TypeError, ValueError):
        return None


def _embedder_cost(embedder: object, embedded_any: bool) -> tuple[float | None, str]:
    """Provenance-carrying cost for one index build."""
    if not embedded_any:
        # No call was made, so zero is a measurement rather than an estimate.
        return 0.0, REPORTED
    getter = getattr(embedder, "reported_cost", None)
    if getter is None:
        return None, UNKNOWN
    return getter()


def _normalize(matrix: Any) -> Any:
    """Unit-length rows, so cosine similarity becomes one matmul."""
    numpy = _require_numpy()
    norms = numpy.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / numpy.where(norms == 0.0, 1.0, norms)


# ------------------------------------------------------------------- index --


def _is_secret_part(part: str) -> bool:
    """Whether one path component looks like a credential file or vault."""
    lowered = part.lower()
    return any(fnmatch(lowered, pattern) for pattern in SECRET_NAME_PATTERNS)


def _is_indexable_name(name: str) -> bool:
    """Whether a filename's extension (or bare name) is on the allowlist."""
    lowered = name.lower()
    suffix = Path(lowered).suffix
    if suffix:
        return suffix in INDEXABLE_SUFFIXES
    return lowered in INDEXABLE_BARE_NAMES


def _inside_git_repo(root: Path) -> bool:
    """True when *root* sits inside a git working tree.

    Asks git itself: a bare ``.git`` directory something left behind (a real
    /tmp/.git exists in the wild) makes a path-walk heuristic call non-repos
    repos. Only when the git binary is unavailable does this fall back to
    walking up for ``.git`` -- erring toward "repo", because the caller uses
    this to decide whether failing open could leak ignored files.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return any((parent / ".git").exists() for parent in (root, *root.parents))
    return proc.returncode == 0 and proc.stdout.strip() == b"true"


def _git_visible_files(root: Path) -> frozenset[str] | None:
    """Relative paths git considers part of the tree, or None outside a repo.

    One batched ``git ls-files`` for the whole walk -- tracked files plus
    untracked-but-not-ignored ones -- never a per-file subprocess. Run from
    *root*, git scopes and relativises the listing to that directory even when
    it is a subdirectory of the repo.

    Fails CLOSED inside a repo: if the listing errors out while a .git is
    present, this raises instead of returning None, because None means "no
    repo, name filters suffice" -- and a git failure must never silently
    disable the .gitignore filter and upload ignored files.
    """
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        proc = None
    if proc is None or proc.returncode != 0:
        if _inside_git_repo(root):
            raise SemanticUnavailable(
                "git ls-files failed inside a repository -- refusing to index "
                "without .gitignore visibility (ignored files could leak)"
            )
        return None
    listed = proc.stdout.decode("utf-8", errors="replace").split("\0")
    return frozenset(path for path in listed if path)


def _iter_source_files(root: Path) -> list[Path]:
    """Every file under *root* that is safe and useful to index.

    Filter order is deliberate: the secret blocklist first (absolute, beats
    everything), the content allowlist second, git's view last -- so a tracked
    ``.env`` is still excluded, and outside a repo the first two filters
    degrade to a self-contained policy.
    """
    visible = _git_visible_files(root)
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if SKIP_PARTS.intersection(rel.parts):
            continue
        if any(_is_secret_part(part) for part in rel.parts):
            continue
        if not _is_indexable_name(path.name):
            continue
        if visible is not None and rel.as_posix() not in visible:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        files.append(path)
    return files


def _file_record(root: Path, path: Path) -> tuple[str, str, str] | None:
    """(relative path, sha256, text) for one file, or None for binary."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    return (
        path.relative_to(root).as_posix(),
        hashlib.sha256(raw).hexdigest(),
        raw.decode("utf-8", errors="replace"),
    )


def build_index(
    root: Path,
    *,
    embedder: SupportsEmbed,
    model: str = DEFAULT_MODEL,
    db_path: Path | None = None,
) -> dict:
    """Index every source file under *root* into a sqlite embedding store.

    Content-hash cached: a file whose bytes have not changed since the last
    build is skipped entirely, so re-indexing an unchanged tree costs no API
    calls. Switching embedding models invalidates everything, because vectors
    from different models do not share a space.
    """
    root = Path(root).expanduser().resolve()
    target = Path(db_path) if db_path is not None else index_path_for(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(target)
    try:
        con.executescript(_SCHEMA)
        stored_model = dict(con.execute("SELECT key, value FROM meta")).get("model")
        if stored_model and stored_model != model:
            con.execute("DELETE FROM chunks")
            con.execute("DELETE FROM files")
        known = dict(con.execute("SELECT path, sha FROM files"))

        with ThreadPoolExecutor(max_workers=CHUNK_WORKERS) as pool:
            readable = [
                record
                for record in pool.map(
                    lambda p: _file_record(root, p), _iter_source_files(root)
                )
                if record is not None
            ]
        # The content screen runs after the name filters: a credential shape
        # inside an ordinarily-named file keeps the whole file out. Screened
        # files fall out of `present` too, so a token ADDED to a previously
        # clean file also evicts its stale chunks below.
        records = [rec for rec in readable if not _looks_secret(rec[2])]
        screened = len(readable) - len(records)

        present = {rel for rel, _, _ in records}
        for gone in set(known) - present:
            con.execute("DELETE FROM chunks WHERE path = ?", (gone,))
            con.execute("DELETE FROM files WHERE path = ?", (gone,))

        changed = [(rel, sha, text) for rel, sha, text in records if known.get(rel) != sha]
        with ThreadPoolExecutor(max_workers=CHUNK_WORKERS) as pool:
            chunk_lists = list(pool.map(lambda rec: chunk_source(rec[0], rec[2]), changed))
        chunks: list[Chunk] = [chunk for group in chunk_lists for chunk in group]

        if chunks:
            payload = [defuse_data_uris(chunk.text) for chunk in chunks]
            vectors = _normalize(embedder.embed(payload))
            for rel, sha, _ in changed:
                con.execute("DELETE FROM chunks WHERE path = ?", (rel,))
                con.execute(
                    "INSERT OR REPLACE INTO files (path, sha) VALUES (?, ?)", (rel, sha)
                )
            con.executemany(
                "INSERT INTO chunks (path, start_line, end_line, text, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (c.path, c.start_line, c.end_line, c.text, vec.tobytes())
                    for c, vec in zip(chunks, vectors)
                ],
            )
        con.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", ("model", model)
        )
        con.commit()
        cost, cost_source = _embedder_cost(embedder, bool(chunks))
        return {
            "files_seen": len(records),
            "files_screened": screened,
            "files_reindexed": len(changed),
            "files_unchanged": len(records) - len(changed),
            "chunks_embedded": len(chunks),
            "cost": cost,
            "cost_source": cost_source,
            "db": str(target),
        }
    finally:
        con.close()


# ------------------------------------------------------------------ search --


def search(
    db_path: Path,
    query: str,
    *,
    embedder: SupportsEmbed,
    top_k: int = DEFAULT_TOP_K,
) -> list[Hit]:
    """Top-k chunks by cosine similarity between the query and the index."""
    numpy = _require_numpy()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT path, start_line, end_line, text, embedding FROM chunks"
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return []
    matrix = numpy.vstack([numpy.frombuffer(row[4], dtype=numpy.float32) for row in rows])
    encoded = embedder.embed([defuse_data_uris(query)])
    qvec = _normalize(numpy.asarray(encoded, dtype=numpy.float32))[0]
    scores = matrix @ qvec
    order = numpy.argsort(scores)[::-1][:top_k]
    return [
        Hit(
            path=rows[i][0],
            start_line=rows[i][1],
            end_line=rows[i][2],
            score=float(scores[i]),
            text=rows[i][3],
        )
        for i in order
    ]


def _render(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"{hit.path}:{hit.start_line}-{hit.end_line} (score {hit.score:.3f})\n"
        f"{hit.text[:MAX_RESULT_CHARS]}"
        for hit in hits
    )


def search_tool(root: Path, query: str, top_k: int = DEFAULT_TOP_K) -> str:
    """The agent-facing entry point: degrade to advice, never to a traceback.

    A model mid-task cannot install numpy, build an index, or fix an expired
    key, so every failure mode here becomes a message that redirects it to
    ``search_code`` instead of ending the turn.
    """
    fallback = "use the search_code tool instead."
    db_path = index_path_for(root)
    if not db_path.is_file():
        return (
            "no semantic index exists for this directory; build one with /index "
            f"(it costs a few cents and takes a minute), or {fallback}"
        )
    if load_numpy() is None:
        return f"semantic search needs numpy, which is not installed here; {fallback}"
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            meta = dict(con.execute("SELECT key, value FROM meta"))
        finally:
            con.close()
        api_key = openrouter_key()
        if not api_key:
            return f"semantic search has no OpenRouter API key configured; {fallback}"
        embedder = OpenRouterEmbedder(
            api_key=api_key,
            model=meta.get("model") or DEFAULT_MODEL,
            input_type="query",
        )
        hits = search(db_path, query, embedder=embedder, top_k=top_k)
    except (sqlite3.Error, httpx.HTTPError, SemanticUnavailable, OSError, ValueError) as exc:
        return f"semantic search failed ({type(exc).__name__}); {fallback}"
    if not hits:
        return f"the semantic index is empty; rebuild it with /index, or {fallback}"
    return _render(hits)
