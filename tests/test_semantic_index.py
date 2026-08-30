"""Semantic index: chunking, cosine retrieval, caching, and graceful degradation.

No network and no real embedding model. Every test drives the index through a
deterministic bag-of-words fake, which is enough to prove the plumbing: chunk
boundaries, content-hash caching, model invalidation, cosine ranking, data-URI
defusing, and the advice-not-traceback failure modes the agent tool relies on.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from cascade.context.cost_source import REPORTED, UNKNOWN  # noqa: E402
from cascade.context.semantic_chunks import Chunk, chunk_source  # noqa: E402
from cascade.context.semantic_index import (  # noqa: E402
    DATA_URI_STANDIN,
    DEFAULT_MODEL,
    build_index,
    defuse_data_uris,
    index_path_for,
    search,
    search_tool,
)

FAKE_DIM = 64


class FakeEmbedder:
    """Deterministic bag-of-words embedding: shared words means higher cosine."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed(self, texts: list[str]):
        self.seen.extend(texts)
        matrix = np.zeros((len(texts), FAKE_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-zA-Z_]+", text.lower()):
                matrix[row, sum(map(ord, token)) % FAKE_DIM] += 1.0
        return matrix


class BillingEmbedder(FakeEmbedder):
    """A fake that also hands back a receipt, like OpenRouter does."""

    def __init__(self, usd: float | None) -> None:
        super().__init__()
        self._usd = usd

    def reported_cost(self):
        return (self._usd, REPORTED if self._usd is not None else UNKNOWN)


PY_SOURCE = '''\
"""Module docstring."""

import os

CONSTANT = 42


@property
def first_function(x):
    return x + CONSTANT


class Widget:
    def method(self):
        return "gadget"


def second_function():
    return os.getcwd()
'''

TS_SOURCE = """\
import { thing } from "./thing";

export function alpha(x: number): number {
  if (x > 0) {
    return x;
  }
  return -x;
}

const beta = async (y: string) => {
  return y.trim();
};

export class Gamma {
  run() {
    return thing();
  }
}
"""


# ---------------------------------------------------------------- chunking --


def test_python_chunker_finds_defs_and_classes():
    chunks = chunk_source("mod.py", PY_SOURCE)
    fn = next(c for c in chunks if "def first_function" in c.text)
    assert fn.text.startswith("@property")
    assert "return x + CONSTANT" in fn.text
    cls = next(c for c in chunks if c.text.startswith("class Widget"))
    assert (cls.start_line, cls.end_line) == (13, 15)
    assert all(c.path == "mod.py" for c in chunks)


def test_python_chunker_line_numbers_match_source():
    lines = PY_SOURCE.split("\n")
    for chunk in chunk_source("mod.py", PY_SOURCE):
        assert chunk.text == "\n".join(lines[chunk.start_line - 1:chunk.end_line])


def test_gap_lines_between_definitions_become_their_own_chunks():
    chunks = chunk_source("mod.py", PY_SOURCE)
    assert any("import os" in c.text and "CONSTANT = 42" in c.text for c in chunks)


def test_python_syntax_error_falls_back_to_windows():
    broken = "def oops(:\n" + "\n".join(f"value_{n} = {n}" for n in range(1, 200))
    chunks = chunk_source("broken.py", broken)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[1].start_line < chunks[0].end_line  # windows overlap


def test_ts_chunker_finds_function_arrow_and_class():
    chunks = chunk_source("mod.ts", TS_SOURCE)
    assert any(
        c.text.startswith("export function alpha") and "return -x" in c.text
        for c in chunks
    )
    assert any(c.text.startswith("const beta") and "y.trim()" in c.text for c in chunks)
    assert any("export class Gamma" in c.text and "thing()" in c.text for c in chunks)


def test_unknown_suffix_falls_back_to_windows():
    text = "\n".join(f"line {n}" for n in range(1, 200))
    chunks = chunk_source("notes.txt", text)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[1].start_line < chunks[0].end_line  # windows overlap


def test_chunker_on_a_real_repo_file():
    source = Path(__file__).resolve().parents[1] / "cascade" / "dotenv.py"
    chunks = chunk_source("dotenv.py", source.read_text(encoding="utf-8"))
    heads = [c.text.lstrip().split("\n")[0] for c in chunks]
    assert any(h.startswith("def parse_env") for h in heads)
    assert any(h.startswith("def load_dotenv") for h in heads)


def test_chunk_is_immutable():
    chunk = Chunk(path="a.py", start_line=1, end_line=2, text="x")
    with pytest.raises(AttributeError):
        chunk.text = "y"


# ------------------------------------------------------------- data  URIs --


def test_defuse_replaces_the_payload_but_keeps_the_surrounding_code():
    source = 'PIXEL = "data:image/png;base64,QQ=="\nassert PIXEL\n'
    defused = defuse_data_uris(source)
    assert "base64,QQ==" not in defused
    assert DATA_URI_STANDIN in defused
    assert "assert PIXEL" in defused


def test_data_uri_never_reaches_the_embedder_but_stays_in_the_index(tmp_path):
    (tmp_path / "pixels.py").write_text(
        'PIXEL = "data:image/png;base64,QQ=="\n\n\ndef pixel():\n    return PIXEL\n'
    )
    embedder = FakeEmbedder()
    build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    assert embedder.seen
    assert not any("base64,QQ==" in text for text in embedder.seen)
    assert any(DATA_URI_STANDIN in text for text in embedder.seen)

    stored = sqlite3.connect(tmp_path / "idx.db").execute(
        "SELECT text FROM chunks"
    ).fetchall()
    assert any("base64,QQ==" in row[0] for row in stored)


# -------------------------------------------------------------- filtering --


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True
    )


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def test_secret_named_files_are_never_indexed(tmp_path):
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")
    for name in (
        ".env",
        ".env.local",
        "server.pem",
        "signing.key",
        "id_rsa",
        "id_ed25519.pub",
        "credentials.json",
        "service_account_key.json",
        "secrets.yaml",
        "bundle.p12",
        "client.pfx",
    ):
        (tmp_path / name).write_text("TOKEN=hunter2\n")
    embedder = FakeEmbedder()
    stats = build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    assert stats["files_seen"] == 1
    assert not any("hunter2" in text for text in embedder.seen)


def test_secret_directory_contents_are_never_indexed(tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "notes.md").write_text("the password is hunter2\n")
    embedder = FakeEmbedder()
    stats = build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    assert stats["files_seen"] == 0
    assert not embedder.seen


def test_only_allowlisted_extensions_are_indexed(tmp_path):
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")
    (tmp_path / "notes.md").write_text("some documentation\n")
    (tmp_path / "config.toml").write_text("value = 1\n")
    (tmp_path / "data.csv").write_text("leak_me,1\n")
    (tmp_path / "dump.sqlite3").write_text("leak_me too\n")
    (tmp_path / "history.bak").write_text("leak_me three\n")
    embedder = FakeEmbedder()
    stats = build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    assert stats["files_seen"] == 3
    assert not any("leak_me" in text for text in embedder.seen)


def test_extensionless_files_need_a_wellknown_name(tmp_path):
    (tmp_path / "Makefile").write_text("all:\n\techo build\n")
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "mystery_blob").write_text("leak_me\n")
    embedder = FakeEmbedder()
    stats = build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    assert stats["files_seen"] == 2
    assert not any("leak_me" in text for text in embedder.seen)


@needs_git
def test_gitignored_files_are_not_indexed(tmp_path):
    _git(tmp_path, "init", "--quiet")
    (tmp_path / ".gitignore").write_text("generated.py\nvendor/\n")
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")
    (tmp_path / "generated.py").write_text("leak_me = 1\n")
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "lib.py").write_text("leak_me = 2\n")
    embedder = FakeEmbedder()
    stats = build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    indexed = dict(
        sqlite3.connect(tmp_path / "idx.db").execute("SELECT path, sha FROM files")
    )
    assert "generated.py" not in indexed
    assert "vendor/lib.py" not in indexed
    assert "app.py" in indexed
    assert stats["files_seen"] == 2  # app.py plus .gitignore itself
    assert not any("leak_me" in text for text in embedder.seen)


@needs_git
def test_secret_blocklist_wins_even_over_git_tracking(tmp_path):
    _git(tmp_path, "init", "--quiet")
    (tmp_path / ".env").write_text("API_KEY=hunter2\n")
    (tmp_path / "server.pem").write_text("hunter2 pem body\n")
    _git(tmp_path, "add", "-f", ".env", "server.pem")
    embedder = FakeEmbedder()
    stats = build_index(tmp_path, embedder=embedder, db_path=tmp_path / "idx.db")
    assert stats["files_seen"] == 0
    assert not any("hunter2" in text for text in embedder.seen)


def test_indexing_degrades_gracefully_outside_a_git_repo(tmp_path):
    # No repo anywhere above tmp_path: the walk must still work, applying the
    # allowlist and blocklist on its own.
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")
    (tmp_path / ".env").write_text("API_KEY=hunter2\n")
    stats = build_index(tmp_path, embedder=FakeEmbedder(), db_path=tmp_path / "idx.db")
    assert stats["files_seen"] == 1


def test_git_failure_inside_a_repo_refuses_to_index(tmp_path, monkeypatch):
    # Inside a repo, git's view IS the .gitignore filter. If the listing
    # fails, indexing anyway would silently upload ignored files -- so the
    # build must fail closed with a clear error, not fail open.
    from cascade.context import semantic_index

    (tmp_path / ".git").mkdir()
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")

    def broken_run(*args, **kwargs):
        raise OSError("git unavailable")

    monkeypatch.setattr(semantic_index.subprocess, "run", broken_run)
    with pytest.raises(semantic_index.SemanticUnavailable):
        build_index(tmp_path, embedder=FakeEmbedder(), db_path=tmp_path / "idx.db")


def test_key_shaped_content_is_screened_out(tmp_path):
    # The name filters cannot see a token INSIDE an ordinarily-named file.
    # High-confidence credential material in the text keeps the whole file
    # out of the index, and the build reports it instead of hiding it.
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")
    (tmp_path / "settings.json").write_text(
        '{"aws_access_key_id": "AKIAIOSFODNN7EXAMPLE"}\n'
    )
    (tmp_path / "notes.md").write_text(
        "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----\n"
    )
    stats = build_index(tmp_path, embedder=FakeEmbedder(), db_path=tmp_path / "idx.db")
    assert stats["files_screened"] == 2
    hits = search(tmp_path / "idx.db", "aws key", embedder=FakeEmbedder(), top_k=5)
    assert all("AKIA" not in hit.text for hit in hits)


def test_api_token_shapes_are_screened_out(tmp_path):
    (tmp_path / "conf.yaml").write_text(
        "openai: sk-proj-abcdefghijklmnopqrstuvwxyz012345\n"
    )
    (tmp_path / "app.py").write_text("def app():\n    return 1\n")
    stats = build_index(tmp_path, embedder=FakeEmbedder(), db_path=tmp_path / "idx.db")
    assert stats["files_screened"] == 1
    assert stats["files_seen"] == 1


# ------------------------------------------------------- index and search --


@pytest.fixture()
def indexed_tree(tmp_path):
    (tmp_path / "geometry.py").write_text(
        "def circle_area(radius):\n    return 3.14159 * radius * radius\n"
    )
    (tmp_path / "network.py").write_text(
        "def fetch_url(url, timeout):\n    return http_get(url, timeout=timeout)\n"
    )
    build_index(tmp_path, embedder=FakeEmbedder(), db_path=tmp_path / "idx.db")
    return tmp_path


def test_search_ranks_by_meaningful_overlap(indexed_tree):
    hits = search(
        indexed_tree / "idx.db",
        "circle area radius",
        embedder=FakeEmbedder(),
        top_k=2,
    )
    assert hits[0].path == "geometry.py"
    assert hits[0].start_line == 1
    assert "circle_area" in hits[0].text
    assert hits[0].score > hits[1].score


def test_reindex_unchanged_tree_embeds_nothing(indexed_tree):
    stats = build_index(
        indexed_tree, embedder=FakeEmbedder(), db_path=indexed_tree / "idx.db"
    )
    assert stats["chunks_embedded"] == 0
    assert stats["files_reindexed"] == 0
    assert stats["files_unchanged"] == 2


def test_reindex_picks_up_a_changed_file(indexed_tree):
    (indexed_tree / "geometry.py").write_text(
        "def sphere_volume(radius):\n    return 4.18879 * radius ** 3\n"
    )
    stats = build_index(
        indexed_tree, embedder=FakeEmbedder(), db_path=indexed_tree / "idx.db"
    )
    assert stats["files_reindexed"] == 1
    hits = search(
        indexed_tree / "idx.db",
        "sphere volume radius",
        embedder=FakeEmbedder(),
        top_k=1,
    )
    assert "sphere_volume" in hits[0].text


def test_deleted_file_leaves_the_index(indexed_tree):
    (indexed_tree / "network.py").unlink()
    build_index(indexed_tree, embedder=FakeEmbedder(), db_path=indexed_tree / "idx.db")
    hits = search(
        indexed_tree / "idx.db", "fetch url timeout", embedder=FakeEmbedder(), top_k=5
    )
    assert all(hit.path != "network.py" for hit in hits)


def test_model_change_wipes_the_index(indexed_tree):
    stats = build_index(
        indexed_tree,
        embedder=FakeEmbedder(),
        model="someone-else/embed-1",
        db_path=indexed_tree / "idx.db",
    )
    # Vectors from two models do not share a space, so everything is rebuilt.
    assert stats["files_reindexed"] == 2
    assert stats["chunks_embedded"] > 0


def test_index_cost_is_reported_when_the_provider_bills(tmp_path):
    (tmp_path / "a.py").write_text("def a():\n    return 1\n")
    stats = build_index(
        tmp_path, embedder=BillingEmbedder(0.0031), db_path=tmp_path / "idx.db"
    )
    assert stats["cost"] == pytest.approx(0.0031)
    assert stats["cost_source"] == REPORTED


def test_index_cost_is_unknown_when_no_receipt_arrives(tmp_path):
    (tmp_path / "a.py").write_text("def a():\n    return 1\n")
    stats = build_index(tmp_path, embedder=FakeEmbedder(), db_path=tmp_path / "idx.db")
    assert stats["cost"] is None
    assert stats["cost_source"] == UNKNOWN


def test_index_lives_outside_the_indexed_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    target = index_path_for(tmp_path / "project")
    assert (tmp_path / "project") not in target.parents
    assert target.suffix == ".db"


# ----------------------------------------------------------- degradation --


def test_search_tool_degrades_without_an_index(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    message = search_tool(tmp_path, "anything")
    assert "no semantic index" in message
    assert "search_code" in message


def test_search_tool_degrades_without_numpy(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    build_index(tmp_path, embedder=FakeEmbedder(), db_path=index_path_for(tmp_path))
    monkeypatch.setattr(
        "cascade.context.semantic_index.load_numpy", lambda: None
    )
    message = search_tool(tmp_path, "anything")
    assert "numpy" in message
    assert "search_code" in message


def test_search_tool_degrades_without_a_key(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    (tmp_path / "a.py").write_text("def a():\n    return 1\n")
    build_index(tmp_path, embedder=FakeEmbedder(), db_path=index_path_for(tmp_path))
    monkeypatch.setattr("cascade.context.semantic_index.openrouter_key", lambda: "")
    message = search_tool(tmp_path, "anything")
    assert "API key" in message
    assert "search_code" in message


def test_search_tool_degrades_on_an_empty_index(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    build_index(tmp_path, embedder=FakeEmbedder(), db_path=index_path_for(tmp_path))
    monkeypatch.setattr("cascade.context.semantic_index.openrouter_key", lambda: "k")
    message = search_tool(tmp_path, "anything")
    assert "empty" in message
    assert "search_code" in message


def test_search_tool_renders_path_lines_and_score(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    (tmp_path / "geometry.py").write_text(
        "def circle_area(radius):\n    return 3.14159 * radius * radius\n"
    )
    build_index(tmp_path, embedder=FakeEmbedder(), db_path=index_path_for(tmp_path))
    monkeypatch.setattr("cascade.context.semantic_index.openrouter_key", lambda: "k")
    monkeypatch.setattr(
        "cascade.context.semantic_index.OpenRouterEmbedder",
        lambda **kwargs: FakeEmbedder(),
    )
    message = search_tool(tmp_path, "circle area")
    assert message.startswith("geometry.py:1-2 (score ")
    assert "circle_area" in message


def test_stored_model_drives_the_query_embedder(indexed_tree):
    stored = dict(
        sqlite3.connect(indexed_tree / "idx.db")
        .execute("SELECT key, value FROM meta")
        .fetchall()
    )
    assert stored["model"] == DEFAULT_MODEL


# ------------------------------------------------------------------ tool --


def test_search_semantic_is_a_registered_read_only_tool():
    import importlib

    from cascade.plugins import file_edit
    from cascade.plugins.registry import get_plugin_registry
    from cascade.tools import build_tool_registry

    # test_plugins_v2 clears the global plugin registry and never restores it,
    # so whether file_edit is registered here depends on test order. Re-running
    # the module-level decorator puts it back without disturbing that test.
    if "file_edit" not in get_plugin_registry():
        importlib.reload(file_edit)

    registry = build_tool_registry()
    tool = registry["search_semantic"]
    assert tool.is_read_only is True
    assert "search_code" in tool.description or "search_code" in str(tool.parameters)


def test_search_semantic_tool_degrades_instead_of_raising(tmp_path, monkeypatch):
    from cascade.plugins.file_edit import FileEditPlugin

    monkeypatch.setenv("CASCADE_SEMANTIC_ROOT", str(tmp_path / "store"))
    monkeypatch.chdir(tmp_path)
    assert "search_code" in FileEditPlugin.search_semantic("anything")
