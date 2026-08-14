import subprocess
from pathlib import Path

from cascade.swarm.worktree import WorktreeManager


def _git(repo, *args):
    subprocess.run(
        ("git", *args),
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def test_snapshot_discards_untracked_runtime_artifacts(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "app.py").write_text("VALUE = 1\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-qm", "baseline")

    manager = WorktreeManager(cwd=str(repo))
    prepared = manager.prepare("worker")
    root = Path(prepared.path)
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "app.cpython-313.pyc").write_bytes(b"generated")
    pytest_cache = root / ".pytest_cache"
    pytest_cache.mkdir()
    (pytest_cache / "README.md").write_text("generated")
    (root / "app.py").write_text("VALUE = 2\n")
    # Agent/workspace diff probes commonly mark untracked files intent-to-add;
    # the artifact filter must handle that state as well as plain `??` files.
    _git(root, "add", "-N", ".")

    snapshot = manager.capture_snapshot(prepared.path)

    assert snapshot.changed_files == ("app.py",)
    assert not cache.exists()
    assert not pytest_cache.exists()
    assert "pycache" not in manager.diff_patch(prepared.path)
    manager.cleanup()


def test_changed_files_omit_bytecode_tracked_in_the_baseline(tmp_path):
    """A regenerated .pyc that is committed in the baseline is not a change.

    The untracked-artifact sweep only removes files ABSENT from the baseline,
    so a __pycache__/*.pyc that is tracked (committed) survives it and, once
    the worker's run rewrites the bytecode, shows up as modified. The live bug
    listed a run's changed files as ['__pycache__/slug.cpython-313.pyc',
    'slug.py'] -- bytecode noise the user never wrote.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "slug.py").write_text("VALUE = 1\n")
    cache = repo / "__pycache__"
    cache.mkdir()
    (cache / "slug.cpython-313.pyc").write_bytes(b"old-bytecode")
    _git(repo, "add", "slug.py", "__pycache__/slug.cpython-313.pyc")
    _git(repo, "commit", "-qm", "baseline")

    manager = WorktreeManager(cwd=str(repo))
    prepared = manager.prepare("worker")
    root = Path(prepared.path)
    # The worker edits a real file; running Python rewrites the tracked bytecode.
    (root / "slug.py").write_text("VALUE = 2\n")
    (root / "__pycache__" / "slug.cpython-313.pyc").write_bytes(b"new-bytecode")

    snapshot = manager.capture_snapshot(prepared.path)

    assert snapshot.changed_files == ("slug.py",)
    manager.cleanup()


def test_a_crlf_file_does_not_break_worktree_preparation(tmp_path):
    """Dirty CRLF state must survive the round trip into a worktree.

    Reading git's output through Python's text mode decodes with universal
    newlines, which rewrites every CRLF to LF. The resulting patch no longer
    matches the CRLF file it was taken from, so `git apply` rejects it -- and
    because every worktree is prepared by applying that patch, a single CRLF
    file anywhere in the repository failed every task in a run before a model
    was ever called.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "sites.txt").write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    _git(repo, "add", "sites.txt")
    _git(repo, "commit", "-qm", "baseline")

    # The uncommitted edit a run has to carry into every worktree.
    (repo / "sites.txt").write_bytes(b"alpha\r\nbeta\r\n")

    manager = WorktreeManager(cwd=str(repo))
    prepared = manager.prepare("worker")

    assert (Path(prepared.path) / "sites.txt").read_bytes() == b"alpha\r\nbeta\r\n"


def test_a_worker_can_read_gitignored_project_files_but_not_write_them(tmp_path):
    """A worktree only carries what git tracks.

    Captured data, fixtures and credential files are kept out of version
    control precisely because they are large or secret, so they never reach a
    worktree -- and a task told to read them was told the files do not exist.
    They do: they are in the project the worktree was cut from. Reading it is
    allowed, writing to it is not, and neither is wandering off it.
    """
    from cascade.swarm.workspace import WorkspaceTools, _source_repo_of

    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / ".gitignore").write_text("data/\n")
    (repo / "app.py").write_text("VALUE = 1\n")
    _git(repo, "add", ".gitignore", "app.py")
    _git(repo, "commit", "-qm", "baseline")
    (repo / "data" / "capture.har").write_text("{\"log\": {}}")

    manager = WorktreeManager(cwd=str(repo))
    worktree = Path(manager.prepare("worker").path)

    assert not (worktree / "data").exists(), "premise: ignored inputs are absent"

    tools = WorkspaceTools(str(worktree), source_root=_source_repo_of(str(worktree)))

    assert tools.read_file(str(repo / "data" / "capture.har")) == '{"log": {}}'
    assert "Error" not in tools.list_files(str(repo / "data"))[0]

    # Writes stay inside the worktree, and reads stay inside the project.
    assert "escapes workspace" in tools.write_file(str(repo / "data" / "x"), "x")
    assert "escapes workspace" in tools.read_file(str(tmp_path / "elsewhere.txt"))


def test_without_a_source_repo_reads_stay_confined(tmp_path):
    """The widening is opt-in: no source root, no change in reach."""
    from cascade.swarm.workspace import WorkspaceTools

    root = tmp_path / "box"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("secret")

    tools = WorkspaceTools(str(root))

    assert "escapes workspace" in tools.read_file(str(tmp_path / "outside.txt"))
