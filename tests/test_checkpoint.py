"""Per-turn workspace snapshots, exercised against real git repositories.

Every test runs real git in a temp repo: a snapshot tool asserted against mocks
proves nothing about whether it can actually bring your files back.
"""

import subprocess

import pytest

from cascade.history.checkpoint import (
    REF_PREFIX,
    capture,
    changed_since,
    created_since,
    is_repo,
    list_checkpoints,
    prune,
    restore,
)


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False,
    )


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "work"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "Test")
    (path / "tracked.py").write_text("original\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "initial")
    return path


def test_a_non_repo_yields_nothing(tmp_path):
    assert not is_repo(str(tmp_path))
    assert capture(str(tmp_path), "s1", 1) is None
    assert list_checkpoints(str(tmp_path)) == []


def test_a_clean_tree_snapshots_the_same_content_as_head(repo):
    """Uniform behaviour: always a snapshot commit, clean tree or not."""
    checkpoint = capture(str(repo), "s1", 1)
    assert checkpoint is not None
    snapshot_tree = _git(repo, "rev-parse", f"{checkpoint.sha}^{{tree}}").stdout
    head_tree = _git(repo, "rev-parse", "HEAD^{tree}").stdout
    assert snapshot_tree == head_tree


def test_a_dirty_tree_is_snapshotted_without_disturbing_it(repo):
    (repo / "tracked.py").write_text("modified\n")
    checkpoint = capture(str(repo), "s1", 1)

    assert checkpoint is not None
    # The working tree is untouched: stash create does not stash.
    assert (repo / "tracked.py").read_text() == "modified\n"
    # And it stays invisible to the user's own stash list.
    assert _git(repo, "stash", "list").stdout.strip() == ""


def test_untracked_files_are_captured(repo):
    """The case that matters most: a file the turn created has no other copy.

    cline misses these -- it uses `git stash create` without -u, and then its
    restore deletes them with `clean -fd`. (`stash create -u` would not have
    helped: git accepts the flag and silently ignores it.)
    """
    (repo / "brand_new.py").write_text("fresh\n")
    checkpoint = capture(str(repo), "s1", 1)

    listing = _git(repo, "ls-tree", "-r", "--name-only", checkpoint.sha).stdout
    assert "brand_new.py" in listing


def test_restore_brings_back_a_clobbered_file(repo):
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("the model wrecked this\n")

    restored, created = restore(str(repo), checkpoint)

    assert restored == ["tracked.py"]
    assert created == []
    assert (repo / "tracked.py").read_text() == "original\n"


def test_restore_reports_new_files_but_never_deletes_them(repo):
    """An unwanted new file is a nuisance; a deleted one is a catastrophe."""
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("changed\n")
    (repo / "made_by_the_turn.py").write_text("new\n")
    _git(repo, "add", "-A")

    restored, created = restore(str(repo), checkpoint)

    assert "tracked.py" in restored
    assert created == ["made_by_the_turn.py"]
    assert (repo / "made_by_the_turn.py").exists()
    assert (repo / "tracked.py").read_text() == "original\n"


def test_restore_refuses_an_unknown_object(repo):
    from cascade.history.checkpoint import Checkpoint

    bogus = Checkpoint("s1", 1, "0" * 40, f"{REF_PREFIX}/s1/1")
    (repo / "tracked.py").write_text("keep me\n")

    assert restore(str(repo), bogus) == ([], [])
    assert (repo / "tracked.py").read_text() == "keep me\n"


def test_checkpoints_list_newest_turn_first(repo):
    for turn in (1, 2, 3):
        (repo / "tracked.py").write_text(f"v{turn}\n")
        capture(str(repo), "s1", turn)

    assert [c.turn for c in list_checkpoints(str(repo), "s1")] == [3, 2, 1]


def test_checkpoints_are_scoped_per_session(repo):
    capture(str(repo), "alpha", 1)
    (repo / "tracked.py").write_text("b\n")
    capture(str(repo), "beta", 1)

    assert [c.session_id for c in list_checkpoints(str(repo), "alpha")] == ["alpha"]
    assert len(list_checkpoints(str(repo))) == 2


def test_snapshots_are_invisible_to_ordinary_git(repo):
    (repo / "tracked.py").write_text("changed\n")
    capture(str(repo), "s1", 1)

    assert _git(repo, "stash", "list").stdout.strip() == ""
    assert "cascade" not in _git(repo, "branch", "--list").stdout


def test_changed_and_created_are_distinguished(repo):
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("edited\n")
    (repo / "added.py").write_text("added\n")
    _git(repo, "add", "-A")

    assert set(changed_since(str(repo), checkpoint)) == {"tracked.py", "added.py"}
    assert created_since(str(repo), checkpoint) == ["added.py"]


def test_prune_keeps_the_newest_and_drops_the_rest(repo):
    for turn in range(1, 8):
        (repo / "tracked.py").write_text(f"v{turn}\n")
        capture(str(repo), "s1", turn)

    assert prune(str(repo), "s1", keep=3) == 4
    assert [c.turn for c in list_checkpoints(str(repo), "s1")] == [7, 6, 5]


def test_prune_is_a_no_op_below_the_limit(repo):
    capture(str(repo), "s1", 1)
    assert prune(str(repo), "s1", keep=100) == 0
    assert len(list_checkpoints(str(repo), "s1")) == 1


def test_a_restored_file_survives_gc(repo):
    """The ref is what keeps a dangling stash object alive."""
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("wrecked\n")
    _git(repo, "gc", "--prune=now", "-q")

    restored, _ = restore(str(repo), checkpoint)
    assert restored == ["tracked.py"]
    assert (repo / "tracked.py").read_text() == "original\n"


# -- the /rewind command ---------------------------------------------------


def _handler(repo, session_id="s1"):
    from unittest.mock import MagicMock

    from cascade.commands import CommandHandler

    handler = CommandHandler.__new__(CommandHandler)
    app = MagicMock()
    app.state.cwd = str(repo)
    app.state.session_id = session_id
    handler.app = app
    handler._posted = []
    handler._post_system = handler._posted.append
    return handler


def test_rewind_lists_snapshots(repo):
    capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("changed\n")

    handler = _handler(repo)
    handler._cmd_rewind([])

    out = handler._posted[-1]
    assert "turn 1" in out
    assert "1 file(s) changed since" in out


def test_rewind_with_no_snapshots_says_so(repo):
    handler = _handler(repo)
    handler._cmd_rewind([])
    assert "No snapshots" in handler._posted[-1]


def test_rewind_restores_and_reports(repo):
    capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("wrecked by the model\n")
    (repo / "junk.py").write_text("also new\n")

    handler = _handler(repo)
    handler._cmd_rewind(["1"])

    assert (repo / "tracked.py").read_text() == "original\n"
    # Never deletes what it did not snapshot.
    assert (repo / "junk.py").exists()
    out = handler._posted[-1]
    assert "Restored 1 file(s)" in out
    assert "junk.py" in out


def test_rewind_snapshots_the_state_it_is_undoing(repo):
    """Rewinding is itself a change, so it must be undoable."""
    capture(str(repo), "s1", 1)
    (repo / "tracked.py").write_text("work worth keeping\n")

    handler = _handler(repo)
    handler._cmd_rewind(["1"])

    points = list_checkpoints(str(repo), "s1")
    assert len(points) == 2
    newest = max(points, key=lambda c: c.turn)
    blob = subprocess.run(
        ["git", "show", f"{newest.sha}:tracked.py"],
        cwd=repo, capture_output=True, text=True,
    ).stdout
    assert blob == "work worth keeping\n"


def test_rewind_rejects_an_unknown_turn(repo):
    capture(str(repo), "s1", 1)
    handler = _handler(repo)
    handler._cmd_rewind(["99"])
    assert "No snapshot for turn 99" in handler._posted[-1]


def test_rewind_rejects_a_non_number(repo):
    capture(str(repo), "s1", 1)
    handler = _handler(repo)
    handler._cmd_rewind(["yesterday"])
    assert "not a turn number" in handler._posted[-1]


def test_restore_does_not_touch_the_index(repo):
    """git checkout <sha> -- path stages what it restores; writing the blob does not."""
    (repo / "untracked.md").write_text("wip\n")
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "untracked.md").write_text("wrecked\n")
    (repo / "tracked.py").write_text("wrecked\n")

    restore(str(repo), checkpoint)

    status = _git(repo, "status", "--short").stdout
    # Still untracked, not staged -- the user's index is their business.
    assert "?? untracked.md" in status
    assert "A  untracked.md" not in status
    assert (repo / "untracked.md").read_text() == "wip\n"


def test_restore_handles_nested_paths(repo):
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("deep\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "nested")
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "pkg" / "mod.py").write_text("wrecked\n")

    restored, _ = restore(str(repo), checkpoint)
    assert "pkg/mod.py" in restored
    assert (repo / "pkg" / "mod.py").read_text() == "deep\n"


def test_restore_recreates_a_file_the_turn_deleted(repo):
    checkpoint = capture(str(repo), "s1", 1)
    (repo / "tracked.py").unlink()

    restored, _ = restore(str(repo), checkpoint)
    assert restored == ["tracked.py"]
    assert (repo / "tracked.py").read_text() == "original\n"
