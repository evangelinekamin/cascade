"""Which files changed in a folder that is not a git repository."""

from cascade.history import fs_snapshot
from cascade.history.fs_snapshot import fingerprint, files_changed


def test_created_edited_and_deleted_files_are_named(tmp_path):
    (tmp_path / "keep.txt").write_text("same")
    (tmp_path / "edit.txt").write_text("before")
    (tmp_path / "gone.txt").write_text("x")
    before = fingerprint(str(tmp_path))

    (tmp_path / "edit.txt").write_text("after, and longer")
    (tmp_path / "gone.txt").unlink()
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "new.py").write_text("x = 1\n")

    assert files_changed(before, fingerprint(str(tmp_path))) == ["edit.txt", "gone.txt", "pkg/new.py"]


def test_caches_and_vcs_internals_are_not_the_work(tmp_path):
    before = fingerprint(str(tmp_path))
    for junk in ("__pycache__", ".pytest_cache", "node_modules", ".git"):
        (tmp_path / junk).mkdir()
        (tmp_path / junk / "f").write_text("noise")

    assert files_changed(before, fingerprint(str(tmp_path))) == []


def test_a_folder_too_large_to_compare_is_unknown_not_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(fs_snapshot, "MAX_FILES", 3)
    for index in range(5):
        (tmp_path / f"f{index}").write_text("x")

    assert fingerprint(str(tmp_path)) is None
