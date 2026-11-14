"""Verification cannot alter the patch whose success it reports."""
from pathlib import Path
import subprocess

from cascade.swarm.verification import check_candidate
from cascade.swarm.worktree import WorktreeManager


def test_verification_preserves_deliberate_lockfile_and_binary_changes(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (tmp_path / "uv.lock").write_text("old")
    (tmp_path / "binary").write_bytes(b"\x00old\r\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    manager = WorktreeManager(cwd=str(tmp_path))
    try:
        root = Path(manager.prepare("worker").path)
        (root / "uv.lock").write_text("intentional dependency change")
        (root / "binary").write_bytes(b"\x00new\r\n")
        def checks():
            (root / "uv.lock").write_text("test runner churn")
            return "green", 0
        assert check_candidate(str(root), checks) == ("green", 0)
        assert (root / "uv.lock").read_text() == "intentional dependency change"
        assert (root / "binary").read_bytes() == b"\x00new\r\n"
        assert "uv.lock" in manager.diff_patch(str(root))
        def bad_checks():
            (root / "binary").write_bytes(b"changed by test")
            return "green", 0
        output, code = check_candidate(str(root), bad_checks)
        assert code != 0 and "modified source" in output
        assert (root / "binary").read_bytes() == b"\x00new\r\n"
    finally:
        manager.cleanup()


def _worker(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (tmp_path / "app.py").write_text("old\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    manager = WorktreeManager(cwd=str(tmp_path))
    return manager, Path(manager.prepare("worker").path)


def test_files_a_green_check_creates_are_its_output_not_a_rewrite(tmp_path):
    # pytest --cov and hypothesis write these into any repo that does not
    # ignore them, which is most repos and Cascade itself.
    manager, root = _worker(tmp_path)
    try:
        (root / "app.py").write_text("new\n")
        outputs = (".coverage", "coverage/lcov.info", ".hypothesis/examples/ab/cd")
        def checks():
            for name in outputs:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("report")
            return "green", 0
        assert check_candidate(str(root), checks) == ("green", 0)
        assert not any((root / name).exists() for name in outputs)
        assert (root / "app.py").read_text() == "new\n"
        assert manager.diff_patch(str(root)).count("diff --git") == 1
    finally:
        manager.cleanup()


def test_rewriting_or_deleting_any_candidate_file_still_voids_the_verdict(tmp_path):
    manager, root = _worker(tmp_path)
    try:
        (root / "added.py").write_text("candidate\n")
        def rewrite_new_file():
            (root / "added.py").write_text("rewritten\n")
            return "green", 0
        def delete_tracked_file():
            (root / "app.py").unlink()
            return "green", 0
        for checks, path in ((rewrite_new_file, "added.py"), (delete_tracked_file, "app.py")):
            output, code = check_candidate(str(root), checks)
            assert code != 0 and path in output
        assert (root / "added.py").read_text() == "candidate\n"
        assert (root / "app.py").read_text() == "old\n"
    finally:
        manager.cleanup()
