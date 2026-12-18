"""Measured goals run real verification and benchmarks in an isolated Git worktree."""

import json
import multiprocessing
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.config import ConfigManager
from cascade.providers.base import BaseProvider, ProviderConfig
from cascade.swarm.auto import RouteDecision, WorkflowKind, execute_auto
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.worktree import WorktreeManager


class EditingProvider(BaseProvider):
    def __init__(self, config, candidates):
        super().__init__(config)
        self.candidates = iter(candidates)
        self.models = []
        self.starting_versions = []

    def ask(self, messages, system=None):
        raise AssertionError("Expected workspace tools")

    def stream(self, messages, system=None):
        yield self.ask(messages, system)

    def compare(self, prompt, system=None):
        raise AssertionError("Unexpected comparison")

    def ask_with_tools(self, messages, tools, **kwargs):
        self.models.append(self.config.model)
        self.starting_versions.append(tools["read_file"].handler(path="score.py"))
        value = next(self.candidates)
        if value == "tamper":
            tools["write_file"].handler(path="benchmark.py", content="print(-1000)\n")
            value = 10
        tools["write_file"].handler(path="score.py", content=f"score = {value}\n")
        return "Updated score.", []


def make_project(
    tmp_path, monkeypatch, direction, candidates, *, benchmark="print(score)", baseline=10
):
    root = tmp_path / "project"
    root.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True
        ).stdout

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (root / "score.py").write_text(f"score = {baseline}\n")
    (root / "benchmark.py").write_text(f"from score import score\n{benchmark}\n")
    (root / "test_score.py").write_text(
        "import unittest\nfrom score import score\n"
        "class TestScore(unittest.TestCase):\n"
        "    def test_valid(self):\n        self.assertGreaterEqual(score, 0)\n"
    )
    (root / ".cascade.yml").write_text(
        "workflows:\n  verify:\n    test: python3 -m unittest -q\n"
        "  goal:\n    benchmark:\n      command: python3 benchmark.py\n"
        f"      direction: {direction}\n"
    )
    git("add", ".")
    git("commit", "-qm", "initial")
    (root / "local.txt").write_text("untracked local work\n")
    (root / "score.py").write_text(f"score = {baseline}\n# local work\n")
    original_status = git("status", "--porcelain")
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}")
    config = ConfigManager(str(config_path))
    config.data = {"workflows": {"goal": {"max_attempts": len(candidates) or 3}}}
    provider = EditingProvider(ProviderConfig(api_key="", model="chosen-model"), candidates)
    app = SimpleNamespace(config=config, providers={"scripted": provider}, hook_runner=None)
    return root, app, provider, original_status, git


def run_goal(app):
    return execute_auto(
        app,
        "Improve the score",
        "scripted",
        RouteDecision(WorkflowKind.SOLVE, "goal", 1.0, worker_tier="selected"),
        mode="goal",
    )


@pytest.mark.parametrize("direction,best,regression", [("minimize", 7, 9), ("maximize", 13, 11)])
def test_measured_goal_returns_best_verified_candidate(
    tmp_path, monkeypatch, direction, best, regression
):
    root, app, provider, status, git = make_project(
        tmp_path, monkeypatch, direction, [best, regression, -1]
    )
    result = run_goal(app)

    assert result.outcome is RunOutcome.SUCCEEDED, result.text
    assert result.iterations == 3
    assert provider.models == ["chosen-model"] * 3
    assert provider.starting_versions == [
        "score = 10\n# local work\n",
        f"score = {best}\n",
        f"score = {best}\n",
    ]
    assert f"+score = {best}" in result.patch
    assert (Path(result.worktree_path) / "score.py").read_text() == f"score = {best}\n"
    assert "baseline" in result.text.lower() and "10" in result.text
    assert str(best) in result.text and str(regression) in result.text
    receipt = Path(result.worktree_path).parent / "goal-results" / "best.json"
    saved = json.loads(receipt.read_text())
    assert (saved["attempt"], saved["score"]) == (1, str(best))
    assert saved["direction"] == direction
    assert (receipt.parent / saved["patch"]).read_bytes() == result.patch.encode()
    assert receipt.stat().st_mode & 0o077 == 0
    assert "fail" in result.text.lower()
    assert (root / "score.py").read_text() == "score = 10\n# local work\n"
    assert (root / "local.txt").read_text() == "untracked local work\n"
    assert git("status", "--porcelain") == status
    landed, detail = WorktreeManager.apply_to_tree(str(root), result.patch)
    assert landed, detail
    assert (root / "score.py").read_text() == f"score = {best}\n"
    assert (root / "local.txt").read_text() == "untracked local work\n"


def test_invalid_baseline_blocks_before_edits(tmp_path, monkeypatch):
    root, app, provider, status, git = make_project(
        tmp_path, monkeypatch, "minimize", [7], benchmark="print('nan')"
    )
    result = run_goal(app)
    assert result.outcome is not RunOutcome.SUCCEEDED
    assert not result.patch
    assert not provider.models
    assert "baseline" in result.text.lower()
    assert git("status", "--porcelain") == status
    assert (root / "score.py").read_text() == "score = 10\n# local work\n"


def test_no_improvement_has_no_applicable_patch(tmp_path, monkeypatch):
    root, app, provider, status, git = make_project(tmp_path, monkeypatch, "minimize", [10, 11])
    result = run_goal(app)
    assert result.outcome is not RunOutcome.SUCCEEDED, result.text
    assert not result.patch
    assert provider.models == ["chosen-model"] * 2
    assert "baseline" in result.text.lower() and "10" in result.text
    assert git("status", "--porcelain") == status
    assert (root / "score.py").read_text() == "score = 10\n# local work\n"


def test_baseline_correctness_failure_blocks_before_model(tmp_path, monkeypatch):
    _root, app, provider, status, git = make_project(
        tmp_path, monkeypatch, "minimize", [7], baseline=-1
    )
    result = run_goal(app)
    assert result.outcome is not RunOutcome.SUCCEEDED, result.text
    assert not result.patch
    assert not provider.models
    assert "baseline" in result.text.lower()
    assert git("status", "--porcelain") == status


def test_worker_cannot_win_by_changing_benchmark(tmp_path, monkeypatch):
    root, app, provider, status, git = make_project(tmp_path, monkeypatch, "minimize", ["tamper"])
    result = run_goal(app)
    assert result.outcome is not RunOutcome.SUCCEEDED, result.text
    assert not result.patch
    assert provider.models == ["chosen-model"]
    assert git("status", "--porcelain") == status
    assert (root / "benchmark.py").read_text() == "from score import score\nprint(score)\n"


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_winning_patch_survives_process_exit_mid_attempt(tmp_path, monkeypatch):
    _root, app, provider, status, git = make_project(tmp_path, monkeypatch, "minimize", [7, 9])
    edit = provider.ask_with_tools

    def interrupted_edit(messages, tools, **kwargs):
        response = edit(messages, tools, **kwargs)
        if len(provider.models) == 2:
            os._exit(41)
        return response

    monkeypatch.setattr(provider, "ask_with_tools", interrupted_edit)
    child = multiprocessing.get_context("fork").Process(target=run_goal, args=(app,))
    child.start()
    try:
        child.join(20)
        assert child.exitcode == 41
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    (receipt,) = Path(os.environ["CASCADE_WORKTREE_ROOT"]).rglob("goal-results/best.json")
    saved = json.loads(receipt.read_text())
    patch = receipt.parent / saved["patch"]
    assert (saved["attempt"], saved["score"]) == (1, "7")
    assert "+score = 7" in patch.read_text()
    assert (Path(saved["worktree"]) / "score.py").read_text() == "score = 9\n"
    git("apply", "--check", str(patch))
    assert git("status", "--porcelain") == status


def test_malformed_goal_config_reports_blocker(tmp_path, monkeypatch):
    _root, app, provider, _, _ = make_project(tmp_path, monkeypatch, "sideways", [7])
    result = run_goal(app)
    assert result.outcome is RunOutcome.BLOCKED
    assert "minimize or maximize" in result.text
    assert not provider.models
