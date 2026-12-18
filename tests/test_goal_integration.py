"""Exercise goal mode through the real isolated solve and verification loop."""

import subprocess

import pytest
from types import SimpleNamespace

from cascade.config import ConfigManager
from cascade.providers.base import BaseProvider, ProviderConfig
from cascade.swarm.auto import RouteDecision, WorkflowKind, execute_auto
from cascade.swarm.outcome import RunOutcome


class GoalProvider(BaseProvider):
    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def ask(self, messages, system=None):
        raise AssertionError("Goal worker must use workspace tools")

    def stream(self, messages, system=None):
        yield self.ask(messages, system)

    def compare(self, prompt, system=None):
        raise AssertionError("No comparison is expected")

    def ask_with_tools(self, messages, tools, **kwargs):
        self.calls.append((self.config.model, messages[-1]["content"]))
        if len(self.calls) == 1:
            tools["write_file"].handler(path="answer.py", content="def answer():\n    return 1\n")
        else:
            tools["write_file"].handler(path="answer.py", content="def answer():\n    return 42\n")
        return "Updated answer.", []


@pytest.mark.parametrize("attempt_limit", [1, 3])
def test_goal_retries_failed_verification_with_selected_model(tmp_path, monkeypatch, attempt_limit):
    root = tmp_path / "project"
    root.mkdir()

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (root / "answer.py").write_text("def answer():\n    return 0\n")
    (root / "test_answer.py").write_text(
        "import unittest\nfrom answer import answer\n"
        "class TestAnswer(unittest.TestCase):\n"
        "    def test_answer(self):\n        self.assertEqual(answer(), 42)\n"
    )
    (root / ".cascade.yml").write_text("workflows:\n  verify:\n    test: python3 -m unittest -q\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    (root / "local.txt").write_text("preserve local work\n")
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"workflows:\n  goal:\n    max_attempts: {attempt_limit}\n")
    config = ConfigManager(str(config_file))
    provider = GoalProvider(ProviderConfig(api_key="", model="chosen-model"))
    app = SimpleNamespace(config=config, providers={"scripted": provider}, hook_runner=None)

    result = execute_auto(
        app,
        "Make answer return 42",
        "scripted",
        RouteDecision(WorkflowKind.SOLVE, "goal", 1.0, worker_tier="selected"),
        mode="goal",
    )

    assert "python3 -m unittest -q" in result.text
    if attempt_limit == 1:
        assert result.outcome is RunOutcome.FAILED, result.text
        assert result.iterations == len(provider.calls) == 1
    else:
        assert result.outcome is RunOutcome.SUCCEEDED, result.text
        assert "failed → passed" in result.text
        assert result.iterations == 2
        assert [model for model, _ in provider.calls] == ["chosen-model", "chosen-model"]
        assert "1 != 42" in provider.calls[1][1]
        assert "answer.py" in result.changed_files
        assert "return 42" in result.patch
    assert (root / "answer.py").read_text() == "def answer():\n    return 0\n"
    assert (root / "local.txt").read_text() == "preserve local work\n"
    assert git("status", "--porcelain").stdout.strip() == "?? local.txt"
