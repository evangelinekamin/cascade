"""Production planning, worker tools, verification, supervision and landing.

Only the model response is scripted. Git, role configuration, tools, subprocess
checks and persisted run state are real, so this catches disconnected layers.
"""
import json
import subprocess
from types import SimpleNamespace

from cascade.config import ConfigManager
from cascade.providers.base import BaseProvider, ProviderConfig
from cascade.providers.usage import Usage
from cascade.swarm.auto import RouteDecision, WorkflowKind, execute_auto
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.service import run_objective, land_result


class ScriptedProvider(BaseProvider):
    visits = []

    def ask(self, messages, system=None):
        raise AssertionError("The supervisor must inspect files using tools")

    def stream(self, messages, system=None):
        yield self.ask(messages, system)

    def compare(self, prompt, system=None):
        raise AssertionError("No competition is needed")

    def ask_with_tools(self, messages, tools, **kwargs):
        self._last_usage = Usage(input=100, output=20, cost=0.001)
        self._last_rounds = 1
        self.visits.append(self.config.model)
        if "launch_cascade" in tools:
            assert "local notes" in tools["read_file"].handler(path="notes.txt")
            tools["launch_cascade"].handler(tasks=[
                {"id": "core", "description": "Implement core", "prompt": "Implement core",
                 "owns": ["core.py"]},
                {"id": "client", "description": "Implement client", "prompt": "Implement client",
                 "depends_on": ["core"], "owns": ["client.py"]},
            ], budget="quick")
            return "Building the core, then its client.", []
        if "write_file" in tools:
            assert self.config.model == "worker"
            if "Implement client" in messages[-1]["content"]:
                assert "return 42" in tools["read_file"].handler(path="core.py")
                tools["write_file"].handler(path="client.py", content="from core import answer\nvalue = answer()\n")
            else:
                tools["write_file"].handler(path="core.py", content="def answer():\n    return 42\n")
            return "Implemented.", []
        assert self.config.model == "planner"
        assert "value = answer()" in tools["read_file"].handler(path="client.py")
        return json.dumps({"tasks": [], "done": True}), []


def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (root / "test_app.py").write_text(
        "import unittest\nfrom pathlib import Path\n"
        "class Tests(unittest.TestCase):\n"
        "    def test_core(self):\n"
        "        if not Path('core.py').exists():\n            self.skipTest('not yet implemented')\n"
        "        from core import answer\n        self.assertEqual(answer(), 42)\n"
        "    def test_client_when_present(self):\n"
        "        if Path('client.py').exists():\n"
        "            from client import value\n            self.assertEqual(value, 42)\n"
    )
    (root / "notes.txt").write_text("committed notes\n")
    (root / ".cascade.yml").write_text("workflows:\n  verify:\n    test: python3 -m unittest -q\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    (root / "notes.txt").write_text("local notes: do not overwrite\n")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}")
    config = ConfigManager(str(config_path))
    config.data = {"modes": {name: {"provider": "scripted", "model": model}
                           for name, model in [("plan", "planner"), ("build", "worker"),
                                               ("test", "worker")]}}
    ScriptedProvider.visits = []
    app = SimpleNamespace(config=config, providers={"scripted": ScriptedProvider(
        ProviderConfig(api_key="", model="chat"))}, hook_runner=None)
    return root, app


def test_shared_service_uses_requested_project_and_lands_once(tmp_path):
    root, app = project(tmp_path)
    result, reply, planning, roles = run_objective(app, "Build core and client", root=str(root))
    assert result.outcome is RunOutcome.SUCCEEDED, result.error
    assert result.objective_complete is True
    assert ScriptedProvider.visits == ["planner", "worker", "worker", "planner"]
    assert planning.cost == 0.001
    assert not (root / "client.py").exists()
    applied, note = land_result(result, str(root))
    assert applied, note
    assert (root / "client.py").exists()
    assert (root / "notes.txt").read_text() == "local notes: do not overwrite\n"
    applied, note = land_result(result, str(root))
    assert not applied and "already applied" in note


def test_automatic_cascade_reaches_the_same_verified_result(tmp_path, monkeypatch):
    root, app = project(tmp_path)
    monkeypatch.chdir(root)
    result = execute_auto(app, "Build core and client", "scripted",
                          RouteDecision(WorkflowKind.CASCADE, "dependent changes", 1.0))
    assert result.outcome is RunOutcome.SUCCEEDED, result.text
    assert "Applied cascade run" in result.text
    assert (root / "client.py").exists()
    assert ScriptedProvider.visits == ["planner", "worker", "worker", "planner"]
    assert result.cost >= 0.004
