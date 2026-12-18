"""Hard process exit, not a caught exception, exercises durable worker recovery."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from cascade.providers.base import ProviderConfig
from cascade.providers.openrouter import OpenRouterProvider
from cascade.swarm.solve import run_verified_task
from cascade.swarm.worker_session import WorkerSession

CHILD = r'''
import json, os, sys
from pathlib import Path
import httpx
from cascade.providers.base import ProviderConfig
from cascade.providers.openrouter import OpenRouterProvider
from cascade.swarm.solve import run_verified_task
root, command, pointer = sys.argv[1:]
p = OpenRouterProvider(ProviderConfig(api_key="test", model="checkpoint-test", stream_tool_loop=False))
p.get_fallback_model = lambda: None
calls = 0
def handler(request):
    global calls
    calls += 1
    if calls > 1:
        os._exit(73)
    return httpx.Response(200, json={"choices":[{"finish_reason":"tool_calls", "message":{
        "role":"assistant", "content":None,"tool_calls":[{"id":"saved-write","type":"function",
        "function":{"name":"write_file","arguments":json.dumps({"path":"result.py","content":"value = 2\n"})}}]}}]})
p.client = httpx.Client(transport=httpx.MockTransport(handler))
run_verified_task(p,root,"Set value to 2",command,bulk_model=p.config.model,frontier_model=p.config.model,
    max_iterations=3,max_rounds=4,escalate=False,
    on_progress=lambda stage,detail: Path(pointer).write_text(detail) if stage=="checkpoint" else None)
'''


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "result.py").write_text("value = 1\n")
    (repo / "test_result.py").write_text(
        "import unittest\nfrom result import value\n"
        "class Check(unittest.TestCase):\n    def test_value(self): self.assertEqual(value, 2)\n")
    for args in [("init", "-q"), ("config", "user.email", "test@example.invalid"),
                 ("config", "user.name", "test"), ("add", "."), ("commit", "-qm", "base")]:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    command = f"{shlex.quote(sys.executable)} -B -m unittest -q"
    pointer = tmp_path / "checkpoint-path"
    child = subprocess.run([sys.executable, "-B", "-c", CHILD, str(repo), command, str(pointer)],
                           env=dict(os.environ), timeout=20, capture_output=True, text=True, check=False)
    assert child.returncode == 73, child.stderr
    return repo, command, Path(pointer.read_text())


def test_hard_exit_resumes_evidence_and_original_test_contract(interrupted):
    repo, command, checkpoint = interrupted
    assert (repo / "result.py").read_text() == "value = 2\n"
    assert checkpoint.stat().st_mode & 0o077 == 0
    saved = json.loads(checkpoint.read_text())
    assert saved["attempts_used"] == 1 and saved["current"]
    (repo / "test_result.py").write_text("# weakened check\n")
    session = WorkerSession.load(checkpoint)
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": "The retained change is complete."}}]})

    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="checkpoint-test", stream_tool_loop=False))
    provider.client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        result, *_ = run_verified_task(provider, str(repo), "Set value to 2", command,
            bulk_model=provider.config.model, frontier_model=provider.config.model,
            max_iterations=3, max_rounds=4, escalate=False, worker_session=session)
        assert result.passed
        assert session.attempts_used == 2
        assert "Wrote result.py" in json.dumps(requests[0])
        assert "self.assertEqual(value, 2)" in (repo / "test_result.py").read_text()
        assert json.loads(checkpoint.read_text())["status"] == "succeeded"
    finally:
        session.release()
    with pytest.raises(ValueError, match="interrupted"):
        WorkerSession.load(checkpoint)


def test_resume_refuses_concurrency_changed_head_and_larger_budget(interrupted):
    repo, command, checkpoint = interrupted
    session = WorkerSession.load(checkpoint)
    try:
        with pytest.raises(ValueError, match="already in use"):
            WorkerSession.load(checkpoint)
        with pytest.raises(ValueError, match="increase"):
            session.validate(str(repo), "Set value to 2", command, 4, 4)
        session.attempts_used = 3
        with pytest.raises(ValueError, match="exhausted"):
            session.validate(str(repo), "Set value to 2", command, 3, 4)
        session.attempts_used = 1
        subprocess.run(["git", "commit", "--allow-empty", "-qm", "new base"], cwd=repo, check=True)
        with pytest.raises(ValueError, match="HEAD changed"):
            session.validate(str(repo), "Set value to 2", command, 3, 4)
    finally:
        session.release()


def test_resume_worker_cli_returns_verified_unapplied_receipt(interrupted, monkeypatch):
    from click.testing import CliRunner
    from types import SimpleNamespace
    from cascade.cli import cli

    repo, _, checkpoint = interrupted
    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="checkpoint-test", stream_tool_loop=False))
    provider.client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": "Completed."}}]})))
    monkeypatch.setattr("cascade.cli.get_app", lambda: SimpleNamespace(get_provider=lambda name: provider))
    result = CliRunner().invoke(cli, ["resume-worker", str(checkpoint), "--provider", "openrouter", "--json"])
    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    assert receipt["passed"] and not receipt["applied"]
    assert receipt["attempts_used"] == 2
    assert receipt["worktree_path"] == str(repo)


def test_deleted_test_directory_is_restored(tmp_path):
    from cascade.swarm.solve import _restore_files
    target = tmp_path / "deleted-tests" / "test_original.py"
    _restore_files({str(target): "assert original_contract()\n"})
    assert target.read_text() == "assert original_contract()\n"


def test_guardrail_error_releases_checkpoint_lock(interrupted, monkeypatch):
    repo, command, checkpoint = interrupted
    (repo / "result.py").write_text("value = 1\n")
    session = WorkerSession.load(checkpoint)
    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="checkpoint-test", stream_tool_loop=False))
    provider.client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": "Completed."}}]})))

    def fail_guardrail(*args):
        raise RuntimeError("guardrail interrupted")

    monkeypatch.setattr("cascade.swarm.solve._minimize_blast_radius", fail_guardrail)
    with pytest.raises(RuntimeError, match="guardrail interrupted"):
        run_verified_task(provider, str(repo), "Set value to 2", command,
            bulk_model=provider.config.model, frontier_model=provider.config.model,
            max_iterations=2, max_rounds=4, escalate=False, worker_session=session)
    reopened = WorkerSession.load(checkpoint)
    reopened.release()
