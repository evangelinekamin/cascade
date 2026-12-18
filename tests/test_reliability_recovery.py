"""Regression coverage for failures that used to discard useful evidence."""

import re
from unittest.mock import Mock

import httpx
import pytest

from cascade.providers import _openai_tools
from cascade.swarm.solve import _is_infra_failure
from cascade.swarm.workspace import WorkspaceTools
from cascade.tools.command_output import CommandOutputStore
from cascade.tools.permissions import PermissionEngine


@pytest.mark.parametrize("command", ["echo hello > out.txt", "pytest -q | tee log.txt", "cp a b"])
def test_worktree_relative_writes_do_not_use_process_cwd(command, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = PermissionEngine(workspace_root="/var/cascade-test/worktree")
    assert engine.evaluate(None, "run_command", {"command": command}).decision == "allow"
    verdict = engine.evaluate(None, "run_command", {"command": "echo x > ../outside"})
    assert verdict.decision == "review"


@pytest.mark.parametrize("message", [
    "Cannot find module 'vitest'",
    "Cannot find package '@playwright/test' imported from /repo/config.js",
    "Cannot find module '/repo/node_modules/jest/bin/jest.js'",
])
def test_missing_node_runner_is_infrastructure(message):
    assert _is_infra_failure(message, 1)
    assert not _is_infra_failure(message, 0)


@pytest.mark.parametrize("message", [
    "Cannot find module './app'", "Cannot find package 'my-library'",
    "Cannot find module 'vitest-helper'", "1 failed, 4 passed",
])
def test_application_failures_are_not_missing_tooling(message):
    assert not _is_infra_failure(message, 1)


def test_worker_output_can_be_recovered_after_recreating_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    workspace = tmp_path / "repo"
    workspace.mkdir()
    output = "FIRST_FAILURE\n" + "middle evidence 🐈\r\n" * 1000 + "LAST_LINE"
    monkeypatch.setattr("cascade.swarm.workspace.run_cancellable_shell",
                        lambda *args: (output, 1, False))
    result = WorkspaceTools(str(workspace)).run_command("test")
    assert "Exit code: 1" in result
    assert "FIRST_FAILURE" in result and "LAST_LINE" in result
    assert len(result) < 4300
    artifact_id = re.search(r'artifact_id="([a-f0-9]+)"', result)[1]
    restarted = WorkspaceTools(str(workspace))
    recovered = ""
    offset = 0
    while True:
        page = restarted.read_command_output(artifact_id, offset, 4000)
        content, status = page.rsplit("\n", 1)
        recovered += content
        if status == "End of output":
            break
        offset = int(status.removeprefix("Next offset: "))
    assert recovered == output
    assert not list(workspace.iterdir())  # no artifacts mixed into the patch
    assert "Error" in WorkspaceTools(str(tmp_path / "other")).read_command_output(artifact_id)
    assert "Error" in restarted.read_command_output("../secret")


def test_timeout_keeps_partial_output(tmp_path, monkeypatch):
    monkeypatch.setattr("cascade.swarm.workspace.run_cancellable_shell",
                        lambda *args: ("failure before timeout", -1, True))
    result = WorkspaceTools(str(tmp_path)).run_command("test")
    assert "timed out" in result and "failure before timeout" in result


def test_output_store_failure_is_visible(tmp_path, monkeypatch):
    store = CommandOutputStore(str(tmp_path))
    monkeypatch.setattr("cascade.tools.command_output.ensure_private_dir",
                        Mock(side_effect=OSError("disk full")))
    result = store.preview("A" * 5000)
    assert "disk full" in result and "read_command_output(" not in result


@pytest.mark.parametrize("status", [429, 502, 503])
def test_transient_request_retries_preserve_payload_and_retry_after(status, monkeypatch):
    request = httpx.Request("POST", "https://example.test/completions")
    client = Mock()
    client.post.side_effect = [
        httpx.Response(status, request=request, headers={"Retry-After": "2"}),
        httpx.Response(200, request=request, json={"ok": True}),
    ]
    sleep = Mock()
    monkeypatch.setattr(_openai_tools, "_sleep_cancellably", sleep)
    payload = {"messages": [{"role": "tool", "content": "completed work"}]}
    result = _openai_tools._post_with_retry(client, str(request.url), payload, {}, None, None)
    assert result == {"ok": True}
    assert all(call.kwargs["json"] == payload for call in client.post.call_args_list)
    sleep.assert_called_once_with(2.0, None)
