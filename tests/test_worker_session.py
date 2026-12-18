import json

import httpx
import pytest

from cascade.providers.base import ProviderConfig
from cascade.providers.openrouter import OpenRouterProvider
from cascade.swarm.worker_session import WorkerSession
from cascade.swarm.workspace import run_agent_in_worktree


def test_worker_retry_replays_completed_tools_after_transport_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("cascade.providers._openai_tools._sleep_cancellably", lambda *a: None)
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "write-1", "type": "function", "function": {"name": "write_file",
                "arguments": json.dumps({"path": "result.txt", "content": "preserved"})}}]}
            return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}],
                                           "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001}})
        if len(requests) <= 4:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": "Finished from saved evidence."}, "finish_reason": "stop"}]})

    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="test-model", stream_tool_loop=False))
    monkeypatch.setattr(provider, "get_fallback_model", lambda: None)
    provider.client = httpx.Client(transport=httpx.MockTransport(handler))
    session = WorkerSession()
    with pytest.raises(RuntimeError):
        run_agent_in_worktree(provider, "Write the result", str(tmp_path), session=session)
    assert (tmp_path / "result.txt").read_text() == "preserved"
    assert session.turns[0]["wire"]
    assert provider.last_usage.cost == 0.001
    reply = run_agent_in_worktree(provider, "Continue; the last request failed", str(tmp_path), session=session)
    assert "saved evidence" in reply
    replay = requests[-1]["messages"]
    assert any(m.get("tool_call_id") == "write-1" and "Wrote result.txt" in m["content"] for m in replay)


def test_handoff_never_replays_foreign_encrypted_state():
    from cascade.providers.base import ToolEvent
    session = WorkerSession()
    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="first"))
    provider.last_wire_turn = {"model": "first", "format": "openai", "messages": [
        {"role": "assistant", "reasoning_details": [{"data": "opaque-secret"}]}]}
    session.record(provider, "task", "partial", [ToolEvent(
        "tool_done", "read_file", 1, 3, tool_input={"path": "a"}, tool_output="useful evidence")])
    provider.config.model = "second"
    messages = session.messages(provider, "continue")
    assert "opaque-secret" not in json.dumps(messages)
    assert "useful evidence" in json.dumps(messages)
    assert all("wire_turn" not in message for message in messages)


def test_openrouter_fallback_keeps_tool_evidence_without_foreign_reasoning(tmp_path, monkeypatch):
    monkeypatch.setattr("cascade.providers._openai_tools._sleep_cancellably", lambda *a: None)
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = {"role": "assistant", "content": None,
                       "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque-private"}],
                       "tool_calls": [{"id": "read-1", "type": "function", "function": {
                           "name": "read_file", "arguments": '{"path":"evidence.txt"}'}}]}
            return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]})
        if payload["model"] == "first":
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "recovered"},
                                                     "finish_reason": "stop"}]})

    (tmp_path / "evidence.txt").write_text("valuable prior evidence")
    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="first", fallback_model="second",
                                                stream_tool_loop=False))
    provider.client = httpx.Client(transport=httpx.MockTransport(handler))
    session = WorkerSession()
    assert run_agent_in_worktree(provider, "Read the evidence", str(tmp_path), session=session) == "recovered"
    assert requests[-1]["model"] == "second"
    assert "valuable prior evidence" in json.dumps(requests[-1])
    assert "opaque-private" not in json.dumps(requests[-1])
    assert session.turns[0]["lane"][-1] == "second"


def test_claude_cli_resumes_only_matching_workspace_and_model(tmp_path, monkeypatch):
    from cascade.providers.claude import ClaudeProvider
    calls = []

    def stream(config, handler, *args):
        calls.append(config.cmd_args)
        list(handler.on_json_event({"type": "system", "subtype": "init", "session_id": "session-one"}))
        yield "answer"

    monkeypatch.setattr("cascade.providers.claude.stream_cli_proxy", stream)
    provider = ClaudeProvider(ProviderConfig(api_key="sk-ant-oat01-test", model="claude-test"))
    provider._claude_bin = "claude"
    provider._use_cli_proxy = True
    session = WorkerSession()
    run_agent_in_worktree(provider, "original request", str(tmp_path), session=session)
    run_agent_in_worktree(provider, "follow-up request", str(tmp_path), session=session)
    assert "--resume" not in calls[0]
    assert calls[1][calls[1].index("--resume") + 1] == "session-one"
    assert "original request" not in calls[1][2]
    assert "follow-up request" in calls[1][2]
    other = tmp_path / "other"
    other.mkdir()
    run_agent_in_worktree(provider, "new workspace", str(other), session=session)
    assert "--resume" not in calls[2]
