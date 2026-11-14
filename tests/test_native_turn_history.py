"""Native tool exchanges survive storage and a second user turn."""
import json

import httpx
import pytest

from cascade.conversation import close_wire_turn, state_messages_to_provider
from cascade.providers.base import ProviderConfig
from cascade.providers.openrouter import OpenRouterProvider
from cascade.state import ChatMessage
from cascade.tools.schema import callable_to_tool_def


def test_signature_and_tool_result_survive_second_turn_and_json_storage():
    requests = []
    signature = {"type": "reasoning.encrypted", "data": "opaque", "format": "google-gemini-v1"}
    responses = [
        {"role": "assistant", "content": None, "reasoning_details": [signature],
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_item", "arguments": "{}"}}]},
        {"role": "assistant", "content": "The answer is 42."},
        {"role": "assistant", "content": "Still 42."},
    ]
    def handler(request):
        requests.append(json.loads(request.content))
        message = responses.pop(0)
        return httpx.Response(200, json={"choices": [{"message": message,
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}]})
    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="google/gemini-3.8-flash",
                                                stream_tool_loop=False))
    provider.client = httpx.Client(transport=httpx.MockTransport(handler))
    tool = callable_to_tool_def("read_item", lambda: "42", "Read the value", read_only=True)
    reply, _ = provider.ask_with_tools([{"role": "user", "content": "Read the value"}],
                                       {"read_item": tool})
    stored = json.loads(json.dumps(provider.last_wire_turn))
    assert stored["messages"][0]["reasoning_details"] == [signature]
    history = state_messages_to_provider([
        ChatMessage(role="you", content="Read the value"),
        ChatMessage(role="openrouter", content=reply, metadata={"wire_turn": stored}),
        ChatMessage(role="you", content="What was it?"),
    ], "openrouter")
    provider.ask_with_tools(history, {"read_item": tool})
    replay = requests[-1]["messages"]
    assert replay[1]["reasoning_details"] == [signature]
    assert replay[2]["role"] == "tool"
    assert replay[2]["tool_call_id"] == "call_1"
    assert "42" in replay[2]["content"]
    assert provider.last_wire_turn["messages"] == [{"role": "assistant", "content": "Still 42."}]
    # A different provider receives portable context, never foreign wire data.
    assert all("wire_turn" not in m for m in state_messages_to_provider([
        ChatMessage(role="openrouter", content=reply, metadata={"wire_turn": stored}),
    ], "claude", policy="full"))



@pytest.mark.asyncio
@pytest.mark.parametrize('tool_turn', [False, True, 'partial'])
@pytest.mark.parametrize('wire_format', ['responses', 'antigravity-acp'])
async def test_terminal_completion_persists_native_state_and_portable_evidence(tmp_path, monkeypatch, tool_turn, wire_format):
    from cascade.app import CascadeTUI
    from cascade.history import HistoryDB
    monkeypatch.setattr('cascade.app.HistoryDB', lambda: HistoryDB(db_path=str(tmp_path / 'history.db')))
    app = CascadeTUI(cli_app=None)
    wire = {'format': 'responses', 'model': 'gpt-6-astra', 'messages': [
        {'type': 'reasoning', 'encrypted_content': 'opaque-not-for-workers', 'summary': []},
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'Verified contract: 42'},
    ]}
    if wire_format == 'antigravity-acp':
        wire = {'format': wire_format, 'model': 'gemini-3.8-flash-low', 'session_id': 'session-1',
                'messages': [{'type': 'tool', 'name': 'read', 'input': {}, 'output': 'Verified contract: 42'}]}
    try:
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause()
            screen = app.screen
            if tool_turn == 'partial':
                screen._record_partial_turn('openai', (), 'cancelled', wire_turn=wire)
            elif tool_turn:
                screen._on_tool_done('openai', 'Use the verified contract.', 10, 5, [], wire_turn=wire)
            else:
                screen._on_stream_done('openai', 'Use the verified contract.', 10, 5, wire_turn=wire)
            stored = app.state.messages[-1]
            assert stored.metadata['wire_turn'] == wire
            assert 'Verified contract: 42' in stored.metadata['portable_context']
            rows = app.db.get_session_messages(app.ensure_session()['id'])
            metadata = rows[-1]['metadata']
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert metadata['wire_turn'] == wire
            carried = state_messages_to_provider(app.state.messages, 'openrouter', policy='full')
            assert 'Verified contract: 42' in json.dumps(carried)
            assert 'opaque-not-for-workers' not in json.dumps(carried)
    finally:
        app.db.close()


def test_a_launched_runs_outcome_reaches_the_next_same_model_turn():
    # The planning turn launches a run and replies "Starting the run."; the plan
    # and the run's summary join the record afterwards. The next same-model turn
    # replays the native wire instead of the record, so the wire must carry them.
    requests = []
    replies = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "launch", "arguments": "{}"}}]},
        {"role": "assistant", "content": "Starting the run."},
        {"role": "assistant", "content": "client failed; fixing it."},
    ]
    def handler(request):
        requests.append(json.loads(request.content))
        message = replies.pop(0)
        return httpx.Response(200, json={"choices": [{"message": message,
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}]})
    provider = OpenRouterProvider(ProviderConfig(api_key="test", model="anthropic/claude-opus-5",
                                                stream_tool_loop=False))
    provider.client = httpx.Client(transport=httpx.MockTransport(handler))
    launch = callable_to_tool_def("launch", lambda: "Launched: 2 tasks queued.", "Launch the run",
                                  read_only=True)
    reply, _ = provider.ask_with_tools([{"role": "user", "content": "Build core and client"}],
                                       {"launch": launch})
    report = "PLAN: core, client\n\nRUN-SUMMARY: core landed; client failed its tests."
    wire = json.loads(json.dumps(close_wire_turn(provider.last_wire_turn, report)))
    history = state_messages_to_provider([
        ChatMessage(role="you", content="Build core and client"),
        ChatMessage(role="openrouter", content=reply + "\n\n" + report, metadata={"wire_turn": wire}),
        ChatMessage(role="you", content="What failed? Fix it."),
    ], "openrouter")
    provider.ask_with_tools(history, {"launch": launch})
    sent = requests[-1]["messages"]
    assert "RUN-SUMMARY" in json.dumps(sent) and "PLAN: core, client" in json.dumps(sent)
    # Joined to the final reply, not a second assistant turn: strict templates
    # (Mistral-style local models) reject consecutive same-role messages.
    roles = [m["role"] for m in sent]
    assert all(a != b for a, b in zip(roles, roles[1:]))


def test_a_closing_report_joins_every_replayable_format_and_drops_the_rest():
    from cascade.providers._responses import input_items
    from cascade.providers.gemini import GeminiProvider
    report = "PLAN\n\nRUN-SUMMARY"
    gemini = {"model": "gemini-3.8-flash", "format": "gemini", "messages": [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"text": "Starting the run."}]}]}
    closed = close_wire_turn(gemini, report)
    contents = GeminiProvider(ProviderConfig(api_key="k", model="gemini-3.8-flash"))._messages_to_contents(
        [{"role": "assistant", "content": "prose", "wire_turn": closed}])
    assert contents[-1] == {"role": "model", "parts": [{"text": "Starting the run."}, {"text": report}]}
    assert gemini["messages"][-1]["parts"] == [{"text": "Starting the run."}]
    responses = {"model": "gpt-6-astra", "format": "responses", "messages": [
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "Starting the run."}]}]}
    items = input_items([{"role": "assistant", "content": "prose",
                          "wire_turn": close_wire_turn(responses, report)}], "gpt-6-astra")
    assert items[-1] == {"type": "message", "role": "assistant",
                         "content": [{"type": "output_text", "text": report}]}
    # The ACP agent replays its own session, which a report cannot join: without
    # a wire the next turn falls back to the stored record, which has it.
    acp = {"model": "gemini-3.8-flash-low", "format": "antigravity-acp", "messages": [{"type": "tool"}]}
    assert close_wire_turn(acp, report) == {}
