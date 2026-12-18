"""Native Codex uses real HTTP serialization, streaming and Cascade tools."""
import json
from pathlib import Path

import httpx
import pytest

from cascade.conversation import state_messages_to_provider, build_lane_context
from cascade.providers.base import ProviderConfig
from cascade.providers.openai_provider import OpenAIProvider
from cascade.providers._responses import input_items, portable_context
from cascade.state import ChatMessage
from cascade.swarm.lifecycle import CancellationToken, RunCancelled
from cascade.swarm.plan_session import PlanSession
from cascade.tools.schema import callable_to_tool_def


def completed(output, *, tokens=100):
    events = [{"type": "response.completed", "response": {"status": "completed", "output": output,
              "usage": {"input_tokens": tokens, "output_tokens": 10,
                        "input_tokens_details": {"cached_tokens": 40}}}}]
    return sse(events)


def sse(events):
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          content="".join("data: " + json.dumps(e) + "\n\n" for e in events))


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(name="read_item", arguments="{}", cid="call_1"):
    return {"type": "function_call", "id": "fc_1", "call_id": cid, "name": name, "arguments": arguments}


def provider(handler, **config):
    p = OpenAIProvider(ProviderConfig(api_key="eyJ.e30.signature", model="gpt-6-astra", **config))
    p.client.close()
    p.client = httpx.Client(transport=httpx.MockTransport(handler))
    return p


def test_codex_choices_use_local_cache_and_send_exact_model(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "eyJ.e30.signature"}}))

    def handler(request):
        if request.method == "GET":
            assert request.url.path == "/backend-api/codex/models"
            return httpx.Response(503)
        assert request.method == "POST"
        assert json.loads(request.content)["model"] == "gpt-6.2-astra"
        return completed([message("OK")])

    p = provider(handler)
    with pytest.raises(httpx.HTTPStatusError):
        p.model_choices()
    cache = tmp_path / "models_cache.json"
    cache.write_text(json.dumps({"models": [
        {"slug": "gpt-6.2-astra", "display_name": "GPT-6.2 Astra", "visibility": "list"},
        {"slug": "hidden", "visibility": "hide"},
        {"slug": "gpt-6.2-sol", "visibility": "list"},
        {"visibility": "list"},
        None,
    ]}))
    assert p.model_choices() == [
        ("gpt-6.2-astra", "GPT-6.2 Astra (cached)"),
        ("gpt-6.2-sol", "gpt-6.2-sol (cached)"),
    ]
    p.config.model = p.model_choices()[0][0]
    assert p.ask([{"role": "user", "content": "Hello"}]) == "OK"
    cache.write_text("malformed")
    with pytest.raises(httpx.HTTPStatusError):
        p.model_choices()


def test_openai_api_choices_use_the_configured_models_endpoint():
    def handler(request):
        assert request.method == "GET"
        assert request.url == "https://provider.example/v1/models"
        assert request.headers["authorization"] == "Bearer test-api-key"
        return httpx.Response(200, json={"data": [{"id": "gpt-6-terra"}]})

    p = OpenAIProvider(ProviderConfig(api_key="test-api-key", model="gpt-6-astra",
                                      base_url="https://provider.example/v1/"))
    p.client.close()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        p.client = client
        assert p.model_choices() == [("gpt-6-terra", "gpt-6-terra")]


def test_native_tools_reasoning_stream_and_second_turn():
    requests = []
    reasoning = {"id": "rs_1", "type": "reasoning", "encrypted_content": "opaque-secret",
                 "summary": [{"type": "summary_text", "text": "Check the stored value."}]}
    replies = iter([completed([reasoning, call()]), completed([message("It is 42.")]), completed([message("Still 42.")])])
    def handler(request):
        requests.append(request)
        return next(replies)
    p = provider(handler)
    events = []
    tool = callable_to_tool_def("read_item", lambda: "42", "Read item", read_only=True)
    prompt = [{"role": "user", "content": "Read the item"}]
    reply, log = p.ask_with_tools(prompt, {"read_item": tool}, on_tool_event=events.append)
    assert reply == "It is 42." and len(log) == 1
    assert p.last_usage.prompt_total == 200 and p.last_usage.cache_read == 80
    assert p.last_usage.input == 120 and p.last_rounds == 2
    assert not p._use_cli_proxy and p._use_codex_oauth
    first = json.loads(requests[0].content)
    assert requests[0].url == "https://chatgpt.com/backend-api/codex/responses"
    assert first["reasoning"]["effort"] == "low" and first["store"] is False
    assert "temperature" not in first and "max_output_tokens" not in first
    assert first["tools"][0]["name"] == "read_item"
    assert any(e.kind == "text_delta" for e in events)
    wire = json.loads(json.dumps(p.last_wire_turn))
    second = json.loads(requests[1].content)["input"]
    assert second[1] == reasoning
    assert second[3]["type"] == "function_call_output" and second[3]["call_id"] == "call_1"
    prompt += [{"role": "assistant", "content": reply, "wire_turn": wire}, {"role": "user", "content": "Again?"}]
    assert p.ask_with_tools(prompt, {"read_item": tool})[0] == "Still 42."
    assert json.loads(requests[2].content)["input"][1] == reasoning
    assert wire["messages"][0] == reasoning
    assert p.last_wire_turn["messages"] == [message("Still 42.")]
    assert "opaque-secret" not in portable_context(wire["messages"])


def test_cascade_launch_tool_executes_in_native_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_PLAN_ROOT", str(tmp_path))
    session = PlanSession(prompt="Build a feature")
    args = json.dumps({"tasks": [{"id": "one", "description": "Add feature", "prompt": "Add feature"}], "budget": "quick"})
    replies = iter([completed([call("launch_cascade", args)]), completed([message("Launched.")])])
    p = provider(lambda r: next(replies))
    tool = session.build_tool()
    p.ask_with_tools([{"role": "user", "content": "Build it"}], {tool.name: tool})
    assert session.launched and Path(session.saved_path).is_file()


def test_codex_terminal_event_can_omit_already_streamed_items():
    replies = iter([sse([
        {"type": "response.output_item.done", "output_index": 0, "item": call()},
        {"type": "response.completed", "response": {"status": "completed", "output": []}},
    ]), sse([
        {"type": "response.output_text.delta", "delta": "42"},
        {"type": "response.output_item.done", "output_index": 0, "item": message("42")},
        {"type": "response.completed", "response": {"status": "completed", "output": []}},
    ])])
    p = provider(lambda r: next(replies))
    tool = callable_to_tool_def("read_item", lambda: "42", "read")
    reply, log = p.ask_with_tools([{"role": "user", "content": "read"}], {tool.name: tool})
    assert reply == "42" and len(log) == 1
    assert p.last_wire_turn["messages"][-1] == message("42")


@pytest.mark.parametrize("terminal", ["response.failed", "response.incomplete", "error", None])
def test_incomplete_response_never_executes_tools(terminal):
    executed = []
    events = [{"type": "response.output_item.done", "output_index": 0, "item": call()}]
    if terminal:
        events.append({"type": terminal})
    p = provider(lambda r: sse(events))
    tool = callable_to_tool_def("read_item", lambda: executed.append(True), "read")
    with pytest.raises(RuntimeError):
        p.ask_with_tools([{"role": "user", "content": "Read"}], {tool.name: tool})
    assert executed == [] and p.last_wire_turn == {}


def test_tool_permission_denial_is_returned_to_model():
    from cascade.tools.permissions import PermissionEngine
    executed = []
    replies = iter([completed([call("write_file", '{"path":"/etc/cascade-test"}')]), completed([message("Denied.")])])
    p = provider(lambda r: next(replies))
    p.permission_engine = PermissionEngine(posture="safe", workspace_root="/tmp")
    tool = callable_to_tool_def("write_file", lambda path: executed.append(path), "write")
    _, log = p.ask_with_tools([{"role": "user", "content": "write"}], {tool.name: tool})
    assert not executed and "not permitted" in log[0]["output"]


def test_cancellation_before_request_does_not_spend():
    p = provider(lambda r: pytest.fail("Should not send"))
    token = CancellationToken()
    token.cancel()
    with p.cancellation_scope(token), pytest.raises(RunCancelled):
        p.ask_with_tools([{"role": "user", "content": "Hi"}], {})


def test_cancel_after_streamed_text_executes_no_tools():
    token = CancellationToken()
    p = provider(lambda r: sse([{"type": "response.output_text.delta", "delta": "Working"},
        {"type": "response.completed", "response": {"output": [call()]}}]))
    executed = []
    tool = callable_to_tool_def("read_item", lambda: executed.append(True), "read")
    with p.cancellation_scope(token), pytest.raises(RunCancelled):
        p.ask_with_tools([{"role": "user", "content": "Hi"}], {tool.name: tool},
                         on_tool_event=lambda e: token.cancel())
    assert not executed


def test_portable_handoff_and_model_switch_do_not_transfer_ciphertext():
    wire = {"model": "gpt-6-astra", "format": "responses", "messages": [
        {"type": "reasoning", "encrypted_content": "secret", "summary": []},
        call(), {"type": "function_call_output", "call_id": "call_1", "output": "the contract is 42"}]}
    history = [ChatMessage(role="you", content="Implement the contract"),
               ChatMessage(role="openai", content="Use the stored contract", metadata={
                   "wire_turn": wire, "portable_context": portable_context(wire["messages"])})]
    projected = state_messages_to_provider(history, "openrouter", policy="full")
    assert "the contract is 42" in json.dumps(projected)
    assert "encrypted_content" not in json.dumps(projected)
    assert "secret" not in json.dumps(projected)
    assert "the contract is 42" in build_lane_context(history, "openrouter")
    switched = input_items(state_messages_to_provider(history, "openai"), "gpt-5.6-sol")
    assert "encrypted_content" not in json.dumps(switched)


def test_api_key_astra_also_uses_responses_with_output_cap():
    requests = []
    def handler(r):
        requests.append(r)
        return completed([message("hello")])
    p = OpenAIProvider(ProviderConfig(api_key="sk-api", model="gpt-6-astra", max_tokens=100))
    p.client = httpx.Client(transport=httpx.MockTransport(handler))
    assert p.ask_single("Hello") == "hello"
    assert requests[0].url == "https://api.openai.com/v1/responses"
    assert json.loads(requests[0].content)["max_output_tokens"] == 100


def test_cancel_after_tool_preserves_result_and_pairs_unexecuted_calls():
    token = CancellationToken()
    executed = []
    def work():
        executed.append("done")
        token.cancel()
        return "Saved real work"
    p = provider(lambda r: completed([call("work", cid="first"), call("work", cid="second")]))
    tool = callable_to_tool_def("work", work, "Work", read_only=True)
    with p.cancellation_scope(token), pytest.raises(RunCancelled):
        p.ask_with_tools([{"role": "user", "content": "Work"}], {"work": tool})
    assert executed == ["done"]
    outputs = {i["call_id"]: i["output"] for i in p.last_wire_turn["messages"]
               if i.get("type") == "function_call_output"}
    assert "Saved real work" in outputs["first"]
    assert "Not executed" in outputs["second"]
    assert "Saved real work" in p.last_portable_context


def test_the_context_guard_counts_characters_not_ascii_escapes():
    # json.dumps escapes each non-ASCII character to six: prose dense with em
    # dashes was refused long before compaction, which counts characters, fired.
    p = provider(lambda request: completed([message("ok")]), context_window=2_000)
    reply, _ = p.ask_with_tools([{"role": "user", "content": "—" * 6_000}], {})
    assert reply == "ok"


def test_the_api_key_lane_keeps_its_whole_input_window_for_tool_context(monkeypatch):
    # The openai window is already the input share of the model's window; the
    # shared loop must not hold back another 30% of it for the reply.
    import cascade.providers.openai_provider as openai_provider
    seen = {}
    monkeypatch.setattr(openai_provider, "openai_ask_with_tools",
                        lambda **kwargs: seen.update(kwargs) or ("ok", []))
    p = OpenAIProvider(ProviderConfig(api_key="sk-test", model="gpt-5.6"))
    p.ask_with_tools([{"role": "user", "content": "hi"}], {})
    assert seen["context_budget"] == 280_000
