"""A cache break is invisible except on the bill -- so attribute it."""

from cascade.context.cache_probe import (
    MIN_BREAK_TOKENS,
    CacheProbe,
    RequestFingerprint,
)


def _payload(system="SYSTEM", tools=None, model="claude-opus-5", ttl="1h"):
    return {
        "model": model,
        "system": [{"type": "text", "text": system,
                    "cache_control": {"type": "ephemeral", "ttl": ttl}}],
        "tools": tools if tools is not None else [
            {"name": "read_file", "description": "Read a file.",
             "input_schema": {"type": "object"}},
        ],
    }


def _warm(probe, payload, read=50_000):
    """Seed the probe with one healthy request."""
    probe.observe(payload, read)


def test_a_steady_conversation_reports_nothing():
    probe = CacheProbe()
    payload = _payload()
    assert probe.observe(payload, 20_000) is None
    assert probe.observe(payload, 40_000) is None
    assert probe.observe(payload, 60_000) is None


def test_a_reworded_tool_description_is_attributed():
    """Claude Code's finding: 77% of tool-cache breaks are description edits."""
    probe = CacheProbe()
    _warm(probe, _payload())
    reworded = _payload(tools=[
        {"name": "read_file", "description": "Reads a file from disk.",
         "input_schema": {"type": "object"}},
    ])
    diagnosis = probe.observe(reworded, 0)
    assert diagnosis is not None
    assert "tool schemas/descriptions" in diagnosis
    assert "50,000" in diagnosis
    # The tool SET did not change -- only its wording -- so do not blame it.
    assert "tool set" not in diagnosis


def test_an_added_tool_is_attributed_to_the_tool_set():
    probe = CacheProbe()
    _warm(probe, _payload())
    diagnosis = probe.observe(_payload(tools=[
        {"name": "read_file", "description": "Read a file.",
         "input_schema": {"type": "object"}},
        {"name": "write_file", "description": "Write a file.",
         "input_schema": {"type": "object"}},
    ]), 0)
    assert "tool set" in diagnosis


def test_a_changed_system_prompt_is_attributed():
    probe = CacheProbe()
    _warm(probe, _payload())
    diagnosis = probe.observe(_payload(system="SYSTEM v2"), 0)
    assert "system prompt" in diagnosis


def test_a_ttl_flip_is_attributed_to_policy_not_content():
    """Separating the two is the point: same prompt, different caching."""
    probe = CacheProbe()
    _warm(probe, _payload(ttl="1h"))
    diagnosis = probe.observe(_payload(ttl="5m"), 0)
    assert "cache breakpoint placement" in diagnosis
    assert "system prompt" not in diagnosis


def test_a_model_switch_is_attributed():
    probe = CacheProbe()
    _warm(probe, _payload())
    diagnosis = probe.observe(_payload(model="claude-sonnet-5"), 0)
    assert "model" in diagnosis


def test_an_unexplained_drop_is_not_reported():
    """An expired TTL or an upstream eviction is not a bug."""
    probe = CacheProbe()
    payload = _payload()
    _warm(probe, payload)
    assert probe.observe(payload, 0) is None


def test_a_small_drop_is_noise():
    probe = CacheProbe()
    _warm(probe, _payload(), read=10_000)
    below = 10_000 - MIN_BREAK_TOKENS + 1
    assert probe.observe(_payload(system="changed"), below) is None


def test_the_first_request_cannot_break_anything():
    assert CacheProbe().observe(_payload(), 0) is None


def test_reset_forgets_the_previous_turn():
    probe = CacheProbe()
    _warm(probe, _payload())
    probe.reset()
    assert probe.observe(_payload(system="changed"), 0) is None


def test_a_growing_cache_read_is_never_a_break():
    """The normal agentic shape: cache_read climbs every round."""
    probe = CacheProbe()
    payload = _payload()
    reads = [20_412, 53_110, 68_980, 77_916, 93_345]
    assert [probe.observe(payload, r) for r in reads] == [None] * len(reads)


def test_fingerprint_ignores_cache_control_on_the_tool_itself():
    """The rolling breakpoint moves every round; that is not a content change."""
    plain = RequestFingerprint.of(_payload())
    marked = _payload()
    marked["tools"][-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    assert RequestFingerprint.of(marked).tools == plain.tools


# -- wired into the provider ----------------------------------------------


def test_the_probe_reports_a_break_through_the_provider(monkeypatch):
    """End to end: a tool description edited between turns is attributed."""
    from cascade.providers.base import ProviderConfig, ToolEvent
    from cascade.providers.claude import ClaudeProvider
    from cascade.tools.schema import callable_to_tool_def

    def read_file(path: str) -> str:
        """Read a file."""
        return "content"

    def read_file_reworded(path: str) -> str:
        """Reads a file from disk, returning its full text."""
        return "content"

    prov = ClaudeProvider(ProviderConfig(api_key="k", model="claude-opus-5"))

    class _Client:
        def __init__(self):
            self.reads = iter([50_000, 0])

        def post(self, url, json=None, headers=None):
            read = next(self.reads)

            class _R:
                def raise_for_status(self_inner):
                    return None

                def json(self_inner):
                    return {
                        "content": [{"type": "text", "text": "ok"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 5, "output_tokens": 5,
                                  "cache_read_input_tokens": read},
                    }

            return _R()

    monkeypatch.setattr(prov, "client", _Client())
    events: list[ToolEvent] = []
    msgs = [{"role": "user", "content": "go"}]

    prov.ask_with_tools(msgs, {
        "read_file": callable_to_tool_def("read_file", read_file, "read"),
    }, system="SYS", max_rounds=2, on_tool_event=events.append)
    prov.ask_with_tools(msgs, {
        "read_file": callable_to_tool_def(
            "read_file", read_file_reworded, "read",
        ),
    }, system="SYS", max_rounds=2, on_tool_event=events.append)

    notices = [e.text for e in events if e.kind == "notice"]
    assert len(notices) == 1, notices
    assert "tool schemas/descriptions" in notices[0]
    assert "50,000" in notices[0]


def test_no_notice_on_a_healthy_conversation(monkeypatch):
    from cascade.providers.base import ProviderConfig, ToolEvent
    from cascade.providers.claude import ClaudeProvider
    from cascade.tools.schema import callable_to_tool_def

    def read_file(path: str) -> str:
        """Read a file."""
        return "content"

    prov = ClaudeProvider(ProviderConfig(api_key="k", model="claude-opus-5"))
    reads = iter([20_000, 40_000, 60_000])

    class _Client:
        def post(self, url, json=None, headers=None):
            read = next(reads)

            class _R:
                def raise_for_status(self_inner):
                    return None

                def json(self_inner):
                    return {
                        "content": [{"type": "text", "text": "ok"}],
                        "stop_reason": "end_turn",
                        "usage": {"cache_read_input_tokens": read},
                    }

            return _R()

    monkeypatch.setattr(prov, "client", _Client())
    events: list[ToolEvent] = []
    tools = {"read_file": callable_to_tool_def("read_file", read_file, "read")}
    for _ in range(3):
        prov.ask_with_tools(
            [{"role": "user", "content": "go"}], tools,
            system="SYS", max_rounds=2, on_tool_event=events.append,
        )
    assert [e for e in events if e.kind == "notice"] == []


# --------------------------------------------------------------------------
# OpenAI-family payloads: the system prompt travels as the leading chat
# message, not a top-level field. The fingerprint must still see it change.
# --------------------------------------------------------------------------


def _openai_payload(system="SYSTEM", model="deepseek", tools=None):
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "hi"},
        ],
        "tools": tools or [],
    }


def test_a_system_change_in_the_leading_chat_message_is_attributed():
    probe = CacheProbe()
    _warm(probe, _openai_payload())
    diagnosis = probe.observe(_openai_payload(system="SYSTEM v2"), 0)
    assert diagnosis is not None
    assert "system prompt" in diagnosis


def test_an_unchanged_openai_payload_drop_is_still_an_eviction():
    probe = CacheProbe()
    _warm(probe, _openai_payload())
    assert probe.observe(_openai_payload(), 0) is None


def test_openai_payload_without_a_system_message_stays_quiet():
    payload = {
        "model": "deepseek",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
    }
    probe = CacheProbe()
    _warm(probe, payload)
    assert probe.observe(payload, 0) is None
