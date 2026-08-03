"""Golden snapshots of what Cascade actually sends to a model.

Every other provider test monkeypatches the tool loop, so none of them can see
the wire payload. Three mutators rewrite it before it goes out -- budget
eviction, read de-duplication, and cache-breakpoint placement -- and they
interact. These pin the result.

Re-bless a deliberate change with::

    CASCADE_UPDATE_GOLDEN=1 python3 -m pytest tests/test_request_shape_golden.py

Review the diff before committing it: a change here is a change to what the
model sees, which is exactly the class of regression that is invisible in
normal use until the model starts behaving oddly.
"""

import json
import os
from pathlib import Path

import pytest

from cascade.providers.base import ProviderConfig
from cascade.tools.schema import callable_to_tool_def
from tests.request_shape import (
    cache_breakpoints,
    format_anthropic_request,
    format_openai_request,
)

_GOLDEN = Path(__file__).parent / "golden"


def assert_golden(name: str, rendered: str) -> None:
    path = _GOLDEN / f"{name}.txt"
    if os.environ.get("CASCADE_UPDATE_GOLDEN"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered)
        return
    assert path.exists(), (
        f"missing golden {path}. Create it with CASCADE_UPDATE_GOLDEN=1."
    )
    expected = path.read_text()
    assert rendered == expected, (
        f"request shape changed for {name}.\n\n"
        f"--- expected\n{expected}\n--- actual\n{rendered}\n"
        f"Re-bless with CASCADE_UPDATE_GOLDEN=1 if this change is intended."
    )


def _tools():
    def read_file(path: str) -> str:
        """Read a file."""
        return "x" * 4000

    def write_file(path: str, content: str = "") -> str:
        """Write a file."""
        return "ok"

    return {
        "read_file": callable_to_tool_def("read_file", read_file, "read", read_only=True),
        "write_file": callable_to_tool_def("write_file", write_file, "write"),
    }


class _Recorder:
    """Captures every outbound payload instead of sending it."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.payloads = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(_deepcopy(json))
        data = self._responses.pop(0)

        class _R:
            def raise_for_status(self_inner):
                return None

            def json(self_inner):
                return data

        return _R()


def _deepcopy(value):
    return json.loads(json.dumps(value, default=str))


# -- OpenAI-family shapes --------------------------------------------------


def _oai_round(text="", call_id="", tool="", args=None, finish=None):
    message = {"role": "assistant", "content": text}
    if call_id:
        message["tool_calls"] = [{
            "id": call_id, "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args or {})},
        }]
    return {"choices": [{
        "message": message,
        "finish_reason": finish or ("tool_calls" if call_id else "stop"),
    }]}


def _run_openai(responses, **kw):
    from cascade.providers._openai_tools import openai_ask_with_tools

    recorder = _Recorder(responses)
    openai_ask_with_tools(
        client=recorder, url="http://x/v1/chat/completions", headers={},
        model="z-ai/glm-5.2", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "port the parser"}],
        tools=_tools(), system="SYSTEM PROMPT", max_rounds=8, **kw,
    )
    return recorder.payloads


def test_ordinary_tool_round_shape():
    payloads = _run_openai([
        _oai_round("reading", "call_aaaaaaaa", "read_file", {"path": "a.py"}),
        _oai_round("done"),
    ])
    assert_golden("openai_tool_round", format_openai_request(payloads[-1]))


def test_repeat_read_is_deduplicated_in_the_payload():
    """The second read of one path must not re-send the file body."""
    payloads = _run_openai([
        _oai_round("first", "call_aaaaaaaa", "read_file", {"path": "a.py"}),
        _oai_round("again", "call_bbbbbbbb", "read_file", {"path": "a.py"}),
        _oai_round("done"),
    ])
    assert_golden("openai_dedup_hit", format_openai_request(payloads[-1]))


def test_a_write_invalidates_the_dedup_and_the_reread_is_full():
    payloads = _run_openai([
        _oai_round("read", "call_aaaaaaaa", "read_file", {"path": "a.py"}),
        _oai_round("edit", "call_bbbbbbbb", "write_file",
                   {"path": "a.py", "content": "new"}),
        _oai_round("re-read", "call_cccccccc", "read_file", {"path": "a.py"}),
        _oai_round("done"),
    ])
    assert_golden("openai_dedup_invalidated", format_openai_request(payloads[-1]))


def test_truncated_tool_call_shape():
    """A refused batch must still leave every tool_call_id paired."""
    payloads = _run_openai([
        _oai_round("writing", "call_aaaaaaaa", "write_file",
                   {"path": "a.py", "content": "half"}, finish="length"),
        _oai_round("re-issued"),
    ])
    assert_golden("openai_truncated_refusal", format_openai_request(payloads[-1]))


# -- Anthropic shapes ------------------------------------------------------


def _claude(monkeypatch, responses, **config):
    from cascade.providers.claude import ClaudeProvider

    prov = ClaudeProvider(ProviderConfig(
        api_key="k", model="claude-opus-5", max_tokens=2048, **config,
    ))
    recorder = _Recorder(responses)
    monkeypatch.setattr(prov, "client", recorder)
    prov.ask_with_tools(
        [{"role": "user", "content": "port the parser"}], _tools(),
        system="SYSTEM PROMPT", max_rounds=8,
    )
    return recorder.payloads


def _anth_round(text, tool=None, args=None, stop="end_turn"):
    content = [{"type": "text", "text": text}]
    if tool:
        content.append({
            "type": "tool_use", "id": "toolu_aaaaaaaa", "name": tool,
            "input": args or {},
        })
    return {"content": content, "stop_reason": stop, "usage": {}}


def test_anthropic_tool_round_shape(monkeypatch):
    payloads = _claude(monkeypatch, [
        _anth_round("reading", "read_file", {"path": "a.py"}, stop="tool_use"),
        _anth_round("done"),
    ])
    assert_golden("anthropic_tool_round", format_anthropic_request(payloads[-1]))


def test_cache_breakpoints_are_bounded_and_ordered(monkeypatch):
    """Anthropic caps at four breakpoints and requires longer TTLs first.

    claude.py asserts this holds "by construction"; nothing checked it.
    """
    payloads = _claude(monkeypatch, [
        _anth_round("r1", "read_file", {"path": "a.py"}, stop="tool_use"),
        _anth_round("r2", "read_file", {"path": "b.py"}, stop="tool_use"),
        _anth_round("r3", "read_file", {"path": "c.py"}, stop="tool_use"),
        _anth_round("done"),
    ])
    rank = {"1h": 0, "5m": 1}
    for payload in payloads:
        ttls = cache_breakpoints(payload)
        assert len(ttls) <= 4, f"{len(ttls)} breakpoints exceeds Anthropic's limit"
        ranks = [rank[t] for t in ttls]
        assert ranks == sorted(ranks), (
            f"cache TTLs out of order {ttls}: 1h entries must precede 5m ones"
        )


def test_a_breakpoint_never_accumulates_across_rounds(monkeypatch):
    """The rolling tail is written to a copy; a persisted one would pile up."""
    payloads = _claude(monkeypatch, [
        _anth_round(f"r{i}", "read_file", {"path": f"{i}.py"}, stop="tool_use")
        for i in range(5)
    ] + [_anth_round("done")])
    counts = [len(cache_breakpoints(p)) for p in payloads]
    assert max(counts) <= 4, counts
    assert counts[-1] == counts[0], f"breakpoint count drifted across rounds: {counts}"


@pytest.mark.parametrize("retention,expected", [("long", "1h"), ("short", "5m")])
def test_prefix_retention_follows_the_env_toggle(monkeypatch, retention, expected):
    monkeypatch.setenv("CASCADE_CACHE_RETENTION", retention)
    payloads = _claude(monkeypatch, [_anth_round("done")])
    assert cache_breakpoints(payloads[0])[0] == expected


def test_the_golden_mechanism_detonates(tmp_path, monkeypatch):
    """A snapshot test that cannot fail is worse than no test.

    Mirrors the canary at the end of test_render_sweep.py: prove the
    comparison actually rejects a changed shape, so a broken formatter or a
    swallowed assertion cannot leave every golden trivially green.
    """
    monkeypatch.setattr(
        "tests.test_request_shape_golden._GOLDEN", tmp_path,
    )
    monkeypatch.delenv("CASCADE_UPDATE_GOLDEN", raising=False)
    (tmp_path / "canary.txt").write_text("00 user  <10 chars>\n")
    with pytest.raises(AssertionError, match="request shape changed"):
        assert_golden("canary", "00 user  <11 chars>\n")


def test_a_missing_golden_fails_loudly(tmp_path, monkeypatch):
    """Never silently pass when the fixture is absent -- rp-model's exact trap."""
    monkeypatch.setattr("tests.test_request_shape_golden._GOLDEN", tmp_path)
    monkeypatch.delenv("CASCADE_UPDATE_GOLDEN", raising=False)
    with pytest.raises(AssertionError, match="missing golden"):
        assert_golden("never_created", "anything\n")
