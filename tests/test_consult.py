"""Consulting other model families for a second opinion."""

import time

from cascade.swarm.consult import (
    _resolve_panel,
    build_consult_tool,
    consult_models,
)


class _FakeConfig:
    def __init__(self, model):
        self.model = model


class _FakeProvider:
    def __init__(self, model, answer="", delay=0.0, error=None):
        self.config = _FakeConfig(model)
        self._answer = answer
        self._delay = delay
        self._error = error

    def ask_single(self, prompt, system=None):
        if self._delay:
            time.sleep(self._delay)
        if self._error:
            raise self._error
        return self._answer


def _panel(**providers):
    return providers


def test_the_default_panel_is_diverse_and_excludes_the_caller():
    providers = _panel(
        openai=_FakeProvider("gpt"), kimi=_FakeProvider("k3"),
        glm=_FakeProvider("glm"), deepseek=_FakeProvider("v4"),
        openrouter=_FakeProvider("opus"),
    )

    panel = _resolve_panel(providers, None, exclude="openrouter")

    assert "openrouter" not in panel
    assert panel == ["openai", "kimi", "glm"]  # priority order, capped at 3


def test_an_explicit_model_list_is_honored_minus_the_caller():
    providers = _panel(
        openai=_FakeProvider("gpt"), glm=_FakeProvider("glm"),
        openrouter=_FakeProvider("opus"),
    )

    panel = _resolve_panel(
        providers, ["glm", "openrouter", "glm", "missing"], exclude="openrouter",
    )

    assert panel == ["glm"]  # caller dropped, duplicate collapsed, unknown skipped


def test_consult_gathers_answers_from_every_panelist():
    providers = _panel(
        openai=_FakeProvider("gpt-5.6", answer="Use a queue."),
        kimi=_FakeProvider("k3", answer="Use a log."),
        glm=_FakeProvider("glm-5.2", answer="Use a table."),
    )

    out = consult_models(providers, "How should I store this?", exclude="openrouter")

    assert "### openai (gpt-5.6)" in out and "Use a queue." in out
    assert "### kimi (k3)" in out and "Use a log." in out
    assert "### glm (glm-5.2)" in out and "Use a table." in out


def test_one_failing_panelist_does_not_sink_the_consult():
    providers = _panel(
        openai=_FakeProvider("gpt", answer="A solid answer."),
        glm=_FakeProvider("glm", error=RuntimeError("upstream down")),
    )

    out = consult_models(providers, "q", models=["openai", "glm"])

    assert "A solid answer." in out
    assert "(unavailable: upstream down)" in out


def test_a_slow_panelist_is_reported_timed_out_not_awaited():
    providers = _panel(
        openai=_FakeProvider("gpt", answer="fast"),
        kimi=_FakeProvider("k3", answer="slow", delay=1.5),
    )

    start = time.monotonic()
    out = consult_models(
        providers, "q", models=["openai", "kimi"], timeout=0.2,
    )
    elapsed = time.monotonic() - start

    assert "fast" in out
    assert "no response within" in out
    assert elapsed < 1.0, "a slow panelist must not be waited out"


def test_no_other_families_configured_is_a_clear_message():
    providers = _panel(openrouter=_FakeProvider("opus"))

    out = consult_models(providers, "q", exclude="openrouter")

    assert "No other model families" in out


def test_the_tool_is_read_only_and_named_consult():
    tool = build_consult_tool(
        _panel(openai=_FakeProvider("gpt", answer="hi")),
        caller_provider="openrouter",
    )

    assert tool.name == "consult"
    assert tool.is_read_only
    assert "question" in tool.parameters["properties"]
    assert tool.handler("what do you think?") == "### openai (gpt)\nhi"
