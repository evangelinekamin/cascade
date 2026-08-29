"""Tests for the prompt system: default prompt and pipeline layers."""

import pytest

from cascade.prompts.default import build_default_prompt
from cascade.prompts.layers import (
    PromptLayer,
    PromptPipeline,
    PRIORITY_DEFAULT,
    PRIORITY_PROJECT_SYSTEM,
    PRIORITY_REPL_CONTEXT,
)


class TestDefaultPrompt:
    """Tests for the default system prompt builder."""

    def test_identity_present(self):
        prompt = build_default_prompt()
        assert "Cascade" in prompt
        assert "elegant solution" in prompt
        # The aspirational mark is deliberate, and kept deliberately: it states
        # the quality bar, and a model told it is trusted works better than one
        # addressed as a suspect.
        assert "capable and trusted" in prompt

    def test_quality_gates_present(self):
        prompt = build_default_prompt()
        assert "established architecture" in prompt
        assert "requested outcome" in prompt
        assert "hardcoded secrets" in prompt
        # Scoped to code that crosses a trust boundary, not a blanket
        # validate-everything rule.
        assert "trust boundary" in prompt
        assert "Validate all user input" not in prompt

    def test_workflow_present(self):
        prompt = build_default_prompt()
        assert "definition of done" in prompt
        assert "Verify the actual result" in prompt
        # This is a chat agent, not an orchestrator: the decompose/delegate
        # pair collapsed into the one delegation move the chat loop has.
        assert "read-heavy investigation" in prompt
        assert "genuinely independent" not in prompt
        assert "exact scope" not in prompt
        # The todo tool exists; the prompt now says when to use it.
        assert "three or more steps" in prompt
        # Editing beats creating, and the edit itself should be minimal.
        assert "smallest edit" in prompt

    def test_tool_use_section(self):
        prompt = build_default_prompt()
        assert "repeat the same failed action" in prompt.lower()
        assert "never fabricate output" in prompt.lower()
        # The honesty rule was stated in three sections; it now lives here only.
        assert prompt.lower().count("never claim success") == 1
        # "Done" is an evidence claim, not a mood.
        assert "evidence from this session" in prompt
        # The stuck-state escape hatch: two failed fixes means the assumption
        # is wrong, not the fix.
        assert "two different fixes" in prompt

    def test_output_style_directive_present(self):
        # The one thing the prompt never said: how to write BACK. Without it a
        # model falls back to its chat register and pads the terminal.
        prompt = build_default_prompt()
        assert "Output style" in prompt
        assert "No preamble" in prompt
        assert "Cut hedges" in prompt
        # The guard clause: terseness must not truncate a real explanation.
        assert "Match the depth the request" in prompt

    def test_conventions_present(self):
        prompt = build_default_prompt()
        assert "do not commit" in prompt.lower()
        assert "emojis" in prompt.lower()

    def test_grounded_handoff_present(self):
        prompt = build_default_prompt()
        assert "remaining risk" in prompt
        assert "do not invent busywork" in prompt

    def test_current_date_injected(self):
        prompt = build_default_prompt(current_date="2026-02-27")
        assert "2026-02-27" in prompt

    def test_custom_date_override(self):
        prompt = build_default_prompt(current_date="1999-12-31")
        assert "1999-12-31" in prompt

    def test_no_design_language_section(self, tmp_path, monkeypatch):
        """The design.md injection is gone: the prompt never carries one."""
        (tmp_path / "design.md").write_text("Swiss Design rules apply here.")
        monkeypatch.chdir(tmp_path)
        prompt = build_default_prompt()
        assert "Design Language:" not in prompt
        assert "Swiss Design rules" not in prompt

    def test_takes_only_a_date(self):
        """No design parameters survive on the signature."""
        import inspect

        params = inspect.signature(build_default_prompt).parameters
        assert list(params) == ["current_date"]

    def test_plan_mode_stops_for_confirmation(self):
        """Plan mode must not read as permission to barrel into implementation:
        the directive ends at confirmation, and implementing needs an explicit
        user go-ahead."""
        from cascade.prompts.default import get_mode_directive

        directive = get_mode_directive("plan")
        assert "stop for confirmation" in directive
        assert "explicitly asks" in directive
        assert "then execute" not in directive


class TestPromptLayer:
    """Tests for the frozen PromptLayer dataclass."""

    def test_frozen(self):
        layer = PromptLayer(name="test", content="hello", priority=10)
        with pytest.raises(AttributeError):
            layer.name = "changed"

    def test_fields(self):
        layer = PromptLayer(name="test", content="hello", priority=10)
        assert layer.name == "test"
        assert layer.content == "hello"
        assert layer.priority == 10


class TestPromptPipeline:
    """Tests for the immutable PromptPipeline."""

    def test_empty_pipeline(self):
        pipeline = PromptPipeline()
        assert pipeline.build() == ""
        assert pipeline.layer_count == 0

    def test_add_layer_returns_new_instance(self):
        p1 = PromptPipeline()
        p2 = p1.add_layer("test", "content", 10)
        assert p1.layer_count == 0
        assert p2.layer_count == 1

    def test_build_single_layer(self):
        pipeline = PromptPipeline().add_layer("test", "hello world", 10)
        assert pipeline.build() == "hello world"

    def test_build_multiple_layers_sorted(self):
        pipeline = (
            PromptPipeline()
            .add_layer("last", "third", 30)
            .add_layer("first", "first", 10)
            .add_layer("middle", "second", 20)
        )
        result = pipeline.build()
        parts = result.split("\n\n")
        assert parts == ["first", "second", "third"]

    def test_skip_empty_content(self):
        pipeline = (
            PromptPipeline()
            .add_layer("real", "hello", 10)
            .add_layer("empty", "", 20)
            .add_layer("whitespace", "   ", 30)
        )
        assert pipeline.layer_count == 1

    def test_remove_layer(self):
        pipeline = (
            PromptPipeline()
            .add_layer("keep", "stay", 10)
            .add_layer("remove", "go away", 20)
        )
        filtered = pipeline.remove_layer("remove")
        assert filtered.layer_count == 1
        assert "go away" not in filtered.build()

    def test_has_layer(self):
        pipeline = PromptPipeline().add_layer("test", "content", 10)
        assert pipeline.has_layer("test") is True
        assert pipeline.has_layer("other") is False

    def test_describe(self):
        pipeline = (
            PromptPipeline()
            .add_layer("default", "x" * 100, PRIORITY_DEFAULT)
            .add_layer("project", "y" * 50, PRIORITY_PROJECT_SYSTEM)
        )
        desc = pipeline.describe()
        assert len(desc) == 2
        assert desc[0]["name"] == "default"
        assert desc[0]["priority"] == PRIORITY_DEFAULT
        assert desc[0]["length"] == 100
        assert desc[1]["name"] == "project"

    def test_standard_priorities_ordering(self):
        pipeline = (
            PromptPipeline()
            .add_layer("repl", "repl_ctx", PRIORITY_REPL_CONTEXT)
            .add_layer("default", "identity", PRIORITY_DEFAULT)
            .add_layer("project", "proj_sys", PRIORITY_PROJECT_SYSTEM)
        )
        result = pipeline.build()
        idx_default = result.index("identity")
        idx_project = result.index("proj_sys")
        idx_repl = result.index("repl_ctx")
        assert idx_default < idx_project < idx_repl

    def test_content_is_stripped(self):
        pipeline = PromptPipeline().add_layer("test", "  hello  ", 10)
        assert pipeline.build() == "hello"
