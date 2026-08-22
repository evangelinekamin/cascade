"""Hardening tests for the `misc` group.

Covers:
- the /compete system prompt is the base pipeline plus the caller's extra
- recon_max_rounds malformed-value fallback matches the default (config.py)
"""

from unittest.mock import MagicMock

from cascade.config import ConfigManager
from cascade.swarm.competition import CompetitionOrchestrator


def _make_app(prompt_cfg: dict, base_prompt: str = "BASE PROMPT"):
    app = MagicMock()
    app.providers = {"claude": MagicMock()}
    app.config.get_prompt_config.return_value = prompt_cfg
    pipeline = MagicMock()
    pipeline.build.return_value = base_prompt
    app.prompt_pipeline = pipeline
    return app


class TestCompeteSystemPrompt:
    def test_base_and_extra_only(self, tmp_path, monkeypatch):
        """No design-language layer survives: a design.md in cwd is ignored."""
        (tmp_path / "design.md").write_text("SHOULD NOT APPEAR")
        monkeypatch.chdir(tmp_path)
        app = _make_app({"use_default_system_prompt": True})
        compete = CompetitionOrchestrator(app, judge_provider="claude")

        system = compete._build_competition_system("EXTRA")

        assert system == "BASE PROMPT\n\nEXTRA"
        assert "SHOULD NOT APPEAR" not in system

    def test_extra_optional(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        app = _make_app({"use_default_system_prompt": True})
        compete = CompetitionOrchestrator(app, judge_provider="claude")

        assert compete._build_competition_system() == "BASE PROMPT"


class TestReconMaxRoundsFallback:
    def test_malformed_value_falls_back_to_default(self):
        cfg = ConfigManager()
        cfg.data["orchestration"] = {"recon_max_rounds": "not-a-number"}
        merged = cfg.get_orchestration_config()
        assert merged["recon_max_rounds"] == 16

    def test_default_when_absent_is_16(self):
        cfg = ConfigManager()
        cfg.data["orchestration"] = {}
        merged = cfg.get_orchestration_config()
        assert merged["recon_max_rounds"] == 16
