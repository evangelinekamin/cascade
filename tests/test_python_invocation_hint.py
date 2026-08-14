"""The `python` vs `python3` hint appears only when this box lacks `python`.

On an environment with only `python3` on PATH (this WSL box, CI images), a
tool-loop model spends a whole round issuing `python ...`, hits
`127 python: not found`, then self-corrects. `python_invocation_hint` steers it
up front -- but conditionally: it must stay silent where `python` exists so the
guidance never asserts a falsehood. The same helper feeds the chat system prompt
and the solve worker's system prompt.
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cascade.cli import CascadeCore
from cascade.config import ConfigManager
from cascade.runtime import python_invocation_hint
from cascade.screens.main import MainScreen
from cascade.swarm.solve import worker_system_for

_HINT_MARK = "no `python` on PATH"


def test_hint_present_when_python_absent():
    with patch("cascade.runtime.shutil.which", return_value=None):
        hint = python_invocation_hint()
    assert _HINT_MARK in hint
    assert "python3" in hint


def test_hint_absent_when_python_present():
    with patch("cascade.runtime.shutil.which", return_value="/usr/bin/python"):
        assert python_invocation_hint() == ""


def test_worker_system_includes_hint_only_when_python_absent():
    with patch("cascade.runtime.shutil.which", return_value=None):
        with_hint = worker_system_for("deepseek/deepseek-v4-flash")
    with patch("cascade.runtime.shutil.which", return_value="/usr/bin/python"):
        without_hint = worker_system_for("deepseek/deepseek-v4-flash")

    assert _HINT_MARK in with_hint
    assert _HINT_MARK not in without_hint
    # The base worker contract and per-model steering ride in both cases; only
    # the environment note is gated on detection.
    assert "isolated git worktree" in with_hint
    assert "isolated git worktree" in without_hint
    assert "replace_in_file" in without_hint  # deepseek steering, unfiltered


def _chat_cli_app():
    tmp = tempfile.mkdtemp()
    manager = ConfigManager(str(Path(tmp) / "config.yaml"))
    return SimpleNamespace(
        prompt_pipeline=CascadeCore._build_prompt_pipeline(
            SimpleNamespace(config=manager, project=SimpleNamespace(found=False))
        ),
        config=manager,
        context_builder=SimpleNamespace(source_count=0),
        providers={"openrouter": SimpleNamespace(
            config=SimpleNamespace(model="z-ai/glm-5.2"),
            _use_cli_proxy=False,
            _use_oauth_cli=False,
        )},
        tool_registry={"read_file": object(), "run_command": object()},
    )


def test_chat_system_prompt_carries_hint_only_when_python_absent():
    screen = MainScreen(active_provider="openrouter", mode="build")

    with patch("cascade.runtime.shutil.which", return_value=None):
        with_hint = screen._build_system_prompt(_chat_cli_app(), "run the tests", "openrouter") or ""
    with patch("cascade.runtime.shutil.which", return_value="/usr/bin/python"):
        without_hint = screen._build_system_prompt(_chat_cli_app(), "run the tests", "openrouter") or ""

    assert _HINT_MARK in with_hint
    assert _HINT_MARK not in without_hint
