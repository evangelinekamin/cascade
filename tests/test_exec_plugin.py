"""Tests for the opt-in shell execution plugin."""

import tempfile
from pathlib import Path

import pytest

from cascade.plugins.execution import ExecPlugin
from cascade.plugins.registry import get_plugin_registry
from cascade.config import ConfigManager
from cascade.tools.schema import ToolError


def test_run_command_returns_output_and_exit_code():
    out = ExecPlugin.run_command("echo cascade-ok")
    assert "Exit code: 0" in out
    assert "cascade-ok" in out


def test_run_command_reports_nonzero_exit():
    out = ExecPlugin.run_command("exit 3")
    assert "Exit code: 3" in out


def test_an_absurdly_long_command_is_refused_before_it_runs(tmp_path, monkeypatch):
    """Regression (2026-10-27): a helper's runaway reply was one shell command
    hundreds of kilobytes long. It failed only at exec (E2BIG), after the
    permission review and with nothing useful to say to the model."""
    monkeypatch.chdir(tmp_path)
    command = "touch ran; " + "echo x; " * 3000

    with pytest.raises(ToolError, match="write_file"):
        ExecPlugin.run_command(command)

    assert not (tmp_path / "ran").exists()


def test_a_long_but_ordinary_script_still_runs():
    script = "python3 - <<'PY'\n" + "x = 1\n" * 1500 + "print('ok')\nPY"

    assert "ok" in ExecPlugin.run_command(script)


def test_run_command_truncates_long_output_to_tail():
    out = ExecPlugin.run_command("for i in $(seq 1 5000); do echo line$i; done")
    assert "truncated" in out
    assert "line5000" in out  # the tail is what's kept


def test_exec_plugin_registered_with_run_command_tool():
    registry = get_plugin_registry()
    assert "exec" in registry
    assert "run_command" in registry["exec"]().get_tools()


def test_tools_config_defaults_exec_on():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        # exec (and web) are on by default now that the permission engine
        # gates every call; an explicit tools.<name> still overrides.
        assert manager.get_tools_config()["exec"] is True
        assert manager.get_tools_config()["web"] is True
        # and the freshly written template carries the on default too
        assert manager.data["tools"]["exec"] is True
