"""Cascade's per-user state is owner-only.

The config, cache and data roots hold conversations, command output, fetched
pages, run logs, worktrees and the config's API keys. A root left at the
default umask (0755) exposes every file under it to other local users however
each file is written, so the roots themselves are the guarantee.
"""

import stat
from pathlib import Path

from click.testing import CliRunner

from cascade import cli as cli_module
from cascade import repl
from cascade.config import ConfigManager
from cascade.runtime import ensure_private_dir, secure_state_roots, state_roots


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_ensure_private_dir_creates_owner_only(tmp_path):
    target = tmp_path / "cascade"

    assert ensure_private_dir(target) == target
    assert _mode(target) == 0o700


def test_ensure_private_dir_tightens_an_existing_loose_dir(tmp_path):
    target = tmp_path / "cascade"
    target.mkdir(mode=0o755)
    target.chmod(0o755)

    ensure_private_dir(target)

    assert _mode(target) == 0o700


def test_state_roots_follow_home_and_xdg_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))

    assert state_roots() == (
        tmp_path / ".config" / "cascade",
        tmp_path / "xdg-cache" / "cascade",
        tmp_path / ".local" / "share" / "cascade",
    )


def test_secure_state_roots_makes_every_root_owner_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    loose = tmp_path / ".cache" / "cascade"
    loose.mkdir(parents=True)
    loose.chmod(0o755)

    secure_state_roots()

    for root in state_roots():
        assert _mode(root) == 0o700, root


def test_config_file_is_created_owner_only(tmp_path):
    config_path = tmp_path / "config.yaml"

    ConfigManager(str(config_path))

    assert _mode(config_path) == 0o600


def test_config_save_tightens_a_loose_existing_file(tmp_path):
    config_path = tmp_path / "config.yaml"
    manager = ConfigManager(str(config_path))
    config_path.chmod(0o644)

    manager.save()

    assert _mode(config_path) == 0o600


def test_cascade_cli_secures_state_before_any_command(monkeypatch):
    calls = []
    monkeypatch.setattr(cli_module, "secure_state_roots", lambda: calls.append(1))

    CliRunner().invoke(cli_module.cli, ["login", "--help"])

    assert calls == [1]


def test_cascade_tui_secures_state_before_starting(monkeypatch):
    order = []
    monkeypatch.setattr(repl, "secure_state_roots", lambda: order.append("secure"))

    class _Core:
        def __init__(self):
            order.append("core")

    class _Tui:
        def __init__(self, cli_app):
            pass

        def run(self, mouse):
            order.append("run")

    monkeypatch.setattr(cli_module, "CascadeCore", _Core)
    monkeypatch.setattr("cascade.app.CascadeTUI", _Tui)
    monkeypatch.setattr("sys.argv", ["cascade"])

    repl.main()

    assert order == ["secure", "core", "run"]
