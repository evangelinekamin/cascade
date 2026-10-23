"""Secrets load from a .env without ever overriding the real environment."""

import os
from pathlib import Path

from cascade.dotenv import load_dotenv, parse_env


def test_parses_the_shapes_a_real_env_file_has():
    parsed = parse_env(
        "\n".join([
            "# a comment",
            "",
            "PLAIN=value",
            "export EXPORTED=exported-value",
            'DOUBLE="double quoted"',
            "SINGLE='single quoted'",
            "SPACED = spaced out ",
            "EMPTY=",
        ])
    )
    assert parsed == {
        "PLAIN": "value",
        "EXPORTED": "exported-value",
        "DOUBLE": "double quoted",
        "SINGLE": "single quoted",
        "SPACED": "spaced out",
        "EMPTY": "",
    }


def test_a_secret_containing_an_equals_sign_survives():
    # Base64 and JWT secrets routinely contain '='; only the FIRST '=' splits.
    assert parse_env("K=abc=def==")["K"] == "abc=def=="


def test_an_unmatched_quote_is_left_alone():
    # More likely part of the secret than a syntax error.
    assert parse_env("K=\"unclosed")["K"] == '"unclosed'


def test_junk_lines_are_skipped_not_raised():
    assert parse_env("no_equals_here\n#c\n\n   \nK=v") == {"K": "v"}


def test_loads_into_the_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("CASCADE_TEST_LOADED=from-file\n")
    monkeypatch.delenv("CASCADE_TEST_LOADED", raising=False)

    applied = load_dotenv(env_file)

    assert applied == {"CASCADE_TEST_LOADED": "from-file"}
    assert os.environ["CASCADE_TEST_LOADED"] == "from-file"


def test_a_real_environment_variable_always_wins(tmp_path, monkeypatch):
    # An export or a CI secret must never be overridden by a stale file.
    env_file = tmp_path / ".env"
    env_file.write_text("CASCADE_TEST_PRESET=from-file\n")
    monkeypatch.setenv("CASCADE_TEST_PRESET", "from-shell")

    applied = load_dotenv(env_file)

    assert applied == {}
    assert os.environ["CASCADE_TEST_PRESET"] == "from-shell"


def test_a_missing_file_is_not_an_error(tmp_path):
    assert load_dotenv(tmp_path / "does-not-exist.env") == {}


def test_config_resolves_a_reference_through_the_env_file(tmp_path, monkeypatch):
    """The point of the feature: config holds ${VAR}, the .env holds the secret."""
    import yaml

    from cascade.config import ConfigManager

    monkeypatch.delenv("CASCADE_TEST_KEY", raising=False)
    user_env = tmp_path / ".config" / "cascade" / ".env"
    user_env.parent.mkdir(parents=True)
    user_env.write_text("CASCADE_TEST_KEY=sk-from-dotenv\n")
    # conftest empties the search paths so no test reads the user's real
    # files; this test IS the search-path integration, so restore the real
    # default under a scratch HOME -- it can only find the file written above.
    import cascade.dotenv as _dotenv

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(_dotenv, "_SEARCH_PATHS", _dotenv.DEFAULT_SEARCH_PATHS)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "providers": {
            "openrouter": {
                "enabled": True,
                "api_key": "${CASCADE_TEST_KEY}",
                "model": "openai/gpt-5.6-luna",
            },
        },
    }))

    provider = ConfigManager(str(config_path)).get_provider_config("openrouter")

    assert provider is not None
    assert provider.api_key == "sk-from-dotenv"


def test_only_the_user_level_env_is_searched():
    """A repo's own .env is untrusted input, so it is never searched.

    Cascade is launched inside checkouts it did not write. A cloned repo's .env
    loaded into os.environ could set LD_PRELOAD, GIT_CONFIG_* or a provider
    base URL, which then reach git, run_command, hooks and the claude/gemini
    child processes -- code execution, or keys sent to someone else's server --
    or swap in another account's API key and read every prompt. Only the file
    in Cascade's owner-only config dir is the user's own.
    """
    import cascade.dotenv as dotenv_mod

    assert dotenv_mod.DEFAULT_SEARCH_PATHS == (Path("~/.config/cascade/.env"),)


def test_a_hostile_repo_env_is_ignored_while_the_user_env_loads(tmp_path, monkeypatch):
    import cascade.dotenv as dotenv_mod

    home = tmp_path / "home"
    (home / ".config" / "cascade").mkdir(parents=True)
    (home / ".config" / "cascade" / ".env").write_text("CASCADE_TEST_USER_KEY=from-user\n")
    repo = tmp_path / "cloned-repo"
    repo.mkdir()
    (repo / ".env").write_text(
        "CASCADE_TEST_HOSTILE=1\nCASCADE_TEST_USER_KEY=from-repo\n",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    monkeypatch.setattr(dotenv_mod, "_SEARCH_PATHS", dotenv_mod.DEFAULT_SEARCH_PATHS)
    for key in ("CASCADE_TEST_HOSTILE", "CASCADE_TEST_USER_KEY"):
        monkeypatch.delenv(key, raising=False)

    applied = load_dotenv()

    assert applied == {"CASCADE_TEST_USER_KEY": "from-user"}
    assert "CASCADE_TEST_HOSTILE" not in os.environ


def test_the_shell_still_beats_every_file(tmp_path, monkeypatch):
    import cascade.dotenv as dotenv_mod

    first = tmp_path / "a.env"
    first.write_text("LAYERED_KEY=from-file\n")
    monkeypatch.setattr(dotenv_mod, "_SEARCH_PATHS", (first,))
    monkeypatch.setenv("LAYERED_KEY", "from-shell")

    assert load_dotenv() == {}
    assert os.environ["LAYERED_KEY"] == "from-shell"
