"""Secrets load from a .env without ever overriding the real environment."""

import os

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
    (tmp_path / ".env").write_text("CASCADE_TEST_KEY=sk-from-dotenv\n")
    monkeypatch.chdir(tmp_path)
    # conftest empties the search paths so no test reads the user's real
    # files; this test IS the search-path integration, so restore just the
    # project-relative entry -- inside the chdir'd tmp dir it can only find
    # the file written above, never the user-level one.
    import cascade.dotenv as _dotenv
    from pathlib import Path

    monkeypatch.setattr(_dotenv, "_SEARCH_PATHS", (Path(".env"),))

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


def test_a_project_env_wins_over_the_user_level_one(tmp_path, monkeypatch):
    """Regression: first-match-wins made a user-level .env MASK the project one.

    The documented contract is that a repo-local file overrides the user-level
    baseline. Reading only the first file that existed did the opposite -- once
    ~/.config/cascade/.env existed, the project file was never read at all.
    """
    import cascade.dotenv as dotenv_mod

    user_env = tmp_path / "user.env"
    user_env.write_text("SHARED_KEY=from-user\nONLY_USER=user-only\n")
    project_env = tmp_path / "project" / ".env"
    project_env.parent.mkdir()
    project_env.write_text("SHARED_KEY=from-project\n")

    monkeypatch.setattr(dotenv_mod, "_SEARCH_PATHS", (project_env, user_env))
    for key in ("SHARED_KEY", "ONLY_USER"):
        monkeypatch.delenv(key, raising=False)

    applied = load_dotenv()

    # The project file wins the key they share...
    assert applied["SHARED_KEY"] == "from-project"
    # ...and the user file still supplies everything the project one omits.
    assert applied["ONLY_USER"] == "user-only"


def test_the_shell_still_beats_every_file(tmp_path, monkeypatch):
    import cascade.dotenv as dotenv_mod

    first = tmp_path / "a.env"
    first.write_text("LAYERED_KEY=from-file\n")
    monkeypatch.setattr(dotenv_mod, "_SEARCH_PATHS", (first,))
    monkeypatch.setenv("LAYERED_KEY", "from-shell")

    assert load_dotenv() == {}
    assert os.environ["LAYERED_KEY"] == "from-shell"
