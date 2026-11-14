"""Shared pytest fixtures."""

import pytest

import cascade.providers.openrouter as _openrouter


@pytest.fixture(autouse=True)
def _no_openrouter_meta_fetch(request):
    """Keep the suite hermetic and fast.

    OpenRouterProvider._apply_meta makes a live network call to fetch endpoint
    metadata on the first request. Disable it via the module flag for every test
    except the module that tests it explicitly -- a flag read at call time,
    rather than patching a method reached through a generator (which the mock
    does not reliably intercept). Nothing else reaches the network or has its
    provider_preferences mutated out from under an assertion.
    """
    is_meta_test = request.module.__name__.rsplit(".", 1)[-1] == "test_openrouter_meta"
    previous = _openrouter._META_ENABLED
    _openrouter._META_ENABLED = is_meta_test
    try:
        yield
    finally:
        _openrouter._META_ENABLED = previous


@pytest.fixture(autouse=True)
def _no_real_dotenv(monkeypatch):
    """Never read the user's real .env files during tests.

    ConfigManager calls load_dotenv() on construction; with the search paths
    live, any test that builds one imports the user's actual secrets into
    os.environ for the rest of the session -- so the suite's outcome (and the
    keys it can leak into fixtures) depends on the machine, not the code.
    Tests that exercise the loader itself pass an explicit path, which
    bypasses the search list entirely.
    """
    import cascade.dotenv as _dotenv

    monkeypatch.setattr(_dotenv, "_SEARCH_PATHS", ())
    yield


@pytest.fixture(autouse=True)
def _no_real_state_roots(monkeypatch):
    """Entry points never create or chmod the user's real state dirs in tests.

    `cascade` and `cascade-cli` call secure_state_roots() before anything else,
    so any test that invokes either would otherwise create ~/.config/cascade
    and its siblings on the machine running the suite. Tests of the function
    itself import it from cascade.runtime, which this leaves alone.
    """
    import cascade.cli as _cli
    import cascade.repl as _repl

    monkeypatch.setattr(_cli, "secure_state_roots", lambda: None)
    monkeypatch.setattr(_repl, "secure_state_roots", lambda: None)


@pytest.fixture(autouse=True)
def _isolated_worktree_cache(tmp_path_factory, monkeypatch):
    """Keep test worktrees out of the user's real cache.

    WorktreeManager mkdtemps under ~/.cache/cascade/worktrees, and
    ``cleanup(keep_provider=...)`` deliberately preserves the kept worktree --
    correct in production, where the user is told to go and look at it, and a
    slow leak in a test suite that creates one per run. Roughly 900 stale
    directories had accumulated there before this fixture existed.

    CASCADE_WORKTREE_ROOT is the supported override, so pointing it at a
    per-session tmp dir fixes every lane at once rather than each test tidying
    up after itself.
    """
    root = tmp_path_factory.mktemp("worktree-cache")
    monkeypatch.setenv("CASCADE_WORKTREE_ROOT", str(root))


@pytest.fixture(autouse=True)
def _isolated_plan_store(tmp_path_factory, monkeypatch):
    """Keep saved plans out of the user's real store.

    A launch is what saves a plan, so every test that exercises one would
    otherwise deposit a throwaway plan in ~/.cache/cascade/plans -- burying the
    real plans `/cascade replay` exists to bring back, and eventually pruning
    them away entirely.
    """
    root = tmp_path_factory.mktemp("plan-store")
    monkeypatch.setenv("CASCADE_PLAN_ROOT", str(root))


@pytest.fixture(autouse=True)
def _isolated_run_log(tmp_path_factory, monkeypatch):
    """Keep run logs out of the user's real cache.

    Every run now writes an append-only log under ~/.cache/cascade/runs; without
    an override each test that exercises a run would leave a run dir there. Same
    discipline as the plan-store fixture, via the CASCADE_RUN_LOG_ROOT override.
    """
    root = tmp_path_factory.mktemp("run-log")
    monkeypatch.setenv("CASCADE_RUN_LOG_ROOT", str(root))


@pytest.fixture(autouse=True)
def _isolated_native_codex_credentials(tmp_path, monkeypatch):
    """Protocol tests must never read the operator's real subscription tokens."""
    monkeypatch.setattr("cascade.codex_auth.native_auth_path", lambda: tmp_path / "native-codex.json")
    monkeypatch.setattr("cascade.codex_auth.cli_auth_path", lambda: tmp_path / "cli-codex.json")


@pytest.fixture(autouse=True)
def _isolated_saved_tokens(tmp_path, monkeypatch):
    """Auth tests must not depend on or write the operator's saved logins."""
    import cascade.auth_store as auth_store
    import cascade.auth_flow as auth_flow
    monkeypatch.setattr(auth_store, "_TOKENS_DIR", tmp_path / "tokens")
    monkeypatch.setattr(auth_flow._store, "_dir", tmp_path / "tokens")
