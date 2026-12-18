"""Tests for model-selected workflow routing and constrained execution."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import cascade.swarm.auto as auto
from textual.message_pump import active_app

from cascade.providers.base import ProviderConfig
from cascade.hooks import HookDefinition, HookEvent, HookResult, HookRunner
from cascade.screens.main import MainScreen
from cascade.swarm.auto import RouteDecision, WorkflowKind
from cascade.swarm.outcome import RunOutcome
from cascade.providers.usage import Usage


class _Config:
    def __init__(self, orchestration=None):
        self.orchestration = orchestration or {
            "enabled": True,
            "modes": ["plan", "build", "test"],
            "router_provider": "openrouter",
            "router_model": "openai/gpt-oss-120b",
            "recon_provider": "openrouter",
            "recon_model": "openai/gpt-oss-120b",
            "fast_provider": "openrouter",
            "fast_model": "stepfun/step-3.7-flash",
            "fast_provider_preferences": {
                "allow_fallbacks": True,
                "require_parameters": True,
            },
            "provider_preferences": {
                "order": ["cerebras"],
                "allow_fallbacks": True,
                "require_parameters": True,
            },
            "recon_max_rounds": 10,
        }

    def get_orchestration_config(self):
        return self.orchestration

    def get_prompt_config(self):
        return {}

    def get_escalation_target(self, _provider):
        return None

    def get_model_for(self, provider, mode_name=None, fast=False):
        if provider == "openrouter" and fast:
            return "stepfun/step-3.7-flash"
        return f"{provider}-frontier"


class _FakeOpenRouter:
    route_payload = {
        "workflow": "recon",
        "reason": "repository evidence is required",
        "confidence": 0.94,
    }
    last_instance = None

    def __init__(self, config):
        self.config = config
        self.last_usage = Usage(input=11, output=3)
        self.tools = None
        type(self).last_instance = self

    def ask_structured(self, prompt, schema, **kwargs):
        self.structured_call = (prompt, schema, kwargs)
        return dict(self.route_payload)

    def ask_with_tools(self, messages, tools, **kwargs):
        self.tools = tools
        self.tool_call = (messages, kwargs)
        self.last_usage = Usage(input=20, output=8)
        return "Found it in cascade/config.py.", []


def _app():
    original = _FakeOpenRouter(
        ProviderConfig(api_key="k", model="normal-chat-model")
    )
    return SimpleNamespace(
        config=_Config(),
        providers={"openrouter": original, "openai": MagicMock()},
    ), original


class _FakeWorktreeManager:
    """A WorktreeManager stand-in that hands back a fixed path, doing no git."""

    def __init__(self, path):
        self._path = path
        self.cleaned = False
        self.prepared = []

    def __call__(self, *args, **kwargs):
        return self

    def prepare(self, provider):
        self.prepared.append(provider)
        return SimpleNamespace(provider=provider, path=self._path)

    def cleanup(self, keep_provider=""):
        self.cleaned = True


def _fake_worktree_manager(path):
    """Return (manager, roots) -- the fake manager and a dict the spy fills."""
    return _FakeWorktreeManager(path), {}


def _spy_workspace_tools(roots):
    """A WorkspaceTools factory that records the root it was constructed with."""
    real = auto.WorkspaceTools

    def _factory(root, **kwargs):
        roots["ws"] = root
        return real(root, **kwargs)

    return _factory


def test_auto_routing_is_limited_to_configured_modes(monkeypatch):
    monkeypatch.setattr(auto, "_is_git_worktree", lambda: True)
    app, _original = _app()
    assert auto.should_auto_orchestrate(app, "plan") is True
    assert auto.should_auto_orchestrate(app, "build") is True
    app.config.orchestration["modes"] = ["build"]
    assert auto.should_auto_orchestrate(app, "plan") is False


def test_auto_routing_requires_a_git_worktree(monkeypatch):
    app, _original = _app()
    # Inside a repository an enabled, configured mode orchestrates.
    monkeypatch.setattr(auto, "_is_git_worktree", lambda: True)
    assert auto.should_auto_orchestrate(app, "build") is True
    # Outside one it falls back to ordinary chat, so a prompt in a non-git
    # directory never reaches the worktree manager and its raw git error.
    monkeypatch.setattr(auto, "_is_git_worktree", lambda: False)
    assert auto.should_auto_orchestrate(app, "build") is False


def test_selector_uses_gpt_oss_on_cerebras_without_mutating_chat_provider():
    app, original = _app()
    app.config.orchestration["local_router"] = False  # exercise the model tier
    decision = auto.select_workflow(app, "Review the config implementation", "build")

    routed = _FakeOpenRouter.last_instance
    assert decision.workflow == WorkflowKind.RECON
    assert decision.router_model == "openai/gpt-oss-120b"
    assert decision.input_tokens == 11 and decision.output_tokens == 3
    assert routed is not original
    assert routed.config.model == "openai/gpt-oss-120b"
    assert routed.config.provider_preferences == {
        "order": ["cerebras"],
        "allow_fallbacks": True,
        "require_parameters": True,
    }
    assert original.config.model == "normal-chat-model"


def test_selector_falls_back_to_chat_when_the_router_is_unavailable():
    # When no routing model can be built, an unrouted prompt is handled as chat
    # (which has tools) -- NOT force-routed to a worktree solve by a lexical guess.
    app, _original = _app()
    app.providers = {}
    app.config.orchestration["local_router"] = False  # skip the local tier too

    decision = auto.select_workflow(app, "Implement a parser fix", "build")

    assert decision.workflow == WorkflowKind.CHAT
    assert decision.router_provider == "fallback"


# --- Local first-tier router: precision-1 allowlist (abstains unless certain) ----


def test_local_router_short_circuits_a_clear_edit_without_calling_the_model():
    app, _original = _app()
    _FakeOpenRouter.last_instance = None  # prove the model router is never built

    decision = auto.select_workflow(app, "fix the login redirect bug", "build")

    # A simple edit imperative runs in the cheap chat tool-loop, not a worktree solve.
    assert decision.workflow == WorkflowKind.CHAT
    assert decision.router_provider == "local"
    assert decision.router_model == ""  # no model was consulted
    assert decision.cost == 0.0 and decision.input_tokens == 0
    assert _FakeOpenRouter.last_instance is None  # the API tier was skipped entirely


def test_local_router_can_be_disabled_by_config():
    app, _original = _app()
    app.config.orchestration["local_router"] = False

    decision = auto.select_workflow(app, "fix the login redirect bug", "build")

    # With the local tier off, even a clear-cut prompt reaches the model router.
    assert decision.router_provider == "openrouter"


def test_local_router_allowlist_routes():
    """The only three shapes the local tier will confidently route."""
    # A simple edit imperative -> the chat tool-loop edits and verifies directly.
    edits = [
        "fix the login redirect bug",
        "add a dark-mode toggle to settings",
        "refactor this one function",
        "please add a health-check endpoint",
        "fix the errors codex found",   # referential object is fine; lane-context resolves it
    ]
    for p in edits:
        assert auto._local_route(p, "build").workflow == WorkflowKind.CHAT, p
    recon = ["review the auth module", "explain the config file", "read the codebase"]
    for p in recon:
        assert auto._local_route(p, "build").workflow == WorkflowKind.RECON, p
    for p in ["thanks, that worked", "hey", "hi", "thank you"]:
        assert auto._local_route(p, "build").workflow == WorkflowKind.CHAT, p


def test_local_router_abstains_on_everything_ambiguous():
    """The mis-routes the four reviewers flagged -- each must now abstain."""
    for p in [
        "update: the tests now pass on CI",              # a heading, not a command
        "write me a summary of the codebase",            # addressed to the assistant
        "explain how async/await works in JS",           # general knowledge (the slash)
        "explain how the map function works in JavaScript",  # general knowledge (generic noun)
        "explain how OAuth works, e.g. the refresh flow",    # general knowledge (the dot)
        "Should we update this dependency?",             # a question
        "What does `delete` mean here?",                 # a question
        "can you fix the login bug?",                    # a question (trailing ?)
        "hey, continue fixing it",                       # greeting prefix on an action
        "do option a",                                   # vague deixis
        "the parser thing",                              # no imperative
        "review the parser and fix what's broken",       # "parser" is not a repo-object noun
    ]:
        assert auto._local_route(p, "build") is None, f"{p!r} should abstain"


def test_local_router_is_mode_independent():
    # A simple edit imperative routes to the chat tool-loop in every mode: the
    # think-first modes no longer suppress it, because chat edits cheaply and
    # directly rather than spawning a worktree solve.
    assert auto._local_route("fix the login bug", "plan").workflow == WorkflowKind.CHAT
    assert auto._local_route("fix the login bug", "build").workflow == WorkflowKind.CHAT
    assert (
        auto._local_route("create an implementation plan for OAuth", "plan").workflow
        == WorkflowKind.CHAT
    )
    # Recon stays mode-agnostic (inspection is always safe).
    assert auto._local_route("review the auth module", "plan").workflow == WorkflowKind.RECON
    assert auto._local_route("review the auth module", "build").workflow == WorkflowKind.RECON


def test_complex_edit_prompt_routes_locally_to_cascade_or_pipeline():
    # These used to abstain to the model router, which reliably answered
    # "pipeline" and handed a whole objective to a single worker. The local
    # rules now decide both shapes; see tests/test_route_cascade.py.
    assert auto._local_route(
        "implement the provider fixes across every provider and add independent tests",
        "build",
    ).workflow == WorkflowKind.CASCADE
    assert auto._local_route(
        "build the API and then update its dependent client",
        "build",
    ).workflow == WorkflowKind.PIPELINE


def test_simple_multitool_prompt_routes_to_chat_not_solve():
    # Live repro: a plain "make a file + a test + run it" ask must run in the
    # cheap chat tool-loop (which edits and verifies directly), never a worktree
    # solve. It matches the edit allowlist and carries no complex/parallel signal.
    prompt = "Create a file calc.py with add(a,b) and a pytest, run it."
    assert auto._local_route(prompt, "build").workflow == WorkflowKind.CHAT

    app, _original = _app()
    _FakeOpenRouter.last_instance = None  # the model router must never be built
    decision = auto.select_workflow(app, prompt, "build")
    assert decision.workflow == WorkflowKind.CHAT
    assert decision.router_provider == "local"
    assert _FakeOpenRouter.last_instance is None

    # A genuinely complex, cross-cutting edit is a multi-part objective: the
    # plan-and-fan-out lane owns it, not a single worker.
    assert auto._local_route(
        "refactor the auth handling across every provider", "build"
    ).workflow == WorkflowKind.CASCADE


def test_recon_lane_exposes_only_read_only_tools():
    app, _original = _app()
    decision = RouteDecision(WorkflowKind.RECON, "inspect", 0.9)

    result = auto.execute_auto(app, "Find the config", "openai", decision)

    provider = _FakeOpenRouter.last_instance
    assert result.outcome == RunOutcome.SUCCEEDED
    assert result.execution_provider == "openrouter"
    assert set(provider.tools) == {"read_file", "list_files", "search_files", "read_command_output"}
    assert "write_file" not in provider.tools and "run_command" not in provider.tools
    assert "Found it" in result.text


def test_recon_in_test_mode_can_run_checks_but_not_write(monkeypatch, tmp_path):
    app, _original = _app()
    decision = RouteDecision(WorkflowKind.RECON, "verify it works", 0.9)

    # Test-mode recon must operate on a throwaway worktree, never the real cwd.
    fake_worktree = tmp_path / "recon_wt"
    fake_worktree.mkdir()
    manager, roots = _fake_worktree_manager(str(fake_worktree))
    monkeypatch.setattr(auto, "WorktreeManager", manager)
    monkeypatch.setattr(auto, "WorkspaceTools", _spy_workspace_tools(roots))

    result = auto.execute_auto(
        app, "does this project work?", "openai", decision, mode="test",
    )

    provider = _FakeOpenRouter.last_instance
    assert result.outcome == RunOutcome.SUCCEEDED
    # Test mode is verification: recon can actually run the project's checks.
    assert "run_command" in provider.tools
    # ...but must not modify source (no write/edit tools).
    assert "write_file" not in provider.tools
    # ...and those checks run in the isolated worktree, not the user's checkout.
    assert roots["ws"] == str(fake_worktree)
    assert manager.cleaned is True
    _messages, kwargs = provider.tool_call
    system = kwargs["system"].lower()
    assert "may run" in system
    assert "not edit source" in system


def test_focused_route_delegates_to_verified_solve(monkeypatch):
    app, _original = _app()
    solve_result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        iterations=2,
        provider="openai",
        models_used=("bulk", "frontier"),
        error="",
        diff_stat="1 file changed",
        changed_files=("a.py",),
        worktree_path="/tmp/solve-wt",
        input_tokens=30,
        output_tokens=10,
    )
    called = MagicMock(return_value=solve_result)
    monkeypatch.setattr(auto, "run_solve", called)
    decision = RouteDecision(
        WorkflowKind.SOLVE,
        "focused edit",
        0.8,
        input_tokens=4,
        output_tokens=2,
    )

    result = auto.execute_auto(app, "Fix a.py", "openai", decision)

    called.assert_called_once()
    assert result.outcome == RunOutcome.SUCCEEDED
    assert (result.input_tokens, result.output_tokens) == (34, 12)
    assert "review: git -C /tmp/solve-wt diff" in result.text


def test_unborn_head_reason_states_the_fix(tmp_path):
    import subprocess

    from cascade.swarm.worktree import unborn_head_reason

    # Not a repository at all.
    assert "git init" in (unborn_head_reason(str(tmp_path)) or "")
    # A repository with no commits (the real night-flare failure).
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert "initial commit" in (unborn_head_reason(str(tmp_path)) or "")
    # A repository with a commit is fine.
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t",
         "commit", "-q", "--allow-empty", "-m", "start"],
        cwd=tmp_path, check=True,
    )
    assert unborn_head_reason(str(tmp_path)) is None


def test_worktree_workflows_block_before_planning_in_an_unborn_repo(
    tmp_path, monkeypatch,
):
    # The night-flare failure: a routed pipeline burned a 156k-token planning
    # turn, then died deep in git with "ambiguous argument 'HEAD'". The check
    # must run BEFORE any model call and return an actionable message.
    app, _original = _app()
    monkeypatch.chdir(tmp_path)  # no repo here
    planner = MagicMock(side_effect=AssertionError("planning must not run"))
    monkeypatch.setattr(auto, "run_pipeline", planner)
    decision = RouteDecision(WorkflowKind.PIPELINE, "multi-step build", 0.9)

    result = auto.execute_auto(app, "build the tool", "openai", decision)

    assert result.outcome == RunOutcome.BLOCKED
    assert "git init" in result.text
    planner.assert_not_called()


def test_recon_lane_receives_conversation_context():
    app, _original = _app()
    decision = RouteDecision(WorkflowKind.RECON, "inspect", 0.9)

    auto.execute_auto(
        app, "trace what codex flagged", "openai", decision,
        context="[Prior conversation]\ncodex: CTX_REFERENT the bug is in x.py",
    )

    messages, _kwargs = _FakeOpenRouter.last_instance.tool_call
    # The referent rides along in the recon user message, ahead of the task.
    assert "CTX_REFERENT" in messages[0]["content"]
    assert "trace what codex flagged" in messages[0]["content"]


def test_focused_solve_forwards_conversation_context(monkeypatch):
    app, _original = _app()
    solve_result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED, iterations=1, provider="openai",
        models_used=("bulk",), error="", diff_stat="", changed_files=(),
        worktree_path="/tmp/wt", input_tokens=0, output_tokens=0,
    )
    called = MagicMock(return_value=solve_result)
    monkeypatch.setattr(auto, "run_solve", called)
    decision = RouteDecision(WorkflowKind.SOLVE, "edit", 0.8)

    auto.execute_auto(
        app, "fix the errors codex found", "openai", decision,
        context="codex: CTX_REFERENT list of errors",
    )

    assert called.call_args.kwargs["context"] == "codex: CTX_REFERENT list of errors"


def test_automatic_workflow_lifecycle_hooks_wrap_lane(monkeypatch):
    app, _original = _app()
    observed = []
    app.hook_runner = HookRunner(hooks=(
        HookDefinition(
            name="start",
            event=HookEvent.WORKFLOW_START,
            handler=lambda ctx: (
                observed.append((ctx.event, ctx.workflow, ctx.prompt))
                or HookResult(transformed_value=ctx.prompt + " rewritten")
            ),
        ),
        HookDefinition(
            name="end",
            event=HookEvent.WORKFLOW_END,
            handler=lambda ctx: (
                observed.append((ctx.event, ctx.workflow, ctx.response))
                or HookResult(transformed_value=ctx.response + "\nHOOKED")
            ),
        ),
    ))
    solve_result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        iterations=1,
        provider="openai",
        models_used=("bulk",),
        error="",
        diff_stat="",
        changed_files=(),
        worktree_path="/tmp/wt",
        input_tokens=0,
        output_tokens=0,
    )
    called = MagicMock(return_value=solve_result)
    monkeypatch.setattr(auto, "run_solve", called)

    result = auto.execute_auto(
        app,
        "fix it",
        "openai",
        RouteDecision(WorkflowKind.SOLVE, "edit", 0.8),
    )

    assert called.call_args.args[1] == "fix it rewritten"
    assert result.text.endswith("HOOKED")
    assert [item[0] for item in observed] == [
        "workflow_start",
        "workflow_end",
    ]
    assert all(item[1] == "solve" for item in observed)


def test_automatic_workflow_start_hook_can_block_lane(monkeypatch):
    app, _original = _app()
    app.hook_runner = HookRunner(hooks=(
        HookDefinition(
            name="policy",
            event=HookEvent.WORKFLOW_START,
            handler=lambda _ctx: HookResult(block=True, reason="maintenance"),
        ),
    ))
    called = MagicMock()
    monkeypatch.setattr(auto, "run_solve", called)

    result = auto.execute_auto(
        app,
        "fix it",
        "openai",
        RouteDecision(WorkflowKind.SOLVE, "edit", 0.8),
    )

    assert result.outcome == RunOutcome.BLOCKED
    assert "maintenance" in result.text
    called.assert_not_called()


def test_fast_solve_starts_on_fast_model_then_escalates_to_active_frontier(monkeypatch):
    app, _original = _app()
    solve_result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        iterations=1,
        provider="openrouter",
        models_used=("stepfun/step-3.7-flash",),
        error="",
        diff_stat="1 file changed",
        changed_files=("a.py",),
        worktree_path="/tmp/fast-wt",
        input_tokens=10,
        output_tokens=4,
    )
    called = MagicMock(return_value=solve_result)
    monkeypatch.setattr(auto, "run_solve", called)
    decision = RouteDecision(
        WorkflowKind.SOLVE,
        "tiny localized fix",
        0.95,
        worker_tier="fast",
    )

    result = auto.execute_auto(app, "Fix a one-line typo", "openai", decision)

    kwargs = called.call_args.kwargs
    assert kwargs["provider_name"] == "openrouter"
    assert kwargs["bulk_model_override"] == "stepfun/step-3.7-flash"
    assert kwargs["provider_preferences_override"] == {
        "allow_fallbacks": True,
        "require_parameters": True,
    }
    assert kwargs["escalate_to"] == ("openai", "openai-frontier")
    assert result.outcome == RunOutcome.SUCCEEDED
    assert "fast worker" in result.text


def test_frontier_solve_starts_on_configured_escalation_provider(monkeypatch):
    app, _original = _app()
    app.providers["claude"] = MagicMock()
    app.config.get_escalation_target = lambda provider: (
        "claude" if provider == "openai" else None
    )
    solve_result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        iterations=1,
        provider="claude",
        models_used=("claude-frontier",),
        error="",
        diff_stat="1 file changed",
        changed_files=("a.py",),
        worktree_path="/tmp/frontier-wt",
        input_tokens=10,
        output_tokens=4,
    )
    called = MagicMock(return_value=solve_result)
    monkeypatch.setattr(auto, "run_solve", called)
    decision = RouteDecision(
        WorkflowKind.SOLVE,
        "hard ambiguous change",
        0.9,
        worker_tier="frontier",
    )

    auto.execute_auto(app, "Implement the hard change", "openai", decision)

    kwargs = called.call_args.kwargs
    assert kwargs["provider_name"] == "claude"
    assert kwargs["bulk_model_override"] == "claude-frontier"
    assert kwargs["escalate"] is False


def test_unsafe_fanout_plan_reroutes_to_pipeline(monkeypatch):
    app, _original = _app()
    monkeypatch.setattr(
        auto,
        "run_fanout",
        MagicMock(return_value=SimpleNamespace(
            outcome=RunOutcome.BLOCKED,
            error="invalid parallel plan: overlapping ownership",
        )),
    )
    pipeline = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        provider="openai",
        steps=(SimpleNamespace(
            passed=True,
            id="s1",
            iterations=1,
            description="safe sequential work",
            error="",
        ),),
        error="",
        diff_stat="1 file changed",
        worktree_path="/tmp/pipeline-wt",
        input_tokens=40,
        output_tokens=12,
    )
    pipeline_call = MagicMock(return_value=pipeline)
    monkeypatch.setattr(auto, "run_pipeline", pipeline_call)
    decision = RouteDecision(WorkflowKind.FANOUT, "looked independent", 0.7)

    result = auto.execute_auto(app, "Build both pieces", "openai", decision)

    pipeline_call.assert_called_once()
    assert result.outcome == RunOutcome.SUCCEEDED
    assert "fanout -> pipeline" in result.text


def test_normal_build_mode_prompt_dispatches_selected_workflow(monkeypatch):
    """Automatic orchestration is on the normal prompt path, not slash-command only."""
    cli_app, _original = _app()
    cli_app.providers["openai"] = MagicMock()
    cli_app.prompt_pipeline = MagicMock()
    cli_app.prompt_pipeline.build.return_value = ""
    cli_app.context_builder = MagicMock(source_count=0)
    cli_app.hook_runner = MagicMock()
    cli_app.hook_runner.emit.return_value = None

    app = MagicMock()
    app.cli_app = cli_app
    app.state.messages = []
    app.state.episodes = []
    app.state.compaction_summary = ""  # a real string, as in production
    app.call_from_thread.side_effect = lambda fn, *args: fn(*args)

    screen = MainScreen(
        active_provider="openai",
        mode="build",
        providers=cli_app.providers,
    )
    screen._auto_orchestration_worker = MagicMock()
    decision = RouteDecision(WorkflowKind.SOLVE, "code edit", 0.9)
    monkeypatch.setattr(auto, "select_workflow", MagicMock(return_value=decision))

    token = active_app.set(app)
    try:
        screen._provider_worker("Implement the parser", "openai")
    finally:
        active_app.reset(token)

    screen._auto_orchestration_worker.assert_called_once_with(
        cli_app,
        "Implement the parser",
        "openai",
        decision,
        context="",  # empty history -> no digest, but the arg is threaded
    )


def test_lane_clone_starts_from_the_configured_baseline():
    """A lane clone must never inherit another model's derived window/cliff.

    _apply_meta folds per-model facts (context window, price cliff) into the
    chat provider's live config; a lane cloned from those values would treat
    luna's 272k cliff as an operator pin for a flat-priced model and compact
    for a cost that does not exist.
    """
    from unittest.mock import patch

    from cascade.providers.openrouter import OpenRouterProvider
    from cascade.swarm.auto import _lane_provider

    chat = OpenRouterProvider(
        ProviderConfig(api_key="k", model="openai/gpt-5.6-luna")
    )

    class _Meta:
        effective_context = 1_050_000
        recommended_order = ()
        endpoints = ()
        supports_temperature = True
        price_cliff_tokens = 272_000

    with patch(
        "cascade.providers.openrouter_meta.model_meta", return_value=_Meta()
    ), patch("cascade.providers.openrouter._META_ENABLED", True):
        chat._apply_meta()
    # Preconditions: the chat provider's live config carries derived facts.
    assert chat.config.context_window == 1_050_000
    assert chat.config.price_cliff_tokens == 272_000

    app = SimpleNamespace(providers={"openrouter": chat})
    clone = _lane_provider(app, "openrouter", "xiaomi/mimo-2", {})
    assert clone is not None
    assert clone.config.model == "xiaomi/mimo-2"
    # The clone starts from the operator-configured baseline: no window, no
    # cliff, and above all no cliff mistaken for an operator pin.
    assert clone.config.context_window is None
    assert clone.config.price_cliff_tokens is None
    assert clone._configured_cliff is None


def test_lane_caps_hold_config_at_or_below_a_limit_and_survive_metadata():
    """A capped lane keeps the cap after the first request folds endpoint
    metadata in: OpenRouter resets context_window to the value the provider
    was constructed with, so the cap must be in that value, not set later."""
    from unittest.mock import patch

    from cascade.providers.openrouter import OpenRouterProvider
    from cascade.swarm.auto import _lane_provider

    roomy = OpenRouterProvider(ProviderConfig(api_key="k", model="m"))
    tight = OpenRouterProvider(ProviderConfig(api_key="k", model="m", max_tokens=8_000))
    caps = {"max_tokens": 32_768, "context_window": 131_072}

    capped = _lane_provider(SimpleNamespace(providers={"openrouter": roomy}), "openrouter", "m", {}, caps=caps)
    kept = _lane_provider(SimpleNamespace(providers={"openrouter": tight}), "openrouter", "m", {}, caps=caps)

    class _Meta:
        effective_context = 1_050_000
        recommended_order = ()
        endpoints = ()
        supports_temperature = True
        price_cliff_tokens = None

    with patch("cascade.providers.openrouter_meta.model_meta", return_value=_Meta()), \
            patch("cascade.providers.openrouter._META_ENABLED", True):
        capped._apply_meta()

    assert capped.config.max_tokens == 32_768
    assert capped.config.context_window == 131_072
    # A smaller configured value is an operator choice, and wins.
    assert kept.config.max_tokens == 8_000
    # The chat provider it was cloned from is untouched.
    assert roomy.config.max_tokens is None and roomy.config.context_window is None
