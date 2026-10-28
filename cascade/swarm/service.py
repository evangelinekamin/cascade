"""The shared conversation-to-run boundary for terminal and headless callers.

The UI renders events; this module resolves lanes, supplies planning tools and
executes the resulting plan. A routed cascade and a manually launched cascade
therefore use the same worker, recovery and objective-acceptance machinery.
"""
from __future__ import annotations

from pathlib import Path

from .plan_session import PlanSession, planning_system, planning_tools
from .roles import ORCHESTRATOR, WORKER, VERIFIER, resolve_roles
from .continuation import turn_spend


def role_lane(app, roles, role_name, caps=None):
    from .auto import _lane_provider

    role = roles[role_name]
    config = app.config.get_orchestration_config()
    preferences = config.get(f"{role_name}_provider_preferences")
    if preferences is None:
        preferences = config.get("provider_preferences", {})
    provider = _lane_provider(app, role.provider, role.model, dict(preferences or {}), caps=caps)
    return provider


def build_planning_tools(app, session, root, provider_name, token=None):
    from .consult import build_consult_tool
    from .run_log_tool import build_read_run_log_tool
    from .workspace import WorkspaceTools

    return planning_tools(
        WorkspaceTools(root, cancel_token=token).build_read_only(), session,
        build_consult_tool(app.providers, caller_provider=provider_name),
        build_read_run_log_tool(),
    )


def planning_turn(app, provider, messages, tools, *, context="", on_tool_event=None):
    return provider.ask_with_tools(
        messages, tools, system=planning_system(context),
        max_rounds=int(app.config.get_orchestration_config().get("planning_max_rounds", 60)),
        on_tool_event=on_tool_event,
    )


def execute_plan(app, objective, session, *, roles=None, root=".", **kwargs):
    from .cascade_run import run_cascade
    from .planner import budget_tier_of

    if not session.launched:
        raise ValueError("No plan has been launched")
    roles = roles or resolve_roles(app.config)
    worker = roles[WORKER]
    escalation = roles[VERIFIER]
    same_lane = (worker.provider, worker.model) == (escalation.provider, escalation.model)
    lanes = {name: role_lane(app, roles, name) for name in (WORKER, ORCHESTRATOR)}
    for role_name, provider in lanes.items():
        if provider is None:
            raise ValueError(f"The {role_name} provider is not configured")
    recovery = None if same_lane else role_lane(app, roles, VERIFIER)
    if not same_lane and recovery is None:
        raise ValueError("The configured escalation provider is not available")
    return run_cascade(
        app, objective,
        worker_provider=lanes[WORKER], worker_model=worker.model,
        escalation_provider=recovery,
        escalation_model="" if same_lane else escalation.model,
        orchestrator=lanes[ORCHESTRATOR],
        orchestrator_plan=session.request.plan,
        budget_tier=budget_tier_of(session.request.plan, session.request.tier),
        plan_path=session.saved_path, root=root, **kwargs,
    )


def run_objective(app, objective, *, root=".", context="", on_event=None,
                  on_tool_event=None, cancel_token=None, run_context=None):
    """One headless conversational turn, optionally followed by a full run.

    No launch is a normal planning reply. The supervisor may need to clarify the
    objective; it must not be converted into a fabricated one-task fanout.
    """
    roles = resolve_roles(app.config)
    provider = role_lane(app, roles, ORCHESTRATOR)
    if provider is None:
        raise ValueError("The orchestrator provider is not configured")
    session = PlanSession(prompt=objective)
    tools = build_planning_tools(app, session, root, roles[ORCHESTRATOR].provider, cancel_token)
    if cancel_token:
        cancel_token.checkpoint()
    with provider.working_directory(root), provider.cancellation_scope(cancel_token):
        reply, _ = planning_turn(app, provider, [{"role": "user", "content": objective}],
                                 tools, context=context, on_tool_event=on_tool_event)
    spend = turn_spend(provider)
    if cancel_token:
        cancel_token.checkpoint()
    if not session.launched:
        return None, reply, spend, roles
    result = execute_plan(
        app, objective, session, roles=roles, root=root, context=context,
        on_event=on_event or (lambda event: None), cancel_token=cancel_token,
        run_context=run_context,
    )
    return result, reply, spend, roles


def apply_run(run, cwd, *, require_current=False):
    """Apply and durably mark a run exactly once, using the shared atomic gate."""
    from .run_log import git_head, mark_landed
    from .worktree import WorktreeManager

    run_id = str(run.get("run_id") or "")
    if run.get("landed_at"):
        return False, f"Run {run_id[:8]} was already applied."
    if require_current and run.get("verification_passed") is False:
        return False, "The merged result failed verification; its patch is retained for recovery."
    head = git_head(cwd)
    stale = not head or not run.get("base_sha") or run["base_sha"] != head
    warning = "Warning: this run was built on a different commit; attempting its patch.\n" if stale else ""
    if require_current and stale:
        return False, "The project changed since this run started; its patch is retained for review."
    patch = run.get("integration_patch") or ""
    if not patch:
        return False, "No changes to apply."
    applied, message = WorktreeManager.apply_to_tree(cwd, patch)
    if applied:
        paths = WorktreeManager._patched_paths(patch)
        mark_landed(run_id, paths)
        return True, warning + f"Applied cascade run {run_id[:8]} to your working tree: {', '.join(paths[:8])}"
    return False, warning + f"Apply failed: {message}. The run's patch has been retained."


def land_result(result, root):
    from .run_log import load_run

    if not result.run_log_path:
        return False, ""
    run = load_run(Path(result.run_log_path).parent.name)
    return apply_run(run, root, require_current=True) if run else (False, "")
