"""Delegate a read-only investigation to a fresh sub-agent.

The single-turn chat agent has one context, and reading five files to answer a
question spends it on detail the agent does not need to keep. Delegation moves
that reading into a separate context: a sub-agent investigates the repository
with read-only tools and returns only a written digest, so the caller's context
stays clean for reasoning and editing.

It is read-only by construction. The sub-agent runs the same investigation loop
as reconnaissance -- ``run_recon`` over ``workspace.build_read_only()`` -- so
there is no path by which a delegated investigation can modify the tree it is
describing, run a shell command, or change anything. That safety is why the tool
is marked concurrent: several investigations of independent areas can run in one
turn without any risk of them stepping on each other.

That guarantee holds only for direct-API providers, whose tool set ``run_recon``
fully controls. A CLI-proxy provider (Claude, Gemini, or Codex driving its own
native agent) discards ``build_read_only()`` and would run a write-capable agent
in the real checkout, and an ACP agent (Gemini through Antigravity) keeps native
tools of its own beside it, so ``_investigation_lane`` refuses to select either
-- the same refusal the recon lane makes. If no direct-API provider is configured,
delegation reports that none is available rather than run an unconstrained agent.

Concurrency is safe without locking because each call mints its OWN provider.
``_lane_provider`` constructs a fresh provider instance per call (re-attaching the
hook and permission gates), so parallel delegations never share a mutable
``config.model`` -- there is nothing to race on.
"""

from __future__ import annotations

import os

from .auto import _lane_provider
from .recon import run_recon
from ..tools.schema import ToolDef, callable_to_tool_def

# Tuned for open-ended investigation, not scouting-for-a-change: the caller wants
# a digest that answers a question, so the loop is told to report findings rather
# than characterise a change and defer the plan to an orchestrator.
_DELEGATE_SYSTEM = """\
You are a read-only investigator. Another AI system has delegated a focused \
investigation to you so it can keep its own context clean. You see only the \
task, not the conversation it came from.

Use the read-only tools to carry out the investigation concretely and with real \
paths. Read, search, and trace as widely as the task needs, then report back a \
clear written digest of what you found:
- answer the task directly, organised so the caller can act on it without \
re-reading the code
- cite the real paths and symbols you actually inspected -- a path you guessed \
is worse than none
- say what you could not determine rather than filling it in

You cannot edit files, run shell commands, or change anything, and you are not \
being asked to. Do not propose a plan of changes unless the task asks for one; \
report findings.
"""


def _is_cli_proxy(provider) -> bool:
    """Whether *provider* drives a native agent instead of the direct API.

    A CLI proxy ignores the read-only tool set and runs a write-capable agent in
    the real checkout; an ACP agent gets the tool set but keeps native tools of
    its own beside it. Neither can serve a read-only investigation. Mirrors the
    flags the recon lane checks.
    """
    return bool(
        getattr(provider, "_use_cli_proxy", False)
        or getattr(provider, "_use_oauth_cli", False)
        or getattr(provider, "_use_acp", False)
    )


def _investigation_lane(app, requested: str) -> tuple[str, str, dict]:
    """Resolve which provider and model run the investigation, and its prefs.

    Precedence: an explicit *requested* provider, else the recon provider Cascade
    picks centrally (the same one a ``/cascade`` run scouts with), else the app's
    default provider. A candidate is usable only if it is configured AND a
    direct-API provider: a CLI proxy is skipped because ``run_recon`` cannot hold
    it to read-only tools (see module docstring). If none qualifies, returns empty
    and the tool reports that no provider is available.
    """
    orchestration = app.config.get_orchestration_config()
    preferences = dict(orchestration.get("provider_preferences", {}))

    def usable(name: str) -> bool:
        provider = app.providers.get(name)
        return provider is not None and not _is_cli_proxy(provider)

    if requested and usable(requested):
        return requested, app.providers[requested].config.model, preferences

    recon_provider = orchestration.get("recon_provider", "")
    if usable(recon_provider):
        return recon_provider, orchestration.get("recon_model", ""), preferences

    default = app.config.get_default_provider()
    if usable(default):
        return default, app.providers[default].config.model, preferences

    return "", "", preferences


def build_delegate_tool(app, *, provider_name: str = "") -> ToolDef:
    """A ``delegate`` tool bound to *app*, running on its recon/scout provider.

    *provider_name*, when given, pins the investigation to that provider instead
    of the recon default.
    """

    def delegate(task: str, focus: str = "") -> str:
        """Delegate a focused, read-only investigation to a fresh sub-agent and get back a written digest.

        Use this whenever answering the user would otherwise require YOU to read many files, trace a
        subsystem, or search broadly -- work that would fill your context with detail you do not need to
        keep. The sub-agent reads the codebase in its own isolated context and returns only its findings,
        so your context stays clean for reasoning and editing.

        Good tasks to delegate:
        - "Map how authentication works: where tokens are issued, validated, and refreshed."
        - "Find every call site of run_solve and summarize how each one uses the result."
        - "Investigate why the test suite is slow -- which fixtures dominate setup."

        Prefer delegating over reading five or more files yourself. You can call this several times in one
        turn to investigate independent areas in parallel. The sub-agent is READ-ONLY: it cannot edit, run
        shell commands, or change anything. For work that changes code, do it yourself.

        Args:
            task: The investigation to carry out, phrased as a clear goal. Be specific about what to find and what to report back.
            focus: Optional extra context -- files, symbols, or constraints to steer the search.
        """
        try:
            name, model, preferences = _investigation_lane(app, provider_name)
            provider = _lane_provider(app, name, model, preferences)
            if provider is None:
                return (
                    "No read-only-capable provider is available to delegate to; "
                    "carry out the investigation yourself."
                )
            report = run_recon(
                provider,
                task,
                root=os.getcwd(),
                context=focus,
                system=_DELEGATE_SYSTEM,
            )
            if report.error:
                return f"The investigation could not be completed: {report.error}"
            return report.findings or "The investigation produced no findings."
        except Exception as exc:  # noqa: BLE001 - a failed delegation is a string, not a crash
            return f"The investigation could not be completed: {exc}"

    return callable_to_tool_def(
        "delegate", delegate, read_only=True, concurrent=True,
    )
