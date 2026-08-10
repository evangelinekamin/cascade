"""Reading the repository before the orchestrator plans against it.

Without this, the orchestrator decomposes from the prompt and the conversation
alone -- so it guesses at where code lives, what the module layout is, and what
conventions a change has to respect. Those guesses become task prompts, and a
worker handed a wrong path either invents a parallel structure or spends its
whole budget discovering the real one. It is much cheaper to look once, up
front, than for every worker to rediscover the same thing in isolation.

Recon is the one role Cascade picks on the user's behalf, because which model
reads a repository faithfully is measurable rather than a matter of taste. It is
read-only by construction: it gets ``build_read_only()``, so there is no path by
which scouting can modify the tree it is describing.

The report is bounded. It is about to be prepended to an orchestrator prompt,
and an unbounded repository dump would crowd out the thing it is meant to
inform.
"""

from contextlib import nullcontext
from dataclasses import dataclass

# Enough to characterise a subsystem, not so much that it displaces the request
# it is attached to.
FINDINGS_CAP = 6000

_RECON_SYSTEM = """\
You are scouting a repository so another model can plan a change to it. You are \
not answering the user and not proposing the change yourself.

Use the read-only tools to establish, concretely and with real paths:
- where the code this request touches actually lives, and what the module layout is
- what already exists that the change should reuse rather than reinvent
- the conventions a change must follow here: test layout and framework, naming, \
error handling, how similar features are wired in
- anything that makes the request harder than it looks, or that rules out an \
obvious-seeming approach

Report as terse notes, not prose. Cite real paths you actually read -- a path \
you guessed is worse than no path, because the planner will hand it to a worker \
as fact. If you could not determine something, say so rather than filling it in.

Do not propose a task breakdown. That is the planner's job, and it has context \
you do not.
"""


@dataclass(frozen=True)
class ReconReport:
    """What scouting found, ready to prepend to a planning prompt."""

    findings: str = ""
    rounds: int = 0
    error: str = ""

    @property
    def useful(self) -> bool:
        return bool(self.findings.strip())

    def as_briefing(self) -> str:
        """The findings as a labelled block, or empty when there is nothing."""
        if not self.useful:
            return ""
        return (
            "Reconnaissance of the repository (read-only, cite-checked):\n"
            f"{self.findings.strip()}"
        )


def _relative(target: str, root: str) -> str:
    """Shorten an absolute path against the repo root for display.

    The dock line is one row wide; an absolute path spends most of it on a
    prefix identical for every line, which is the part carrying no information.
    """
    import os

    if not target:
        return ""
    try:
        base = os.path.abspath(root or ".")
        if os.path.isabs(target) and os.path.commonpath([base, target]) == base:
            return os.path.relpath(target, base)
    except (ValueError, OSError):
        pass
    return target


def _bound(text: str, cap: int = FINDINGS_CAP) -> str:
    """Keep the head: a scout front-loads what it found."""
    body = (text or "").strip()
    if len(body) <= cap:
        return body
    return body[:cap].rstrip() + "\n[... recon notes truncated]"


def run_recon(
    provider,
    objective: str,
    *,
    root: str = ".",
    max_rounds: int = 16,
    context: str = "",
    on_action=None,
    cancel_token=None,
    command_timeout: float = 120.0,
    system: str = _RECON_SYSTEM,
) -> ReconReport:
    """Read the repository for *objective*. Never raises; degrades to empty.

    A failed scout is a worse plan, not a failed run -- planning without a
    briefing is exactly what the run did before this existed, so falling back to
    it is safe.

    *system* defaults to the change-scouting prompt. A caller doing open-ended
    investigation rather than scouting-for-a-change (e.g. the delegate tool)
    passes its own prompt, so the loop is not biased toward describing a change
    that is not being made.
    """
    if provider is None:
        return ReconReport()

    from .workspace import WorkspaceTools

    workspace = WorkspaceTools(
        root, command_timeout=command_timeout, cancel_token=cancel_token,
    )

    def tool_event(event) -> None:
        if on_action is None:
            return
        # Only the start: tool_start and tool_done both fire for every call, and
        # reporting both makes the line flicker between a call and its echo.
        if getattr(event, "kind", "") != "tool_start":
            return
        name = getattr(event, "tool_name", "")
        args = getattr(event, "tool_input", None) or {}
        target = ""
        if isinstance(args, dict):
            target = _relative(
                str(args.get("path") or args.get("pattern") or args.get("query") or ""),
                root,
            )
        # Sub-activity, not a spinner: a bare "reading the repository" for ninety
        # seconds reads as a hang and gets cancelled at forty-five.
        line = f"{name} {target}".strip()[:80]
        if line:
            on_action(line)

    request = f"{context}\n\nRequest:\n{objective}" if context else objective
    # Provider-side cancellation runs through cancellation_scope, not through
    # the tools: passing the token to WorkspaceTools alone stops the next tool
    # call but lets a 16-round loop's model calls and its final long report run
    # to completion. Every other lane wraps this; recon was the one that did not.
    scope = getattr(provider, "cancellation_scope", None)
    guarded = (
        scope(cancel_token)
        if callable(scope) and cancel_token is not None
        else nullcontext()
    )
    try:
        with guarded:
            response, log = provider.ask_with_tools(
                [{"role": "user", "content": request, "provider": "openrouter"}],
                workspace.build_read_only(),
                system=system,
                max_rounds=max_rounds,
                on_tool_event=tool_event,
            )
    except Exception as exc:  # noqa: BLE001 - a bad scout must not fail the run
        return ReconReport(error=str(exc))

    return ReconReport(
        findings=_bound(response or ""),
        rounds=len(log or ()),
    )


def recon_system() -> str:
    return _RECON_SYSTEM
