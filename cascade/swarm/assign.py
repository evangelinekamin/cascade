"""Hand one approved step to a helper agent that works in the user's folder.

The chat agent plans with the user; once a plan is approved, the hands-on work
of each step -- the edits, the test runs, the reading they need -- goes to a
helper on the build lane's model, so that detail never enters the planner's
context. The planner keeps the overview and does the checking.

A helper is a fresh provider on the build mode's binding (the worker role a
/cascade run uses) running the shared worker contract (IN_PROJECT). It gets the
chat agent's own tools minus the ones that belong to the planner -- it cannot
delegate, assign, or keep the todo list -- and every call it makes passes the
same permission engine as the agent that sent it.

What comes back is two accounts of one run. The helper's report says what it
meant to do. Cascade's record -- files changed between two snapshots of the
tree, every command with its exit code, rounds, time and cost -- says what it
did. Putting them side by side is what lets the planner catch "ran the tests"
from a helper that never ran them, without re-reading the code.

The tool is serial on purpose: helpers share the user's working tree, so two at
once could edit the same file. A serial tool also runs on the planner's own
thread, which is how a helper inherits the turn's cancellation token -- Esc
stops the helper too.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from typing import Callable, Optional, Union

from ..history.checkpoint import changed_between, snapshot
from ..history.fs_snapshot import Fingerprint, files_changed, fingerprint
from ..prompts.contract import BRIEF_GUIDE, IN_PROJECT, worker_contract
from ..runtime import python_invocation_hint
from ..tools.executor import current_tool_events
from ..tools.schema import ToolDef, callable_to_tool_def
from .delegate import _is_cli_proxy
from .lifecycle import RunCancelled

# One step, not a session. The longest real step in the 2026-10-22 trials took
# 31 rounds; a helper that degenerated into a loop ran on toward the chat
# agent's 400. Running out triggers the tool loop's tools-withheld wrap-up, so
# a helper stopped here still ends with its report.
HELPER_MAX_ROUNDS = 60

# A helper's limits per reply and on its own history. With none, MiMo's reply
# limit was its whole 131,072-token default: on 2026-10-27 one reply ran to it
# (a shell command of degenerate repetition), and the next request, carrying
# 238K tokens, hung for 8 minutes and failed as "Network connection lost". A
# reply cut off at the cap is refused and re-asked by the tool loop with its
# arguments blanked, and the loop trims old tool output once the history
# passes 0.7 of the window -- so one step can neither run away nor bury itself.
HELPER_MAX_REPLY_TOKENS = 32_768
HELPER_CONTEXT_WINDOW = 131_072

# Planner-only tools. A helper that could delegate or assign would nest a
# second layer of agents nobody briefed; the todo list is the planner's plan.
PLANNER_ONLY_TOOLS = frozenset({"assign", "delegate", "todo"})

_DESCRIPTION = """\
Hand one approved step to a helper agent that makes the change in the project \
folder, and get back its report plus what Cascade recorded about the run.

Use it once the user has approved a plan: give each step that needs real work \
(edits, test runs) to a helper, so the detail stays out of your context and you \
keep the overview. Do a step yourself when it is only a few tool calls. Do not \
use it to understand the code or to make a decision for you -- read first, or \
`delegate` a read-only investigation, then decide, then assign.

A helper works in this folder with your tools and the same permission checks, \
on a fast, low-cost model. Helpers run one at a time. A helper has no context \
but your brief and the repository.

{brief_guide}

What comes back is the helper's report, then Cascade's record of the run: the \
files that actually changed, each command run with its exit code, and the cost. \
The report says what the helper meant to do; the record says what happened. \
Compare the two, look at the changes that matter, and run the plan's checks \
yourself before you tell the user a step is done. A step that comes back \
blocked or partial is yours to resolve: brief it again, adjust the plan, or take \
the decision to the user. A helper that stopped with an error may still have \
changed files; the record lists them. Look at those files before you redo the \
step, so you build on its work or replace it knowingly rather than overwrite it \
unread.

Args:
    brief: The complete, self-contained brief for this one step."""


def helper_system(model: str, tool_names: "set[str]") -> str:
    """The helper's system prompt: the shared contract, placed in the user's folder.

    The same layers a /cascade worker gets on top of it -- the python3 hint and
    any per-model steering, filtered to the tools this helper actually has.
    """
    from .solve import worker_guidance_for

    layers = [
        worker_contract(IN_PROJECT),
        python_invocation_hint(),
        worker_guidance_for(model, available_tools=tool_names),
    ]
    return "\n\n".join(layer for layer in layers if layer)


def _build_lane(app):
    """A fresh provider on the build mode's binding, or None if none is usable.

    A CLI-proxy or ACP provider runs its own native agent and would ignore the
    tool set and permission engine handed to it, so it never serves as a helper.
    """
    from .roles import WORKER, resolve_roles
    from .service import role_lane

    try:
        provider = role_lane(app, resolve_roles(app.config), WORKER, caps={
            "max_tokens": HELPER_MAX_REPLY_TOKENS,
            "context_window": HELPER_CONTEXT_WINDOW,
        })
    except Exception:  # noqa: BLE001 - an unresolvable lane is "no helper"
        return None
    if provider is None or _is_cli_proxy(provider):
        return None
    return provider


def _caller(app):
    """The provider whose tool loop is running on this thread, if any.

    A serial tool runs on its caller's thread, where that provider holds the
    turn's cancellation token and working directory.
    """
    for provider in getattr(app, "providers", {}).values():
        token_of = getattr(provider, "cancellation_token", None)
        if callable(token_of) and token_of() is not None:
            return provider
    return None


# What the helper view and the record need of a helper's events. Its prose
# stays out: the planner reads the report, and the screen shows the calls.
_FORWARDED_EVENTS = frozenset({"tool_pending", "tool_start", "tool_done", "notice"})


def _tree(cwd: str) -> Union[str, Fingerprint, None]:
    """The tree now: a git snapshot, or outside git a file fingerprint."""
    return snapshot(cwd) or fingerprint(cwd)


def _changed(cwd: str, before, after) -> Optional[list[str]]:
    """Files that differ between two _tree states, or None when unknowable."""
    if isinstance(before, str) and isinstance(after, str):
        return changed_between(cwd, before, after)
    if isinstance(before, dict) and isinstance(after, dict):
        return files_changed(before, after)
    return None


def _exit_code(output: object) -> str:
    """'exit N' from a run_command result, or why it never ran.

    The tool log holds what the executor returned: a JSON object carrying
    "result" (the handler's text, which starts "Exit code: N") or "error" (a
    permission refusal or a failure to start).
    """
    text = str(output or "")
    try:
        decoded = json.loads(text)
    except ValueError:
        decoded = None
    if isinstance(decoded, dict):
        if "error" in decoded:
            reason = str(decoded["error"]).strip().splitlines()[:1]
            return f"refused: {reason[0][:120]}" if reason else "refused"
        text = str(decoded.get("result", ""))
    first = text.splitlines()[:1]
    if first and first[0].startswith("Exit code:"):
        return "exit " + first[0].split(":", 1)[1].strip()
    return "did not report an exit code"


def _commands(tool_log: list) -> list[str]:
    rows = []
    for entry in tool_log or ():
        if not isinstance(entry, dict) or entry.get("tool") != "run_command":
            continue
        args = entry.get("input")
        command = args.get("command", "") if isinstance(args, dict) else str(args or "")
        rows.append(f"`{command.strip()[:200]}` ({_exit_code(entry.get('output'))})")
    return rows


def _record(helper, tool_log: list, changed: Optional[list], seconds: float) -> str:
    """Cascade's own account of a helper run: what changed, what ran, the bill."""
    if changed is None:
        files = "unknown (the folder is too large to compare without git)"
    else:
        files = ", ".join(changed) if changed else "none"
    commands = _commands(tool_log)
    rounds = getattr(helper, "last_rounds", None)
    cost = getattr(helper, "last_cost", None)
    spend = [f"{len(tool_log or ())} tool calls"]
    if rounds:
        spend.append(f"{rounds} rounds")
    spend.append(f"{seconds:.0f}s")
    if isinstance(cost, (int, float)):
        spend.append(f"${cost:.4f}")
    lines = [
        "Recorded by Cascade (what happened, independent of the report above):",
        f"- Files changed: {files}",
        f"- Commands run: {'; '.join(commands) if commands else 'none'}",
        f"- {', '.join(spend)} on {getattr(helper.config, 'model', '?')}",
    ]
    return "\n".join(lines)


def build_assign_tool(app, *, lane: Optional[Callable[[], object]] = None) -> ToolDef:
    """An ``assign`` tool bound to *app*. *lane* overrides how a helper is made."""
    make_helper = lane or (lambda: _build_lane(app))

    def assign(brief: str) -> str:
        brief = (brief or "").strip()
        if not brief:
            return "No brief was given. Write this step's brief and call assign again."
        helper = make_helper()
        if helper is None:
            return (
                "No helper is available: the build mode's model must be a direct-API "
                "lane. Do this step yourself."
            )
        caller = _caller(app)
        cwd = caller.get_working_directory() if caller is not None else os.getcwd()
        token = caller.cancellation_token() if caller is not None else None
        tools = {
            name: tool for name, tool in getattr(app, "tool_registry", {}).items()
            if name not in PLANNER_ONLY_TOOLS
        }
        before = _tree(cwd)
        started = time.monotonic()
        # The record is built from the helper's events as they happen, not
        # from what its loop returns: a helper whose stream dies after forty
        # calls never returns, and its record must still name them.
        tool_log: list[dict] = []
        outer = current_tool_events.get()
        agent = str(helper.config.model).rsplit("/", 1)[-1]

        def on_event(event) -> None:
            if event.kind == "tool_done":
                tool_log.append({
                    "tool": event.tool_name, "input": event.tool_input,
                    "output": event.tool_output,
                })
            if outer is not None and event.kind in _FORWARDED_EVENTS:
                outer(replace(event, agent=agent))

        reply, failure = "", ""
        try:
            with helper.working_directory(cwd), helper.cancellation_scope(token):
                reply, _ = helper.ask_with_tools(
                    [{"role": "user", "content": brief}],
                    tools,
                    system=helper_system(helper.config.model, set(tools)),
                    max_rounds=HELPER_MAX_ROUNDS,
                    on_tool_event=on_event,
                )
        except RunCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed helper is a result, not a crash
            failure = str(exc) or type(exc).__name__
        finally:
            after = _tree(cwd)
        changed = _changed(cwd, before, after)
        report = (reply or "").strip() or "(The helper ended without a report.)"
        head = (
            f"The helper stopped with an error: {failure}" if failure
            else f"Helper report:\n{report}"
        )
        return f"{head}\n\n{_record(helper, tool_log, changed, time.monotonic() - started)}"

    assign.__doc__ = _DESCRIPTION.format(brief_guide=BRIEF_GUIDE)
    return callable_to_tool_def("assign", assign, read_only=False, concurrent=False)
