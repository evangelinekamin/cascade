"""Asking the orchestrator whether the objective is actually met yet.

A run used to end where its plan ended. That is the wrong boundary: the plan was
written before any of the code existed, by a model reasoning about a repository
it had only read. Waves finish, some tasks land, one fails on something nobody
could have predicted, and the run stops and hands the user a checklist to
reconcile by hand -- which is the part they wanted delegated.

So after a round of waves the orchestrator gets one more turn. It sees the
ORIGINAL objective and an honest digest of what just happened -- what landed,
what did not and why -- and answers with either "done" or a follow-up plan. A
follow-up plan is a re-plan, not a retry: the orchestrator decides what a failure
means, having read the reason, rather than the executor blindly running the same
prompt into the same wall.

Everything here is bounded on purpose. Rounds are capped, the tier's cost ceiling
still applies, and a round that lands nothing new ends the run -- because a loop
that cannot tell progress from motion is how an unattended agent spends a
budget on nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Iterable, Optional

from ..context.cost_source import UNKNOWN
from ..context.pricing import priced_cost
from ..models import is_subscription_lane
from ..providers.usage import Usage
from .budget import DEFAULT_TIER
from .dag import CascadeTask, Plan
from .events import fold
from .lifecycle import TaskStatus
from .planner import parse_plan
from .run_log_tool import _dropped_line, _landed_line

# How many rounds a tier is willing to pay for. A quick run is a small job the
# user expects back fast, so a single follow-up is the whole allowance; a
# thorough one is already a long-running delegation and can afford another pass.
ROUNDS_BY_TIER: dict[str, int] = {"quick": 2, "standard": 3, "thorough": 4}

DEFAULT_MAX_ROUNDS = ROUNDS_BY_TIER[DEFAULT_TIER]

_FOLLOW_UP_SYSTEM = """\
You planned a run that has now executed one round. Below is the original \
objective and an honest account of what that round landed and what it did not, \
with the reason for each failure.

Decide one thing: is the objective met?

A task line may carry the worker's own report. Read it as the worker's account, \
not as proof: the merged files and the test result are the evidence. A report \
that says blocked, partial or not done names work that is still missing -- \
re-plan it, or drop it deliberately.

If it is met, return exactly {"tasks": [], "done": true}.

If it is not, return a follow-up plan in the same shape you planned with:

{"tasks": [{"id": "...", "description": "...", "prompt": "...", \
"depends_on": [...], "owns": [...]}], "supersedes": ["<task id>", ...], \
"notes": "one sentence, or empty"}

Rules for the follow-up:
- `supersedes` lists the ids -- shown in brackets on each "did not land" line -- \
of the failed or skipped tasks THIS plan replaces. A failure you are \
deliberately abandoning must NOT be listed: an id you leave out is reported to \
the user as work the run did not do, which is the honest answer.
- The workers will start from the MERGED result of the previous round, not from \
the original base. Write prompts against what exists now.
- A task that failed is yours to re-plan, not to re-issue. You have its reason; \
decide what the failure means -- a different approach, a smaller step, or \
dropping it -- and say so in the prompt.
- Plan only what is still missing. Re-doing work that already landed will \
conflict with it.
- Same ownership rule as before: two tasks that can run at once must not claim \
the same file.
- If what remains cannot be fixed by workers -- it needs a decision, a \
credential, a human -- return no tasks and say why in `notes`.
- Never choose models.
"""


def follow_up_system() -> str:
    return _FOLLOW_UP_SYSTEM


def max_rounds_for(tier: str) -> int:
    """The round allowance for a tier, defaulting rather than failing."""
    return ROUNDS_BY_TIER.get((tier or "").strip().lower(), DEFAULT_MAX_ROUNDS)


@dataclass(frozen=True)
class PlanningSpend:
    """What the orchestrator's own turns cost.

    The rounds are the orchestrator's idea, so its planning turns are part of
    the run's bill. Kept as its own total rather than folded silently into the
    workers' because the two answer different questions -- and because a cost
    bound that only ever sees worker spend is not the bound it claims to be.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cost: float = 0.0
    cost_source: str = UNKNOWN
    turns: int = 0

    def add(self, other: "PlanningSpend") -> "PlanningSpend":
        return PlanningSpend(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read=self.cache_read + other.cache_read,
            cache_write=self.cache_write + other.cache_write,
            cost=self.cost + other.cost,
            cost_source=other.cost_source if other.cost else self.cost_source,
            turns=self.turns + other.turns,
        )


@dataclass(frozen=True)
class FollowUp:
    """The orchestrator's answer to "is the objective met?".

    ``plan`` is None when there is nothing more to do. ``supersedes`` holds the
    ids the orchestrator says this plan replaces -- carried as its own field,
    not inferred, because inferring it is what let a run forgive every failure
    it never re-planned and report success with the work undone.
    """

    plan: "Optional[Plan]" = None
    notes: str = ""
    error: str = ""
    supersedes: tuple[str, ...] = ()
    spend: PlanningSpend = PlanningSpend()
    done: bool = False


def round_digest(
    objective: str,
    events,
    *,
    round_index: int,
    merged_green: bool,
    merged_error: str = "",
    verification_output: str = "",
    superseded: Iterable[str] = (),
) -> str:
    """What the round did, in the shape ``read_run_log`` reports a finished run.

    Deliberately the same digest the orchestrator already knows how to read when
    it resumes an old run -- same landed/dropped line format, from the same
    helpers -- so continuing a live run and continuing yesterday's run are one
    skill rather than two.
    """
    view = fold(list(events))
    answered = set(superseded)
    landed = [
        _landed_line(task, {})
        for task in view.tasks
        if task.status is TaskStatus.SUCCEEDED
    ]
    # Ids on the dropped lines, because `supersedes` is answered in ids: a task
    # the orchestrator cannot name is a task it cannot take responsibility for.
    # Anything an earlier round already superseded is settled and left out --
    # re-offering it would invite the same plan twice.
    dropped = [
        f"  [{task.task_id}]{_dropped_line(task)[1:]}"
        for task in view.tasks
        if task.status in (TaskStatus.FAILED, TaskStatus.SKIPPED)
        and task.task_id not in answered
    ]
    lines = [
        f"Objective: {objective}",
        f"Round {round_index} has finished.",
        "",
        "Landed:",
        *(landed or ["  Nothing landed."]),
        "",
        "Did not land:",
        *(dropped or ["  Nothing dropped."]),
        "",
    ]
    if merged_green:
        lines.append("The merged tree passes the project's test command.")
    else:
        lines.append(
            "The merged tree does NOT pass the project's test command"
            + (f": {merged_error}" if merged_error else ".")
        )
    if verification_output:
        lines.extend(["", "Merged verification output (command evidence):", verification_output])
    return "\n".join(lines)


def plan_follow_up(
    orchestrator,
    objective: str,
    digest: str,
    *,
    context: str = "",
    root: str = "",
    cancel_token=None,
) -> FollowUp:
    """Ask for the next round.

    ``error`` is set only when the run should stop for a reason worth telling
    the user; a plain "done" carries the orchestrator's own ``notes`` instead.
    The turn's own spend rides back on the answer, because the caller is the
    only place that can hold the run to a budget.
    """
    if orchestrator is None:
        return FollowUp()

    request = digest if not context else f"{context}\n\n{digest}"
    try:
        from ..providers.base import BaseProvider
        if root and isinstance(orchestrator, BaseProvider):
            from .workspace import WorkspaceTools
            tools = WorkspaceTools(root, cancel_token=cancel_token).build_read_only()
            with orchestrator.working_directory(root), orchestrator.cancellation_scope(cancel_token):
                response, _ = orchestrator.ask_with_tools(
                    [{"role": "user", "content": request}], tools,
                    system=_FOLLOW_UP_SYSTEM + "\nInspect the merged files when judging completion. Return the decision as JSON.",
                    max_rounds=10,
                )
        else:
            response = orchestrator.ask_single(request, system=_FOLLOW_UP_SYSTEM)
    except Exception as exc:  # noqa: BLE001 - a planning failure ends rounds, never the run
        from .lifecycle import RunCancelled
        if isinstance(exc, RunCancelled):
            raise
        return FollowUp(error=f"could not plan a follow-up round: {exc}",
                        spend=turn_spend(orchestrator))

    return replace(
        parse_follow_up(objective, response or ""),
        spend=turn_spend(orchestrator),
    )


def turn_spend(orchestrator) -> PlanningSpend:
    """What the orchestrator's last turn used, priced.

    Duck-typed off the provider the same way the worker loop reads its own
    lane: a provider that reports nothing is credited nothing, which is the
    only honest default -- inventing tokens would be worse than missing them.
    """
    usage = getattr(orchestrator, "last_usage", None)
    if not isinstance(usage, Usage):
        return PlanningSpend()
    cost, source = priced_cost(
        getattr(orchestrator, "name", ""),
        getattr(getattr(orchestrator, "config", None), "model", ""),
        usage,
        subscription=is_subscription_lane(orchestrator),
    )
    rounds = getattr(orchestrator, "last_rounds", None)
    return PlanningSpend(
        input_tokens=usage.prompt_total,
        output_tokens=usage.output,
        cache_read=usage.cache_read,
        cache_write=usage.cache_write,
        cost=float(cost or 0.0),
        cost_source=source,
        turns=rounds if isinstance(rounds, int) and rounds > 0 else 1,
    )


def parse_follow_up(objective: str, response: str) -> FollowUp:
    """Parse a follow-up response without ``parse_plan``'s single-task fallback.

    That fallback is right for the first plan -- an unreadable response degrades
    a cascade into a verified solve, which still does the work. It is wrong here:
    it would turn "the objective is met" into one more worker re-running the
    whole objective, which is precisely the runaway the round cap exists to
    prevent. So an empty or unreadable answer stops the rounds.
    """
    payload = _payload(response)
    if payload is None:
        return FollowUp(error="the follow-up plan could not be read")

    notes = str(payload.get("notes", "") or "").strip()
    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list):
        return FollowUp(error="the follow-up must contain a tasks list")
    if not raw_tasks:
        return FollowUp(notes=notes, done=payload.get("done") is True)
    # The task dicts are vetted HERE so ``parse_plan``'s fallback is unreachable
    # from this path at all. A list of bare strings, or of dicts with nothing to
    # run, is non-empty enough to pass a shape check and still parses down to
    # that fallback: one worker handed the entire original objective, re-running
    # the whole run from the merged tree and billing it to the tier.
    if not any(_runnable(raw) for raw in raw_tasks):
        return FollowUp(notes=notes, error="the follow-up plan could not be read")

    plan, _tier, error = parse_plan(objective, json.dumps(payload))
    if error:
        return FollowUp(notes=notes, error=f"the follow-up plan is not valid: {error}")
    return FollowUp(
        plan=plan,
        notes=notes,
        supersedes=tuple(
            str(tid).strip()
            for tid in (payload.get("supersedes") or [])
            if isinstance(tid, (str, int)) and str(tid).strip()
        ),
    )


def _runnable(raw) -> bool:
    """True when a raw task entry carries something a worker could run."""
    if not isinstance(raw, dict):
        return False
    prompt = str(raw.get("prompt", "") or "").strip()
    return bool(prompt or str(raw.get("description", "") or "").strip())


def _payload(response: str) -> "Optional[dict]":
    """The response's outermost JSON object, or None."""
    text = response or ""
    start, end = text.find("{"), text.rfind("}")
    if not 0 <= start < end:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def namespaced(plan: Plan, round_index: int) -> Plan:
    """The same plan with round-scoped task ids.

    Task ids are the key everything downstream is filed under -- events, the
    ledger, the skip and failure sets. A follow-up plan that reuses "1" would
    silently overwrite round one's task rather than adding to it, and the run's
    own record would then disagree with what happened.
    """
    prefix = f"r{round_index}."
    return Plan(
        tasks=tuple(
            CascadeTask(
                id=f"{prefix}{task.id}",
                description=task.description,
                prompt=task.prompt,
                depends_on=tuple(f"{prefix}{dep}" for dep in task.depends_on),
                owns=task.owns,
                required=task.required,
            )
            for task in plan.tasks
        ),
        notes=plan.notes,
    )


__all__ = [
    "DEFAULT_MAX_ROUNDS",
    "FollowUp",
    "PlanningSpend",
    "follow_up_system",
    "max_rounds_for",
    "namespaced",
    "parse_follow_up",
    "plan_follow_up",
    "round_digest",
    "turn_spend",
]
