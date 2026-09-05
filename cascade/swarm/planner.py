"""Turning one request into a task graph.

The orchestrator's job is to decompose and order, and nothing else. In
particular it does not choose models: ``run_verified_task`` already escalates
when tests fail, and evidence from an actual failing suite beats a planner's
guess about difficulty made before any code was written. What the planner does
know is how big the job is, so it picks a budget tier instead.

Parsing is deliberately forgiving in shape and strict in structure. A model that
wraps its JSON in prose or invents an extra key should not take the run down --
but a plan with a dependency cycle or a dangling dependency is wrong in a way we
can describe exactly, and saying so beats executing something incoherent.
"""

import json
import re
from typing import Optional

from .budget import DEFAULT_TIER, TIERS
from .dag import CascadeTask, CycleError, Plan

_ORCHESTRATOR_SYSTEM = """\
You decompose a software request into a graph of independent tasks for other \
models to execute in parallel git worktrees.

Return ONLY a JSON object:

{
  "tasks": [
    {
      "id": "1",
      "description": "short imperative phrase, shown in a checklist",
      "prompt": "the complete self-contained instruction for the worker",
      "depends_on": ["id", ...],
      "owns": ["path/to/file.py", ...]
    }
  ],
  "budget": "quick" | "standard" | "thorough",
  "notes": "one sentence on the approach, or empty"
}

Rules:
- Each worker sees only its own prompt, the repository, and the work of the \
tasks it depends on. Write prompts that stand alone.
- `depends_on` is for real ordering constraints: B needs A's code to exist. Do \
not serialise work that could run at once.
- `owns` lists the files a task may change. Two tasks that could run at the \
same time must not claim the same file.
- Prefer few, substantial tasks. Splitting one coherent change across workers \
produces merge conflicts, not parallelism.
- If the request is not separable, return a single task covering all of it.
- Never choose models. Escalation is decided by test results, not by you.
"""


def orchestrator_system() -> str:
    return _ORCHESTRATOR_SYSTEM


def _json_blob(response: str) -> str:
    """The outermost {...} span, found linearly.

    A `\\{[\\s\\S]*\\}` search backtracks from every `{` when no closing brace
    follows, which is quadratic: a response of ~100k unmatched braces stalls the
    worker thread for seconds. find/rfind is equivalent here and linear.
    """
    start = response.find("{")
    end = response.rfind("}")
    return response[start:end + 1] if 0 <= start < end else ""


def _as_id(raw: object, index: int) -> str:
    text = str(raw if raw is not None else "").strip()
    return text if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", text) else str(index)


def _string_tuple(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(item).strip() for item in raw if str(item).strip())


def parse_plan(objective: str, response: str) -> "tuple[Plan, str, str]":
    """Parse an orchestrator response into ``(plan, budget_tier, error)``.

    A single task covering the whole objective is the fallback whenever the
    response cannot be read at all -- that degrades a cascade run into a
    verified solve, which is a worse outcome but not a broken one. A plan that
    parses but is structurally invalid returns the error instead, because
    running it would produce nonsense.
    """
    fallback = Plan(
        tasks=(CascadeTask(id="1", description=objective, prompt=objective),)
    )
    blob = _json_blob(response or "")
    if not blob:
        return fallback, DEFAULT_TIER, ""
    try:
        data = json.loads(blob)
    except (json.JSONDecodeError, RecursionError, ValueError):
        # RecursionError is not a ValueError, so deeply nested JSON -- which a
        # degenerate model will happily emit -- used to escape the fallback this
        # function exists to provide and fail the whole run.
        return fallback, DEFAULT_TIER, ""
    if not isinstance(data, dict):
        return fallback, DEFAULT_TIER, ""

    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list):
        return fallback, DEFAULT_TIER, ""

    tasks: list[CascadeTask] = []
    seen: set[str] = set()
    # Every task the orchestrator wrote is parsed. Whether that many may run is
    # the budget's call, and it is made in one place -- the run refuses a plan
    # over the tier's ceiling and says so. Trimming the tail here instead used
    # to drop tasks silently: the plan the orchestrator described and the plan
    # that ran differed, with nothing anywhere saying which tasks went missing.
    for index, raw in enumerate(raw_tasks, start=1):
        if not isinstance(raw, dict):
            continue
        description = str(raw.get("description", "")).strip()
        prompt = str(raw.get("prompt", "")).strip() or description
        if not prompt:
            continue
        task_id = _as_id(raw.get("id"), index)
        if task_id in seen:
            task_id = f"{task_id}.{index}"
        seen.add(task_id)
        depends_on = tuple(d for d in _string_tuple(raw.get("depends_on")) if d != task_id)
        tasks.append(
            CascadeTask(
                id=task_id,
                description=description or prompt,
                prompt=prompt,
                depends_on=depends_on,
                owns=_string_tuple(raw.get("owns")),
                required=raw.get("required", True) is not False,
            )
        )

    if not tasks:
        return fallback, DEFAULT_TIER, ""

    # Drop dependencies on tasks that were themselves dropped (unparseable, or
    # past the cap). A dangling id is the orchestrator's slip, not a reason to
    # refuse work we can still order correctly.
    known = {task.id for task in tasks}
    tasks = [
        CascadeTask(
            id=t.id,
            description=t.description,
            prompt=t.prompt,
            depends_on=tuple(d for d in t.depends_on if d in known),
            owns=t.owns,
            required=t.required,
        )
        for t in tasks
    ]

    tier = str(data.get("budget", "")).strip().lower()
    tier = tier if tier in TIERS else DEFAULT_TIER
    notes = str(data.get("notes", "")).strip()

    try:
        plan = Plan(tasks=tuple(tasks), notes=notes)
        plan.waves()  # surfaces a cycle now rather than deadlocking later
    except (CycleError, ValueError) as exc:
        return fallback, tier, str(exc)

    conflicts = plan.ownership_conflicts()
    if conflicts:
        return fallback, tier, "; ".join(conflicts)

    return plan, tier, ""


def plan_cascade(
    orchestrator,
    objective: str,
    *,
    context: str = "",
    on_progress=None,
) -> "tuple[Plan, str, str]":
    """Ask the orchestrator to decompose *objective*. Returns (plan, tier, error).

    ``context`` is the same bounded conversation digest the workers get, so a
    referential request ("fix the errors it just found") can be resolved before
    it is split rather than by each worker afterwards.
    """
    if orchestrator is None:
        return (
            Plan(tasks=(CascadeTask(id="1", description=objective, prompt=objective),)),
            DEFAULT_TIER,
            "",
        )
    if on_progress:
        on_progress("planning", "decomposing the request")

    request = objective if not context else f"{context}\n\nRequest:\n{objective}"
    try:
        response = orchestrator.ask_single(request, system=_ORCHESTRATOR_SYSTEM)
    except Exception as exc:  # noqa: BLE001 - a planning failure degrades, never crashes
        return (
            Plan(tasks=(CascadeTask(id="1", description=objective, prompt=objective),)),
            DEFAULT_TIER,
            f"planning failed: {exc}",
        )
    return parse_plan(objective, response or "")


def describe_plan(plan: Plan, tier: str, notes: str = "") -> str:
    """The plan as the user sees it before anything runs."""
    waves = plan.waves()
    lines = [f"plan: {len(plan)} tasks in {len(waves)} wave(s) · {tier} budget"]
    if notes:
        lines.append(notes)
    number: dict[str, int] = {t.id: i for i, t in enumerate(plan.tasks, 1)}
    for index, wave in enumerate(waves, 1):
        lines.append(f"  wave {index}:")
        for task in wave:
            deps = (
                "  needs " + ", ".join(str(number.get(d, d)) for d in task.depends_on)
                if task.depends_on else ""
            )
            lines.append(f"    {number[task.id]}. {task.description}{deps}")
    return "\n".join(lines)


def budget_tier_of(plan: Plan, requested: Optional[str] = None) -> str:
    """The tier to run at: what was asked for, or one sized to the plan."""
    if requested and requested in TIERS:
        return requested
    if len(plan) <= 3:
        return "quick"
    return DEFAULT_TIER if len(plan) <= 6 else "thorough"


def _normalized_words(text: str) -> frozenset:
    """The word set of *text*, lowercased and stripped of punctuation.

    Similarity is measured on words rather than characters so that a planner
    which merely re-wrapped or re-punctuated the user's message is still caught.
    """
    return frozenset(re.findall(r"[a-z0-9]+", (text or "").lower()))


# Above this Jaccard overlap a "subtask" is the request wearing a task's clothes.
# Chosen high on purpose: a real subtask inherits the objective's vocabulary, so
# only a near-copy should trip the guard.
_RESTATEMENT_SIMILARITY = 0.8


def degenerate_plan_reason(
    objective: str,
    prompts,
    *,
    require_split: bool = False,
) -> str:
    """Why *prompts* are not a decomposition of *objective*, or "" if they are.

    A plan is the thing that justifies spending a worktree per task. Two shapes
    are not plans: one task standing in for the whole request (nothing was
    decided that the ordinary lane could not decide in-tree), and a task whose
    prompt merely restates what the user typed -- which is how a conversational
    ask ("figure out what we need to do next... lmk") ends up being executed
    verbatim by a worker that cannot possibly satisfy it.
    """
    prompts = [str(p or "").strip() for p in prompts]
    prompts = [p for p in prompts if p]
    if not prompts:
        return "the planner produced no tasks"
    objective_words = _normalized_words(objective)
    if objective_words:
        for prompt in prompts:
            words = _normalized_words(prompt)
            union = objective_words | words
            overlap = len(objective_words & words) / len(union) if union else 0.0
            if overlap >= _RESTATEMENT_SIMILARITY:
                return "a task prompt only restates the request"
    if require_split and len(prompts) == 1:
        return "the planner produced a single task covering the whole request"
    return ""
