"""The conversation that precedes a cascade run.

Toggling `/cascade` does not start a run. It starts a conversation with the
orchestrator, which has the repository's read-only tools and one more:
``launch_cascade``. You discuss what you want, it reads the code and grounds
itself as it goes, and when the plan is settled it calls that tool and the swarm
goes.

The model deciding when to launch, rather than the user hunting for a confirm
key, is the point. The orchestrator is the thing holding whatever ambiguities
remain, so it knows when they are gone -- and routing the plan through a tool
call means it arrives on a channel that already validates it. A cycle, a
dangling dependency or two tasks claiming one file are caught here, in
conversation, where the orchestrator can correct itself, instead of halfway into
a run that has already spent money.

The plan schema is deliberately the one ``parse_plan`` already accepts, so there
is a single definition of what a plan is rather than one for the JSON path and
another for the tool path.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..prompts.contract import BRIEF_GUIDE
from ..tools.schema import ToolDef
from .dag import Plan
from .plan_store import save_plan
from .planner import parse_plan

LAUNCH_TOOL = "launch_cascade"

_PLANNING_SYSTEM = """\
You are planning a change to this repository with the user, and you will be the \
one to decompose it. Other models -- cheaper and less capable than you -- will \
execute what you decide, in parallel, in isolated git worktrees, without you.

Talk with the user first. Use the read-only tools to ground what you say in the \
actual code rather than assuming: where things live, what already exists, what \
conventions a change has to follow. When the request refers to a previous run -- \
resuming it, continuing it, building on it -- call `read_run_log` to see what \
that run actually landed and what it dropped and why, rather than trusting \
anyone's summary, including your own. That record is the run's own; the working \
tree may have moved since, so confirm against HEAD where it matters. Say what \
you find. Disagree if the request will not work as stated, and give the user \
your own opinion on the approach when you have one.

How a run actually works, because the plan has to fit it:

Each task gets its own worktree of this repository. A worker can read anything \
in the project, including files git ignores -- captured data, fixtures, \
credentials -- but it can only write inside its own worktree. It can run shell \
commands there, with network access: curl, package installs, running scripts. \
Inline interpreter one-liners (`node -e`, `python -c`) are gated and may be \
refused, so tell workers to put code in a file and run that instead.

A task is judged by the project's own test command passing in its worktree, and \
its work is then merged into a shared tree. So a task that adds something the \
test command does not reach -- a new package the build does not know about, a \
script nothing runs -- passes without having been tested at all. When a task \
creates something new, make that same task register it with the build and give \
it tests that actually run.

`owns` is load-bearing rather than documentation. List every path a task will \
write. Two tasks that could run at the same time must not claim the same file, \
and a merge conflict rejects the entire candidate for recovery. Source changes \
are never silently dropped to make a task appear successful.

Dependencies decide what a failure costs, because every task downstream of a \
failed one is skipped. A task that everything depends on will take the entire \
run with it. Use a single task for cohesive work; split only when tasks can be checked \
independently and parallel work materially helps. When something must be shared, \
make dependencies explicit.

On a hard design call -- an architecture you are unsure of, a decomposition with \
a real tradeoff, a plan worth pressure-testing -- you can `consult` other model \
families for an independent second opinion. They see only the question you write, \
not this conversation, so make it self-contained. Use it where a diverse opinion \
would catch what you might miss, not for facts you can read out of the repository; \
weigh what comes back, it is advice, not instruction.

Call `launch_cascade` when, and only when, the plan is settled and you would be \
comfortable walking away while it runs. Everything the workers know comes from \
the prompts you write, so write them to stand alone -- each worker sees its own \
prompt, the repository, and the work of the tasks it depends on. Nothing else.

Write each task's `prompt` as a brief. """ + BRIEF_GUIDE + """

Every worker ends with a report: its status (done, partial or blocked), what it \
changed, what it checked, what it did not do, and what it assumed. After each \
round you see those reports beside the test results. A report is the worker's \
account of what it meant to do; the merged files and the test result are the \
evidence of what happened.

Do not call it to show the user a draft. Describe a draft in prose; the tool \
call is the launch.

Never choose models. Which model runs a task, and when a failure escalates to a \
stronger one, is decided by test results rather than by you.
"""

_LAUNCH_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "description": "The task graph to execute.",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "description": {
                        "type": "string",
                        "description": "Short imperative phrase, shown in a checklist.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The complete self-contained instruction for the worker.",
                    },
                    "depends_on": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ids of tasks whose work this one needs to exist first.",
                    },
                    "owns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Files this task may change. Two tasks that could run "
                            "at the same time must not claim the same file."
                        ),
                    },
                },
                "required": ["id", "description", "prompt"],
            },
        },
        "budget": {
            "type": "string",
            "enum": ["quick", "standard", "thorough"],
            "description": "How large a job this is. Not a model choice.",
        },
        "notes": {
            "type": "string",
            "description": "One sentence on the approach.",
        },
    },
    "required": ["tasks"],
}


@dataclass
class LaunchRequest:
    """What the orchestrator asked to run, once it has been validated."""

    plan: Optional[Plan] = None
    tier: str = "standard"
    notes: str = ""
    error: str = ""

    @property
    def ready(self) -> bool:
        return self.plan is not None and not self.error


@dataclass
class PlanSession:
    """Holds the launch request a conversation produces.

    Mutable and shared with the tool handler, because the tool loop runs inside
    the provider and this is how its decision gets back out.
    """

    request: LaunchRequest = field(default_factory=LaunchRequest)
    prompt: str = ""
    saved_path: str = ""

    @property
    def launched(self) -> bool:
        return self.request.ready

    def build_tool(self) -> ToolDef:
        """The launch tool, validating the plan before it accepts it."""

        def launch(tasks=None, budget: str = "standard", notes: str = "") -> str:
            if self.launched:
                # The first launch is the commitment: the run starts from it
                # the moment this turn ends. A later call must neither swap
                # the plan out from under it nor save a second file.
                return "Already launched; the first plan is the one that runs."
            payload = {"tasks": tasks or [], "budget": budget, "notes": notes}
            plan, tier, error = parse_plan("", _as_json(payload))
            if error:
                # Handed back as a tool result, so the orchestrator can fix its
                # own plan in the conversation rather than discovering the
                # problem partway through a run.
                self.request = LaunchRequest(error=error)
                return (
                    f"Not launched -- the plan is not valid: {error}. "
                    "Fix it and call launch_cascade again."
                )
            if not tasks:
                self.request = LaunchRequest(error="no tasks")
                return "Not launched -- the plan contained no tasks."
            # Saved before the run starts, so a run that dies on a harness bug
            # can be replayed without paying the orchestrator to think it
            # through a second time.
            self.saved_path = save_plan(payload, self.prompt)
            self.request = LaunchRequest(plan=plan, tier=tier, notes=notes)
            # A status, never an instruction. This result used to end with
            # "Stop now; the run takes over from here", which the model
            # paraphrased into its reply -- and the reply rendered in the
            # transcript as if it were addressed to the user. The plan is not
            # echoed either: the orchestrator wrote it, and the run shows it
            # to the user once, when it starts.
            return f"Launched: {len(plan)} tasks queued."

        return ToolDef(
            name=LAUNCH_TOOL,
            description=(
                "Execute the agreed plan as a parallel run. Call this only when "
                "the plan is settled and you would be happy to walk away while "
                "it runs -- it starts real work that costs real money. To show "
                "the user a draft, describe it in prose instead."
            ),
            parameters=_LAUNCH_SCHEMA,
            handler=launch,
        )


def _as_json(payload: dict) -> str:
    import json

    return json.dumps(payload)


def session_from_file(path: str) -> PlanSession:
    """A session that is already launched, from a plan saved earlier.

    The same validation runs again -- a file can be hand-edited, and a plan is
    only worth replaying if it is still coherent -- but no orchestrator is
    involved. A replayed session carries an error rather than raising, so the
    caller can say what was wrong with the file instead of dying on it.
    """
    import json

    session = PlanSession()
    try:
        raw = Path(path).expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        session.request = LaunchRequest(error=f"could not read {path}: {exc}")
        return session

    try:
        payload = json.loads(raw)
    except ValueError as exc:
        session.request = LaunchRequest(error=f"{path} is not valid JSON: {exc}")
        return session
    if not isinstance(payload, dict) or not payload.get("tasks"):
        session.request = LaunchRequest(error=f"{path} contains no tasks")
        return session

    plan, tier, error = parse_plan("", raw)
    if error:
        session.request = LaunchRequest(error=error)
        return session

    session.prompt = str(payload.get("prompt", "") or "")
    session.saved_path = str(Path(path).expanduser())
    session.request = LaunchRequest(
        plan=plan, tier=tier, notes=str(payload.get("notes", "") or ""),
    )
    return session


def planning_system(extra: str = "") -> str:
    """The planning system prompt, plus any project instructions."""
    return f"{_PLANNING_SYSTEM}\n\n{extra}".strip() if extra else _PLANNING_SYSTEM


def planning_tools(
    workspace_tools: dict,
    session: PlanSession,
    consult_tool: "ToolDef | None" = None,
    read_run_log_tool: "ToolDef | None" = None,
) -> dict:
    """Read-only repository tools, the launch tool, and optionally consult.

    Deliberately read-only: the planning conversation reads to ground itself and
    never edits. Everything that changes a file happens inside a worker's own
    worktree, where a failed attempt is discarded rather than left in the user's
    checkout. ``consult`` is read-only in the same spirit -- it asks other models
    a question, it does not touch the repository. ``read_run_log`` reads a prior
    run's durable record and belongs to the orchestrator alone -- a worker is
    told what to do by its prompt and never reasons across past runs.
    """
    tools = {**workspace_tools, LAUNCH_TOOL: session.build_tool()}
    if consult_tool is not None:
        tools[consult_tool.name] = consult_tool
    if read_run_log_tool is not None:
        tools[read_run_log_tool.name] = read_run_log_tool
    return tools
