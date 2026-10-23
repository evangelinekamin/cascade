"""What a cascade run emits, and the two ways it is read.

A run has to be legible twice over: as a live dashboard while it is going, and
as a transcript afterwards. Those are not two data structures -- they are two
projections of one ordered event list, the same discipline
:mod:`cascade.transcript` uses for a turn's parts.

The rule the projections encode, from ``docs/cascade-run-visualization.md``: an
in-place region may only ever show *current state*, and anything that is a fact
about the past must be appended. Get it backwards and the user scrolls up
mid-run to find scrollback contradicting the screen, and stops trusting the
display. So ``appended`` is a property of the event type itself rather than a
decision made at each call site -- a last-action cannot be appended by accident,
because the type says it is not history.

Failures carry a structured reason rather than a status enum. "Retrying" without
"why" is the fastest way to lose a user's trust, and a reason assembled by
string formatting at the call site cannot be rendered differently later.
"""

import time
from dataclasses import dataclass, field, replace
from typing import Optional

from .lifecycle import TaskStatus


@dataclass(frozen=True)
class RunEvent:
    """One thing that happened during a run.

    ``appended`` marks events that are facts about the past and therefore
    belong in immutable scrollback. Events without it describe only the present
    and belong exclusively to the live dock.

    ``at`` is stamped when the event is constructed, on the monotonic clock, so
    a consumer can tell working from stuck. A widget reading its own clock can
    only say how long IT has been waiting, which is the wall clock's answer to
    a different question -- it cannot distinguish a run that is emitting
    actions every two seconds from one whose last sign of life was a minute
    ago. It is deliberately not an init field: an event's time is a fact about
    when it happened, not something a call site chooses.
    """

    appended: bool = field(default=True, init=False)
    at: float = field(default_factory=time.monotonic, init=False, compare=False)


@dataclass(frozen=True)
class RunPhase(RunEvent):
    """What the run is doing before -- or between -- tasks.

    Never appended. It exists because scouting and decomposition take tens of
    seconds during which no task exists yet, and a bare ``planning...`` for that
    long reads as a hang: users cancel at forty-five seconds assuming the worst.
    ``detail`` carries the current sub-activity so the phase is visibly moving.
    """

    appended: bool = field(default=False, init=False)
    phase: str = ""
    detail: str = ""


@dataclass(frozen=True)
class TaskDeclared(RunEvent):
    """The orchestrator has planned a task. Dependencies are task ids."""

    task_id: str
    description: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskStarted(RunEvent):
    task_id: str
    model: str = ""


@dataclass(frozen=True)
class TaskAction(RunEvent):
    """The task's most recent meaningful action -- a tool call or a file touched.

    Never appended. Fifteen agents ticking status into the transcript is the
    firehose; the same information in a dock row is a progress indicator. This
    is also why it is the *last* action rather than a stream: nobody has ever
    successfully read six interleaved agent streams.
    """

    appended: bool = field(default=False, init=False)
    task_id: str = ""
    action: str = ""


@dataclass(frozen=True)
class TaskFinished(RunEvent):
    """A task that landed. ``report`` is the worker's own final account."""

    task_id: str
    seconds: float = 0.0
    diffstat: str = ""
    report: str = ""


@dataclass(frozen=True)
class TaskFailed(RunEvent):
    """A structured failure. ``reason`` is required; a bare 'failed' is not one.

    ``reason`` is the harness's verdict; ``report`` is what the worker itself
    said it did, which is often the only explanation of a block.
    """

    task_id: str
    reason: str
    failing_tests: tuple[str, ...] = ()
    report: str = ""


@dataclass(frozen=True)
class TaskEscalated(RunEvent):
    """A retry on a stronger model.

    Appended, and deliberately loud: the bill just changed, which makes this a
    product event rather than an implementation detail.
    """

    task_id: str
    from_model: str
    to_model: str
    retry: int = 1
    max_retries: int = 2


@dataclass(frozen=True)
class TaskSkipped(RunEvent):
    """A task whose dependency failed, so it never ran."""

    task_id: str
    reason: str = "a dependency failed"


@dataclass(frozen=True)
class RunFinished(RunEvent):
    """The permanent artifact: what happened, and the one command to land it."""

    seconds: float = 0.0
    diffstat: str = ""
    verify_passed: int = 0
    verify_total: int = 0
    worktree: str = ""
    # What the worktree's diffs are against. The review row must name it: the
    # run commits guardrail baselines inside the worktree, so a bare `git diff`
    # there shows only the last step's leftovers rather than the contribution.
    baseline_ref: str = ""
    # The command that lands the work -- always ``/apply``, never a git
    # incantation. Empty when the run produced nothing appliable.
    land_command: str = ""
    error: str = ""


# -- the live projection ----------------------------------------------------


@dataclass(frozen=True)
class TaskView:
    """One checklist row's current state."""

    task_id: str
    description: str
    depends_on: tuple[str, ...] = ()
    status: TaskStatus = TaskStatus.PENDING
    model: str = ""
    action: str = ""
    seconds: float = 0.0
    reason: str = ""
    retries: int = 0
    report: str = ""

    @property
    def glyph(self) -> str:
        return {
            TaskStatus.SUCCEEDED: "✓",
            TaskStatus.RUNNING: "▸",
            TaskStatus.FAILED: "!",
            TaskStatus.SKIPPED: "·",
        }.get(self.status, "◌")


@dataclass(frozen=True)
class RunView:
    """Everything the dock needs, folded from the events so far."""

    tasks: tuple[TaskView, ...] = ()
    retries: int = 0
    finished: Optional[RunFinished] = None
    phase: str = ""
    phase_detail: str = ""
    # When the most recent event arrived, on the same monotonic clock the
    # events carry. Zero for an empty run, and excluded from equality: it is a
    # liveness reading rather than a fact about the run, and a monotonic time
    # does not survive being written to a log and read back in a new process.
    last_event_at: float = field(default=0.0, compare=False)

    @property
    def done(self) -> int:
        return sum(
            1 for t in self.tasks
            if t.status in (TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.SKIPPED)
        )

    @property
    def running(self) -> tuple[TaskView, ...]:
        return tuple(t for t in self.tasks if t.status is TaskStatus.RUNNING)

    @property
    def failed(self) -> tuple[TaskView, ...]:
        return tuple(t for t in self.tasks if t.status is TaskStatus.FAILED)


def fold(events: "list[RunEvent] | tuple[RunEvent, ...]") -> RunView:
    """Collapse the event list into the run's current state.

    Declaration order is preserved: the checklist must not reorder itself as
    tasks complete, or the user loses the row they were reading.
    """
    order: list[str] = []
    tasks: dict[str, TaskView] = {}
    retries = 0
    finished: Optional[RunFinished] = None
    phase = ""
    phase_detail = ""

    def edit(task_id: str, **changes) -> None:
        if task_id in tasks:
            tasks[task_id] = replace(tasks[task_id], **changes)

    for event in events:
        if isinstance(event, RunPhase):
            phase, phase_detail = event.phase, event.detail
        elif isinstance(event, TaskDeclared):
            if event.task_id not in tasks:
                order.append(event.task_id)
            tasks[event.task_id] = TaskView(
                task_id=event.task_id,
                description=event.description,
                depends_on=event.depends_on,
            )
        elif isinstance(event, TaskStarted):
            edit(event.task_id, status=TaskStatus.RUNNING, model=event.model)
        elif isinstance(event, TaskAction):
            edit(event.task_id, action=event.action)
        elif isinstance(event, TaskFinished):
            edit(
                event.task_id,
                status=TaskStatus.SUCCEEDED,
                seconds=event.seconds,
                action="",
                report=event.report,
            )
        elif isinstance(event, TaskFailed):
            edit(
                event.task_id,
                status=TaskStatus.FAILED,
                reason=event.reason,
                action="",
                report=event.report,
            )
        elif isinstance(event, TaskSkipped):
            edit(event.task_id, status=TaskStatus.SKIPPED, reason=event.reason)
        elif isinstance(event, TaskEscalated):
            retries += 1
            current = tasks.get(event.task_id)
            edit(
                event.task_id,
                model=event.to_model,
                retries=(current.retries + 1) if current else 1,
                status=TaskStatus.RUNNING,
            )
        elif isinstance(event, RunFinished):
            finished = event

    return RunView(
        tasks=tuple(tasks[task_id] for task_id in order),
        retries=retries,
        finished=finished,
        phase=phase,
        phase_detail=phase_detail,
        last_event_at=events[-1].at if events else 0.0,
    )


# -- one vocabulary for landing work ----------------------------------------


def apply_command(run_id: str = "") -> str:
    """The command that lands finished work, named the one way it is named.

    Landing is ``/apply`` everywhere -- a run is landed by its short id, and a
    just-finished solve by the bare command, which reaches for exactly the
    patch that produced it. Building the string here rather than at each call
    site is what keeps the four result formatters from inventing a fifth name.
    """
    short = (run_id or "").strip()[:8]
    return f"/apply {short}".rstrip()


def landing_lines(
    worktree: str = "", baseline_ref: str = "", land: str = "",
) -> list[str]:
    """The two rows a result offers: see the change, then commit it.

    Carbon's action labels (pp. 68-70) separate the two: Review displays
    changes, Apply saves them. The review row names *baseline_ref* because a
    bare ``git diff`` inside the worktree is taken against the run's own
    guardrail commits and shows only the final step's leftovers. The land row
    is omitted entirely when nothing is appliable -- offering a command that
    would land nothing is worse than offering none.
    """
    lines: list[str] = []
    if worktree:
        lines.append(f"review: git -C {worktree} diff {baseline_ref}".rstrip())
    if land:
        lines.append(f"land: {land}")
    return lines


# -- the transcript projection ----------------------------------------------


def _plural(count: int, singular: str, plural: str = "") -> str:
    """Explicit plural form: naive "+s" produces "retrys"."""
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def duration(seconds: float) -> str:
    """Seconds while that reads naturally, minutes once it does not.

    "41s" is immediately legible; "277s" makes the reader do arithmetic to find
    out a run took four and a half minutes.
    """
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    return f"{total // 60}:{total % 60:02d}"


def transcript_lines(
    events: "list[RunEvent] | tuple[RunEvent, ...]",
) -> list[str]:
    """The immutable history: one entry per fact, in the order it happened.

    Only events marked ``appended`` reach here, so a last-action can never leak
    into scrollback no matter what a caller does.
    """
    view = fold(events)
    described = {t.task_id: t for t in view.tasks}
    numbers = {t.task_id: i for i, t in enumerate(view.tasks, 1)}
    lines: list[str] = []

    for event in events:
        if not event.appended:
            continue
        if isinstance(event, TaskFinished):
            task = described.get(event.task_id)
            label = task.description if task else event.task_id
            stat = f"  {event.diffstat}" if event.diffstat else ""
            lines.append(
                f"✓ {numbers.get(event.task_id, 0)}. {label}  "
                f"({duration(event.seconds)}){stat}"
            )
        elif isinstance(event, TaskFailed):
            task = described.get(event.task_id)
            label = task.description if task else event.task_id
            lines.append(f"! {numbers.get(event.task_id, 0)}. {label} — {event.reason}")
            for name in event.failing_tests[:3]:
                lines.append(f"    └─ {name}")
        elif isinstance(event, TaskEscalated):
            lines.append(
                f"    └─ escalating: {event.from_model} → {event.to_model}, "
                f"retry {event.retry}/{event.max_retries}"
            )
        elif isinstance(event, TaskSkipped):
            task = described.get(event.task_id)
            label = task.description if task else event.task_id
            lines.append(f"· {numbers.get(event.task_id, 0)}. {label} — {event.reason}")
        elif isinstance(event, RunFinished):
            lines.extend(_finish_lines(event, view))
    return lines


def _finish_lines(event: RunFinished, view: RunView) -> list[str]:
    """The summary block: successes collapse, failures stay expanded.

    Collapsing a failed task into '1 failed' hides exactly what the user needs
    next, and the summary has to survive them stepping away for coffee.
    """
    succeeded = sum(1 for t in view.tasks if t.status is TaskStatus.SUCCEEDED)
    skipped = sum(1 for t in view.tasks if t.status is TaskStatus.SKIPPED)
    head = (
        f"── cascade done ── {duration(event.seconds)} · "
        f"{_plural(len(view.tasks), 'task')}"
    )
    # A retry count of zero is not news; mentioning it invites the reader to
    # wonder what went wrong when nothing did.
    if view.retries:
        head += f" · {_plural(view.retries, 'retry', 'retries')}"
    counts = f"✓ {succeeded}"
    if view.failed:
        counts += f"   ✗ {len(view.failed)} failed"
    if skipped:
        counts += f"   · {skipped} skipped"
    lines = [head, counts]
    if event.diffstat:
        lines.append(f"changed: {event.diffstat}")
    if event.verify_total:
        lines.append(f"verify: {event.verify_passed}/{event.verify_total} pass")
    for task in view.failed:
        lines.append(f"  ! {task.description} — {task.reason or 'no reason recorded'}")
    lines.extend(landing_lines(
        event.worktree, event.baseline_ref, event.land_command,
    ))
    if event.error:
        lines.append(f"error: {event.error}")
    return lines
