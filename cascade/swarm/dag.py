"""The task graph a cascade run executes, and the waves it runs in.

``fanout`` already runs independent subtasks in parallel worktrees with file
ownership validation, but every subtask starts from the same base: subtask B can
never see what subtask A did. That is fine when the pieces really are disjoint
and useless the moment one depends on another -- "add the model, then wire it
into the CLI" is two tasks with an order, not two independent ones.

So a cascade plan is a DAG. Tasks with no unmet dependency run together as a
wave; when the wave finishes, its work is folded into the base the next wave
starts from. Within a wave the fanout guarantee still holds, because a wave is
by construction a set of tasks with no dependency on each other.

Cycles are rejected at plan time rather than deadlocking at run time -- an
orchestrator that emits one has made a mistake we can describe precisely, and
"task 3 and task 5 depend on each other" is a far better message than a run
that simply never starts.
"""

from dataclasses import dataclass, field


class CycleError(ValueError):
    """The plan contains a dependency cycle and cannot be ordered."""


@dataclass(frozen=True)
class CascadeTask:
    """One unit of work in a run.

    ``owns`` carries fanout's file-ownership contract forward: two tasks in the
    same wave must not claim the same path, since they run against separate
    worktrees and would silently clobber one another at integration.
    """

    id: str
    description: str
    prompt: str = ""
    depends_on: tuple[str, ...] = ()
    owns: tuple[str, ...] = ()
    required: bool = True

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("a task needs an id")
        if self.id in self.depends_on:
            raise CycleError(f"task {self.id} depends on itself")


@dataclass(frozen=True)
class Plan:
    """An ordered, validated set of tasks."""

    tasks: tuple[CascadeTask, ...] = ()
    notes: str = ""
    _by_id: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", {t.id: t for t in self.tasks})
        if len(self._by_id) != len(self.tasks):
            raise ValueError("duplicate task ids in plan")
        known = set(self._by_id)
        for task in self.tasks:
            missing = [dep for dep in task.depends_on if dep not in known]
            if missing:
                raise ValueError(
                    f"task {task.id} depends on unknown task(s): {', '.join(missing)}"
                )

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self):
        return iter(self.tasks)

    def get(self, task_id: str) -> "CascadeTask | None":
        return self._by_id.get(task_id)

    def waves(self) -> tuple[tuple[CascadeTask, ...], ...]:
        """Group tasks into dependency layers, preserving declared order.

        Every task in a wave is independent of every other task in it, so a wave
        is exactly the set that may run concurrently. Order within a wave follows
        the plan so the checklist never reorders itself under the user.
        """
        remaining = list(self.tasks)
        satisfied: set[str] = set()
        layers: list[tuple[CascadeTask, ...]] = []

        while remaining:
            ready = tuple(
                task for task in remaining
                if all(dep in satisfied for dep in task.depends_on)
            )
            if not ready:
                stuck = ", ".join(sorted(task.id for task in remaining))
                raise CycleError(f"dependency cycle among tasks: {stuck}")
            layers.append(ready)
            satisfied.update(task.id for task in ready)
            ready_ids = {task.id for task in ready}
            remaining = [task for task in remaining if task.id not in ready_ids]

        return tuple(layers)

    def dependents_of(self, task_id: str) -> tuple[str, ...]:
        """Every task that cannot run because *task_id* did not succeed.

        Transitive: if 5 needs 3 and 3 needs 1, a failure of 1 strands both.
        Returned in plan order so the skipped rows read top to bottom.
        """
        stranded: set[str] = set()
        frontier = {task_id}
        while frontier:
            nxt: set[str] = set()
            for task in self.tasks:
                if task.id in stranded or task.id == task_id:
                    continue
                if any(dep in frontier for dep in task.depends_on):
                    stranded.add(task.id)
                    nxt.add(task.id)
            frontier = nxt
        return tuple(t.id for t in self.tasks if t.id in stranded)

    def ownership_conflicts(self) -> tuple[str, ...]:
        """Paths claimed by two tasks that could run in the same wave.

        Only within a wave: tasks in different waves run against different
        bases, so sharing a file across a dependency edge is ordinary editing,
        not a conflict.
        """
        conflicts: list[str] = []
        for wave in self.waves():
            claimed: dict[str, str] = {}
            for task in wave:
                for path in task.owns:
                    owner = claimed.get(path)
                    if owner is not None:
                        conflicts.append(f"{path} claimed by both {owner} and {task.id}")
                    else:
                        claimed[path] = task.id
        return tuple(conflicts)
