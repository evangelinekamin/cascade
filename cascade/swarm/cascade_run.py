"""Executing a cascade plan: waves of verified workers over a shared base.

The shape is fanout's -- workers in isolated worktrees, a test-gated retry loop
per worker, verified diffs merged into an integration tree -- with the one thing
fanout structurally cannot do. Fanout starts every subtask from the same base,
so subtask B never sees subtask A's work. That is correct for genuinely disjoint
pieces and useless the moment one task depends on another.

A cascade run therefore executes in waves. Tasks with no unmet dependency run
concurrently; when the wave lands, its verified work becomes the base the next
wave starts from. Within a wave fanout's ownership guarantee still applies,
because a wave is by construction a set of mutually independent tasks.

Failure is contained rather than fatal: a failed task strands only what depended
on it, those are reported as skipped, and everything independent keeps going. A
run that abandons nine good tasks because the tenth failed has thrown away the
thing the user was paying for.
"""

import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

from ..context.cost_source import ESTIMATED
from ..tools.command_output import CommandOutputStore
from .budget import Budget, Spend, budget_for
from .continuation import (
    PlanningSpend, FollowUp,
    max_rounds_for,
    namespaced,
    plan_follow_up,
    round_digest,
)
from .dag import CascadeTask, Plan
from .events import (
    RunEvent,
    RunFinished,
    RunPhase,
    TaskAction,
    TaskDeclared,
    TaskEscalated,
    TaskFailed,
    TaskFinished,
    TaskSkipped,
    TaskStarted,
    apply_command,
    fold,
)
from .lifecycle import CancellationToken, RunCancelled, TaskStatus
from .outcome import RunOutcome
from .run_log import RunLog, git_head, event_record, event_from_record
from .run_checkpoint import RunCheckpoint, plan_data, plan_from, task_from, fingerprint
from .solve import (
    _annotate_verification,
    _run_tests_in,
    _test_command,
    classify_verification,
    run_verified_task,
)
from .worktree import WorktreeManager

EventSink = Callable[[RunEvent], None]


@dataclass(frozen=True)
class TaskOutcome:
    """What one task produced."""

    task: CascadeTask
    passed: bool
    integrated: bool = False
    models_used: tuple[str, ...] = ()
    changed_files: tuple[str, ...] = ()
    worktree_path: str = ""
    seconds: float = 0.0
    error: str = ""
    report: str = ""


@dataclass
class CascadeResult:
    """Outcome of a whole run."""

    objective: str
    plan: Plan
    outcomes: tuple[TaskOutcome, ...] = ()
    passed: bool = False
    outcome: RunOutcome = RunOutcome.FAILED
    worktree_path: str = ""
    diff_stat: str = ""
    changed_files: tuple[str, ...] = ()
    events: tuple[RunEvent, ...] = ()
    spend: Optional[Spend] = None
    error: str = ""
    run_log_path: str = ""
    # How many planning-and-waves rounds the run actually took, and -- when it
    # stopped short of the objective -- the bound that stopped it. A run that
    # ran out of rounds and one whose orchestrator said the objective was met
    # are different outcomes, and the summary has to tell them apart.
    rounds: int = 1
    stop_reason: str = ""
    # The orchestrator's own planning turns across the rounds. Its own field
    # because `spend` is the workers' running total and the caller rolls the two
    # up under different participants -- a follow-up round is not worker work.
    planning_spend: PlanningSpend = PlanningSpend()
    objective_complete: Optional[bool] = None
    verification_passed: bool = False
    _clock: Callable[[], float] = field(default=None, repr=False, compare=False)


# A worker's final reply is its report: what it changed, what it ran, what it
# left undone. Capped so one runaway reply cannot crowd the planner's digest.
_REPORT_CAP = 2000


def _worker_report(result) -> str:
    """The final attempt's reply, stripped and capped, or "" when there is none."""
    attempts = getattr(result, "attempts", None) or ()
    if not attempts:
        return ""
    text = (attempts[-1].agent_response or "").strip()
    if len(text) <= _REPORT_CAP:
        return text
    return (
        f"{text[:_REPORT_CAP]}\n"
        f"[report truncated: first {_REPORT_CAP} of {len(text)} chars]"
    )


def _noop(_event: RunEvent) -> None:
    return None


def _clone(provider):
    """A private provider clone: run_verified_task swaps config.model in place.

    The clone must carry the hook and permission gates it was wired with. A
    fresh provider starts with ``permission_engine = None``, and the tool
    executor skips the permission check entirely when there is no engine -- so
    cloning without re-attaching handed every unattended worker an ungated
    shell, in a repository that may hold real credentials. Every other clone
    site in the codebase re-attaches these; this one did not.
    """
    if provider is None:
        return None
    try:
        from dataclasses import replace

        # From the configured baseline, not the live config: live carries
        # meta-derived window/cliff for whatever model chat happens to run.
        baseline = getattr(provider, "configured_baseline", None) or provider.config
        clone = type(provider)(replace(baseline))
        clone.hook_runner = getattr(provider, "hook_runner", None)
        clone.permission_engine = getattr(provider, "permission_engine", None)
        return clone
    except Exception:
        return provider


def run_cascade(
    app,
    objective: str,
    *,
    worker_provider,
    worker_model: str,
    orchestrator_plan: Plan,
    budget_tier: str = "standard",
    escalation_provider=None,
    escalation_model: str = "",
    on_event: EventSink = _noop,
    cancel_token: Optional[CancellationToken] = None,
    run_context=None,
    context: str = "",
    # The planning model, kept for the turn AFTER the waves: given the original
    # objective and what the round actually did, it either says the objective is
    # met or writes the next round. Optional -- without it a run is exactly the
    # single-round run it always was.
    orchestrator=None,
    max_rounds: Optional[int] = None,
    # The run log's forensic extras. plan_path and the recon findings are known
    # to the caller (main.py) before the run starts and are threaded in so the
    # whole log has a single writer and run_started stays the first record.
    plan_path: str = "",
    recon_findings: str = "",
    recon_rounds: int = 0,
    recon_error: str = "",
    # 900, not 300. A worker's worktree starts with no dependencies installed,
    # so the project's test command pays a cold install before it runs a single
    # test -- and up to `max_parallel` of them do it at once. At 300s that times
    # out, the timeout text is fed back to the model as a test failure it cannot
    # fix, and the task escalates to the expensive model to fail again.
    timeout: int = 900,
    # The repository the run is for. base_sha is captured here and later compared
    # against this same tree by the automatic landing; reading HEAD from the
    # process cwd instead only agrees with that by coincidence, and a cwd that
    # ever moves would silently turn every land into a decline.
    root: str = ".",
    clock: Optional[Callable[[], float]] = None,
    checkpoint: Optional[RunCheckpoint] = None,
) -> CascadeResult:
    """Execute *orchestrator_plan* wave by wave and return the merged result."""
    import time as _time

    now = clock or _time.monotonic
    recovered = checkpoint.metadata if checkpoint is not None else None
    if recovered is not None:
        if objective != recovered["objective"] or orchestrator_plan != plan_from(recovered["initial_plan"]):
            raise ValueError("Run objective or original plan does not match the checkpoint")
        if recovered["needs_orchestrator"] and orchestrator is None:
            raise ValueError("Recovery requires the configured supervisor")
        root, context, timeout = recovered["root"], recovered["context"], recovered["timeout"]
        max_rounds = recovered["allowed_rounds"]
    events: list[RunEvent] = [event_from_record(e) for e in recovered["events"]] if recovered else []
    budget = Budget(**recovered["budget"]) if recovered else budget_for(budget_tier)
    spend = Spend(budget=budget, **recovered["spend"]) if recovered else Spend(budget=budget)

    # The append-only log is a second sink beside `events`. It is keyed by the
    # run id so its records tie back to the ledger, and never raises.
    run_log = RunLog(recovered["run_id"] if recovered else (getattr(run_context, "id", "") if run_context is not None else ""))
    # Paired under one lock so the log's order is exactly the event list's order.
    # emit() runs from pool threads, and without this the two lists could observe
    # a different interleaving -- which would make the log's reconstructed
    # transcript disagree with the live one for concurrently-emitted events.
    emit_lock = threading.Lock()

    def emit(event: RunEvent) -> None:
        with emit_lock:
            events.append(event)
            run_log.append_event(event)
        try:
            on_event(event)
        except Exception:
            pass  # a display fault must never take the run down

    def baseline_of(worktree: str) -> str:
        """The ref *worktree*'s diffs are against, or "" when it has none.

        Read from the manager rather than assumed, and never raising: the
        summary is written on the failure paths too, including the one where
        the manager was never built.
        """
        if not worktree:
            return ""
        try:
            return manager.baseline_ref(worktree)
        except Exception:
            return ""

    objective_complete = None
    verification_passed = False

    def finish(
        *, passed: bool, outcome: RunOutcome, worktree: str = "",
        diff_stat: str = "", changed: tuple[str, ...] = (), error: str = "",
        started: float = 0.0, verify: "tuple[int, int]" = (0, 0),
        outcomes: tuple[TaskOutcome, ...] = (),
        integration_patch: str = "",
        rounds: int = 1,
        stop_reason: str = "",
    ) -> CascadeResult:
        emit(RunFinished(
            seconds=max(0.0, now() - started),
            diffstat=diff_stat,
            verify_passed=verify[0],
            verify_total=verify[1],
            worktree=worktree,
            # The integration worktree's own baseline, not HEAD: the run
            # commits inside it, so a diff against HEAD there shows only the
            # last thing that happened rather than the run's contribution.
            baseline_ref=baseline_of(worktree),
            # Only a run that merged something can be landed, and it is landed
            # by its id -- the log outlives the session that made it.
            land_command=apply_command(run_log.run_id) if integration_patch else "",
            error=error,
        ))
        # The merged diff, saved to a sidecar so /apply can land the run after
        # the integration worktree is cleaned up. The record references it plus
        # the base_sha the run started on, which is what staleness is judged by.
        patch_path = run_log.write_run_patch(integration_patch) if integration_patch else ""
        # A closing summary record carrying the spend totals the events do not.
        run_log.append(
            kind="run_finished",
            body=error,
            data={
                "passed": passed,
                "outcome": getattr(outcome, "value", str(outcome)),
                "seconds": max(0.0, now() - started),
                "diff_stat": diff_stat,
                "worktree": worktree,
                "base_sha": base_sha,
                "integration_patch": patch_path,
                "verify_passed": verify[0],
                "verify_total": verify[1],
                "input_tokens": spend.input_tokens if spend else 0,
                "output_tokens": spend.output_tokens if spend else 0,
                "cache_read": spend.cache_read if spend else 0,
                "cache_write": spend.cache_write if spend else 0,
                "cost": spend.cost if spend else 0.0,
                "cost_estimated": spend.estimated_cost if spend else 0.0,
                "turns": spend.turns if spend else 0,
                "rounds": rounds,
                "stop_reason": stop_reason,
                "objective_complete": objective_complete,
                "verification_passed": verification_passed,
            },
        )
        return CascadeResult(
            # Every task the run executed, not just the ones it opened with: a
            # multi-round run that reported only its first plan disagreed with
            # its own transcript about how many tasks there were.
            objective=objective,
            objective_complete=objective_complete,
            verification_passed=verification_passed,
            plan=Plan(tasks=tuple(executed_tasks), notes=orchestrator_plan.notes),
            outcomes=outcomes,
            passed=passed, outcome=outcome, worktree_path=worktree,
            diff_stat=diff_stat, changed_files=changed, events=tuple(events),
            spend=spend, error=error, run_log_path=run_log.path,
            rounds=rounds, stop_reason=stop_reason, planning_spend=planning_spend,
        )

    def close_out(reason: str) -> None:
        """Give every task without a terminal event one, so the counts close.

        A run that ends early leaves tasks mid-flight. Folded, they stay RUNNING
        forever, and the summary counts only succeeded/failed/skipped -- so a
        cancelled five-task run reports "5 tasks, 1 done" with three rows silently
        unaccounted for in a transcript that is supposed to be the audit trail.
        """
        settled = {
            e.task_id for e in events
            if isinstance(e, (TaskFinished, TaskFailed, TaskSkipped))
        }
        for declared in events:
            if not isinstance(declared, TaskDeclared):
                continue
            if declared.task_id in settled:
                continue
            settled.add(declared.task_id)
            emit(TaskSkipped(task_id=declared.task_id, reason=reason))

    started_at = now()
    plan = orchestrator_plan
    # Declared here, above the first `finish()` call, because finish reports
    # them on every exit path -- including the ones that fire before a round
    # has begun.
    executed_tasks: list[CascadeTask] = list(orchestrator_plan.tasks)
    planning_spend = PlanningSpend(**recovered["planning_spend"]) if recovered else PlanningSpend()
    if recovered:
        executed_tasks = [task_from(t) for t in recovered["executed_tasks"]]

    # The commit the run starts from, captured once: recorded on run_started and
    # again on run_finished, and later compared to the repo's HEAD by /apply to
    # decide whether the merged patch is stale.
    base_sha = git_head(root)

    # The log's opening record, and the recon findings that produced the plan --
    # both facts the event list never held. Written before the first event so
    # run_started is genuinely seq 0.
    run_log.append(
        kind="run_resumed" if recovered else "run_started",
        body=objective,
        data={
            "objective": objective,
            "plan_path": plan_path,
            "session_id": getattr(run_context, "session_id", "") if run_context else "",
            "base_sha": base_sha,
            "budget_tier": budget.tier,
        },
    )
    if recon_findings or recon_error:
        run_log.append(
            kind="recon",
            body=recon_findings,
            data={
                "rounds": recon_rounds,
                "error": recon_error,
                "chars": len(recon_findings),
            },
        )

    def declare(round_plan: Plan) -> None:
        """Put a round's tasks on the checklist before any of them runs.

        Called once per round rather than once per run: a follow-up round's
        tasks are as much a part of the plan as the first round's, and a row
        that appears only when its worker starts reads as a surprise.
        """
        for task in round_plan:
            if any(isinstance(e, TaskDeclared) and e.task_id == task.id for e in events):
                continue
            emit(TaskDeclared(
                task_id=task.id, description=task.description,
                depends_on=task.depends_on,
            ))
            if run_context is not None:
                run_context.declare_task(
                    task.id, task.description,
                    depends_on=task.depends_on, owned_files=task.owns,
                )

    declare(plan)

    if len(plan) > budget.max_tasks:
        return finish(
            passed=False, outcome=RunOutcome.BLOCKED, started=started_at,
            error=(
                f"the plan has {len(plan)} tasks but the {budget.tier} budget allows "
                f"{budget.max_tasks}; re-run with a larger budget"
            ),
        )

    test_cmd = recovered["test_cmd"] if recovered else _test_command(app, root=Path(root))
    verification_kind = classify_verification(test_cmd)

    # A run is built entirely out of git worktrees: isolation, per-task diffs,
    # integration and the checkpoint the user is told to inspect all depend on
    # one. The manager already says why it could not build one -- no repository,
    # an unborn HEAD, an unwritable cache -- as a sentence with a next step in
    # it, so the run reports that rather than guessing at the cause. Guessing is
    # what the old wording did, and inside a real repository whose cache was
    # merely unwritable it confidently advised `git init`.
    try:
        if recovered:
            manager, restored_integration = checkpoint.restore_manager()
        else:
            manager = WorktreeManager(cwd=root)
    except Exception as exc:
        return finish(
            passed=False, outcome=RunOutcome.BLOCKED, started=started_at,
            error=str(exc).strip() or "the isolated worktree could not be prepared",
        )
    integration_path = ""
    # Hoisted out of the round loop: the cancellation and crash paths report
    # them too, and a three-round run that died in round three used to tell the
    # user it had been a one-round run.
    round_index = 0
    stop_reason = ""
    objective_complete = None
    superseded: set[str] = set(recovered["superseded"]) if recovered else set()
    def outcome_from(data):
        return TaskOutcome(**{**data, "task": task_from(data["task"]),
                              "models_used": tuple(data["models_used"]),
                              "changed_files": tuple(data["changed_files"])})
    outcomes: list[TaskOutcome] = [outcome_from(o) for o in recovered["outcomes"]] if recovered else []
    failed_ids: set[str] = set(recovered["failed_ids"]) if recovered else set()
    skipped_ids: set[str] = set(recovered["skipped_ids"]) if recovered else set()
    task_paths = dict(recovered["task_paths"]) if recovered else {}
    allowed_rounds = max(1, max_rounds if max_rounds is not None else max_rounds_for(budget.tier))
    round_plan = plan_from(recovered["round_plan"]) if recovered else plan
    round_index = recovered["round_index"] - 1 if recovered else 0
    stopped_early = False

    def spend_data():
        with spend._lock:
            return {key: getattr(spend, key) for key in (
                "cost", "estimated_cost", "input_tokens", "output_tokens", "cache_read", "cache_write", "turns")}

    def credit(**values):
        if checkpoint is None:
            spend.credit(**values)
        else:
            with checkpoint.mutex:
                spend.credit(**values)
                checkpoint.update(spend=spend_data())

    def save_graph():
        if checkpoint is None:
            return
        # Commit privately without moving the original diff baseline. A crash
        # between this commit and the JSON rename leaves the previous commit
        # authoritative; recovery creates a fresh tree at that saved commit.
        commit = manager._capture_baseline(Path(integration_path))
        checkpoint.update(
            manager=checkpoint.capture_manager(manager), integration_path=integration_path,
            integration_commit=commit, round_index=max(1, round_index),
            round_plan=plan_data(round_plan), executed_tasks=[asdict(t) for t in executed_tasks],
            outcomes=[asdict(o) for o in outcomes], failed_ids=sorted(failed_ids),
            skipped_ids=sorted(skipped_ids), superseded=sorted(superseded), task_paths=task_paths,
            events=[event_record(e) for e in events], spend=spend_data(),
            planning_spend=asdict(planning_spend))

    def merged_patch() -> str:
        """The run's merged diff vs HEAD, re-appliable and lockfile-free.

        Uses diff_patch (not a raw ``git diff HEAD``) so the same generated-file
        excludes that kept verification churn out of each task's diff also keep
        it out of the patch /apply lands. Never raises: a run must finish even if
        the diff cannot be read, in which case /apply simply has nothing to land.
        """
        if not integration_path:
            return ""
        try:
            return manager.diff_patch(integration_path)
        except Exception:
            return ""

    try:
        if cancel_token is not None:
            cancel_token.checkpoint()

        # A red base makes every task fix the same pre-existing failures, and
        # those redundant fixes then collide when the waves merge. Check once.
        if recovered:
            integration_path = restored_integration
        else:
            base = manager.prepare("_base")
            _out, base_rc = _run_tests_in(test_cmd, base.path, timeout, cancel_token) \
                if cancel_token is not None else _run_tests_in(test_cmd, base.path, timeout)
            if base_rc != 0:
                manager.cleanup()
                return finish(
                    passed=False, outcome=RunOutcome.BLOCKED, started=started_at,
                    error=(
                        "the base test suite is not green -- fix that first (a red base "
                        "makes every task fix the same failures and collide on merge)"
                    ),
                )

            integration = manager.prepare("_integration")
            integration_path = integration.path
        from .worktree import WorktreeManager as DurableManager
        if checkpoint is None and isinstance(manager, DurableManager):
            checkpoint = RunCheckpoint.create_run({
                "root": str(Path(root).resolve()), "base_sha": base_sha,
                "source_fingerprint": fingerprint(manager), "objective": objective,
                "initial_plan": plan_data(plan), "budget": asdict(budget), "context": context,
                "timeout": timeout, "allowed_rounds": allowed_rounds, "test_cmd": test_cmd,
                "run_id": run_log.run_id, "needs_orchestrator": orchestrator is not None,
                "worker_model": worker_model, "escalation_model": escalation_model,
            })
        save_graph()
        if checkpoint is not None:
            run_log.append(kind="run_checkpoint", data={"path": str(checkpoint.path)})
        if run_context is not None:
            run_context.set_worktree(integration_path)

        def execute_waves(plan: Plan, round_index: int) -> None:
            """Run one round's plan wave by wave into the integration tree."""
            waves = plan.waves()

            def strand_from(index: int, reason: str) -> None:
                """Mark every task from wave *index* onward as skipped, with a reason.

                A task the run never reached must not sit at pending in the summary:
                the user would read it as still queued rather than as abandoned.
                """
                for later in waves[index:]:
                    for task in later:
                        if task.id in skipped_ids or task.id in failed_ids:
                            continue
                        if any(o.task.id == task.id for o in outcomes):
                            continue
                        skipped_ids.add(task.id)
                        emit(TaskSkipped(task_id=task.id, reason=reason))

            for wave_index, wave in enumerate(waves, start=1):
                # Worktree names carry the round so a follow-up round's spots
                # never collide with the ones round one left behind for forensics.
                stem = (
                    f"w{wave_index}" if round_index == 1
                    else f"r{round_index}w{wave_index}"
                )
                if cancel_token is not None:
                    cancel_token.checkpoint()

                runnable = [t for t in wave if t.id not in skipped_ids and not any(o.task.id == t.id for o in outcomes)]
                if not runnable:
                    continue
                if spend.exhausted:
                    strand_from(wave_index - 1, spend.stop_reason())
                    break

                # Each task in this wave starts from everything the run has verified
                # so far, which is exactly what fanout cannot offer. Worktrees are
                # prepared serially -- the manager is not thread-safe -- and only the
                # build loop below runs concurrently.
                prepared: dict[str, str] = {}
                unseeded: set[str] = set()
                # Round two's first wave is seeded too: its workers must start
                # from the merged result of round one, not from the original base --
                # that is the whole difference between a follow-up round and a
                # second, unrelated run.
                started_from_integration = wave_index > 1 or round_index > 1
                seed = (
                    manager.diff_patch(integration_path)
                    if started_from_integration else ""
                )
                for order, task in enumerate(runnable, start=1):
                    existing_path = task_paths.get(task.id)
                    if existing_path:
                        prepared[task.id] = existing_path
                        continue
                    # Task ids, not the remaining-list position, identify spots.
                    import hashlib
                    spot = manager.prepare(f"{stem}_" + hashlib.sha256(task.id.encode()).hexdigest()[:12])
                    if seed:
                        if manager.apply_patch(spot.path, seed):
                            # Everything up to here is context, not this task's work;
                            # without moving the baseline the seed reappears in its
                            # diff and lands in the integration a second time.
                            manager.rebaseline(spot.path)
                        else:
                            # Running anyway would mean executing a task against a
                            # tree missing the very work it declared a dependency
                            # on -- it would either duplicate that work or build on
                            # something that is not there. Failing loudly is the
                            # honest outcome, and it strands the right dependents.
                            unseeded.add(task.id)
                    prepared[task.id] = spot.path
                    task_paths[task.id] = spot.path
                    if run_context is not None:
                        run_context.task_status(
                            task.id, task.description, TaskStatus.PENDING,
                            owned_files=task.owns, worktree_path=spot.path,
                        )

                if unseeded:
                    runnable = [t for t in runnable if t.id not in unseeded]
                    for task in plan.tasks:
                        if task.id not in unseeded:
                            continue
                        failed_ids.add(task.id)
                        reason = "could not start from the earlier waves' work"
                        # It must land in `outcomes` too, not just in the events. The
                        # final verdict is computed from outcomes, so a task that
                        # failed here but was absent from them left a required task
                        # failing while the run still reported SUCCEEDED.
                        outcomes.append(TaskOutcome(
                            task=task, passed=False, integrated=False,
                            worktree_path=prepared.get(task.id, ""), error=reason,
                        ))
                        if run_context is not None:
                            run_context.task_status(
                                task.id, task.description, TaskStatus.FAILED,
                                owned_files=task.owns,
                                worktree_path=prepared.get(task.id, ""), error=reason,
                            )
                        emit(TaskFailed(task_id=task.id, reason=reason))
                        for stranded in plan.dependents_of(task.id):
                            if stranded in skipped_ids or stranded in failed_ids:
                                continue
                            skipped_ids.add(stranded)
                            emit(TaskSkipped(
                                task_id=stranded,
                                reason=f"depends on {task.description}, which failed",
                            ))
                    if not runnable:
                        continue

                save_graph()

                def build(task: CascadeTask) -> TaskOutcome:
                    if cancel_token is not None:
                        cancel_token.checkpoint()
                    if checkpoint is not None:
                        ready = checkpoint.metadata.get("ready", {}).get(task.id)
                        if ready:
                            return outcome_from(ready["outcome"])
                    path = prepared[task.id]
                    task_started = now()
                    emit(TaskStarted(task_id=task.id, model=worker_model))
                    if run_context is not None:
                        run_context.task_status(
                            task.id, task.description, TaskStatus.RUNNING,
                            model=worker_model, owned_files=task.owns, worktree_path=path,
                        )

                    seen_models: list[str] = []

                    def progress(stage: str, detail: str = "") -> None:
                        if stage == "checkpoint":
                            run_log.append(kind="checkpoint", task=task.id, data={"path": detail})
                            if checkpoint is not None:
                                checkpoint.task_update("workers", task.id, detail)
                        # Dock only. Fifteen workers narrating into the transcript is
                        # the firehose the event split exists to prevent.
                        emit(TaskAction(
                            task_id=task.id, action=(detail or stage or "").strip()[:80],
                        ))

                    def credit_tokens(
                        input_tokens: int, output_tokens: int,
                        cache_read: int = 0, cache_write: int = 0,
                    ) -> None:
                        credit(
                            input_tokens=input_tokens, output_tokens=output_tokens,
                            cache_read=cache_read, cache_write=cache_write,
                        )

                    worker_session = None
                    try:
                        saved_worker = checkpoint.metadata.get("workers", {}).get(task.id) if checkpoint else None
                        if saved_worker:
                            from .worker_session import WorkerSession
                            worker_session = WorkerSession.load(saved_worker, allow_finished=True)
                        if worker_session is not None and worker_session.status != "running":
                            from .solve import _restore_files
                            from .verify_loop import WorkerResult
                            worker_session.validate(path, task.prompt, test_cmd,
                                budget.max_retries + 1, budget.max_rounds, require_attempt=False)
                            _restore_files(worker_session.metadata["test_snapshot"])
                            _, rc = _run_tests_in(test_cmd, path, timeout, cancel_token)
                            result = WorkerResult(task=task.prompt,
                                passed=worker_session.status == "succeeded" and rc == 0,
                                iterations=worker_session.attempts_used, attempts=(), worktree_path=path)
                            models_used = [turn["lane"][2] for turn in worker_session.turns]
                        else:
                            result, models_used, _providers, *_rest = run_verified_task(
                                _clone(worker_provider),
                                path,
                                task.prompt,
                                test_cmd,
                                bulk_model=worker_model,
                                frontier_model=escalation_model or worker_model,
                                max_iterations=budget.max_retries + 1,
                                max_rounds=budget.max_rounds,
                                # A worker whose provider keeps dropping the stream
                                # is retried, not lost; the tier decides how much
                                # patience that is worth before the task is abandoned.
                                max_transport_failures=budget.max_transport_failures,
                                escalate=bool(escalation_provider or escalation_model),
                                escalate_after=1,
                                escalation_provider=_clone(escalation_provider),
                                escalation_model=escalation_model or None,
                                timeout=timeout,
                                on_progress=progress,
                                on_tokens=credit_tokens,
                                on_cost=lambda amount, source=ESTIMATED: credit(
                                    cost=amount, cost_source=source,
                                ),
                                on_turns=lambda rounds: credit(turns=rounds),
                                cancel_token=cancel_token,
                                context=context,
                                **({"worker_session": worker_session} if worker_session else {}),
                            )
                        seen_models = list(models_used or ())
                        # The per-attempt verification history the run otherwise
                        # discards: each iteration's pass/fail with its test output
                        # in a sidecar, so a failed task's "why" survives the run.
                        for attempt in getattr(result, "attempts", ()) or ():
                            output_path = run_log.write_attempt(
                                task.id, attempt.iteration, attempt.test_output,
                            )
                            run_log.append(
                                kind="attempt",
                                task=task.id,
                                data={
                                    "iteration": attempt.iteration,
                                    "passed": attempt.passed,
                                    "output_path": output_path,
                                    "response_chars": len(attempt.agent_response or ""),
                                },
                            )
                        # Escalation is a product event: the bill just changed.
                        if len(seen_models) > 1 and seen_models[-1] != seen_models[0]:
                            emit(TaskEscalated(
                                task_id=task.id,
                                from_model=seen_models[0],
                                to_model=seen_models[-1],
                                retry=len(seen_models) - 1,
                                max_retries=budget.max_retries,
                            ))
                        snapshot = manager.capture_snapshot(path)
                        changed = tuple(snapshot.changed_files)
                        error = getattr(result, "error", "") or ""
                        verified, error = _annotate_verification(
                            error, result.passed, verification_kind,
                        )
                        # A verified task that changed nothing is a no-op, not
                        # a failure: "establish a green baseline" on an already
                        # clean tree is exactly the work, done. Calling that a
                        # failure is what killed whole runs 0/1.
                        passed = verified
                        if verified and not changed:
                            no_change = "no changes needed"
                            error = f"{error}; {no_change}" if error else no_change
                        task_result = TaskOutcome(
                            task=task, passed=passed, models_used=tuple(seen_models),
                            changed_files=changed, worktree_path=path,
                            seconds=max(0.0, now() - task_started), error=error,
                            report=_worker_report(result),
                        )
                        if checkpoint is not None:
                            checkpoint.task_update("ready", task.id, {
                                "outcome": asdict(task_result), "patch": manager.diff_patch(path)})
                        return task_result
                    except RunCancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001 - one task, not the run
                        return TaskOutcome(
                            task=task, passed=False, models_used=tuple(seen_models),
                            worktree_path=path, seconds=max(0.0, now() - task_started),
                            error=str(exc),
                        )
                    finally:
                        if worker_session is not None:
                            worker_session.release()

                width = max(1, min(len(runnable), budget.max_parallel))
                with ThreadPoolExecutor(max_workers=width) as pool:
                    wave_results = list(pool.map(build, runnable))

                # Integration is serial and in plan order, so a run is reproducible
                # and two workers never race to write the same integration tree.
                for result in wave_results:
                    if cancel_token is not None:
                        cancel_token.checkpoint()
                    integrated = False
                    error = result.error
                    landed_dropped: list[str] = []
                    if result.passed and not result.changed_files:
                        # Nothing to merge: a no-op task is complete on arrival.
                        # Handing an empty patch to apply_patch would fail and
                        # report a phantom "integration conflict".
                        integrated = True
                    elif result.passed:
                        saved_candidate = checkpoint.metadata.get("ready", {}).get(result.task.id) if checkpoint else None
                        whole = saved_candidate["patch"] if saved_candidate else manager.diff_patch(result.worktree_path)
                        integrated = manager.apply_patch(integration_path, whole)
                        # A partial patch is not the verified candidate. Keep
                        # the complete patch for recovery instead of silently
                        # dropping source changes outside declared ownership.
                        if not integrated:
                            error = error or "integration conflict"
                        # What landed, as a first-class fact rather than an error
                        # string: the full diff to a sidecar, plus which files
                        # actually merged and which were dropped on a partial land.
                        patch_path = run_log.write_patch(result.task.id, whole)
                        run_log.append(
                            kind="landed",
                            task=result.task.id,
                            body=error if landed_dropped else "",
                            data={
                                "files": list(result.changed_files),
                                "patch_path": patch_path,
                                "integrated": integrated,
                                "dropped": landed_dropped,
                            },
                        )
                    if not result.passed and result.changed_files:
                        # Failed candidates must remain inspectable after scratch
                        # worktrees are cleaned up. They are never integration patches.
                        candidate_path = run_log.write_patch(
                            result.task.id, manager.diff_patch(result.worktree_path),
                        )
                        run_log.append(kind="candidate", task=result.task.id, body=error,
                                       data={"patch_path": candidate_path,
                                             "files": list(result.changed_files), "verified": False})
                    outcomes.append(TaskOutcome(
                        task=result.task, passed=result.passed, integrated=integrated,
                        models_used=result.models_used, changed_files=result.changed_files,
                        worktree_path=result.worktree_path, seconds=result.seconds,
                        error=error, report=result.report,
                    ))

                    if integrated:
                        emit(TaskFinished(
                            task_id=result.task.id, seconds=result.seconds,
                            diffstat=f"{len(result.changed_files)} file(s)",
                            report=result.report,
                        ))
                        status = TaskStatus.INTEGRATED
                    else:
                        failed_ids.add(result.task.id)
                        emit(TaskFailed(
                            task_id=result.task.id,
                            reason=error or "did not pass verification",
                            report=result.report,
                        ))
                        status = TaskStatus.FAILED
                        for stranded in plan.dependents_of(result.task.id):
                            if stranded in skipped_ids or stranded in failed_ids:
                                continue
                            skipped_ids.add(stranded)
                            emit(TaskSkipped(
                                task_id=stranded,
                                reason=f"depends on {result.task.description}, which failed",
                            ))
                    if run_context is not None:
                        run_context.task_status(
                            result.task.id, result.task.description, status,
                            model=result.models_used[-1] if result.models_used else "",
                            owned_files=result.task.owns,
                            worktree_path=result.worktree_path, error=error,
                            metadata={"changed_files": list(result.changed_files)},
                        )
                    save_graph()

        # The merged whole has to pass on its own: each task verified against a
        # different base, so green parts do not imply a green sum.
        def evaluate() -> tuple:
            """Test the merged tree and read the verdict off it.

            Run once per round, because the answer is what decides whether there
            is anything left to do -- and the orchestrator's follow-up turn is
            worth nothing if it cannot be told whether the merge is green.
            """
            output, returncode = (
                _run_tests_in(test_cmd, integration_path, timeout, cancel_token)
                if cancel_token is not None
                else _run_tests_in(test_cmd, integration_path, timeout)
            )
            snapshot = manager.capture_snapshot(integration_path)
            # A task a later round re-planned is not a hole in this run: the
            # orchestrator read its failure and decided what to do about it, so
            # holding its original id against the verdict would make a run that
            # recovered report itself as partial forever.
            stranded = skipped_ids - superseded
            required_done = all(
                not o.task.required or o.integrated or o.task.id in superseded
                for o in outcomes
            ) and not stranded
            # A run whose every task was a no-op legitimately leaves an empty
            # integration diff; only a run that DID produce work owes one.
            all_noop = bool(outcomes) and not any(
                outcome_.changed_files for outcome_ in outcomes
            )
            passed = (
                returncode == 0
                and required_done
                and (bool(snapshot.changed_files) or all_noop)
            )
            outcome = (
                RunOutcome.SUCCEEDED if passed
                else RunOutcome.PARTIAL if any(o.integrated for o in outcomes)
                else RunOutcome.FAILED
            )
            # `passed` is a conjunction of three separate things, so naming only
            # the last of them mislabels the other two. A run whose merged tree
            # tested green but whose first wave stranded everything downstream
            # reported "did not pass verification", pointing at the one part
            # that worked.
            unlanded = [
                outcome_.task for outcome_ in outcomes
                if outcome_.task.required
                and not outcome_.integrated
                and outcome_.task.id not in superseded
            ]
            if passed:
                run_error = ""
            elif returncode != 0:
                run_error = "the merged result did not pass verification"
            elif not snapshot.changed_files and not all_noop:
                run_error = "no task produced a verified change"
            else:
                run_error = _unlanded_summary(unlanded, len(stranded))
            output_path = run_log.write_attempt("merged", round_index, output)
            run_log.append(kind="verification", data={
                "round": round_index, "exit_code": returncode, "command": test_cmd,
                "output_path": output_path,
            })
            preview = CommandOutputStore(integration_path).preview(output)
            return returncode, snapshot, passed, outcome, run_error, preview

        # A round is a plan plus the waves that execute it. The first one is the
        # orchestrator's original plan; every later one is its answer to what
        # the previous round actually did.

        while True:
            round_index += 1
            if round_index > 1:
                emit(RunPhase(
                    phase=f"round {round_index} of {allowed_rounds}",
                    detail=round_plan.notes or objective,
                ))
                run_log.append(
                    kind="round",
                    body=round_plan.notes,
                    data={
                        "round": round_index,
                        "tasks": [task.id for task in round_plan.tasks],
                        "superseded": sorted(superseded),
                    },
                )
                declare(round_plan)

            save_graph()
            round_ids = {t.id for t in round_plan}
            landed_before = sum(1 for o in outcomes if o.integrated and o.task.id not in round_ids)
            execute_waves(round_plan, round_index)
            landed_now = sum(1 for o in outcomes if o.integrated)

            returncode, snapshot, passed, outcome, run_error, verification_output = evaluate()
            verification_passed = returncode == 0
            if orchestrator is None:
                break
            objective_complete = False
            # Motion is not progress. A round that merged nothing new will not
            # merge anything next time either, and an unattended loop that
            # cannot tell the difference is how a budget disappears.
            if round_index > 1 and landed_now == landed_before:
                stop_reason = (
                    f"round {round_index} landed nothing new; "
                    "stopping rather than repeating it"
                )
                break
            if spend.exhausted:
                stop_reason = spend.stop_reason()
                break

            cached_answer = checkpoint.metadata.get("supervisor", {}).get(str(round_index)) if checkpoint else None
            if cached_answer:
                answer = FollowUp(**{**cached_answer,
                    "plan": plan_from(cached_answer["plan"]) if cached_answer["plan"] else None,
                    "spend": PlanningSpend(**cached_answer["spend"]),
                    "supersedes": tuple(cached_answer["supersedes"])})
            else:
                answer = plan_follow_up(
                    orchestrator,
                    objective,
                    round_digest(
                        objective, events,
                        round_index=round_index,
                        merged_green=returncode == 0,
                        merged_error=run_error,
                        verification_output=verification_output,
                        superseded=superseded,
                    ),
                    context=context, root=integration_path, cancel_token=cancel_token,
                )
                planning_spend = planning_spend.add(answer.spend)
                spend.credit(
                    cost=answer.spend.cost,
                    input_tokens=answer.spend.input_tokens,
                    output_tokens=answer.spend.output_tokens,
                    cost_source=answer.spend.cost_source,
                    cache_read=answer.spend.cache_read,
                    cache_write=answer.spend.cache_write,
                    turns=answer.spend.turns,
                )
                if checkpoint is not None:
                    with checkpoint.mutex:
                        checkpoint.metadata.setdefault("supervisor", {})[str(round_index)] = {
                            "plan": plan_data(answer.plan) if answer.plan is not None else None,
                            "notes": answer.notes, "error": answer.error, "done": answer.done,
                            "supersedes": answer.supersedes, "spend": asdict(answer.spend)}
                        checkpoint.update(spend=spend_data(), planning_spend=asdict(planning_spend))
            follow_up, notes, planning_error = answer.plan, answer.notes, answer.error
            if follow_up is None:
                objective_complete = answer.done and passed
                # No plan is the ordinary end of a run: the orchestrator has
                # looked at the result and says there is nothing left it can do.
                stop_reason = planning_error or notes
                if not objective_complete:
                    passed = False
                    outcome = RunOutcome.PARTIAL if landed_now else RunOutcome.FAILED
                    run_error = run_error or planning_error or notes or (
                        "the supervisor has not confirmed the objective is complete"
                    )
                break
            # A final assessment is allowed even at the round limit; another
            # worker round is not. Tests passing is not objective acceptance.
            passed = False
            outcome = RunOutcome.PARTIAL if landed_now else RunOutcome.FAILED
            if round_index >= allowed_rounds:
                stop_reason = (
                    f"stopped after {allowed_rounds} round(s) with the objective "
                    "not yet met; re-run to continue"
                )
                run_error = stop_reason
                break
            follow_up = namespaced(follow_up, round_index + 1)
            if len(follow_up) > budget.max_tasks:
                stop_reason = (
                    f"the follow-up plan has {len(follow_up)} tasks but the "
                    f"{budget.tier} budget allows {budget.max_tasks}"
                )
                break
            # Only what the orchestrator NAMED. It is told it may abandon a
            # failure, so forgiving every id it did not re-plan turned the
            # verdict into a formality: a run could report SUCCEEDED with
            # required tasks silently dropped. An id it does not claim keeps
            # counting, and `_unlanded_summary` names it.
            superseded |= (failed_ids | skipped_ids) & set(answer.supersedes)
            executed_tasks.extend(follow_up.tasks)
            round_plan = follow_up
            round_index += 1
            save_graph()
            round_index -= 1

        if orchestrator is not None and not objective_complete:
            passed = False
            outcome = RunOutcome.PARTIAL if any(o.integrated for o in outcomes) else RunOutcome.FAILED
            run_error = run_error or stop_reason or "the objective is not yet complete"
        completed = finish(
            passed=passed, outcome=outcome, worktree=integration_path,
            diff_stat=snapshot.diff_stat, changed=tuple(snapshot.changed_files),
            started=started_at, outcomes=tuple(outcomes),
            # Both numbers from `outcomes`: mixing it with `failed_ids`, which is
            # a different population (it also holds tasks that never produced an
            # outcome), could report a negative count of passing tasks.
            verify=(sum(1 for o in outcomes if o.integrated), len(outcomes)),
            error=run_error, integration_patch=merged_patch(),
            rounds=round_index, stop_reason="" if passed else stop_reason,
        )
        if checkpoint is not None:
            checkpoint.finish(passed)
        return completed
    except (RunCancelled, KeyboardInterrupt) as exc:
        stopped_early = True
        close_out("cancelled")
        return finish(
            passed=False, outcome=RunOutcome.CANCELLED, worktree=integration_path,
            started=started_at, outcomes=tuple(outcomes), error=str(exc) or "cancelled",
            integration_patch=merged_patch(),
            rounds=max(1, round_index), stop_reason=stop_reason or "cancelled",
        )
    except Exception as exc:  # noqa: BLE001 - the run ends, but it ends properly
        # Anything raised between waves -- a worktree that could not be created,
        # a commit that failed on a full disk -- would otherwise skip finish()
        # entirely: no RunFinished, no result, and no mention of the integration
        # worktree that cleanup deliberately preserved with real merged work in
        # it. Losing the run is bad; losing the path to its output is worse.
        stopped_early = True
        close_out(f"the run stopped: {exc}")
        return finish(
            passed=False, outcome=RunOutcome.FAILED, worktree=integration_path,
            started=started_at, outcomes=tuple(outcomes), error=str(exc),
            integration_patch=merged_patch(),
            rounds=max(1, round_index), stop_reason=str(exc),
        )
    finally:
        try:
            manager.cleanup(
                keep_provider="_integration",
                # A failed task's worktree is the only evidence of why it
                # failed. Kept, so the reason can be checked rather than taken
                # on faith; the successful ones are merged already and go.
                keep_paths=tuple(
                    outcome.worktree_path for outcome in outcomes
                    if not outcome.integrated and outcome.worktree_path
                ) + ((integration_path,) if integration_path else ()) + (tuple(p.path for p in manager._prepared.values())
                     if stopped_early and checkpoint is not None else ()),
            )
        except Exception:
            pass
        if checkpoint is not None:
            checkpoint.release()


def _unlanded_summary(unlanded: list, stranded: int) -> str:
    """Why a run whose tests passed still did not succeed.

    Names the tasks rather than counting them: "grailedmcp and 10 more did not
    land" tells the user where to look, "verification failed" sends them to the
    one part of the run that worked.
    """
    if not unlanded and not stranded:
        return "the run did not complete"
    names = [task.description for task in unlanded[:2]]
    rest = len(unlanded) - len(names)
    subject = (
        f"{', '.join(names)} and {rest} more" if rest > 0
        else " and ".join(names)
    )
    tail = (
        f" ({stranded} skipped after a task they depended on failed)"
        if stranded else ""
    )
    if not subject:
        return f"the tests passed, but {stranded} task(s) never ran{tail}"
    return (
        f"the merged tree passed its tests, but {subject} did not land{tail}"
    )


def summarize(result: CascadeResult) -> str:
    """The run as a block of transcript text."""
    from .events import transcript_lines

    return "\n".join(transcript_lines(result.events))


def view_of(result: CascadeResult):
    """The folded state, for a caller that wants to render rather than read."""
    return fold(result.events)


__all__ = [
    "Budget", "CascadeResult", "TaskOutcome", "run_cascade", "summarize", "view_of",
]
