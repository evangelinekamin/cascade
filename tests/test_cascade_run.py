"""The wave executor, against real git worktrees.

The thing worth proving is the one fanout cannot do: a task in wave 2 starts
from the work wave 1 verified, and that seeded work is not then applied to the
integration a second time. Both halves are easy to get wrong and neither shows
up against mocks, so these run real git.
"""

import os
import subprocess
from pathlib import Path

import pytest

from cascade.swarm.cascade_run import run_cascade, summarize
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.events import TaskAction, TaskFailed, TaskSkipped
from cascade.swarm.lifecycle import TaskStatus
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.verify_loop import WorkerResult


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = tmp_path / "work"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "Test")
    (path / "seed.txt").write_text("base\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "initial")
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def harness(monkeypatch):
    """Stub the test command and the worker; keep git entirely real."""
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "_test_command", lambda app, **kwargs: "true")
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(
        mod, "_annotate_verification",
        lambda error, passed, kind, **kw: (passed, error),
    )

    state = {"tests": (("", 0)), "seen": {}, "writes": {}, "fail": set()}

    def fake_tests(cmd, path, timeout, token=None):
        return "", 0

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        # Record what this worker could see, then write its own file.
        state["seen"][task] = sorted(
            p.name for p in Path(worktree_path).iterdir() if p.is_file()
        )
        on_progress = kwargs.get("on_progress")
        if on_progress:
            on_progress("editing", f"writing for {task}")
        name, body = state["writes"].get(task, (f"{task}.txt", task))
        (Path(worktree_path) / name).write_text(body + "\n")
        passed = task not in state["fail"]
        models = list(kwargs.get("_models") or [kwargs.get("bulk_model", "worker")])
        return WorkerResult(
            task=task, passed=passed, iterations=1, attempts=(),
            worktree_path=worktree_path,
        ), models, ["openrouter"]

    monkeypatch.setattr(mod, "_run_tests_in", fake_tests)
    monkeypatch.setattr(mod, "run_verified_task", fake_worker)
    return state


def _plan(*tasks):
    return Plan(tasks=tuple(tasks))


def _task(task_id, deps=(), owns=()):
    return CascadeTask(
        id=task_id, description=f"task {task_id}", prompt=task_id,
        depends_on=tuple(deps), owns=tuple(owns),
    )


def _run(plan, **kwargs):
    return run_cascade(
        app=None, objective="do the thing", worker_provider=None,
        worker_model="worker-model", orchestrator_plan=plan, **kwargs,
    )


def test_independent_tasks_both_land(repo, harness):
    result = _run(_plan(_task("1"), _task("2")))

    assert result.outcome is RunOutcome.SUCCEEDED, result.error
    assert result.passed
    integrated = Path(result.worktree_path)
    assert (integrated / "1.txt").exists()
    assert (integrated / "2.txt").exists()


def test_a_later_wave_sees_the_earlier_waves_work(repo, harness):
    """The whole point of a DAG over a fan-out."""
    result = _run(_plan(_task("1"), _task("2", ["1"])))

    assert result.outcome is RunOutcome.SUCCEEDED, result.error
    # Task 2 ran against a tree that already contained task 1's file.
    assert "1.txt" in harness["seen"]["2"]
    # ...and task 1 could not see task 2's, since it ran first.
    assert "2.txt" not in harness["seen"]["1"]


def test_seeded_work_is_not_applied_to_the_integration_twice(repo, harness):
    """Without re-baselining, wave 1's diff reappears inside wave 2's diff."""
    harness["writes"]["1"] = ("shared.txt", "one")
    harness["writes"]["2"] = ("other.txt", "two")

    result = _run(_plan(_task("1"), _task("2", ["1"])))

    assert result.passed, result.error
    body = (Path(result.worktree_path) / "shared.txt").read_text()
    assert body == "one\n"  # exactly once, not doubled or conflicted


def test_a_failed_task_strands_only_its_dependents(repo, harness):
    harness["fail"].add("1")
    result = _run(_plan(_task("1"), _task("2", ["1"]), _task("3")))

    kinds = {type(e) for e in result.events}
    assert TaskFailed in kinds and TaskSkipped in kinds

    from cascade.swarm.events import fold
    view = fold(result.events)
    by_id = {t.task_id: t for t in view.tasks}
    assert by_id["1"].status is TaskStatus.FAILED
    assert by_id["2"].status is TaskStatus.SKIPPED
    # The independent task still ran and landed.
    assert by_id["3"].status is TaskStatus.SUCCEEDED
    assert (Path(result.worktree_path) / "3.txt").exists()


def test_a_skipped_task_says_which_task_stranded_it(repo, harness):
    harness["fail"].add("1")
    result = _run(_plan(_task("1"), _task("2", ["1"])))

    skipped = [e for e in result.events if isinstance(e, TaskSkipped)]
    assert skipped and "task 1" in skipped[0].reason


def test_a_run_where_everything_fails_is_not_a_success(repo, harness):
    harness["fail"].update({"1", "2"})
    result = _run(_plan(_task("1"), _task("2")))

    assert not result.passed
    assert result.outcome is RunOutcome.FAILED
    assert "no task produced a verified change" in result.error


def test_worker_progress_never_reaches_the_transcript(repo, harness):
    """Actions are dock-only; scrollback holds facts, not ticks."""
    result = _run(_plan(_task("1")))

    assert any(isinstance(e, TaskAction) for e in result.events)
    text = summarize(result)
    assert "writing for 1" not in text


def test_the_summary_names_the_worktree_and_how_to_land_it(repo, harness):
    result = _run(_plan(_task("1")))

    text = summarize(result)
    assert "cascade done" in text
    assert result.worktree_path in text
    # The two rows, in the one vocabulary: read the change, then land it. The
    # review row names the run's own baseline, because the run commits inside
    # the worktree and a diff against HEAD there is not its contribution.
    review = next(line for line in text.splitlines() if line.startswith("review: "))
    assert review.startswith(f"review: git -C {result.worktree_path} diff ")
    assert not review.endswith(" diff HEAD")
    assert f"land: /apply {Path(result.run_log_path).parent.name[:8]}" in text


def test_a_plan_larger_than_the_budget_is_refused_before_any_work(repo, harness):
    plan = _plan(*[_task(str(i)) for i in range(1, 6)])

    result = _run(plan, budget_tier="quick")  # quick allows 3

    assert result.outcome is RunOutcome.BLOCKED
    assert "larger budget" in result.error
    assert harness["seen"] == {}  # nothing ran


def test_a_red_base_blocks_the_run_with_a_reason(repo, harness, monkeypatch):
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "_run_tests_in", lambda *a, **k: ("boom", 1))

    result = _run(_plan(_task("1")))

    assert result.outcome is RunOutcome.BLOCKED
    assert "not green" in result.error


def test_every_task_is_declared_before_anything_runs(repo, harness):
    """The checklist must show the whole plan immediately, not grow row by row."""
    from cascade.swarm.events import TaskDeclared, TaskStarted

    result = _run(_plan(_task("1"), _task("2", ["1"])))

    kinds = [type(e) for e in result.events]
    last_declared = max(i for i, k in enumerate(kinds) if k is TaskDeclared)
    first_started = min(i for i, k in enumerate(kinds) if k is TaskStarted)
    assert last_declared < first_started


def test_events_are_delivered_live_to_the_sink(repo, harness):
    seen = []
    _run(_plan(_task("1")), on_event=seen.append)

    assert seen and type(seen[-1]).__name__ == "RunFinished"


def test_a_failing_event_sink_does_not_take_the_run_down(repo, harness):
    def broken(_event):
        raise RuntimeError("the display exploded")

    result = _run(_plan(_task("1")), on_event=broken)

    assert result.passed, result.error


def test_the_integration_worktree_survives_cleanup(repo, harness):
    """The user has to be able to look at the work after the run ends."""
    result = _run(_plan(_task("1")))

    assert os.path.isdir(result.worktree_path)


def test_a_budget_halt_strands_every_later_wave_not_just_this_one(repo, harness, monkeypatch):
    """A task the run never reached must not read as still queued."""
    import cascade.swarm.cascade_run as mod
    from cascade.swarm.events import fold

    # Exhaust the budget as soon as the first task credits any cost.
    real = mod.run_verified_task

    def spendy(provider, worktree_path, task, test_cmd, **kwargs):
        on_cost = kwargs.get("on_cost")
        if on_cost:
            on_cost(1000.0)
        return real(provider, worktree_path, task, test_cmd, **kwargs)

    monkeypatch.setattr(mod, "run_verified_task", spendy)

    result = _run(
        _plan(_task("1"), _task("2", ["1"]), _task("3", ["2"])),
        budget_tier="quick",
    )

    view = fold(result.events)
    by_id = {t.task_id: t for t in view.tasks}
    assert by_id["1"].status is TaskStatus.SUCCEEDED
    # Both later waves are stranded, and both say why.
    for task_id in ("2", "3"):
        assert by_id[task_id].status is TaskStatus.SKIPPED
        assert "budget" in by_id[task_id].reason
    assert all(t.status is not TaskStatus.PENDING for t in view.tasks)


def test_a_task_that_cannot_be_seeded_fails_rather_than_running_blind(repo, harness, monkeypatch):
    """Running anyway means building against a tree missing the dependency."""
    from cascade.swarm.events import fold
    from cascade.swarm.worktree import WorktreeManager

    real_apply = WorktreeManager.apply_patch

    def flaky_apply(self, worktree_path, patch):
        # Fail only when seeding a wave-2 task worktree, not when integrating.
        if "w2_" in worktree_path:
            return False
        return real_apply(self, worktree_path, patch)

    monkeypatch.setattr(WorktreeManager, "apply_patch", flaky_apply)

    result = _run(_plan(_task("1"), _task("2", ["1"]), _task("3", ["2"])))

    view = fold(result.events)
    by_id = {t.task_id: t for t in view.tasks}
    assert by_id["1"].status is TaskStatus.SUCCEEDED
    assert by_id["2"].status is TaskStatus.FAILED
    assert "earlier waves" in by_id["2"].reason
    # And its dependent is stranded rather than run against a broken base.
    assert by_id["3"].status is TaskStatus.SKIPPED
    assert "2" not in harness["seen"]  # it never ran


def test_budget_credits_from_many_workers_are_not_lost(repo, harness, monkeypatch):
    """`+=` is a read-modify-write; concurrent workers can interleave."""
    import cascade.swarm.cascade_run as mod

    real = mod.run_verified_task

    def crediting(provider, worktree_path, task, test_cmd, **kwargs):
        on_cost = kwargs.get("on_cost")
        for _ in range(200):
            if on_cost:
                on_cost(0.001)
        return real(provider, worktree_path, task, test_cmd, **kwargs)

    monkeypatch.setattr(mod, "run_verified_task", crediting)

    result = _run(_plan(*[_task(str(i)) for i in range(1, 5)]), budget_tier="thorough")

    # 4 tasks x 200 credits x $0.001 -- every one accounted for.
    assert result.spend.cost == pytest.approx(0.8, abs=1e-9)


def test_worker_turns_are_credited_to_the_run(repo, harness, monkeypatch):
    """Turn count is a cost term of its own, so the run has to total it."""
    import cascade.swarm.cascade_run as mod

    real = mod.run_verified_task

    def turning(provider, worktree_path, task, test_cmd, **kwargs):
        on_turns = kwargs.get("on_turns")
        if on_turns:
            on_turns(3)  # this worker took three round trips
        return real(provider, worktree_path, task, test_cmd, **kwargs)

    monkeypatch.setattr(mod, "run_verified_task", turning)

    result = _run(_plan(_task("1"), _task("2")))

    assert result.spend.turns == 6  # two workers, three rounds each
    finished = [e for e in result.events if type(e).__name__ == "RunFinished"]
    assert finished


def test_outside_a_git_repository_the_run_says_what_to_do(tmp_path, monkeypatch, harness):
    """git's own 'fatal: not a git repository' says what happened, not what to do."""
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)

    result = _run(_plan(_task("1")))

    assert result.outcome is RunOutcome.BLOCKED
    assert "git init" in result.error
    assert "not a git repository" in result.error
    # And it still finished properly rather than raising.
    assert any(type(e).__name__ == "RunFinished" for e in result.events)


def test_an_unseeded_task_makes_the_run_not_succeed(repo, harness, monkeypatch):
    """It must reach `outcomes`, or the verdict is computed without it."""
    from cascade.swarm.worktree import WorktreeManager

    real_apply = WorktreeManager.apply_patch

    def flaky_apply(self, worktree_path, patch):
        if "w2_" in worktree_path:
            return False
        return real_apply(self, worktree_path, patch)

    monkeypatch.setattr(WorktreeManager, "apply_patch", flaky_apply)

    # Task 2 has no dependents, so nothing lands in skipped_ids to catch it.
    result = _run(_plan(_task("1"), _task("2", ["1"])))

    assert not result.passed
    assert result.outcome is not RunOutcome.SUCCEEDED
    assert {o.task.id for o in result.outcomes} == {"1", "2"}


def test_verify_counts_are_never_negative(repo, harness, monkeypatch):
    from cascade.swarm.events import RunFinished
    from cascade.swarm.worktree import WorktreeManager

    real_apply = WorktreeManager.apply_patch
    monkeypatch.setattr(
        WorktreeManager, "apply_patch",
        lambda self, p, patch: False if "w2_" in p else real_apply(self, p, patch),
    )

    result = _run(_plan(_task("1"), _task("2", ["1"]), _task("3", ["1"])))

    finished = [e for e in result.events if isinstance(e, RunFinished)][-1]
    assert finished.verify_passed >= 0
    assert finished.verify_passed <= finished.verify_total


def test_an_unexpected_error_still_finishes_the_run_and_names_the_worktree(repo, harness, monkeypatch):
    """Losing the run is bad; losing the path to its merged output is worse."""
    from cascade.swarm.events import RunFinished
    from cascade.swarm.worktree import WorktreeManager

    calls = {"n": 0}
    real_prepare = WorktreeManager.prepare

    def explode_later(self, provider):
        calls["n"] += 1
        if provider.startswith("w2_"):
            raise RuntimeError("no space left on device")
        return real_prepare(self, provider)

    monkeypatch.setattr(WorktreeManager, "prepare", explode_later)

    result = _run(_plan(_task("1"), _task("2", ["1"])))

    assert result.outcome is RunOutcome.FAILED
    assert "no space left" in result.error
    finished = [e for e in result.events if isinstance(e, RunFinished)]
    assert len(finished) == 1
    assert finished[0].worktree  # the merged work is still findable


def test_no_task_is_left_running_when_a_run_ends_early(repo, harness, monkeypatch):
    """A cancelled run must not leave rows unaccounted for in the audit trail."""
    from cascade.swarm.events import fold
    from cascade.swarm.worktree import WorktreeManager

    real_prepare = WorktreeManager.prepare

    def explode_later(self, provider):
        if provider.startswith("w2_"):
            raise RuntimeError("boom")
        return real_prepare(self, provider)

    monkeypatch.setattr(WorktreeManager, "prepare", explode_later)

    result = _run(_plan(_task("1"), _task("2", ["1"]), _task("3", ["2"])))

    view = fold(result.events)
    assert all(t.status is not TaskStatus.RUNNING for t in view.tasks)
    assert all(t.status is not TaskStatus.PENDING for t in view.tasks)


def test_a_green_merge_with_stranded_tasks_says_so_rather_than_blaming_verification():
    """The run error must name the part that actually failed.

    `passed` is a conjunction of three things -- tests green, every required
    task landed, something changed -- and the error only ever named the first.
    A run whose merged tree tested clean but whose first wave stranded
    everything downstream reported "the merged result did not pass
    verification", pointing at the one part that had worked.
    """
    from cascade.swarm.cascade_run import _unlanded_summary

    class _Task:
        def __init__(self, description):
            self.description = description

    message = _unlanded_summary(
        [_Task("har-recon"), _Task("vinted adapter")] + [_Task(f"t{i}") for i in range(10)],
        stranded=11,
    )

    assert "did not pass verification" not in message
    assert "passed its tests" in message
    assert "har-recon" in message and "10 more" in message
    assert "11 skipped" in message


def test_a_failed_task_keeps_its_worktree_for_inspection(tmp_path):
    """A one-line reason with the evidence deleted is not a diagnosis."""
    import subprocess

    from cascade.swarm.worktree import WorktreeManager

    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (
        ("init", "-q"), ("config", "user.email", "t@example.invalid"),
        ("config", "user.name", "T"),
    ):
        subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True)
    (repo / "app.py").write_text("VALUE = 1\n")
    subprocess.run(("git", "add", "app.py"), cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ("git", "commit", "-qm", "base"), cwd=repo, check=True, capture_output=True,
    )

    manager = WorktreeManager(cwd=str(repo))
    integration = manager.prepare("_integration")
    failed = manager.prepare("w1_t01")
    landed = manager.prepare("w1_t02")

    manager.cleanup(keep_provider="_integration", keep_paths=(failed.path,))

    assert Path(integration.path).exists()
    assert Path(failed.path).exists(), "the failure's only evidence was deleted"
    assert not Path(landed.path).exists()


def test_a_worker_gets_a_round_budget_sized_to_the_tier():
    """15 rounds is a chat default, not a "build this package" budget.

    A read-heavy task spends its first several rounds reading, and at 15 it ran
    out before writing anything -- reported, accurately but uselessly, as
    having changed nothing.
    """
    from cascade.swarm.budget import budget_for

    assert budget_for("quick").max_rounds >= 25
    assert budget_for("standard").max_rounds >= 40
    assert budget_for("thorough").max_rounds >= 80
    assert (
        budget_for("quick").max_rounds
        < budget_for("standard").max_rounds
        < budget_for("thorough").max_rounds
    )


def test_verification_churn_never_enters_a_task_diff(tmp_path):
    """Running the tests rewrites lockfiles; that is not the worker's work.

    It landed in the diff of every task that ran the tests, so the first task
    to integrate brought a lockfile and the second collided on it -- a complete
    23-file package discarded, and twelve dependent tasks with it, over a file
    no task ever wrote.
    """
    import subprocess

    from cascade.swarm.worktree import WorktreeManager

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args, cwd=repo):
        subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "T")
    (repo / "package-lock.json").write_text('{"lockfileVersion": 1}\n')
    (repo / "app.js").write_text("// base\n")
    git("add", "-A")
    git("commit", "-qm", "base")

    manager = WorktreeManager(cwd=str(repo))
    integration = manager.prepare("_integration")
    first = Path(manager.prepare("w1_t01").path)
    second = Path(manager.prepare("w1_t02").path)

    from cascade.swarm.verification import check_candidate
    for worktree, name in ((first, "first"), (second, "second")):
        def checks():
            (worktree / "package-lock.json").write_text('{"by": "%s"}\n' % name)
            (worktree / "dist").mkdir()
            (worktree / "dist" / "bundle.js").write_text("built")
            return "tests passed", 0
        assert check_candidate(str(worktree), checks)[1] == 0
    (first / "scripts").mkdir()
    (first / "scripts" / "parse.mjs").write_text("// first\n")
    (second / "core").mkdir()
    (second / "core" / "index.ts").write_text("export {}\n")

    patch = manager.diff_patch(str(first))
    assert "package-lock.json" not in patch
    assert "dist/bundle.js" not in patch
    assert "scripts/parse.mjs" in patch

    # Both land, in order, with no conflict to rescue from.
    assert manager.apply_patch(integration.path, patch)
    assert manager.apply_patch(integration.path, manager.diff_patch(str(second)))
    assert (Path(integration.path) / "scripts" / "parse.mjs").exists()
    assert (Path(integration.path) / "core" / "index.ts").exists()


def test_a_conflict_on_a_shared_file_falls_back_to_declared_ownership(tmp_path):
    """The second line of defence, for real files two tasks both touch."""
    import subprocess

    from cascade.swarm.worktree import WorktreeManager

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args, cwd=repo):
        subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "T")
    (repo / "registry.txt").write_text("one\n")
    git("add", "-A")
    git("commit", "-qm", "base")

    manager = WorktreeManager(cwd=str(repo))
    integration = manager.prepare("_integration")
    first = Path(manager.prepare("w1_t01").path)
    second = Path(manager.prepare("w1_t02").path)

    (first / "registry.txt").write_text("one, edited by first\n")
    (second / "registry.txt").write_text("one, edited by second\n")
    (second / "core").mkdir()
    (second / "core" / "index.ts").write_text("export {}\n")

    assert manager.apply_patch(integration.path, manager.diff_patch(str(first)))
    assert not manager.apply_patch(integration.path, manager.diff_patch(str(second)))

    owned = manager.diff_patch(str(second), only=("core/**",))

    assert manager.apply_patch(integration.path, owned)
    assert (Path(integration.path) / "core" / "index.ts").exists()
    assert "first" in (Path(integration.path) / "registry.txt").read_text()


def test_a_conflicting_patch_does_not_delete_tracked_binaries(tmp_path):
    """Rollback read files as text, so "not UTF-8" looked like "not there".

    A conflicting patch that touched a tracked binary deleted it outright from
    the integration tree the user was about to land.
    """
    import subprocess

    from cascade.swarm.worktree import WorktreeManager

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args, cwd=repo):
        subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "T")
    (repo / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))
    (repo / "notes.txt").write_text("base\n")
    git("add", "-A")
    git("commit", "-qm", "base")

    manager = WorktreeManager(cwd=str(repo))
    integration = Path(manager.prepare("_integration").path)
    first = Path(manager.prepare("w1_t01").path)
    second = Path(manager.prepare("w1_t02").path)

    (first / "notes.txt").write_text("changed by first\n")
    (second / "notes.txt").write_text("changed by second\n")
    (second / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(255, -1, -1)))

    assert manager.apply_patch(str(integration), manager.diff_patch(str(first)))
    assert not manager.apply_patch(str(integration), manager.diff_patch(str(second)))

    assert (integration / "logo.png").exists(), "rollback destroyed a tracked binary"
    assert (integration / "logo.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_a_worker_clone_builds_from_the_configured_baseline():
    # The live config carries meta-derived facts (another model's window or
    # price cliff); a worker clone must start from the operator baseline.
    from dataclasses import dataclass

    from cascade.swarm.cascade_run import _clone

    @dataclass
    class _Config:
        model: str = "m"
        context_window: int | None = None

    class _Provider:
        def __init__(self, config):
            self.config = config
            self.configured_baseline = _Config(model=config.model)
            self.permission_engine = None
            self.hook_runner = None

    original = _Provider(_Config(context_window=1_050_000))  # derived value
    clone = _clone(original)
    assert clone.config.context_window is None


def test_a_worker_clone_keeps_the_permission_gate():
    """A clone without an engine is an ungated shell on an unattended worker.

    The tool executor skips the permission check entirely when there is no
    engine, so cloning without re-attaching handed every cascade worker
    unrestricted shell access in a repository that may hold real credentials.
    """
    from dataclasses import dataclass

    from cascade.swarm.cascade_run import _clone

    @dataclass
    class _Config:
        model: str = "m"

    class _Provider:
        def __init__(self, config):
            self.config = config
            self.permission_engine = None
            self.hook_runner = None

    original = _Provider(_Config())
    original.permission_engine = "engine"
    original.hook_runner = "hooks"

    clone = _clone(original)

    assert clone is not original
    assert clone.permission_engine == "engine"
    assert clone.hook_runner == "hooks"


def test_landing_only_owned_files_names_what_was_dropped():
    """Silently landing a subset is the worst outcome available.

    The run reports the task green while work it did is missing, and the first
    symptom is something downstream failing for no visible reason.
    """
    from cascade.swarm.cascade_run import _dropped_paths

    whole = "+++ b/core/a.ts\n+++ b/package.json\n+++ b/docs/x.md\n"
    owned = "+++ b/core/a.ts\n"

    assert _dropped_paths(whole, owned) == ["package.json", "docs/x.md"]
    assert _dropped_paths(whole, whole) == []


def test_a_setup_failure_inside_a_repo_is_not_diagnosed_as_a_missing_repo(
    repo, harness, monkeypatch
):
    """The manager's own sentence, not a guess at what went wrong.

    Every construction failure was reported as `git init here first`, so a real
    repository with an unwritable worktree cache was told to become a
    repository -- confident, wrong, and with the actual reason discarded.
    """
    import cascade.swarm.cascade_run as mod
    from cascade.swarm.worktree import WorktreeSetupError

    def _boom(**kwargs):
        raise WorktreeSetupError(
            "could not prepare the isolated worktree -- the run did not start "
            "and nothing in your working tree changed; check write permission "
            "on the worktree cache. git said: Permission denied"
        )

    monkeypatch.setattr(mod, "WorktreeManager", _boom)

    result = _run(_plan(_task("1")))

    assert result.outcome is RunOutcome.BLOCKED
    assert "Permission denied" in result.error
    assert "nothing in your working tree changed" in result.error
    assert "not a git repository" not in result.error
    assert any(type(e).__name__ == "RunFinished" for e in result.events)


def test_a_worker_inherits_the_tier_s_transport_patience(repo, harness, monkeypatch):
    """The tier decides how many provider drops a task is worth, not the default.

    solve.py defaults to 2; the thorough tier buys 3, and that only takes effect
    if this module threads the budget's own number through to the worker.
    """
    import cascade.swarm.cascade_run as mod
    from cascade.swarm.budget import budget_for

    seen = {}
    real = mod.run_verified_task

    def recording(*args, **kwargs):
        seen["limit"] = kwargs.get("max_transport_failures")
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "run_verified_task", recording)

    _run(_plan(_task("1")), budget_tier="thorough")

    assert seen["limit"] == budget_for("thorough").max_transport_failures == 3
