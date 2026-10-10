"""Stage 2 of the run log: `/apply <run-id>` lands a finished cascade run.

The load-bearing test is the cascade path proper -- a real cascade runs in a
temp git repo, lands a task, and then a FRESH CommandHandler (with no
`_last_solve_patch` set, so the solve path cannot be what lands) applies the
run's merged diff into the working tree from its run id alone. The rest guards
the surrounding contract: staleness warns rather than crashes, a bare `/apply`
names its object before landing it and never reaches into an earlier session,
the /solve path still works, and an unknown id reads back as None instead of
raising.
"""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cascade.commands import CommandHandler
from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.run_log import load_run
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

    state = {"writes": {}, "fail": set()}

    def fake_tests(cmd, path, timeout, token=None):
        return "", 0

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        name, body = state["writes"].get(task, (f"{task}.txt", task))
        (Path(worktree_path) / name).write_text(body + "\n")
        passed = task not in state["fail"]
        return WorkerResult(
            task=task, passed=passed, iterations=1, attempts=(),
            worktree_path=worktree_path,
        ), [kwargs.get("bulk_model", "worker")], ["openrouter"]

    monkeypatch.setattr(mod, "_run_tests_in", fake_tests)
    monkeypatch.setattr(mod, "run_verified_task", fake_worker)
    return state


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


def _run_id(result) -> str:
    """The run id is the run-log dir name -- what the exit screen keys on."""
    return Path(result.run_log_path).parent.name


def _handler():
    app = MagicMock()
    posted: list[str] = []
    handler = CommandHandler(app)
    handler._post_system = lambda m: posted.append(m)
    return handler, posted


def test_apply_lands_a_finished_cascade_run_by_id(repo, harness):
    """The cascade path proper: no solve patch, land from the run id alone."""
    result = _run(_plan_one())
    assert result.passed, result.error
    run_id = _run_id(result)

    handler, posted = _handler()
    # Prove it is the cascade path, not the solve path.
    assert not handler._last_solve_patch

    handler._cmd_apply([run_id])

    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").exists()
    assert (repo / "1.txt").read_text() == "1\n"


def test_apply_accepts_the_eight_char_prefix_the_exit_screen_shows(repo, harness):
    """The exit screen advertises /apply <id[:8]>, so a prefix must resolve."""
    result = _run(_plan_one())
    run_id = _run_id(result)

    handler, posted = _handler()
    handler._cmd_apply([run_id[:8]])

    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").exists()


def test_apply_warns_when_the_run_is_stale(repo, harness):
    """A run built on a different HEAD warns rather than silently mis-applying."""
    result = _run(_plan_one())
    run_id = _run_id(result)

    # Advance HEAD after the run so its base_sha no longer matches the tree.
    (repo / "unrelated.txt").write_text("moved on\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "advance head")

    handler, posted = _handler()
    handler._cmd_apply([run_id])

    # It warns about the base mismatch, and either lands or reports a clean
    # failure -- the contract is a message, never a crash.
    assert "Warning" in posted[-1]
    assert "built on" in posted[-1]
    assert "Applied cascade run" in posted[-1] or "Apply failed" in posted[-1]


def test_apply_with_no_arg_targets_the_latest_run_of_this_session(repo, harness):
    """Bare /apply still targets the latest run -- once it has named it."""
    result = _run(_plan_one())
    assert result.passed, result.error

    handler, posted = _handler()
    assert not handler._last_solve_patch
    handler.note_cascade_run(_run_id(result))

    handler._cmd_apply([])
    handler._cmd_apply([])

    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").exists()


def test_apply_reports_an_unknown_id_without_landing_anything(repo, harness):
    handler, posted = _handler()
    handler._cmd_apply(["deadbeefcafe"])

    assert "No cascade run found" in posted[-1]
    assert not (repo / "1.txt").exists()


def test_a_solve_patch_still_applies_via_apply(repo):
    """Existing behavior unbroken: with no cascade run, /apply lands /solve."""
    handler, posted = _handler()
    handler.stash_solve_patch(
        "diff --git a/seed.txt b/seed.txt\n--- a/seed.txt\n+++ b/seed.txt\n"
        "@@ -1 +1 @@\n-base\n+patched\n",
        ("seed.txt",),
        "patch the seed",
    )

    handler._cmd_apply([])  # names it
    handler._cmd_apply([])  # lands it

    assert "Applied to your working tree" in posted[-1]
    assert (repo / "seed.txt").read_text() == "patched\n"
    # One-shot: further bare /apply calls find nothing left.
    handler._cmd_apply([])
    assert "Nothing to apply" in posted[-1]


def test_load_run_returns_none_for_an_unknown_id():
    assert load_run("no-such-run-id") is None


def _plan_one():
    return Plan(tasks=(_task("1"),))


def test_a_pending_solve_wins_over_a_stale_run_on_bare_apply(repo, harness):
    """`/solve` then `/apply` must land the solve, not a run left in the log.

    A solve patch produced this session is the most recent, most explicit thing
    the user did; a cascade run sitting in the log may be from an earlier one.
    Bare `/apply` prefers the solve.
    """
    result = _run(_plan_one())  # a cascade run now exists in the log
    assert result.passed, result.error

    handler, posted = _handler()
    handler.stash_solve_patch(_SOLVE_PATCH, ("solved.txt",), "solve the thing")

    handler._cmd_apply([])  # names the solve, not the run
    assert posted[-1].startswith("apply: solve ")
    handler._cmd_apply([])

    assert (repo / "solved.txt").read_text() == "from solve\n"
    # The cascade run's file must NOT have landed -- the solve took precedence.
    assert not (repo / "one.txt").exists()


# -- naming the object before landing it ------------------------------------
#
# Norman, The Design of Everyday Things (pp. 108-109): a confirmation only
# works when it displays both the action AND the object. Bare `/apply` used to
# announce what it had landed only afterwards, and could reach back into a
# different session's run to do it.

_SOLVE_PATCH = (
    "diff --git a/solved.txt b/solved.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/solved.txt\n"
    "@@ -0,0 +1 @@\n"
    "+from solve\n"
)


def _auto_screen(handler):
    """A MainScreen wired to *handler*, with every UI callback inert."""
    from unittest.mock import MagicMock as _MM

    from cascade.screens.main import MainScreen

    app = _MM()
    app.state.messages = []
    app.state.episodes = []
    app.state.compaction_summary = ""
    screen = MainScreen(active_provider="openai", mode="build", providers={})
    screen._cmd_handler = handler
    return screen, app


def test_a_routed_solve_feeds_bare_apply(repo, harness, monkeypatch):
    """The routed path must stash its patch exactly as /solve does.

    Typing "fix the CRLF thing" routes to a solve; bare /apply afterwards must
    land THAT solve, not whatever cascade run happens to be newest on disk.
    """
    from unittest.mock import MagicMock as _MM

    from textual.message_pump import active_app

    from cascade.swarm import auto
    from cascade.swarm.auto import AutoResult, RouteDecision, WorkflowKind
    from cascade.swarm.outcome import RunOutcome

    stale = _run(_plan_one())  # a cascade run from an earlier session, on disk
    assert stale.passed, stale.error

    handler, posted = _handler()
    screen, app = _auto_screen(handler)
    decision = RouteDecision(WorkflowKind.SOLVE, "code edit", 0.9)
    monkeypatch.setattr(
        auto,
        "execute_auto",
        lambda *a, **k: AutoResult(
            decision,
            RunOutcome.SUCCEEDED,
            "solved it",
            "openai",
            patch=_SOLVE_PATCH,
            changed_files=("solved.txt",),
        ),
    )

    cli_app = _MM()
    token = active_app.set(app)
    try:
        screen._auto_orchestration_worker(
            cli_app, "fix the CRLF thing", "openai", decision,
        )
    finally:
        active_app.reset(token)

    # First bare /apply names the object; it must not have landed anything yet.
    handler._cmd_apply([])
    assert 'apply: solve "fix the CRLF thing"' in posted[-1]
    assert not (repo / "solved.txt").exists()

    handler._cmd_apply([])
    assert (repo / "solved.txt").read_text() == "from solve\n"
    # The stale cascade run must NOT have landed.
    assert not (repo / "1.txt").exists()


def test_the_pre_action_line_names_workflow_object_files_and_session(repo, harness):
    """Action plus object: workflow, what it was for, how much, and whose."""
    handler, posted = _handler()
    handler.stash_solve_patch(_SOLVE_PATCH, ("solved.txt",), "fix the CRLF thing")

    handler._cmd_apply([])

    line = posted[-1]
    assert line.startswith("apply: solve ")
    assert '"fix the CRLF thing"' in line
    assert "1 file" in line
    assert "this session" in line


def test_bare_apply_refuses_a_run_from_an_earlier_session(repo, harness):
    """It must never silently land work this session never saw start."""
    result = _run(_plan_one())
    assert result.passed, result.error
    run_id = _run_id(result)

    handler, posted = _handler()
    assert not handler._last_solve_patch
    handler._cmd_apply([])

    assert "earlier session" in posted[-1]
    assert run_id[:8] in posted[-1]
    assert f"/apply {run_id[:8]}" in posted[-1]
    assert not (repo / "1.txt").exists()


def test_bare_apply_lands_a_cascade_run_from_this_session_after_naming_it(repo, harness):
    """A run this session produced is reachable -- once it has been named."""
    result = _run(_plan_one())
    run_id = _run_id(result)

    handler, posted = _handler()
    handler.note_cascade_run(run_id)

    handler._cmd_apply([])
    assert posted[-1].startswith("apply: cascade ")
    assert "this session" in posted[-1]
    assert not (repo / "1.txt").exists()

    handler._cmd_apply([])
    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").read_text() == "1\n"


def test_the_naming_line_counts_a_deleted_file(repo, harness, monkeypatch):
    """A delete-only run must name what it removes, not "0 files".

    The pre-action line exists to describe the object before it is landed, so
    the one shape of change that cannot be undone by re-editing -- a deletion
    -- is exactly the one it must not describe as nothing.
    """
    import cascade.swarm.cascade_run as mod

    (repo / "doomed.txt").write_text("delete me\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add the doomed file")

    def deleting_worker(provider, worktree_path, task, test_cmd, **kwargs):
        _git(worktree_path, "rm", "-q", "doomed.txt")
        return WorkerResult(
            task=task, passed=True, iterations=1, attempts=(),
            worktree_path=worktree_path,
        ), ["worker"], ["openrouter"]

    monkeypatch.setattr(mod, "run_verified_task", deleting_worker)

    result = _run(_plan_one())
    assert result.passed, result.error

    handler, posted = _handler()
    handler.note_cascade_run(_run_id(result))

    handler._cmd_apply([])
    assert "0 files" not in posted[-1]
    assert "1 file" in posted[-1]
    assert (repo / "doomed.txt").exists()

    handler._cmd_apply([])
    assert "Applied cascade run" in posted[-1]
    assert "doomed.txt" in posted[-1]
    assert not (repo / "doomed.txt").exists()
