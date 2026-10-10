"""A finished cascade run lands itself, and lands exactly once.

Two behaviours are under test here. The first is that a run whose base commit
is still HEAD applies its own integration diff at the end of the run instead of
printing ``/apply <id>`` and stopping -- there is no judgement left for the user
to make when the tree has not moved. The second is the idempotence that makes
the first safe: a landed run is recorded as landed, so bare ``/apply`` skips it
and a named ``/apply`` refuses it. Without that, ``/apply`` after an auto-land
replayed the same diff onto the tree that already held it and failed with git's
"patch does not apply" -- an error that reads like a broken run.
"""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cascade.commands import CommandHandler
from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.run_log import (
    latest_run_id,
    latest_unlanded_run_id,
    load_run,
)
from cascade.swarm.run_log_tool import build_read_run_log_tool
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

    state = {"fail": set()}

    def fake_tests(cmd, path, timeout, token=None):
        return "", 0

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        (Path(worktree_path) / f"{task}.txt").write_text(task + "\n")
        return WorkerResult(
            task=task, passed=task not in state["fail"], iterations=1,
            attempts=(), worktree_path=worktree_path,
        ), [kwargs.get("bulk_model", "worker")], ["openrouter"]

    monkeypatch.setattr(mod, "_run_tests_in", fake_tests)
    monkeypatch.setattr(mod, "run_verified_task", fake_worker)
    return state


def _task(task_id):
    return CascadeTask(
        id=task_id, description=f"task {task_id}", prompt=task_id,
    )


def _run(plan):
    return run_cascade(
        app=None, objective="do the thing", worker_provider=None,
        worker_model="worker-model", orchestrator_plan=plan,
    )


def _run_id(result) -> str:
    return Path(result.run_log_path).parent.name


def _handler():
    handler = CommandHandler(MagicMock())
    posted: list[str] = []
    handler._post_system = lambda m: posted.append(m)
    return handler, posted


def _unlanded(result) -> tuple[str, ...]:
    """What the screen passes in: the tasks whose work did not merge."""
    return tuple(
        outcome.task.description for outcome in result.outcomes
        if not outcome.integrated
    )


def test_a_succeeded_run_lands_itself_on_an_unmoved_head(repo, harness):
    result = _run(Plan(tasks=(_task("1"),)))
    assert result.outcome is RunOutcome.SUCCEEDED

    handler, posted = _handler()
    assert handler.auto_land_cascade_run(_run_id(result), str(repo)) is True

    assert (repo / "1.txt").read_text() == "1\n"
    assert "Applied cascade run" in posted[-1]
    assert "1.txt" in posted[-1]


def test_a_partial_run_lands_what_passed_and_names_what_did_not(repo, harness):
    harness["fail"].add("2")
    result = _run(Plan(tasks=(_task("1"), _task("2"))))
    assert result.outcome is RunOutcome.PARTIAL

    handler, posted = _handler()
    landed = handler.auto_land_cascade_run(
        _run_id(result), str(repo), _unlanded(result),
    )

    assert landed is True
    assert (repo / "1.txt").exists()
    assert not (repo / "2.txt").exists()
    assert "Did not land: task 2" in posted[-1]


def test_no_auto_land_when_head_moved_under_the_run(repo, harness):
    result = _run(Plan(tasks=(_task("1"),)))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "advance head")

    handler, posted = _handler()
    assert handler.auto_land_cascade_run(_run_id(result), str(repo)) is False

    # The tree is untouched and nothing was claimed: the /apply hint stands.
    assert not (repo / "1.txt").exists()
    assert posted == []
    assert not (load_run(_run_id(result)) or {}).get("landed_at")


def test_failed_merged_verification_never_auto_lands(repo, harness, monkeypatch):
    import cascade.swarm.cascade_run as mod
    from cascade.swarm.service import land_result
    # The baseline is green; separately verified workers collide semantically
    # in the final combined suite. The complete patch remains inspectable.
    verdicts = iter([("baseline green", 0), ("integration red", 1)])
    monkeypatch.setattr(mod, "_run_tests_in", lambda *a, **k: next(verdicts))
    result = _run(Plan(tasks=(_task("1"),)))
    assert result.outcome is RunOutcome.PARTIAL
    assert result.verification_passed is False
    handler, _ = _handler()
    assert not handler.can_auto_land(_run_id(result), str(repo))
    assert not handler.auto_land_cascade_run(_run_id(result), str(repo))
    applied, note = land_result(result, str(repo))
    assert not applied and "failed verification" in note
    assert not (repo / "1.txt").exists()
    assert load_run(_run_id(result))["integration_patch"]


def test_landing_is_recorded_on_the_run(repo, harness):
    result = _run(Plan(tasks=(_task("1"),)))
    run_id = _run_id(result)

    handler, _ = _handler()
    handler.auto_land_cascade_run(run_id, str(repo))

    run = load_run(run_id)
    assert run["landed_at"]
    assert run["landed_files"] == ("1.txt",)


def test_a_landed_run_refuses_a_second_apply(repo, harness):
    result = _run(Plan(tasks=(_task("1"),)))
    run_id = _run_id(result)

    handler, posted = _handler()
    handler.auto_land_cascade_run(run_id, str(repo))
    before = (repo / "1.txt").read_text()

    handler._cmd_apply([run_id])

    assert "was already applied" in posted[-1]
    assert "1.txt" in posted[-1]
    # No second git apply ran, so no "patch does not apply" and no damage.
    assert "Apply failed" not in posted[-1]
    assert (repo / "1.txt").read_text() == before


def test_bare_apply_skips_a_landed_run(repo, harness):
    result = _run(Plan(tasks=(_task("1"),)))
    run_id = _run_id(result)

    handler, posted = _handler()
    handler.note_cascade_run(run_id)
    handler.auto_land_cascade_run(run_id, str(repo))

    assert latest_unlanded_run_id() == ""

    handler._cmd_apply([])
    handler._cmd_apply([])

    # Nothing appliable is left, so bare /apply falls through to the solve
    # path's wording rather than re-landing the run.
    assert "Nothing to apply" in posted[-1]


def test_a_landed_run_is_still_the_most_recent_run_to_resume(repo, harness):
    """Auto-landing must not blind "continue where I left off".

    ``read_run_log()`` with no id answers "what did I just do"; bare ``/apply``
    answers "what is not in the tree yet". Sharing one lookup made a successful
    auto-land hide the very run the orchestrator needed to resume from.
    """
    result = _run(Plan(tasks=(_task("1"),)))
    run_id = _run_id(result)

    handler, _ = _handler()
    assert handler.auto_land_cascade_run(run_id, str(repo)) is True

    assert latest_run_id() == run_id
    digest = build_read_run_log_tool().handler(run_id="")
    assert "do the thing" in digest
    assert "there is nothing to resume" not in digest


def test_a_landed_run_digest_does_not_offer_apply(repo, harness):
    """A patch already in the tree must not be advertised as appliable."""
    result = _run(Plan(tasks=(_task("1"),)))
    run_id = _run_id(result)

    handler, _ = _handler()
    handler.auto_land_cascade_run(run_id, str(repo))

    digest = build_read_run_log_tool().handler(run_id=run_id)
    assert "/apply" not in digest
    assert "already applied" in digest
    assert "1.txt" in digest


def test_the_land_hint_is_dropped_when_the_run_lands_itself():
    """The transcript must not print a command the run already ran."""
    from cascade.screens.main import _without_land_hint

    summary = "cascade done\nreview: git -C /tmp/wt diff HEAD\nland: /apply abc12345"

    assert _without_land_hint(summary) == (
        "cascade done\nreview: git -C /tmp/wt diff HEAD"
    )
    assert _without_land_hint("no hint here") == "no hint here"


def test_can_auto_land_answers_before_the_summary_is_printed(repo, harness):
    """The predicate and the action must agree, or the hint lies either way."""
    result = _run(Plan(tasks=(_task("1"),)))
    run_id = _run_id(result)
    handler, _ = _handler()

    assert handler.can_auto_land(run_id, str(repo)) is True
    assert handler.auto_land_cascade_run(run_id, str(repo)) is True
    # Landed once: the predicate now declines exactly as the action would.
    assert handler.can_auto_land(run_id, str(repo)) is False
