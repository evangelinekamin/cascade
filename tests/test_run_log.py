"""The append-only run log captures everything, and loses nothing the run had.

The load-bearing test is projection equivalence: the log reconstructs the same
event stream the run held in memory, proved by running both projections
(``fold`` and ``transcript_lines``) over the reconstruction and the original and
asserting equality. The rest guards the properties the log is only useful if it
has -- gap-free ordering under concurrency, never raising on a bad disk, blobs
in sidecars rather than inlined, and the Stage-0 link from a run to its plan.
"""

import subprocess
import threading
from pathlib import Path

import pytest

from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.events import fold, transcript_lines
from cascade.swarm.run_log import RunLog, event_from_record, records_from
from cascade.swarm.verify_loop import VerifyAttempt, WorkerResult

# Kinds the log adds that have no corresponding RunEvent.
_EXTRA_KINDS = {"run_started", "run_finished", "recon", "attempt", "landed"}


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
    """Stub the test command and worker; keep git entirely real.

    Richer than test_cascade_run's harness: a worker can write several files,
    carry a per-iteration attempt history, and report an escalation via the
    models list -- everything the log's extra sources need to fire.
    """
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "_test_command", lambda app, **kwargs: "true")
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(
        mod, "_annotate_verification",
        lambda error, passed, kind, **kw: (passed, error),
    )

    state = {
        "writes": {},      # task -> [(name, body), ...]
        "fail": set(),     # tasks whose verification never passes
        "models": {},      # task -> models-used list (>1 distinct == escalation)
        "attempts": {},    # task -> [test_output, ...] per iteration
    }

    def fake_tests(cmd, path, timeout, token=None):
        return "", 0

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        for name, body in state["writes"].get(task, [(f"{task}.txt", task)]):
            (Path(worktree_path) / name).write_text(body + "\n")
        passed = task not in state["fail"]
        models = state["models"].get(task, [kwargs.get("bulk_model", "worker")])
        outputs = state["attempts"].get(task, ["pytest output for " + task])
        attempts = tuple(
            VerifyAttempt(
                iteration=i + 1,
                passed=passed and i == len(outputs) - 1,
                test_output=out,
                agent_response=f"agent reply {task} #{i + 1}",
            )
            for i, out in enumerate(outputs)
        )
        return WorkerResult(
            task=task, passed=passed, iterations=len(attempts),
            attempts=attempts, worktree_path=worktree_path,
        ), models, ["openrouter"]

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


def _rich_run(harness, **kwargs):
    """A single run exercising every no-event source at once.

    t1 fails after two attempts; t2 depends on t1 and is stranded; t3 escalates
    then passes; t4 and t5 share a wave and collide on an unowned file, so t5
    fails integration without silently discarding its conflicting edit.
    """
    harness["fail"].add("t1")
    harness["attempts"]["t1"] = ["first failure", "second failure"]
    harness["models"]["t3"] = ["cheap-model", "frontier-model"]
    harness["writes"]["t4"] = [("shared.txt", "from-t4")]
    harness["writes"]["t5"] = [("shared.txt", "from-t5"), ("t5_owned.txt", "mine")]

    plan = Plan(tasks=(
        _task("t1"),
        _task("t2", deps=["t1"]),
        _task("t3"),
        _task("t4"),
        _task("t5", owns=("t5_owned.txt",)),
    ))
    return _run(plan, recon_findings="foo lives in bar/baz.py", recon_rounds=4, **kwargs)


# -- 1. projection equivalence: the log reconstructs the event stream ---------


def test_the_log_reconstructs_the_same_event_stream(repo, harness):
    result = _rich_run(harness)

    records = records_from(result.run_log_path)
    reconstructed = [
        event for event in (event_from_record(r) for r in records)
        if event is not None
    ]

    # The two projections are the oracle: if the log lost anything the event
    # list had, one of these would diverge.
    assert transcript_lines(reconstructed) == transcript_lines(result.events)
    assert fold(reconstructed) == fold(result.events)

    # And every event kind that occurred is present in the reconstruction, so
    # the equality above is not vacuously true over an empty stream.
    assert {type(e).__name__ for e in reconstructed} == {
        type(e).__name__ for e in result.events
    }


def test_the_log_carries_the_sources_the_event_list_never_had(repo, harness):
    result = _rich_run(harness)
    records = records_from(result.run_log_path)
    kinds = [r["kind"] for r in records]

    # run_started is genuinely first; run_finished genuinely last.
    assert kinds[0] == "run_started"
    assert kinds[-1] == "run_finished"

    # The three otherwise-discarded sources each landed at least once.
    assert "recon" in kinds
    assert "attempt" in kinds
    assert "landed" in kinds

    recon = next(r for r in records if r["kind"] == "recon")
    assert recon["body"] == "foo lives in bar/baz.py"
    assert recon["data"]["rounds"] == 4

    started = records[0]
    assert started["data"]["objective"] == "do the thing"
    assert started["data"]["base_sha"]  # a real sha, since the run is in a repo

    finished = records[-1]
    assert "cost" in finished["data"]
    assert "input_tokens" in finished["data"]


# -- 2. concurrency: gap-free seq, no torn lines ------------------------------


def test_concurrent_appends_are_gap_free_and_never_torn():
    # Deterministic: the counts and seq set do not depend on interleaving, so
    # repeating proves the lock holds rather than getting lucky once.
    for attempt in range(3):
        log = RunLog(f"concurrency-run-{attempt}")
        n_threads, per_thread = 8, 200

        def worker():
            for _ in range(per_thread):
                log.append(kind="tick", data={"x": 1})

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # records_from json-parses every line; a torn write would raise here.
        records = records_from(log.path)
        total = n_threads * per_thread
        assert len(records) == total
        assert sorted(r["seq"] for r in records) == list(range(total))


# -- 3. never raises, even pointed at an unwritable path ----------------------


def test_append_never_raises_on_an_unwritable_path(tmp_path, monkeypatch):
    # Root under a regular file: the run dir cannot be created, so the log is
    # inert -- but nothing here may raise.
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file, not a directory")
    monkeypatch.setenv("CASCADE_RUN_LOG_ROOT", str(blocker / "sub"))

    log = RunLog("doomed-run")
    log.append(kind="run_started", body="x")
    log.append(kind="attempt", task="t1", data={"iteration": 1})
    assert log.write_patch("t1", "diff --git ...") == ""
    assert log.write_attempt("t1", 1, "output") == ""

    assert records_from(log.path) == []


# -- 4. blobs live in sidecars, referenced by relative path -------------------


def test_blobs_are_in_sidecars_not_inlined(repo, harness):
    result = _rich_run(harness)
    run_dir = Path(result.run_log_path).parent
    records = records_from(result.run_log_path)

    attempt = next(r for r in records if r["kind"] == "attempt" and r["task"] == "t1")
    rel = attempt["data"]["output_path"]
    assert rel.startswith("attempts/")           # relative, under the run dir
    assert "test_output" not in attempt["data"]  # not inlined into the record
    sidecar = run_dir / rel
    assert sidecar.exists()
    assert sidecar.read_text() in ("first failure", "second failure")

    landed = next(
        r for r in records if r["kind"] == "landed" and r["task"] == "t4"
    )
    assert landed["data"]["dropped"] == []
    assert not any(r["kind"] == "landed" and r["task"] == "t5"
                   and r["data"]["integrated"] for r in records)
    patch_rel = landed["data"]["patch_path"]
    assert patch_rel.startswith("patches/")
    assert "diff" not in landed["data"]  # the diff itself is not inlined
    assert (run_dir / patch_rel).exists()


# -- 5. Stage 0: the run's ledger metadata links its plan and base sha --------


def _stage0_repo(tmp_path):
    path = tmp_path / "proj"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "Test")
    (path / "a.txt").write_text("x\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "initial")
    return path, _git(path, "rev-parse", "HEAD").stdout.strip()


def test_the_ledger_links_the_plan_and_base_sha(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    import cascade.swarm.cascade_run as runmod
    from cascade.screens.main import MainScreen
    from cascade.swarm.lifecycle import RunContext, RunLedger
    from cascade.swarm.plan_session import PlanSession

    project, head = _stage0_repo(tmp_path)

    # A launched session with a real saved plan path (the plan store is isolated
    # by the autouse fixture, so this writes to a tmp dir).
    session = PlanSession()
    session.build_tool().handler(
        tasks=[{"id": "1", "description": "do it", "prompt": "do it"}],
        budget="quick",
    )
    assert session.launched and session.saved_path

    # run_cascade is mocked -- Stage 0 is about the annotate wiring, not the run.
    result = MagicMock()
    result.events = []
    result.changed_files = []
    result.diff_stat = ""
    result.worktree_path = ""
    result.plan = session.request.plan
    result.spend = None
    # A real CascadeResult carries these; left as bare mocks the round note
    # would compare against a mock and render one into the summary.
    result.rounds, result.stop_reason = 1, ""

    monkeypatch.setattr(runmod, "run_cascade", MagicMock(return_value=result))

    monkeypatch.setattr("cascade.swarm.service.role_lane", lambda *args: MagicMock())
    screen = MainScreen.__new__(MainScreen)
    screen._memory_policy = "off"
    screen._cascade_planning_turn = MagicMock(return_value=(session, "", ()))
    screen._emit_for_run = MagicMock(side_effect=lambda run, fn, *a, **k: fn(*a))
    for name in (
        "_on_stream_chunk", "_on_stream_done", "_on_stream_error",
        "_on_cascade_start", "_on_cascade_event", "_refresh_context_display",
    ):
        setattr(screen, name, MagicMock())

    app = MagicMock()
    app.state.cwd = str(project)
    monkeypatch.setattr(type(screen), "app", property(lambda self: app))

    ledger = RunLedger(str(tmp_path / "history.db"))
    live_run = RunContext(objective="do it", workflow="cascade", ledger=ledger)

    screen._cascade_worker(app.cli_app, "do it", "openrouter", live_run)

    metadata = ledger.get_run(live_run.id)["metadata"]
    assert metadata["plan_path"] == session.saved_path
    assert metadata["base_sha"] == head



def test_resume_preserves_valid_records_after_a_torn_last_append(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_RUN_LOG_ROOT", str(tmp_path))
    log = RunLog("interrupted")
    log.append("first")
    log._fh.close()
    with Path(log.path).open("a") as handle:
        handle.write('{"seq":1,"kind":"unfinished')
    recovered = RunLog("interrupted")
    recovered.append("resumed")
    recovered._fh.close()
    records = records_from(log.path)
    assert [r["kind"] for r in records] == ["first", "resumed"]
    assert [r["seq"] for r in records] == [0, 1]
    assert "unfinished" in Path(log.path).read_text()
