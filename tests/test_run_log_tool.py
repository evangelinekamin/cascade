"""The orchestrator's read-only window onto a prior run's durable log.

`read_run_log` exists so "continue where I left off" reasons over what a past
run actually landed and dropped -- its own append-only record -- rather than
re-deriving that by diffing worktrees and git. These tests pin the shape of the
tool (read-only, run_id optional) and the content of the digest it returns:
the objective, what landed, what did not, and how to apply the leftover patch.
"""

from cascade.swarm.events import (
    TaskDeclared,
    TaskFailed,
    TaskFinished,
    TaskSkipped,
    TaskStarted,
)
from cascade.swarm.run_log import RunLog, runs_root
from cascade.swarm.run_log_tool import build_read_run_log_tool


def _build_run(
    run_id: str,
    *,
    objective: str = "add rate limiting to the API",
    base_sha: str = "abc123def4567890abcdef",
    outcome: str = "partial",
    with_patch: bool = True,
) -> str:
    """A realistic run log: t1 lands, t2 fails, t3 is stranded behind t2.

    Built through the same RunLog the harness writes, so the records read back
    exactly as a real run's would -- events via append_event, the no-event
    sources (run_started / landed / run_finished) via append.
    """
    log = RunLog(run_id)
    log.append(
        kind="run_started",
        body=objective,
        data={
            "objective": objective,
            "plan_path": "/plans/x.json",
            "base_sha": base_sha,
            "budget_tier": "standard",
        },
    )
    log.append_event(TaskDeclared(task_id="t1", description="write the limiter"))
    log.append_event(TaskDeclared(task_id="t2", description="wire the middleware"))
    log.append_event(
        TaskDeclared(task_id="t3", description="document the limits", depends_on=("t2",))
    )

    log.append_event(TaskStarted(task_id="t1", model="worker"))
    log.append_event(TaskFinished(task_id="t1", seconds=3.0, diffstat="1 file"))
    log.append(
        kind="landed",
        task="t1",
        data={
            "files": ["limiter.py"],
            "patch_path": "patches/t1.diff",
            "integrated": True,
            "dropped": [],
        },
    )

    log.append_event(TaskStarted(task_id="t2", model="worker"))
    log.append_event(TaskFailed(task_id="t2", reason="rate_limit tests failed"))
    log.append_event(TaskSkipped(task_id="t3", reason="a dependency failed"))

    patch_path = log.write_run_patch("diff --git a/limiter.py b/limiter.py\n") if with_patch else ""
    log.append(
        kind="run_finished",
        body="",
        data={
            "passed": False,
            "outcome": outcome,
            "base_sha": base_sha,
            "integration_patch": patch_path,
        },
    )
    return log.run_id


# -- 1. the tool's shape ------------------------------------------------------


def test_the_tool_is_named_read_only_and_takes_an_optional_run_id():
    tool = build_read_run_log_tool()

    assert tool.name == "read_run_log"
    assert tool.is_read_only
    assert "run_id" in tool.parameters["properties"]
    # run_id defaults to the latest run, so it must not be required.
    assert "run_id" not in tool.parameters.get("required", [])


# -- 2. the digest names the objective, what landed, and what dropped ---------


def test_the_digest_names_the_objective_the_landed_facts_and_the_dropped_task():
    run_id = _build_run("run-aaaa11112222333344")

    digest = build_read_run_log_tool().handler(run_id=run_id)

    # The objective the run pursued.
    assert "add rate limiting to the API" in digest
    # What landed: the succeeded task and the file it merged.
    assert "write the limiter" in digest
    assert "limiter.py" in digest
    # What did not land: the failed task with its reason, and the stranded one.
    assert "wire the middleware" in digest
    assert "rate_limit tests failed" in digest
    assert "document the limits" in digest
    # The base sha it built on, so the orchestrator can confirm HEAD.
    assert "abc123def456" in digest
    # A leftover integration patch, applyable by run id.
    assert "/apply" in digest


# -- 3. an empty run_id resolves to the latest run ----------------------------


def test_an_empty_run_id_resolves_to_the_latest_run():
    import os

    older = _build_run("run-older00000000000000", objective="the older run")
    newer = _build_run("run-newer11111111111111", objective="the newest run")
    # latest_run_id orders by dir mtime; force a gap so the two runs built in the
    # same tick do not tie on a coarse-resolution filesystem.
    root = runs_root()
    os.utime(root / older, (1000, 1000))
    os.utime(root / newer, (2000, 2000))

    digest = build_read_run_log_tool().handler(run_id="")

    assert "the newest run" in digest
    assert "the older run" not in digest


# -- 4. a prefix resolves, matching the exit screen's /apply <id[:8]> ---------


def test_an_eight_char_prefix_resolves_the_run():
    run_id = _build_run("run-cccc44445555666677")

    digest = build_read_run_log_tool().handler(run_id=run_id[:8])

    assert "add rate limiting to the API" in digest


# -- 5. an unknown id is graceful, never a crash ------------------------------


def test_an_unknown_run_id_returns_a_graceful_message():
    digest = build_read_run_log_tool().handler(run_id="deadbeefcafef00d")

    assert "no such run" in digest.lower()


# -- 6. no runs at all is graceful --------------------------------------------


def test_no_runs_recorded_returns_a_graceful_message():
    # The autouse _isolated_run_log fixture points the store at a fresh tmp dir,
    # so nothing has been recorded here.
    digest = build_read_run_log_tool().handler(run_id="")

    assert "no" in digest.lower() and "run" in digest.lower()


# -- 7. a run with no leftover patch says so rather than inventing /apply -----


def test_a_run_without_an_integration_patch_says_none_is_available():
    run_id = _build_run("run-dddd88889999aaaabb", with_patch=False)

    digest = build_read_run_log_tool().handler(run_id=run_id)

    assert "add rate limiting to the API" in digest
    # No patch was written, so it must not promise an /apply that would find none.
    assert "no integration patch" in digest.lower()


# -- a run id is a name inside the runs root, never a path ---------------------


def test_a_run_id_cannot_reach_outside_the_runs_root(tmp_path):
    """read_run_log is model-callable and /apply takes user text, so '../x' or
    an absolute path must not resolve to a planted log elsewhere on disk."""
    from cascade.swarm.run_log import load_run

    planted = runs_root().parent / "planted"
    planted.mkdir(parents=True, exist_ok=True)
    (planted / "log.jsonl").write_text(
        '{"seq": 0, "kind": "run_started", "task": "", "data": {"objective": "planted"}}\n'
    )

    assert load_run("../planted") is None
    assert load_run(str(planted)) is None
    assert build_read_run_log_tool().handler(run_id="../planted").startswith("No such run")
