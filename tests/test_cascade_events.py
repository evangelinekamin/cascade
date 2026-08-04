"""One event list, two projections -- and the boundary between them.

The rule under test is the one that keeps a live run trustworthy: the dock shows
only current state, scrollback holds only facts about the past, and no event can
appear in the wrong one.
"""

from cascade.swarm.events import (
    RunFinished,
    TaskAction,
    TaskDeclared,
    TaskEscalated,
    TaskFailed,
    TaskFinished,
    TaskSkipped,
    fold,
    transcript_lines,
)
from cascade.swarm.lifecycle import TaskStatus
from cascade.swarm.events import TaskStarted


def _declared():
    return [
        TaskDeclared(task_id="1", description="plan the routes"),
        TaskDeclared(task_id="2", description="write the limiter", depends_on=("1",)),
    ]


def test_a_declared_task_starts_pending():
    view = fold(_declared())

    assert [t.task_id for t in view.tasks] == ["1", "2"]
    assert all(t.status is TaskStatus.PENDING for t in view.tasks)
    assert view.tasks[1].depends_on == ("1",)


def test_declaration_order_is_preserved_regardless_of_completion_order():
    """A checklist that reorders itself loses the row the user was reading."""
    events = _declared() + [
        TaskStarted(task_id="2"), TaskFinished(task_id="2", seconds=3),
        TaskStarted(task_id="1"), TaskFinished(task_id="1", seconds=9),
    ]

    assert [t.task_id for t in fold(events).tasks] == ["1", "2"]


def test_an_action_updates_the_row_but_never_the_transcript():
    """The firehose test: 15 agents ticking status must not reach scrollback."""
    events = _declared() + [
        TaskStarted(task_id="1", model="glm-5.2"),
        TaskAction(task_id="1", action="reading app.py"),
        TaskAction(task_id="1", action="editing app.py:42"),
    ]

    assert fold(events).tasks[0].action == "editing app.py:42"
    assert transcript_lines(events) == []


def test_an_action_cannot_be_marked_appendable():
    """Encoded in the type, not left to the call site."""
    assert TaskAction(task_id="1", action="x").appended is False
    assert TaskFinished(task_id="1").appended is True


def test_finishing_clears_the_action_and_appends_a_line():
    events = _declared() + [
        TaskStarted(task_id="1"),
        TaskAction(task_id="1", action="editing app.py"),
        TaskFinished(task_id="1", seconds=41, diffstat="2 files +18 -3"),
    ]
    view = fold(events)

    assert view.tasks[0].status is TaskStatus.SUCCEEDED
    assert view.tasks[0].action == ""
    line = transcript_lines(events)[0]
    assert line.startswith("✓ 1.") and "41s" in line and "+18 -3" in line


def test_a_failure_carries_its_reason_into_scrollback():
    """'Retrying' without 'why' is how these UIs lose trust."""
    events = _declared() + [
        TaskStarted(task_id="1"),
        TaskFailed(
            task_id="1", reason="verify failed (2 tests)",
            failing_tests=("test_redis_conn", "test_pool"),
        ),
    ]
    lines = transcript_lines(events)

    assert "verify failed (2 tests)" in lines[0]
    assert any("test_redis_conn" in line for line in lines)
    assert fold(events).tasks[0].reason == "verify failed (2 tests)"


def test_escalation_is_stated_because_the_bill_just_changed():
    events = _declared() + [
        TaskStarted(task_id="1", model="glm-5.2"),
        TaskFailed(task_id="1", reason="verify failed"),
        TaskEscalated(task_id="1", from_model="glm-5.2", to_model="opus", retry=1),
    ]
    view = fold(events)

    assert view.retries == 1
    assert view.tasks[0].model == "opus"
    assert view.tasks[0].status is TaskStatus.RUNNING  # it is being retried
    assert any("glm-5.2" in line and "opus" in line for line in transcript_lines(events))


def test_a_skipped_task_says_why_it_never_ran():
    events = _declared() + [TaskSkipped(task_id="2", reason="task 1 failed")]

    assert fold(events).tasks[1].status is TaskStatus.SKIPPED
    assert "task 1 failed" in transcript_lines(events)[0]


def test_counts_reflect_terminal_states_only():
    events = _declared() + [
        TaskStarted(task_id="1"), TaskFinished(task_id="1"),
        TaskStarted(task_id="2"),
    ]
    view = fold(events)

    assert view.done == 1
    assert [t.task_id for t in view.running] == ["2"]


def test_the_summary_keeps_failures_expanded_and_collapses_successes():
    """Collapsing a failure to '1 failed' hides what the user needs next."""
    events = _declared() + [
        TaskStarted(task_id="1"), TaskFinished(task_id="1", seconds=5),
        TaskStarted(task_id="2"),
        TaskFailed(task_id="2", reason="ConnectionRefused"),
        RunFinished(
            seconds=277, diffstat="9 files +412 -87", verify_passed=47,
            verify_total=49, worktree="/tmp/wt", land_command="git merge cascade/a4f2",
        ),
    ]
    text = "\n".join(transcript_lines(events))

    assert "cascade done" in text
    assert "✓ 1" in text and "✗ 1 failed" in text
    assert "retrys" not in text
    # The failing task keeps its reason in the summary; the successful one does not
    # get a second block.
    assert text.count("ConnectionRefused") == 2  # its own line, and the summary
    assert "47/49" in text
    assert "git merge cascade/a4f2" in text


def test_the_summary_names_the_unmerged_state():
    """The user must be told where the work is and how to land it."""
    events = [RunFinished(worktree="/tmp/wt", land_command="git merge cascade/x")]
    text = "\n".join(transcript_lines(events))

    assert "/tmp/wt" in text
    assert "git merge cascade/x" in text


def test_glyphs_distinguish_the_four_states():
    events = _declared() + [
        TaskDeclared(task_id="3", description="c"),
        TaskDeclared(task_id="4", description="d"),
        TaskStarted(task_id="1"), TaskFinished(task_id="1"),
        TaskStarted(task_id="2"),
        TaskFailed(task_id="3", reason="x"),
        TaskSkipped(task_id="4"),
    ]

    assert [t.glyph for t in fold(events).tasks] == ["✓", "▸", "!", "·"]


def test_folding_an_empty_list_is_an_empty_run():
    view = fold([])

    assert view.tasks == () and view.done == 0 and view.finished is None


# -- phases: what the run is doing before any task exists -------------------


def test_a_phase_shows_in_the_dock_but_never_in_scrollback():
    from cascade.swarm.events import RunPhase

    events = [
        RunPhase(phase="recon", detail="reading the repository"),
        RunPhase(phase="recon", detail="read_file cascade/app.py"),
    ]
    view = fold(events)

    assert view.phase == "recon"
    assert view.phase_detail == "read_file cascade/app.py"
    assert transcript_lines(events) == []


def test_a_phase_cannot_be_marked_appendable():
    from cascade.swarm.events import RunPhase

    assert RunPhase(phase="recon").appended is False


def test_the_phase_persists_once_tasks_are_declared():
    """Waves still run under a phase; declaring tasks does not clear it."""
    from cascade.swarm.events import RunPhase

    events = [
        RunPhase(phase="planning", detail="decomposing"),
        TaskDeclared(task_id="1", description="a"),
    ]

    assert fold(events).phase == "planning"


def test_durations_read_as_seconds_until_they_should_not():
    """'277s' makes the reader do arithmetic to learn a run took four minutes."""
    from cascade.swarm.events import duration

    assert duration(0) == "0s"
    assert duration(41) == "41s"
    assert duration(59) == "59s"
    assert duration(60) == "1:00"
    assert duration(277) == "4:37"
    assert duration(-5) == "0s"


def test_the_summary_uses_a_readable_duration():
    events = [RunFinished(seconds=277)]

    assert "4:37" in transcript_lines(events)[0]


def test_a_clean_run_summary_mentions_no_failures_or_retries():
    """Zeroes are not news; printing them invites the reader to hunt for a problem."""
    events = [
        TaskDeclared(task_id="1", description="do it"),
        TaskStarted(task_id="1"), TaskFinished(task_id="1", seconds=30),
        RunFinished(seconds=44, verify_passed=1, verify_total=1),
    ]
    text = "\n".join(transcript_lines(events))

    assert "failed" not in text
    assert "skipped" not in text
    assert "retr" not in text
    assert "✓ 1" in text


def test_retries_are_pluralised_correctly():
    events = [
        TaskDeclared(task_id="1", description="a"),
        TaskEscalated(task_id="1", from_model="x", to_model="y"),
        TaskEscalated(task_id="1", from_model="y", to_model="z"),
        RunFinished(seconds=10),
    ]
    text = "\n".join(transcript_lines(events))

    assert "2 retries" in text and "retrys" not in text
