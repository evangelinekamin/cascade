"""The docked checklist renders folded events and nothing else."""

import time

import pytest
import pytest_asyncio
from textual.app import App, ComposeResult

from cascade.swarm.events import (
    RunFinished,
    TaskAction,
    TaskDeclared,
    TaskEscalated,
    TaskFailed,
    TaskFinished,
    TaskSkipped,
    TaskStarted,
)
from cascade.widgets.cascade_panel import CascadeRunPanel


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield CascadeRunPanel()


def _declared():
    return [
        TaskDeclared(task_id="1", description="plan the routes"),
        TaskDeclared(task_id="2", description="write the limiter", depends_on=("1",)),
        TaskDeclared(task_id="3", description="add the tests", depends_on=("2",)),
    ]


@pytest_asyncio.fixture
async def panel():
    app = _Harness()
    async with app.run_test(size=(110, 24)) as pilot:
        await pilot.pause()
        widget = app.query_one(CascadeRunPanel)
        widget.start("add rate limiting")
        await pilot.pause()
        yield widget, pilot


@pytest.mark.asyncio
async def test_the_panel_is_collapsed_until_a_run_starts():
    app = _Harness()
    async with app.run_test(size=(110, 24)) as pilot:
        await pilot.pause()
        widget = app.query_one(CascadeRunPanel)

        assert not widget.active
        widget.start("do it")
        assert widget.active


@pytest.mark.asyncio
async def test_every_declared_task_gets_a_numbered_row(panel):
    widget, pilot = panel
    widget.update_from(_declared())
    await pilot.pause()

    text = widget.render().plain
    assert "1." in text and "2." in text and "3." in text
    assert "plan the routes" in text


@pytest.mark.asyncio
async def test_a_pending_task_shows_what_it_is_waiting_on_by_number(panel):
    """Dependencies as a suffix -- ASCII edges over a DAG are unreadable."""
    widget, pilot = panel
    widget.update_from(_declared())
    await pilot.pause()

    assert "needs 1" in widget.render().plain


@pytest.mark.asyncio
async def test_a_running_task_shows_its_model_not_a_percentage(panel):
    """Agents have no meaningful progress; an invented percent is wrong twice."""
    widget, pilot = panel
    widget.update_from(_declared() + [TaskStarted(task_id="1", model="glm-5.2")])
    await pilot.pause()

    text = widget.render().plain
    assert "glm-5.2" in text
    assert "%" not in text


@pytest.mark.asyncio
async def test_the_worker_tail_shows_the_last_action_only(panel):
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="1"),
        TaskAction(task_id="1", action="reading app.py"),
        TaskAction(task_id="1", action="editing app.py:42"),
    ])
    await pilot.pause()

    text = widget.render().plain
    assert "editing app.py:42" in text
    assert "reading app.py" not in text


@pytest.mark.asyncio
async def test_a_finished_task_shows_its_duration_and_drops_its_tail(panel):
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="1"),
        TaskAction(task_id="1", action="editing app.py"),
        TaskFinished(task_id="1", seconds=41),
    ])
    await pilot.pause()

    text = widget.render().plain
    assert "41s" in text
    assert "editing app.py" not in text


@pytest.mark.asyncio
async def test_a_failure_shows_its_reason_in_the_row(panel):
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="1"),
        TaskFailed(task_id="1", reason="ConnectionRefused"),
    ])
    await pilot.pause()

    assert "ConnectionRefused" in widget.render().plain


@pytest.mark.asyncio
async def test_a_retry_count_stays_visible_in_the_header(panel):
    """Escalation must remain visible after the event scrolls away."""
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="1", model="glm-5.2"),
        TaskFailed(task_id="1", reason="verify failed"),
        TaskEscalated(task_id="1", from_model="glm-5.2", to_model="opus"),
    ])
    await pilot.pause()

    text = widget.render().plain
    assert "1 retry" in text
    assert "opus" in text


@pytest.mark.asyncio
async def test_the_header_counts_completed_against_the_total(panel):
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="1"), TaskFinished(task_id="1"),
        TaskSkipped(task_id="2"),
    ])
    await pilot.pause()

    assert "2/3" in widget.render().plain


@pytest.mark.asyncio
async def test_rows_never_reorder_as_tasks_complete(panel):
    """The user must not lose the row they were reading."""
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="3"), TaskFinished(task_id="3"),
    ])
    await pilot.pause()

    text = widget.render().plain
    assert text.index("plan the routes") < text.index("add the tests")


@pytest.mark.asyncio
async def test_the_panel_vanishes_when_the_run_ends(panel):
    """Nothing in scrollback may look like it is still running."""
    widget, pilot = panel
    widget.update_from(_declared() + [RunFinished(seconds=12)])
    widget.stop()
    await pilot.pause()

    assert not widget.active


@pytest.mark.asyncio
async def test_every_row_is_exactly_the_panel_width(panel):
    """A row that overflows would reflow the composer under it."""
    widget, pilot = panel
    widget.update_from(_declared() + [
        TaskStarted(task_id="1", model="a-very-long-model-name-that-would-overflow"),
        TaskAction(task_id="1", action="x" * 200),
    ])
    await pilot.pause()

    width = widget.size.width
    for line in widget.render().plain.split("\n"):
        assert len(line) == width, repr(line)


@pytest.mark.asyncio
async def test_a_phase_is_shown_with_its_sub_activity_before_any_task(panel):
    """Scouting takes tens of seconds; a motionless line reads as a hang."""
    from cascade.swarm.events import RunPhase

    widget, pilot = panel
    widget.update_from([RunPhase(phase="recon", detail="read_file cascade/app.py")])
    await pilot.pause()

    text = widget.render().plain
    assert "recon" in text
    assert "read_file cascade/app.py" in text


@pytest.mark.asyncio
async def test_the_phase_line_gives_way_to_the_checklist(panel):
    """Once tasks exist they are the content; the phase stops taking a row."""
    from cascade.swarm.events import RunPhase

    widget, pilot = panel
    widget.update_from([RunPhase(phase="planning", detail="decomposing")] + _declared())
    await pilot.pause()

    text = widget.render().plain
    assert "decomposing" not in text
    assert "plan the routes" in text


def _five_tasks_two_tails():
    declared = [
        TaskDeclared(task_id=str(i), description=f"step {i}") for i in range(1, 6)
    ]
    return declared + [
        TaskStarted(task_id="1"), TaskAction(task_id="1", action="reading app.py"),
        TaskStarted(task_id="2"), TaskAction(task_id="2", action="editing routes.py"),
    ]


def _rendered_rows(widget) -> int:
    return len(widget.render().plain.split("\n"))


@pytest.mark.asyncio
async def test_the_dock_grows_and_shrinks_with_the_rows_it_renders(panel):
    """The panel is height:auto, so its box is measured from its render -- but
    only on layout. A repaint alone leaves the box at whatever start() measured,
    and every task row and worker tail added later is cut off below it."""
    widget, pilot = panel
    assert widget.size.height == _rendered_rows(widget)

    widget.update_from(_five_tasks_two_tails())
    await pilot.pause()

    grown = widget.size.height
    assert grown == _rendered_rows(widget)
    assert grown > 2

    widget.update_from(_five_tasks_two_tails() + [
        TaskFinished(task_id=str(i)) for i in range(1, 6)
    ])
    await pilot.pause()

    assert widget.size.height == _rendered_rows(widget)
    assert widget.size.height < grown


def _long_run(count: int, running: int = 5):
    declared = [
        TaskDeclared(task_id=str(i), description=f"step {i}")
        for i in range(1, count + 1)
    ]
    live = []
    for i in range(1, running + 1):
        live.append(TaskStarted(task_id=str(i)))
        live.append(TaskAction(task_id=str(i), action=f"editing file{i}.py"))
    return declared + live


@pytest.mark.asyncio
async def test_the_dock_never_takes_more_than_its_share_of_the_screen(panel):
    """A 24-task run is inside the thorough budget, and the dock sits in plain
    flow above the composer: an uncapped box would push the composer and the
    status bar off a short terminal entirely."""
    widget, pilot = panel
    widget.update_from(_long_run(24))
    await pilot.pause()

    rows = _rendered_rows(widget)
    assert rows <= widget.screen.size.height * 0.4
    assert widget.size.height == rows


@pytest.mark.asyncio
async def test_a_capped_dock_keeps_the_running_rows_and_says_what_it_folded(panel):
    """What survives the cap must be the rows that are still moving."""
    widget, pilot = panel
    widget.update_from(_long_run(24, running=2))
    await pilot.pause()

    text = widget.render().plain
    assert "step 1" in text and "step 2" in text
    assert "editing file1.py" in text
    assert "not shown" in text


@pytest.mark.asyncio
async def test_the_header_fits_a_narrow_dock_instead_of_wrapping():
    """A header wider than the box wraps, and the wrap makes the measured
    height disagree with the rows the panel believes it drew."""
    app = _Harness()
    async with app.run_test(size=(40, 24)) as pilot:
        await pilot.pause()
        widget = app.query_one(CascadeRunPanel)
        widget.start("add rate limiting to the api gateway")
        widget.update_from(_declared())
        await pilot.pause()

        lines = widget.render().plain.split("\n")
        assert max(len(line) for line in lines) <= 40
        assert widget.size.height == len(lines)


@pytest.mark.asyncio
async def test_the_cascade_dock_says_when_the_run_last_did_something(panel):
    """A long run's dock is this one, not the turn indicator, and a wall clock
    alone cannot tell a run that is working from one that has hung: both count
    up at the same rate. The header carries the elapsed figure AND how long
    ago the run last did something observable."""
    widget, pilot = panel
    widget._started_at = widget._last_event_at = time.monotonic() - 200
    header = widget.render().plain.splitlines()[0]
    assert "3:20" in header, header
    assert "last event 3m" in header, header

    widget.update_from(_declared())
    await pilot.pause()
    header = widget.render().plain.splitlines()[0]
    assert "last event 0s" in header, header


@pytest.mark.asyncio
async def test_a_repeated_fold_is_not_an_event(panel):
    """The figure reports work. Re-folding the same event list is the poll
    talking, not the run, so it must not reset the liveness figure."""
    widget, pilot = panel
    widget.update_from(_declared())
    await pilot.pause()
    widget._last_event_at = time.monotonic() - 200

    widget.update_from(_declared())
    await pilot.pause()
    assert "last event 3m" in widget.render().plain.splitlines()[0]
