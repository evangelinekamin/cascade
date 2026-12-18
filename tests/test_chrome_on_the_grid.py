"""The chrome and the transcript share one left edge.

A screen that puts the composer on one grid, the status row on a second and
the boot header on a third makes the eye re-find the text column three times
on a single page.  The contracts here are typographic:

* Muller-Brockmann, Grid Systems pp.33-36 and Samara pp.25-29 -- a column
  position is a property of the page, not of the element occupying it, so
  every section starts its text on the same column.
* Vignelli, The Vignelli Canon p.92 -- moving an element must not compromise
  its identity: what you type at the prompt has to land in the transcript at
  the column you typed it at.
* Bringhurst pp.35-36 -- a word space is either a space or it is nothing, so a
  clipped cell still leaves one cell of air before its neighbour.
"""

import pytest
from textual.app import App, ComposeResult

from cascade.commands import CommandDef
from cascade.theme import theme_variables
from cascade.ui.grid import fit
from cascade.widgets.autocomplete import AutocompleteDropdown
from cascade.widgets.header import WelcomeHeader
from cascade.widgets.input_frame import ChatTextArea, InputFrame, ModeSwitcher
from cascade.widgets.message import ChatHistory, MessageWidget, QueuePreview
from cascade.widgets.status_bar import StatusBar


WIDE = (140, 50)
NARROW = (80, 50)

# Distinctive so a compositor scan cannot match chrome that happens to share a
# word with the sample text.
PROSE = "ZZprose"
TYPED = "ZZtyped"


class _Chrome(App):
    """Transcript, composer and status row under the real stylesheet."""

    CSS_PATH = "../cascade/cascade.tcss"

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme_variables()}

    def compose(self) -> ComposeResult:
        yield ChatHistory()
        yield InputFrame(active_provider="openrouter", mode="build")
        yield StatusBar(cwd="~/Projects/cascade", branch="main", mode="build")


class _Header(App):
    CSS_PATH = "../cascade/cascade.tcss"

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme_variables()}

    def compose(self) -> ComposeResult:
        yield WelcomeHeader(active_provider="openrouter")


async def _laid_out(pilot, widget, tries: int = 20):
    """Pause until *widget* has a real size.

    Reading a size on the tick after mount races with machine load; waiting
    for the size the assertion is about keeps the assertion exact.
    """
    for _ in range(tries):
        await pilot.pause()
        if widget.size.width:
            return widget.size
    return widget.size


def _rows(app: App) -> list[str]:
    return [strip.text for strip in app.screen._compositor.render_strips()]


def _column_of(rows: list[str], needle: str) -> int:
    for row in rows:
        if needle in row:
            return row.index(needle)
    raise AssertionError(f"{needle!r} never rendered:\n" + "\n".join(rows))


def _lead_column(rows: list[str], y: int) -> int:
    row = rows[y]
    return len(row) - len(row.lstrip())


async def _chrome_columns(size) -> dict[str, int]:
    app = _Chrome()
    async with app.run_test(size=size) as pilot:
        chat = app.query_one(ChatHistory)
        await _laid_out(pilot, chat)
        chat.mount(MessageWidget("openrouter", PROSE))
        composer = app.query_one("#main_input", ChatTextArea)
        composer.focus()
        composer.load_text(TYPED)
        await _laid_out(pilot, composer)
        await pilot.pause()
        rows = _rows(app)
        return {
            "transcript": _column_of(rows, PROSE),
            "composer": _column_of(rows, TYPED),
            "status": _lead_column(rows, app.query_one(StatusBar).region.y),
            "width": max(len(row) for row in rows),
        }


async def _header_columns(size) -> dict[str, int]:
    app = _Header()
    async with app.run_test(size=size) as pilot:
        header = app.query_one(WelcomeHeader)
        await _laid_out(pilot, header)
        rows = _rows(app)
        return {
            "provider": _column_of(rows, "openrouter"),
            "width": max(len(row) for row in rows),
        }


@pytest.mark.parametrize("size", [WIDE, NARROW])
@pytest.mark.asyncio
async def test_every_section_starts_its_text_on_the_prose_column(size):
    prose_column = fit(size[0]).gutter + fit(size[0]).spine
    chrome = await _chrome_columns(size)
    header = await _header_columns(size)
    assert chrome["transcript"] == prose_column
    assert chrome["composer"] == prose_column
    assert chrome["status"] == prose_column
    assert header["provider"] == prose_column


@pytest.mark.asyncio
async def test_nothing_overflows_a_narrow_terminal():
    chrome = await _chrome_columns(NARROW)
    header = await _header_columns(NARROW)
    assert chrome["width"] <= NARROW[0]
    assert header["width"] <= NARROW[0]


def test_a_long_branch_never_abuts_the_cell_beside_it():
    """A clipped cell keeps one cell of air (Bringhurst pp.35-36)."""
    header = WelcomeHeader()
    header._project = {
        **header._project,
        "branch": "feat/ledger-ui-and-provider-lanes-and-then-some",
        "changes": "0 changed · 0 untracked",
        "tree": "clean tree",
        "dirty": False,
    }
    rows = header._project_rows(140)
    grid = fit(140)
    lead = grid.gutter + grid.spine
    for row in rows:
        plain = row.plain
        for boundary in (lead, lead + 26, lead + 26 + 38):
            assert plain[boundary - 1] == " ", (boundary, repr(plain))


# --- The widgets that open directly above and below the composer --------
#
# The composer's lead moved from a hard four cells to the ledger's gutter plus
# spine.  The three transient widgets that stack around it kept literal leads
# of their own, so the mode strip, the command menu and the queue preview each
# drifted off the column the composer had just joined.

SUGGESTIONS = [
    CommandDef(name="model", usage="/model", description="ZZcmd switch the model"),
]
QUEUED = "ZZqueued prompt"


class _Stack(App):
    """Everything that stacks around the composer, in document flow."""

    CSS_PATH = "../cascade/cascade.tcss"

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme_variables()}

    def compose(self) -> ComposeResult:
        yield QueuePreview(id="queue_preview")
        yield AutocompleteDropdown(id="autocomplete")
        yield InputFrame(active_provider="openrouter", mode="build")


async def _stack_columns(size) -> dict[str, int]:
    app = _Stack()
    async with app.run_test(size=size) as pilot:
        frame = app.query_one(InputFrame)
        await _laid_out(pilot, frame)
        composer = app.query_one("#main_input", ChatTextArea)
        composer.focus()
        composer.load_text(TYPED)
        await _laid_out(pilot, composer)
        # Typing is what hides the menu, so the menu is opened after the
        # composer already holds its text.
        app.query_one(QueuePreview).refresh_queue([QUEUED])
        app.query_one(AutocompleteDropdown).show(SUGGESTIONS)
        app.query_one(ModeSwitcher).add_class("open")
        for _ in range(10):
            await pilot.pause()
        rows = _rows(app)
        return {
            "queue": _column_of(rows, "× " + QUEUED),
            "menu": _column_of(rows, "/model"),
            "mode": _column_of(rows, "general"),
            "composer": _column_of(rows, TYPED),
        }


@pytest.mark.parametrize("size", [WIDE, NARROW])
@pytest.mark.asyncio
async def test_the_composer_stack_shares_the_composer_column(size):
    """Samara pp.25-29 -- one column for everything that stacks on it."""
    prose_column = fit(size[0]).gutter + fit(size[0]).spine
    columns = await _stack_columns(size)
    assert columns == {key: prose_column for key in columns}


# --- What the narrow row spends its last cells on -----------------------
#
# Moving the provider table and the status row onto the grid took cells away
# from rows that were already full.  A row that runs out of room has to say
# which field yields; leaving the last column to absorb every missing cell
# spends the row's meaning on its instruments.


async def _provider_states(size) -> list[str]:
    """The state cell of every provider row, as painted."""
    app = _Header()
    async with app.run_test(size=size) as pilot:
        header = app.query_one(WelcomeHeader)
        await _laid_out(pilot, header)
        rows = _rows(app)
        return [row for row in rows if "not configured" in row or " no key " in row]


@pytest.mark.parametrize("size", [WIDE, NARROW])
@pytest.mark.asyncio
async def test_a_provider_row_keeps_saying_what_the_lane_is(size):
    """Tufte pp.50-51 -- the cells go to what varies, not to the instruments.

    ``not configured`` is the row's reason for being read; the auth cell
    repeats it and the latency probe has nothing to report, so those two are
    the fields a squeezed row gives up.
    """
    states = await _provider_states(size)
    assert states, "no provider rows rendered"
    for row in states:
        assert "not configured" in row, repr(row)


@pytest.mark.parametrize("width", [80, 70, 60])
@pytest.mark.asyncio
async def test_the_identity_slot_never_abuts_the_occupancy_bar(width):
    """status_bar's own contract: two cells of air before the bar.

    A squeezed slot has to give up the lane, not the word space that keeps the
    lane off the bar beside it (Bringhurst pp.35-36).
    """
    app = _Chrome()
    async with app.run_test(size=(width, 20)) as pilot:
        bar = app.query_one(StatusBar)
        await _laid_out(pilot, bar)
        bar.set_mode("build", "kimi", "z-ai/glm-5.2")
        await pilot.pause()
        row = _rows(app)[bar.region.y]
        occupancy = min(
            (row.index(glyph) for glyph in ("▓", "░") if glyph in row),
            default=-1,
        )
        assert occupancy > 2, repr(row)
        assert row[occupancy - 2:occupancy] == "  ", repr(row)
