"""Attaching images from the composer: a clipboard image, or a pasted path."""

import pytest
from textual import events

from cascade.widgets.input_frame import ChatTextArea


async def _boot(tmp_path, monkeypatch):
    from cascade.app import CascadeTUI
    from cascade.history import HistoryDB

    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db"))
    )
    return CascadeTUI(cli_app=None)


async def _settle(pilot, rounds=6):
    for _ in range(rounds):
        await pilot.pause()


def _paste(app, text):
    """Deliver a paste the way the terminal does: to the app, which forwards
    it once to the focused widget."""
    app.screen.query_one(ChatTextArea).focus()
    app.post_message(events.Paste(text))


@pytest.fixture
def attached(monkeypatch):
    """Every image the screen hands to /image, in order."""
    seen = []
    monkeypatch.setattr(
        "cascade.screens.main.MainScreen._attach_image", lambda self, path: seen.append(path),
    )
    return seen


@pytest.mark.asyncio
async def test_pasting_an_image_path_attaches_it_instead_of_typing_it(tmp_path, monkeypatch, attached):
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG")
    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _settle(pilot)
        composer = app.screen.query_one(ChatTextArea)

        _paste(app, str(shot))
        await _settle(pilot)

        assert attached == [shot]
        assert composer.text == ""


@pytest.mark.asyncio
async def test_pasting_text_still_types_it(tmp_path, monkeypatch, attached):
    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _settle(pilot)
        composer = app.screen.query_one(ChatTextArea)

        _paste(app, "fix the scanner")
        await _settle(pilot)

        assert composer.text == "fix the scanner"
        assert attached == []


@pytest.mark.asyncio
async def test_alt_v_attaches_the_clipboard_image(tmp_path, monkeypatch, attached):
    saved = tmp_path / "paste-1.png"
    monkeypatch.setattr("cascade.widgets.input_frame.read_clipboard_image", lambda: saved)
    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _settle(pilot)
        app.screen.query_one(ChatTextArea).focus()

        await pilot.press("alt+v")
        await app.screen.query_one(ChatTextArea).workers.wait_for_complete()
        await _settle(pilot)

        assert attached == [saved]


@pytest.mark.asyncio
async def test_ctrl_v_without_an_image_pastes_text_as_before(tmp_path, monkeypatch, attached):
    monkeypatch.setattr("cascade.widgets.input_frame.read_clipboard_image", lambda: None)
    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _settle(pilot)
        composer = app.screen.query_one(ChatTextArea)
        composer.focus()
        app.copy_to_clipboard("copied in the app")

        await pilot.press("ctrl+v")
        await composer.workers.wait_for_complete()
        await _settle(pilot)

        assert composer.text == "copied in the app"
        assert attached == []


@pytest.mark.asyncio
async def test_an_empty_paste_asks_the_clipboard_for_an_image(tmp_path, monkeypatch, attached):
    """Some terminals send an empty paste when the clipboard holds only an image."""
    saved = tmp_path / "paste-2.png"
    monkeypatch.setattr("cascade.widgets.input_frame.read_clipboard_image", lambda: saved)
    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _settle(pilot)
        composer = app.screen.query_one(ChatTextArea)

        _paste(app, "")
        await _settle(pilot)
        await composer.workers.wait_for_complete()
        await _settle(pilot)

        assert attached == [saved]


@pytest.mark.asyncio
async def test_an_attached_image_goes_through_the_image_command(tmp_path, monkeypatch):
    """One path for every attachment, so a paste gets /image's checks: the
    extension, the size, and whether this lane can see images at all."""
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG")
    monkeypatch.setattr("cascade.models.lane_supports_vision", lambda _provider: True)
    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _settle(pilot)

        app.screen._attach_image(shot)
        await _settle(pilot)

        assert [ref["ref"] for ref in app.state.pending_images] == [str(shot.resolve())]
