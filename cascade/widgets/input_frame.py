"""Borderless composer, staged mode switcher, and slash autocomplete."""

from pathlib import Path

from rich.text import Text
from textual import events
from textual._context import NoActiveAppError
from textual.binding import Binding
from textual.dom import NoScreen
from textual.message import Message
from textual.widget import Widget
from textual.app import ComposeResult
from textual.widgets import Static, Label, TextArea
from textual.reactive import reactive

from ..clipboard_image import image_paths_in, read_clipboard_image
from ..theme import MODE_CYCLE, MODES, PALETTE, get_provider_tint
from ..commands import get_matching_commands, is_known_command, live_mode_bindings
from ..ui.grid import fit, lead
from ..ui.ledger import fields, section_rule, stack
from .autocomplete import AutocompleteDropdown


def _live_bindings(widget: Widget) -> dict[str, dict[str, str]]:
    """The live mode table through the widget's app; the static one without."""
    try:
        app = widget.app
    except NoActiveAppError:  # rendered with no app behind it (unit tests)
        return MODES
    return live_mode_bindings(getattr(app, "cli_app", None))


class ChatTextArea(TextArea):
    """Auto-growing multiline prompt composer.

    - Enter submits (posts ``ChatTextArea.Submitted``).
    - shift+enter (modern terminals) or ctrl+j inserts a newline.
    - Pasted text is inserted verbatim and stays fully editable -- no
      opaque ``[pasted N chars]`` placeholder. A paste that is only paths to
      image files attaches them instead.
    - alt+v attaches the clipboard's image; ctrl+v does too, and pastes text
      when there is none. Windows Terminal keeps ctrl+v for its own paste,
      which is why alt+v exists.
    - Up/Down navigate prompt history only when the cursor is on the
      first/last line; otherwise they move between lines as normal.
    - Height tracks the soft-wrapped content up to ``MAX_ROWS``.
    """

    MAX_ROWS = 12
    """Tallest the composer gets; past this it scrolls internally."""

    _rows: int = 1
    """Current rendered row count. A class default because TextArea's own
    __init__ reaches _refresh_size before subclass attributes are assigned."""

    class Submitted(Message):
        """The user submitted the composed prompt."""

        def __init__(self, widget: "ChatTextArea", value: str) -> None:
            super().__init__()
            self.text_area = widget
            self.value = value

    class Resized(Message):
        """The composer's row count changed.

        Carries the signed row delta so the screen can tell whether the
        transcript was pinned to the bottom *before* the layout shifted.
        """

        def __init__(self, delta: int) -> None:
            super().__init__()
            self.delta = delta

    class ImagePasted(Message):
        """An image to attach: a saved clipboard image, or a pasted path."""

        def __init__(self, path: Path) -> None:
            super().__init__()
            self.path = path

    BINDINGS = [
        Binding("shift+enter", "newline", "Newline", show=False),
        Binding("ctrl+j", "newline", "Newline", show=False),
        Binding("alt+v", "paste_image", "Paste image", show=False),
    ]

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("soft_wrap", True)
        kwargs.setdefault("show_line_numbers", False)
        kwargs.setdefault("tab_behavior", "focus")  # Tab leaves for autocomplete
        super().__init__(**kwargs)
        self._history: list[str] = []
        self._history_idx: int = -1
        self._draft: str = ""

    # -- auto-grow ------------------------------------------------------

    def _row_cap(self) -> int:
        """Tallest allowed right now: ``MAX_ROWS``, or half a short terminal.

        The frame, the mode line and the status bar all live below the
        composer, so a full-height composer on a small pane would push its own
        top border off the screen.
        """
        try:
            viewport = self.screen.size.height
        except NoScreen:  # constructed, not yet mounted
            return self.MAX_ROWS
        return max(1, min(self.MAX_ROWS, viewport // 2))

    def _refresh_size(self) -> None:
        """Resize to fit the content -- stock TextArea is fixed-height.

        ``height: auto`` cannot do this: TextArea is a ScrollView, so CSS
        resolves its height from ``virtual_size``, and cascade.tcss pins
        ``.main-input`` to one row anyway. An inline height outranks every
        stylesheet, so the composer sizes itself.

        This is TextArea's single choke point for "the rendered height may
        have changed" -- edits, undo/redo, load_text and the rewrap after a
        terminal resize all funnel through it -- so soft-wrapped rows are
        counted with the wrap width that is actually in effect.
        """
        super()._refresh_size()
        # virtual_size is the wrapped row count (or raw line count when soft
        # wrap is off). The composer draws no border and no padding, so rows
        # and box height are the same number.
        rows = max(1, min(self.virtual_size.height, self._row_cap()))
        self.styles.height = rows
        if rows != self._rows:
            delta = rows - self._rows
            self._rows = rows
            # ChatHistory is height:1fr, so growing here shrinks the transcript
            # and raises its max_scroll_y while the offset stays put -- the
            # newest messages would slide below the fold. The screen owns that
            # re-anchoring; the composer stays unaware of the transcript.
            self.post_message(self.Resized(delta))

    # -- images ---------------------------------------------------------

    def _on_paste(self, event: events.Paste) -> None:
        # Ordinary text falls through: Textual then runs TextArea's own paste
        # handler, which inserts it. prevent_default is what skips that.
        paths = image_paths_in(event.text)
        if paths:
            event.prevent_default()
            for path in paths:
                self.post_message(self.ImagePasted(path))
        elif not event.text:
            # Some terminals send an empty paste when the clipboard holds
            # only an image: ask the clipboard for it.
            event.prevent_default()
            self._read_clipboard(paste_text_if_none=False)

    def action_paste_image(self) -> None:
        self._read_clipboard(paste_text_if_none=False)

    def action_paste(self) -> None:
        """ctrl+v: the clipboard's image if it has one, else TextArea's paste."""
        self._read_clipboard(paste_text_if_none=True)

    def _read_clipboard(self, *, paste_text_if_none: bool) -> None:
        # powershell.exe takes a second or two on WSL: never on the UI thread.
        def read() -> None:
            path = read_clipboard_image()
            self.app.call_from_thread(self._clipboard_read, path, paste_text_if_none)

        self.run_worker(read, thread=True, group="clipboard-image", exclusive=True)

    def _clipboard_read(self, path: "Path | None", paste_text_if_none: bool) -> None:
        if path is not None:
            self.post_message(self.ImagePasted(path))
        elif paste_text_if_none:
            super().action_paste()
        else:
            self.app.notify("No image on the clipboard.")

    # -- history --------------------------------------------------------

    def record(self, text: str) -> None:
        """Record a submitted prompt into history."""
        if text and (not self._history or self._history[-1] != text):
            self._history.append(text)
        self._history_idx = -1
        self._draft = ""

    # -- value compatibility (callers used the Input API) ---------------

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, v: str) -> None:
        self.load_text(v or "")

    def clear_value(self) -> None:
        self.load_text("")

    # -- actions --------------------------------------------------------

    def action_newline(self) -> None:
        self.insert("\n")

    def _submit(self) -> None:
        self.post_message(self.Submitted(self, self.text))

    def _cursor_row(self) -> int:
        loc = self.cursor_location
        return loc[0] if loc else 0

    def _last_row(self) -> int:
        try:
            return self.document.line_count - 1
        except Exception:
            return 0

    def _autocomplete(self):
        """The visible autocomplete dropdown, if one is open."""
        try:
            dd = self.screen.query_one(AutocompleteDropdown)
            return dd if dd.visible else None
        except Exception:
            return None

    async def _on_key(self, event: events.Key) -> None:
        key = event.key

        # The mode strip commits on any key except a further shift+tab and
        # Escape, which dismisses the strip without applying what it staged.
        # The focused composer consumes most keys before they can bubble to
        # the screen, so the commit MUST happen here -- synchronously, before
        # the key does its normal work, so an Enter submit runs in the new
        # mode.
        if key not in ("shift+tab", "escape"):
            screen = self.screen
            if getattr(screen, "_pending_mode", None) is not None:
                commit = getattr(screen, "_commit_pending_mode", None)
                if callable(commit):
                    commit()

        # When the slash-command autocomplete is open, arrows/tab/escape drive
        # it -- handled HERE (the composer receives keys first, so relying on
        # the InputFrame ancestor lost the race to history recall).
        dropdown = self._autocomplete()
        if dropdown is not None and key in ("up", "down", "tab", "enter", "escape"):
            if key == "down":
                dropdown.move_selection(1)
            elif key == "up":
                dropdown.move_selection(-1)
            elif key == "tab":
                # Tab is the one key that accepts a completion.
                selected = dropdown.selected_command
                if selected:
                    self.load_text(f"/{selected} ")
                    self.move_cursor(self.document.end)
                dropdown.hide()
            elif key == "escape":
                dropdown.hide()
            # Enter: the menu is only open while the command is still partial
            # (it hides itself once a full command is typed), so there is
            # nothing to submit. Nor is there anything to accept -- a bare "/"
            # plus Enter picking the first item would run a command the user
            # never typed. The menu stays up as the hint that Tab completes.
            event.stop()
            event.prevent_default()
            return

        # Enter submits (shift+enter / ctrl+j newline handled by BINDINGS).
        if key == "enter":
            event.stop()
            event.prevent_default()
            self._submit()
            return

        # History recall only at the first/last line, so multi-line editing
        # still uses Up/Down to move between lines.
        if key == "up" and self._history and self._cursor_row() == 0:
            if self._history_idx == -1:
                self._draft = self.text
                self._history_idx = len(self._history) - 1
            elif self._history_idx > 0:
                self._history_idx -= 1
            else:
                event.stop()
                event.prevent_default()
                return
            self.load_text(self._history[self._history_idx])
            self.move_cursor(self.document.end)
            event.stop()
            event.prevent_default()
            return
        if key == "down" and self._history_idx >= 0 and self._cursor_row() == self._last_row():
            if self._history_idx < len(self._history) - 1:
                self._history_idx += 1
                self.load_text(self._history[self._history_idx])
            else:
                self._history_idx = -1
                self.load_text(self._draft)
            self.move_cursor(self.document.end)
            event.stop()
            event.prevent_default()
            return

        await super()._on_key(event)


class InputFrame(Widget):
    """The bottom input region: optional mode strip + two-row composer shell."""

    DEFAULT_CSS = f"""
    InputFrame {{
        height: auto;
        width: 100%;
        padding: 0;
        background: {PALETTE.bg};
    }}
    """

    active_provider: reactive[str] = reactive("kimi")
    mode: reactive[str] = reactive("build")
    def __init__(
        self,
        active_provider: str = "kimi",
        mode: str = "build",
        providers: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.active_provider = active_provider
        self.mode = mode
        self._providers = providers or {}

    def compose(self) -> ComposeResult:
        yield ModeSwitcher(
            mode=self.mode,
            providers=self._providers,
            id="mode_switcher",
        )
        yield ComposerRule(id="composer_rule")
        yield FramedInput(self.active_provider)

    def set_cascade(self, on: bool) -> None:
        """Announce a cascade-mode toggle on the rule above the composer."""
        try:
            self.query_one(ComposerRule).set_cascade(on)
        except Exception:
            pass

    def watch_active_provider(self, value: str) -> None:
        try:
            self.query_one(FramedInput).set_provider(value)
        except Exception:
            pass

    def watch_mode(self, value: str) -> None:
        try:
            self.query_one(ModeSwitcher).set_mode(value)
        except Exception:
            pass

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Update autocomplete suggestions as the user types a slash command.

        The dropdown lives on the screen (in the flow directly above this
        frame) so it can never be clipped by the frame's own height.
        """
        value = event.text_area.text
        try:
            dropdown = self.screen.query_one(AutocompleteDropdown)
        except Exception:
            return
        # Only a single-line command line triggers autocomplete, and only while
        # it is partial. Complete is judged against the FULL registry: /log has
        # nothing to complete even though only /login is offered, and /mode is
        # done even though /model matches. Otherwise the menu hijacked Enter for
        # every advanced command that prefixes an everyday one.
        if value.startswith("/") and "\n" not in value:
            typed = value[1:]
            matches = get_matching_commands(typed)
            if matches and not is_known_command(typed):
                dropdown.show(matches)
            else:
                dropdown.hide()
        else:
            dropdown.hide()

    # Autocomplete arrow/tab/escape navigation is handled by ChatTextArea
    # itself (it receives keys first as the focused widget), so no ancestor
    # on_key is needed here.

    def show_mode_switcher(self, selected: str) -> None:
        switcher = self.query_one(ModeSwitcher)
        switcher.set_selection(selected)
        switcher.add_class("open")

    def hide_mode_switcher(self) -> None:
        self.query_one(ModeSwitcher).remove_class("open")

    @property
    def mode_switcher_open(self) -> bool:
        try:
            return self.query_one(ModeSwitcher).has_class("open")
        except Exception:
            return False


class ComposerRule(Static):
    """Hairline that ties the composer back to the transcript gutter.

    It is also where cascade mode announces itself. Entering a mode where every
    prompt costs several times a normal turn should be unmistakable, and the
    rule is the one piece of chrome directly above the thing you type into, so a
    colour sweeping across it is seen without being read. The tint it settles on
    then stays for as long as the mode is on -- the animation and the indicator
    are the same object, so there is nothing to keep in sync.

    The bands are the mode providers in cycle order: what the rule shows is
    literally the cascade of models a run will use.
    """

    DEFAULT_CSS = """
    ComposerRule {
        height: 1;
        width: 100%;
    }
    """

    # Frames are cheap (one Text of width chars) and the whole sweep is well
    # under a second: long enough to register, short enough not to be in the way
    # of the next keystroke.
    _SWEEP_FRAMES = 14
    _FRAME_INTERVAL = 0.035

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cascade = False
        self._phase = -1  # -1 == settled, otherwise the frame being drawn
        self._timer = None

    @property
    def is_sweeping(self) -> bool:
        return self._phase >= 0

    def set_cascade(self, on: bool) -> None:
        """Enter or leave cascade mode, sweeping in the direction of travel."""
        if bool(on) == self.cascade:
            return
        self.cascade = bool(on)
        self._phase = 0
        if self._timer is not None:
            self._timer.stop()
        try:
            self._timer = self.set_interval(self._FRAME_INTERVAL, self._advance)
        except Exception:
            # No running app (or the widget is not mounted): land on the settled
            # state rather than leaving the rule mid-sweep forever.
            self._phase = -1
        self.refresh()

    def _advance(self) -> None:
        if self._phase < 0:
            return
        self._phase += 1
        if self._phase >= self._SWEEP_FRAMES:
            self._phase = -1
            if self._timer is not None:
                self._timer.stop()
                self._timer = None
        self.refresh()

    def _cascade_bands(self) -> tuple[str, ...]:
        """One tint per mode, read live so a retuned mode retints the rule."""
        bindings = _live_bindings(self)
        return tuple(
            get_provider_tint(bindings[mode]["provider"]) for mode in MODE_CYCLE
        ) or (PALETTE.accent,)

    def _quiet_style(self, index: int, accent: int) -> str:
        return PALETTE.accent if index < accent else PALETTE.rule

    def _cascade_style(self, index: int, width: int) -> str:
        bands = self._cascade_bands()
        band = min(len(bands) - 1, index * len(bands) // max(1, width))
        return bands[band]

    def render(self) -> Text:
        width = max(1, self.size.width or 80)
        accent = min(fit(width).gutter, width)

        # Settled: either the ordinary hairline or the standing cascade tint.
        if not self.is_sweeping:
            if not self.cascade:
                out = Text("─" * accent, style=PALETTE.accent)
                out.append("─" * max(0, width - accent), style=PALETTE.rule)
                return out
            out = Text()
            for i in range(width):
                out.append("─", style=self._cascade_style(i, width))
            return out

        # Sweeping: a wipe from the left, cells behind the edge already in the
        # destination style. Direction of travel is the same either way -- what
        # differs is which style is arriving.
        edge = width * (self._phase + 1) // self._SWEEP_FRAMES
        out = Text()
        for i in range(width):
            arrived = i < edge
            entering_cascade = self.cascade
            if arrived == entering_cascade:
                out.append("─", style=self._cascade_style(i, width))
            else:
                out.append("─", style=self._quiet_style(i, accent))
        return out


class FramedInput(Widget):
    """Borderless ledger row holding tint, caret, composer, and key hints."""

    DEFAULT_CSS = f"""
    FramedInput {{
        height: auto;
        min-height: 1;
        width: 100%;
        border: none;
        background: {PALETTE.bg};
        padding: 0;
        layout: horizontal;
    }}
    /* The tint and the caret occupy the transcript's gutter and spine, so a
       prompt does not move sideways when it is submitted (Vignelli p.92).
       The widths are only the wide-ledger defaults; on_resize replaces them
       from fit(), whose gutter narrows to seven below 100 columns. */
    FramedInput #provider_tint {{
        width: 9;
        height: 1;
        text-align: right;
    }}
    FramedInput #prompt_char {{
        width: 3;
        height: 1;
        text-align: center;
    }}
    FramedInput #main_input {{
        /* Height belongs to ChatTextArea, which sizes itself to its content
           (see MAX_ROWS). A CSS height here cannot auto-grow and a CSS
           max-height would not reach this container's auto height. */
        width: 1fr;
        background: {PALETTE.bg};
        border: none;
        padding: 0;
    }}
    FramedInput #main_input:focus {{
        border: none;
    }}
    FramedInput #composer_hints {{
        /* Exactly the hint text plus two cells of breathing room: a wider
           field wraps when squeezed, spilling an orphan glyph past the edge. */
        width: 22;
        max-width: 22;
        height: 1;
        text-align: right;
        color: {PALETTE.faint};
    }}
    """

    def __init__(self, provider: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._provider = provider

    def compose(self) -> ComposeResult:
        yield Label("▌", id="provider_tint")
        yield Label("❯", id="prompt_char", classes="prompt-char")
        yield ChatTextArea(
            id="main_input",
            classes="main-input",
            placeholder="ask, or / for commands",
        )
        yield Static("⇧⇥ mode   ⇧↵ newline", id="composer_hints")

    def on_mount(self) -> None:
        self._apply_accent()
        self._apply_grid()

    def on_resize(self, event: events.Resize) -> None:
        """Drop the keycap hints on narrow panes; they are never load-bearing."""
        self._apply_grid(event.size.width)
        try:
            self.query_one("#composer_hints").display = event.size.width >= 80
        except Exception:
            pass

    def _apply_grid(self, width: int | None = None) -> None:
        """Seat the row on the transcript's columns.

        The tint sits at the end of the gutter, the caret on the spine, and the
        composer starts where prose starts -- the same columns MessageWidget
        gives a submitted turn, so nothing shifts on Enter. The widths come
        from fit() rather than constants because the gutter is seven cells
        below 100 columns.
        """
        grid = fit(width or self.size.width or 140)
        try:
            self.query_one("#provider_tint").styles.width = grid.gutter
            self.query_one("#prompt_char").styles.width = grid.spine
        except Exception:
            pass

    def set_provider(self, provider: str) -> None:
        self._provider = provider
        self._apply_accent()

    def _apply_accent(self) -> None:
        accent = get_provider_tint(self._provider)
        try:
            marker = self.query_one("#provider_tint")
            marker.styles.color = accent
            prompt = self.query_one("#prompt_char")
            prompt.styles.color = PALETTE.bright
            prompt.styles.text_style = "bold"
        except Exception:
            pass


class ModeSwitcher(Static):
    """Transient mode/model ledger opened by Shift+Tab."""

    DEFAULT_CSS = f"""
    ModeSwitcher {{
        display: none;
        height: 4;
        width: 100%;
        background: {PALETTE.bg};
    }}
    ModeSwitcher.open {{
        display: block;
    }}
    """

    def __init__(
        self,
        mode: str = "build",
        providers: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._mode = mode
        self._selected = mode
        self._providers = providers or {}

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        if not self.has_class("open"):
            self._selected = mode
        self.refresh()

    def set_selection(self, mode: str) -> None:
        self._selected = mode
        self.refresh()

    def render(self) -> Text:
        width = max(1, self.size.width or 80)
        columns = 4 if width >= 72 else 2
        field_width = max(12, min(16, (width - lead(width)) // columns))
        bindings = _live_bindings(self)
        available = set(self._providers) if self._providers else {
            bindings[name]["provider"] for name in MODE_CYCLE
        }

        names: list[Text] = []
        underlines: list[Text] = []
        models: list[Text] = []
        for name in MODE_CYCLE[:columns]:
            binding = bindings[name]
            provider = binding["provider"]
            enabled = provider in available
            selected = name == self._selected
            name_style = (
                f"bold {PALETTE.bright}" if selected and enabled
                else PALETTE.text if enabled else PALETTE.faint
            )
            underline_style = PALETTE.accent if selected and enabled else PALETTE.ghost
            names.append(Text(name, style=name_style))
            underlines.append(Text("▔" * min(6, len(name) + 1), style=underline_style))
            model = Text()
            model.append("▌", style=get_provider_tint(provider) if enabled else PALETTE.ghost)
            model.append(binding["model"], style=PALETTE.text_dim if enabled else PALETTE.faint)
            models.append(model)

        def row(items: list[Text]) -> Text:
            # The strip opens directly above the composer, so its columns
            # start where the composer's text starts -- the ledger's gutter
            # plus spine, not a literal four that used to match it.
            values = [("", lead(width), None, "left")]
            values.extend((item, field_width, None, "left") for item in items)
            return fields(values, fill=width)

        return stack([
            section_rule(
                "mode", width,
                hint="⇧⇥ again to cycle · any key to commit",
            ),
            row(names),
            row(underlines),
            row(models),
        ])
