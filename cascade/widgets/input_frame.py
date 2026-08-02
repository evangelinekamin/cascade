"""Borderless composer, staged mode switcher, and slash autocomplete."""

from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.dom import NoScreen
from textual.message import Message
from textual.widget import Widget
from textual.app import ComposeResult
from textual.widgets import Static, Label, TextArea
from textual.reactive import reactive

from ..theme import MODE_CYCLE, MODES, PALETTE, get_provider_tint
from ..commands import get_matching_commands
from ..ui.ledger import fields, section_rule, stack
from .autocomplete import AutocompleteDropdown


class ChatTextArea(TextArea):
    """Auto-growing multiline prompt composer.

    - Enter submits (posts ``ChatTextArea.Submitted``).
    - shift+enter (modern terminals) or ctrl+j inserts a newline.
    - Pasted text is inserted verbatim and stays fully editable -- no
      opaque ``[pasted N chars]`` placeholder.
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

    BINDINGS = [
        Binding("shift+enter", "newline", "Newline", show=False),
        Binding("ctrl+j", "newline", "Newline", show=False),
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

        # The mode strip commits on any key except a further shift+tab. The
        # focused composer consumes most keys before they can bubble to the
        # screen, so the commit MUST happen here -- synchronously, before the
        # key does its normal work, so an Enter submit runs in the new mode.
        if key != "shift+tab":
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
            elif key in ("tab", "enter"):
                # Accept the highlighted completion rather than submitting a
                # partial slash command. The dropdown is only open while the
                # command is still partial/ambiguous (it auto-hides once the
                # full command is typed), so Enter-accepts is unambiguous here.
                selected = dropdown.selected_command
                if selected:
                    self.load_text(f"/{selected} ")
                    self.move_cursor(self.document.end)
                dropdown.hide()
            else:  # escape
                dropdown.hide()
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
    mode: reactive[str] = reactive("design")
    def __init__(
        self,
        active_provider: str = "kimi",
        mode: str = "design",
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
        # Only a single-line command line triggers autocomplete.
        if value.startswith("/") and "\n" not in value:
            matches = get_matching_commands(value[1:])
            if matches and value != f"/{matches[0].name}":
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
    """Hairline that ties the composer back to the transcript gutter."""

    DEFAULT_CSS = """
    ComposerRule {
        height: 1;
        width: 100%;
    }
    """

    def render(self) -> Text:
        width = max(1, self.size.width or 80)
        accent = min(9, width)
        out = Text("─" * accent, style=PALETTE.accent)
        out.append("─" * max(0, width - accent), style=PALETTE.rule)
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
    FramedInput #provider_tint {{
        width: 2;
        min-width: 2;
        max-width: 2;
        height: 1;
    }}
    FramedInput #prompt_char {{
        width: 2;
        min-width: 2;
        max-width: 2;
        height: 1;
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

    def on_resize(self, event: events.Resize) -> None:
        """Drop the keycap hints on narrow panes; they are never load-bearing."""
        try:
            self.query_one("#composer_hints").display = event.size.width >= 80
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
        mode: str = "design",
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
        field_width = max(12, min(16, (width - 4) // columns))
        available = set(self._providers) if self._providers else {
            MODES[name]["provider"] for name in MODE_CYCLE
        }

        names: list[Text] = []
        underlines: list[Text] = []
        models: list[Text] = []
        for name in MODE_CYCLE[:columns]:
            binding = MODES[name]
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
            values = [("", 4, None, "left")]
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
