"""Slash command autocomplete menu.

Shows matching commands as the user types `/` followed by characters.
Mounted by the screen in the document flow directly above the input frame:
opening it shrinks the 1fr transcript, so it can never be clipped by other
chrome or hide beneath it.
"""

from rich.text import Text
from textual.widget import Widget
from textual.widgets import Static

from ..theme import PALETTE
from ..commands import CommandDef
from ..ui.grid import fit
from ..ui.ledger import fields


class CommandSuggestion(Static):
    """A single suggestion row in the autocomplete dropdown."""

    DEFAULT_CSS = f"""
    CommandSuggestion {{
        height: 1;
        width: 100%;
        /* No padding: the row seats itself on the ledger columns in render(),
           the way every other row on this screen does. A literal one-cell
           inset put the menu two columns left of the composer it annotates. */
        padding: 0;
    }}
    CommandSuggestion.selected {{
        background: {PALETTE.edge};
    }}
    """

    def __init__(self, cmd: CommandDef, selected: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self._cmd = cmd
        if selected:
            self.add_class("selected")

    def render(self) -> Text:
        width = max(1, self.size.width or 80)
        grid = fit(width)
        # The selection marker is the composer's provider tint column: last
        # cell of the gutter, so the command name lands on the prose column.
        marker = Text(
            "\u258c" if self.has_class("selected") else " ",
            style=f"bold {PALETTE.accent}",
        )
        body = Text()
        body.append(f"/{self._cmd.name}", style=f"bold {PALETTE.bright}")
        body.append("  ")
        body.append(self._cmd.description, style=PALETTE.faint)
        return fields([
            (marker, grid.gutter, None, "right"),
            ("", grid.spine, None, "left"),
            (body, grid.prose, None, "left"),
        ], fill=width)


class AutocompleteDropdown(Widget):
    """Menu of matching slash commands, shown while a command is partial."""

    DEFAULT_CSS = f"""
    AutocompleteDropdown {{
        height: auto;
        max-height: 10;
        width: 100%;
        background: {PALETTE.surface};
        padding: 0;
        display: none;
    }}
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._suggestions: list[CommandDef] = []
        self._selected_idx: int = 0

    def show(self, suggestions: list[CommandDef]) -> None:
        """Show the dropdown with the given suggestions."""
        self._suggestions = suggestions
        self._selected_idx = 0
        if suggestions:
            self.display = True
        else:
            self.display = False
        self._rebuild()

    def hide(self) -> None:
        """Hide the dropdown."""
        self.display = False
        self._suggestions = []
        self._selected_idx = 0

    @property
    def visible(self) -> bool:
        return self.display is True or self.display is None

    @property
    def selected_command(self) -> str | None:
        """Return the currently selected command name, or None."""
        if self._suggestions and 0 <= self._selected_idx < len(self._suggestions):
            return self._suggestions[self._selected_idx].name
        return None

    def move_selection(self, delta: int) -> None:
        """Move the selected index up/down."""
        if not self._suggestions:
            return
        self._selected_idx = (self._selected_idx + delta) % len(self._suggestions)
        self._rebuild()

    def _rebuild(self) -> None:
        """Rebuild the suggestion widgets."""
        self.remove_children()
        for i, cmd in enumerate(self._suggestions):
            row = CommandSuggestion(cmd, selected=(i == self._selected_idx))
            self.mount(row)
