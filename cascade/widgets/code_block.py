"""Syntax-highlighted code container with box-drawing border.

Language label (accent color) top-left, "copy" top-right.
Colors are sourced from the canonical palette.
"""

from rich.syntax import Syntax
from rich.text import Text
from rich.panel import Panel
from textual.widgets import Static

from ..theme import PALETTE, get_provider_tint


class CodeBlock(Static):
    """Bordered code block with syntax highlighting and line numbers."""

    DEFAULT_CSS = """
    CodeBlock {
        height: auto;
        width: 100%;
        /* No vertical margin: the model already emits a blank line either
           side of a fence, so a margin here bought a second empty row above
           and below every block. The block's first and last rows are ledger
           rows and space themselves. */
        margin: 0;
    }
    """

    def __init__(
        self,
        code: str,
        language: str = "text",
        provider: str = "kimi",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._code = code
        self._language = language
        self._provider = provider

    def render(self) -> Panel | Text:
        try:
            accent = get_provider_tint(self._provider)

            syntax = Syntax(
                self._code or "",
                self._language or "text",
                theme="native",
                line_numbers=True,
                word_wrap=False,
                background_color=PALETTE.surface,
            )

            title = Text()
            title.append(f" {(self._language or 'text').upper()} ", style=f"bold {accent}")

            return Panel(
                syntax,
                title=title,
                title_align="left",
                border_style=PALETTE.edge,
                style=f"on {PALETTE.surface}",
                padding=(0, 1),
                expand=True,
            )
        except Exception:
            return Text(self._code or "")
