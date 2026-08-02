"""Rich rendering shared by Cascade's non-Textual command surfaces."""

from __future__ import annotations

import sys
from typing import Iterator

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from ..theme import PALETTE, get_provider_tint


console = Console()


def render_header(title: str, subtitle: str = "") -> None:
    header = Text(title, style=f"bold {PALETTE.bright}")
    if subtitle:
        header.append(f"\n{subtitle}", style=PALETTE.text_dim)
    console.print(
        Panel(
            header,
            border_style=PALETTE.rule,
            padding=(1, 2),
            expand=False,
        )
    )


def render_footer(text: str, provider: str = "") -> None:
    footer = Text(text, style=PALETTE.text_dim)
    if provider:
        footer.append(" · ", style=PALETTE.faint)
        footer.append(provider, style=get_provider_tint(provider))
    console.print(footer)


def render_divider() -> None:
    console.print(Text("─" * 80, style=PALETTE.rule))


def _print_provider_header(provider: str) -> None:
    if not provider:
        return
    header = Text()
    header.append("▌", style=get_provider_tint(provider))
    header.append(f" {provider}", style=PALETTE.text_dim)
    console.print(header)


def render_response(
    text: str,
    provider: str = "",
    thinking: str = "",
    language: str = "text",
) -> None:
    """Render a complete response with a provider identity marker."""
    del language
    if thinking:
        think_line = Text("⏵ ", style=PALETTE.accent)
        think_line.append(thinking[:200], style=PALETTE.text_dim)
        console.print(think_line)
    _print_provider_header(provider)
    console.print(Text(text, style=PALETTE.text))


def stream_response(stream_iter: Iterator[str], provider: str = "") -> str:
    """Stream chunks to stdout as they arrive; return the full text."""
    _print_provider_header(provider)
    full_text = ""
    for chunk in stream_iter:
        full_text += chunk
        sys.stdout.write(chunk)
        sys.stdout.flush()
    if not full_text.endswith("\n"):
        sys.stdout.write("\n")
        sys.stdout.flush()
    return full_text


def render_error(text: str) -> None:
    err = Text("err ", style=f"bold {PALETTE.err}")
    err.append("│ ", style=PALETTE.rule)
    err.append(text, style=PALETTE.err)
    console.print(err)


def render_comparison(results: list[dict]) -> None:
    for result in results:
        _print_provider_header(result.get("provider", "unknown"))
        console.print(Text(result.get("response", ""), style=PALETTE.text))
        console.print()


def render_thinking(text: str) -> None:
    row = Text("⏵ ", style=PALETTE.accent)
    row.append(text, style=PALETTE.text_dim)
    console.print(row)
