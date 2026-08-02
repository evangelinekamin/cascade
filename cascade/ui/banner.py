"""The compact Cascade wordmarks used on the project boot surface."""

from rich.text import Text

from ..theme import PALETTE


def render_banner(
    word: str = "cascade",
    indent: int = 2,
    *,
    version: str = "0.3.0",
    first_launch: bool = True,
    reveal_rows: int = 3,
) -> Text:
    """Render the stepping first-launch mark or the one-line ready mark."""
    del word
    result = Text()
    prefix = " " * max(0, indent)
    if not first_launch:
        result.append(prefix + "▚ ", style=PALETTE.accent)
        result.append("cascade", style=f"bold {PALETTE.bright}")
        result.append(f" {version} · ready", style=PALETTE.faint)
        return result

    rows: list[Text] = []
    rows.append(Text(prefix + "▁" * 10, style=PALETTE.faint))
    rows.append(Text(prefix + " " * 4 + "▁" * 10, style=PALETTE.text_dim))
    final = Text(prefix + " " * 8 + "▁" * 10 + "   ", style=PALETTE.accent)
    final.append("cascade", style=f"bold {PALETTE.bright}")
    final.append(f"  {version}", style=PALETTE.faint)
    rows.append(final)
    visible = rows[-max(1, min(3, reveal_rows)):]
    for index, row in enumerate(visible):
        if index:
            result.append("\n")
        result.append_text(row)
    return result
