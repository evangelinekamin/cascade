"""Compact widget showing a completed tool call in the chat history."""

import textwrap
from pathlib import PurePosixPath

from rich.text import Text
from textual.containers import Vertical
from textual.widget import Widget
from textual.app import ComposeResult
from textual.widgets import Static

from ..theme import PALETTE
from ..tools.permissions import Denial, denial_from_error
from ..ui.grid import fit
from ..ui.ledger import fields, ledger_row

# Tools whose calls read better as a rendered file block than a one-liner.
_WRITE_TOOLS = ("write_file", "append_file")
_EDIT_TOOLS = ("replace_in_file",)

# Map common file extensions to Rich Syntax lexer names.
_LEXERS = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx",
    ".jsx": "jsx", ".rs": "rust", ".go": "go", ".java": "java", ".c": "c",
    ".cpp": "cpp", ".h": "c", ".rb": "ruby", ".sh": "bash", ".css": "css",
    ".html": "html", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".md": "markdown", ".sql": "sql",
}


def _lexer_for(path: str) -> str:
    return _LEXERS.get(PurePosixPath(path).suffix.lower(), "text")


def unwrap_result(tool_output: str) -> tuple[str, bool]:
    """Return ``(human text, failed)`` for a raw tool result.

    The executor hands back ``{"result": <value>}`` or ``{"error": "..."}`` as
    JSON. Rendering that envelope verbatim is what produced rows reading
    ``{"result": "Exit cod…`` -- and it also broke every downstream summary,
    since the whole payload is a single line (so a 200-line file read counted
    as "1 line") and an ``{"error": ...}`` envelope never matched a
    startswith("error") failure check.
    """
    text = (tool_output or "").strip()
    if not text.startswith("{"):
        return text, text.lower().startswith(("error", "no change"))
    import json

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text, text.lower().startswith(("error", "no change"))
    if not isinstance(payload, dict):
        return text, False
    if "error" in payload:
        return str(payload["error"]), True
    if "result" not in payload:
        return text, False
    value = payload["result"]
    if isinstance(value, str):
        return value, value.strip().lower().startswith(("error", "no change"))
    if isinstance(value, list):
        return "\n".join(str(item) for item in value), False
    return str(value), False


def _is_failure(tool_output: str) -> bool:
    """A tool result signals failure so it is never buried in a collapsed box."""
    return unwrap_result(tool_output)[1]


def _denial(tool_output: str) -> Denial | None:
    """The permission engine's own decision for a blocked call, or None.

    Read from the executor's ``{"error": ...}`` envelope and parsed by the
    engine, never by looking for the word "denied" in a payload: a tool that
    legitimately prints that word produced a result, not a refusal, and drawing
    it as one is how a real denial stops being believable.
    """
    text = (tool_output or "").strip()
    if not text.startswith("{"):
        return None
    import json

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict) or "error" not in payload:
        return None
    return denial_from_error(str(payload["error"]))


def render_tool_widget(tool_name: str, tool_input: dict, tool_output: str):
    """Pick the richest widget for a completed tool call.

    File writes render as a WriteBlock (syntax-highlighted content), edits
    as a DiffBlock (old vs new), everything else as the compact one-liner.
    A failed call always falls back to the one-liner so the error shows.
    """
    from .diff_block import DiffBlock, WriteBlock

    failed = _is_failure(tool_output)
    path = tool_input.get("path") or tool_input.get("file_path") or ""

    if not failed and tool_name in _WRITE_TOOLS and isinstance(path, str) and path:
        content = tool_input.get("content", "")
        if isinstance(content, str):
            return WriteBlock(path, content, language=_lexer_for(path))

    if not failed and tool_name in _EDIT_TOOLS and isinstance(path, str) and path:
        old = tool_input.get("old_string", "")
        new = tool_input.get("new_string", "")
        if isinstance(old, str) and isinstance(new, str):
            diff_lines = _line_diff(old, new)
            changed = sum(1 for _, op, _ in diff_lines if op in ("+", "-"))
            return DiffBlock(path, diff_lines, lines_changed=changed)

    return ToolCallWidget(tool_name, tool_input, tool_output)


def _line_diff(old: str, new: str) -> list[tuple[int, str, str]]:
    """A simple line-level diff for a surgical edit, using difflib."""
    import difflib

    old_lines = old.splitlines() or [""]
    new_lines = new.splitlines() or [""]
    out: list[tuple[int, str, str]] = []
    ln = 1
    for line in difflib.Differ().compare(old_lines, new_lines):
        tag, text = line[:2], line[2:]
        if tag == "- ":
            out.append((ln, "-", text))
        elif tag == "+ ":
            out.append((ln, "+", text))
            ln += 1
        elif tag == "  ":
            out.append((ln, " ", text))
            ln += 1
        # "? " hint lines are skipped
    return out


class ToolCallWidget(Widget):
    """A single tool-call row: gutter label + tool body."""

    DEFAULT_CSS = """
    ToolCallWidget {
        height: auto;
        width: 100%;
        padding: 0 0 0 0;
        layout: horizontal;
    }
    """

    def __init__(
        self,
        tool_name: str,
        tool_input: dict,
        tool_output: str,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._tool_name = tool_name
        self._tool_input = tool_input
        self._tool_output = tool_output

    def compose(self) -> ComposeResult:
        yield _ToolGutter()
        yield _ToolBody(self._tool_name, self._tool_input, self._tool_output)


class _ToolGutter(Static):
    """Fixed-width gutter showing 'tool' in dim text."""

    DEFAULT_CSS = """
    _ToolGutter {
        width: 10;
        min-width: 10;
        max-width: 10;
        height: auto;
        text-align: right;
        padding-right: 1;
    }
    """

    def render(self) -> Text:
        return Text(f"{'tool':>8}", style=PALETTE.text_dim)


class _ToolBody(Static):
    """Tool name + truncated args + truncated result."""

    DEFAULT_CSS = """
    _ToolBody {
        width: 1fr;
        height: auto;
        padding-left: 1;
    }
    """

    def __init__(
        self, tool_name: str, tool_input: dict, tool_output: str, **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._tool_name = tool_name
        self._tool_input = tool_input
        self._tool_output = tool_output

    def render(self) -> Text:
        t = Text()
        t.append(self._tool_name, style=f"bold {PALETTE.warn}")

        # Truncated args
        args_str = ""
        if self._tool_input:
            import json
            try:
                args_str = json.dumps(self._tool_input, ensure_ascii=False)
            except Exception:
                args_str = str(self._tool_input)
        if args_str:
            if len(args_str) > 80:
                args_str = args_str[:77] + "..."
            t.append(f" {args_str}", style=PALETTE.text_dim)

        # Truncated result
        result = self._tool_output.strip()
        if result:
            if len(result) > 120:
                result = result[:117] + "..."
            result_oneline = result.replace("\n", " ")
            t.append(" -> ", style=PALETTE.text_dim)
            t.append(result_oneline, style=PALETTE.text_dim)

        return t


# ---------------------------------------------------------------------------
# Codex-style tool-activity compaction
#
# A run of consecutive tool calls collapses into a single bounded box that
# scrolls WITHIN itself, so a 30-call turn occupies a small fixed region
# instead of pages of transcript. Full results already live in the model
# context and on disk, so each row is intentionally just name + key arg +
# short status. File writes/edits and failed calls break out of the box so a
# change is never hidden and an error is never buried.
# ---------------------------------------------------------------------------

# Which argument identifies a call depends on the verb, so the order is per
# verb rather than global. One global order put "path" ahead of "pattern", so
# every grep row named the haystack and dropped the needle -- the row said
# "grep cascade 3 hits" when what the reader needs to recognize the call is
# what was searched for (Universal Principles, Recognition over Recall p.17).
_ARG_KEYS_BY_VERB: dict[str, tuple[str, ...]] = {
    "grep": ("pattern", "query", "regex", "path", "file_path"),
    # A glob has the same shape as a grep: the pattern is the needle and the
    # path is only where it was looked for.
    "glob": ("pattern", "query", "path", "file_path"),
    "fetch": ("url", "query", "path"),
    "bash": ("command", "cmd", "script"),
}

# The fallback for verbs whose subject is a file, and for unknown tools.
_ARG_KEYS = ("path", "file_path", "command", "cmd", "pattern", "query", "url")

# Trailing widgets that are not settled content, skipped when deciding whether
# the previous row is an open activity log to continue.
_TRANSIENT = frozenset(
    {"ThinkingIndicator", "StreamMessage", "_ProseBody",
     "AutocompleteDropdown", "OverflowIndicator"}
)


def _clip(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…" if limit > 1 else "…"


def _key_arg(tool_input: dict, verb: str = "") -> str:
    """The single most identifying argument of a call, given its verb."""
    if not isinstance(tool_input, dict):
        return ""
    for key in _ARG_KEYS_BY_VERB.get(verb, _ARG_KEYS):
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            return _clip(value, 56)
    for value in tool_input.values():
        if isinstance(value, str) and value:
            return _clip(value, 56)
    return ""


class _ToolActivityRow(Static):
    """One aligned ledger row in a tool activity table."""

    DEFAULT_CSS = """
    _ToolActivityRow {
        height: auto;
        width: 100%;
    }
    """

    def __init__(
        self,
        tool_name: str,
        tool_input: dict,
        tool_output: str,
        *,
        index: int = 0,
        owner: "ToolActivityLog | None" = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._tool_name = tool_name
        self._tool_input = tool_input
        self._tool_output = tool_output
        self._index = index
        self._owner = owner

    def render(self) -> Text:
        width = max(1, self.size.width or 140)
        grid = fit(width)
        denial = _denial(self._tool_output)
        if denial is not None:
            return self._render_denial(width, grid, denial)
        failed = _is_failure(self._tool_output)
        verb = _display_verb(self._tool_name)
        target = _key_arg(self._tool_input, verb)
        result = _result_summary(verb, self._tool_input, self._tool_output, failed)
        duration = _duration(self._tool_input)

        duration_w = 22 if width >= 100 else 0
        result_w = 22 if grid.prose >= 66 else 0
        verb_w = min(8, grid.prose)
        target_w = max(0, grid.prose - verb_w - result_w - duration_w)
        # Clip each cell one cell short of its column so a full-width value
        # keeps a visible gap: without it "list_files" ran straight into its
        # path and a path ran straight into "1 line".
        prose = fields([
            (_clip(verb, verb_w - 1), verb_w,
             PALETTE.warn if verb in {"edit", "write"} else PALETTE.text_dim, "left"),
            (_clip(target, target_w - 1), target_w,
             PALETTE.bright if verb in {"edit", "write"} else PALETTE.text, "left"),
            (_clip(result, result_w - 1), result_w,
             PALETTE.err if failed else _result_style(result), "left"),
            # Right-aligned: a column of numerals is only comparable when
            # the digits line up on their last place (Hochuli pp.19-22).
            (duration, duration_w, PALETTE.text_dim, "right"),
        ], fill=grid.prose)
        count = self._owner.count if self._owner is not None else 1
        row = ledger_row(
            width,
            who=(
                f"{count} tool{'s' if count != 1 else ''}"
                if self._index == 0 else ""
            ),
            prose=prose,
            who_style=PALETTE.muted,
        )
        if failed:
            row.append("\n")
            row.append_text(ledger_row(
                width,
                prose=_diagnostic(self._tool_output),
                prose_style=PALETTE.err,
            ))
        return row

    def _render_denial(self, width: int, grid, denial: Denial) -> Text:
        """A blocked call as a row of the same table, not a decoration.

        The state word carries the meaning on its own -- colour alone would
        leave the row indistinguishable to a reader who cannot see the err
        tier (WCAG SC 1.4.1). Below it, the gate's own reason and the action
        that lifts it: a safeguard owes both (Universal Principles,
        Forgiveness pp.64-66).
        """
        duration_w = 22 if width >= 100 else 0
        rule_w = 22 if grid.prose >= 66 else 0
        state_w = min(8, grid.prose)
        target_w = max(0, grid.prose - state_w - rule_w - duration_w)
        target = " ".join(
            part for part in (denial.tool, _key_arg(self._tool_input)) if part
        )
        prose = fields([
            ("blocked", state_w, PALETTE.err, "left"),
            (_clip(target, target_w - 1), target_w, PALETTE.text, "left"),
            (_clip(f"rule {denial.rule}", rule_w - 1), rule_w,
             PALETTE.muted, "left"),
            ("", duration_w, PALETTE.text_dim, "right"),
        ], fill=grid.prose)
        count = self._owner.count if self._owner is not None else 1
        row = ledger_row(
            width,
            who=(
                f"{count} tool{'s' if count != 1 else ''}"
                if self._index == 0 else ""
            ),
            prose=prose,
            who_style=PALETTE.muted,
        )
        detail = [denial.reason] if rule_w else [f"rule {denial.rule}", denial.reason]
        if denial.remedy:
            detail.append(denial.remedy)
        # Wrapped, not clipped: a remedy cut off mid-word is not a remedy, and
        # clipping lost it entirely on an ordinary terminal. A denial is the
        # one row that has earned a second line.
        for line in textwrap.wrap(" · ".join(detail), max(1, grid.prose)) or [""]:
            row.append("\n")
            row.append_text(ledger_row(
                width,
                prose=line,
                prose_style=PALETTE.text_dim,
            ))
        return row


def _display_verb(tool_name: str) -> str:
    lowered = tool_name.lower()
    if "grep" in lowered or "search" in lowered:
        return "grep"
    if lowered in {"str_replace", "replace_in_file", "edit_file", "apply_patch"}:
        return "edit"
    if lowered in {"write_file", "append_file"}:
        return "write"
    if "command" in lowered or lowered in {"bash", "exec", "shell"}:
        return "bash"
    if "read" in lowered:
        return "read"
    if "list" in lowered:
        return "list"
    if "fetch" in lowered:
        return "fetch"
    # A hard cut here produced "list_fil" jammed against the target column;
    # strip the noise suffix instead, then let the column ellipsize.
    return lowered.removesuffix("_files").removesuffix("_file")


def _result_summary(verb: str, tool_input: dict, output: str, failed: bool) -> str:
    """A short human summary of a call's outcome -- never raw JSON."""
    if failed:
        return "failed"
    stripped = unwrap_result(output)[0].strip()
    if verb in {"read", "list"}:
        count = len([line for line in stripped.splitlines() if line.strip()])
        if verb == "list":
            return f"{count} {'entry' if count == 1 else 'entries'}"
        return f"{count} line{'s' if count != 1 else ''}"
    if verb == "grep":
        count = len([line for line in stripped.splitlines() if line.strip()])
        return f"{count} hit{'s' if count != 1 else ''}"
    if verb == "write":
        count = len(str(tool_input.get("content", "")).splitlines())
        return f"{count} line{'s' if count != 1 else ''}"
    if verb == "edit":
        removed = len(str(tool_input.get("old_string", "")).splitlines())
        added = len(str(tool_input.get("new_string", "")).splitlines())
        return f"+{added} −{removed}"
    if verb == "bash":
        return _shell_summary(stripped)
    return _clip(stripped.splitlines()[0] if stripped else "ok", 21)


def _shell_summary(output: str) -> str:
    """Summarize command output: the test/lint verdict if there is one."""
    import re

    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return "ok"
    for line in reversed(lines):
        verdict = re.search(
            r"(\d+ passed(?:, \d+ failed)?|\d+ failed|"
            r"\d+ errors?|\d+ warnings?|All checks passed)",
            line,
        )
        if verdict:
            return _clip(verdict.group(1), 21)
    exit_code = re.search(r"[Ee]xit code[: ]+(\d+)", lines[0])
    if exit_code:
        code = exit_code.group(1)
        return "ok" if code == "0" else f"exit {code}"
    return _clip(lines[-1], 21)


def _result_style(result: str) -> str:
    lowered = result.lower()
    if any(word in lowered for word in ("passed", "ok", "wrote", "created")):
        return PALETTE.ok
    if any(word in lowered for word in ("issue", "warn", "failed", "error")):
        return PALETTE.err
    return PALETTE.text_dim


def _duration(tool_input: dict) -> str:
    raw = tool_input.get("_duration_ms") or tool_input.get("duration_ms")
    if not isinstance(raw, (int, float)):
        return ""
    return f"{raw / 1000:.1f}s" if raw >= 1000 else f"{raw:.0f}ms"


def _diagnostic(output: str) -> str:
    """The one useful line of a failure, printed under the row."""
    lines = [
        line.strip()
        for line in unwrap_result(output)[0].splitlines()
        if line.strip()
    ]
    for line in lines:
        if any(word in line.lower() for word in ("error", "failed", "exception", "denied")):
            return _clip(line, 94)
    return _clip(lines[0], 94) if lines else "tool failed"


class ToolActivityLog(Vertical):
    """A visible table capped at twelve consecutive tool calls."""

    DEFAULT_CSS = f"""
    ToolActivityLog {{
        height: auto;
        width: 100%;
        margin: 0;
        padding: 0;
        border: none;
        background: {PALETTE.bg};
        overflow-y: hidden;
        overflow-x: hidden;
    }}
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._pending: list[Static] = []
        self._count = 0
        self._hidden = 0

    @property
    def count(self) -> int:
        return self._count

    def add_row(self, tool_name: str, tool_input: dict, tool_output: str) -> None:
        self._count += 1
        # A denial is the one row a reader cannot afford to lose to the fold:
        # folded away, a blocked action is indistinguishable from one that
        # simply did nothing. It is shown past the cap and left out of the
        # hidden tally, which keeps counting the plain calls it stands for.
        if self._count > 12 and _denial(tool_output) is None:
            self._hidden += 1
            try:
                self.query_one(_ToolOverflow).set_count(self._hidden)
            except Exception:
                footer = _ToolOverflow(self._hidden)
                if self.is_mounted:
                    self.mount(footer)
                else:
                    self._pending.append(footer)
            for child in self.query(_ToolActivityRow):
                child.refresh()
            return
        row = _ToolActivityRow(
            tool_name,
            tool_input,
            tool_output,
            index=self._count - 1,
            owner=self,
        )
        if self.is_mounted:
            # A denial exempted from the cap still belongs above the fold
            # marker: "N more" means everything folded, below the rows shown.
            footers = self.query(_ToolOverflow)
            if footers:
                self.mount(row, before=footers.first())
            else:
                self.mount(row)
        else:
            self._pending.append(row)
        for child in self.query(_ToolActivityRow):
            child.refresh()

    def on_mount(self) -> None:
        if self._pending:
            self.mount(*self._pending)
            self._pending = []


class _ToolOverflow(Static):
    DEFAULT_CSS = """
    _ToolOverflow {
        height: 1;
        width: 100%;
    }
    """

    def __init__(self, count: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._count = count

    def set_count(self, count: int) -> None:
        self._count = count
        self.refresh()

    def render(self) -> Text:
        # The leader is ink and the count is data: they are not the same tier.
        # Built span-by-span: a base style would tint the whole row ghost.
        prose = Text()
        prose.append("┄ ", style=PALETTE.ghost)
        prose.append(f"{self._count} more", style=PALETTE.muted)
        return ledger_row(max(1, self.size.width or 140), prose=prose)


def _trailing_log(chat: Widget) -> ToolActivityLog | None:
    """The open activity log to continue, or None if the run was broken.

    A settled write/edit block, message, or standalone error since the last
    log ends the run, so the next plain call opens a fresh box.
    """
    for child in reversed(list(chat.children)):
        if type(child).__name__ in _TRANSIENT:
            continue
        return child if isinstance(child, ToolActivityLog) else None
    return None


def append_tool_activity(
    chat: Widget, tool_name: str, tool_input: dict, tool_output: str,
) -> Widget:
    """Mount a completed call in the visible table or a rich edit/write block.

    Failures stay in the table and gain a diagnostic line directly beneath the
    aligned row, so an error remains obvious without dumping all of stderr.
    """
    widget = render_tool_widget(tool_name, tool_input, tool_output)
    if isinstance(widget, ToolCallWidget):
        log = _trailing_log(chat)
        if log is None:
            log = ToolActivityLog()
            chat.mount(log)
        log.add_row(tool_name, tool_input, tool_output)
        return log
    chat.mount(widget)
    return widget
