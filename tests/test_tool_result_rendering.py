"""Tool rows summarize results; they never show the raw JSON envelope.

Every case here is from a real deepseek run in ~/projects/amina-form that
rendered as `{"result": "Exit cod…`, counted a 212-line file as "1 line",
jammed `list_fil` into its path, and -- worst -- showed a FAILED git command
as ordinary text, because the failure check never matched the real
`{"error": ...}` envelope.
"""

import json

import pytest
from rich.console import Console
from textual.geometry import Size
from unittest.mock import patch

from cascade.widgets.tool_call import (
    ToolActivityLog,
    _is_failure,
    _ToolActivityRow,
    unwrap_result,
)


def _render(name, tool_input, output, *, width=140, index=0, count=1) -> str:
    log = ToolActivityLog()
    log._count = count
    row = _ToolActivityRow(name, tool_input, output, index=index, owner=log)
    console = Console(width=width)
    with patch.object(_ToolActivityRow, "size", Size(width, 1)):
        with console.capture() as cap:
            console.print(row.render(), markup=False, highlight=False)
    return cap.get()


# ---------------------------------------------------------------------------
# Envelope unwrapping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("payload,expected,failed", [
    (json.dumps({"result": "hello"}), "hello", False),
    (json.dumps({"result": ["a", "b"]}), "a\nb", False),
    (json.dumps({"error": "boom"}), "boom", True),
    (json.dumps({"result": "Error: nope"}), "Error: nope", True),
    ("plain text", "plain text", False),
    ("{not json", "{not json", False),
])
def test_unwrap_result(payload, expected, failed):
    assert unwrap_result(payload) == (expected, failed)


def test_error_envelope_is_detected_as_failure():
    # The regression: this used to read as a normal, successful row.
    assert _is_failure(json.dumps({"error": "Exit code 128: fatal"})) is True


# ---------------------------------------------------------------------------
# Row rendering
# ---------------------------------------------------------------------------

def test_no_raw_json_envelope_reaches_the_row():
    out = _render(
        "run_command",
        {"command": "pytest -q"},
        json.dumps({"result": "Exit code: 0\n14 passed, 2 warnings"}),
    )
    assert '{"result"' not in out
    assert "14 passed" in out


def test_read_counts_real_lines_not_the_json_envelope():
    out = _render(
        "read_file",
        {"path": "/proj/ingest.py"},
        json.dumps({"result": "line\n" * 212}),
    )
    assert "212 lines" in out
    assert "1 line " not in out


def test_verb_never_collides_with_its_target():
    out = _render(
        "list_files", {"path": "/home/eve/Projects/rp-model/tests"},
        json.dumps({"result": ["a.py", "b.py", "c.py"]}),
    )
    assert "list_fil/home" not in out
    assert "list " in out
    assert "3 entries" in out


def test_target_never_collides_with_its_result():
    # A path exactly as long as its column used to touch the result text.
    out = _render(
        "read_file",
        {"path": "/home/eve/Projects/rp-model/donate/ingest_pipeline.py"},
        json.dumps({"result": "x\n" * 40}),
    )
    assert ".py40 lines" not in out
    assert "40 lines" in out


def test_failed_command_shows_diagnostic_line_beneath_the_row():
    out = _render(
        "run_command",
        {"command": "git status"},
        json.dumps({"error": "Exit code 128: fatal: not a git repository"}),
    )
    assert "failed" in out
    assert "not a git repository" in out


def test_singular_gutter_label_for_a_single_call():
    out = _render(
        "read_file", {"path": "a.py"}, json.dumps({"result": "x"}), count=1,
    )
    assert "1 tool " in out or out.lstrip().startswith("1 tool")
    assert "1 tools" not in out
