"""A turn is an ordered list of parts, and nothing in it is silently dropped."""

from cascade.transcript import (
    MAX_PARTS,
    PART_TEXT,
    PART_TOOL,
    TOOL_OUTPUT_CAP,
    bound,
    from_json,
    narration,
    text_part,
    to_json,
    tool_part,
)


def test_text_part_carries_the_body():
    assert text_part("  hello  ") == {"kind": PART_TEXT, "text": "hello"}


def test_blank_text_yields_no_part():
    assert text_part("   \n ") == {}
    assert text_part("") == {}


def test_tool_part_records_name_input_and_output():
    part = tool_part("read_file", {"path": "a.py"}, "contents")
    assert part == {
        "kind": PART_TOOL,
        "tool": "read_file",
        "input": {"path": "a.py"},
        "output": "contents",
    }


def test_tool_output_is_capped_for_storage():
    part = tool_part("run", {}, "x" * (TOOL_OUTPUT_CAP + 5000))
    assert len(part["output"]) < TOOL_OUTPUT_CAP + 100
    assert part["output"].startswith("x" * 100)
    assert "truncated" in part["output"]


def test_non_dict_tool_input_is_still_storable():
    assert tool_part("run", "ls -la", "ok")["input"] == {"value": "ls -la"}


def test_narration_joins_every_text_part_in_order():
    parts = [
        text_part("First I read the parser."),
        tool_part("read_file", {"path": "formats.py"}, "..."),
        text_part("Now the rewritten index.ts:"),
        tool_part("write_file", {"path": "index.ts"}, "ok"),
        text_part("Done -- tests pass."),
    ]
    assert narration(parts) == (
        "First I read the parser.\n\n"
        "Now the rewritten index.ts:\n\n"
        "Done -- tests pass."
    )


def test_narration_of_a_tool_only_turn_is_empty():
    assert narration([tool_part("run", {}, "ok")]) == ""


def test_bound_keeps_a_normal_turn_whole():
    parts = [text_part(f"step {i}") for i in range(50)]
    assert bound(parts) == tuple(parts)


def test_bound_elides_the_middle_of_a_runaway_turn():
    parts = [text_part(f"step {i}") for i in range(MAX_PARTS + 200)]
    kept = bound(parts)
    assert len(kept) == MAX_PARTS
    # Both ends survive: the objective and the outcome.
    assert kept[0] == text_part("step 0")
    assert kept[-1] == text_part(f"step {MAX_PARTS + 199}")
    assert any("elided" in str(part.get("text", "")) for part in kept)


def test_bound_drops_empty_parts():
    assert bound([text_part("a"), {}, text_part("b")]) == (
        text_part("a"),
        text_part("b"),
    )


def test_round_trips_through_json():
    parts = (
        text_part("narration"),
        tool_part("run", {"command": "pytest"}, "5 passed"),
    )
    assert from_json(to_json(parts)) == parts


def test_malformed_storage_degrades_to_no_parts():
    assert from_json("not json") == ()
    assert from_json("") == ()
    assert from_json('{"kind": "text"}') == ()  # object, not a list
    assert from_json('[{"no": "kind"}, 7]') == ()


# -- the model-facing projection -------------------------------------------


def test_context_projection_names_the_tools_that_ran():
    from cascade.transcript import to_context

    parts = [
        text_part("Reading the parser."),
        tool_part("read_file", {"path": "donate/formats.py"}, "def parse(): ..."),
        tool_part("run_command", {"command": "npm test"}, "42 passing\n2 skipped"),
        text_part("Done."),
    ]
    rendered = to_context(parts)
    assert "Reading the parser." in rendered
    assert "[ran read_file(donate/formats.py) -> def parse(): ...]" in rendered
    assert "[ran run_command(npm test) -> 42 passing]" in rendered
    assert "Done." in rendered


def test_context_projection_keeps_prose_when_there_are_no_tools():
    from cascade.transcript import to_context

    assert to_context([text_part("just an answer")]) == "just an answer"


def test_context_projection_caps_the_tool_lines():
    from cascade.transcript import MAX_CONTEXT_TOOL_LINES, to_context

    parts = [tool_part("read_file", {"path": f"f{i}.py"}, "ok") for i in range(200)]
    rendered = to_context(parts)
    assert rendered.count("[ran ") == MAX_CONTEXT_TOOL_LINES
    assert f"and {200 - MAX_CONTEXT_TOOL_LINES} further tool calls" in rendered


def test_context_projection_summarizes_a_huge_result_to_one_line():
    from cascade.transcript import to_context

    huge = "\n".join(f"line {i}" for i in range(5000))
    rendered = to_context([tool_part("read_file", {"path": "big.py"}, huge)])
    assert rendered == "[ran read_file(big.py) -> line 0]"


def test_context_projection_falls_back_when_no_identifying_argument():
    from cascade.transcript import to_context

    assert to_context([tool_part("list_dir", {}, "3 entries")]) == (
        "[ran list_dir() -> 3 entries]"
    )
