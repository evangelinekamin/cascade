"""A denied tool call tells the model what IS allowed.

From a real deepseek run: the model tried `python3 -c "..."`, got "opaque
shell (inline interpreter code)", retried variations, and burned the
three-denial budget until the turn aborted with "denial limit reached".
It was never told the permitted alternative -- write a file, run the file.
"""

import json

from cascade.tools.executor import ToolExecutor
from cascade.tools.permissions import PermissionEngine, remedy_for_rule
from cascade.tools.schema import ToolDef


def _echo(command: str = "") -> str:
    return f"ran {command}"


def _executor(posture: str = "auto") -> ToolExecutor:
    tools = {
        "run_command": ToolDef(
            name="run_command",
            description="Run a shell command.",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            handler=lambda command="": _echo(command),
        ),
    }
    engine = PermissionEngine(posture=posture)
    return ToolExecutor(tools, permissions=engine)


def _error_of(result: str) -> str:
    return json.loads(result).get("error", "")


def test_remedy_table_covers_the_blocking_rules():
    assert "write_file" in remedy_for_rule("opaque-shell")
    assert remedy_for_rule("workspace")
    assert remedy_for_rule("never-auto")
    assert remedy_for_rule("some-unknown-rule") == ""


def test_inline_interpreter_denial_names_the_alternative():
    executor = _executor()
    result = executor.execute(
        "run_command", {"command": 'python3 -c "import os; print(os.getcwd())"'}
    )
    error = _error_of(result)
    assert "not permitted" in error
    # The actionable part: what to do instead.
    assert "write_file" in error
    assert "python3 script.py" in error


def test_a_transparent_command_is_unaffected():
    executor = _executor()
    result = executor.execute("run_command", {"command": "pytest -q"})
    assert "not permitted" not in result


def test_remedy_appears_before_the_denial_budget_is_spent():
    # The model must learn the rule on denial #1, not after the turn aborts.
    executor = _executor()
    first = _error_of(
        executor.execute("run_command", {"command": 'python3 -c "print(1)"'})
    )
    assert "write_file" in first
