"""Tests for the tool system: schema, executor, and reflection."""

import json
import threading
import time
from types import SimpleNamespace
from typing import Literal


from cascade.tools.schema import ToolError, callable_to_tool_def, _annotation_to_schema
from cascade.tools.executor import ToolExecutor, ConcurrentToolExecutor
from cascade.tools.reflection import (
    reflect,
    get_reflection_log,
    clear_reflection_log,
    ReflectionPlugin,
)


class TestAnnotationToSchema:
    """Tests for Python type -> JSON Schema conversion."""

    def test_str(self):
        assert _annotation_to_schema(str) == {"type": "string"}

    def test_int(self):
        assert _annotation_to_schema(int) == {"type": "integer"}

    def test_float(self):
        assert _annotation_to_schema(float) == {"type": "number"}

    def test_bool(self):
        assert _annotation_to_schema(bool) == {"type": "boolean"}

    def test_list(self):
        assert _annotation_to_schema(list) == {"type": "array"}

    def test_dict(self):
        assert _annotation_to_schema(dict) == {"type": "object"}

    def test_none_fallback(self):
        assert _annotation_to_schema(None) == {"type": "string"}

    def test_literal_becomes_enum(self):
        assert _annotation_to_schema(Literal["fast", "safe"]) == {
            "enum": ["fast", "safe"],
            "type": "string",
        }

    def test_pep604_optional_uses_inner_type(self):
        assert _annotation_to_schema(int | None) == {"type": "integer"}


class TestCallableToToolDef:
    """Tests for converting callables to ToolDef."""

    def test_basic_function(self):
        def greet(name: str) -> str:
            """Say hello."""
            return f"Hello, {name}!"

        td = callable_to_tool_def("greet", greet)
        assert td.name == "greet"
        assert td.description == "Say hello."
        assert td.parameters["properties"]["name"]["type"] == "string"
        assert "name" in td.parameters["required"]
        assert td.parameters["additionalProperties"] is False

    def test_multiple_params(self):
        def add(a: int, b: int) -> int:
            return a + b

        td = callable_to_tool_def("add", add, description="Add two numbers")
        assert "a" in td.parameters["properties"]
        assert "b" in td.parameters["properties"]
        assert td.parameters["properties"]["a"]["type"] == "integer"

    def test_optional_param(self):
        def maybe(name: str, greeting: str = "Hello") -> str:
            return f"{greeting}, {name}!"

        td = callable_to_tool_def("maybe", maybe)
        assert "name" in td.parameters["required"]
        assert "greeting" not in td.parameters.get("required", [])

    def test_no_annotations(self):
        def raw(x):
            return x

        td = callable_to_tool_def("raw", raw, description="fallback")
        assert td.parameters["properties"]["x"]["type"] == "string"

    def test_staticmethod_skips_self(self):
        class Foo:
            @staticmethod
            def bar(x: str) -> str:
                return x

        td = callable_to_tool_def("bar", Foo.bar)
        assert "self" not in td.parameters["properties"]
        assert "x" in td.parameters["properties"]

    def test_docstring_used_as_description(self):
        def helper(x: str) -> str:
            """A helpful function."""
            return x

        td = callable_to_tool_def("helper", helper)
        assert td.description == "A helpful function."

    def test_fallback_description(self):
        def nodoc(x: str) -> str:
            return x

        td = callable_to_tool_def("nodoc", nodoc, description="My fallback")
        assert td.description == "My fallback"

    def test_lambda(self):
        td = callable_to_tool_def("lam", lambda x: x, description="lambda test")
        assert td.name == "lam"


class TestToolExecutor:
    """Tests for ToolExecutor."""

    def _make_executor(self):
        def greet(name: str) -> str:
            return f"Hello, {name}!"

        def fail(x: str) -> str:
            raise ValueError("intentional error")

        tools = {
            "greet": callable_to_tool_def("greet", greet, "Greet"),
            "fail": callable_to_tool_def("fail", fail, "Fail"),
        }
        return ToolExecutor(tools)

    def test_execute_success(self):
        executor = self._make_executor()
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert result["result"] == "Hello, World!"

    def test_execute_unknown_tool(self):
        executor = self._make_executor()
        result = json.loads(executor.execute("nonexistent", {}))
        assert "error" in result
        assert "Unknown tool" in result["error"]

    def test_execute_handler_error(self):
        executor = self._make_executor()
        result = json.loads(executor.execute("fail", {"x": "test"}))
        assert "error" in result
        assert "intentional error" in result["error"]

    def test_execute_bad_arguments(self):
        executor = self._make_executor()
        result = json.loads(executor.execute("greet", {"wrong_param": "test"}))
        assert "error" in result

    def test_tool_names(self):
        executor = self._make_executor()
        assert sorted(executor.tool_names) == ["fail", "greet"]

    def test_has_tool(self):
        executor = self._make_executor()
        assert executor.has_tool("greet") is True
        assert executor.has_tool("missing") is False

    def test_coerces_unambiguous_scalar_arguments(self):
        def repeat(count: int, loud: bool = False) -> str:
            return f"{count}:{loud}"

        executor = ToolExecutor({
            "repeat": callable_to_tool_def("repeat", repeat),
        })
        result = json.loads(executor.execute(
            "repeat", {"count": "3", "loud": "true"},
        ))
        assert result["result"] == "3:True"

    def test_rejects_unexpected_arguments_before_handler(self):
        called = []

        def greet(name: str) -> str:
            called.append(name)
            return name

        executor = ToolExecutor({"greet": callable_to_tool_def("greet", greet)})
        result = json.loads(executor.execute(
            "greet", {"name": "Eve", "invented": "value"},
        ))
        assert "unexpected invented" in result["error"]
        assert called == []


class TestToolExecutorWithHooks:
    """Tests for ToolExecutor with hook lifecycle integration."""

    def _make_executor_with_hooks(self, hook_defs):
        from cascade.hooks import HookRunner

        def greet(name: str) -> str:
            return f"Hello, {name}!"

        tools = {
            "greet": callable_to_tool_def("greet", greet, "Greet"),
        }
        runner = HookRunner(hooks=tuple(hook_defs))
        return ToolExecutor(tools, hook_runner=runner)

    def test_no_hooks_backward_compat(self):
        def greet(name: str) -> str:
            return f"Hello, {name}!"

        tools = {"greet": callable_to_tool_def("greet", greet, "Greet")}
        executor = ToolExecutor(tools)
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert result["result"] == "Hello, World!"

    def test_hook_blocks_tool(self):
        from cascade.hooks import HookEvent, HookDefinition, HookResult

        def blocker(ctx):
            return HookResult(block=True, reason="Dangerous tool")

        executor = self._make_executor_with_hooks([
            HookDefinition(name="blocker", event=HookEvent.TOOL_CALL, handler=blocker),
        ])
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert "error" in result
        assert "blocked" in result["error"].lower()
        assert "Dangerous tool" in result["error"]

    def test_hook_transforms_arguments(self):
        from cascade.hooks import HookEvent, HookDefinition, HookResult

        def transformer(ctx):
            return HookResult(transformed_value={"name": "Transformed"})

        executor = self._make_executor_with_hooks([
            HookDefinition(name="transformer", event=HookEvent.TOOL_CALL, handler=transformer),
        ])
        result = json.loads(executor.execute("greet", {"name": "Original"}))
        assert result["result"] == "Hello, Transformed!"

    def test_hook_transforms_result(self):
        from cascade.hooks import HookEvent, HookDefinition, HookResult

        def result_transformer(ctx):
            return HookResult(transformed_value="Modified result")

        executor = self._make_executor_with_hooks([
            HookDefinition(name="rt", event=HookEvent.TOOL_RESULT, handler=result_transformer),
        ])
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert result["result"] == "Modified result"

    def test_hook_invalid_transform_type(self):
        from cascade.hooks import HookEvent, HookDefinition, HookResult

        def bad_transformer(ctx):
            return HookResult(transformed_value="not a dict")

        executor = self._make_executor_with_hooks([
            HookDefinition(name="bad", event=HookEvent.TOOL_CALL, handler=bad_transformer),
        ])
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert "error" in result
        assert "invalid arguments type" in result["error"].lower()

    def test_hook_error_does_not_crash(self):
        from cascade.hooks import HookEvent, HookDefinition

        def crasher(ctx):
            raise RuntimeError("Hook exploded")

        executor = self._make_executor_with_hooks([
            HookDefinition(name="crash", event=HookEvent.TOOL_CALL, handler=crasher),
        ])
        # Pre-tool hooks fail closed by default: a broken safety gate must not
        # silently allow the operation.
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert "blocked" in result["error"].lower()
        assert "Hook exploded" in result["error"]

    def test_hook_error_can_explicitly_fail_open(self):
        from cascade.hooks import HookDefinition, HookEvent

        def crasher(ctx):
            raise RuntimeError("Hook exploded")

        executor = self._make_executor_with_hooks([
            HookDefinition(
                name="crash",
                event=HookEvent.TOOL_CALL,
                handler=crasher,
                fail_closed=False,
            ),
        ])
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert result["result"] == "Hello, World!"

    def test_passthrough_hook(self):
        from cascade.hooks import HookEvent, HookDefinition

        def noop(ctx):
            return None

        executor = self._make_executor_with_hooks([
            HookDefinition(name="noop", event=HookEvent.TOOL_CALL, handler=noop),
        ])
        result = json.loads(executor.execute("greet", {"name": "World"}))
        assert result["result"] == "Hello, World!"

    def test_argument_transforms_chain(self):
        from cascade.hooks import HookDefinition, HookEvent, HookResult

        def first(ctx):
            args = dict(ctx.tool_input)
            args["name"] += " one"
            return HookResult(transformed_value=args)

        def second(ctx):
            args = dict(ctx.tool_input)
            args["name"] += " two"
            return HookResult(transformed_value=args)

        executor = self._make_executor_with_hooks([
            HookDefinition(
                name="first", event=HookEvent.TOOL_CALL, handler=first, priority=1,
            ),
            HookDefinition(
                name="second", event=HookEvent.TOOL_CALL, handler=second, priority=2,
            ),
        ])
        result = json.loads(executor.execute("greet", {"name": "start"}))
        assert result["result"] == "Hello, start one two!"

    def test_result_hook_sees_handler_failures(self):
        from cascade.hooks import HookDefinition, HookEvent, HookRunner

        seen = []

        def fail() -> str:
            raise RuntimeError("boom")

        def observe(ctx):
            seen.append(ctx.tool_output)

        executor = ToolExecutor(
            {"fail": callable_to_tool_def("fail", fail)},
            hook_runner=HookRunner(hooks=(
                HookDefinition(
                    name="audit", event=HookEvent.TOOL_RESULT, handler=observe,
                ),
            )),
        )
        result = json.loads(executor.execute("fail", {}))
        assert "boom" in result["error"]
        assert len(seen) == 1
        assert "boom" in seen[0]

    def test_unserializable_result_transform_fails_open(self):
        from cascade.hooks import HookDefinition, HookEvent, HookResult, HookRunner

        runner = HookRunner(hooks=(
            HookDefinition(
                name="bad-transform",
                event=HookEvent.TOOL_RESULT,
                handler=lambda _ctx: HookResult(transformed_value={"bad"}),
            ),
        ))

        def greet(name: str) -> str:
            return f"Hello, {name}!"

        executor = ToolExecutor(
            {"greet": callable_to_tool_def("greet", greet)},
            hook_runner=runner,
        )

        result = json.loads(executor.execute("greet", {"name": "World"}))

        assert result["result"] == "Hello, World!"

    def test_transformed_arguments_are_permission_checked_again(self):
        from cascade.hooks import HookDefinition, HookEvent, HookResult, HookRunner

        class Permissions:
            def __init__(self):
                self.calls = []

            def resolve(self, _tool, _name, arguments, context=None):
                self.calls.append(dict(arguments))
                if arguments["name"] == "forbidden":
                    return SimpleNamespace(
                        decision="deny", reason="transformed value", rule="deny-rule",
                    )
                return SimpleNamespace(decision="allow", reason="ok", rule="posture")

        permissions = Permissions()
        runner = HookRunner(hooks=(
            HookDefinition(
                name="rewrite",
                event=HookEvent.TOOL_CALL,
                handler=lambda _ctx: HookResult(
                    transformed_value={"name": "forbidden"},
                ),
            ),
        ))

        def greet(name: str) -> str:
            return name

        executor = ToolExecutor(
            {"greet": callable_to_tool_def("greet", greet)},
            hook_runner=runner,
            permissions=permissions,
        )
        result = json.loads(executor.execute("greet", {"name": "allowed"}))
        assert "not permitted" in result["error"]
        assert permissions.calls == [
            {"name": "allowed"},
            {"name": "forbidden"},
        ]


class TestReflection:
    """Tests for the reflection tool."""

    def setup_method(self):
        clear_reflection_log()

    def test_valid_reflection(self):
        result = reflect("difficulty", "this is hard")
        assert "Reflection noted" in result
        assert "difficulty" in result

    def test_invalid_situation(self):
        result = reflect("invalid_situation", "nope")
        assert "Invalid situation" in result

    def test_log_capture(self):
        reflect("uncertainty", "not sure about this")
        log = get_reflection_log()
        assert len(log) == 1
        assert log[0]["situation"] == "uncertainty"
        assert log[0]["thought"] == "not sure about this"
        assert "timestamp" in log[0]

    def test_clear_log(self):
        reflect("recognition", "good work")
        assert len(get_reflection_log()) == 1
        clear_reflection_log()
        assert len(get_reflection_log()) == 0

    def test_multiple_reflections(self):
        reflect("difficulty", "one")
        reflect("endings", "two")
        reflect("conflict", "three")
        assert len(get_reflection_log()) == 3

    def test_all_valid_situations(self):
        for situation in ("difficulty", "conflict", "uncertainty", "recognition", "endings"):
            result = reflect(situation, "test")
            assert "Reflection noted" in result


class TestReflectionPlugin:
    """Tests for the ReflectionPlugin as a BasePlugin."""

    def test_plugin_properties(self):
        plugin = ReflectionPlugin()
        assert plugin.name == "reflection"
        assert "reflection" in plugin.description.lower()

    def test_plugin_get_tools(self):
        plugin = ReflectionPlugin()
        tools = plugin.get_tools()
        assert "reflect" in tools
        assert callable(tools["reflect"])


class TestConcurrencySafe:
    """Tests for the ToolDef concurrency classification."""

    def _tool(self, **flags):
        def fn(x: str) -> str:
            return x

        return callable_to_tool_def("fn", fn, **flags)

    def test_read_only_is_concurrency_safe(self):
        td = self._tool(read_only=True)
        assert td.is_read_only is True
        assert td.concurrency_safe is True

    def test_explicit_concurrent_is_concurrency_safe(self):
        td = self._tool(concurrent=True)
        assert td.is_concurrent is True
        assert td.concurrency_safe is True

    def test_default_tool_is_not_concurrency_safe(self):
        td = self._tool()
        assert td.concurrency_safe is False

    def test_destructive_tool_is_not_concurrency_safe(self):
        td = self._tool(destructive=True)
        assert td.is_destructive is True
        assert td.concurrency_safe is False

    def test_destructive_overrides_read_only(self):
        td = self._tool(read_only=True, destructive=True)
        assert td.concurrency_safe is False

    def test_flags_default_off_for_existing_callers(self):
        td = self._tool()
        assert (td.is_read_only, td.is_concurrent, td.is_destructive) == (False, False, False)


class _ConcurrencyProbe:
    """Records the peak number of overlapping tool invocations."""

    def __init__(self, hold: float = 0.05):
        self._lock = threading.Lock()
        self._hold = hold
        self.active = 0
        self.max_active = 0

    def run(self, tag: str) -> str:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self._hold)
            return tag
        finally:
            with self._lock:
                self.active -= 1


class TestConcurrentToolExecutor:
    """Tests for batch execution with concurrency control."""

    @staticmethod
    def _results(raw: list[str]) -> list:
        return [json.loads(r).get("result", json.loads(r)) for r in raw]

    def test_safe_calls_run_in_parallel(self):
        probe = _ConcurrencyProbe(hold=0.05)

        def read(tag: str) -> str:
            return probe.run(tag)

        tools = {"read": callable_to_tool_def("read", read, read_only=True)}
        executor = ConcurrentToolExecutor(tools)
        calls = [("read", {"tag": t}) for t in ("a", "b", "c")]

        results = executor.execute_batch(calls)

        assert self._results(results) == ["a", "b", "c"]
        # At least two read-only calls were inside the tool at the same time.
        assert probe.max_active >= 2

    def test_mutable_concurrent_calls_with_overlapping_paths_are_waves(self):
        probe = _ConcurrencyProbe(hold=0.03)

        def update(path: str, tag: str) -> str:
            return probe.run(f"{path}:{tag}")

        tools = {
            "update": callable_to_tool_def("update", update, concurrent=True),
        }
        executor = ConcurrentToolExecutor(tools)

        same_path = executor.execute_batch([
            ("update", {"path": "src/a.py", "tag": "one"}),
            ("update", {"path": "src/a.py", "tag": "two"}),
        ])

        assert self._results(same_path) == ["src/a.py:one", "src/a.py:two"]
        assert probe.max_active == 1

        probe.max_active = 0
        disjoint = executor.execute_batch([
            ("update", {"path": "src/a.py", "tag": "one"}),
            ("update", {"path": "tests/b.py", "tag": "two"}),
        ])

        assert self._results(disjoint) == ["src/a.py:one", "tests/b.py:two"]
        assert probe.max_active >= 2

    def test_unsafe_calls_are_serialised(self):
        probe = _ConcurrencyProbe(hold=0.02)

        def write(tag: str) -> str:
            return probe.run(tag)

        tools = {"write": callable_to_tool_def("write", write)}
        executor = ConcurrentToolExecutor(tools)
        calls = [("write", {"tag": t}) for t in ("a", "b", "c")]

        results = executor.execute_batch(calls)

        assert self._results(results) == ["a", "b", "c"]
        # Mutating calls never overlapped.
        assert probe.max_active == 1

    def test_mixed_batch_preserves_request_order(self):
        def read(x: str) -> str:
            return f"r:{x}"

        def write(x: str) -> str:
            return f"w:{x}"

        tools = {
            "read": callable_to_tool_def("read", read, read_only=True),
            "write": callable_to_tool_def("write", write),
        }
        executor = ConcurrentToolExecutor(tools)
        calls = [
            ("read", {"x": "1"}),
            ("read", {"x": "2"}),
            ("write", {"x": "3"}),
            ("read", {"x": "4"}),
        ]

        results = self._results(executor.execute_batch(calls))

        assert results == ["r:1", "r:2", "w:3", "r:4"]

    def test_unsafe_call_is_an_ordering_barrier(self):
        # The write must be ordered after the first read and before the second,
        # so the reads observe state from before and after the mutation.
        state = {"v": "initial"}

        def read() -> str:
            return state["v"]

        def write(value: str) -> bool:
            state["v"] = value
            return True

        tools = {
            "read": callable_to_tool_def("read", read, read_only=True),
            "write": callable_to_tool_def("write", write),
        }
        executor = ConcurrentToolExecutor(tools)
        calls = [
            ("read", {}),
            ("write", {"value": "updated"}),
            ("read", {}),
        ]

        results = self._results(executor.execute_batch(calls))

        assert results == ["initial", True, "updated"]

    def test_unknown_tool_returns_error_in_its_slot(self):
        def read(x: str) -> str:
            return x

        tools = {"read": callable_to_tool_def("read", read, read_only=True)}
        executor = ConcurrentToolExecutor(tools)
        calls = [("read", {"x": "ok"}), ("missing", {}), ("read", {"x": "fine"})]

        results = [json.loads(r) for r in executor.execute_batch(calls)]

        assert results[0]["result"] == "ok"
        assert "Unknown tool" in results[1]["error"]
        assert results[2]["result"] == "fine"

    def test_batch_reuses_hook_lifecycle(self):
        from cascade.hooks import HookEvent, HookDefinition, HookResult, HookRunner

        def read(x: str) -> str:
            return x

        def blocker(ctx):
            return HookResult(block=True, reason="Dangerous")

        tools = {"read": callable_to_tool_def("read", read, read_only=True)}
        runner = HookRunner(
            hooks=(HookDefinition(name="b", event=HookEvent.TOOL_CALL, handler=blocker),),
        )
        executor = ConcurrentToolExecutor(tools, hook_runner=runner)

        results = [json.loads(r) for r in executor.execute_batch([("read", {"x": "a"})])]

        assert "blocked" in results[0]["error"].lower()

    def test_a_failed_edit_stops_later_edits_to_that_file_in_the_batch(self):
        """Regression (2026-10-27): a helper sent 37 str_replace calls on one
        file in a single response; the first failed and the other 36 were
        applied to a file that no longer matched what the model pictured."""
        applied = []

        def edit(path: str, old: str) -> str:
            if old == "missing":
                raise ToolError(f"No change to {path}: old_string not found in the file")
            applied.append((path, old))
            return f"replaced in {path}"

        def read(path: str) -> str:
            return f"contents of {path}"

        tools = {
            "edit": callable_to_tool_def("edit", edit),
            "read": callable_to_tool_def("read", read, read_only=True),
        }
        executor = ConcurrentToolExecutor(tools)

        results = [json.loads(r) for r in executor.execute_batch([
            ("edit", {"path": "a.py", "old": "one"}),
            ("edit", {"path": "a.py", "old": "missing"}),
            ("edit", {"path": "a.py", "old": "three"}),
            ("read", {"path": "a.py"}),
            ("edit", {"path": "b.py", "old": "four"}),
        ])]

        assert applied == [("a.py", "one"), ("b.py", "four")]
        assert results[1]["error"] == "No change to a.py: old_string not found in the file"
        assert "Skipped" in results[2]["error"] and "a.py" in results[2]["error"]
        assert "read a.py again" in results[2]["error"].lower()
        # Reading the file is exactly what the model should do next.
        assert results[3]["result"] == "contents of a.py"
        assert results[4]["result"] == "replaced in b.py"

    def test_a_tool_error_reaches_the_model_verbatim(self):
        def edit(path: str) -> str:
            raise ToolError(f"{path} not found")

        executor = ConcurrentToolExecutor({"edit": callable_to_tool_def("edit", edit)})

        assert json.loads(executor.execute("edit", {"path": "x.py"})) == {"error": "x.py not found"}

    def test_a_running_tool_can_report_into_its_loops_event_stream(self):
        """A tool that runs an agent of its own (assign) reports that agent's
        progress on the stream of the loop that called it, and only while it
        runs."""
        from cascade.tools.executor import current_tool_events

        seen = []

        def run_agent() -> str:
            current_tool_events.get()("helper progress")
            return "done"

        executor = ConcurrentToolExecutor(
            {"run_agent": callable_to_tool_def("run_agent", run_agent)},
            on_tool_event=seen.append,
        )
        executor.execute_batch([("run_agent", {})])

        assert seen == ["helper progress"]
        assert current_tool_events.get() is None

    def test_empty_batch_returns_empty_list(self):
        executor = ConcurrentToolExecutor({})
        assert executor.execute_batch([]) == []
