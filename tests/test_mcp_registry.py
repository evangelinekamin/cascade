"""Registry tests: MCP tools/list -> Cascade ToolDefs, graceful skips."""

import json
import sys
from pathlib import Path

from cascade.mcp.registry import (
    build_mcp_tools,
    build_server_tools,
    mcp_tool_name,
)
from cascade.tools.executor import ToolExecutor
from cascade.tools.permissions import PermissionEngine

_FAKE_SERVER = str(Path(__file__).parent / "fixtures" / "fake_mcp_server.py")


def _good_spec(name="lab", mode="normal"):
    return {
        name: {
            "command": sys.executable,
            "args": [_FAKE_SERVER],
            "env": {"FAKE_MCP_MODE": mode},
        }
    }


class TestBuildServerTools:
    def test_builds_namespaced_tooldefs(self):
        tools, client = build_server_tools(
            "lab", sys.executable, args=[_FAKE_SERVER], timeout=10.0
        )
        try:
            assert mcp_tool_name("lab", "echo") == "mcp__lab__echo"
            assert "mcp__lab__echo" in tools
            assert "mcp__lab__boom" in tools
        finally:
            if client is not None:
                client.close()

    def test_inputschema_becomes_parameters(self):
        tools, client = build_server_tools(
            "lab", sys.executable, args=[_FAKE_SERVER], timeout=10.0
        )
        try:
            echo = tools["mcp__lab__echo"]
            assert echo.parameters["properties"]["text"] == {"type": "string"}
            assert echo.parameters["required"] == ["text"]
        finally:
            if client is not None:
                client.close()

    def test_malformed_schema_tool_is_skipped(self):
        tools, client = build_server_tools(
            "lab", sys.executable, args=[_FAKE_SERVER], timeout=10.0
        )
        try:
            # The fake server advertises a "broken" tool with a string schema.
            assert "mcp__lab__broken" not in tools
        finally:
            if client is not None:
                client.close()

    def test_handler_forwards_to_server(self):
        tools, client = build_server_tools(
            "lab", sys.executable, args=[_FAKE_SERVER], timeout=10.0
        )
        try:
            result = tools["mcp__lab__echo"].handler(text="round-trip")
            assert result == "round-trip"
        finally:
            if client is not None:
                client.close()

    def test_mcp_tools_are_not_read_only(self):
        # Security-load-bearing: the permission engine treats a non-read-only
        # tool as a mutation, which is what forces mcp__* tools through review.
        tools, client = build_server_tools(
            "lab", sys.executable, args=[_FAKE_SERVER], timeout=10.0
        )
        try:
            echo = tools["mcp__lab__echo"]
            assert echo.is_read_only is False
            assert echo.is_destructive is False
        finally:
            if client is not None:
                client.close()

    def test_spawn_failure_is_graceful(self):
        tools, client = build_server_tools(
            "lab", "/no/such/binary/cascade-mcp", timeout=5.0
        )
        assert tools == {}
        assert client is None


class TestBuildMcpTools:
    def test_empty_config_is_inert(self):
        tools, clients = build_mcp_tools({})
        assert tools == {}
        assert clients == []

    def test_non_dict_config_is_inert(self):
        tools, clients = build_mcp_tools(None)
        assert tools == {}
        assert clients == []

    def test_spawns_configured_server(self):
        tools, clients = build_mcp_tools(_good_spec("lab"))
        try:
            assert "mcp__lab__echo" in tools
            assert len(clients) == 1
        finally:
            for client in clients:
                client.close()

    def test_disabled_server_is_skipped(self):
        config = _good_spec("lab")
        config["lab"]["enabled"] = False
        tools, clients = build_mcp_tools(config)
        assert tools == {}
        assert clients == []

    def test_missing_command_is_skipped(self):
        tools, clients = build_mcp_tools({"lab": {"args": ["x"]}})
        assert tools == {}
        assert clients == []

    def test_one_bad_server_does_not_break_the_others(self):
        config = {
            "good": {"command": sys.executable, "args": [_FAKE_SERVER]},
            "bad": {"command": "/no/such/binary/cascade-mcp"},
        }
        tools, clients = build_mcp_tools(config)
        try:
            assert "mcp__good__echo" in tools
            assert not any(name.startswith("mcp__bad__") for name in tools)
            assert len(clients) == 1
        finally:
            for client in clients:
                client.close()


class TestEndToEndGating:
    """A real MCP ToolDef routed through the real executor + engine is gated."""

    def test_mcp_tool_is_blocked_under_auto_without_reviewer(self):
        tools, clients = build_mcp_tools(_good_spec("lab"))
        try:
            # Auto posture, no review_handler -> ambiguous actions fail closed.
            engine = PermissionEngine(posture="auto", workspace_root=str(Path.cwd()))
            executor = ToolExecutor(tools, permissions=engine)
            out = json.loads(executor.execute("mcp__lab__echo", {"text": "hi"}))
            assert "error" in out
            assert "not permitted" in out["error"]
        finally:
            for client in clients:
                client.close()

    def test_allow_listed_mcp_tool_actually_runs(self):
        tools, clients = build_mcp_tools(_good_spec("lab"))
        try:
            engine = PermissionEngine(
                posture="auto",
                allow=("mcp__lab__echo",),
                workspace_root=str(Path.cwd()),
            )
            executor = ToolExecutor(tools, permissions=engine)
            out = json.loads(executor.execute("mcp__lab__echo", {"text": "hi"}))
            assert out.get("result") == "hi"
        finally:
            for client in clients:
                client.close()
