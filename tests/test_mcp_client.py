"""Transport tests for the synchronous stdio MCP client.

Drives a dependency-free fake MCP server (tests/fixtures/fake_mcp_server.py)
spawned with the current interpreter -- no real MCP server involved.
"""

import json
import os
import queue
import sys
import time
from pathlib import Path

import pytest

from cascade.mcp.client import McpError, McpStdioClient

_FAKE_SERVER = str(Path(__file__).parent / "fixtures" / "fake_mcp_server.py")


def _client(mode="normal", timeout=10.0):
    env = {"FAKE_MCP_MODE": mode}
    return McpStdioClient(sys.executable, args=[_FAKE_SERVER], env=env, timeout=timeout)


class TestHandshake:
    def test_start_completes_handshake(self):
        client = _client()
        try:
            client.start()
            assert client.server_info.get("name") == "fake-mcp"
        finally:
            client.close()

    def test_bad_handshake_raises(self):
        client = _client(mode="bad_handshake")
        try:
            with pytest.raises(McpError):
                client.start()
        finally:
            client.close()

    def test_spawn_failure_raises(self):
        client = McpStdioClient("/no/such/binary/cascade-mcp", timeout=5.0)
        with pytest.raises(McpError):
            client.start()


class TestListTools:
    def test_lists_advertised_tools(self):
        client = _client()
        try:
            client.start()
            names = {tool["name"] for tool in client.list_tools()}
            assert {"echo", "boom", "slow"} <= names
        finally:
            client.close()

    def test_inputschema_is_passed_through(self):
        client = _client()
        try:
            client.start()
            by_name = {tool["name"]: tool for tool in client.list_tools()}
            assert by_name["echo"]["inputSchema"]["properties"]["text"] == {
                "type": "string"
            }
        finally:
            client.close()


class TestCallTool:
    def test_returns_text(self):
        client = _client()
        try:
            client.start()
            assert client.call_tool("echo", {"text": "hello"}) == "hello"
        finally:
            client.close()

    def test_jsonrpc_error_becomes_error_string(self):
        client = _client()
        try:
            client.start()
            result = client.call_tool("boom", {})
            assert "boom exploded" in result
            assert result.startswith("MCP tool 'boom' failed")
        finally:
            client.close()

    def test_tool_level_iserror_becomes_error_string(self):
        client = _client()
        try:
            client.start()
            result = client.call_tool("tool_error", {})
            assert "reported an error" in result
            assert "the tool itself failed" in result
        finally:
            client.close()

    def test_timeout_becomes_error_string(self):
        client = _client(timeout=0.3)
        try:
            client.start()
            result = client.call_tool("slow", {})
            assert "timed out" in result
            assert "slow" in result
        finally:
            client.close()

    def test_dead_server_becomes_error_string(self):
        client = _client(mode="crash_on_call", timeout=5.0)
        try:
            client.start()
            result = client.call_tool("echo", {"text": "x"})
            assert result.startswith("MCP tool 'echo' failed")
        finally:
            client.close()

    def test_non_dict_arguments_do_not_raise(self):
        client = _client()
        try:
            client.start()
            # A degenerate call must still come back as a string, never raise.
            assert isinstance(client.call_tool("echo", None), str)
        finally:
            client.close()


class TestClose:
    def test_close_is_idempotent(self):
        client = _client()
        client.start()
        client.close()
        client.close()  # must not raise

    def test_call_after_close_returns_error_string(self):
        client = _client()
        client.start()
        client.close()
        assert isinstance(client.call_tool("echo", {"text": "x"}), str)


class TestUntrustedServerBounds:
    """Hardening against a hostile or broken server: T1, T2."""

    def test_oversized_response_line_is_dropped_not_buffered(self):
        # T1: a line past the per-line cap is dropped by the reader, so the
        # call gets no matching response and times out -- it never OOMs.
        client = _client(timeout=1.5)
        client._max_line = 300  # small enough that a big echo overruns it
        try:
            client.start()  # handshake responses are well under the cap
            result = client.call_tool("echo", {"text": "x" * 5000})
            assert "timed out" in result
        finally:
            client.close()

    def test_small_response_under_cap_still_works(self):
        client = _client(timeout=1.5)
        client._max_line = 300
        try:
            client.start()
            assert client.call_tool("echo", {"text": "ok"}) == "ok"
        finally:
            client.close()

    def test_response_queue_is_bounded_and_drops_on_flood(self):
        # T1: _enqueue never grows the queue past its bound.
        client = _client()
        client._responses = queue.Queue(maxsize=3)
        for i in range(50):
            client._enqueue({"id": i})
        assert client._responses.qsize() == 3

    def test_oversized_request_returns_error_without_hanging(self):
        # T2: an over-large serialized request is refused, not written (which
        # would block flush() against a non-draining server).
        client = _client()
        client._max_request = 200
        try:
            client.start()
            started = time.monotonic()
            result = client.call_tool("echo", {"text": "y" * 5000})
            assert "too large" in result
            # Refused locally: it returns immediately, never blocks the timeout.
            assert time.monotonic() - started < 1.0
        finally:
            client.close()


class TestSecretHygiene:
    """T5: the untrusted server must not inherit Cascade's secrets."""

    def test_secret_env_not_leaked_configured_env_present(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
        monkeypatch.setenv("SOME_UNRELATED_SECRET", "nope")
        client = McpStdioClient(
            sys.executable,
            args=[_FAKE_SERVER],
            env={"FAKE_MCP_MODE": "normal", "MCP_CONFIGURED": "yes"},
            timeout=10.0,
        )
        try:
            client.start()
            child_env = json.loads(client.call_tool("env_dump", {}))
            assert "OPENAI_API_KEY" not in child_env
            assert "SOME_UNRELATED_SECRET" not in child_env
            assert child_env.get("MCP_CONFIGURED") == "yes"
            # PATH still passes through so the server can find its interpreter.
            assert "PATH" in child_env
        finally:
            client.close()


class TestT6WriteThenExitRace:
    def test_response_delivered_when_server_exits_immediately(self):
        # T6: a server that replies then exits must not be reported as silent.
        client = _client(mode="respond_then_exit", timeout=5.0)
        try:
            client.start()
            assert client.call_tool("echo", {"text": "bye"}) == "bye"
        finally:
            client.close()


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
class TestProcessGroupReaping:
    def test_close_reaps_grandchild(self):
        # T4: close() signals the whole group, so a forked grandchild dies too.
        client = _client(mode="spawn_child", timeout=5.0)
        client.start()
        child_pid = client.server_info.get("childPid")
        assert isinstance(child_pid, int)
        client.close()

        # Poll briefly for the grandchild to disappear.
        deadline = time.monotonic() + 5.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            except PermissionError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive, "grandchild was not reaped with the process group"
