"""A tiny stdio MCP server that speaks JSON-RPC 2.0, for tests only.

It is deliberately dependency-free: the client tests spawn it with the current
interpreter and drive it over stdin/stdout. Behaviour is selected by the
``FAKE_MCP_MODE`` environment variable so one script covers every scenario:

- ``normal`` (default): full handshake, a tools/list with a good ``echo`` tool,
  an ``boom`` tool that returns a JSON-RPC error, a ``tool_error`` tool that
  returns an isError result, a ``slow`` tool that hangs, and a ``broken`` tool
  whose inputSchema is not a dict (the registry must skip it).
- ``crash_on_call``: exits the moment a tools/call arrives, so the client sees
  the server die with no response pending.
- ``respond_then_exit``: replies to a tools/call and then exits immediately,
  exercising the write-then-exit race (the reply must still be delivered).
- ``spawn_child``: forks a long-lived grandchild in its own process group and
  reports its pid in serverInfo, so a test can assert close() reaped the group.
- ``bad_handshake``: returns a JSON-RPC error to ``initialize``.

The ``env_dump`` tool (handled but not advertised) returns the server's own
environment, so a test can assert which variables the client passed through.
"""

import json
import os
import subprocess
import sys
import time


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _tools() -> list:
    return [
        {
            "name": "echo",
            "description": "Echo the given text back.",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
        {
            "name": "boom",
            "description": "Always fails with a JSON-RPC error.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "tool_error",
            "description": "Returns a tool-level isError result.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "slow",
            "description": "Hangs longer than any sane timeout.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        # inputSchema is intentionally not a dict: the registry must skip it
        # rather than build a broken ToolDef.
        {
            "name": "broken",
            "description": "Malformed schema; must be skipped.",
            "inputSchema": "not-a-dict",
        },
    ]


def _handle_call(msg_id, params: dict) -> None:
    name = params.get("name")
    arguments = params.get("arguments") or {}
    if name == "echo":
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": str(arguments.get("text", ""))}],
                "isError": False,
            },
        })
    elif name == "boom":
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32000, "message": "boom exploded"},
        })
    elif name == "tool_error":
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": "the tool itself failed"}],
                "isError": True,
            },
        })
    elif name == "slow":
        time.sleep(30)
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"content": [{"type": "text", "text": "too late"}]},
        })
    elif name == "env_dump":
        # Report the child's own environment so a test can assert what the
        # client did (and did not) pass through. Handled but not advertised.
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(dict(os.environ))}],
                "isError": False,
            },
        })
    else:
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"unknown tool {name!r}"},
        })


def _maybe_spawn_child(mode: str):
    """In spawn_child mode, fork a long-lived grandchild in this process group.

    Returns the child's pid so it can be reported in serverInfo; the test then
    asserts close() reaped the whole group, not just the direct child.
    """
    if mode != "spawn_child":
        return None
    try:
        child = subprocess.Popen(["sleep", "30"])
    except OSError:
        return None
    return child.pid


def main() -> None:
    mode = os.environ.get("FAKE_MCP_MODE", "normal")
    child_pid = _maybe_spawn_child(mode)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue

        method = msg.get("method")
        msg_id = msg.get("id")

        if method == "initialize":
            if mode == "bad_handshake":
                _send({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32603, "message": "handshake refused"},
                })
                continue
            server_info = {"name": "fake-mcp", "version": "0.0.1"}
            if child_pid is not None:
                server_info["childPid"] = child_pid
            _send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": msg.get("params", {}).get(
                        "protocolVersion", "2025-06-18"
                    ),
                    "capabilities": {"tools": {}},
                    "serverInfo": server_info,
                },
            })
        elif method == "notifications/initialized":
            # A notification carries no id and expects no response.
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": _tools()}})
        elif method == "tools/call":
            if mode == "crash_on_call":
                sys.exit(0)
            _handle_call(msg_id, msg.get("params") or {})
            if mode == "respond_then_exit":
                # Reply, then exit immediately -- the client must still deliver
                # the response it just read (the write-then-exit race, T6).
                sys.stdout.flush()
                sys.exit(0)
        else:
            _send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": "method not found"},
            })


if __name__ == "__main__":
    main()
