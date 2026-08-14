"""Turn a configured MCP server into Cascade ToolDefs.

An MCP ``tools/list`` entry is ``{name, description, inputSchema}`` where
``inputSchema`` is already JSON Schema -- exactly the shape of a ToolDef's
``parameters`` -- so a remote tool drops straight into the registry with no
introspection. Each tool is named ``mcp__<server>__<tool>`` and its handler
closes over the live client so calls forward to the server.

Everything here is fail-safe: a server that cannot be spawned or listed, or a
tool with a malformed schema, is logged and skipped so one bad server never
breaks startup or the other servers.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from ..tools.schema import ToolDef
from .client import DEFAULT_TIMEOUT, McpStdioClient

logger = logging.getLogger(__name__)

MCP_TOOL_PREFIX = "mcp"


def mcp_tool_name(server: str, tool: str) -> str:
    """Namespaced registry name for a remote tool: ``mcp__<server>__<tool>``."""
    return f"{MCP_TOOL_PREFIX}__{server}__{tool}"


def build_mcp_tools(
    servers: object,
) -> tuple[dict[str, ToolDef], list[McpStdioClient]]:
    """Spawn every enabled server in *servers* and collect its tools.

    *servers* is the ``mcp_servers`` config block: a mapping of server name to
    ``{command, args, env, enabled, timeout}``. Returns the merged ToolDefs and
    the live clients (so the caller can close them on exit). With no servers
    configured this is inert: it returns ``({}, [])`` and spawns nothing.
    """
    tools: dict[str, ToolDef] = {}
    clients: list[McpStdioClient] = []
    if not isinstance(servers, dict):
        return tools, clients

    for name, spec in servers.items():
        if not isinstance(spec, dict) or not spec.get("enabled", True):
            continue
        command = spec.get("command")
        if not isinstance(command, str) or not command.strip():
            logger.warning("MCP server %r has no command; skipping", name)
            continue

        server_tools, client = build_server_tools(
            str(name),
            command.strip(),
            args=_string_list(spec.get("args")),
            env=_string_dict(spec.get("env")),
            timeout=_as_timeout(spec.get("timeout")),
        )
        if client is None:
            continue
        clients.append(client)
        tools.update(server_tools)

    return tools, clients


def build_server_tools(
    server_name: str,
    command: str,
    args: tuple[str, ...] | list[str] = (),
    env: Optional[dict[str, str]] = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    cwd: Optional[str] = None,
) -> tuple[dict[str, ToolDef], Optional[McpStdioClient]]:
    """Spawn one server, list its tools, and build a ToolDef for each.

    Returns ``({}, None)`` if the server cannot be spawned or listed; the
    caller treats a ``None`` client as "this server is unavailable, skip it".
    """
    client = McpStdioClient(command, args=args, env=env, timeout=timeout, cwd=cwd)
    try:
        client.start()
        specs = client.list_tools()
    except Exception as exc:  # spawn/handshake/list failures are non-fatal
        logger.warning("MCP server %r unavailable: %s", server_name, exc)
        client.close()
        return {}, None

    tools: dict[str, ToolDef] = {}
    for spec in specs:
        tool_def = _tool_def_from_spec(server_name, spec, client)
        if tool_def is not None:
            tools[tool_def.name] = tool_def
    return tools, client


def _tool_def_from_spec(
    server_name: str,
    spec: object,
    client: McpStdioClient,
) -> Optional[ToolDef]:
    """Build a ToolDef from one ``tools/list`` entry, or None if malformed.

    The ToolDef is left with default safety flags (NOT read-only): external
    MCP tools are treated as mutations by the permission engine, which forces
    them through review.
    """
    if not isinstance(spec, dict):
        return None
    remote_name = spec.get("name")
    if not isinstance(remote_name, str) or not remote_name:
        return None
    schema = spec.get("inputSchema")
    if not isinstance(schema, dict):
        logger.warning(
            "MCP tool %r on server %r has a non-dict inputSchema; skipping",
            remote_name,
            server_name,
        )
        return None
    description = spec.get("description")
    return ToolDef(
        name=mcp_tool_name(server_name, remote_name),
        description=description if isinstance(description, str) else "",
        parameters=schema,
        handler=_make_handler(client, remote_name),
    )


def _make_handler(client: McpStdioClient, remote_name: str) -> Callable[..., str]:
    """A handler that forwards keyword arguments to the server as one call."""

    def handler(**arguments: object) -> str:
        return client.call_tool(remote_name, arguments)

    return handler


def _string_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _string_dict(value: object) -> Optional[dict[str, str]]:
    if isinstance(value, dict) and value:
        return {str(k): str(v) for k, v in value.items()}
    return None


def _as_timeout(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT
