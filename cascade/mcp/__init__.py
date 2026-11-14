"""Minimal Model Context Protocol (MCP) client for Cascade.

Lets the user plug her own MCP servers in as tools. A configured stdio server
is spawned as a subprocess, its ``tools/list`` becomes Cascade ToolDefs named
``mcp__<server>__<tool>``, and each tool's handler forwards to the server over
JSON-RPC 2.0. See :mod:`cascade.mcp.client` for the transport and
:mod:`cascade.mcp.registry` for the ToolDef construction.
"""

from .client import McpStdioClient
from .registry import build_mcp_tools, build_server_tools, mcp_tool_name

__all__ = [
    "McpStdioClient",
    "build_mcp_tools",
    "build_server_tools",
    "mcp_tool_name",
]
