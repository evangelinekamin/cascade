"""A synchronous stdio MCP client.

MCP's stdio transport is newline-delimited JSON-RPC 2.0 over a subprocess's
stdin/stdout. Because Cascade's tool loop is itself synchronous (it runs on a
Textual worker thread), this client is synchronous too: it writes one JSON line
and waits for the matching response. No asyncio, no async ``mcp`` SDK.

A single background reader thread drains stdout into a queue so that
interleaved notifications never block a response, and so per-call timeouts are
enforceable (a hung server returns an error string, it never blocks forever).

Serial-use invariant (R1): the shared response queue correlates by request id
and drops any non-matching message, which is correct ONLY for a serial caller
-- one outstanding request at a time. The MCP ToolDefs built from this client
are intentionally left non-concurrent (default ToolDef flags), so the tool
executor never overlaps two calls on one client. Keep them that way.

The server is untrusted: its output is bounded (per-line size cap, bounded
queue), its input is bounded (per-request size cap), its stdout is decoded
leniently, it is spawned with a minimal secret-free environment, and its whole
process group is reaped on close.

``call_tool`` is the one method wired into the tool loop, so it never raises:
every failure -- transport error, JSON-RPC error, tool-level error, timeout,
dead server -- comes back as a readable error string.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from typing import Optional

# The protocol revision Cascade advertises. Servers negotiate and echo their
# own; we do not hard-fail on a mismatch.
PROTOCOL_VERSION = "2025-06-18"

# How long to wait, per request, for a matching response before giving up.
DEFAULT_TIMEOUT = 30.0

# How long close() waits for a terminated server to exit before killing it.
_TERMINATE_GRACE = 5.0

# Untrusted-server bounds. A single stdout line is capped so a payload with no
# newline cannot buffer without limit (OOM); the response queue is capped so a
# notification flood while idle cannot grow without limit; a serialized request
# is capped so a large, partly model-controlled argument cannot exceed the pipe
# buffer and wedge flush() against a non-draining server.
_MAX_LINE_CHARS = 1_000_000
_MAX_QUEUED_MESSAGES = 1000
_MAX_REQUEST_CHARS = 1_048_576

# Environment passed through to the (untrusted) server, before the server's own
# configured env is overlaid. Deliberately excludes every secret Cascade holds.
_SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM")


class McpError(Exception):
    """A transport or protocol failure. Never propagates past ``call_tool``."""


class McpTimeout(McpError):
    """No response arrived within the per-call timeout."""


class McpStdioClient:
    """Speak JSON-RPC 2.0 to one stdio MCP server subprocess."""

    def __init__(
        self,
        command: str,
        args: tuple[str, ...] | list[str] = (),
        env: Optional[dict[str, str]] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        cwd: Optional[str] = None,
        protocol_version: str = PROTOCOL_VERSION,
    ) -> None:
        self._command = command
        self._args = list(args)
        self._env = env
        self._cwd = cwd
        self._timeout = max(0.1, float(timeout))
        self._protocol_version = protocol_version
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        # Bounded so an untrusted server cannot grow it without limit.
        self._responses: "queue.Queue[dict]" = queue.Queue(
            maxsize=_MAX_QUEUED_MESSAGES
        )
        self._max_line = _MAX_LINE_CHARS
        self._max_request = _MAX_REQUEST_CHARS
        self._id = 0
        self._id_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._closed = False
        self.server_info: dict = {}

    # -- lifecycle ------------------------------------------------------

    def start(self) -> "McpStdioClient":
        """Spawn the server and complete the MCP initialize handshake.

        Raises McpError if the process cannot be spawned or the handshake
        fails; callers that must not crash (the registry) wrap this.
        """
        try:
            self._proc = subprocess.Popen(
                [self._command, *self._args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                # Drain stderr to /dev/null: a chatty server must never fill a
                # pipe buffer and wedge, and its logs are not ours to surface.
                stderr=subprocess.DEVNULL,
                text=True,
                # Decode stdout leniently: one invalid byte from an untrusted
                # server must not raise in the reader and kill it for the whole
                # session (every later call would then time out).
                errors="replace",
                bufsize=1,
                env=self._child_env(),
                cwd=self._cwd,
                start_new_session=os.name == "posix",
            )
        except (OSError, ValueError) as exc:
            raise McpError(f"could not spawn MCP server: {exc}") from exc

        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._handshake()
        return self

    def close(self) -> None:
        """Terminate the server subprocess. Idempotent and never raises."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is not None:
            return
        self._reap(proc, force=False)
        try:
            proc.wait(timeout=_TERMINATE_GRACE)
        except subprocess.TimeoutExpired:
            self._reap(proc, force=True)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    # -- public API -----------------------------------------------------

    def list_tools(self) -> list[dict]:
        """Return the server's advertised tools (raw ``tools/list`` specs).

        Raises McpError on failure; the registry catches it and skips the
        server so one bad server cannot break startup.
        """
        response = self._request("tools/list", {})
        error = response.get("error")
        if error:
            raise McpError(_format_error(error))
        result = response.get("result")
        tools = result.get("tools") if isinstance(result, dict) else None
        return [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: object) -> str:
        """Invoke ``name`` on the server and return its text result.

        Never raises into the tool loop: every failure is returned as a
        readable error string the model can act on.
        """
        payload_args = arguments if isinstance(arguments, dict) else {}
        try:
            response = self._request(
                "tools/call", {"name": name, "arguments": payload_args}
            )
        except McpTimeout:
            return (
                f"MCP tool '{name}' timed out after {self._timeout:g}s "
                "with no response."
            )
        except McpError as exc:
            return f"MCP tool '{name}' failed: {exc}"

        error = response.get("error")
        if error:
            return f"MCP tool '{name}' failed: {_format_error(error)}"

        result = response.get("result")
        if not isinstance(result, dict):
            return f"MCP tool '{name}' returned no usable result."

        text = _extract_text(result)
        if result.get("isError"):
            return f"MCP tool '{name}' reported an error: {text or '(no detail)'}"
        return text

    # -- internals ------------------------------------------------------

    def _child_env(self) -> dict[str, str]:
        """A minimal environment for the untrusted server subprocess.

        Deliberately NOT ``os.environ``: that would hand the server every
        secret Cascade holds (OPENAI_API_KEY, CLAUDE_API_KEY, ...). Only PATH,
        HOME and locale pass through, with the server's explicitly configured
        env overlaid on top.
        """
        base: dict[str, str] = {}
        for key in _SAFE_ENV_KEYS:
            value = os.environ.get(key)
            if value is not None:
                base[key] = value
        if self._env:
            base.update(self._env)
        return base

    @staticmethod
    def _reap(proc: subprocess.Popen, *, force: bool) -> None:
        """Signal the server's whole process group so a forking server's
        grandchildren die too; fall back to the direct child on non-POSIX or
        when the group is already gone."""
        if os.name == "posix":
            sig = signal.SIGKILL if force else signal.SIGTERM
            try:
                os.killpg(os.getpgid(proc.pid), sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        try:
            (proc.kill if force else proc.terminate)()
        except (ProcessLookupError, OSError):
            pass

    def _handshake(self) -> None:
        response = self._request(
            "initialize",
            {
                "protocolVersion": self._protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "cascade", "version": "1"},
            },
        )
        error = response.get("error")
        if error:
            raise McpError(f"initialize failed: {_format_error(error)}")
        result = response.get("result")
        if isinstance(result, dict):
            server_info = result.get("serverInfo")
            if isinstance(server_info, dict):
                self.server_info = server_info
        # Per the spec the client confirms readiness with a notification; it
        # carries no id and expects no reply.
        self._notify("notifications/initialized", {})

    def _next_id(self) -> int:
        with self._id_lock:
            self._id += 1
            return self._id

    def _request(self, method: str, params: Optional[dict] = None) -> dict:
        request_id = self._next_id()
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._write(payload)
        return self._await_response(request_id)

    def _notify(self, method: str, params: Optional[dict] = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._write(payload)

    def _write(self, payload: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise McpError("server is not running")
        line = json.dumps(payload) + "\n"
        # Bound the request: a large (partly model-controlled) argument that
        # exceeds the pipe buffer would block flush() forever against a
        # non-draining server. Refuse it rather than wedge the worker thread.
        if len(line) > self._max_request:
            raise McpError(
                f"request too large ({len(line)} > {self._max_request} chars); "
                "not sent"
            )
        with self._write_lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise McpError(f"could not send request: {exc}") from exc

    def _await_response(self, request_id: int) -> dict:
        deadline = time.monotonic() + self._timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpTimeout("timed out waiting for response")
            try:
                msg = self._responses.get(timeout=min(remaining, 0.1))
            except queue.Empty:
                # No message this slice. Only declare "no response coming" once
                # the server has exited AND the reader thread has finished
                # draining stdout to EOF -- otherwise a server that writes its
                # reply then immediately exits would race us and be misreported
                # as silent. Once both hold and the queue is empty, fail fast
                # instead of blocking out the whole timeout.
                proc = self._proc
                reader = self._reader
                if (
                    proc is not None
                    and proc.poll() is not None
                    and (reader is None or not reader.is_alive())
                    and self._responses.empty()
                ):
                    raise McpError("server exited without responding")
                continue
            # Skip notifications (no id) and any stray non-matching response.
            if isinstance(msg, dict) and msg.get("id") == request_id:
                return msg

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stdout = proc.stdout
        try:
            while True:
                chunk = stdout.readline(self._max_line)
                if chunk == "":
                    break  # EOF
                if not chunk.endswith("\n"):
                    # No newline within the cap: an oversized (possibly hostile)
                    # line. Drain and drop it rather than buffer it into memory.
                    self._drain_oversized_line(stdout)
                    continue
                line = chunk.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    # A non-JSON line is not a protocol message; drop it.
                    continue
                if isinstance(msg, dict):
                    self._enqueue(msg)
        except (ValueError, OSError):
            pass

    def _drain_oversized_line(self, stdout) -> None:
        """Discard the remainder of an over-long line up to its newline/EOF."""
        while True:
            chunk = stdout.readline(self._max_line)
            if chunk == "" or chunk.endswith("\n"):
                return

    def _enqueue(self, msg: dict) -> None:
        """Queue a parsed message, dropping it if the bounded queue is full.

        Under a notification flood from an untrusted server, dropping degrades
        to a per-call timeout -- never unbounded memory growth.
        """
        try:
            self._responses.put_nowait(msg)
        except queue.Full:
            pass


def _format_error(error: object) -> str:
    """Render a JSON-RPC error object as a compact message string."""
    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code")
        if message and code is not None:
            return f"{message} (code {code})"
        if message:
            return str(message)
    return str(error)


def _extract_text(result: dict) -> str:
    """Pull the text out of an MCP ``tools/call`` result.

    Joins the text of every text content block; falls back to serialising
    ``structuredContent`` when there is no textual content (an image- or
    resource-only result still yields something the model can read).
    """
    content = result.get("content")
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    structured = result.get("structuredContent")
    if structured is not None:
        try:
            return json.dumps(structured)
        except (TypeError, ValueError):
            return str(structured)
    return ""
