"""Cancellation during HTTP waits must not deliver late tool calls."""

import json
import threading
import time

import httpx
import pytest

from cascade.providers.base import ProviderConfig
from cascade.providers.openrouter import OpenRouterProvider
from cascade.swarm.lifecycle import CancellationToken, RunCancelled
from cascade.tools.schema import callable_to_tool_def


@pytest.mark.parametrize("stream", [False, True])
def test_pending_http_cancel_returns_promptly_and_discards_late_tools(stream):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    body = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "late",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "late.txt"}),
                            },
                        }
                    ],
                },
            }
        ]
    }

    def handler(request):
        started.set()
        release.wait(3)
        finished.set()
        return httpx.Response(200, json=body)

    provider = OpenRouterProvider(
        ProviderConfig(api_key="test", model="test", stream_tool_loop=stream)
    )
    provider.client = httpx.Client(transport=httpx.MockTransport(handler))
    provider.get_fallback_model = lambda: None
    writes = []

    def write_file(path: str):
        writes.append(path)

    tools = {"write_file": callable_to_tool_def("write_file", write_file, "write")}
    token = CancellationToken()

    def cancel():
        assert started.wait(2)
        token.cancel("deadline")

    canceller = threading.Thread(target=cancel)
    canceller.start()
    begin = time.monotonic()
    try:
        with provider.cancellation_scope(token), pytest.raises(RunCancelled, match="deadline"):
            provider.ask_with_tools([{"role": "user", "content": "write"}], tools)
        assert time.monotonic() - begin < 1
        assert not writes
    finally:
        release.set()
        canceller.join(2)
        assert finished.wait(2)
    assert not writes


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("send_headers", [False, True])
def test_real_socket_wait_is_cancelled_before_headers_or_during_body(stream, send_headers):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cascade.providers._openai_tools import _post_with_retry, _stream_round

    started, release = threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if send_headers:
                self.send_response(200)
                self.send_header(
                    "Content-Type", "text/event-stream" if stream else "application/json"
                )
                self.end_headers()
                self.wfile.flush()
            started.set()
            release.wait(3)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    token = CancellationToken()

    def cancel():
        assert started.wait(2)
        token.cancel("deadline")

    canceller = threading.Thread(target=cancel)
    canceller.start()
    try:
        with httpx.Client(timeout=10, trust_env=False) as client:
            begin = time.monotonic()
            with pytest.raises(RunCancelled, match="deadline"):
                args = (
                    client,
                    f"http://127.0.0.1:{server.server_port}/",
                    {},
                    {},
                    token.checkpoint,
                    None,
                )
                if stream:
                    _stream_round(*args, on_delta=None)
                else:
                    _post_with_retry(*args)
            assert time.monotonic() - begin < 1
    finally:
        release.set()
        canceller.join(2)
        server.shutdown()
        server.server_close()
        thread.join(2)
