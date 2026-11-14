"""Per-turn authenticated loopback MCP bridge to Cascade's existing tool executor.

HTTP threads only enqueue calls. The provider thread executes them, retaining
its working-directory, cancellation, permissions and hook contexts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import secrets
import threading


@dataclass
class PendingCall:
    params: dict
    done: threading.Event = field(default_factory=threading.Event)
    result: dict = field(default_factory=dict)


class ToolBridge:
    def __init__(self, tools):
        self.tools = tools
        self.token = secrets.token_urlsafe(32)
        self.calls = queue.Queue(maxsize=32)
        self.closed = threading.Event()
        self.server = None
        self.thread = None

    def start(self):
        bridge = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def setup(self):
                super().setup()
                self.connection.settimeout(10)

            def respond(self, status, body=None):
                data = json.dumps(body).encode() if body is not None else b''
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (OSError, BrokenPipeError):
                    pass

            def do_GET(self):
                self.respond(405)

            def do_DELETE(self):
                self.respond(405)

            def do_POST(self):
                # Bytes, not str: compare_digest raises TypeError on non-ASCII
                # str, which killed the handler instead of answering 403.
                if self.path != '/mcp' or not secrets.compare_digest(
                    self.headers.get('Authorization', '').encode(),
                    ('Bearer ' + bridge.token).encode(),
                ) or self.headers.get('Origin'):
                    self.respond(403)
                    return
                try:
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 1_048_576:
                        self.respond(413)
                        return
                    request = json.loads(self.rfile.read(size))
                    if not isinstance(request, dict):
                        raise ValueError()
                except (ValueError, OSError):
                    self.respond(400)
                    return
                if 'id' not in request:
                    self.respond(202)
                    return
                method = request.get('method')
                result = {}
                if method == 'initialize':
                    result = {'protocolVersion': '2025-06-18', 'capabilities': {'tools': {}},
                              'serverInfo': {'name': 'cascade', 'version': '1'}}
                elif method == 'tools/list':
                    result = {'tools': [{'name': t.name, 'description': t.description,
                              'inputSchema': t.parameters} for t in bridge.tools.values()]}
                elif method == 'tools/call':
                    call = PendingCall(request.get('params') or {})
                    try:
                        bridge.calls.put_nowait(call)
                    except queue.Full:
                        self.respond(503)
                        return
                    while not call.done.wait(0.1):
                        if bridge.closed.is_set():
                            self.respond(503)
                            return
                    result = call.result
                elif method != 'ping':
                    self.respond(200, {'jsonrpc': '2.0', 'id': request['id'],
                                      'error': {'code': -32601, 'message': 'Method not supported'}})
                    return
                self.respond(200, {'jsonrpc': '2.0', 'id': request['id'], 'result': result})
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
        self.thread.start()
        return self

    def descriptor(self):
        return {'type': 'http', 'name': 'cascade',
                'url': f'http://127.0.0.1:{self.server.server_port}/mcp',
                'headers': [{'name': 'Authorization', 'value': 'Bearer ' + self.token}]}

    def drain(self, execute):
        """Execute one queued call; return whether there was one."""
        try:
            call = self.calls.get_nowait()
        except queue.Empty:
            return False
        try:
            output = execute(call.params)
            call.result = {'content': [{'type': 'text', 'text': output}]}
            try:
                if isinstance(json.loads(output), dict) and 'error' in json.loads(output):
                    call.result['isError'] = True
            except (ValueError, TypeError):
                pass
        except BaseException:
            call.result = {'isError': True, 'content': [{'type': 'text', 'text': 'Cascade turn interrupted.'}]}
            raise
        finally:
            call.done.set()
        return True

    def close(self):
        self.closed.set()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=1)
