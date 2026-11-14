"""Bounded, cancellable ACP JSON-RPC transport for a local agent process.

Only the caller thread dispatches requests and callbacks. Reader threads drain
pipes; a nonblocking writer prevents a stalled child from wedging cancellation.
"""
from __future__ import annotations

import json
import os
import queue
import select
import signal
import subprocess
import threading
import time

MAX_MESSAGE = 8 * 1024 * 1024


class AcpError(RuntimeError):
    pass


class AcpTurnCeilingError(AcpError):
    """The absolute turn ceiling was exhausted while the agent kept working.

    Terminal for the turn: replaying it -- on this provider or any other --
    would replay the same overrun. Raised only by the ceiling check below.
    """


class AcpRpcError(AcpError):
    def __init__(self, method, code):
        self.code = code
        super().__init__(f"ACP {method} failed (code {code}). Check account access and selected model.")


class AcpProcess:
    def __init__(self, command, *, cwd, env, check_cancel=lambda: None, on_stderr=None):
        self.command, self.cwd, self.env = command, cwd, env
        self.check_cancel = check_cancel
        self.on_stderr = on_stderr
        self.proc = None
        self.queue = queue.Queue(maxsize=256)
        self.closed = threading.Event()
        self.overflow = threading.Event()
        self.sequence = 0
        self.threads = []

    def start(self):
        self.check_cancel()
        self.proc = subprocess.Popen(self.command, cwd=self.cwd, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=os.name == 'posix', bufsize=0)
        os.set_blocking(self.proc.stdin.fileno(), False)
        for pipe, kind in ((self.proc.stdout, 'message'), (self.proc.stderr, 'stderr')):
            t = threading.Thread(target=self._read, args=(pipe, kind), daemon=True)
            self.threads.append(t)
            t.start()
        return self

    def _read(self, pipe, kind):
        # Buffered readline with an explicit cap, including unterminated lines.
        import io
        stream = io.BufferedReader(pipe)
        try:
            while not self.closed.is_set():
                line = stream.readline(MAX_MESSAGE + 1)
                if not line:
                    break
                if len(line) > MAX_MESSAGE:
                    self.overflow.set()
                    break
                value = line.decode('utf-8', errors='replace')
                if kind == 'message':
                    try:
                        value = json.loads(value)
                        if not isinstance(value, dict):
                            raise ValueError()
                    except ValueError:
                        self.overflow.set()
                        break
                try:
                    self.queue.put((kind, value), timeout=0.2)
                except queue.Full:
                    self.overflow.set()
                    break
        finally:
            if kind == 'message':
                try:
                    self.queue.put(('eof', None), timeout=0.2)
                except queue.Full:
                    self.overflow.set()

    def send(self, message):
        data = (json.dumps(message, ensure_ascii=False) + '\n').encode()
        if len(data) > MAX_MESSAGE:
            raise AcpError('ACP request exceeds the message size limit; compact the conversation')
        deadline = time.monotonic() + 15
        while data:
            self.check_cancel()
            if self.proc.poll() is not None or self.closed.is_set():
                raise AcpError('ACP agent exited before accepting the request')
            if time.monotonic() > deadline:
                raise AcpError('ACP agent stopped accepting input')
            _, ready, _ = select.select([], [self.proc.stdin], [], 0.1)
            if ready:
                try:
                    n = os.write(self.proc.stdin.fileno(), data[:65536])
                    data = data[n:]
                except BlockingIOError:
                    pass
                except OSError as exc:
                    raise AcpError('ACP input pipe closed') from exc

    def request(self, method, params, *, timeout=90, ceiling=None, tick=lambda: False,
                notification=lambda m: None, incoming=lambda m: None):
        """``timeout`` bounds silence, not work: the deadline restarts on every
        agent message and every bridged call ``tick`` reports executing. Stderr
        does not count; a wedged agent can keep logging. ``ceiling``, when set,
        bounds the whole request however busy the agent stays."""
        self.sequence += 1
        rid = self.sequence
        self.send({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params})
        started = time.monotonic()
        deadline = started + timeout
        while True:
            self.check_cancel()
            if tick():
                deadline = time.monotonic() + timeout
            if self.overflow.is_set():
                raise AcpError('ACP agent sent malformed or excessive output')
            if ceiling is not None and time.monotonic() - started >= ceiling:
                raise AcpTurnCeilingError(f'ACP {method} ran past its {ceiling:g}-second ceiling; the agent was stopped')
            if time.monotonic() >= deadline:
                raise AcpError(f'ACP {method} timed out: no activity from the agent for {timeout:g} seconds; '
                               'the agent was stopped')
            try:
                kind, value = self.queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == 'stderr':
                if self.on_stderr:
                    self.on_stderr(value)
                continue
            if kind == 'eof':
                if self.overflow.is_set():
                    raise AcpError('ACP agent sent malformed or excessive output')
                raise AcpError(f'ACP agent exited during {method}; no completed result received')
            deadline = time.monotonic() + timeout
            if 'method' in value:
                if 'id' in value:
                    result = incoming(value)
                    reply = {'jsonrpc': '2.0', 'id': value['id']}
                    if result is None:
                        reply['error'] = {'code': -32601, 'message': 'Client method not supported'}
                    else:
                        reply['result'] = result
                    self.send(reply)
                else:
                    notification(value)
                continue
            if value.get('id') != rid:
                raise AcpError('ACP received an unexpected response ID')
            if 'error' in value:
                raise AcpRpcError(method, (value.get('error') or {}).get('code'))
            result = value.get('result')
            if not isinstance(result, dict):
                raise AcpError(f'ACP {method} returned an invalid result')
            return result

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        if self.proc is None:
            return
        # Signal the whole group even if the direct child has already exited.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                if os.name == 'posix':
                    os.killpg(self.proc.pid, sig)
                elif self.proc.poll() is None:
                    (self.proc.terminate if sig == signal.SIGTERM else self.proc.kill)()
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
            if sig == signal.SIGKILL:
                break
        for t in self.threads:
            t.join(timeout=1)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe and not pipe.closed:
                pipe.close()
