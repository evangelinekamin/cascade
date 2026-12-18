"""Keep synchronous HTTP waits cancellable without running tools off-thread.

Only network operations run on the daemon. A cancelled request never delivers
late model output to the caller. Socket shutdown interrupts ordinary HTTP reads;
custom transports/DNS that cannot be interrupted finish in the background and
have their responses closed. Their unreported usage remains unknown.
"""

from __future__ import annotations

import queue
import socket
import threading
from contextlib import contextmanager

import httpx


class InterruptibleHTTP:
    def __init__(self, check_cancelled=None):
        self.check = check_cancelled
        self.jobs = queue.Queue()
        self.results = queue.Queue()
        self.stopped = threading.Event()
        self.sockets = []
        self.thread = None

    def __enter__(self):
        return self

    def trace(self, name, info):
        stream = info.get("return_value")
        if name.endswith(("connect_tcp.complete", "start_tls.complete")):
            self.track(stream)

    def track(self, stream):
        if stream is None:
            return
        try:
            sock = stream.get_extra_info("socket")
            if sock is not None:
                self.sockets.append(sock)
                if self.stopped.is_set():
                    self._shutdown(sock)
        except (AttributeError, OSError):
            pass

    @staticmethod
    def _shutdown(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                value = job()
                extensions = getattr(value, "extensions", {})
                if isinstance(extensions, dict):
                    self.track(extensions.get("network_stream"))
                if self.stopped.is_set():
                    close = getattr(value, "close", None)
                    if callable(close):
                        close()
                    return
                self.results.put((True, value))
            except BaseException as exc:
                self.results.put((False, exc))

    def call(self, function, *args, **kwargs):
        if self.check is None:
            return function(*args, **kwargs)
        self.check()
        if self.thread is None:
            self.thread = threading.Thread(target=self._work, daemon=True, name="cascade-http")
            self.thread.start()
        self.jobs.put(lambda: function(*args, **kwargs))
        while True:
            self.check()
            try:
                ok, value = self.results.get(timeout=0.05)
                try:
                    self.check()
                except BaseException:
                    if ok and callable(getattr(value, "close", None)):
                        value.close()
                    raise
                if ok:
                    return value
                raise value
            except queue.Empty:
                continue

    def lines(self, response):
        iterator = response.iter_lines()
        sentinel = object()
        while True:
            line = self.call(next, iterator, sentinel)
            if line is sentinel:
                return
            yield line

    def abort(self):
        self.stopped.set()
        for sock in self.sockets:
            self._shutdown(sock)

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.abort()
        self.stopped.set()
        self.jobs.put(None)
        while True:
            try:
                ok, value = self.results.get_nowait()
            except queue.Empty:
                break
            if ok and callable(getattr(value, "close", None)):
                value.close()


class _ResponseView:
    def __init__(self, response, io):
        self.response, self.io = response, io

    def __getattr__(self, name):
        return getattr(self.response, name)

    def iter_lines(self):
        yield from self.io.lines(self.response)

    def read(self):
        return self.io.call(self.response.read)

    def close(self):
        self.io.abort()
        self.response.close()




@contextmanager
def interruptible_stream(client, check_cancelled, *args, **kwargs):
    with InterruptibleHTTP(check_cancelled) as io:
        if isinstance(client, httpx.Client):
            kwargs["extensions"] = {**kwargs.get("extensions", {}), "trace": io.trace}
        context = client.stream(*args, **kwargs)
        response = io.call(context.__enter__)
        try:
            yield _ResponseView(response, io)
        except BaseException:
            io.abort()
            raise
        finally:
            context.__exit__(None, None, None)
