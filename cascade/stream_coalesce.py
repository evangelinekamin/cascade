"""One coalescing policy for streamed text, shared by the TUI and the provider.

Streaming providers emit many tiny fragments; crossing each one into the TUI
thread (a ``call_from_thread`` hop plus a ``StreamMessage`` re-layout) at token
rate starves the UI. Both the streaming chat path (``MainScreen._coalesce_
stream_chunks``) and the tool-loop's ``text_delta`` events batch fragments the
same way -- so the batching rule lives here once, not copied per call site.

``ChunkCoalescer`` is the push/flush shape a callback needs (the provider calls
``on_delta`` and cannot pull from a generator); the generator path is expressed
on top of it so there is a single policy.
"""

import time
from typing import Iterator

# A first fragment is emitted immediately for fast feedback; subsequent ones are
# gathered until either this much wall-clock passes or this many characters
# accumulate. 30ms keeps the hop rate off the UI thread's back while staying
# imperceptible; 1024 chars caps a burst so a fast provider cannot outrun the
# interval and buffer an unbounded paragraph.
STREAM_BATCH_INTERVAL_SECONDS = 0.03
STREAM_BATCH_MAX_CHARS = 1024


class ChunkCoalescer:
    """Batch streamed fragments under a time+size policy, push/flush style.

    ``push`` returns the text ready to emit right now (possibly empty); ``flush``
    returns whatever is still buffered at end of stream. Not thread-safe: one
    coalescer belongs to one stream on one thread.
    """

    def __init__(
        self,
        interval: float = STREAM_BATCH_INTERVAL_SECONDS,
        max_chars: int = STREAM_BATCH_MAX_CHARS,
    ) -> None:
        self._interval = interval
        self._max_chars = max_chars
        self._pending: list[str] = []
        self._pending_chars = 0
        # Seed so the very first fragment always clears the interval gate.
        self._last_emit = -interval

    def push(self, chunk: str, now: float | None = None) -> str:
        """Fold one fragment in; return the batch to emit now, or ``""``."""
        if not chunk:
            return ""
        now = time.monotonic() if now is None else now
        # Nothing buffered and the interval has elapsed: emit immediately so the
        # first token of a fresh burst reaches the screen without delay.
        if not self._pending and (now - self._last_emit) >= self._interval:
            self._last_emit = now
            return chunk
        self._pending.append(chunk)
        self._pending_chars += len(chunk)
        if (
            self._pending_chars >= self._max_chars
            or (now - self._last_emit) >= self._interval
        ):
            self._last_emit = now
            return self._drain()
        return ""

    def flush(self) -> str:
        """Return any buffered remainder, emptying the buffer."""
        return self._drain()

    def _drain(self) -> str:
        if not self._pending:
            return ""
        out = "".join(self._pending)
        self._pending.clear()
        self._pending_chars = 0
        return out


def coalesce_stream_chunks(chunks: Iterator[str]) -> Iterator[str]:
    """Generator form of the policy: batch an iterator of fragments."""
    coalescer = ChunkCoalescer()
    for chunk in chunks:
        batch = coalescer.push(chunk)
        if batch:
            yield batch
    tail = coalescer.flush()
    if tail:
        yield tail
