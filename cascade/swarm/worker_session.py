"""Task-local conversations survive verification retries and provider handoffs."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import uuid
from pathlib import Path

from ..runtime import ensure_private_dir, user_cache_path


class WorkerSession:
    def __init__(self):
        self.turns: list[dict] = []
        self.path = None
        self.metadata = {}
        self.current = None
        self.attempts_used = 0
        self.status = "running"
        self._lock = None

    @classmethod
    def create(cls, metadata):
        session = cls()
        root = ensure_private_dir(user_cache_path("worker-sessions"))
        session.path = root / (uuid.uuid4().hex + ".json")
        session.metadata = metadata
        session.acquire()
        try:
            session.save()
        except Exception:
            session.release()
            raise
        return session

    def acquire(self):
        """An OS lock is released even when a process dies without cleanup."""
        self._lock = self.path.with_suffix(".lock").open("a")
        try:
            if os.name == "nt":
                import msvcrt
                self._lock.write("0")
                self._lock.flush()
                self._lock.seek(0)
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.release()
            raise ValueError("This worker checkpoint is already in use") from exc

    def release(self):
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    @staticmethod
    def head(workspace):
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=workspace,
                                capture_output=True, text=True, timeout=10, check=True)
        return result.stdout.strip()

    def validate(self, workspace, task, command, max_iterations, max_rounds, *, require_attempt=True):
        meta = self.metadata
        root = Path(workspace).resolve()
        if (str(root) != meta["workspace"] or task != meta["task"] or command != meta["test_cmd"]):
            raise ValueError("Checkpoint task, verification command, or workspace does not match")
        if self.head(root) != meta["head"]:
            raise ValueError("Workspace Git HEAD changed since this worker started")
        if max_iterations > meta["max_iterations"] or max_rounds > meta["max_rounds"]:
            raise ValueError("Resume cannot increase the saved worker limits")
        if require_attempt and self.attempts_used >= max_iterations:
            raise ValueError("The worker's saved attempt limit is exhausted")
        for path in meta["test_snapshot"]:
            if root not in Path(path).resolve().parents:
                raise ValueError("A saved test path escapes the worker workspace")

    def finish(self, passed):
        self.status = "succeeded" if passed else "failed"
        try:
            self.save()
        finally:
            self.release()

    @classmethod
    def load(cls, path, *, allow_finished=False):
        session = cls()
        session.path = Path(path).expanduser().resolve()
        session.acquire()
        try:
            if session.path.stat().st_size > 16_000_000:
                raise ValueError("Worker checkpoint is too large")
            data = json.loads(session.path.read_text())
            statuses = {"running", "succeeded", "failed"} if allow_finished else {"running"}
            if data.get("version") != 1 or data.get("status") not in statuses:
                raise ValueError("Only an interrupted running worker can be resumed")
            session.status = data["status"]
            session.metadata = data["metadata"]
            session.attempts_used = data["attempts_used"]
            if not isinstance(session.attempts_used, int) or session.attempts_used < 0:
                raise ValueError("Invalid worker attempt count")
            session.turns = data["turns"]
            if data.get("current"):
                session.turns.append(data["current"])
            for turn in session.turns:
                turn["lane"] = tuple(turn["lane"])
            return session
        except Exception:
            session.release()
            raise

    def save(self):
        if self.path is None:
            return
        payload = json.dumps({"version": 1, "metadata": self.metadata,
                              "attempts_used": self.attempts_used, "status": self.status,
                              "turns": self.turns, "current": self.current}, ensure_ascii=False)
        temporary = self.path.with_suffix("." + uuid.uuid4().hex + ".tmp")
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def begin(self, provider, prompt):
        self.attempts_used += 1
        self.current = {"lane": self.lane(provider), "prompt": prompt,
                        "reply": "[Interrupted attempt: inspect the workspace before repeating actions.]",
                        "wire": {}, "evidence": ""}
        self.save()

    def checkpoint(self, provider, events):
        if self.current is None:
            return
        wire = getattr(provider, "last_wire_turn", {})
        self.current["wire"] = copy.deepcopy(wire)
        if wire.get("model"):
            self.current["lane"] = (*self.lane(provider)[:2], wire["model"])
        evidence = "\n".join(
            f"{e.kind}: {e.tool_name}({json.dumps(e.tool_input, default=str)[:2000]}): {str(e.tool_output)[:6000]}"
            for e in events if e.kind in {"tool_start", "tool_done"}
        )
        self.current["evidence"] = evidence[-32000:]
        self.save()

    @staticmethod
    def lane(provider) -> tuple:
        return (type(provider).__name__, getattr(provider, "base_url", ""), provider.config.model)

    def messages(self, provider, prompt: str) -> list[dict]:
        messages = []
        for turn in self.turns:
            messages.append({"role": "user", "content": turn["prompt"]})
            reply = {"role": "assistant", "content": turn["reply"]}
            if turn["lane"] == self.lane(provider) and turn["wire"]:
                reply["wire_turn"] = copy.deepcopy(turn["wire"])
            elif turn["evidence"]:
                reply["content"] += "\n[Previous tool evidence]\n" + turn["evidence"]
            messages.append(reply)
        messages.append({"role": "user", "content": prompt})
        return messages

    def record(self, provider, prompt, reply, events):
        wire = getattr(provider, "last_wire_turn", {})
        portable = getattr(provider, "last_portable_context", "")
        evidence = "\n".join(
            f"{e.tool_name}({json.dumps(e.tool_input, default=str)[:2000]}): {str(e.tool_output)[:6000]}"
            for e in events if e.kind == "tool_done"
        )
        lane = self.lane(provider)
        if isinstance(wire, dict) and wire.get("model"):
            lane = (*lane[:2], wire["model"])
        self.turns.append({
            "lane": lane, "prompt": prompt, "reply": reply,
            "wire": copy.deepcopy(wire) if isinstance(wire, dict) else {},
            "evidence": (portable or evidence)[-32000:],
        })
        # A retry budget bounds turn count, but individual outputs can be huge.
        # Keep whole exchanges; the latest brief repeats the task and constraints.
        while len(self.turns) > 1 and len(json.dumps(self.turns)) > 2_000_000:
            self.turns.pop(0)
        self.current = None
        self.save()
