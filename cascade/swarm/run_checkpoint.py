"""Durable execution state for a cascade graph, separate from its forensic log."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

from ..runtime import ensure_private_dir, user_cache_path
from .dag import CascadeTask, Plan
from .worker_session import WorkerSession
from .worktree import PreparedWorktree, WorktreeManager


def plan_data(plan):
    return {"tasks": [asdict(t) for t in plan], "notes": plan.notes}


def task_from(data):
    return CascadeTask(
        **{**data, "depends_on": tuple(data["depends_on"]), "owns": tuple(data["owns"])}
    )


def plan_from(data):
    return Plan(tuple(task_from(t) for t in data["tasks"]), notes=data["notes"])


def fingerprint(manager):
    digest = hashlib.sha256(
        manager._git(["diff", "--binary", "HEAD"], cwd=manager.repo_root).encode()
    )
    for relative in manager._list_untracked_files():
        digest.update(relative.encode())
        digest.update((Path(manager.repo_root) / relative).read_bytes())
    return digest.hexdigest()


class RunCheckpoint(WorkerSession):
    def __init__(self):
        super().__init__()
        self.mutex = threading.RLock()

    @classmethod
    def create_run(cls, metadata):
        obj = cls()
        obj.path = ensure_private_dir(user_cache_path("run-checkpoints")) / (
            uuid.uuid4().hex + ".json"
        )
        obj.metadata = {"kind": "cascade-run", **metadata}
        obj.acquire()
        return obj

    @classmethod
    def load(cls, path):
        obj = cls()
        obj.path = Path(path).expanduser().resolve()
        obj.acquire()
        try:
            if obj.path.stat().st_size > 32_000_000:
                raise ValueError("Run checkpoint is too large")
            data = json.loads(obj.path.read_text())
            if data.get("version") != 1 or data.get("status") != "running":
                raise ValueError("Only an interrupted run can be resumed")
            obj.metadata = data["metadata"]
            if obj.metadata.get("kind") != "cascade-run":
                raise ValueError("Not a cascade run checkpoint")
            return obj
        except BaseException:
            obj.release()
            raise

    def update(self, **fields):
        with self.mutex:
            self.metadata.update(fields)
            self.save()

    def task_update(self, table, task_id, value):
        with self.mutex:
            self.metadata.setdefault(table, {})[task_id] = value
            self.save()

    def capture_manager(self, manager):
        return {
            "repo_root": manager.repo_root,
            "temp_root": manager.temp_root,
            "source_patch": manager._source_patch,
            "untracked_files": manager._untracked_files,
            "baselines": dict(manager._baseline_refs),
            "prepared": {k: asdict(v) for k, v in manager._prepared.items()},
        }

    def restore_manager(self):
        meta = self.metadata
        data = meta["manager"]
        obj = WorktreeManager.__new__(WorktreeManager)
        obj.cwd = obj.repo_root = data["repo_root"]
        obj.diff_excerpt_chars = 6000
        obj.temp_root = data["temp_root"]
        obj._source_patch = data["source_patch"]
        obj._untracked_files = tuple(data["untracked_files"])
        obj._baseline_refs = dict(data["baselines"])
        obj._prepared = {k: PreparedWorktree(**v) for k, v in data["prepared"].items()}
        if (
            WorkerSession.head(obj.repo_root) != meta["base_sha"]
            or fingerprint(obj) != meta["source_fingerprint"]
        ):
            raise ValueError("Source checkout changed since the run started; resume refused")
        for item in obj._prepared.values():
            path = Path(item.path).resolve()
            if (
                not path.is_relative_to(Path(obj.temp_root).resolve())
                or not (path / ".git").is_file()
            ):
                raise ValueError(
                    "A retained run worktree is missing or outside its saved directory"
                )
        # Never roll back a retained tree: a crash may have interrupted an apply.
        # Start a fresh integration tree at the last durably recorded commit.
        original = meta["integration_path"]
        name = "_integration_recovery_" + uuid.uuid4().hex[:8]
        path = str(Path(obj.temp_root) / name)
        obj._git(
            ["worktree", "add", "--detach", path, meta["integration_commit"]], cwd=obj.repo_root
        )
        obj._prepared[name] = PreparedWorktree(name, path)
        obj._baseline_refs[path] = obj._baseline_refs[original]
        return obj, path
