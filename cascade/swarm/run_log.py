"""The append-only record of one run: everything it did, written once, to disk.

A cascade run already keeps an in-memory event list, and two projections read it
(``fold`` for the live dock, ``transcript_lines`` for scrollback). That list is
enough to *render* a run; it is not enough to *account* for one. Three things a
run learns are consumed and thrown away before the events are built:

- what recon read out of the repository before planning,
- the test output of every failed verification attempt,
- which files actually landed when a partial integration dropped some.

None of those has an event, because none belongs on the dock or in the
transcript -- they are forensic, not narrative. But they are exactly what a
person asks for when a run went wrong and the summary does not explain why.

So this module writes a second sink alongside the event list: an append-only
JSONL log per run, one record per fact, plus sidecar files for blobs too large
to inline. It is additive and read back only after the fact -- nothing in a live
run depends on it, and a disk fault while logging must never take a run down.
That last rule is load-bearing and is why every write here is wrapped: the log
is a convenience, and losing it is strictly better than losing the run it
describes. The discipline (env-overridable root, never-raises writes, bounded
retention) is copied deliberately from :mod:`cascade.swarm.plan_store`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .events import (
    RunEvent,
    RunFinished,
    RunPhase,
    TaskAction,
    TaskDeclared,
    TaskEscalated,
    TaskFailed,
    TaskFinished,
    TaskSkipped,
    TaskStarted,
)

# Matches plan_store's plan retention: keep the last N runs, prune the rest.
_KEEP = 50

# An event's kind in the log is its class name, so a record round-trips back to
# the event it came from without a second naming scheme drifting out of sync.
_EVENT_CLASSES: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        RunPhase,
        TaskDeclared,
        TaskStarted,
        TaskAction,
        TaskFinished,
        TaskFailed,
        TaskEscalated,
        TaskSkipped,
        RunFinished,
    )
}

# JSON has no tuple. These event fields are tuples that the projections compare
# by exact value (a TaskView with a list ``depends_on`` is not equal to one with
# a tuple), so they must be restored to tuples when a record is read back.
_TUPLE_FIELDS = frozenset({"depends_on", "failing_tests"})


def runs_root() -> Path:
    """Where run logs live.

    ``CASCADE_RUN_LOG_ROOT`` redirects the whole store, exactly like
    plan_store's ``CASCADE_PLAN_ROOT`` -- the test suite points it at a tmp dir
    so a run under test never deposits records in the user's real cache.
    """
    override = os.environ.get("CASCADE_RUN_LOG_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache_home).expanduser() if xdg_cache_home else Path.home() / ".cache"
    return base / "cascade" / "runs"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_head(root: str = ".") -> str:
    """The repo's current HEAD sha, or '' when there is none.

    Never raises: a run log without a base sha is a smaller record, not a failed
    run. Used both here (the ``run_started`` record) and by the caller that
    annotates the ledger, so a run can be tied back to the commit it started on.
    """
    try:
        out = subprocess.run(
            ["git", "-C", root or ".", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def event_record(event: RunEvent) -> dict[str, Any]:
    """The record fields a RunEvent contributes to the log.

    ``data`` is exactly the event's init fields, so the record reconstructs the
    event with no hand-written per-type mapping to fall out of sync. ``appended``
    is carried through unchanged -- the log preserves the same past/present
    distinction the transcript relies on.
    """
    data = {f.name: getattr(event, f.name) for f in fields(event) if f.init}
    return {
        "kind": type(event).__name__,
        "task": getattr(event, "task_id", "") or "",
        "appended": event.appended,
        "data": data,
    }


def event_from_record(record: dict[str, Any]) -> Optional[RunEvent]:
    """Rebuild the RunEvent a record came from, or None for a non-event record.

    recon / attempt / landed / run_started / run_finished records have no
    corresponding event and return None, so a caller reconstructing the event
    stream can filter them out with a single ``is not None`` check.
    """
    cls = _EVENT_CLASSES.get(record.get("kind", ""))
    if cls is None:
        return None
    data = dict(record.get("data") or {})
    for name in _TUPLE_FIELDS:
        if name in data and isinstance(data[name], list):
            data[name] = tuple(data[name])
    return cls(**data)


def records_from(log_path: "str | Path") -> list[dict[str, Any]]:
    """Every record in a log file, in order. A missing file reads as empty."""
    try:
        text = Path(log_path).read_text(encoding="utf-8")
    except OSError:
        return []
    records = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # A hard exit can tear the last append. Keep the raw fragment for
            # forensics, but it cannot hide valid records before/after recovery.
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


class RunLog:
    """One run's append-only JSONL log, plus its patch and attempt sidecars.

    One process writes one run's log, so a single in-process lock serialises
    every append -- no fcntl, no cross-process contention to reason about. The
    lock also assigns ``seq``, which is therefore gap-free and total even when a
    wave of worker threads appends at once; and because each record is written
    with one ``write`` under that lock, lines never interleave or tear.

    Never raises. Construction that cannot create the directory leaves the log
    inert (every append silently no-ops) rather than failing; a write that hits
    a full disk is swallowed. The log is a convenience and losing it is strictly
    better than losing the run.
    """

    def __init__(self, run_id: str = "") -> None:
        self.run_id = run_id or uuid.uuid4().hex[:16]
        self._lock = threading.Lock()
        self._seq = 0
        self._dir = runs_root() / self.run_id
        self._log_path = self._dir / "log.jsonl"
        self._fh = self._open()
        if self._log_path.exists():
            try:
                self._seq = max((r.get("seq", -1) for r in records_from(self._log_path)), default=-1) + 1
            except (OSError, ValueError):
                pass

    def _open(self):
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            _prune(runs_root())
            # Append mode: even if a run dir is somehow reused, existing records
            # are never truncated -- the log is meant to be immutable history.
            needs_newline = False
            if self._log_path.exists() and self._log_path.stat().st_size:
                with self._log_path.open("rb") as previous:
                    previous.seek(-1, 2)
                    needs_newline = previous.read(1) != b"\n"
            handle = open(self._log_path, "a", encoding="utf-8")
            if needs_newline:
                handle.write("\n")
                handle.flush()
            return handle
        except Exception:
            return None

    @property
    def path(self) -> str:
        return str(self._log_path)

    def append(
        self,
        kind: str,
        *,
        task: str = "",
        actor: str = "",
        body: str = "",
        appended: bool = True,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Write one record. Large blobs belong in a sidecar, referenced by path
        in ``data`` -- keep the record itself small and greppable."""
        with self._lock:
            seq = self._seq
            self._seq += 1
            if self._fh is None:
                return
            record = {
                "seq": seq,
                "ts": _utc_now(),
                "run_id": self.run_id,
                "kind": kind,
                "task": task,
                "actor": actor,
                "appended": appended,
                "body": body,
                "data": data or {},
            }
            try:
                self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._fh.flush()
            except Exception:
                pass

    def append_event(self, event: RunEvent) -> None:
        """Log a RunEvent as the second sink beside the in-memory event list."""
        record = event_record(event)
        self.append(
            kind=record["kind"],
            task=record["task"],
            appended=record["appended"],
            data=record["data"],
        )

    def write_patch(self, task_id: str, diff: str) -> str:
        """Write a task's diff to ``patches/<task_id>.diff``; return its relative
        path (or '' on failure) for a record to reference."""
        return self._write_sidecar(Path("patches") / f"{task_id}.diff", diff)

    def write_run_patch(self, diff: str) -> str:
        """Write the whole run's merged integration diff to ``integration.diff``;
        return its relative path (or '' on failure).

        The task sidecars record what each task produced in isolation; this one
        records what the run actually merged. It is the durable copy of the
        integration worktree's diff -- the worktree is cleaned up after the run,
        but the run-log dir is kept, so ``/apply`` lands from here rather than
        depending on a worktree that may already be gone. Mirrors write_patch."""
        return self._write_sidecar(Path("integration.diff"), diff)

    def write_attempt(self, task_id: str, n: int, text: str) -> str:
        """Write one attempt's test output to ``attempts/<task_id>-<n>.txt``;
        return its relative path (or '' on failure)."""
        return self._write_sidecar(Path("attempts") / f"{task_id}-{n}.txt", text)

    def _write_sidecar(self, rel: Path, text: str) -> str:
        """Write a blob beside the log and return its path relative to the run
        dir. Kept out of the JSONL so records stay small; '' means it could not
        be written and the referencing record should carry no path."""
        try:
            target = self._dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text or "", encoding="utf-8")
            return str(rel)
        except Exception:
            return ""


def _resolve_run_dir(run_id: str) -> Optional[Path]:
    """The run dir for *run_id*, resolving an unambiguous prefix.

    The exit screen advertises ``/apply <id[:8]>`` -- the first 8 chars of the
    16-char run id -- so a user types the prefix they were shown. Resolve an
    exact id first, then a unique prefix; an ambiguous or absent prefix is None
    so the caller reports 'no such run' rather than landing the wrong one.
    """
    run_id = (run_id or "").strip()
    # An id names a dir inside the runs root and nothing else: read_run_log is
    # model-callable and /apply takes user text, so "../x" or an absolute path
    # must not resolve to a log planted elsewhere on disk.
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        return None
    root = runs_root()
    exact = root / run_id
    if exact.is_dir():
        return exact
    try:
        matches = [
            p for p in root.iterdir() if p.is_dir() and p.name.startswith(run_id)
        ]
    except OSError:
        return None
    return matches[0] if len(matches) == 1 else None


# A landed run records the fact in a sidecar rather than in log.jsonl: the log
# is immutable history written by the run itself, and landing happens after the
# run is over, from a different process lifetime. Keeping it out of the log also
# means reading "has this landed?" costs one small file, not a full log parse.
_LANDED = "landed.json"


def landed_state(run_id: str) -> Optional[dict[str, Any]]:
    """When and what a run landed, or None if it never has.

    Never raises: an unreadable or corrupt sidecar reads as "not landed", which
    is the answer that lets the user retry rather than the one that blocks them.
    """
    run_dir = _resolve_run_dir(run_id)
    return _landed_state_of(run_dir) if run_dir is not None else None


def _landed_state_of(run_dir: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads((run_dir / _LANDED).read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def mark_landed(run_id: str, files: "tuple[str, ...] | list[str]" = ()) -> str:
    """Record that a run's integration diff reached a working tree.

    Returns the ISO timestamp written, or '' when it could not be recorded.
    This is what makes landing idempotent: a diff already applied to the tree it
    was built for will not apply a second time -- git rejects it with "patch
    does not apply" -- so a second attempt has to be refused with an
    explanation rather than attempted and reported as a failure.
    """
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return ""
    stamp = _utc_now()
    try:
        (run_dir / _LANDED).write_text(
            json.dumps({"landed_at": stamp, "files": list(files)}),
            encoding="utf-8",
        )
    except Exception:
        return ""
    return stamp


def load_run(run_id: str) -> Optional[dict[str, Any]]:
    """Read back one run's durable facts, or None if the run dir is absent.

    Returns what ``/apply`` needs to land a finished run without the (already
    cleaned-up) integration worktree: the merged ``integration_patch`` text, the
    ``base_sha`` the run started on so staleness can be judged, and the plan /
    objective / per-task landed records for context. Never raises -- a run whose
    log is corrupt reads as an empty run rather than taking the command down.
    """
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return None
    try:
        records = records_from(run_dir / "log.jsonl")
        started = next((r for r in records if r.get("kind") == "run_started"), {})
        finished = next(
            (r for r in reversed(records) if r.get("kind") == "run_finished"), {}
        )
        landed = [
            (r.get("data") or {}) for r in records if r.get("kind") == "landed"
        ]
        started_data = started.get("data") or {}
        finished_data = finished.get("data") or {}
        try:
            patch_text: Optional[str] = (run_dir / "integration.diff").read_text(
                encoding="utf-8"
            )
        except OSError:
            patch_text = None
        landing = _landed_state_of(run_dir) or {}
        return {
            "run_id": run_dir.name,
            "landed_at": landing.get("landed_at", ""),
            "landed_files": tuple(landing.get("files") or ()),
            "base_sha": started_data.get("base_sha", ""),
            "plan_path": started_data.get("plan_path", ""),
            "objective": started_data.get("objective", "") or started.get("body", ""),
            "integration_patch": patch_text,
            "outcome": finished_data.get("outcome", ""),
            "verification_passed": finished_data.get("verification_passed"),
            "objective_complete": finished_data.get("objective_complete"),
            "landed": landed,
        }
    except Exception:
        return None


def _run_dirs() -> list[Path]:
    """Every run directory, or an empty list when the store is unreadable."""
    try:
        return [p for p in runs_root().iterdir() if p.is_dir()]
    except OSError:
        return []


def latest_run_id() -> str:
    """The newest run's id (by dir mtime), or '' when no run has been logged.

    "The most recent run" means exactly that, landed or not: this is what
    ``read_run_log`` resolves an omitted id to, and "continue where I left off"
    asks about the run that just finished -- which, now that a run lands itself,
    is usually a landed one. Bare ``/apply`` asks a different question and has
    its own lookup below.
    """
    fresh = _run_dirs()
    if not fresh:
        return ""
    return max(fresh, key=lambda p: p.stat().st_mtime).name


def latest_unlanded_run_id() -> str:
    """The newest run that has not reached a working tree, or ''.

    Bare ``/apply`` means "land the thing I just finished"; a run already in the
    tree is not that, and re-offering it is how the same diff got applied onto
    itself and failed with git's "patch does not apply". Kept separate from
    :func:`latest_run_id` because the resume tool's "most recent run" must still
    mean the most recent run. Naming a landed run by id still finds it -- that
    path answers "already applied" deliberately.
    """
    fresh = [p for p in _run_dirs() if _landed_state_of(p) is None]
    if not fresh:
        return ""
    return max(fresh, key=lambda p: p.stat().st_mtime).name


def _prune(root: Path) -> None:
    """Keep the most recent ``_KEEP`` run dirs, remove the rest.

    Run dirs are named by run id, not by time, so age is read from mtime rather
    than the name (plan_store can sort by name because its names are stamped).
    """
    try:
        run_dirs = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return
    run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in run_dirs[_KEEP:]:
        shutil.rmtree(stale, ignore_errors=True)


__all__ = [
    "RunLog",
    "runs_root",
    "git_head",
    "records_from",
    "event_record",
    "event_from_record",
    "load_run",
    "latest_run_id",
    "latest_unlanded_run_id",
    "landed_state",
    "mark_landed",
]
