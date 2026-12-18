"""Let the planning orchestrator read a prior run's durable record.

"Continue where I left off" is a question about the past: what did the last run
land, and what did it drop? The honest answer lives in the run's append-only log
-- the record the run wrote about itself -- not in the working tree, which may
have moved, and not in git, which cannot say which tasks failed or why. Diffing
the tree reconstructs *what changed*; it cannot reconstruct *what was attempted
and abandoned*, which is exactly what a resume has to know.

So the planning tool set gets one read-only tool that reads that log back and
folds it into a digest the orchestrator can act on: the objective, the base sha,
which tasks landed, which did not and why, and whether a leftover integration
patch is sitting there to apply. It is filesystem-backed via
:mod:`cascade.swarm.run_log` -- no app, no provider -- and never raises: a
missing or corrupt log reads back as a short "no such run" string rather than
taking the planning conversation down.

Workers do not get this tool. A worker is told what to do by the prompt the
orchestrator wrote; reasoning across prior runs is the orchestrator's job, so
the tool stays in the planning set alone. Mirrors the read-only-tool shape of
:mod:`cascade.swarm.consult` and :mod:`cascade.swarm.delegate`.
"""

from __future__ import annotations

from ..tools.schema import ToolDef, callable_to_tool_def
from .events import fold
from .lifecycle import TaskStatus
from .run_log import latest_run_id, load_run, records_from, runs_root


def _short(text: str, n: int) -> str:
    """The first *n* chars of an id/sha, for a human-sized reference."""
    return (text or "")[:n]


def _landed_by_task(records: list[dict]) -> dict[str, dict]:
    """Map each task id to its landing facts (files, dropped, integrated).

    The landing fact carries the task id in the record's top-level ``task``
    field rather than in ``data``, so it is read from there -- ``load_run`` only
    keeps the data dicts and cannot say which task each belongs to.
    """
    landed: dict[str, dict] = {}
    for record in records:
        if record.get("kind") == "landed":
            landed[record.get("task", "")] = record.get("data") or {}
    return landed


def _digest(run_id: str) -> str:
    """Fold a run's log into a summary the orchestrator can resume from."""
    details = load_run(run_id)
    if details is None:
        return (
            f"No such run: '{run_id}'. Nothing to read -- either the id is wrong "
            "or that run's log has been pruned."
        )

    resolved = details["run_id"]
    records = records_from(runs_root() / resolved / "log.jsonl")
    events = [e for e in (_event(r) for r in records) if e is not None]
    view = fold(events)
    landed_facts = _landed_by_task(records)

    lines: list[str] = []
    outcome = details["outcome"] or "unknown outcome"
    lines.append(f"Run {_short(resolved, 8)} -- {outcome}")
    lines.append(f"Objective: {details['objective'] or '(none recorded)'}")

    base_sha = _short(details["base_sha"], 12)
    if base_sha:
        lines.append(
            f"Built on base sha {base_sha}. If the working tree may have moved "
            "since, confirm the current HEAD before continuing."
        )

    for record in reversed(records):
        if record.get("kind") == "run_checkpoint":
            import shlex
            path = record.get("data", {}).get("path", "")
            lines.append("Graph checkpoint: " + path)
            lines.append("Resume with cascade-cli resume-run " + shlex.quote(path)
                         + " --provider NAME --orchestrator NAME (if used). This preserves saved limits.")
            break

    lines.append("")
    lines.append("Landed:")
    landed_rows = [
        _landed_line(task, landed_facts.get(task.task_id, {}))
        for task in view.tasks
        if task.status is TaskStatus.SUCCEEDED
    ]
    lines.extend(landed_rows or ["  Nothing landed."])

    lines.append("")
    lines.append("Did not land:")
    dropped_rows = [
        _dropped_line(task)
        for task in view.tasks
        if task.status in (TaskStatus.FAILED, TaskStatus.SKIPPED)
    ]
    lines.extend(dropped_rows or ["  Nothing dropped."])

    lines.append("")
    # Landing state first: a run that already reached the tree must not be told
    # to apply its patch again -- git would reject the replay with "patch does
    # not apply", which reads like the run itself broke.
    if details["landed_at"]:
        files = ", ".join(details["landed_files"]) or "files not recorded"
        lines.append(
            f"This run's changes were already applied to the working tree at "
            f"{details['landed_at']} ({files}). Do not apply them again."
        )
    elif details["integration_patch"]:
        lines.append(
            f"An integration patch is available; apply it with /apply {_short(resolved, 8)}."
        )
    else:
        lines.append("No integration patch was recorded for this run.")

    candidates = [record for record in records if record.get("kind") == "candidate"]
    if candidates:
        lines.append("Unverified candidates retained for inspection (not applied):")
        for record in candidates:
            patch = (record.get("data") or {}).get("patch_path")
            if patch:
                lines.append(f"  {record.get('task', '')}: {runs_root() / resolved / patch}")
    return "\n".join(lines)


def _event(record: dict):
    """A record's RunEvent, or None -- imported lazily to keep the top clean."""
    from .run_log import event_from_record

    return event_from_record(record)


def _landed_line(task, facts: dict) -> str:
    """One landed task: its description, the files it merged, any partial drop."""
    files = facts.get("files") or []
    detail = f" [{', '.join(files)}]" if files else ""
    dropped = facts.get("dropped") or []
    if dropped:
        detail += f" (partial land -- dropped {', '.join(dropped)})"
    return f"  {task.description}{detail}{_report_block(task)}"


def _dropped_line(task) -> str:
    """One task that did not land: description, whether it failed or was skipped."""
    verb = "failed" if task.status is TaskStatus.FAILED else "skipped"
    reason = task.reason or "no reason recorded"
    return f"  {task.description} -- {verb}: {reason}{_report_block(task)}"


def _report_block(task) -> str:
    """The worker's own report, indented under its task line, or nothing.

    The harness can say whether the tests passed; only the worker can say what
    it stubbed, skipped or assumed, so the orchestrator reads both.
    """
    report = (getattr(task, "report", "") or "").strip()
    if not report:
        return ""
    body = "\n".join(f"      {line}" for line in report.splitlines())
    return f"\n    Worker's report:\n{body}"


def build_read_run_log_tool() -> ToolDef:
    """A read-only ``read_run_log`` tool for the planning orchestrator."""

    def read_run_log(run_id: str = "") -> str:
        """Read a prior /cascade run's durable record to see what it landed and dropped.

        Use this when the request is to resume, continue, or build on earlier work: it reads that
        run's own append-only log -- the honest account of what was attempted -- so you reason over
        what actually landed and what was abandoned instead of re-deriving it by diffing the tree and
        git. The digest names the objective, the base sha the run built on, which tasks landed (and the
        files they merged), which did not land (with the reason each failed or was skipped), and whether
        a leftover integration patch can be applied.

        The record is the run's own; if the working tree may have moved since, confirm the current HEAD
        before continuing where it matters.

        Args:
            run_id: A run id or its 8-char prefix; omit to read the most recent run.
        """
        try:
            target = run_id.strip() or latest_run_id()
            if not target:
                return "No cascade runs have been recorded yet; there is nothing to resume."
            return _digest(target)
        except Exception as exc:  # noqa: BLE001 - a failed read is a string, not a crash
            return f"Could not read the run log: {exc}"

    return callable_to_tool_def("read_run_log", read_run_log, read_only=True)
