# Presenting a `/cascade` run

Design input for how a multi-agent run appears in the transcript. Consulted
Kimi K2 (`kimi -p`, 2026-08-03) on the presentation problem specifically;
its recommendations are recorded here because several of them constrain the
executor's event shape, so they need to land before the executor is built,
not after.

Companion to [cascade-orchestration-plan.md](cascade-orchestration-plan.md),
which covers the orchestration itself.

## The governing principle

> The transcript is an audit log that happens to have a live dashboard parked
> at the bottom of it.

Keep those two things separate and most of the rest follows. Cascade already
has the structure this needs -- the bottom chrome is a dock, guarded by
`tests/test_bottom_chrome.py`, and the transcript above it is a flow.

## In-place versus appended

The rule: **an in-place region may only ever show current state; anything that
is a fact about the past must be appended.**

| Appended (immutable) | In place (docked) |
| --- | --- |
| Task completions, with duration | Elapsed time, task counts |
| Failures, with the reason | Per-worker last-action tail |
| Escalation events | Spinners, running-row elapsed |
| Final summary, costs, diffstat | -- |

Heuristic: if the user would ever `grep` the scrollback for it, append it. If
they would only glance at it, dock it.

Both failure modes are real. Too much in-place and scrollback diverges from the
screen -- the user scrolls up mid-run, sees a task marked running that the
dashboard shows as done, and stops trusting the display. Too much appended and
15 agents ticking status produce thousands of lines that bury the events that
matter.

## Primary layout: a flat checklist, not a tree

A DAG is not a tree. The moment subtask 7 depends on 2 and 5, an ASCII tree
either duplicates nodes or draws crossing edges, and it restructures as the
orchestrator adds tasks -- which violates scrollback stability. Dependencies
belong in a compact suffix (`needs 2,5`), not in layout geometry.

Rejected alternatives and why:

- **Per-agent progress table** -- columns imply comparable metrics across rows,
  but one agent is writing a migration and another is stuck retrying. Invites
  fake precision.
- **Live gantt** -- bars rescale and reorder constantly. Good *post-run*
  artifact, bad live metaphor.

```
  cascade: "add rate limiting to the api"          02:14
  ─────────────────────────────────────────────
  ✓  1. plan routes + middleware order          (8s)
  ✓  2. rate-limit core + token bucket          (41s)
  ▸  3. wire middleware into app.py             running 0:37 · glm-5.2
  ▸  4. per-route limit config                  running 1:12 · deepseek
  ◌  5. tests for limiter                       needs 2
  ◌  6. tests for config                        needs 4
  !  7. redis backend adapter                   retry 2 · escalated to opus
  ─────────────────────────────────────────────
  3  app.py:42 wired RateLimiter(max=100, window=60s)
  4  created config/ratelimit.toml
  7  verify failed: 2 tests · ConnectionRefused → retrying with opus
```

Finished rows sink out of the dock and into the transcript as appended history.
Visually the checklist appears to drop lines into scrollback, which is exactly
the right mental model.

Number every task. Descriptions collide -- the orchestrator will phrase two
subtasks near-identically -- so every log line, failure and summary references
the number, not the text.

## Detail per agent: one line, escalating on demand

Nobody has ever successfully read interleaved raw streams from six agents. Do
not offer it, even as an option. The default is one line per running worker
showing its *last meaningful action* (tool call, file touched), not model
output.

1. Tail line -- last action, zero interaction.
2. Expand a row -- last ~20 lines inline, bracketed.
3. Full-screen single-agent view -- complete log plus diffstat. Where debugging
   happens.
4. Files on disk -- the terminal is never the archive of record.

## Failure and escalation

First failure is normal; the architecture assumes it. Repeated failure is the
signal. So: appended (it is a fact), compact, and **always with the reason**.

```
  !  7. redis adapter — verify failed (2 tests)
       └─ test_redis_conn: ConnectionRefused
       └─ escalating: glm-5.2 → opus, retry 1/2
```

- Three lines maximum. "Retrying" without "why" is the fastest way to lose the
  user's trust.
- Escalation is a product event, not an implementation detail -- the bill just
  changed, so the transcript says so.
- Retry 1 quiet, retry 2 amber, retry 3 stops and asks. A swarm that silently
  burns twenty minutes of Opus retrying a structurally broken task is a cost
  incident, not a retry.
- A persistent retry count in the header, so escalation stays visible after the
  event scrolls away.

## After the run

Live regions vanish -- nothing in scrollback may look like it is still running.
An immutable summary block is appended:

```
  ── cascade done ──────────────────────────── 04:37 · 14 tasks · 2 retries
  ✓ 12 tasks   ✗ 1 failed (redis adapter)   ◌ 1 cancelled
  changed: 9 files (+412 −87) across 5 worktrees
  verify: 47/49 pass (2 pre-existing failures in tests/auth)
  escalations: task 7 glm→opus (recovered), task 11 failed after 2 retries
  logs: .cascade/run-a4f2/    land: git merge cascade/a4f2
```

Successes collapse to one line each; **failures stay expanded**, because that
is precisely the information the user needs next. The summary must state the
unmerged state explicitly -- which worktree holds the work and the one command
to land it.

A static gantt is a good artifact *here*, where nothing redraws again.

## Anti-patterns

- **Fake progress percentages.** Agents have no meaningful progress; a percent
  derived from token count is wrong in both directions. Last-action and elapsed
  time are both true.
- **Interleaved raw streams** with `[agent-4]` prefixes. Every first draft does
  this. Fine at two agents, hopeless at six.
- **Spinner-only long phases.** Orchestrator decomposition takes 30-90s; shown
  as a bare `planning...` users Ctrl-C at 45s assuming a hang. Show the
  sub-activity: `planning: drafted 9 subtasks, refining deps`.
- **Retry storms at full verbosity.** Noise ends up scaling with the least
  healthy part of the system -- exactly backwards.
- **Silent escalation.** Cost doubles, transcript never says why.
- **Emoji soup per agent.** Illegible at 15 rows. Two or three glyphs, used
  consistently. (Also against house style.)
- **Collapsing everything on completion.** The user who stepped away for coffee
  has no idea what happened. The transcript is the audit trail; it has to
  survive the coffee.
- **Letting the orchestrator narrate into the main channel.** Orchestrator
  reasoning is meta -- it belongs in the disclosure path.

## What this constrains in the executor

The executor must emit, as distinct events rather than as prose:

- task declared (id, description, dependency ids)
- task started (id, model)
- task last-action (id, short string) -- dock only, never appended
- task finished (id, duration, diffstat)
- task failed (id, reason, failing test names)
- task escalated (id, from model, to model, retry n of m)
- run finished (counts, diffstat, verify totals, worktree, land command)

Cascade's `run_context.declare_task` / `task_status` already carry part of this
shape. The gap is that last-action is a distinct channel from status, and that
failure needs a structured reason rather than a status enum.

## As built

Implemented in `cascade/swarm/events.py` and `cascade/widgets/cascade_panel.py`.

Two things changed from the sketch above, both from building it:

**Whether an event is history is a property of its type, not of the call site.**
`RunEvent.appended` is a class-level field; `TaskAction` and `RunPhase` set it
to `False`. `transcript_lines` filters on it, so a last-action cannot leak into
scrollback no matter what a caller does. Leaving that to discipline at each
emit site would have held right up until the first tired addition.

**A phase event was needed that the sketch did not anticipate.** Scouting and
decomposition take tens of seconds *before any task exists*, so the checklist is
empty for the part of the run most likely to be cancelled -- which is exactly the
"spinner-only long phases" anti-pattern listed above, arrived at from the other
direction. `RunPhase` carries a phase name and its current sub-activity, renders
in place of the checklist while it is empty, and yields the row as soon as tasks
are declared.

Everything else landed as described: flat numbered checklist, dependencies as a
`needs 2, 5` suffix, no progress percentages, failures expanded in the summary
while successes collapse, and the dock vanishing at the end so nothing in
scrollback looks like it is still running.
