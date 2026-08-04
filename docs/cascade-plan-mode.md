# Plan-then-launch for `/cascade`

**Built.** `cascade/swarm/plan_session.py`, wired through
`MainScreen._cascade_planning_turn`. This document records the design and what
changed while implementing it.

## What Eve asked for

> you type just `/cascade`, then type your prompt into the normal menu and have
> a conversation then like the model can call for the launch or whatever (idk
> maybe its a tool that gets enabled or something)

and, separately:

> plan mode for cascade should be me defining everything with opus and then once
> its all figured out we just launch it through like 20 deepseek agents

So: toggling `/cascade` does **not** start a run. It starts a conversation with
the orchestrator. The swarm launches when the plan is settled -- and the model
decides when that is, rather than the user hunting for a confirm key.

## Shape

Cascade mode has two states, not one.

**PLANNING** (on toggle). Prompts go to the orchestrator as an ordinary
tool-calling conversation, with:

- the read-only workspace tools (`read_file`, `list_files`, `search_files`), so
  it can ground the plan in the actual repository while you talk; and
- one extra tool, `launch_cascade`, whose arguments are exactly the plan schema
  `parse_plan` already accepts (`tasks[]` with id/description/prompt/depends_on/
  owns, plus `budget`).

**EXECUTING**. When the orchestrator calls `launch_cascade`, the conversation
ends and `run_cascade` takes the plan straight through the wave executor. The
dock appears; the transcript gets the plan block and then the run's events.

Afterwards the mode returns to PLANNING, so the next message is a conversation
about the result rather than a second run started by accident.

## Why a tool rather than a confirm prompt

The model already knows whether the plan is settled -- it is the thing holding
the ambiguities. A tool call makes that judgement explicit and inspectable, and
it arrives through a channel the tool loop already validates: a malformed plan
is a tool-arg schema failure the model can be told to fix, not a parse error
discovered halfway into a run.

It also means the same `parse_plan` validation (cycles, dangling deps, per-wave
ownership conflicts) runs on the plan *before* the user has committed anything,
so the orchestrator gets to correct itself in conversation.

## What this replaces

The current `_cascade_worker` does recon -> plan -> execute in one shot. That
becomes the EXECUTING half. Recon largely dissolves: the orchestrator has read
tools during the conversation, so it grounds itself as it goes, and the separate
scouting pass is only worth keeping for the launch-immediately path (a prompt
that needs no discussion).

Keep `run_recon` either way -- it stays the cheaper option when nobody is
watching, and it is already tested.

## What changed while building it

**Recon dissolved on this route, as predicted.** The orchestrator spends the
whole planning conversation reading the repository with the same read-only
tools, so a separate scouting pass would pay twice for what it already knows.
`run_recon` is kept for the unattended path and is still tested.

**No new mode state was needed.** The conversation and the launch happen in one
turn: `_cascade_worker` runs the planning turn, and either closes the turn as an
ordinary answer or falls straight through into the run. A PLANNING/EXECUTING
flag would have been a second source of truth for something `session.launched`
already answers.

**The plan block is persisted with the summary**, so `/resume` replays a turn
whose halves match what was shown.

## Implementation notes

- `state.cascade_mode` becomes a small enum or gains
  `state.cascade_planning: bool`; the dispatch intercept in `main.py` routes to
  the planning conversation instead of `_cascade_worker`.
- The planning conversation needs its own history so the run can reference it,
  and so `/resume` replays it. It is an ordinary turn -- persist it the usual way.
- `launch_cascade`'s handler should return the plan to the loop rather than
  executing inline, so the tool loop terminates cleanly before the run starts.
- The composer strip already reads `cascade`; consider a second indicator for
  PLANNING vs EXECUTING, since the cost difference between them is enormous.
- `describe_plan` already renders a plan for review -- reuse it as the tool's
  confirmation echo.

## Open question

Whether the user should be able to force a launch without the model agreeing
(`/cascade go`). Probably yes as an escape hatch, but the default should stay
model-initiated -- the point is walking away, not babysitting a confirm.
