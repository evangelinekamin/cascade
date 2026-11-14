# /cascade — Ultracode Orchestration Build Plan

Grounded in a read of `cascade/swarm/{auto,solve,verify_loop,fanout,pipeline,workspace,worktree,lifecycle,competition}.py`, `cascade/agents/{schema,runner}.py`, `cascade/commands.py`, `cascade/config.py`, `cascade/models.py`, `cascade/state.py`, `cascade/tools/__init__.py`, `cascade/screens/main.py`.

---

## 1. Recommended orchestrator model: `claude-opus-5` (provider `claude`)

**Take it. Not GLM, not gpt-oss-120b, not a cheaper openrouter route.**

The reasoning is structural, not vibes:

**The orchestrator is ~1–3% of a run's tokens.** Count the actual calls in Cascade's existing shape. `fanout.plan_subtasks` (`cascade/swarm/fanout.py:223-284`) is *one* `ask_single`. `pipeline.plan_steps` (`cascade/swarm/pipeline.py:161`) is *one*. Meanwhile `run_verified_task` (`cascade/swarm/solve.py:756`) runs `max_iterations=3` × `max_rounds=15` tool round-trips **per worker**, and `run_fanout` runs up to `_MAX_PARALLEL=4` of those concurrently (`fanout.py:49`). A planning call is ~5–10k in / ~1–2k out. A single worker wave is 600k–2.4M input tokens. Putting Opus on the planner is a rounding error; putting it on the workers is the entire bill.

**A bad plan is multiplicative.** The orchestrator's real output is a file-ownership partition that `_validate_subtasks` (`fanout.py:174-205`) will accept or reject, plus the dependency ordering. One bad partition wastes an entire wave — which costs more than every orchestrator call in the run, combined. This is the asymmetry that makes cheap orchestration a false economy.

**Nobody publishes evidence for a cheap orchestrator.** Anthropic's only published head-to-head is Opus lead + Sonnet workers beating single-agent Opus. Claude Code's orchestrator *is* the user's main-loop model with no cheaper tier anywhere on the lead path; its coordinator prompt explicitly forbids downgrading workers. CrewAI makes `manager_llm` a mandatory separate parameter. The ACRouter 0.8B result that gets cited for "cheap orchestration" is a **stateless per-task router**, not an in-run orchestrator — it picks which frontier model works, it does not hold plan state or synthesize. Conflating those two is the single most common error in this design space.

**Cascade is already wired for it.** `ESCALATION_TARGETS["openrouter"] = "claude"` (`cascade/models.py:43-46`), and `pipeline._director_for` (`pipeline.py:141-158`) already resolves the planner *from the escalation target*. Today's pipeline director on an openrouter session is already `claude-opus-5`. This recommendation is mostly a promotion of an existing implicit behavior into an explicit named role — not new machinery.

**Keep the router cheap and separate.** `ROUTER_MODEL = RECON_MODEL = "openai/gpt-oss-120b"` (`models.py:66-67`) stays exactly where it is, pinned to cerebras via `provider_preferences.order` (`config.py:600`). That is stateless classification and the evidence *does* back cheap models there. Two distinct roles: **classifier = 120b, orchestrator = opus-5.** Do not let one argument leak into the other.

**Fallback, when the Anthropic budget is the binding constraint:** `kimi-k3` on her self-hosted cluster (`DEFAULT_MODELS["kimi"]`), not `gpt-oss-120b`. Second choice for a hosted alternative: `openai/gpt-5.6-terra-pro`. Do not fall back to the bulk builder — an orchestrator that is the same model as its workers has no reason to exist.

**Cost implication, stated honestly:** ultracode is a **quality/latency purchase, not a savings**. Anthropic measures multi-agent at ~15x chat tokens. Expect a /cascade run to cost 5–15x an equivalent `/solve`. The frontier orchestrator is not what makes it expensive — the workers are. Do not sell this as cost reduction and do not default it on.

---

## 2. Recommended subagent models — and no, the orchestrator must not pick them

**Worker pool:**

| Rung | Model | Where it comes from |
|---|---|---|
| bulk builder (default) | `z-ai/glm-5.2` via `openrouter` | `DEFAULT_MODELS["openrouter"]` — already the default |
| fast rung (mechanical, single-file) | `deepseek/deepseek-v4-flash-0731` via `deepseek` | already has behavioral steering registered at `solve.py:70` |
| escalation rung | `claude-opus-5` via `claude` | already `ESCALATION_TARGETS["openrouter"]` |
| recon / scout | `openai/gpt-oss-120b` | already `RECON_MODEL` |

Note this pool is **already what Cascade ships**. Do not re-pick models; wire the existing ladder into the new lane.

### Should the orchestrator pick subagent models dynamically? **No.**

**Because Cascade has something strictly better: a verifier.** `run_verified_task._agent_for` (`solve.py:799-806`) selects the model by *iteration number*, and the tier lifts only after `run_tests` returns nonzero. That is escalation on **evidence**. An orchestrator saying "this step looks hard, use frontier" is keyword-sniffing prose — exactly what kimchi's `suggestWorkerLimits` deliberately discards (its parameters are literally named `_description` and `_verifyCommand`), and exactly the failure mode ACRouter measured: static learned routers collapsed from ~46% in-distribution to **8.9–21.4%** on real multi-file repo tasks while always-Opus held at 57%. A routing policy without live verifier feedback is worse than no routing. Cascade *has* the verifier — do not route around it with a guess.

**What the orchestrator SHOULD choose, explicitly, per step:**

1. **`budget_tier` ∈ {narrow, standard, complex}** — a structural property of the scoped work, mapping to a frozen `(max_iterations, max_rounds, timeout_s, token_budget)` tuple. The materializer must ignore the step description entirely, so no heuristic can sniff a tier out of prose.
2. **`start_tier` ∈ {fast, bulk, frontier}** — the *starting rung on the escalation ladder*, not a model name. This already exists as `RouteDecision.worker_tier` (`auto.py:41`, `_ROUTE_SCHEMA` at `:137`, consumed at `:902-933`) and is exactly the right abstraction. Reuse it verbatim; do not replace it with model strings.

The division of labor: **orchestrator picks what and how much budget; the test gate picks which model.**

---

## 3. What `/cascade` should do

### Command surface

```
/cascade                    toggle ultracode on/off, print the new state
/cascade on | off           explicit
/cascade status             orchestrator model, worker pool, tiers, max_parallel, cost ceiling
/cascade <objective>        one-shot ultracode run WITHOUT flipping the session toggle
```

Registered as `CommandDef("cascade", "/cascade [on|off|status|<objective>]", ...)` in the `COMMANDS` list at `cascade/commands.py:88-144`, plus a `"cascade": self._cmd_cascade` entry in the dispatch dict at `:266-315`.

### What toggling ON actually changes (structure, not prose)

1. **The router's job shrinks.** `should_auto_orchestrate` (`auto.py:224`) still gates on mode + git worktree. But when ultracode is on, `select_workflow` (`auto.py:350`) no longer picks between solve/pipeline/fanout — the 120b classifier answers only `{chat, recon, code}`, and every `code` becomes a new `WorkflowKind.CASCADE`. Rationale: choosing "is this one change or three independent ones" is a *planning* judgement that requires reading the repo, and a 120b classifier guessing it from the prompt alone is the weakest link in today's pipeline. The frontier orchestrator makes that call as part of planning. `_local_route` (`auto.py:311`) stays untouched — it is free and precision-first.

2. **The plan becomes a DAG, and `/pipeline` vs `/fanout` stops being the user's problem.** One plan, `depends_on` edges, executed in waves. Steps in the same wave run parallel with disjoint file ownership; steps in later waves build on earlier verified output. This subsumes both lanes and closes the gap the audit flagged: today `fanout` never lets subtask B see subtask A's work, and `pipeline` never parallelizes.

3. **Worker budgets become explicit and four-axis-bounded.** Today the only bounds are `max_iterations` and a per-test-run `timeout`. A worker deadlocked inside `ask_with_tools` is unbounded. With 4–6 supervised parallel workers that is the difference between a $3 run and a $200 run.

4. **Concurrency becomes configurable.** `_MAX_PARALLEL = 4` (`fanout.py:49`) is a module constant with no config key. Ultracode reads `orchestration.max_parallel`.

5. **A per-run cost ceiling arms.** `RunContext.add_cost` (`lifecycle.py:781`) already accumulates; ultracode adds a threshold that cancels the token.

6. **The run panel becomes the primary UI.** Plan + per-step status straight out of `RunLedger.list_tasks(run_id)` (`lifecycle.py:636`).

### What toggling OFF restores

Exactly today's behavior. This is **session state, not config**: add `ultracode: bool = False` to `CascadeState.__init__` (`cascade/state.py:129`, beside `fast_mode`) with an `UltracodeToggled` message. No YAML mutation, no persistence — a mode this expensive should not survive a restart silently.

---

## 4. The minimum build, in dependency order

### Reuse verbatim — do not touch, do not fork

| File | What you get free |
|---|---|
| `cascade/swarm/verify_loop.py` | `VerifiedWorker` — already pure orchestration over three injected callables. Zero provider coupling. |
| `cascade/swarm/worktree.py` | `WorktreeManager.prepare/capture_snapshot/diff_patch/apply_patch/apply_to_tree` (`:162`) — wave integration needs `apply_to_tree` and it already handles conflict markers (`:218`). |
| `cascade/swarm/workspace.py` | `WorkspaceTools.build()/build_read_only()/build_verify()` (`:111-178`) and `run_agent_in_worktree` (`:372`) with `for_unattended_workspace` permission scoping (`:406`). The "background agent must never hit a permission modal" problem is **already solved here**. |
| `cascade/swarm/solve.py` | `run_verified_task` (`:756`) — tiering, `_preflight_gate` (`:415`), `_snapshot_test_files`/`_restore_files` (`:456-475`, restored every cycle at `:850` so a worker cannot weaken its own contract), `_minimize_blast_radius` (`:691`), `worker_guidance_for` (`:93`). This is the single most valuable asset in the repo. |
| `cascade/swarm/lifecycle.py` | `RunLedger`, `RunContext`, `CancellationToken`, `run_cancellable_shell`, `mark_interrupted` (`:478`). |
| `cascade/swarm/fanout.py` | `_normalize_owned_path`/`_paths_overlap`/`_validate_subtasks`/`_ownership_violations` (`:156-217`) and `_clone_provider` (`:284`). Ownership validation is the crown jewel — reuse, do not reimplement. |
| `cascade/agents/runner.py` | `_provider_for` (`:267-292`) — clone-on-override, never mutate the shared provider. |

### Step 0 — `cascade/swarm/budget.py` *(new, ~80 lines)*

Frozen tier table + materializer that structurally cannot read the description.

```python
@dataclass(frozen=True)
class WorkerBudget:
    max_iterations: int
    max_rounds: int
    timeout_s: int
    token_budget: int

_TIERS = {
    "narrow":   WorkerBudget(2, 10, 180,  60_000),
    "standard": WorkerBudget(3, 15, 300, 120_000),
    "complex":  WorkerBudget(4, 24, 600, 240_000),
}

def budget_for(tier: str, _description: str = "", _verify_cmd: str = "") -> WorkerBudget:
```

The underscore-prefixed params are deliberate and the docstring must say so — they exist to make "no heuristic may sniff a tier out of prose" an executable property, not a comment.

**Test:** `tests/test_worker_budget.py` — `budget_for("standard", "rewrite the compiler") == budget_for("standard", "fix a typo")`; unknown tier falls to `standard`.

**Why first:** everything downstream accepts a budget.

### Step 1 — `cascade/swarm/abort.py` *(new, ~120 lines)*

Four independent abort axes as a closed enum, layered **on top of** the existing `CancellationToken` — this is not a new cancellation mechanism, it is four detectors that call `token.cancel(reason)` (`lifecycle.py:90`), which `run_verified_task` already checkpoints against at `solve.py:809-810`.

```python
class AbortReason(str, Enum):
    MAX_ITERATIONS = "max_iterations"   # exists (VerifiedWorker)
    TOKEN_BUDGET   = "token_budget"     # new: accumulate provider.last_usage
    INACTIVITY     = "inactivity"       # new: watchdog, steer once then abort
    WALL_CLOCK     = "wall_clock"       # new: deadline timer
```

Carry the state **on the run object, never module-global** — kimchi's `agent-runner.ts` uses file-level `let` bindings for grace/turn policy and it makes per-agent policy impossible and forces tests to reset globals. Cascade runs waves concurrently in one process; module state is a race, not a shortcut.

Turn limits and token budgets both fail to fire when a worker hangs on a deadlocked test or a stuck stream. Wall-clock and inactivity are separate necessary axes, not redundancy.

**Test:** `tests/test_worker_abort.py` with an injected clock — each axis fires independently; inactivity steers once before aborting; a cancelled worker's partial diff is still captured.

### Step 2 — config + model constants

- `cascade/models.py`: add beside `ROUTER_MODEL`/`RECON_MODEL` (`:66-67`):
  ```python
  ULTRACODE_ORCHESTRATOR_PROVIDER = "claude"
  ULTRACODE_ORCHESTRATOR_MODEL = DEFAULT_MODELS["claude"]   # claude-opus-5
  ```
  The module docstring promises every default model name lives here — honor it.
- `cascade/config.py::get_orchestration_config` (`:583-646`): extend `defaults` with `orchestrator_provider`, `orchestrator_model`, `max_parallel` (default **6**), `run_cost_ceiling_usd` (default `0.0` = off). Sanitize `max_parallel` into `[1, 16]` in the same style as `recon_max_rounds` (`:641-645`).

**On `max_parallel = 6`, not 16:** workers are network-bound, but every verification cycle runs the project's real test command in a worktree (`_run_tests_in`, `solve.py:374`). On a 16-thread box, 6 concurrent pytest runs is already the CPU ceiling; more just makes each verification slower and inflates every wall-clock budget. Make it configurable and say why in the comment.

**Test:** extend `tests/test_config.py` — defaults present, out-of-range clamped, user override honored.

### Step 3 — `cascade/swarm/plan.py` *(new, ~200 lines)*

The orchestrator's single planning call. Returns a validated DAG.

```python
@dataclass(frozen=True)
class PlanStep:
    id: str
    description: str
    prompt: str
    files: tuple[str, ...]
    depends_on: tuple[str, ...]
    budget_tier: str      # narrow | standard | complex
    start_tier: str       # fast | bulk | frontier

@dataclass(frozen=True)
class CascadePlan:
    objective: str
    steps: tuple[PlanStep, ...]
    waves: tuple[tuple[str, ...], ...]   # topologically derived
```

- Uses `ask_structured` with a JSON schema, with the "return JSON only" text fallback — copy the pattern at `auto.py:399-411` exactly, including the `cancellation_scope`/`cancellation_callback` handling.
- Ownership validation **per wave**, not globally: reuse `fanout._validate_subtasks` machinery, but two steps in *different* waves may legally touch the same file (that is the whole point of sequencing); two steps in the *same* wave may not.
- Cycle detection rejects the plan back to the orchestrator with the offending edge named.
- Prepend `build_lane_context` output exactly as `plan_subtasks` does (`fanout.py:270-272`) so a referential objective resolves.

**Test:** `tests/test_cascade_plan.py` — schema round-trip; cycle rejection; same-wave overlap rejected; cross-wave overlap accepted; wave computation is a correct topological layering; malformed JSON degrades to a single-step plan (matching `plan_subtasks`' fallback at `fanout.py:278-279`).

### Step 4 — `cascade/swarm/cascade_run.py` *(new, ~300 lines)*

The executor. Waves in order; within a wave, `ThreadPoolExecutor(max_workers=cfg["max_parallel"])`.

Per step: `WorktreeManager.prepare(step.id)` → `run_verified_task(...)` with `bulk_model`/`frontier_model` from the existing config accessors, `max_iterations`/`max_rounds`/`timeout` from `budget_for(step.budget_tier)`, abort axes from Step 1, and a `_clone_provider` per thread (`fanout.py:284` — `run_verified_task` mutates `agent.config.model` in place at `solve.py:818`, so provider sharing across threads is a data race).

**After each wave**, apply each passing step's patch into a single accumulating integration worktree via `WorktreeManager.apply_to_tree` (`worktree.py:162`), and seed the next wave's worktrees from it. This is the new capability neither `/pipeline` nor `/fanout` has today.

Failed or conflicting steps are **reported, never silently dropped, never picked up by the orchestrator itself**. One failing sibling must not kill the wave — `run_fanout` already gets this right (`fanout.py:623-627`); preserve it.

**While fixing signature drift you will hit anyway:** `run_verified_task` is annotated `-> tuple[WorkerResult, list[str], list[str]]` at `solve.py:779` and documented as a 3-tuple at `:791`, but both return paths return **5-tuples** (`:876`, `:917`). Every existing caller unpacks 5 correctly, so nothing is broken — but the new caller in `cascade_run.py` is precisely the "next caller" this will mislead. Fix the annotation and docstring as part of this step.

**Test:** `tests/test_cascade_run.py` — inject fake `run_agent`/`run_tests` (the whole layer takes callables the way `verify_loop.py` does). Cover: wave ordering; parallel execution within a wave; a failing step does not abort its siblings; wave N+1 sees wave N's applied diff; a conflicting patch is reported not merged; cancellation mid-wave leaves a ledger trace.

### Step 5 — `WorkflowKind.CASCADE` in `cascade/swarm/auto.py`

Add the enum member (`:29`), a branch in `_execute_auto_impl` (`:710`) mirroring the SOLVE branch's shape (`:896-960`), and gate on the ultracode flag so the `_ROUTER_SYSTEM` prompt (`:88`) picks the reduced `{chat, recon, code}` vocabulary. Add `_format_cascade` beside `_format_solve`/`_format_pipeline`/`_format_fanout` (`:446-514`), and extend `_auto_breakdowns` (`:563`) so per-provider token/cost attribution survives — the orchestrator and workers are on different providers and the ledger must show that split.

### Step 6 — `/cascade` in `cascade/commands.py`

`_cmd_cascade` modeled directly on `_cmd_solve` (`:2384-2474`): same `_mount_progress_indicator`, `_call_ui`/`call_from_thread` bridge, `_on_tool_event` activity capture for `/log`, `_make_run_context` (`:224`), `_launch_lane` (`:244`). Plus `ultracode` on `CascadeState` and a status-bar indicator.

### Step 7 — run panel *(last, separable)*

Feed `CascadePlan` + `RunLedger.list_tasks(run_id)` (`lifecycle.py:636`) into the already-untracked `cascade/widgets/run_panel.py` / `cascade/ui/ledger.py`. **Do this last** — it is the only step touching the dirty UI-redesign working tree, and it must not block or entangle steps 0–6, which touch files with zero uncommitted modifications.

---

## 5. What NOT to build

**1. Do not add a `spawn_agent` / `task` tool to the chat registry** (`cascade/tools/__init__.py:17-31`). It is the genuine structural gap versus Claude Code and it is *still* out of scope. It brings recursion control, permission-deadlock risk in unattended workers, and cache invalidation all at once. `/cascade` plans up front and executes a plan; that is enough to ship. If it lands later, the child must have the tool **absent from its registry**, not merely refused at the call site.

**2. Do not let subagents spawn subagents.** Depth is 1 today by construction — `WorkspaceTools.build()` (`workspace.py:111-131`) hands workers file + shell tools and nothing else. Keep it that way. Claude Code's external builds simply remove the Agent tool from every subagent pool rather than tracking depth; omp strips the tool *and* blanks the spawn env. Absent capability beats a depth counter, and Claude Code's own nesting default has thrashed 5 → 1 → 3 in three releases.

**3. Do not build a Python "should I delegate?" classifier.** Cascade already has two routing tiers (`_local_route` at `auto.py:311`, the 120b model router at `:350`). A third decision layer inside the orchestrator is redundant — the plan *is* the delegation decision. There is no such classifier anywhere in Claude Code's source either; the whole thing is prompt-resident.

**4. Do not let the orchestrator name worker models.** Covered in §2. The escalation ladder plus the test gate is a strictly better mechanism than a model's guess, and ACRouter's OOD numbers say the guess is actively harmful on unfamiliar repos.

**5. Do not raise a budget and retry the same prompt.** This is the canonical orchestrator failure; kimchi blocks it in code *and* in three prompt locations. When a step fails after escalation, the legal moves are: narrow it into sub-steps, or report failure. Never the same prompt with a bigger number.

**6. Do not have the orchestrator re-read source to verify a *passing* step.** `run_tests` already proved it. Kimchi calls this "the most common source of wasted orchestrator turns." Passing steps return a path + diffstat, not content.

**7. Do not trust a truncated worker's self-report.** A step aborted by any of the four axes cannot be marked complete on its own say-so. Its partial diff may still be captured for inspection; its *status* is `aborted`.

**8. Do not put the plan, model roster, worker list, or ultracode state into `_ROUTER_SYSTEM` (`auto.py:88`), `_WORKER_SYSTEM` (`solve.py:38`), or any tool description.** Measured at ~10.2% of fleet cache-creation tokens in Claude Code. Cascade's OpenRouter lane is deliberately tuned for ~93% cache-read (see the comment at `config.py:93-97`); a mutable list in a cached prefix throws that away on every plan. Pass it as a message.

**9. Do not hold a concurrency slot for a worker's whole lifetime.** omp shipped exactly this and documents it as issue #3749: any spawn tree wider than the limit deadlocks on itself. Cascade's bound belongs on worker *starts*; if a provider-level rate limiter ever lands, it wraps the HTTP stream only.

**10. Do not replace the executor/semaphore when `max_parallel` changes.** Orphans in-flight slots and lets the effective limit exceed the cap. Resize in place, or forbid the change mid-run.

**11. Do not fail-fast a wave on one failing sibling.** omp keeps a fail-fast helper and deliberately does not use it for spawns. `run_fanout` already agrees (`fanout.py:623-627`).

**12. Do not serialize or shrink a wave to dodge file overlap.** The per-wave ownership validator rejects the *plan* and sends it back to the orchestrator to re-partition. Silently serializing hides a planning bug and destroys the parallelism you paid for.

**13. Do not let workers run formatters, linters, or the project-wide suite.** The gating command from `_test_command` (`solve.py:239`) already runs each cycle. A worker running `black .` in its worktree turns a 3-file diff into a 300-file conflict against the next wave. Add this to `_WORKER_SYSTEM` for the cascade lane.

**14. Do not return a metadata-only step result.** If a worker produced no text, emit an explicit `(worker completed but returned no output)` marker — models read a bare usage trailer as "nothing to act on" and end the turn.

**15. Do not dump full worker output into the orchestrator's context.** Cap the per-step report (~4–5k chars on a line boundary); the full activity feed already lives in the ledger and `/log`. `_compact_test_output` (`verify_loop.py:84`) is the existing precedent.

**16. Do not poll workers.** Waves are synchronous — the orchestrator is not in the loop while a wave runs, so there is nothing to poll and no "check on progress" affordance to accidentally offer.

**17. Do not delete `/solve`, `/pipeline`, `/fanout`, `/compete`.** They are the debug/override surface and ~200 passing tests depend on them. `/cascade` is an additional lane, not a replacement.

**18. Do not default ultracode on.** ~15x tokens. It must be an explicit, per-session, non-persisted choice.

---

### Two pre-existing drift items worth fixing while in these files (not blockers)

- `cascade/swarm/solve.py:779` + `:791` — `run_verified_task`'s return annotation and docstring say 3-tuple; both return paths (`:876`, `:917`) return 5-tuples. Fix in Step 4, before `cascade_run.py` becomes the next victim.
- `cascade/swarm/verify_loop.py:42` — `WorkerResult.guardrail_fired` is declared one layer below its only writer (`solve.py:911` via `dataclasses.replace`). `verify_loop.py` reads as if it implements a guardrail it knows nothing about. Cosmetic; leave unless you are already editing the dataclass.