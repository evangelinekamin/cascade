# Cascade

A multi-provider AI coding agent in the terminal. One Textual TUI over Claude,
Gemini, OpenAI, and OpenRouter, with mode-based provider switching, tool use,
hooks, session history, and multi-agent orchestration (swarm and competition).

## Install

```
pip install -e .
```

This puts a `cascade` command on your PATH. Requires Python 3.10+.

## Usage

```
cascade
```

Shift+Tab opens the workflow selector. Press it again to cycle, type to commit,
or press Escape to dismiss. You can also use `/mode general|cascade|goal`.

- **General** starts a conversation with your selected model. Ask it to explore,
  plan, or edit directly in your workspace.
- **Cascade** brings the conversation to the orchestrator. It can split a plan
  across workers and verify their combined changes.
- **Goal** gives the selected model one objective in an isolated Git worktree.
  Cascade runs the project's configured check, feeds failures back to the model,
  and allows up to three attempts by default. Set `workflows.goal.max_attempts`
  in your Cascade config for a longer run. For a specific target, set
  `verify.test` in the project’s `.cascade.yml` to a command that fails until
  the target is met. Review the worktree diff and land a passing patch with `/apply`.

For an optimization goal, add a benchmark in the project's `.cascade.yml`.
For example, to reduce a parser's runtime while preserving its output:

```yaml
workflows:
  verify:
    test: python3 -m unittest discover
  goal:
    benchmark:
      command: python3 benchmarks/parser_time.py
      direction: minimize
      protect: [benchmarks/inputs]
```

The benchmark should exit successfully and print one finite number. Use
`maximize` for metrics such as throughput. For timings, have the script repeat
the measurement and report a stable statistic such as the median. Goal checks
and measures the starting code first. Each attempt starts from the current
winner. Cascade runs the tests and benchmark in a fresh checkout of the proposed
patch and keeps strict improvements. Equal scores keep the earlier version.
Cascade protects a directly invoked project script (such as the one above).
List helpers, inputs, and entry points invoked through wrappers or shell
pipelines under `protect` to keep them fixed.

The receipt lists the baseline, attempts, and winning score. Each new winner
also writes `goal-results/best.json` beside the worker's worktree, with the
score, attempt, baseline commit, and filename of the saved Git patch. The patch
can be inspected after an interruption. If the latest run has a saved winner,
`/status` shows its receipt path. On completion, `/apply` offers the
winning patch. Leave out the benchmark for the usual retry-until-passing Goal.

Open `/model` to browse by provider. Search for a name like `fable` to see
which providers have matching entries, then press Enter to see their models.
OpenRouter also groups its catalog by publisher. Esc goes back one level.
Type `/model pick openrouter` to browse one provider, or `/model set openrouter vendor/model-id`
to try a release by ID. A custom provider can list local choices under `models`
and disable catalog lookup with `discover_models: false`. General and Goal share
your selection. Cascade uses its configured roles. For example, `/mode-model plan <id>`
changes its orchestrator on the provider bound to plan.

Subscription connections read their own catalogs. Codex requests the signed-in
account’s model list, Claude Code supplies its model menu, and Antigravity
supplies the models its current session advertises. Opening the picker sends no
chat prompt. The provider enforces plan access and quota when you use a model.

The older plan, build, and test profiles remain available through `/mode`.

### Cascade mode

`/cascade` starts a conversation with the model bound to `plan`. Discuss the
change, let it inspect the repository, and it launches workers when it has a
concrete plan. Cohesive changes can use one worker; separate workers help when
the tasks can be checked independently. Automatic cascade routing uses the same
planning and execution service.

A run scouts the repository, decomposes the request into a task graph, and
executes it in waves. Tasks with no unmet dependency run concurrently in
isolated worktrees; when a wave lands, its verified work becomes the base the
next wave starts from, so a task can build on one it depends on. A failure
strands only its dependents — independent work keeps going.

The roles reuse the models you have already tuned, so there is no second set of
settings to keep in sync: `plan` orchestrates and `build` does the work.
`orchestration.escalation_provider` and `escalation_model` select recovery;
without an override, recovery uses the `test` binding. Project checks run
independently of the models. A dead credential can hand off to a configured
recovery provider without retrying the dead account.

After each round, the planner can inspect the merged files and request missing
work. Passing tests alone does not establish that the whole objective is done:
the supervisor must explicitly accept it. Recovery remains bounded by the run's
round and spending limits. Merge conflicts retain the complete candidate for
recovery; source changes are never dropped just to make integration succeed.

Workers retain long command output outside the worktree, with a bounded
beginning/end excerpt and a `read_command_output` reference for paging through
the complete text. Output remains available to later attempts in the same
worktree. The supervisor receives merged verification output through the same
mechanism, and the run log keeps a full copy of each merged check. Temporary
429/502/503 failures in the shared chat-completions loop retry the current
request before falling back, preserving completed tool rounds during retries.

Verification retries retain their worker conversation and unfinished edits.
Same-model attempts replay supported native state; model changes receive bounded
readable tool evidence without foreign encrypted reasoning. Claude subscription
workers resume their native CLI session within the same workspace and model.
Failed attempts still contribute reported usage to the run budget. Unverified
candidate patches are retained in the run log for inspection and never merged
merely because an upstream request stopped.

Workers also save private, atomic checkpoints under
`~/.cache/cascade/worker-sessions` (or `$XDG_CACHE_HOME/cascade/worker-sessions`).
Each checkpoint identifies its retained worktree and original test contract.
The run log records checkpoint paths. To recover one worker after a process exit:

```sh
cascade-cli resume-worker /path/to/checkpoint.json --provider openrouter --json
```

Recovery consumes the remaining saved attempt allowance, checks that Git HEAD
still matches, restores the original tests, and refuses concurrent resumes.
Its candidate stays in the worktree for review; this command does not apply
changes or restart the surrounding task graph. The receipt reports usage for
the recovery invocation; a process crash may prevent the interrupted request's
usage receipt from being recorded. This standalone recovery does not restore
the surrounding run's dollar budget. Missing worktrees and exhausted attempt
limits require a fresh run.

Interrupted cascade graphs also have checkpoints under
`$XDG_CACHE_HOME/cascade/run-checkpoints` (default `~/.cache/cascade/run-checkpoints`).
The run log and `read_run_log` show their paths. Resume the saved graph with:

```sh
cascade-cli resume-run /path/to/run-checkpoint.json --provider openrouter --orchestrator openai --json
```

Omit `--orchestrator` for a run that had no supervisor; add
`--escalation-provider NAME` when recovering with a separate escalation lane.
Recovery preserves the plan, dependency order, completed worker results,
supervisor decisions, recorded spend, and original round/retry limits. It
rebuilds integration from the last committed snapshot, so a crash during a merge
does not apply a patch twice. Pending workers keep their own checkpoints and
candidate edits. The source checkout must still match its saved commit and
working-tree contents. A recovered result remains available for review and
`/apply`; `resume-run` itself does not modify the source checkout.

OpenRouter configurations can explicitly set `reasoning` alongside `max_tokens`,
for example `reasoning: {effort: low}` or `reasoning: {enabled: false}` where the
model supports it. These settings also carry into the tools-withheld summary
request. The parser evaluations have not established a universally better
reasoning setting, so no new model-wide defaults are imposed.

HTTP cancellation interrupts the caller's wait for headers or streamed data and
discards late tool calls. It shuts down the request socket when available;
remote generation may still incur charges, and missing receipts remain unknown.
Usage already received is retained even if the final summary is cancelled.

While a run is live a checklist sits above the composer showing each task, what
it is waiting on, and the last action of every running worker. Completed tasks,
failures with their reasons, and escalations are appended to the transcript as
they happen; the checklist disappears when the run ends, leaving the summary and
the result. Eligible changes apply automatically when the project is still on
the original commit and the patch applies cleanly. Otherwise the saved run stays
available through `/apply`; application is recorded to prevent applying twice.

The everyday slash surface is intentionally small: `/status`, `/model`, `/mode`,
`/cascade`, `/context`, `/history`, `/resume`, `/export`, `/doctor`, `/apply`,
and `/help`.
Commands such as `/solve`, `/pipeline`, and `/fanout` remain available as
explicit overrides/debug controls, but normal use should not require remembering
them. `/help` shows everyday controls; `/help all` shows the complete registry.

`/status` consolidates the active model/mode, context occupancy, permission
posture, latest route and its reason, historical route tie-breaker, tokens,
cost, outcome, and retained worktree. `/doctor` fingerprints the installed
Claude, Gemini, and Git binaries and reports which noninteractive,
structured-output, sandbox, permission, resume, and extra-workspace flags are
actually available. Probe results are cached until a binary changes; use
`/doctor refresh` after an in-place CLI upgrade.

Each normal prompt now has a durable run ID and lifecycle record in Cascade's
history database. Pipeline and fan-out plans journal their task states,
dependencies, owned files, models, token totals, and review worktree paths. If
OpenRouter returns usage cost, that is journaled with the run as well. If
Cascade or the machine exits mid-run, open records are marked `interrupted` on
the next startup rather than being mistaken for successful or disappearing.

`Ctrl+X Ctrl+K` cancels the active model-selected run. Cancellation is shared
with provider loops, native CLI subprocesses, workspace commands, parallel
workers, and verification subprocesses; stale callbacks from that run are
discarded, so they cannot appear in a later turn. A cancelled solve/pipeline
keeps its single review worktree when one exists. Fan-out removes per-task
scratch worktrees and keeps only a reviewable integration worktree.

Automatic routing can be tuned or disabled in `~/.config/cascade/config.yaml`:

```yaml
orchestration:
  enabled: true
  modes: [plan, build, test]
  router_provider: openrouter
  router_model: openai/gpt-5.6-luna-pro
  recon_provider: openrouter
  recon_model: openai/gpt-5.6-luna-pro
  fast_provider: openrouter
  fast_model: stepfun/step-3.7-flash
  provider_preferences:
    # No `order`: host ranking is computed per request from live endpoint
    # metadata, so anything pinned here would be overwritten.
    allow_fallbacks: true
    require_parameters: true
    # Optional privacy filters; stricter filters can reduce endpoint availability.
    # data_collection: deny
    # zdr: true
  fast_provider_preferences:
    allow_fallbacks: true
    require_parameters: true
```

To measure Cascade's local harness without spending tokens or contacting a
provider, run:

```bash
cascade-cli benchmark --output .cascade/benchmark.json
cascade-cli benchmark --baseline .cascade/benchmark.json --json
```

The report tracks safe-batch speedup, result ordering, tool errors, hook
dispatch latency, and schema size. Baseline comparisons report signed
percentage changes so regressions can be caught between passes.

For a real model/repository benchmark, the included manifest provides ten
deterministic tasks spanning bug fixes, API behavior, parsing, caching,
retry logic, and larger algorithms:

```bash
cascade-cli eval examples/eval.example.yaml --provider openai \
  --output .cascade/eval.json
cascade-cli eval examples/eval.example.yaml --provider openai \
  --task pcb-bom-rollup --task pagination-boundaries
```

Each fixture is copied to an isolated temporary repository. Cascade handles the
ordinary prompt through automatic routing, then the evaluator independently
runs the manifest's verification commands against Cascade's reported worktree.
The JSON report includes pass rate, route, changed files, duration, tokens,
cost, bounded verification output, and tool errors/duplicate reads when the
provider exposes its tool loop. Opaque native CLI lanes report those fields as
`null`, never a misleading zero. Test and grader configuration files are
snapshotted before each run; modifying one makes the task fail even if the
edited checks pass. Add `--keep` when debugging a failure.

`cascade-cli run "implement the requested change" --json` exposes the same
automatic router as a structured one-shot command for scripts and external
harnesses.

`/export` writes a Markdown transcript plus durable run/task receipts: route
reason, task outcomes, model/provider, tokens, cost, changed files, verification
kind, errors, worktree, and a reproducible diff command. `/export --json`
produces the same data as a versioned machine-readable object. A suggested
follow-up is included only when it follows from recorded state (for example, a
passing retained worktree that is ready for review/application).

## Permissions without popups

Cascade never pauses a run for a permission dialog. The default `auto` posture
runs read-only tools, workspace edits, transparent development commands, and
fixed-endpoint web search immediately. Ambiguous operations—protected paths,
opaque shell, unusual network fetches, and writes outside the workspace—go to
a fresh, tool-less model for a background allow/deny decision. If that reviewer
is unavailable, times out, or returns malformed output, the action is denied
and the coding model can re-plan.

```yaml
permissions:
  posture: auto       # auto | yolo | safe | readonly
  allow: []
  deny: []
  ask: []             # legacy name: force background review, never a popup
  reviewer:
    enabled: true
    provider: ""      # blank: orchestration/default direct API provider
    model: ""
    timeout: 10
```

`yolo` runs everything except explicit deny rules and a hard circuit breaker
for recursively deleting `/` or the user's home directory. `safe` reviews
every mutation; `readonly` denies every mutation. Repeated review denials stop
the tool loop after three consecutive or twenty total denials.

The reviewer receives the latest user objective plus action metadata, but no
tool results and no file-content, patch, or request-body payloads. Configure
`reviewer.provider` if that metadata must stay with a particular direct API
provider. A repository's checked-in policy may add denies/reviews or tighten
the posture, but cannot enable yolo or add trusted allow rules.

OAuth CLI proxies own their internal tool calls, so Cascade maps the same
postures onto each CLI's native noninteractive boundary: Claude `auto` and Gemini
sandboxed yolo. Native Codex uses Cascade-managed tools and permissions.
The explicit root/home deletion circuit breaker applies to Cascade-managed
tools; proxy tools remain bounded by their CLI's sandbox and policy engine.

## Hooks

Hooks can observe, transform, or block Cascade lifecycle events. Configure them
under `hooks` in `~/.config/cascade/config.yaml`:

```yaml
hooks:
  - name: protect-secrets
    event: tool_call
    if: "Read(.env*)"
    command: "python3 ~/.config/cascade/hooks/protect_secrets.py"
    timeout: 10
    priority: 50

  - name: add-project-context
    event: context_build
    module: ~/.config/cascade/hooks/add_context.py
```

Shell hooks receive a JSON `HookContext` object on stdin and a small set of
`CASCADE_*` metadata variables in their environment. They may print one JSON
control object:

```json
{"block": true, "reason": "protected path"}
```

or:

```json
{"transformed_value": {"path": "safe/example.env"}}
```

Exit status `2` also blocks an event. Tool-call hooks fail closed by default;
set `fail_closed: false` only when a policy hook is intentionally advisory.
Other events fail open so logging and notification hooks do not break a run.
Transforms run in priority order, and each hook sees the previous hook's
output. Run `/hooks` to inspect the active definitions and the last ten
outcomes. TUI input hooks run outside the render thread, and timed-out shell
hooks terminate their subprocess group so descendants cannot linger.

Python module hooks must live under `.cascade/hooks`,
`~/.cascade/hooks`, or `~/.config/cascade/hooks`, and expose:

```python
from cascade.hooks import HookResult

def hook(ctx):
    if ctx.event == "input_received":
        return HookResult(transformed_value=ctx.prompt.strip())
    return None
```

Lifecycle events are `session_start`, `session_resume`, `input_received`,
`agent_start`, `workflow_start`, `before_ask`, `context_build`,
`before_provider_request`, `tool_call`, `tool_result`, `after_response`,
`agent_end`, `workflow_end`, `episode_generated`, `provider_switch`,
`on_error`, and `on_exit`. Agent/workflow hooks receive `agent_name` and
`workflow` in structured context (and `CASCADE_AGENT` / `CASCADE_WORKFLOW` as
compatibility metadata).

## Native Codex planner

OpenAI subscription authentication now uses a native streaming Responses provider;
no Codex subprocess is required. Run `cascade-cli login openai` to sign in, or reuse
an existing local Codex login. Set the OpenAI model to `gpt-6-astra`, reasoning
effort to `low`, and the plan mode provider to `openai`.

Astra can inspect the workspace and launch Cascade workers through the normal
tool and permission system. Native response state survives subsequent turns;
other providers receive readable messages and tool evidence, while encrypted
reasoning remains with the originating model.
See [native Codex setup and validation](docs/native-codex-provider.md).

## Google subscriptions through Antigravity ACP

Run `cascade-cli login gemini` to sign in through Google's official Antigravity
ACP agent. Cascade supports streaming, native session resume, and Cascade tools
through MCP. The tested worker model is `gemini-3.8-flash-low`. The older Gemini
CLI consumer subscription route was retired by Google; ordinary Gemini API-key
access remains available.

See [Antigravity setup, limits and live validation](docs/antigravity-acp.md).
