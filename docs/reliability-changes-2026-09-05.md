# Cascade reliability changes — September 5, 2026

The development conversations describe a consistent product: an ongoing
conversation with a capable planner, affordable implementation workers when
useful, and a harness that verifies, recovers and applies their work. The
[original review](cascade-reliability-review.md) records the evidence and the
state before these changes.

## Implemented

- Automatic cascade routing now uses the same planning and execution service
  as the terminal cascade mode. It no longer silently executes fanout. A
  planner may answer without launching; launching uses a validated task graph.
- A green task list no longer ends supervision. After a round, the supervisor
  can inspect the merged files, request missing deliverables or explicitly
  accept the objective. An entirely failed first round gets a recovery chance.
  Invalid or absent acceptance cannot report success, and the last allowed
  worker round still gets a final assessment.
- Project checks and worktree creation use the requested project root.
  Dependent workers see the verified changes from earlier waves.
- Verification snapshots the candidate and restores test-runner changes.
  Source/test rewrites invalidate the check; generated output is restored.
  Intentional dependency lockfile edits remain part of the candidate. Regression
  checks cover binary and CRLF preservation too.
- Integration no longer retries with an ownership-only subset and reports the
  task successful after discarding source edits. Conflicting candidates and
  failed worktrees remain available for recovery.
- Final merged verification and objective acceptance are distinct persisted
  facts. A partial result whose merged checks fail cannot auto-apply. Verified
  partial work can still apply. Stale/conflicting patches remain available,
  and application is recorded to prevent repeating it.
- Provider-only escalation configuration is honored. Fatal provider errors can
  hand off to a distinct configured recovery provider without retrying the
  broken account. Missing recovery configuration cannot silently send its
  model name to the worker's endpoint.
- Conversation projection uses the model's working context window. Under
  pressure, it preserves the initial instruction, carried summary and recent
  exchange ahead of older verbose output. Stored history remains intact.
- OpenAI-compatible and direct Gemini tool loops capture native turns.
  Ordinary terminal tool conversations persist these through history/resume;
  same-model replay retains tool-call/result pairs and Gemini reasoning data.
  Foreign providers/models use the portable text projection. Fallback turns
  are tagged with the model that actually produced them.
- Planner instructions and README now describe the implemented behavior and
  encourage a single task for cohesive work rather than unnecessary splitting.

## Validation

The final full suite passed: **2,820 tests in 110.34 seconds**, including the
merged-verification landing gate. That gate and its related production paths
also passed 70 focused tests during development.

The new journey tests substitute only model responses: configuration, planner
tools, worker tools, git isolation, dependency ordering, verification subprocesses,
supervisor inspection, run persistence and application are real. They cover both
the shared service against an explicit project root and automatic routing, with
pre-existing local edits preserved and a second application rejected.

Tests run in the project's Python 3.12 virtual environment. In this environment,
even a minimal asyncio/thread example hangs during sandboxed interpreter shutdown;
the full and UI tests therefore ran outside that sandbox. This was not treated
as a product failure. Ruff's isolated E4/E7/E9/F checks and `git diff --check`
also pass. `pytest-asyncio` is now declared in development dependencies.

## Live provider canary

`tools/provider_canary.py` uses Cascade's production streaming tool loop and
temporary files. Acceptance checks run outside the tools exposed to the model.
It reserves a conservative worst-case cost before every HTTP request, including
retries, and does not persist the test key in Cascade configuration.

| Model | Result | Time | Reported cost | Requests |
| --- | --- | ---: | ---: | ---: |
| Gemini 3.8 Flash | Passed | 9.53 s | $0.0025125 | 4 |
| MiMo v2.5 | Passed | 17.43 s | $0.0002355622 | 4 |

Both read a fixture, wrote the required JSON, stored the native tool exchange,
and correctly answered a second-turn recall question with that exchange replayed.
Both returned native reasoning data. Total reported cost: **$0.0027480622**.
These successful requests reserved $0.075271 of a $0.50 cap. Earlier attempts
with the configured credential returned 401 before generation and reported no
usage. The user-supplied replacement succeeded.

This is a transport/continuity canary, not a representative coding benchmark.
One tiny run does not establish comparative quality, typical speed or cost on
real projects. The previous custom Atelier runs remain unsuitable as a model
ranking for the reasons recorded in the original review.

Reproduce from the repository root with an explicitly supplied test key file:

```sh
PYTHONPATH=. .venv/bin/python tools/provider_canary.py \
  --key-file /path/to/key.txt --budget 0.50 --output /tmp/canary.json
```

## Remaining limits

- Google's [dated transition notice](https://github.com/google-gemini/gemini-cli/discussions/28017)
  says consumer Gemini CLI access ended June 18 and directs Pro/Ultra users to
  Antigravity CLI. These OpenRouter tests do not establish either Google account's
  subscription entitlement. No account switching/pooling or Antigravity adapter
  was installed, and no default model was changed on the basis of this canary.
- Native history persistence is not a replacement for semantic long-session
  memory. Oversized native exchanges fall back to prose, and cross-model
  conversations deliberately do not carry provider-specific reasoning blocks.
  Native Anthropic API turns and all planning-turn persistence paths still need
  the same end-to-end treatment.
- Ordinary cascade tier budgets stop further work at execution checkpoints;
  they are not strict per-request monetary reservations. In-flight parallel
  calls can overshoot a tier. The live canary has its own stricter reservation.
- Headless cascade preserves total spend, but its per-provider presentation
  still needs parity with the terminal's participant accounting.
- The existing preflight requirement for a green baseline remains. A dedicated
  repair workflow for repositories already failing their checks needs separate
  acceptance criteria; weakening the gate would make unrelated failures look
  like worker regressions.

The next useful model evaluation is a small set of identical repository tasks
with protected acceptance tests, measured through the production service. It
should measure accepted changes, recovery effort and total cost, not only tokens
per second or an unprotected test count.
