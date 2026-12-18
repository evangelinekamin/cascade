# Provider recovery validation — 2026-11-15

These results cover the uncommitted reliability changes based on `da377c2`.
See the [next-stage recovery and budget validation](recovery-and-budget-validation-2026-11-16.md)
for graph recovery, prompt cancellation, and updated cumulative spending.
They are small integration checks, not a project-quality benchmark.

## Live continuity checks

Each provider received an isolated temporary directory containing one synthetic
value. The first attempt read it with a file tool; the second was asked to recall
it without rereading. Both replies contained the correct value on all four lanes.

| Lane | Configured model | Continuation | Duration |
|---|---|---|---|
| OpenAI subscription | gpt-6-astra | Responses items replayed | 33.73 s |
| Claude subscription | claude-fable-5 | Same native CLI session resumed | 13.25 s |
| Antigravity subscription | gemini-3.8-flash-low | Same ACP session resumed | 42.01 s |
| OpenRouter | xiaomi/mimo-v2.6-flash | Native chat/tool messages replayed | 8.94 s |

These observations establish correct recall and native-session identity where
available. They do not prove that a provider used no internal read-only tools.

## Live interrupted edit

An additional isolated Python fixture required fixing `double(x)`. After the
model edited the source, the local transport wrapper injected three HTTP 503
responses, exhausting the current request's retries without making paid calls
for those injected errors. The verification loop recorded the first attempt as
failed, retained its changes and conversation, and made a second attempt.

The second attempt passed the immutable test gate. A separate `unittest` run
also passed. The task took 28.79 seconds, two worker attempts, and five real
OpenRouter generation requests. Failed-attempt usage was included in accounting.

## Durable worker recovery

Workers now persist atomic, owner-only JSON checkpoints, including the original
test contract, retained workspace, attempt limits, conversation, and tool evidence.
`cascade-cli resume-worker CHECKPOINT --provider NAME --json` recovers one
interrupted worker and leaves its verified candidate available for review.
It does not restart or apply the surrounding task graph.

The offline regression uses a real Git repository and production OpenRouter
adapter with a fake HTTP transport. A child process edits a file, then exits
with `os._exit(73)` during its next request. A new process context loads the
checkpoint, restores deliberately weakened acceptance tests, replays the saved
tool evidence, and passes verification. Additional checks cover concurrent
resumes, changed Git HEAD, increased/exhausted attempt limits, deleted test
directories, the CLI receipt, and releasing the lock after a guardrail error.

## Real-project evaluation

`tools/prepare_project_eval.py` builds a reproducible evaluation manifest from
Etchant commit `a97f921cabf0c6f38f0a15796ecc10e6146eba2d`, using `git archive`.
It leaves the original checkout and its uncommitted work untouched. The task
extends the DRC summary parser to support singular/plural labels, mixed spaces
and tabs, and valid comma-grouped counts while rejecting malformed counts.

The baseline had **9 failing and 19 passing tests**. The fixture includes 11
existing parser tests and 17 synthetic acceptance cases. Hashes protect all 50
test/configuration files. Live tools permit reads only of the authorized parser
and synthetic tests, writes only to the parser, and no shell execution. The
existing tests run locally, with traceback-free results. OpenAI supplies the
implementation brief and MiMo performs the edits through Cascade's production
verified-worker loop; this is a scoped planner/worker check, not the full swarm.

Two preliminary runs exposed limitations of the probe configuration:

- A 512-token output allowance produced no edits, then the conservative spending
  guard stopped the retry. This is not evidence that MiMo cannot solve the task.
- At 4,096 tokens, the worker produced a candidate that passed all 28 tests, but
  the guard again stopped the model before the worker completed. Its largest
  response used 2,317 reasoning tokens plus 225 other output tokens. The run
  correctly remained failed and retained the candidate.

The final clean replay settles completed requests at their reported cost while
reserving a conservative allowance before every subsequent request. Both the
initial failures and the final outcome are retained in the validation receipts.
The final replay **did not complete**: one response exhausted all 4,096 output
tokens before producing an edit, then the retry reached the cooperative deadline.
The 200-second cancellation request took effect after an in-flight blocking HTTP
request returned, at 240.69 seconds. No edits were made; the baseline's 9 failures
remained and all 50 protected files were unchanged. This exposes a separate need
for deadline-aware HTTP timeouts or interruptible streaming in blocking probes.

The previously passing [candidate patch](validation/2026-11-15-etchant-candidate.diff)
is retained for inspection, but was not applied to the user's Etchant checkout.
There is **no successful end-to-end completion claim** for these live project runs.

The investigation also identified a diagnostic gap: an output-limited response
with no tool calls was treated as narration. Cascade now reports the output
limit directly, preserves its usage, and avoids repeating narration nudges with
the same inadequate allowance. Both streaming and blocking paths are tested.

## Spending

Total reported OpenRouter spend across continuity, interrupted recovery, and
all three project probes was **$0.0059044984** (about 0.59 cents). The project
probes accounted for $0.0054409336 of that total.

All OpenRouter generation calls have bounded tokens/request count, checked
endpoint prices, disabled fallback, and a cooperative deadline (subject to the blocking-request
limitation above). Unknown request costs retain
their conservative reservation; completed calls with reported costs release
unused reservations. The total authorization remains $1. Subscription use is
separate; absent dollar receipts are not treated as free API use.

Machine-readable observations:
[provider continuity and recovery](validation/2026-11-15-provider-recovery.json)
and [real-project probes](validation/2026-11-15-project-evaluation.json).

## Regression validation

The final full suite passed: **3,088 tests in 140.92 seconds**, with an isolated
home/config/cache, the project virtualenv on PATH, and localhost sockets enabled
for ACP test servers. Static error checks and `git diff --check` passed as well.
Two existing fixture assumptions were corrected: a hardcoded home directory,
and empty inherited model overrides treated as actual model identifiers.

## Scope and next steps

Worker recovery is explicit and requires its saved workspace. It does not yet
resume the supervisor's entire task graph or reconstruct dollar receipts lost
when a process dies. Native state stays with its originating provider/model;
other lanes receive bounded readable evidence. Unverified candidates never
integrate solely because a provider request stopped.

For model routing, reserve enough generation capacity for reasoning plus edits,
and surface token-limit and deadline outcomes distinctly from test failures.
The 512- and 4,096-token probes are insufficient to rank models; broader tests
should record reasoning settings and output limits as explicit variables.

The next reliability milestone is recovery of an entire multi-task run through
the normal conversation entry point. Evaluate that against several pinned
projects with immutable acceptance tests, including provider failure and merge
conflict cases. Measure cost and elapsed time to an accepted result. This single
parser task establishes a useful baseline, not broad coding-agent reliability.
