# Recovery and budget validation — 2026-11-16

This continues [the earlier provider evaluation](provider-recovery-validation.md).
The changes remain uncommitted. Etchant's original checkout was not modified.

## Graph recovery

`cascade-cli resume-run CHECKPOINT --provider NAME --orchestrator NAME --json`
resumes an interrupted graph using its original task plan, budget, retry and
round limits. The supervisor option is required only if the saved run used one.
The run log records the checkpoint path. Checkpoints are atomic, owner-only
files with an OS lock that prevents two concurrent resumes.

Durable state includes completed worker results and immutable candidate patches,
pending worker checkpoint paths, committed integration snapshots, dependency
outcomes, saved supervisor decisions, and recorded spend. Recovery creates a
fresh integration worktree at the last saved commit. It does not rewind an old
retained tree or apply changes to the user's checkout. Source HEAD and the
original tracked/untracked working-tree contents must still match.

Hard-exit tests use real Git worktrees and `os._exit(73)` during a worker, after
applying a candidate but before recording integration, and after recording a
supervisor decision. They verify that completed workers are not repeated,
patches integrate once, dependents see prior changes, pending native tool
evidence survives, and previously reported costs and limits remain in force.
They also cover later edits to a cached candidate, changed source trees,
concurrent recovery, and an exhausted budget through the CLI.

Graph recovery is explicit through the CLI. It does not yet automatically restart
an interrupted graph from the conversational UI. Unreported in-flight charges
cannot be reconstructed from a process checkpoint; receipts that were saved
remain counted. Verification and an in-flight planning request may need to run
again if they never reached a durable completion boundary.

## Cancellation and the final summary

Network waits are isolated from tool execution. Cancellation returns promptly,
shuts down a request socket when available, and discards any late response before
it can execute a tool. Custom transports or DNS that cannot be interrupted may
finish in a daemon thread; this is not a guarantee that the upstream stops billing.
The same adapter covers native Responses and the streaming provider adapters.

Real localhost tests stall before headers and during a body for both blocking
and streamed chat completions. Cancellation must return in under one second.
Fake-transport tests deliver a late write call and verify that it never executes.

The live comparison exposed two additional bugs: the tools-withheld final summary
request omitted the configured reasoning policy, and cancellation during that
request discarded the usage already reported by the preceding tool rounds.
Both are fixed and covered on blocking and streaming paths.

## Generation policy

OpenRouter accepts an explicit `reasoning` mapping in provider configuration;
`max_tokens` remains explicit and is never silently increased. The policy carries
through the final summary. The [OpenRouter documentation](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
explains that reasoning and visible output commonly share the same output budget,
with supported controls varying by model. HTTPX's [timeout documentation](https://www.python-httpx.org/advanced/timeouts/)
describes network-operation timeouts; these are distinct from a user cancelling
a run.

The same frozen DRC parser fixture and saved implementation brief were used for
all comparisons. Only the parser and synthetic acceptance tests were model-readable;
the original test suite ran locally. No new global MiMo defaults are justified
by this small evaluation. Model, reasoning policy, output ceiling, completion,
verification, elapsed time, reported charges, and unresolved reservations are
recorded separately.

## Live results and spending

| Policy | Output cap | Result | Elapsed |
|---|---:|---|---:|
| Low reasoning effort | 8,192 | Cancelled during second request | 120.06 s |
| Reasoning disabled, before summary fix | 8,192 | Cancelled during final summary | 90.04 s |
| Reasoning disabled, after summary fix | 8,192 | First summary completed; retry cancelled later | 120.03 s |

The last candidate still failed 9 of 28 parser tests; all 50 protected files
were unchanged. These runs demonstrate prompt deadline handling and expose
configuration/accounting bugs, **not improved coding reliability**. The short
deadlines and restricted tools also limit comparisons with ordinary project runs.
No model-default change or successful end-to-end coding claim follows from them.

Cumulative known OpenRouter charges are **$0.008468748**. Unresolved cancelled
requests retain **$0.885276** in conservative reservations, making the cumulative
upper bound **$0.893744748**, below the user's $1 authorization. Missing receipts
are not counted as zero. For the pre-fix cancelled summary, response-level usage
receipts recover $0.0008124992 that the worker's callback had incorrectly omitted.

The [machine-readable observations](validation/2026-11-16-generation-policy.json)
include every response receipt and reservation. The
[last unverified candidate](validation/2026-11-16-etchant-candidate.diff) is retained
for inspection; it was not applied to Etchant.

## Regression validation

The full suite passed **3,104 tests in 152.80 seconds**, using isolated
home/config/cache and localhost sockets for HTTP/ACP tests. Static error checks
and whitespace checks also passed. A subsequent focused regression covers
resuming an append-only log with a torn last line: valid records survive,
sequence numbers continue, and the original malformed fragment remains available
for inspection. Graph recovery itself uses its separate atomic checkpoint.

An optional live OpenAI escalation was rejected by automatic approval review
because destination-specific permission to send the private parser was judged
insufficiently explicit. It was not run. The live continuation used OpenRouter
only; cross-lane evidence transfer and escalation are exercised offline.
