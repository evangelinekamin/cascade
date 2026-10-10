# Native Codex provider

Cascade connects directly to the Codex Responses backend using OpenAI subscription
OAuth. The old Codex subprocess adapter has been removed. Claude and Gemini's
CLI adapters and importing historical Codex conversations remain available.

## Setup

Run `cascade-cli login openai` in a terminal. Cascade opens a browser, validates a
PKCE callback on localhost port 1455, and stores tokens privately in
`~/.config/cascade/tokens/codex.json` (respecting `XDG_CONFIG_HOME`). Existing
`$CODEX_HOME/auth.json` or `~/.codex/auth.json` credentials can also be reused.
Refreshes are serialized and saved atomically with private file permissions.

Relevant configuration:

```yaml
providers:
  openai:
    enabled: true
    api_key: '@codex-cli'
    auth_mode: codex
    model: gpt-6-astra
    reasoning_effort: low
modes:
  plan:
    provider: openai
    model: gpt-6-astra
```

The legacy sentinel `@codex-cli` now detects native or existing CLI credentials;
it does not launch a subprocess. Worker models are configured separately.
API keys remain supported: GPT-6 models use public Responses, and older models
retain the existing Chat Completions adapter. Subscription failures never silently
fall back to paid API usage.

## Streaming, tools, and context

Text streams as it arrives. Returned reasoning summaries provide progress, and
completed function calls execute through Cascade's permission and hook system.
The planner can call `launch_cascade` to delegate implementation to workers.
A truncated or failed response cannot execute its partial tool calls.
Cancellation checkpoints preserve finished tool results and explicitly identify
calls that were not executed.

Same-model history retains native response items, including encrypted reasoning
when the service returns it, across storage and resume. Other providers receive
readable messages, returned summaries, tool arguments and results. Encrypted
reasoning is opaque and is never translated into another model's reasoning.
This preserves useful evidence; it does not establish that another model becomes
more capable. Portable evidence is bounded, so it is not a complete execution log.

The subscription backend has different request constraints from the public API:
Cascade omits unsupported temperature and output-token limits. It still enforces
tool-round limits and supports cancellation. The lane's context window is the
input a request may carry, 280K tokens for the GPT-5 family by default, not the
advertised 400K, which includes room for output; a `context_window` set for this
provider means the same. Compaction, the history budget and the request guard
all read that one number. Endpoint compatibility and account
model availability may change; authentication, quota, and incomplete-stream
failures surface as errors rather than triggering a subprocess fallback.

## Validation on 2026-09-06

Regression coverage includes native request serialization, streaming terminal
items, encrypted-state replay, permissions, cancellation, token refresh rotation,
PKCE, database persistence, and portable cross-provider context.

A live Astra-low run read a value through a Cascade tool and recalled it on a
second turn. A separate complete run used Astra to plan and supervise MiMo 2.5,
implement a Python behavior change in a worktree, add tests, verify the merged
candidate, accept the objective, and apply it. External assertions passed.
The complete run took about 141 seconds and reported $0.000761 in worker and
supervisor API cost; subscription planner usage is separate. This is a small
integration check, not a broad quality or latency benchmark. The live trivial
turn did not emit encrypted reasoning; encrypted replay is covered by fixtures.

References: [OpenAI authentication](https://developers.openai.com/codex/auth),
[Responses and current model guidance](https://developers.openai.com/api/docs/guides/latest-model),
and the [protocol implementation supplied for comparison](https://github.com/EvanZhouDev/openai-oauth).
Cascade's Python implementation does not execute that third-party package.
