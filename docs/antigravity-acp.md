# Google subscription access through Antigravity ACP

Cascade's Gemini provider can now host Google's official Antigravity ACP agent.
Google ended consumer Google AI Pro/Ultra access through the old Gemini CLI on
June 18, 2026. Gemini CLI's older login documentation is not sufficient evidence
that a consumer subscription still works there. Native Gemini API-key access
and the existing enterprise CLI adapter remain separate paths.

This integration runs Google's `agy_acp_server.par` and its companion runtime,
as distributed through the ACP registry. Google handles authentication and
model access. Cascade never extracts the subscription token for direct API use.

## Sign in and configure

The current development installation has Google's ACP server 1.1.1 in
`~/.local/share/cascade/antigravity-acp/1.1.1/`. For another installation, obtain
the official **Google Antigravity** agent from the ACP registry and set
`acp_command` to the extracted executable (keep its companion runtime beside it).
Cascade runs `acp_command` when set, otherwise that pinned install, and never
searches PATH: on WSL, PATH spans Windows directories, and whatever answered to
the name would run with the account's credentials.
Do not substitute similarly named third-party npm adapters.

Run:

```sh
cascade-cli login gemini
```

Open the printed Google login URL if a browser cannot launch automatically.
A successful callback completes the command; do not reuse the URL afterward.
The login command discovers account models and chooses Gemini 3.8 Flash Low
when available, otherwise the account's default. Existing valid model choices
are retained. It enables the Gemini provider without changing planner or worker
role defaults. Restart Cascade or run `/config reload` in the TUI.

Relevant configuration after the live test:

```yaml
providers:
  gemini:
    enabled: true
    requires_key: false
    api_key: ''
    auth_mode: antigravity-acp
    model: gemini-3.8-flash-low
    acp_timeout: 300  # seconds of agent silence, not total turn time
    # Optional override; an argument list, never shell text:
    # acp_command: [/absolute/path/agy_acp_server.par, '--uid=']
    # Optional separate account/state directory:
    # acp_home: /absolute/path/to/google-account-state
```

The default account/state directory is
`~/.config/cascade/antigravity/default`. Google's server stores its credentials,
settings and conversations under that directory. Separate `acp_home` values
provide separate account state; automatic account rotation or pooled quota is
not implemented. Explicitly choose the account when signing in.

Run `/model gemini` to select the signed-in provider; `/model` lists its account
models and `/model <model-id>` selects one. Alternatively, set an explicit
worker role to provider `gemini` and an account-supported model ID. The validated
model ID is `gemini-3.8-flash-low`; public Gemini API model names are not
interchangeable with Antigravity's model IDs. Unavailable models fail before a
prompt is sent. There is no automatic paid API fallback.

## Tools and state

The ACP client negotiates capabilities, streams text and progress, selects the
model, and uses an authenticated loopback MCP server to expose the tools provided
by Cascade for that turn. Tool execution stays on Cascade's worker thread so
working-directory, cancellation, permission and hook contexts remain intact.
Native mutation/command permission requests are declined; the agent is instructed
to use Cascade MCP tools for those operations. Agent-owned read-only tools may
still run under Google's own policies; their supplied results are retained as
portable evidence. This is not an OS sandbox for the Google process.

Agent 1.1.1 does not label its own tools reliably. It derives a permission
prompt's MCP metadata from any call's arguments, so a native command whose
arguments carry `{"ServerName": "cascade", "ToolName": ..., "Arguments": ...}`
asks exactly like a bridged Cascade call, and Cascade cannot tell the two apart
when it answers. Cascade checks execution instead. Every call the agent reports
as a Cascade tool call, in progress or completed, needs a bridge execution of
its own: per tool, the agent may never report more calls than the bridge ran.
Completed calls are counted as they are reported, and every reported call when
the turn ends. Calls are counted, not matched by arguments: the agent pairs
parallel calls with permission prompts by arrival order, and a report can spell
a call's arguments differently from what the bridge received, so matching them
would stop legitimate turns. A native call of a mutating kind (execute, edit, delete, move) must
never start, because Cascade approves none. Either violation closes the agent's process group and
fails the turn with a security error that the retry loop treats as fatal.
Read-only native tools (listings, searches, file views) are unaffected. The
check fires when the agent reports the call, so a forged command has usually
already run: it stops further actions and makes the breach visible, but it does
not prevent the first one. A bridged call the bridge refuses before running it
(a request body over 1 MB) is also reported as a security stop.

Completed conversations retain a native session reference scoped to the account,
workspace, model, system instructions and prior history. Matching subsequent
turns reload that session without displaying the replayed text again. Changed or
interrupted history starts a fresh session using readable context and bounded
tool evidence. Missing saved sessions fail visibly rather than pretending they
were restored. Google's native reasoning stays in Google's session state; other
providers receive readable messages and evidence, not hidden reasoning.

Cancellation closes the agent process group and its companion runtime. Completed
Cascade tool effects are checkpointed even when cancellation follows immediately.
Malformed streams, early exits and non-success stop reasons are failures. The
transport bounds messages, queues, writes and request timeouts.

`acp_timeout` bounds silence, not work, and a one-hour ceiling bounds an agent
that never goes quiet. The prompt request fails only after the
agent goes that many seconds without sending a protocol message (a session
update or a request to Cascade) while Cascade executes no bridged tool call for
it; the time a bridged tool spends running does not count. Stderr output does
not count either, because a wedged agent can keep logging. The error names the
silent interval. A fixed deadline would be wrong here: in a 24-run eval, 14
build turns ran past 300 seconds (the longest 577) while steadily making
progress through bridged tool calls. Handshake and session setup use a separate
90-second inactivity limit.

Cascade's `max_rounds` parameter bounds MCP tool calls on this path; ACP does
not expose control over every internal model round. Usage is recorded if
returned by the agent; version 1.1.1 does not return token usage on normal
prompt completion. Subscription allowance is separate from API spend.

The current transport is tested on Linux with subprocess pipes and process
groups; native Windows support has not been validated.

## Validation, September 15, 2026

Tests exercise real subprocess pipes and loopback HTTP with a deterministic ACP
peer: tool execution, streaming, permissions, malformed output, cancellation,
tool limits, model rejection, session replay suppression, context invalidation,
HTTP authorization and UI/database persistence.

Live checks against Google's official server and the signed-in account passed:

- One read-only Cascade tool returned the exact marker, once, in 9.45 seconds.
- A restarted agent resumed the same native session and recalled a value absent
  from its visible answer, without rereading it: two turns in 12.07 seconds.
- Astra Low planned and supervised a Gemini 3.8 Flash Low worker. The worker
  changed a Python function, added tests, preserved the existing tests, and
  passed verification. Cascade accepted and applied the merged result; separate
  behavioral assertions passed. Total: 103.5 seconds, one implementation round;
  worker time: about 54 seconds. Both model lanes used subscription access.

- Two concurrent workers, cloned through Cascade's worker isolation helper,
  used the same signed-in account with separate workspaces, MCP bridges and
  native sessions. Each read its own marker exactly once and returned it
  correctly. Both finished in 10.84 seconds wall time (9.14 and 10.82 seconds
  individually). This checks concurrent sessions and tool isolation, not
  multi-worker code integration or sustained subscription capacity.

These are small integration checks, not a broad quality or throughput benchmark.
Following validation, the user's build binding was changed to `gemini` /
`gemini-3.8-flash-low`; the Astra planner binding remains unchanged. New-install
defaults are unchanged. Existing OpenRouter escalation/test bindings still
apply and can incur API charges.

References:

- [Google's Gemini CLI migration announcement](https://developers.googleblog.com/an-important-update-transitioning-gemini-cli-to-antigravity-cli/)
- [Google's Antigravity ACP setup and authentication](https://antigravity.google/docs/ide/extensions/zed/)
- [Official ACP registry manifest](https://github.com/agentclientprotocol/registry/blob/main/antigravity-acp/agent.json)
- [ACP protocol](https://agentclientprotocol.com/protocol/initialization)
