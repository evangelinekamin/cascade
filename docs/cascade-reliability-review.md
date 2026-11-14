Cascade reliability review — 2026-09-05

Reviewed checkout: `0c48a68`. This is an assessment, not a claim that the issues below have been fixed. No provider requests or paid model evaluations were started for this review.

**The product the user asked for**

The Claude development history contains a consistent request, particularly on August 3–5 and September 4: keep one ongoing conversation with a capable planner, delegate implementation to affordable workers, verify the result, recover from failures, and put completed work in the user's project. Switching models, continuing work, and resuming a session should preserve that conversation. The user should not have to operate worktrees, reconstruct failed runs, repeatedly say “continue,” or interpret unexplained periods of silence.

The recurring failures span permission denials, lost context, provider selection, worktree setup, integration, incomplete runs, accounting, and rendering. There have been substantial fixes; it would be inaccurate to call all the historical bugs current. But the same user journey still crosses several implementations with different behavior.

**1. Completion and recovery need an explicit owner — highest priority**

In `cascade/swarm/cascade_run.py:861`, a round with no integrated tasks exits before the orchestrator gets a recovery turn. At line 872, a passing merged plan exits before the orchestrator can assess whether the original objective is complete. Follow-up planning therefore runs for partially successful, still-failing plans, not as a general objective-completion loop.

Two offline reproductions using the existing continuation fixtures and real temporary git worktrees confirmed both behaviors: a successful first task prevents a queued missing-deliverable plan from ever being requested; an entirely failed first round similarly prevents a queued recovery plan from being requested. Both have zero orchestrator follow-up calls.

A green test suite establishes that the selected tests pass. It does not establish that the planner covered every requested deliverable. Introduce separate facts for tests passing, tasks completed, changes integrated, changes applied, and objective accepted. Give the supervisor an evidence-based completion/recovery turn at the execution boundary, with bounded retries and explicit reasons for stopping. Permanent account errors should retire the affected lane; whether another configured lane can continue is a separate decision.

**2. Consolidate execution behind the conversation**

`cascade/swarm/auto.py:658` explicitly maps an automatically selected CASCADE route to FANOUT. The actual cascade execution lives in `cascade/screens/main.py:_cascade_worker`, reached through the manual toggle. Its continuation and automatic application behavior are not the same path as an ordinary routed prompt. The screen also owns planning, provider resolution, accounting, persistence, and application orchestration.

This helps explain why “we fixed cascade” does not necessarily fix the user's next ordinary prompt. Move the run lifecycle into a UI-independent service and have terminal, headless commands, and evaluation invoke it. Preserve the deliberate `/cascade` toggle, but stop advertising a route the executor substitutes for another. Let the conversational supervisor select execution tools once it understands the task; reduce the regex/router machinery that guesses an entire workflow from the opening sentence.

Keep worktree isolation for concurrent writers. The problem is the number of independently maintained behaviors surrounding it, not proof that isolation itself should be removed.

**3. Conversation preservation is still lossy**

`cascade/conversation.py:268` trims the oldest projected messages to an 80,000-character default, independently of the model's full window. That can remove the prior-context summary itself. A direct reproduction with an earlier instruction, an 80,000-character assistant response, and “Continue” returns only that assistant response and “Continue”; the instruction and supplied compaction summary disappear. This is current behavior, not merely an old transcript bug.

`cascade/transcript.py:111` projects tool activity into prose, retaining at most 60 tool lines. `cascade/providers/base.py:Message` does not represent the full native assistant/tool exchange. The recent thought-signature fix preserves signatures inside the OpenAI-compatible tool loop, but that is different from preserving provider-native continuation state across user turns and restarts.

Store structured conversation events as the durable source, including tool call/result linkage and provider continuation data where applicable. Derive display and provider context from it. Protect the active objective, constraints, and recent exchanges when compacting; do not silently discard the summary in a second budget pass. Cross-provider translation should be explicit about what cannot transfer.

**4. Provider resolution still has conflicting authorities**

`ConfigManager.get_escalation_lane` accepts an escalation provider without an explicit model. `resolve_roles` in `cascade/swarm/roles.py:103` only honors that configuration when an escalation model is also present.

Reproduced with a temporary configuration: `escalation_provider: gemini` and an empty model produce `('gemini', '')` from the shared accessor, but the cascade verifier resolves to the test-mode OpenRouter model. This is a specific remaining gap despite the recent escalation fixes.

Resolve provider, model, transport, account, and fallback policy once per run. All execution paths and displayed labels should consume that immutable resolved selection. Separate the worker's escalation role from an independent reviewer: the current “verifier” is principally a replacement worker after test failures, not an automatic second opinion on successful code.

**5. Integration and verification require stronger boundaries**

The August history identifies verification-generated lockfiles as a cause of discarded work. The current worker verification still invokes the command in the worker tree (`solve.py:1133`); cascade then captures its diff. Integration retries conflicts with only owned paths (`cascade_run.py:675`) and can classify the task as integrated while reporting dropped paths.

Dropping paths is visible now, which is an improvement. It still needs a correctness decision: losing an undeclared source change is different from excluding a generated cache. Capture candidate changes before verification, control or isolate verification side effects, and require explicit reconciliation when integration discards substantive changes. Validate the exact candidate that will land. Preserve partial work and allow recovery without replaying completed tasks.

**6. Test the user's journeys as the release criterion**

The existing suite contains useful real-git, streaming-protocol, persistence, and Textual tests; it is not all superficial mocks. This review ran 96 focused tests successfully, plus the two diagnostic continuation reproductions. The full-suite run stalled during async teardown around the first `test_cascade_feedback` UI test and reached its 180-second timeout. A second run excluding that file also stalled later and was stopped. The captured stack was inside `pytest_asyncio` runner shutdown; this requires environment/task-lifecycle diagnosis, not an assumption that the assertions failed. No full green result is claimed.

Add a small release matrix around the actual failures from the conversations: start in a dirty or newly initialized repo; read untracked research; discuss then launch; switch models; recover a failed worker and a merge conflict; apply once; interrupt and restart; continue from preserved context. Drive these through the same production service and the actual terminal entry point. Use deterministic provider simulations for injected failures and a small budgeted live smoke run for transport compatibility. Passing task-level unit tests must not substitute for completing these journeys.

**Recovered Gemini evaluation**

The final unreported artifacts are in the Claude scratchpad `flash-eval-3/atelier4-*`. The Gemini 3.8 row records 554.4 seconds, $0.7337, 60 tool calls, five write calls, 90.1% cached input, and `3 failed, 306 passed`. It stopped at `MAX_TOOL_CALLS`, not a successful finish. MiMo's earlier row records $0.0250 and 313 passing tests.

These are recovered harness measurements, not independently validated rankings. The scratch harness uses its own tool loop instead of Cascade's production loop; its write tool can edit the tests used for final scoring; its diff stat omits untracked files. The final Solar lane made zero writes yet ended with four failures against the stated earlier 295-pass baseline, so comparable clean starting environments are not established. Rebuild the evaluation around frozen identical fixtures, protected external acceptance tests, recorded dependency versions, and explicit model/transport/thinking settings. Measure time and cost to an accepted result alongside throughput. First run a small tool/signature/stream canary; only then run Atelier-sized tasks.

**Google subscriptions**

Google's [May 19 transition announcement](https://developers.googleblog.com/an-important-update-transitioning-gemini-cli-to-antigravity-cli/) says consumer Gemini CLI access for AI Pro/Ultra ended June 18, 2026 and directs users to Antigravity CLI. This conflicts with the still-published Gemini CLI plans page, so the dated transition notice is the stronger basis for implementation planning. Cascade's existing `gemini -p` OAuth proxy should not be assumed to unlock those subscriptions.

The [Gemini 3.8 model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) confirms the direct API model and its 65,536-token output limit. API access and subscription access are separate questions. Verify the supported Antigravity authentication/noninteractive interface and model availability for each account before building an adapter. Two Pro accounts are not evidence of pooled API credits or twice the sustainable throughput. No account entitlement was probed in this review.

**Recommended sequence**

First preserve the current baseline and turn these failure cases into acceptance tests. Then consolidate run ownership and provider resolution, repair context preservation and completion decisions, and harden integration/recovery. Finish with the terminal journey tests and a controlled Gemini comparison. Keep the working providers, tools, streaming, history, and isolation code while moving their boundaries incrementally; a wholesale rewrite would discard useful work and recreate the same untested seams.
