"""Model-selected orchestration for normal Cascade prompts.

The classifier is a cheap control-plane call; it never edits files.  Execution is
then delegated to one of the capability-constrained paths: normal chat, read-only
reconnaissance, a focused verified solve, a sequential pipeline, or validated
parallel fanout. Slash commands remain explicit debug/override controls.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from contextlib import nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable, Optional

from .events import apply_command, landing_lines
from .goal_benchmark import project_benchmark
from .fanout import NOT_A_DECOMPOSITION, run_fanout
from .lifecycle import CancellationToken, RunCancelled, RunContext, TaskStatus
from ..context.cost_source import REPORTED
from ..providers.usage import Usage
from .outcome import RunOutcome
from .pipeline import run_pipeline
from .solve import run_solve
from .workspace import WorkspaceTools
from .worktree import WorktreeManager


class WorkflowKind(str, Enum):
    CHAT = "chat"
    RECON = "recon"
    SOLVE = "solve"
    PIPELINE = "pipeline"
    FANOUT = "fanout"
    CASCADE = "cascade"


@dataclass(frozen=True)
class RouteDecision:
    workflow: WorkflowKind
    reason: str
    confidence: float
    worker_tier: str = "bulk"
    router_provider: str = "heuristic"
    router_model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    history_hint: str = ""


@dataclass(frozen=True)
class AutoResult:
    decision: RouteDecision
    outcome: RunOutcome
    text: str
    execution_provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    # Per-provider breakdown carried up from the underlying Solve/Pipeline/Fanout
    # result (plus the router's own call) so an escalation's tokens/cost are
    # credited to the model that incurred them, not lumped under the base
    # provider. (provider, input_tokens, output_tokens) and (provider, cost).
    tokens_by_provider: tuple[tuple[str, int, int], ...] = ()
    cost_by_provider: tuple[tuple[str, float], ...] = ()
    worktree_path: str = ""
    changed_files: tuple[str, ...] = ()
    # The re-appliable patch the underlying run produced, carried up so a routed
    # workflow can feed /apply exactly as the explicit /solve command does.
    # Only solve builds one; pipeline and fanout leave it empty.
    patch: str = ""
    diff_stat: str = ""
    iterations: int = 0
    verification_kind: str = ""
    models_used: tuple[str, ...] = ()


ProgressCallback = Optional[Callable[[str, str], None]]

_RECON_READONLY_SYSTEM = (
    "Inspect the repository to answer the request. You have only read-only "
    "tools. Cite file paths and concrete evidence; do not claim to have changed "
    "anything."
)

# Test mode: the goal is to CONFIRM the project works, so running its checks is
# the whole point. The permission gate still stops anything destructive.
_RECON_VERIFY_SYSTEM = (
    "Verify whether this project actually works, and report concrete pass/fail "
    "evidence. You MAY run its tests, type-checks, linters, and build (e.g. "
    "'npm test', 'npm run build', 'pytest', 'tsc --noEmit') -- running them is "
    "how you confirm it works, not a guess from reading. Prefer the project's "
    "own configured commands. Do NOT edit source files; build artifacts and "
    "temp files are expected. Cite file paths and the actual command output."
)


_ROUTER_SYSTEM = """\
You route software-assistant requests. Ordinary prose is the primary interface:
the user should not need to know or remember workflow commands. Choose the
smallest workflow that can complete the whole request safely:

- chat: conversation, ideation, or a question that needs no repository access.
- recon: read/search/trace/review the repository without changing any file.
- solve: one focused code change that can be verified in one worktree.
- pipeline: multiple dependent code changes that must build on one another.
- fanout: multiple genuinely independent code changes with disjoint file ownership.
- cascade: a multi-part objective -- several fixes or features, a list of asks, or
  work spanning a subsystem or the project end to end -- planned first, then fanned
  out in waves and verified until the whole objective is met.

Choose cascade when the request carries more than one substantial deliverable: it
plans, fans out, verifies and lands on its own, so it is the right home for a big
ask rather than a single worker's. Choose pipeline only for an explicitly
sequential chain ("do X, then Y").
Choose pipeline when the deliverables depend on earlier investigation or edits.
Choose fanout when two or more substantial deliverables have credible disjoint
file ownership and can be verified independently. Prefer solve when coordination
would add no value. Never infer a code edit from explanation or review alone.

solve, pipeline, fanout and cascade build in an isolated worktree, and a worker
there sees only the prompt it was handed. They therefore require concrete,
nameable deliverables -- you must be able to say what file or behaviour changes.
When the objective still has to be DISCOVERED ("figure out what to do next",
"make it good enough to use", conversational filler around a vague ask), that is
chat -- which can investigate and then act with tools in the user's own tree --
or recon when only reading is wanted. Never hand a request the user has not yet
turned into work to an isolated lane.

Also choose worker_tier:
- fast: a tiny, localized, low-blast-radius solve that tests can verify; this may use
  a very fast but less reliable model and will escalate if it fails.
- bulk: normal verified implementation work.
- frontier: unusually difficult or ambiguous implementation work.
Use bulk unless fast or frontier is clearly justified. The tier is ignored for chat,
recon, pipeline, fanout, and cascade.
"""

_ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "workflow": {
            "type": "string",
            "enum": [kind.value for kind in WorkflowKind],
            "description": (
                "The smallest safe workflow for the request. The isolated-worktree "
                "lanes (solve, pipeline, fanout, cascade) require concrete, nameable "
                "deliverables; an objective that must first be discovered is chat or recon."
            ),
        },
        "reason": {
            "type": "string",
            "description": "One short sentence explaining the routing decision",
        },
        "confidence": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
        },
        "worker_tier": {
            "type": "string",
            "enum": ["fast", "bulk", "frontier"],
            "description": "Initial worker strength for a focused solve",
        },
    },
    "required": ["workflow", "reason", "confidence", "worker_tier"],
    "additionalProperties": False,
}

# The change verbs shared by the edit rules below.
_EDIT_VERBS = (
    r"fix|add|remove|delete|rename|implement|create|update|change|refactor|"
    r"replace|wire|build|make|extract|move|split|revert|bump|upgrade|migrate|"
    r"write|patch|correct|repair|introduce|enable|disable|convert|rewrite"
)

# An edit verb opening the prompt OR any of its lines/list items. A multi-part
# objective is usually written as a list, so the imperative that proves it is a
# change request rarely sits at character zero.
_EDIT_IMPERATIVE_RE = re.compile(
    rf"(?:^|\n)\s*(?:[-*]|\d+[.)])?\s*(?:please )?(?:{_EDIT_VERBS})\b",
    re.IGNORECASE,
)
# A second imperative joined onto the first -- "fix the parser and add a test".
# _EDIT_IMPERATIVE_RE only sees line-initial verbs, so without this the plainest
# way a user writes "several fixes" counted as one.
_CONJOINED_EDIT_RE = re.compile(
    rf"\b(?:and|also|plus|as well as|then|after that|followed by)\s+"
    rf"(?:please )?(?:{_EDIT_VERBS})\b",
    re.IGNORECASE,
)
# An explicitly sequential chain -- "do X, then Y" -- is what pipeline exists
# for: one worktree, each step building on the last. Checked BEFORE the
# multi-part rule, because a two-step chain also reads as two deliverables.
_SEQUENTIAL_RE = re.compile(
    r"\b(?:and then|then|after that|afterwards|followed by|once that(?:'s| is) done)\b",
    re.IGNORECASE,
)
# Breadth markers: a scope no single worker owns. Deliberately NOT bare
# "every"/"each"/"across"/"multiple" -- those describe the scope of ONE
# mechanical edit ("rename every occurrence of foo") at least as often as they
# describe several, and mis-routing that to a worktree fan-out is exactly what
# this router's precision-first doctrine exists to prevent.
_MULTIPART_RE = re.compile(
    r"(?:"
    r"\b(?:end[- ]to[- ]end|work through|full pass|whole project|"
    r"each provider|every provider|across the providers|"
    r"independent|in parallel|fan out|subagents?)\b"
    r"|(?:^|\n)\s*(?:[-*]|\d+[.)])\s+"
    r")",
    re.IGNORECASE,
)


# An ask whose OBJECTIVE is not yet known: the user is asking what to do, not
# naming work to do. A worktree worker sees only the prompt it was handed, so it
# cannot answer this -- it can only restate it, which is exactly what happened
# when "feel free to figure out what we need to do next and just finish it" was
# planned into one subtask and run in a worktree until the provider died. Chat
# can investigate first and then act with tools in the user's own tree.
_DISCOVERY_RE = re.compile(
    r"\b(?:"
    r"figure out (?:what|where|why|how)|work out (?:what|where|why)|"
    r"decide what|"
    r"what (?:we|you|i) (?:need|needs|should|ought) to (?:do|work on|build|fix|tackle)|"
    r"what(?:'s| is) next|what to do next|next steps?|what needs doing|"
    r"good enough to (?:actually )?use|"
    r"whatever (?:you think|needs doing)|anything you think"
    r")\b",
    re.IGNORECASE,
)
# A written-out list is concrete deliverables even when the prose around it is
# vague, so it keeps the multi-part rules rather than the discovery one.
_LIST_ITEM_RE = re.compile(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+\S")


def _is_discovery_ask(text: str) -> bool:
    """Whether *text* asks what to do rather than naming work to do."""
    if _LIST_ITEM_RE.search(text):
        return False
    return bool(_DISCOVERY_RE.search(text))


def _edit_imperative_count(text: str) -> int:
    """How many separate change requests *text* names.

    Line-initial imperatives (a list) plus conjoined ones (one sentence), so
    the same two deliverables count the same however the user laid them out.
    """
    return len(_EDIT_IMPERATIVE_RE.findall(text)) + len(
        _CONJOINED_EDIT_RE.findall(text)
    )


def _is_multipart_edit(text: str) -> bool:
    """Whether *text* unambiguously asks for several substantial changes.

    An explicit breadth marker (a list, "end to end", "every provider") or two
    line-initial imperatives decide it locally. Two verbs joined in one
    sentence -- "fix the parser and add a test" -- do NOT: that is at least as
    often one small edit as it is several, and a cascade run costs recon, a
    planning turn and a worktree per task. Precision-first means that shape
    abstains to the model router rather than paying that price on a guess.
    """
    if _MULTIPART_RE.search(text):
        return True
    return len(_EDIT_IMPERATIVE_RE.findall(text)) >= 2


def _is_conjoined_edit(text: str) -> bool:
    """A second edit verb joined onto the first in one sentence.

    Neither a plain chat edit nor a clear multi-part objective: the local
    router abstains on it and lets the model router weigh the two.
    """
    return bool(_CONJOINED_EDIT_RE.search(text))


# Precision-first LOCAL router -- a handful of ALLOWLIST rules that fire only on
# unambiguous imperatives and abstain (return None) on everything else, deferring
# to the model router. This deliberately favors precision over recall (the
# roadmap's "allowlist-known-transparent > denylist-known-bad" lesson): it must
# never confidently mis-route. The embedding tier (Phase 2) grows recall from
# this safe floor.

# An edit imperative: a core change verb governing a concrete object
# (determiner + word). Anchored at the start, so a question ("should we add...")
# or a buried mention ("the tests add coverage") cannot match, and a bare
# pronoun object ("fix it") fails the determiner requirement -> abstains.
_SOLVE_ALLOW_RE = re.compile(
    r"^(?:please )?"
    r"(fix|add|remove|delete|rename|implement|create|update|change|refactor|"
    r"replace|wire|build|make|extract|move|split|revert|bump|upgrade|migrate|"
    r"write|patch|correct|repair|introduce|enable|disable|convert|rewrite) "
    r"(the|a|an|this|that|these|those|my|our|its|all|each|every|another|some) "
    r"\S+",
    re.IGNORECASE,
)
# A read imperative naming a repository object -> recon. A qualifier or two may
# sit before the object ("review the AUTH module"), but the object set is
# deliberately code-specific and excludes generic nouns like "function"/"class",
# so general knowledge ("explain how the map function works") abstains rather
# than spawning a read-only pass.
_RECON_ALLOW_RE = re.compile(
    r"^(?:please )?"
    r"(read|review|inspect|explain|trace|audit|examine|summari[sz]e|describe) "
    r"(?:the |this |that |our |my |its )?"
    r"(?:[\w-]+ ){0,2}"
    r"(repo|repository|codebase|code|module|modules|implementation|file|files|"
    r"config|configuration|schema|package|packages|endpoint|endpoints|handler|"
    r"handlers|component|components|widget|widgets|screen|screens|provider|"
    r"providers|diff|commit|commits|test suite|tests?)\b",
    re.IGNORECASE,
)
# The WHOLE prompt is a greeting/acknowledgement -> chat. fullmatch means a
# greeting PREFIX on an action ("hey, continue fixing it") does not match.
_GREETING_RE = re.compile(
    r"\s*(hi|hey|hello|thanks|thank you|thx|ty|yo|sup|ok|okay|cool|nice|great|"
    r"perfect|awesome|good (?:morning|afternoon|evening))"
    r"[\s,!.]*(that worked|it works|works|thanks|perfect)?[\s.!]*",
    re.IGNORECASE,
)


def _is_git_worktree() -> bool:
    """Whether the launch directory sits inside a git work tree.

    Every non-chat workflow builds in a git worktree, so orchestration is only
    meaningful inside a repository. Outside one, prompts must fall back to
    ordinary chat rather than die on a raw ``fatal: not a git repository``.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=2,
        )
    except Exception:
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def should_auto_orchestrate(app, mode: str) -> bool:
    """Return whether ordinary prompts in *mode* should be model-routed."""
    try:
        config = app.config.get_orchestration_config()
    except Exception:
        return False
    if not (bool(config.get("enabled")) and mode in config.get("modes", ())):
        return False
    # All routed workflows build in a git worktree; outside a repository there is
    # nothing to orchestrate, so let the prompt fall through to ordinary chat.
    return _is_git_worktree()


def _lane_preferences(config: dict, lane: str) -> dict:
    """The routing block for *lane*, falling back to the global one.

    Reads defensively rather than by key: a config assembled by hand (a test, a
    caller that did not go through get_orchestration_config) still routes on the
    global block instead of raising.
    """
    lane_block = config.get(f"{lane}_provider_preferences")
    if isinstance(lane_block, dict) and lane_block:
        return lane_block
    return config.get("provider_preferences") or {}


def _lane_provider(
    app, provider_name: str, model: str, preferences: dict,
    caps: "dict[str, int] | None" = None,
):
    """Clone a configured provider for a control/recon lane without mutating chat.

    *caps* holds named config fields at or below a limit; a smaller configured
    value is an operator choice and wins. They are applied to the config the
    clone is built from, because OpenRouter restores its window to that value
    when it folds in endpoint metadata on the first request.
    """
    original = app.providers.get(provider_name)
    if original is None:
        return None
    try:
        # Clone from the operator-configured baseline, never the live config:
        # OpenRouter's _apply_meta folds per-model derived facts (context
        # window, price cliff) into the chat provider's config in place, and a
        # lane running a different model must not inherit them -- luna's 272k
        # cliff copied onto a flat-priced mimo lane reads as an operator pin
        # and compacts for a cost that does not exist. Providers that never
        # derive publish no baseline and clone from config unchanged.
        baseline = getattr(original, "configured_baseline", None) or original.config
        limits = {
            field: min(getattr(baseline, field) or cap, cap)
            for field, cap in (caps or {}).items()
        }
        config = replace(
            baseline,
            model=model,
            provider_preferences=dict(preferences),
            **limits,
        )
        clone = type(original)(config)
        # Clones must keep the hook + permission gates they were wired with.
        clone.hook_runner = getattr(original, "hook_runner", None)
        clone.permission_engine = getattr(original, "permission_engine", None)
        return clone
    except Exception:
        return None


def _parse_route_payload(payload: object) -> tuple[WorkflowKind, str, float, str]:
    if isinstance(payload, str):
        match = re.search(r"\{[\s\S]*\}", payload)
        if not match:
            raise ValueError("router returned no JSON object")
        payload = json.loads(match.group())
    if not isinstance(payload, dict):
        raise ValueError("router response was not an object")
    workflow = WorkflowKind(str(payload.get("workflow", "")).strip().lower())
    reason = str(payload.get("reason", "")).strip() or "selected by the workflow router"
    try:
        confidence = float(payload.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    worker_tier = str(payload.get("worker_tier", "bulk")).strip().lower()
    if worker_tier not in ("fast", "bulk", "frontier"):
        worker_tier = "bulk"
    return workflow, reason, max(0.0, min(confidence, 1.0)), worker_tier


def _safe_fallback(reason: str) -> RouteDecision:
    """When the model router is unavailable or fails, fall back to CHAT.

    Chat has file + shell tools and can edit/run directly, so an unrouted prompt
    still gets handled -- without the old lexical heuristic's habit of spawning a
    worktree solve for a prompt it only pattern-matched as an edit.
    """
    return RouteDecision(
        workflow=WorkflowKind.CHAT,
        reason=reason,
        confidence=0.5,
        router_provider="fallback",
    )

def _routing_history_hint(app) -> str:
    """A compact, anonymous tie-breaker derived from this installation's runs."""
    ledger = getattr(app, "run_ledger", None)
    if ledger is None:
        return ""
    try:
        summary = ledger.routing_summary(limit=100)
    except Exception:
        return ""
    parts = []
    for workflow in ("solve", "pipeline", "fanout", "cascade"):
        bucket = summary.get(workflow)
        if not bucket or bucket.get("runs", 0) < 3:
            continue
        runs = int(bucket["runs"])
        succeeded = int(bucket["succeeded"])
        parts.append(f"{workflow} {succeeded}/{runs} succeeded")
    return "; ".join(parts)


def _local_route(prompt: str, mode: str) -> Optional[RouteDecision]:
    """A zero-cost first tier: a confident decision only on an unambiguous
    imperative, else ``None`` to defer to the model router.

    Allowlist rules -- a whole-prompt greeting -> chat, a repo-scoped read
    imperative -> recon, an explicitly sequential edit chain -> pipeline, a
    multi-part edit objective -> cascade, and a simple edit imperative on a
    concrete object -> chat (the chat tool-loop edits and verifies directly and
    cheaply). Everything ambiguous (questions, referential or conversational
    phrasing, any multi-part ask) abstain to the model router, which may escalate
    to solve, fanout, or pipeline. Precision over recall by design: it must never
    confidently mis-route, so recall is intentionally low until the embedding tier
    lands.
    """
    text = prompt.strip()
    if not text or text.endswith("?"):
        return None

    def _decide(workflow: WorkflowKind, reason: str) -> RouteDecision:
        return RouteDecision(
            workflow=workflow,
            reason=f"local rule: {reason}",
            confidence=0.9,
            router_provider="local",
        )

    if _GREETING_RE.fullmatch(text):
        return _decide(WorkflowKind.CHAT, "a bare greeting")
    # Checked before every edit rule: an open-ended ask often carries edit verbs
    # ("just finish it", "make it good enough"), and matching those first is how
    # it reached a worktree lane.
    if _is_discovery_ask(text):
        return _decide(
            WorkflowKind.CHAT,
            "the objective has to be discovered first -- chat investigates and "
            "acts in this tree",
        )
    if _RECON_ALLOW_RE.match(text):
        return _decide(WorkflowKind.RECON, "imperative repository inspection")
    if _EDIT_IMPERATIVE_RE.search(text):
        # A sequential chain is one worktree's work; a multi-part objective is a
        # plan-and-fan-out run. Both used to abstain to the model router, which
        # reliably answered "pipeline" and handed a whole objective to a single
        # worker -- the run that died 0/1 on a baseline step.
        # "then run the tests" is not a second deliverable -- it is how the one
        # edit gets checked, which the chat loop already does in-tree. A chain
        # needs two things to chain.
        if _SEQUENTIAL_RE.search(text) and _edit_imperative_count(text) >= 2:
            return _decide(
                WorkflowKind.PIPELINE, "an explicitly sequential chain of edits",
            )
        if _is_multipart_edit(text):
            return _decide(
                WorkflowKind.CASCADE,
                "a multi-part objective -- plan, fan out, verify, land",
            )
    if _SOLVE_ALLOW_RE.match(text) and not _is_multipart_edit(text):
        if _is_conjoined_edit(text):
            return None
        return _decide(
            WorkflowKind.CHAT,
            "a simple edit imperative -- the chat tools handle it directly",
        )
    return None


def select_workflow(
    app,
    prompt: str,
    mode: str,
    cancel_token: Optional[CancellationToken] = None,
) -> RouteDecision:
    """Route a prompt to a workflow: a zero-cost local rule when it is
    unambiguous, otherwise the configured cheap model, failing conservatively."""
    if cancel_token is not None:
        cancel_token.checkpoint()
    config = app.config.get_orchestration_config()
    history_hint = _routing_history_hint(app)
    if config.get("local_router", True):
        local = _local_route(prompt, mode)
        if local is not None:
            return local
    provider_name = config["router_provider"]
    model = config["router_model"]
    router = _lane_provider(
        app,
        provider_name,
        model,
        _lane_preferences(config, "router"),
    )
    if router is None:
        return _safe_fallback("routing model unavailable; handled as chat")

    try:
        request = f"Current Cascade mode: {mode}\n\nUser request:\n{prompt}"
        if history_hint:
            request += (
                "\n\nRecent local outcomes (weak tie-breaker only; never override "
                f"the request): {history_hint}"
            )
        cancellation_scope = getattr(router, "cancellation_scope", None)
        scope = (
            cancellation_scope(cancel_token)
            if callable(cancellation_scope) and cancel_token is not None
            else nullcontext()
        )
        client = getattr(router, "client", None)
        close_callback = getattr(client, "close", None)
        callback_scope = (
            router.cancellation_callback(close_callback)
            if cancel_token is not None and callable(close_callback)
            else nullcontext()
        )
        with scope, callback_scope:
            ask_structured = getattr(router, "ask_structured", None)
            if callable(ask_structured):
                payload = ask_structured(
                    request,
                    _ROUTE_SCHEMA,
                    system=_ROUTER_SYSTEM,
                    schema_name="cascade_workflow_route",
                )
            else:
                payload = router.ask_single(
                    request
                    + "\n\nReturn JSON only with workflow, reason, confidence, and worker_tier.",
                    system=_ROUTER_SYSTEM,
                )
        if cancel_token is not None:
            cancel_token.checkpoint()
        workflow, reason, confidence, worker_tier = _parse_route_payload(payload)
        usage = router.last_usage or Usage()
        cost = usage.cost or 0.0
        return RouteDecision(
            workflow=workflow,
            reason=reason,
            confidence=confidence,
            worker_tier=worker_tier,
            router_provider=provider_name,
            router_model=model,
            input_tokens=usage.prompt_total,
            output_tokens=usage.output,
            cost=cost,
            history_hint=history_hint,
        )
    except RunCancelled:
        raise
    except Exception:
        if cancel_token is not None:
            cancel_token.checkpoint()
        return _safe_fallback("routing model failed; handled as chat")


# The workflows that build in a throwaway git worktree rather than editing the
# user's tree. It is the first thing a user wants to know about a route: it
# says whether anything of theirs is at stake while the run goes.
_ISOLATED_WORKFLOWS = (
    WorkflowKind.SOLVE,
    WorkflowKind.PIPELINE,
    WorkflowKind.FANOUT,
    WorkflowKind.CASCADE,
)


def route_decision_line(
    decision: RouteDecision,
    *,
    lane: str = "",
    actual: "WorkflowKind | None" = None,
    stop_hint: str = "",
) -> str:
    """The route as a fact about the run, said the one way it is said.

    A decision that only ever appears above the finished result is a preamble;
    the user needed it at the start, when it explains what is about to happen
    to their tree and who is about to do it (Norman p.37). So it is posted live
    AND heads the result -- which is only one wording if both come from here.
    The screen had its own second implementation, and the two drifted.

    ``lane`` lets a caller that knows better name where the work runs (a
    cascade plans read-only before its worktrees exist); ``actual`` records a
    route the run diverged from; ``stop_hint`` is the key that cancels, and is
    offered only while there is still a run to cancel.
    """
    route = decision.workflow.value
    if actual is not None and actual != decision.workflow:
        route = f"{route} -> {actual.value}"
    parts = [f"route: {route}"]
    isolated = decision.workflow in _ISOLATED_WORKFLOWS
    # A cascade's plan picks each worker's model per task, so a single run-wide
    # tier word would name a strength nothing in the run actually uses.
    if isolated and decision.worker_tier and decision.workflow is not WorkflowKind.CASCADE:
        parts.append(f"{decision.worker_tier} worker")
    parts.append(lane or ("isolated worktree" if isolated else "this tree"))
    if decision.router_model:
        parts.append(f"routed by {decision.router_model}")
    reason = " ".join((decision.reason or "").split())
    if reason:
        parts.append(reason)
    if stop_hint:
        parts.append(stop_hint)
    return " · ".join(parts)


def announced_actual(decision: RouteDecision) -> "WorkflowKind | None":
    """Routes execute their named workflow through the shared service."""
    return None


def _route_header(decision: RouteDecision, actual: WorkflowKind | None = None) -> str:
    """The result's own route row -- the same row, not a second wording."""
    return route_decision_line(decision, actual=actual)


def _format_solve(decision: RouteDecision, result, *, goal: bool = False) -> str:
    label = "Goal" if goal else "Solve"
    lines = [
        "Isolated worktree" if goal else _route_header(decision),
        f"{label} {result.outcome.value.upper()} after {result.iterations} iteration(s) on {result.provider}",
    ]
    if goal and result.test_command:
        lines.append(f"Verification command: {result.test_command}")
        if result.attempts and not result.measurements:
            outcomes = ("passed" if attempt.passed else "failed" for attempt in result.attempts)
            lines.append("Attempts: " + " → ".join(outcomes))
    if goal:
        lines.extend(result.measurements)
    if result.models_used:
        lines.append("Models: " + " -> ".join(dict.fromkeys(result.models_used)))
    cost = float(getattr(result, "cost", 0.0) or 0.0)
    if cost:
        lines.append(f"OpenRouter cost: {cost:.6f} credits")
    if result.error:
        lines.append(f"Error: {result.error}")
    if result.diff_stat:
        lines.append(result.diff_stat.strip())
    elif result.changed_files:
        lines.append("Files: " + ", ".join(result.changed_files[:8]))
    # Only a verified solve leaves a patch /apply can land; an unverified one
    # leaves a worktree to read and nothing to commit.
    appliable = bool(getattr(result, "patch", "")) and result.outcome is RunOutcome.SUCCEEDED
    lines.extend(landing_lines(
        result.worktree_path,
        getattr(result, "apply_ref", "") or "",
        apply_command() if appliable else "",
    ))
    return "\n".join(lines)


def no_change_note(result) -> str:
    """The line a green run whose every unit was a no-op owes the user.

    Without it the result is "SUCCEEDED" over an empty diff, which reads as a
    silent failure rather than as the work already being done. The run's own
    ``all_noop`` flag is what earns the line: an empty diff alone cannot tell
    "nothing needed doing" apart from "step 2 undid step 1".

    Public because every caller of run_pipeline/run_fanout owes it -- /fanout
    and /pipeline build their own result text and would otherwise print an
    unexplained empty success.
    """
    if getattr(result, "outcome", None) is not RunOutcome.SUCCEEDED:
        return ""
    if not getattr(result, "all_noop", False):
        return ""
    return "No changes were needed: every step verified green as it stood."


def _format_pipeline(decision: RouteDecision, result, rerouted: bool = False) -> str:
    lines = [
        _route_header(decision, WorkflowKind.PIPELINE if rerouted else None),
        f"Pipeline {result.outcome.value.upper()}: "
        f"{sum(1 for step in result.steps if step.passed)}/{len(result.steps)} required steps verified",
    ]
    if result.error:
        lines.append(f"Error: {result.error}")
    cost = float(getattr(result, "cost", 0.0) or 0.0)
    if cost:
        lines.append(f"OpenRouter cost: {cost:.6f} credits")
    for step in result.steps:
        lines.append(
            f"  [{step.id}] {'OK' if step.passed else 'FAIL'} "
            f"({step.iterations} iter): {step.description}"
        )
        if step.error:
            lines.append(f"    {step.error}")
    if result.diff_stat:
        lines.append(result.diff_stat.strip())
    note = no_change_note(result)
    if note:
        lines.append(note)
    # A pipeline builds no re-appliable patch, so there is no land row to
    # offer: the worktree is the artifact.
    lines.extend(landing_lines(
        result.worktree_path, getattr(result, "apply_ref", "") or "",
    ))
    return "\n".join(lines)


def _format_fanout(
    decision: RouteDecision, result, actual: "WorkflowKind | None" = None
) -> str:
    lines = [
        _route_header(decision, actual),
        f"Fanout {result.outcome.value.upper()}: "
        f"{sum(1 for sub in result.subs if sub.integrated)}/{len(result.subs)} subtasks merged",
    ]
    if result.error:
        lines.append(f"Error: {result.error}")
    cost = float(getattr(result, "cost", 0.0) or 0.0)
    if cost:
        lines.append(f"OpenRouter cost: {cost:.6f} credits")
    for sub in result.subs:
        state = "MERGED" if sub.integrated else ("CONFLICT" if sub.passed else "FAIL")
        lines.append(f"  [{sub.id}] {state}: {sub.description}")
        if sub.error:
            lines.append(f"    {sub.error}")
    if result.diff_stat:
        lines.append(result.diff_stat.strip())
    note = no_change_note(result)
    if note:
        lines.append(note)
    # As with a pipeline, the merged worktree is the artifact and there is no
    # re-appliable patch to land from here.
    lines.extend(landing_lines(
        result.worktree_path, getattr(result, "apply_ref", "") or "",
    ))
    return "\n".join(lines)


def _route_token_attribution(
    decision: RouteDecision,
) -> "tuple[tuple[str, int, int], ...]":
    """The router call's own tokens, attributed to the provider that ran it.

    Emitted only when the route actually spent tokens, so the zero-cost local /
    heuristic / fallback routers add no phantom entry to the breakdown.
    """
    if decision.input_tokens or decision.output_tokens:
        return (
            (decision.router_provider, decision.input_tokens, decision.output_tokens),
        )
    return ()


def _route_cost_attribution(
    decision: RouteDecision,
) -> "tuple[tuple[str, float], ...]":
    """The router call's own cost, attributed to the provider that ran it."""
    if decision.cost:
        return ((decision.router_provider, decision.cost),)
    return ()


def _merge_token_breakdown(
    *groups: "tuple[tuple[str, int, int], ...]",
) -> "tuple[tuple[str, int, int], ...]":
    """Sum per-provider token tuples across groups, preserving first-seen order."""
    merged: dict[str, list[int]] = {}
    for group in groups:
        for label, ins, outs in group:
            bucket = merged.setdefault(label, [0, 0])
            bucket[0] += ins
            bucket[1] += outs
    return tuple((label, ins, outs) for label, (ins, outs) in merged.items())


def _merge_cost_breakdown(
    *groups: "tuple[tuple[str, float], ...]",
) -> "tuple[tuple[str, float], ...]":
    """Sum per-provider cost tuples across groups, preserving first-seen order."""
    merged: dict[str, float] = {}
    for group in groups:
        for label, cost in group:
            merged[label] = merged.get(label, 0.0) + cost
    return tuple(merged.items())


def _auto_breakdowns(
    decision: RouteDecision, *results
) -> "tuple[tuple[tuple[str, int, int], ...], tuple[tuple[str, float], ...]]":
    """Merged per-provider (tokens, cost) for the route call plus each result.

    ``getattr`` guards let test doubles omit the breakdown fields; real
    Solve/Pipeline/Fanout results always carry them.
    """
    token_groups = [_route_token_attribution(decision)]
    cost_groups = [_route_cost_attribution(decision)]
    for result in results:
        token_groups.append(tuple(getattr(result, "tokens_by_provider", ()) or ()))
        cost_groups.append(tuple(getattr(result, "cost_by_provider", ()) or ()))
    return (
        _merge_token_breakdown(*token_groups),
        _merge_cost_breakdown(*cost_groups),
    )


def execute_auto(
    app,
    prompt: str,
    active_provider: str,
    decision: RouteDecision,
    *,
    mode: str = "",
    context: str = "",
    on_progress: ProgressCallback = None,
    on_tool_event=None,
    cancel_token: Optional[CancellationToken] = None,
    run_context: Optional[RunContext] = None,
) -> AutoResult:
    """Run an automatic lane with one consistent orchestration hook envelope."""
    from ..hooks import HookContext, HookEvent

    # Worktree-backed workflows branch from and diff against HEAD, so a repo
    # with no commits fails deep inside git AFTER the planning turn has been
    # paid for (night-flare burned 156k tokens, then died on "ambiguous
    # argument 'HEAD'"). Check before any model call and answer with the fix.
    if decision.workflow in _ISOLATED_WORKFLOWS:
        from .worktree import unborn_head_reason

        reason = unborn_head_reason()
        if reason:
            text = (
                _route_header(decision)
                + f"\n{decision.workflow.value.capitalize()} BLOCKED: {reason}"
            )
            if run_context is not None:
                run_context.task_status(
                    decision.workflow.value, prompt, TaskStatus.BLOCKED,
                    error=reason,
                )
            return AutoResult(
                decision, RunOutcome.BLOCKED, text, active_provider,
                decision.input_tokens, decision.output_tokens, decision.cost,
            )

    runner = getattr(app, "hook_runner", None)
    if runner is None:
        return _execute_auto_impl(
            app,
            prompt,
            active_provider,
            decision,
            mode=mode,
            context=context,
            on_progress=on_progress,
            on_tool_event=on_tool_event,
            cancel_token=cancel_token,
            run_context=run_context,
        )

    start = runner.emit(
        HookEvent.WORKFLOW_START,
        HookContext(
            event=HookEvent.WORKFLOW_START.value,
            provider=active_provider,
            mode=mode,
            workflow=decision.workflow.value,
            prompt=prompt,
        ),
    )
    if start is not None:
        if start.block:
            return AutoResult(
                decision=decision,
                outcome=RunOutcome.BLOCKED,
                text=f"Workflow blocked by hook: {start.reason}",
                execution_provider=active_provider,
                input_tokens=decision.input_tokens,
                output_tokens=decision.output_tokens,
                cost=decision.cost,
            )
        if start.transformed_value is not None:
            if not isinstance(start.transformed_value, str):
                return AutoResult(
                    decision=decision,
                    outcome=RunOutcome.BLOCKED,
                    text="Workflow hook returned an invalid prompt (expected text)",
                    execution_provider=active_provider,
                    input_tokens=decision.input_tokens,
                    output_tokens=decision.output_tokens,
                    cost=decision.cost,
                )
            prompt = start.transformed_value

    try:
        result = _execute_auto_impl(
            app,
            prompt,
            active_provider,
            decision,
            mode=mode,
            context=context,
            on_progress=on_progress,
            on_tool_event=on_tool_event,
            cancel_token=cancel_token,
            run_context=run_context,
        )
    except Exception as exc:
        runner.emit(
            HookEvent.ON_ERROR,
            HookContext(
                event=HookEvent.ON_ERROR.value,
                provider=active_provider,
                mode=mode,
                workflow=decision.workflow.value,
                prompt=prompt,
                error=str(exc),
            ),
        )
        raise

    end = runner.emit(
        HookEvent.WORKFLOW_END,
        HookContext(
            event=HookEvent.WORKFLOW_END.value,
            provider=result.execution_provider,
            mode=mode,
            workflow=decision.workflow.value,
            prompt=prompt,
            response=result.text,
            metadata=(
                ("outcome", result.outcome.value),
                ("input_tokens", result.input_tokens),
                ("output_tokens", result.output_tokens),
                ("cost", result.cost),
            ),
        ),
    )
    if end is not None:
        if end.block:
            return replace(
                result,
                outcome=RunOutcome.BLOCKED,
                text=f"Workflow result blocked by hook: {end.reason}",
            )
        if end.transformed_value is not None:
            if isinstance(end.transformed_value, str):
                result = replace(result, text=end.transformed_value)
            else:
                result = replace(
                    result,
                    outcome=RunOutcome.BLOCKED,
                    text="Workflow end hook returned an invalid response (expected text)",
                )
    return result


def _chat_instead(
    app,
    prompt: str,
    decision: RouteDecision,
    blocked,
    *,
    mode: str,
    active_provider: str,
    on_progress: ProgressCallback,
    route_tokens: "tuple[int, int, float]",
) -> AutoResult:
    """Hand a request back to the ordinary chat turn, saying why in one line.

    The user is owed the reason before the answer: they watched a run start in a
    worktree, and silence about why it stopped reads as the tool losing their
    request. The reason is one line and free of jargon on purpose.
    """
    from ..prompts.default import get_mode_directive

    route_in, route_out, route_cost = route_tokens
    reason = blocked.error or f"{NOT_A_DECOMPOSITION}: the plan restated the request"
    if on_progress:
        on_progress("rerouting", reason)
    header = "\n".join(
        [
            _route_header(decision, WorkflowKind.CHAT),
            f"Not run as a fan-out -- {reason}. Answering in this tree instead.",
        ]
    )
    planning_in = getattr(blocked, "input_tokens", 0) or 0
    planning_out = getattr(blocked, "output_tokens", 0) or 0
    planning_cost = sum(c for _, c in (getattr(blocked, "cost_by_provider", ()) or ()))
    try:
        answer = app.ask(
            prompt,
            provider=active_provider,
            system=get_mode_directive(mode) if mode else None,
            render=False,
        )
    except Exception as exc:  # noqa: BLE001 - the fallback itself must not crash
        return AutoResult(
            decision,
            RunOutcome.FAILED,
            f"{header}\nChat FAILED on {active_provider}: {exc}",
            active_provider,
            route_in + planning_in,
            route_out + planning_out,
            route_cost + planning_cost,
        )
    usage = getattr(app.providers.get(active_provider), "last_usage", None) or Usage()
    body = (answer or "").strip()
    return AutoResult(
        decision,
        RunOutcome.SUCCEEDED if body else RunOutcome.FAILED,
        f"{header}\n\n{body}" if body else f"{header}\nChat produced no response.",
        active_provider,
        route_in + planning_in + usage.prompt_total,
        route_out + planning_out + usage.output,
        route_cost + planning_cost + (usage.cost or 0.0),
    )


def _execute_auto_impl(
    app,
    prompt: str,
    active_provider: str,
    decision: RouteDecision,
    *,
    mode: str = "",
    context: str = "",
    on_progress: ProgressCallback = None,
    on_tool_event=None,
    cancel_token: Optional[CancellationToken] = None,
    run_context: Optional[RunContext] = None,
) -> AutoResult:
    """Execute a non-chat route selected by :func:`select_workflow`.

    ``context`` is an optional bounded conversation digest (from
    :func:`cascade.conversation.build_lane_context`) fed into the chosen lane so
    a referential prompt -- "fix the errors codex found" -- can resolve its
    referent; the focused lane otherwise runs the bare prompt with no history.
    """
    token = cancel_token or (run_context.token if run_context is not None else None)

    def _checkpoint() -> None:
        if token is not None:
            token.checkpoint()

    _checkpoint()
    route_in = decision.input_tokens
    route_out = decision.output_tokens
    route_cost = decision.cost

    if decision.workflow == WorkflowKind.RECON:
        if run_context is not None:
            run_context.start(workflow=WorkflowKind.RECON.value)
            run_context.declare_task("recon", prompt)
            run_context.task_status("recon", prompt, TaskStatus.RUNNING)
        config = app.config.get_orchestration_config()
        provider_name = config["recon_provider"]
        provider = _lane_provider(
            app,
            provider_name,
            config["recon_model"],
            _lane_preferences(config, "recon"),
        )
        verify_mode = mode == "test"
        disposable_provider = provider is not None
        if provider is None:
            # A direct-API active provider can still be constrained to read-only
            # tools. A CLI proxy or an ACP agent normally cannot -- its native
            # tool set is not controlled by WorkspaceTools -- EXCEPT in test
            # mode, where it works in the throwaway worktree below (and the
            # _force_repo_write override hands a CLI proxy a writable sandbox)
            # to actually run the project's checks, so it may serve as recon there.
            candidate = app.providers.get(active_provider)
            candidate_is_native_agent = candidate is not None and (
                getattr(candidate, "_use_cli_proxy", False)
                or getattr(candidate, "_use_oauth_cli", False)
                or getattr(candidate, "_use_acp", False)
            )
            if candidate is not None and (verify_mode or not candidate_is_native_agent):
                provider = candidate
                provider_name = active_provider
                disposable_provider = False
        if provider is None:
            text = _route_header(decision) + "\nRecon BLOCKED: no safe read-only provider is available"
            if run_context is not None:
                run_context.task_status(
                    "recon", prompt, TaskStatus.BLOCKED,
                    error="no safe read-only provider is available",
                )
            return AutoResult(
                decision, RunOutcome.BLOCKED, text, provider_name,
                route_in, route_out, route_cost,
            )
        if on_progress:
            on_progress("recon", f"{provider_name} reading the repository")
        try:
            _checkpoint()
            cancellation_scope = getattr(provider, "cancellation_scope", None)
            scope = cancellation_scope(token) if callable(cancellation_scope) else nullcontext()
            client = getattr(provider, "client", None)
            close_callback = getattr(client, "close", None)
            callback_scope = (
                provider.cancellation_callback(close_callback)
                if disposable_provider and token is not None and callable(close_callback)
                else nullcontext()
            )
            # Test mode is about verification, which means actually RUNNING the
            # project's checks -- a read-only pass can only guess. So recon in
            # test mode gets run_command (permission-gated: transparent
            # test/build commands auto-approve, dangerous ones are denied) and a
            # prompt that permits running checks but not editing source. Because
            # that run_command (and, for a CLI proxy, its writable sandbox) must
            # never touch the user's real checkout, test-mode recon builds
            # against a throwaway worktree at HEAD -- the same isolation /solve
            # uses -- so run_command's isolation invariant holds. Read-only recon
            # inspects the repository in place.
            recon_root = os.getcwd()
            verify_manager = None
            worktree_scope = nullcontext()
            force_write_present = hasattr(provider, "_force_repo_write")
            force_write_prev = getattr(provider, "_force_repo_write", None)
            # The try/finally spans every verify-mode side effect (the writable
            # sandbox flag and the throwaway worktree) so both are always undone,
            # even if setup fails before the model call.
            try:
                if verify_mode:
                    verify_manager = WorktreeManager()
                    recon_root = verify_manager.prepare("_recon").path
                    # A CLI proxy (codex) drives its own sandbox in its cwd, not
                    # our WorkspaceTools, so aim it at the worktree and force its
                    # writable sandbox. Harmless on direct-API providers, which
                    # have neither.
                    working_directory = getattr(provider, "working_directory", None)
                    if callable(working_directory):
                        worktree_scope = working_directory(recon_root)
                    setattr(provider, "_force_repo_write", True)
                # A verify recon actually runs the project's suite, which the 120s
                # default can easily outlast; a read-only recon runs no commands.
                command_timeout = 600.0 if verify_mode else 120.0
                ws = WorkspaceTools(
                    recon_root, command_timeout=command_timeout, cancel_token=token,
                )
                recon_tools = ws.build_verify() if verify_mode else ws.build_read_only()
                recon_system = (
                    _RECON_VERIFY_SYSTEM if verify_mode else _RECON_READONLY_SYSTEM
                )
                recon_input = f"{context}\n\n{prompt}" if context else prompt
                with scope, callback_scope, worktree_scope:
                    response, _log = provider.ask_with_tools(
                        [{"role": "user", "content": recon_input}],
                        recon_tools,
                        system=recon_system,
                        max_rounds=config["recon_max_rounds"],
                        on_tool_event=on_tool_event,
                    )
            finally:
                if verify_mode:
                    # Restore the shared provider: never leave a writable-sandbox
                    # flag on the user's interactive provider after recon.
                    if force_write_present:
                        setattr(provider, "_force_repo_write", force_write_prev)
                    else:
                        try:
                            delattr(provider, "_force_repo_write")
                        except AttributeError:
                            pass
                    if verify_manager is not None:
                        verify_manager.cleanup()
            _checkpoint()
            usage = provider.last_usage or Usage()
            execution_cost = usage.cost or 0.0
            if run_context is not None:
                # Non-zero only when the provider reported a cost of its own.
                run_context.add_cost(execution_cost, REPORTED)
            outcome = RunOutcome.SUCCEEDED if response.strip() else RunOutcome.FAILED
            body = response.strip() or "Recon produced no response."
            text = _route_header(decision) + f"\nRecon {outcome.value.upper()} on {provider_name}\n\n{body}"
            if run_context is not None:
                run_context.task_status(
                    "recon",
                    prompt,
                    TaskStatus.SUCCEEDED if outcome == RunOutcome.SUCCEEDED else TaskStatus.FAILED,
                    model=provider.config.model,
                    error="" if outcome == RunOutcome.SUCCEEDED else "recon produced no response",
                )
            return AutoResult(
                decision,
                outcome,
                text,
                provider_name,
                route_in + usage.prompt_total,
                route_out + usage.output,
                route_cost + execution_cost,
                models_used=(str(provider.config.model),),
            )
        except Exception as exc:
            if token is not None:
                token.checkpoint()
            text = _route_header(decision) + f"\nRecon FAILED on {provider_name}: {exc}"
            if run_context is not None:
                run_context.task_status(
                    "recon", prompt, TaskStatus.FAILED, error=str(exc),
                )
            return AutoResult(
                decision, RunOutcome.FAILED, text, provider_name,
                route_in, route_out, route_cost,
            )

    if decision.workflow == WorkflowKind.SOLVE:
        solve_provider = active_provider
        escalation_target = None if mode == "goal" else app.config.get_escalation_target(active_provider)
        bulk_model_override = None
        provider_preferences_override = None
        escalate = True
        benchmark = None
        if mode == "goal":
            try:
                benchmark = project_benchmark()
            except (ValueError, OSError) as exc:
                return AutoResult(decision, RunOutcome.BLOCKED, str(exc), active_provider)
            bulk_model_override = app.providers[active_provider].config.model
            escalate = False
        elif decision.worker_tier == "fast":
            config = app.config.get_orchestration_config()
            configured_fast_provider = config["fast_provider"]
            if configured_fast_provider in app.providers:
                solve_provider = configured_fast_provider
                bulk_model_override = config["fast_model"]
                provider_preferences_override = config["fast_provider_preferences"]
                if solve_provider != active_provider and active_provider in app.providers:
                    escalation_target = (
                        active_provider,
                        app.config.get_model_for(active_provider, fast=False),
                    )
                else:
                    escalation_target = app.config.get_escalation_target(solve_provider)
            else:
                bulk_model_override = app.config.get_model_for(active_provider, fast=True)
        elif decision.worker_tier == "frontier":
            target = escalation_target
            if isinstance(target, (tuple, list)) and target:
                target_name = str(target[0])
                target_model = target[1] if len(target) > 1 else None
            elif isinstance(target, str):
                target_name, target_model = target, None
            else:
                target_name, target_model = "", None
            if target_name in app.providers:
                solve_provider = target_name
                bulk_model_override = target_model or app.config.get_model_for(
                    target_name, fast=False
                )
                escalation_target = None
            escalate = False
        result = run_solve(
            app,
            prompt,
            provider_name=solve_provider,
            max_iterations=app.config.goal_attempt_limit() if mode == "goal" else 3,
            benchmark=benchmark,
            escalate=escalate,
            escalate_to=escalation_target,
            bulk_model_override=bulk_model_override,
            provider_preferences_override=provider_preferences_override,
            on_progress=on_progress,
            on_tool_event=on_tool_event,
            cancel_token=token,
            run_context=run_context,
            context=context,
        )
        result_cost = float(getattr(result, "cost", 0.0) or 0.0)
        tokens_bd, cost_bd = _auto_breakdowns(decision, result)
        return AutoResult(
            decision,
            result.outcome,
            _format_solve(decision, result, goal=mode == "goal"),
            result.provider,
            route_in + result.input_tokens,
            route_out + result.output_tokens,
            route_cost + result_cost,
            tokens_bd,
            cost_bd,
            worktree_path=result.worktree_path,
            changed_files=tuple(getattr(result, "changed_files", ()) or ()),
            patch=getattr(result, "patch", "") or "",
            diff_stat=getattr(result, "diff_stat", ""),
            iterations=getattr(result, "iterations", 0),
            verification_kind=getattr(result, "verification_kind", ""),
            models_used=tuple(getattr(result, "models_used", ()) or ()),
        )

    if decision.workflow == WorkflowKind.PIPELINE:
        result = run_pipeline(
            app,
            prompt,
            provider_name=active_provider,
            on_progress=on_progress,
            cancel_token=token,
            run_context=run_context,
            context=context,
        )
        result_cost = float(getattr(result, "cost", 0.0) or 0.0)
        tokens_bd, cost_bd = _auto_breakdowns(decision, result)
        return AutoResult(
            decision,
            result.outcome,
            _format_pipeline(decision, result),
            result.provider,
            route_in + result.input_tokens,
            route_out + result.output_tokens,
            route_cost + result_cost,
            tokens_bd,
            cost_bd,
            worktree_path=result.worktree_path,
            changed_files=tuple(getattr(result, "changed_files", ()) or ()),
            diff_stat=getattr(result, "diff_stat", ""),
            iterations=sum(getattr(step, "iterations", 0) for step in result.steps),
            verification_kind=getattr(result, "verification_kind", ""),
            models_used=tuple(
                model
                for step in result.steps
                for model in (getattr(step, "models_used", ()) or ())
            ),
        )

    if decision.workflow is WorkflowKind.CASCADE:
        from .service import run_objective, land_result
        from .events import transcript_lines
        from .roles import ORCHESTRATOR

        def event_sink(event):
            _checkpoint()
            if on_progress:
                on_progress("cascade", getattr(event, "action", "") or
                            getattr(event, "phase", "") or type(event).__name__)

        result, reply, planning, roles = run_objective(
            app, prompt, context=context, on_event=event_sink,
            on_tool_event=on_tool_event, cancel_token=token, run_context=run_context,
        )
        provider_name = roles[ORCHESTRATOR].provider
        if result is None:
            return AutoResult(decision, RunOutcome.SUCCEEDED, reply, provider_name,
                              route_in + planning.input_tokens,
                              route_out + planning.output_tokens, route_cost + planning.cost)
        text = "\n".join([_route_header(decision), *transcript_lines(list(result.events))])
        if result.error and result.error not in text:
            text += f"\n{result.error}"
        if result.outcome in (RunOutcome.SUCCEEDED, RunOutcome.PARTIAL):
            landed, note = land_result(result, os.getcwd())
            if landed:
                text = "\n".join(line for line in text.splitlines()
                                 if not line.strip().startswith("land: "))
            if note:
                text += "\n" + note
        spend = result.spend
        return AutoResult(
            decision, result.outcome, text, provider_name,
            route_in + planning.input_tokens + (spend.input_tokens if spend else 0),
            route_out + planning.output_tokens + (spend.output_tokens if spend else 0),
            route_cost + planning.cost + (spend.cost if spend else 0),
            worktree_path=result.worktree_path, changed_files=result.changed_files,
            diff_stat=result.diff_stat, iterations=result.rounds,
            models_used=tuple(m for task in result.outcomes for m in task.models_used),
        )

    if decision.workflow is WorkflowKind.FANOUT:
        result = run_fanout(
            app,
            prompt,
            provider_name=active_provider,
            on_progress=on_progress,
            cancel_token=token,
            run_context=run_context,
            context=context,
            require_decomposition=True,
        )
        # A plan that decomposed nothing is not a smaller fan-out, so a pipeline
        # would repeat the same mistake in one worktree instead of four. The one
        # lane that can make progress on a request nobody has turned into work
        # yet is the ordinary in-tree chat turn.
        if result.outcome == RunOutcome.BLOCKED and result.error.startswith(
            NOT_A_DECOMPOSITION
        ):
            return _chat_instead(
                app,
                prompt,
                decision,
                result,
                mode=mode,
                active_provider=active_provider,
                on_progress=on_progress,
                route_tokens=(route_in, route_out, route_cost),
            )
        # Unsafe/ambiguous parallel plans fail closed in fanout. Sequential work is
        # the safe automatic fallback and preserves progress toward the objective.
        if result.outcome == RunOutcome.BLOCKED and result.error.startswith("invalid parallel plan"):
            if on_progress:
                on_progress("rerouting", "parallel plan was unsafe; using a sequential pipeline")
            pipeline = run_pipeline(
                app,
                prompt,
                provider_name=active_provider,
                on_progress=on_progress,
                cancel_token=token,
                run_context=run_context,
                context=context,
            )
            pipeline_cost = float(getattr(pipeline, "cost", 0.0) or 0.0)
            # The blocked fanout still made a real director planning call; fold
            # its own tokens/cost in so the reroute does not erase that spend.
            # Its cost is taken from the per-provider breakdown (the authoritative
            # record of what each model billed) rather than the flat ``cost``
            # field, keeping the AutoResult's flat cost equal to its breakdown.
            blocked_in = getattr(result, "input_tokens", 0) or 0
            blocked_out = getattr(result, "output_tokens", 0) or 0
            blocked_cost = sum(
                c for _, c in (getattr(result, "cost_by_provider", ()) or ())
            )
            tokens_bd, cost_bd = _auto_breakdowns(decision, result, pipeline)
            return AutoResult(
                decision,
                pipeline.outcome,
                _format_pipeline(decision, pipeline, rerouted=True),
                pipeline.provider,
                route_in + blocked_in + pipeline.input_tokens,
                route_out + blocked_out + pipeline.output_tokens,
                route_cost + blocked_cost + pipeline_cost,
                tokens_bd,
                cost_bd,
                worktree_path=pipeline.worktree_path,
                changed_files=tuple(getattr(pipeline, "changed_files", ()) or ()),
                diff_stat=getattr(pipeline, "diff_stat", ""),
                iterations=sum(
                    getattr(step, "iterations", 0) for step in pipeline.steps
                ),
                verification_kind=getattr(pipeline, "verification_kind", ""),
                models_used=tuple(
                    model
                    for step in pipeline.steps
                    for model in (getattr(step, "models_used", ()) or ())
                ),
            )
        result_cost = float(getattr(result, "cost", 0.0) or 0.0)
        tokens_bd, cost_bd = _auto_breakdowns(decision, result)
        return AutoResult(
            decision,
            result.outcome,
            _format_fanout(decision, result),
            result.provider,
            route_in + result.input_tokens,
            route_out + result.output_tokens,
            route_cost + result_cost,
            tokens_bd,
            cost_bd,
            worktree_path=result.worktree_path,
            changed_files=tuple(getattr(result, "changed_files", ()) or ()),
            diff_stat=getattr(result, "diff_stat", ""),
            iterations=sum(getattr(sub, "iterations", 0) for sub in result.subs),
            verification_kind=getattr(result, "verification_kind", ""),
            models_used=tuple(
                model
                for sub in result.subs
                for model in (getattr(sub, "models_used", ()) or ())
            ),
        )

    raise ValueError("execute_auto cannot execute the chat route")
