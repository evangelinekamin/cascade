"""Consult other model families for an independent second opinion.

The planning orchestrator is one model's judgment. On a hard design call, a
second and third opinion from DIFFERENT families -- trained on different data,
wrong in different ways -- catches what any one model alone misses. This is the
thing a person does by hand: paste the question into two or three other chats
and read across the answers. The tool lets the orchestrator do it mid-planning,
without leaving the conversation.

Deliberately a panel of distinct labs rather than three wrappers over the same
weights: the value is disagreement between genuinely different models, so the
default panel walks configured providers in family-diversity order and skips the
caller's own.
"""

from __future__ import annotations

import concurrent.futures
from typing import Optional

from ..tools.schema import ToolDef, callable_to_tool_def

CONSULT_SYSTEM = (
    "You are being consulted by another AI system as an independent second "
    "opinion on a technical decision. You see only the question, not the "
    "conversation it came from. Answer it directly, concretely and briefly: "
    "state what you would do and why, name the strongest argument against it, "
    "and flag anything the asker is likely missing. No preamble, no flattery."
)

# Configured providers in family-diversity order: a default panel drawn from the
# top of this list reaches distinct labs (OpenAI, Moonshot, Zhipu, DeepSeek,
# Google, Anthropic) before it doubles up. The caller's own provider is dropped,
# so the orchestrator never merely consults itself.
_PANEL_PRIORITY = (
    "openai", "kimi", "glm", "deepseek", "gemini", "claude", "local", "openrouter",
)
_DEFAULT_PANEL_SIZE = 3
_CONSULT_TIMEOUT = 90.0


def _resolve_panel(
    providers: dict,
    requested: Optional[list[str]],
    exclude: str,
) -> list[str]:
    """Which providers to consult: an explicit list, or a diverse default.

    Always drops the caller and de-duplicates while preserving order, so a
    request that names the caller (or repeats one) still yields a clean panel.
    """
    if requested:
        candidates = [name for name in requested if name in providers]
    else:
        candidates = [
            name for name in _PANEL_PRIORITY
            if name in providers and name != exclude
        ][:_DEFAULT_PANEL_SIZE]
    seen: set[str] = set()
    panel: list[str] = []
    for name in candidates:
        if name and name != exclude and name not in seen:
            seen.add(name)
            panel.append(name)
    return panel


def consult_models(
    providers: dict,
    question: str,
    models: Optional[list[str]] = None,
    *,
    exclude: str = "",
    timeout: float = _CONSULT_TIMEOUT,
) -> str:
    """Fan *question* out to a panel of models and return their answers.

    Concurrent, since a panel is only worth having if it does not cost the sum
    of its members' latencies. A model that errors or does not answer within
    *timeout* is reported as such rather than failing the whole consult: a
    partial panel is still a second opinion.
    """
    panel = _resolve_panel(providers, models, exclude)
    if not panel:
        return "No other model families are configured to consult."

    def _ask(name: str) -> tuple[str, str, str]:
        prov = providers[name]
        model = getattr(getattr(prov, "config", None), "model", "") or name
        try:
            answer = prov.ask_single(question, system=CONSULT_SYSTEM)
            return name, model, (answer or "").strip() or "(no answer)"
        except Exception as exc:  # noqa: BLE001 - one panelist, not the consult
            return name, model, f"(unavailable: {exc})"

    results: dict[str, tuple[str, str]] = {}
    # Not a `with` block: the context manager shuts the pool down with wait=True,
    # which would block on a slow panelist for the full length of its call --
    # defeating the timeout. Shut down without waiting so a straggler's thread is
    # abandoned (it finishes and is discarded) rather than awaited.
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(panel))
    try:
        futures = {pool.submit(_ask, name): name for name in panel}
        try:
            for future in concurrent.futures.as_completed(futures, timeout=timeout):
                name, model, answer = future.result()
                results[name] = (model, answer)
        except concurrent.futures.TimeoutError:
            # Whatever has not resolved by here is reported as timed out below.
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    blocks: list[str] = []
    for name in panel:
        if name in results:
            model, answer = results[name]
            blocks.append(f"### {name} ({model})\n{answer}")
        else:
            blocks.append(f"### {name}\n(no response within {timeout:.0f}s)")
    return "\n\n".join(blocks)


def build_consult_tool(providers: dict, caller_provider: str = "") -> ToolDef:
    """A ``consult`` tool bound to *providers*, excluding *caller_provider*."""

    def consult(question: str, models: Optional[list[str]] = None) -> str:
        """Ask other model families for an independent second opinion.

        Fans the question out to several different models -- different labs, not
        the one you are -- and returns each answer verbatim. Reach for it on a
        hard design call where a diverse opinion catches what you might miss:
        an architecture choice, a tradeoff you are unsure of, a plan you want
        pressure-tested. Not for facts you can read out of the repository.

        The consulted models see ONLY your question, never this conversation, so
        make it self-contained: state the decision, the options, and the context
        they need to answer well.

        Args:
            question: A complete, standalone question with its own context.
            models: Optional provider names to consult; omit for a diverse
                default panel of other families.
        """
        return consult_models(
            providers, question, models, exclude=caller_provider,
        )

    return callable_to_tool_def("consult", consult, read_only=True)
