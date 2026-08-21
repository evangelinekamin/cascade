"""Vercel AI Gateway lane: one key in front of many labs.

A metered OpenAI-compatible gateway (``https://ai-gateway.vercel.sh/v1``) that
fronts Anthropic, OpenAI, Google, Amazon Bedrock, Vertex and the open-weight
resellers. It bills at list rate with no token markup, which is why it earns a
lane of its own next to OpenRouter rather than replacing it: OpenRouter keeps
the broader cheap open-weight catalogue and the per-endpoint metadata that
``openrouter_meta`` ranks hosts with, while this lane is the cleaner path to
first-party frontier models -- and to Bedrock without an AWS account, since the
gateway reaches it on its own credentials.

Routing is the gateway's job here, not ours. ``openrouter_meta``'s per-endpoint
ranking has no equivalent (Vercel exposes no endpoints API) and deliberately
does NOT apply; instead the gateway ranks live providers itself when asked:

- ``sort``  -- "cost", "ttft" (lowest latency) or "tps" (highest throughput)
- ``only``  -- restrict routing to these provider slugs (e.g. ``["bedrock"]``)
- ``order`` -- try these provider slugs in this order

Those travel as the request's top-level ``provider`` field, the same key
OpenRouter's preferences use, so the shared tool loop needs no special case.
OpenRouter-only keys (``allow_fallbacks``, ``require_parameters``) are not valid
here and are dropped rather than sent, so a preferences block copied from the
OpenRouter lane degrades to the gateway's own default routing instead of
failing the request.

Model ids are the gateway's own ``creator/model`` slugs (``anthropic/claude-opus-5``,
``zai/glm-5``), which differ from OpenRouter's (``z-ai/glm-5.2``). They are not
translated -- configure this lane with Vercel's slugs. There is no default model
for that reason: a wrong-catalogue guess would fail confusingly at request time.
"""

from typing import Optional

from .openai_compatible import OpenAICompatibleProvider
from .registry import register_provider

# The gateway's OpenAI-compatible endpoint.
_DEFAULT_BASE_URL = "https://ai-gateway.vercel.sh/v1"

# Routing keys the gateway understands on the top-level `provider` field.
# Anything else (notably OpenRouter's allow_fallbacks/require_parameters) is
# dropped: the gateway rejects a request whose routing options conflict, and a
# silently ignored key is worse than an honest default.
_ROUTING_KEYS = ("sort", "only", "order")

# Valid values for `sort`. An unrecognized one is dropped rather than sent, so a
# typo falls back to the gateway's uptime/latency default instead of erroring.
_SORT_VALUES = frozenset({"cost", "ttft", "tps"})


@register_provider("vercel")
class VercelProvider(OpenAICompatibleProvider):
    """Vercel AI Gateway: metered, keyed, gateway-side provider routing."""

    _DEFAULT_BASE_URL = _DEFAULT_BASE_URL
    # No default: this catalogue's slugs differ from every other lane's, so a
    # guess would resolve to nothing. validate() requires an explicit model.
    _DEFAULT_MODEL = ""

    def validate(self) -> bool:
        """A metered gateway needs both a key and an explicit model slug."""
        return bool(self.config.api_key and self.model)

    def _routing_preferences(self) -> Optional[dict]:
        """The gateway routing hint, filtered to keys it actually accepts.

        Returns None when nothing survives, which omits the field and leaves the
        gateway on its default health-and-latency routing.
        """
        configured = self.config.provider_preferences or {}
        prefs = {
            key: configured[key]
            for key in _ROUTING_KEYS
            if configured.get(key) not in (None, "", [], {})
        }
        if prefs.get("sort") not in _SORT_VALUES:
            prefs.pop("sort", None)
        return prefs or None

    def _extra_payload(self) -> Optional[dict]:
        """Gateway extensions carried as top-level request keys.

        ``models`` is the gateway's own model-level failover: it retries the
        listed models in order when the primary fails, server-side, so a dead
        model never costs a round trip back to us.
        """
        fallback = self.config.fallback_model
        if not fallback:
            return None
        models = list(fallback) if isinstance(fallback, (list, tuple)) else [fallback]
        return {"models": [m for m in models if m]} or None

    @property
    def last_cost(self) -> Optional[float]:
        """Gateway-reported cost for the last call, or None to price by table.

        The gateway reports cost as ``gateway.cost`` in the AI SDK's provider
        metadata; whether it also rides the raw chat-completions ``usage`` is
        unconfirmed, so this reads usage and returns None when absent. A None
        lets the caller fall back to the rate table rather than record a zero.
        """
        usage = self._last_usage
        return usage.cost if usage is not None else None
