"""Keyless OpenAI-compatible provider for self-hosted / remote endpoints.

One generic provider for any OpenAI-compatible ``/v1`` endpoint that needs no
API key. It is registered under two names:

- ``local`` -- a model running on this machine (e.g. Qwen via llama-swap on
  ``127.0.0.1:8080``). Fast, no network hop.
- ``glm``   -- a stronger model on a remote box (e.g. GLM over an overlay
  network). The escalation tier.

Endpoint and model come from config; the class defaults target the local case.
Because it reuses the shared OpenAI tool loop, either name works as a Cascade
verified-build agent (``/solve``, ``/pipeline``) out of the box. Escalating
``local -> glm`` across the two endpoints is a routing concern handled a layer
up, not a per-request toggle here.
"""

import json
import time
from typing import Optional, Iterator, TYPE_CHECKING

from ._interruptible_http import interruptible_stream
import httpx

from ._image_parts import content_for_openai
from .base import BaseProvider, ProviderConfig, Message, ToolEventCallback
from .registry import register_provider
from ._openai_tools import openai_ask_with_tools
from .usage import Usage
from ..context.budget import window_for
from ..swarm.lifecycle import RunCancelled

if TYPE_CHECKING:
    from ..tools.schema import ToolDef


# How long to wait for a TCP connection before giving up on an endpoint that
# has a fallback. A reachable self-hosted box answers in milliseconds; anything
# slower is down, and waiting only delays the fallback.
_UNREACHABLE_CONNECT_SECONDS = 3.0

# After a failover, stop retrying the primary for this long. A tool loop runs
# up to 50 rounds; without this, a box that is simply offline is re-dialed
# every single round, burning the connect timeout each time (50 rounds x 3s =
# 2.5 minutes of pure dead air) before the fallback does the real work.
_CIRCUIT_OPEN_SECONDS = 120.0


@register_provider("local")
@register_provider("glm")
@register_provider("kimi")
@register_provider("deepseek")
class OpenAICompatibleProvider(BaseProvider):
    """Keyless OpenAI-compatible provider (self-hosted local / remote endpoints)."""

    _DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
    _DEFAULT_MODEL = "qwen36"

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.base_url = config.base_url or self._DEFAULT_BASE_URL
        # Wired by CascadeCore once every provider instance exists.
        self.latency_fallback: "BaseProvider | None" = None
        self.latency_fallback_name = ""
        # Monotonic deadline until which the primary is skipped outright.
        self._circuit_open_until = 0.0
        deadline = config.first_token_deadline
        if deadline:
            # A provider with a fallback must FAIL FAST rather than wait out a
            # cold model swap: reads get the full deadline, but CONNECT gets a
            # tight bound of its own. An endpoint that is simply unroutable
            # (a LAN address with no mesh route) blackholes packets rather than
            # refusing them, so a generous connect timeout would tax every
            # request with the full wait before the fallback ever runs.
            self.client = httpx.Client(
                timeout=httpx.Timeout(
                    float(deadline),
                    connect=min(_UNREACHABLE_CONNECT_SECONDS, float(deadline)),
                )
            )
        else:
            # Self-hosted models may cold-load on first request -- allow headroom.
            self.client = httpx.Client(timeout=120.0)

    @property
    def model(self) -> str:
        """Live model id.

        Read from config on every access (not cached) so a model swap that
        mutates ``config.model`` in place takes effect immediately.
        """
        return self.config.model or self._DEFAULT_MODEL

    def model_choices(self) -> list[tuple[str, str]]:
        from ._model_catalog import fetch_model_rows, model_pairs

        rows = fetch_model_rows(
            self.client, f"{self.base_url.rstrip('/')}/models", self._headers(),
        ).get("data")
        return model_pairs(rows)

    def _headers(self) -> dict:
        """Build request headers, sending auth only when a key is configured."""
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def validate(self) -> bool:
        """Keyless endpoint: a model is all we require (base_url is defaulted)."""
        return bool(self.model)

    def _routing_preferences(self) -> Optional[dict]:
        """Upstream routing hint sent as the request's ``provider`` field.

        None (the default) omits it: a plain self-hosted endpoint has one
        upstream and nothing to route between. A gateway lane overrides this.
        """
        return None

    def _extra_payload(self) -> Optional[dict]:
        """Extra top-level request keys for gateway extensions, or None.

        The default endpoint speaks plain OpenAI, so there is nothing to add.
        """
        return None

    @staticmethod
    def _build_api_messages(
        messages: list[Message],
        system: Optional[str] = None,
    ) -> list[dict]:
        api_messages = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(
            {"role": m["role"], "content": content_for_openai(m)}
            for m in messages
        )
        return api_messages

    def ask(self, messages: list[Message], system: Optional[str] = None) -> str:
        """Get a complete response from the endpoint."""
        return "".join(self.stream(messages, system))

    def stream(self, messages: list[Message], system: Optional[str] = None) -> Iterator[str]:
        """Stream tokens, reruns on the fallback provider if nothing arrives.

        Fallback fires ONLY before the first chunk: a mid-stream failure after
        partial output must surface as an error, never silently restart and
        duplicate text.
        """
        fallback = self.latency_fallback
        self._last_served_by = None
        if fallback is None:
            yield from self._stream_primary(messages, system)
            return
        if self._circuit_open():
            # Known-down: go straight to the fallback instead of re-dialing.
            self._last_served_by = (
                self.latency_fallback_name,
                str(getattr(fallback, "model", "") or ""),
            )
            yield from fallback.stream(messages, system)
            self._last_usage = fallback.last_usage
            self._last_round_usage = fallback.last_round_usage
            return
        started = False
        try:
            for chunk in self._stream_primary(messages, system):
                started = True
                yield chunk
        except RuntimeError as exc:
            # RunCancelled subclasses RuntimeError: the user stopping the run
            # must stop it, never restart it on another provider.
            if started or isinstance(exc, RunCancelled):
                raise
            self._note_fallback(fallback, exc)
            yield from fallback.stream(messages, system)
            # The caller reads usage off THIS provider; mirror the fallback's.
            self._last_usage = fallback.last_usage
            self._last_round_usage = fallback.last_round_usage

    def _note_fallback(self, fallback, exc: Exception) -> None:
        """Record who is really serving this request, and say so on screen."""
        model = getattr(fallback, "model", "") or getattr(
            getattr(fallback, "config", None), "model", "",
        )
        self._last_served_by = (self.latency_fallback_name, str(model))
        self._circuit_open_until = time.monotonic() + _CIRCUIT_OPEN_SECONDS
        self._last_activity = (
            f"{self.model} unreachable ({str(exc)[:60]}); "
            f"falling back to {self.latency_fallback_name}"
        )

    def _circuit_open(self) -> bool:
        """True while the primary is being skipped after a recent failure."""
        return time.monotonic() < self._circuit_open_until

    def _stream_primary(
        self, messages: list[Message], system: Optional[str] = None
    ) -> Iterator[str]:
        self._last_usage = None
        self._last_round_usage = None
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": self._build_api_messages(messages, system),
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.config.temperature,
        }
        if self.config.max_tokens:
            payload["max_tokens"] = self.config.max_tokens
        # A gateway lane routes its plain streaming turns the same way it routes
        # tool rounds; a direct endpoint contributes nothing here.
        routing = self._routing_preferences()
        if routing:
            payload["provider"] = routing
        extra = self._extra_payload()
        if extra:
            payload.update(extra)

        try:
            with interruptible_stream(self.client, self.raise_if_cancelled,
                "POST", url, json=payload, headers=self._headers()
            ) as response, self.cancellation_callback(
                getattr(response, "close", lambda: None)
            ):
                response.raise_for_status()
                for line in response.iter_lines():
                    self.raise_if_cancelled()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = data.get("usage")
                    if usage:
                        self._last_usage = Usage.from_openai(usage)
                        self._last_round_usage = self._last_usage
                    choices = data.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(str(exc)) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(str(exc)) from exc

    def ask_with_tools(
        self,
        messages: list[Message],
        tools: dict[str, "ToolDef"],
        system: Optional[str] = None,
        max_rounds: int = 5,
        on_tool_event: ToolEventCallback = None,
        on_pending_message=None,
    ) -> tuple[str, list[dict]]:
        """OpenAI-compatible tool calling via the shared loop.

        With a latency fallback wired, a failure before ANY progress (no usage
        recorded, no tool executed) reruns the whole call on the fallback
        provider -- covering an offline endpoint, a cold model swap that
        outlasts the deadline, and an endpoint that rejects tool calls
        outright. Once a tool has run, failures surface as errors: replaying
        executed tools on another provider is never safe.
        """
        self._last_usage = None
        self._last_round_usage = None
        self._last_rounds = None
        self._last_served_by = None
        fallback = self.latency_fallback
        if fallback is not None and self._circuit_open():
            self._last_served_by = (
                self.latency_fallback_name,
                str(getattr(fallback, "model", "") or ""),
            )
            result = fallback.ask_with_tools(
                messages, tools, system=system, max_rounds=max_rounds,
                on_tool_event=on_tool_event,
                on_pending_message=on_pending_message,
            )
            self._last_usage = fallback.last_usage
            self._last_round_usage = fallback.last_round_usage
            self._last_rounds = fallback.last_rounds
            return result
        progressed = {"any": False}

        def _tracking_tool_event(event) -> None:
            progressed["any"] = True
            if on_tool_event is not None:
                on_tool_event(event)

        try:
            return openai_ask_with_tools(
                client=self.client,
                url=f"{self.base_url}/chat/completions",
                headers=self._headers(),
                model=self.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                messages=messages,
                tools=tools,
                system=system,
                max_rounds=max_rounds,
                on_tool_event=(
                    _tracking_tool_event if fallback is not None else on_tool_event
                ),
                on_pending_message=on_pending_message,
                on_usage=lambda usage: setattr(self, "_last_usage", usage),
                on_round_usage=lambda usage: setattr(self, "_last_round_usage", usage),
                on_rounds=lambda n: setattr(self, "_last_rounds", n),
                on_conversation=self.record_wire_turn,
                cache_probe=self._cache_probe,
                hook_runner=self.hook_runner,
                permissions=self.permission_engine,
                context_window=window_for(
                    "", self.model, self.config.context_window,
                ),
                provider_preferences=self._routing_preferences(),
                extra_payload=self._extra_payload(),
                check_cancelled=self.raise_if_cancelled,
                stream=self.config.stream_tool_loop,
            )
        except RuntimeError as exc:
            if (
                fallback is None
                or progressed["any"]
                or self._last_usage is not None
                or isinstance(exc, RunCancelled)
            ):
                raise
            self._note_fallback(fallback, exc)
            result = fallback.ask_with_tools(
                messages,
                tools,
                system=system,
                max_rounds=max_rounds,
                on_tool_event=on_tool_event,
                on_pending_message=on_pending_message,
            )
            self._last_usage = fallback.last_usage
            self._last_round_usage = fallback.last_round_usage
            self._last_rounds = fallback.last_rounds
            return result

    def compare(self, prompt: str, system: Optional[str] = None) -> dict:
        """Generate comparison data."""
        response = self.ask_single(prompt, system)
        return {
            "provider": self.name,
            "model": self.model,
            "response": response,
            "length": len(response),
        }

    def __del__(self):
        """Cleanup HTTP client."""
        try:
            self.client.close()
        except Exception:
            pass
