"""OpenRouter provider for multi-model access (Qwen, Llama, etc)."""

import hashlib
import json
import re
import time
from dataclasses import replace
from typing import Optional, Iterator, TYPE_CHECKING
from ._interruptible_http import interruptible_stream
import httpx
from ._anthropic_cache import apply_cache_breakpoints
from ._image_parts import content_for_openai
from .base import BaseProvider, ProviderConfig, Message, ToolEventCallback
from .registry import register_provider
from ._openai_tools import openai_ask_with_tools, _http_error_text
from .usage import Usage
from ..context.budget import window_for

if TYPE_CHECKING:
    from ..tools.schema import ToolDef

# The live endpoint-metadata fetch is disabled wholesale by the test suite (which
# has no network and asserts on unmutated config); production leaves it on.
_META_ENABLED = True

# Matches google/gemini-3, gemini-3.7-flash, gemini-3-pro-preview and friends,
# but never gemini-2.5-*: only the 3.x family carries Google's "leave it at the
# default" guidance and the encrypted thought signature that goes with it.
_GEMINI_3_RE = re.compile(r"gemini-3(\.\d+)?\b")


def _is_gemini_3(model: str) -> bool:
    """Whether *model* names a Gemini 3.x model, however the host prefixes it."""
    return bool(model) and _GEMINI_3_RE.search(model) is not None


@register_provider("openrouter")
class OpenRouterProvider(BaseProvider):
    """Provider for OpenRouter API - OpenAI-compatible endpoint."""

    _APP_URL = "https://github.com/Evangeline-Development-Company/cascade"
    _APP_TITLE = "Cascade"
    _RETRYABLE_FALLBACK_STATUS_CODES = frozenset((429, 502, 503))
    _DEFAULT_FALLBACK_MODEL = "minimax/minimax-m2.5"

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://openrouter.ai/api/v1"
        # Connect fast, read patiently. A flat 60s killed orchestrator turns
        # mid-generation: a frontier model reasoning over a 50k-token planning
        # context routinely takes longer than that to produce its first byte of
        # a non-streamed response. Each kill then retried from scratch, paying a
        # full prefill per attempt, and surfaced as provider_unavailable several
        # minutes later -- a timeout presenting as a network fault.
        #
        # A ceiling is not a wait: a fast call still returns fast, so raising it
        # only changes the behaviour of calls that would otherwise have died.
        self.client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=15.0),
        )
        self._last_generation_id: Optional[str] = None
        # Which model the derived metadata below was computed for; None until
        # the first request. Re-derived whenever config.model changes.
        self._meta_model: Optional[str] = None
        # Failed metadata fetches retry, but not before this monotonic time:
        # an outage costs one attempt a minute, not one per request.
        self._meta_retry_at: float = 0.0
        # Cleared when the model's endpoints reject `temperature` (a reasoning
        # model): sending it with require_parameters filters out every endpoint.
        self._send_temperature = True
        # A price cliff pinned by config, kept apart from the one derived from
        # endpoint metadata: the derived value is per-MODEL, so /model must be
        # able to clear it (a flat-priced model inheriting luna's 272k cliff
        # would compact for a cost that no longer exists), while an operator's
        # pin outlives every switch.
        self._configured_cliff = config.price_cliff_tokens
        # Same separation for the context window: the derived value is
        # per-MODEL, so every /model switch must re-derive from this configured
        # baseline (None means "discover"), never from the previous model's
        # derivation -- a small model's window kept for a large one compacts
        # 4-8x early, and a large one kept for a small model draws hard
        # context-length 400s.
        self._configured_window = config.context_window
        # A pristine copy of the operator-configured settings, captured before
        # _apply_meta folds any per-model derived facts into self.config. Lane
        # clones (swarm.auto._lane_provider) build from this so a clone running
        # a different model never inherits this model's derived window or
        # cliff -- least of all as an operator pin.
        self.configured_baseline = replace(config)

    def _apply_meta(self) -> None:
        """Once per model, fold live OpenRouter endpoint metadata into the config.

        Best-effort and lazy (first request): sets the real context window (the
        conservative min across routable endpoints) when none is configured, and
        prefers unquantized, fast, cheap endpoints when no order is pinned. Any
        failure leaves the configured defaults untouched.
        """
        # Keyed on the MODEL, not a bare "have we run" latch. /model switches
        # config.model on a live provider, and a one-shot latch left every
        # derived fact computed for whichever model happened to come first --
        # so switching from a model that accepts `temperature` to a reasoning
        # model that rejects it kept sending it, and with require_parameters
        # that filters out every endpoint: a 404 "No endpoints found that can
        # handle the requested parameters".
        if self._meta_model == self.config.model or not _META_ENABLED:
            return
        if time.monotonic() < self._meta_retry_at:
            return
        self._meta_model = self.config.model
        # Reset ALL derived state to the configured baseline before
        # re-deriving: a stale False here would silently keep suppressing
        # temperature for a model that wants it, and a stale window or cliff
        # belongs to the PREVIOUS model. Restoring first also makes the
        # failure path below honest -- an early return leaves the configured
        # defaults, exactly as the docstring promises, not whatever the last
        # model's metadata happened to derive.
        self._send_temperature = True
        self.config.context_window = self._configured_window
        self.config.price_cliff_tokens = self._configured_cliff
        try:
            from .openrouter_meta import model_meta

            meta = model_meta(self.config.model, base_url=self.base_url)
        except Exception:
            meta = None
        if meta is None:
            # Leave the latch open so a later request retries -- model_meta
            # deliberately does not cache failures either. Latched-on-failure
            # meant one transient blip froze this model's derivations (and
            # kept sending temperature to a reasoning model, which with
            # require_parameters filters out every endpoint) until restart.
            self._meta_model = None
            self._meta_retry_at = time.monotonic() + 60.0
            return
        self._send_temperature = meta.supports_temperature
        if self._configured_window is None and meta.effective_context:
            self.config.context_window = meta.effective_context
        # Live metadata fills in what config left unset, and an operator who
        # turned the behavior off gets nothing to honor. Only this lane
        # publishes tiered pricing; every other provider leaves the field None
        # and behaves exactly as before.
        if self.config.respect_price_cliff:
            self.config.price_cliff_tokens = (
                self._configured_cliff
                if self._configured_cliff is not None
                else meta.price_cliff_tokens
            )
        # The order is NOT baked in here: it is resolved per request by
        # _prefs_for, against the model actually being called.
        prefs = dict(self.config.provider_preferences or {})
        prefs.setdefault("require_parameters", True)
        prefs.setdefault("allow_fallbacks", True)
        self.config.provider_preferences = prefs

    def _prefs_for(self, model: str) -> Optional[dict]:
        """Routing preferences for one request, ranked for *this* model.

        The order is computed from OpenRouter's own endpoint metadata --
        cache-read price dominant, then quantization and throughput -- and
        cached per model. Per MODEL is the point: the openrouter lane runs
        several, and a single order computed once for one of them is inert
        for the rest, which leaves routing free to hop hosts. Hopping is what
        makes the prompt cache worthless, since cache lives per host.

        A configured ``order`` is the operator's pin and leads, limited to the
        hosts that actually serve this model: one lane runs several models,
        and a pin naming a host that serves none of them must not disturb
        their ranking. The computed ranking fills in behind it.
        """
        prefs = dict(self.config.provider_preferences or {})
        prefs.setdefault("require_parameters", True)
        prefs.setdefault("allow_fallbacks", True)
        from .openrouter_meta import model_meta

        meta = (
            model_meta(model or self.config.model, base_url=self.base_url)
            if _META_ENABLED else None
        )
        if meta is not None and meta.recommended_order:
            serving = {endpoint.provider_name for endpoint in meta.endpoints}
            pinned = [
                host for host in prefs.get("order") or ()
                if isinstance(host, str) and host in serving
            ]
            prefs["order"] = list(dict.fromkeys([*pinned, *meta.recommended_order]))[:6]
        else:
            # No metadata: a stale order computed for a DIFFERENT model is
            # worse than none, because hosts that do not serve this one make
            # it inert and routing falls back across every endpoint. Sort by
            # price so the fallback cannot be the dearest host that happens
            # to serve it.
            prefs.pop("order", None)
            prefs.setdefault("sort", "price")
        return prefs or None

    @property
    def last_generation_id(self) -> Optional[str]:
        """OpenRouter generation id for correlation and provider debugging."""
        return self._last_generation_id

    @property
    def last_cost(self) -> Optional[float]:
        """Reported request cost when OpenRouter includes it in usage."""
        return self._last_usage.cost if self._last_usage else None

    def model_choices(self) -> list[tuple[str, str]]:
        from ._model_catalog import fetch_model_rows, model_pairs

        rows = fetch_model_rows(
            self.client, f"{self.base_url.rstrip('/')}/models", self._headers(),
        ).get("data")
        if isinstance(rows, list):
            rows = sorted(rows, key=lambda row: row.get("created", 0)
                          if isinstance(row, dict) and isinstance(row.get("created"), (int, float))
                          else 0, reverse=True)
        return model_pairs(rows)

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self._APP_URL,
            "X-OpenRouter-Title": self._APP_TITLE,
        }

    def get_fallback_model(self) -> Optional[str]:
        """Return the configured OpenRouter fallback model."""
        fallback = self.config.fallback_model or self._DEFAULT_FALLBACK_MODEL
        if not fallback or fallback == self.config.model:
            return None
        return fallback

    def _temperature_to_send(self) -> Optional[float]:
        """The request temperature, or None to omit it.

        Omitted when the model's endpoints reject it (a reasoning model --
        sending it would filter out every one), and for the Gemini 3.x family,
        which Google asks be left at its own default of 1.0. Our configured 0.7
        is not a considered choice for that family, and a low temperature has
        empirically made a reasoning model loop on identical tool calls.
        Omitting is always safe under ``require_parameters``: it constrains
        routing only when a parameter IS sent.
        """
        if not self._send_temperature or _is_gemini_3(self.config.model):
            return None
        return self.config.temperature

    @staticmethod
    def _session_key(system: Optional[str], messages: list[Message]) -> Optional[str]:
        """A stable per-conversation id so OpenRouter pins the whole conversation
        to one upstream host and keeps its prompt cache warm (sticky sessions).

        Derived from the conversation's stable prefix -- the system prompt and the
        first message, which do not change across the turns of one conversation --
        so every follow-up request carries the same id and lands on the same
        cache. Hashed, so no prompt content is exposed and it always fits the
        256-char cap. Returns None when there is nothing to key on.
        """
        first = messages[0]["content"] if messages else ""
        if not (system or first):
            return None
        basis = f"{system or ''}\x00{first}".encode("utf-8", "ignore")
        return "cascade-" + hashlib.sha256(basis).hexdigest()[:32]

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

    def _stream_with_model(
        self,
        model: str,
        messages: list[Message],
        system: Optional[str] = None,
    ) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": self._build_api_messages(messages, system),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        _temperature = self._temperature_to_send()
        if _temperature is not None:
            payload["temperature"] = _temperature
        if self.config.max_tokens:
            payload["max_tokens"] = self.config.max_tokens
        prefs = self._prefs_for(payload.get("model", ""))
        if prefs:
            payload["provider"] = prefs
        session_id = self._session_key(system, messages)
        if session_id:
            payload["session_id"] = session_id
        # Anthropic caches only the prefix ending at an explicit marker; without
        # one a claude-* model on this lane pays full input price every turn.
        payload = apply_cache_breakpoints(payload)

        with interruptible_stream(self.client, self.raise_if_cancelled,
            "POST", url, json=payload, headers=self._headers()
        ) as response, self.cancellation_callback(
            getattr(response, "close", lambda: None)
        ):
            # On an error status the body carries OpenRouter's real reason; load
            # it before raising so it is not lost with the unread stream.
            if getattr(response, "status_code", 200) >= 400:
                try:
                    response.read()
                except Exception:
                    pass
            response.raise_for_status()
            self._last_generation_id = getattr(response, "headers", {}).get(
                "X-Generation-Id"
            )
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

                error = data.get("error")
                if error:
                    metadata = error.get("metadata", {}) if isinstance(error, dict) else {}
                    error_type = metadata.get("error_type") if isinstance(metadata, dict) else None
                    message = (
                        error.get("message", "OpenRouter stream failed")
                        if isinstance(error, dict)
                        else str(error)
                    )
                    suffix = f" ({error_type})" if error_type else ""
                    # A mid-stream failure cannot be retried safely: partial output
                    # may already have been shown. Raise so it is never recorded as
                    # a successful, merely-short completion.
                    raise RuntimeError(f"OpenRouter stream error{suffix}: {message}")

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

    @classmethod
    def _should_try_fallback(cls, exc: httpx.HTTPStatusError) -> bool:
        return exc.response.status_code in cls._RETRYABLE_FALLBACK_STATUS_CODES

    def ask(self, messages: list[Message], system: Optional[str] = None) -> str:
        """Get a complete response from OpenRouter."""
        return "".join(self.stream(messages, system))

    def stream(self, messages: list[Message], system: Optional[str] = None) -> Iterator[str]:
        """Stream tokens from OpenRouter."""
        self._apply_meta()
        self._last_usage = None
        self._last_round_usage = None
        self._last_generation_id = None
        try:
            yield from self._stream_with_model(self.config.model, messages, system)
        except httpx.HTTPStatusError as exc:
            fallback_model = self.get_fallback_model()
            if self._should_try_fallback(exc) and fallback_model:
                try:
                    yield from self._stream_with_model(fallback_model, messages, system)
                    return
                except httpx.HTTPStatusError as fallback_exc:
                    raise RuntimeError(_http_error_text(fallback_exc)) from fallback_exc
                except httpx.RequestError as fallback_exc:
                    raise RuntimeError(str(fallback_exc)) from fallback_exc
            raise RuntimeError(_http_error_text(exc)) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(str(exc)) from exc

    def ask_structured(
        self,
        prompt: str,
        schema: dict,
        *,
        system: Optional[str] = None,
        schema_name: str = "cascade_response",
    ) -> dict:
        """Return a strict JSON-schema response using OpenRouter's native field.

        This is intentionally non-streaming: it is used for small control-plane
        decisions where a single validated object is more useful than incremental
        text. Provider preferences (including ``require_parameters``) are preserved.
        """
        self._apply_meta()
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": self._build_api_messages(
                [{"role": "user", "content": prompt}], system
            ),
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        _temperature = self._temperature_to_send()
        if _temperature is not None:
            payload["temperature"] = _temperature
        if self.config.max_tokens:
            payload["max_tokens"] = self.config.max_tokens
        prefs = self._prefs_for(payload.get("model", ""))
        if prefs:
            payload["provider"] = prefs

        self._last_usage = None
        self._last_round_usage = None
        self._last_generation_id = None
        try:
            response = self.client.post(url, json=payload, headers=self._headers())
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(_http_error_text(exc)) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(str(exc)) from exc

        self._last_generation_id = getattr(response, "headers", {}).get(
            "X-Generation-Id"
        )
        data = response.json()
        if data.get("error"):
            raise RuntimeError(f"OpenRouter structured response failed: {data['error']}")
        usage = data.get("usage") or {}
        if usage:
            self._last_usage = Usage.from_openai(usage)
            self._last_round_usage = self._last_usage

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenRouter structured response contained no choices")
        choice = choices[0]
        if choice.get("finish_reason") == "error" or choice.get("error"):
            raise RuntimeError(f"OpenRouter structured response failed: {choice.get('error')}")
        content = (choice.get("message") or {}).get("content")
        if isinstance(content, dict):
            return content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenRouter structured response contained no JSON content")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("OpenRouter returned invalid structured JSON") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("OpenRouter structured response was not an object")
        return parsed

    def ask_with_tools(
        self,
        messages: list[Message],
        tools: dict[str, "ToolDef"],
        system: Optional[str] = None,
        max_rounds: int = 5,
        on_tool_event: ToolEventCallback = None,
        on_pending_message=None,
    ) -> tuple[str, list[dict]]:
        """OpenAI-compatible tool calling via OpenRouter."""
        self._apply_meta()
        self._last_usage = None
        self._last_round_usage = None
        self._last_rounds = None
        session_id = self._session_key(system, messages)
        try:
            return openai_ask_with_tools(
                client=self.client,
                url=f"{self.base_url}/chat/completions",
                headers=self._headers(),
                model=self.config.model,
                temperature=self._temperature_to_send(),
                max_tokens=self.config.max_tokens,
                messages=messages,
                tools=tools,
                system=system,
                max_rounds=max_rounds,
                on_tool_event=on_tool_event,
                on_pending_message=on_pending_message,
                on_usage=lambda usage: setattr(self, "_last_usage", usage),
                on_round_usage=lambda usage: setattr(self, "_last_round_usage", usage),
                on_rounds=lambda n: setattr(self, "_last_rounds", n),
                on_conversation=self.record_wire_turn,
                cache_probe=self._cache_probe,
                hook_runner=self.hook_runner,
                permissions=self.permission_engine,
                context_window=window_for(
                    "openrouter", self.config.model, self.config.context_window,
                ),
                provider_preferences=self._prefs_for(self.config.model),
                session_id=session_id,
                extra_payload=({"reasoning": self.config.reasoning} if self.config.reasoning is not None else None),
                check_cancelled=self.raise_if_cancelled,
                stream=self.config.stream_tool_loop,
            )
        except RuntimeError as exc:
            fallback_model = self.get_fallback_model()
            cause = exc.__cause__
            if (
                fallback_model
                and isinstance(cause, httpx.HTTPStatusError)
                and self._should_try_fallback(cause)
            ):
                # The previous requests may already have changed the workspace.
                # Cross-model recovery gets readable evidence, never another
                # model's encrypted reasoning or an empty restart.
                resume_messages = list(messages)
                wire = self.last_wire_turn
                if wire:
                    evidence = [{key: message[key] for key in
                                 ("role", "content", "tool_calls", "tool_call_id") if key in message}
                                for message in wire.get("messages", [])]
                    resume_messages.extend([
                        {"role": "assistant", "content": "Previous attempt's tool evidence:\n"
                         + json.dumps(evidence, ensure_ascii=False)[-32000:]},
                        {"role": "user", "content": "Continue from the existing workspace and evidence. Inspect before repeating completed actions."},
                    ])
                return openai_ask_with_tools(
                    client=self.client,
                    url=f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    model=fallback_model,
                    temperature=self._temperature_to_send(),
                    max_tokens=self.config.max_tokens,
                    messages=resume_messages,
                    tools=tools,
                    system=system,
                    max_rounds=max_rounds,
                    on_tool_event=on_tool_event,
                    on_pending_message=on_pending_message,
                    on_usage=lambda usage: setattr(self, "_last_usage", usage),
                    on_round_usage=lambda usage: setattr(self, "_last_round_usage", usage),
                    on_rounds=lambda n: setattr(self, "_last_rounds", n),
                    on_conversation=lambda messages: self.record_wire_turn(messages, model=fallback_model),
                    hook_runner=self.hook_runner,
                    permissions=self.permission_engine,
                    context_window=window_for(
                        "openrouter", fallback_model, self.config.context_window,
                    ),
                    provider_preferences=self._prefs_for(fallback_model),
                    session_id=session_id,
                    extra_payload=({"reasoning": self.config.reasoning} if self.config.reasoning is not None else None),
                check_cancelled=self.raise_if_cancelled,
                    stream=self.config.stream_tool_loop,
                )
            raise

    def compare(self, prompt: str, system: Optional[str] = None) -> dict:
        """Generate comparison data."""
        response = self.ask_single(prompt, system)
        return {
            "provider": self.name,
            "model": self.config.model,
            "response": response,
            "length": len(response),
        }

    def __del__(self):
        """Cleanup HTTP client."""
        try:
            self.client.close()
        except Exception:
            pass
