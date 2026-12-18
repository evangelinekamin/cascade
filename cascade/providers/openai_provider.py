"""OpenAI API and native subscription-backed Codex Responses provider."""
import json
import re
from typing import Optional, Iterator, TYPE_CHECKING
from ._interruptible_http import interruptible_stream
import httpx
from .base import BaseProvider, ProviderConfig, Message, ToolEventCallback
from ._image_parts import content_for_openai
from ._model_catalog import fetch_model_rows, model_pairs
from .usage import Usage
from ..context.budget import window_for
from ._openai_tools import openai_ask_with_tools
from ._responses import CODEX_BASE_URL, ResponsesTurn
from .registry import register_provider
from ..codex_auth import CodexCredentials, cli_auth_path, read_auth, token_fields

if TYPE_CHECKING:
    from ..tools.schema import ToolDef


@register_provider("openai")
class OpenAIProvider(BaseProvider):
    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://api.openai.com/v1"
        self.client = httpx.Client(timeout=httpx.Timeout(90, connect=20))
        self._use_codex_oauth = config.auth_mode == "codex" or self._looks_like_jwt(config.api_key)
        self._use_cli_proxy = False
        self._credentials = CodexCredentials(config.api_key, config.auth_file) if self._use_codex_oauth else None
        if self._credentials is not None and self._credentials.path is not None:
            # Preserve the credential source across model/worker clones even
            # after refresh rotates the token captured in this config.
            config.auth_file = str(self._credentials.path)
        self.last_portable_context = ""
        if self._use_codex_oauth and config.base_url and config.base_url.rstrip("/") != "https://api.openai.com/v1":
            raise ValueError("Codex OAuth uses its dedicated backend; custom API base URLs require API-key authentication")

    @property
    def _uses_responses(self):
        return self._use_codex_oauth or self.config.model.startswith("gpt-6")

    @staticmethod
    def _looks_like_jwt(token):
        return bool(token and token.startswith("eyJ") and token.count(".") >= 2)

    def _headers(self):
        return {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}

    def _codex_headers(self, *, rejected_token=None):
        token, account = self._credentials.get(self.client, rejected_token=rejected_token)
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "cascade/native-codex",
        }
        if account:
            headers["ChatGPT-Account-Id"] = account
        return headers

    @staticmethod
    def _codex_model_pairs(rows):
        if not isinstance(rows, list):
            raise TypeError("Expected a Codex model list")
        visible = [row for row in rows if isinstance(row, dict) and row.get("visibility") == "list"]
        return model_pairs(visible, id_key="slug", label_key="display_name")

    def _fetch_codex_model_catalog(self, version):
        url = f"{CODEX_BASE_URL}/models"
        params = {"client_version": version}
        headers = self._codex_headers()
        try:
            return fetch_model_rows(self.client, url, headers, params=params)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 401:
                raise
            rejected = headers["Authorization"].removeprefix("Bearer ")
            return fetch_model_rows(
                self.client, url, self._codex_headers(rejected_token=rejected), params=params,
            )

    def _codex_model_choices(self):
        cli_path = cli_auth_path()
        cache = read_auth(cli_path.with_name("models_cache.json"))
        version = cache.get("client_version")
        if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
            # A native Cascade login can discover models without a Codex install.
            version = "0.171.0"
        try:
            catalog = self._fetch_codex_model_catalog(version)
            return self._codex_model_pairs(catalog.get("models"))
        except (httpx.HTTPError, TypeError, ValueError, RuntimeError):
            # An offline catalog is only usable for the CLI's signing identity.
            active_file = self._credentials.path
            active = token_fields(read_auth(active_file)) if active_file else {}
            cli = token_fields(read_auth(cli_path))
            token = active.get("access_token") or self._credentials.token
            if token and token == cli.get("access_token") and isinstance(cache.get("models"), list):
                rows = self._codex_model_pairs(cache["models"])
                if rows:
                    return [(model, f"{label} (cached)") for model, label in rows]
            raise

    def model_choices(self) -> list[tuple[str, str]]:
        if self._use_codex_oauth:
            return self._codex_model_choices()
        catalog = fetch_model_rows(self.client, f"{self.base_url.rstrip('/')}/models", self._headers())
        return model_pairs(catalog.get("data"))

    def ask(self, messages, system=None):
        return "".join(self.stream(messages, system))

    def stream(self, messages: list[Message], system: Optional[str] = None) -> Iterator[str]:
        self._last_usage = None
        self._last_round_usage = None
        self.reset_activity_state()
        if self._uses_responses:
            turn = ResponsesTurn(self)
            for event in turn.events(messages, {}, system, max_rounds=1):
                if event.kind == "text_delta":
                    yield event.text
            return
        try:
            url = f"{self.base_url}/chat/completions"

            api_messages = []
            if system:
                api_messages.append({"role": "system", "content": system})
            api_messages.extend(
                {"role": m["role"], "content": content_for_openai(m)}
                for m in messages
            )

            payload = {
                "model": self.config.model,
                "messages": api_messages,
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": self.config.temperature,
            }
            if self.config.max_tokens:
                payload["max_tokens"] = self.config.max_tokens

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
                    except json.JSONDecodeError:
                        continue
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
        """OpenAI-native tool calling."""
        if self._uses_responses:
            turn = ResponsesTurn(self)
            for event in turn.events(messages, tools, system, max_rounds, on_pending_message):
                if on_tool_event:
                    on_tool_event(event)
            return turn.reply, turn.log
        self._last_usage = None
        self._last_round_usage = None
        self._last_rounds = None

        return openai_ask_with_tools(
            client=self.client,
            url=f"{self.base_url}/chat/completions",
            headers=self._headers(),
            model=self.config.model,
            temperature=self.config.temperature,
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
            # The openai window is already the input share of the model's
            # window, so it is the budget itself, not a window to take 0.7 of.
            context_budget=window_for(
                "openai", self.config.model, self.config.context_window,
            ),
            check_cancelled=self.raise_if_cancelled,
            stream=self.config.stream_tool_loop,
        )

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
