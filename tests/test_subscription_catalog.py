"""Subscription catalogs use the same routes and model IDs as inference."""

import json
import subprocess

import httpx
import pytest

from cascade.providers.base import ProviderConfig
from cascade.providers.claude import ClaudeProvider
from cascade.providers.openai_provider import OpenAIProvider


def test_codex_reads_account_catalog_without_a_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "absent"))
    credentials = tmp_path / "native.json"
    credentials.write_text(
        json.dumps({"tokens": {"access_token": "new-token", "account_id": "account"}})
    )
    provider = OpenAIProvider(
        ProviderConfig(
            api_key="old-token",
            model="old-model",
            auth_mode="codex",
            auth_file=str(credentials),
        )
    )

    def handle(request):
        assert request.method == "GET"
        assert request.url.host == "chatgpt.com"
        assert request.url.path == "/backend-api/codex/models"
        assert request.url.params["client_version"]
        assert request.headers["authorization"] == "Bearer new-token"
        assert request.headers["chatgpt-account-id"] == "account"
        assert not request.content
        return httpx.Response(
            200,
            json={
                "models": [
                    {"slug": "actual-id", "display_name": "New model", "visibility": "list"},
                    {"slug": "internal", "visibility": "hide"},
                ]
            },
        )

    provider.client.close()
    with httpx.Client(transport=httpx.MockTransport(handle)) as provider.client:
        assert provider.model_choices() == [("actual-id", "New model")]


def test_codex_does_not_follow_redirects_or_use_another_accounts_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({"tokens": {"access_token": "cli-token"}}))
    (tmp_path / "models_cache.json").write_text(
        json.dumps(
            {"models": [{"slug": "cli-only", "visibility": "list"}]},
        )
    )
    provider = OpenAIProvider(
        ProviderConfig(api_key="native-token", model="old-model", auth_mode="codex")
    )

    def handle(request):
        assert request.url.host == "chatgpt.com"
        return httpx.Response(302, headers={"location": "https://other.invalid/models"})

    provider.client.close()
    with (
        httpx.Client(
            transport=httpx.MockTransport(handle), follow_redirects=True
        ) as provider.client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        provider.model_choices()


def test_codex_catalog_retries_once_with_refreshed_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "absent"))
    credentials = tmp_path / "native.json"
    credentials.write_text(
        json.dumps({"tokens": {"access_token": "first", "refresh_token": "refresh"}})
    )
    provider = OpenAIProvider(
        ProviderConfig(
            api_key="first",
            model="old-model",
            auth_mode="codex",
            auth_file=str(credentials),
        )
    )
    requests = []

    def handle(request):
        requests.append(request)
        if request.method == "POST":
            assert request.url == "https://auth.openai.com/oauth/token"
            assert "refresh_token=refresh" in request.content.decode()
            return httpx.Response(200, json={"access_token": "second"})
        if request.headers["authorization"] == "Bearer first":
            return httpx.Response(401)
        assert request.headers["authorization"] == "Bearer second"
        return httpx.Response(200, json={"models": [{"slug": "present", "visibility": "list"}]})

    provider.client.close()
    with httpx.Client(transport=httpx.MockTransport(handle)) as provider.client:
        assert provider.model_choices() == [("present", "present")]
    assert [request.method for request in requests] == ["GET", "POST", "GET"]


def test_claude_initialization_model_value_is_passed_to_the_chat_proxy(monkeypatch):
    monkeypatch.setattr("cascade.providers.claude.shutil.which", lambda _: "/fake/claude")
    provider = ClaudeProvider(ProviderConfig(api_key="sk-ant-oat01-test", model="old"))

    def run(cmd, **kwargs):
        assert cmd[0] == "/fake/claude"
        assert "--no-session-persistence" in cmd
        request = json.loads(kwargs["input"])
        assert request["type"] == "control_request"
        assert request["request"] == {"subtype": "initialize"}
        response = {
            "type": "control_response",
            "response": {
                "request_id": request["request_id"],
                "subtype": "success",
                "response": {
                    "models": [
                        {
                            "value": "selectable[1m]",
                            "resolvedModel": "other-id",
                            "displayName": "Selectable",
                        },
                    ]
                },
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(response))

    def stream(config, *args):
        assert config.cmd_args[config.cmd_args.index("--model") + 1] == "selectable[1m]"
        yield "OK"

    monkeypatch.setattr("cascade.providers.claude.subprocess.run", run)
    monkeypatch.setattr("cascade.providers.claude.stream_cli_proxy", stream)
    with provider.client:
        choices = provider.model_choices()
        assert choices == [("selectable[1m]", "Selectable (other-id)")]
        provider.config.model = choices[0][0]
        assert provider.ask([{"role": "user", "content": "Hello"}]) == "OK"
