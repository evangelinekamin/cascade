"""Credential refresh and persistence are safe across native provider clones."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

import httpx
import pytest

from cascade.codex_auth import CodexCredentials, read_auth, save_auth, token_fields


def jwt(exp, marker="old"):
    payload = {"exp": exp, "marker": marker, "https://api.openai.com/auth": {"chatgpt_account_id": "account-test"}}
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return "eyJ." + encoded + ".signature"


def test_refresh_is_serialized_and_preserves_other_auth_fields(tmp_path):
    path = tmp_path / "auth.json"
    old, fresh = jwt(1), jwt(time.time()+3600, "fresh")
    save_auth(path, {"tokens": {"access_token": old, "refresh_token": "refresh-old",
                               "id_token": "preserve-id"}, "other_setting": True})
    calls = []
    def handler(request):
        calls.append(request)
        assert b"refresh-old" in request.content
        return httpx.Response(200, json={"access_token": fresh, "refresh_token": "rotated"})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    def refresh(_):
        return CodexCredentials(old, path).get(client)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(refresh, range(4)))
    assert results == [(fresh, "account-test")] * 4
    assert len(calls) == 1
    saved = read_auth(path)
    assert saved["other_setting"] is True
    assert saved["tokens"]["id_token"] == "preserve-id"
    assert saved["tokens"]["refresh_token"] == "rotated"
    assert isinstance(saved["last_refresh"], str)
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_refresh_failure_does_not_destroy_existing_login(tmp_path):
    path = tmp_path / "auth.json"
    original = {"tokens": {"access_token": jwt(1), "refresh_token": "keep-me"}}
    save_auth(path, original)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"secret": "not-for-error"})))
    with pytest.raises(RuntimeError, match="refresh failed") as exc:
        CodexCredentials(auth_file=path).get(client)
    assert "keep-me" not in str(exc.value) and "not-for-error" not in str(exc.value)
    assert read_auth(path) == original


def test_rereads_login_updated_by_another_process(tmp_path):
    path = tmp_path / "auth.json"
    old, fresh = jwt(time.time()+3600), jwt(time.time()+3600, "new")
    save_auth(path, {"tokens": {"access_token": old}})
    credentials = CodexCredentials(old, path)
    save_auth(path, {"tokens": {"access_token": fresh}})
    client = httpx.Client(transport=httpx.MockTransport(lambda r: pytest.fail("No refresh needed")))
    assert credentials.get(client, rejected_token=old)[0] == fresh


def test_expired_literal_without_refresh_has_actionable_error():
    with pytest.raises(RuntimeError, match="cascade-cli login openai"):
        CodexCredentials(jwt(1)).get(httpx.Client())


def test_browser_pkce_callback_and_private_persistence(tmp_path, monkeypatch):
    """Exercise a real loopback callback, mocked authorization-code exchange."""
    from urllib.parse import parse_qs, urlparse
    import threading
    import urllib.request
    from cascade import codex_auth
    path = tmp_path / "login.json"
    seen = {}
    threads = []
    def open_browser(url):
        query = parse_qs(urlparse(url).query)
        seen.update(query)
        def callback():
            target = query["redirect_uri"][0] + "?code=test-code&state=" + query["state"][0]
            with urllib.request.urlopen(target, timeout=5) as response:
                assert response.status == 200
        thread = threading.Thread(target=callback)
        thread.start()
        threads.append(thread)
    monkeypatch.setattr(codex_auth.webbrowser, "open", open_browser)
    real_client = httpx.Client
    def exchange(request):
        body = parse_qs(request.content.decode())
        verifier = body["code_verifier"][0]
        import hashlib
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        assert seen["code_challenge"] == [challenge]
        assert body["code"] == ["test-code"]
        return httpx.Response(200, json={"access_token": "test-access", "refresh_token": "test-refresh"})
    monkeypatch.setattr(codex_auth.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(exchange)))
    tokens = codex_auth.browser_login(on_url=lambda url: None, timeout=5, path=path)
    for thread in threads:
        thread.join(timeout=5)
    assert tokens["refresh_token"] == "test-refresh"
    assert token_fields(read_auth(path))["access_token"] == "test-access"
    assert seen["code_challenge_method"] == ["S256"]
    assert os.stat(path).st_mode & 0o777 == 0o600
