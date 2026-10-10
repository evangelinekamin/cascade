"""Native Codex OAuth credentials and browser PKCE login.

Tokens stay on disk; provider clones reread them on each request. Refresh is
serialized across Cascade processes and writes atomically with mode 0600.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import parse_qs, urlencode, urlparse
import webbrowser

import httpx

from .auth import _decode_jwt_payload
from .auth_store import write_private_json

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
TOKEN_URL = "https://auth.openai.com/oauth/token"
REDIRECT_URI = "http://localhost:1455/auth/callback"
_LOCK = threading.RLock()


def native_auth_path():
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "cascade/tokens/codex.json"


def cli_auth_path():
    return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"


def read_auth(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_auth(path, data):
    write_private_json(path, data)


def token_fields(data):
    return data.get("tokens", data)


def detected_tokens():
    for path in (native_auth_path(), cli_auth_path()):
        tokens = token_fields(read_auth(path))
        if tokens.get("access_token"):
            return tokens
    return {}


@contextmanager
def credential_lock(path):
    import fcntl
    with _LOCK:
        lock_path = Path(str(path) + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


class CodexCredentials:
    def __init__(self, token="", auth_file=None):
        self.token = token
        self.path = Path(auth_file).expanduser() if auth_file else None
        if self.path is None:
            for path in (native_auth_path(), cli_auth_path()):
                candidate = token_fields(read_auth(path)).get("access_token")
                if candidate and (not token or candidate == token):
                    self.path = path
                    break

    def get(self, client, *, rejected_token=None):
        data = read_auth(self.path) if self.path else {}
        tokens = token_fields(data)
        token = tokens.get("access_token") or self.token
        claims = _decode_jwt_payload(token)
        expired = isinstance(claims.get("exp"), (int, float)) and claims["exp"] <= time.time() + 60
        rejected = rejected_token is not None and token == rejected_token
        if expired or rejected:
            if self.path is None:
                raise RuntimeError("Codex login expired; run cascade-cli login openai")
            with credential_lock(self.path):
                data = read_auth(self.path)
                tokens = token_fields(data)
                current = tokens.get("access_token") or token
                # Another worker may already have refreshed while we waited.
                claims = _decode_jwt_payload(current)
                still_expired = isinstance(claims.get("exp"), (int, float)) and claims["exp"] <= time.time() + 60
                if current == token or still_expired:
                    refresh = tokens.get("refresh_token")
                    if not refresh:
                        raise RuntimeError("Codex login has no refresh token; run cascade-cli login openai")
                    response = client.post(TOKEN_URL, data={"grant_type": "refresh_token",
                        "refresh_token": refresh, "client_id": CLIENT_ID})
                    if response.status_code != 200:
                        raise RuntimeError(f"Codex login refresh failed ({response.status_code}); sign in again")
                    replacement = response.json()
                    if not replacement.get("access_token"):
                        raise RuntimeError("Codex login refresh returned no access token")
                    tokens = {**tokens, **{k: replacement[k] for k in
                              ("access_token", "refresh_token", "id_token") if replacement.get(k)}}
                    save_auth(self.path, {**data, "tokens": tokens, "last_refresh": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")})
                    current = tokens["access_token"]
                token = current
        if not token:
            raise RuntimeError("Sign in first with cascade-cli login openai")
        self.token = token
        claims = _decode_jwt_payload(token)
        account = tokens.get("account_id") or claims.get("https://api.openai.com/auth", {}).get("chatgpt_account_id")
        return token, account or ""


def browser_login(*, on_url=print, timeout=300, path=None):
    """Authorize Cascade locally without invoking Codex or accepting remote callbacks."""
    verifier = secrets.token_urlsafe(48)
    state = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    result = {}
    class Callback(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path != "/auth/callback" or not secrets.compare_digest(query.get("state", [""])[0], state):
                self.send_error(400, "Invalid OAuth callback")
                return
            result.update(code=query.get("code", [""])[0], error=query.get("error", [""])[0])
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"You can return to Cascade.")
    with HTTPServer(("127.0.0.1", 1455), Callback) as server:
        server.timeout = 0.5
        url = "https://auth.openai.com/oauth/authorize?" + urlencode({
            "response_type": "code", "client_id": CLIENT_ID, "redirect_uri": REDIRECT_URI,
            "scope": "openid profile email offline_access", "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256",
            "id_token_add_organizations": "true", "codex_cli_simplified_flow": "true"})
        on_url(url)
        webbrowser.open(url)
        deadline = time.monotonic() + timeout
        while not result and time.monotonic() < deadline:
            server.handle_request()
    if not result.get("code") or result.get("error"):
        raise RuntimeError("Codex sign-in was cancelled, denied or timed out")
    with httpx.Client(timeout=30) as client:
        response = client.post(TOKEN_URL, data={"grant_type": "authorization_code", "client_id": CLIENT_ID,
            "redirect_uri": REDIRECT_URI, "code_verifier": verifier, "code": result["code"]})
        if response.status_code != 200:
            raise RuntimeError(f"Codex sign-in exchange failed ({response.status_code})")
        tokens = response.json()
    if not tokens.get("access_token"):
        raise RuntimeError("Codex sign-in returned no access token")
    save_auth(path or native_auth_path(), {"tokens": tokens, "last_refresh": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")})
    return tokens
