"""Whether each configured provider credential actually works.

A dead OpenRouter key once broke the router, recon, escalation, test mode and
the permission reviewer for weeks: every one of those lanes ran on it, the
router quietly fell back to plain chat, and /doctor -- which only looked for
installed CLIs -- said nothing. So /doctor now asks each provider.

An API key gets one cheap authenticated GET, every provider at once, and only a
401 or 403 is a verdict on the key: a missing route, a 500 or an unreachable
host says nothing about it either way. A subscription login is only checked on
disk -- present, parseable, and its stated expiry -- because refreshing it, or
spending it on a request, is its agent's business; a subscription token is
never sent anywhere, whichever config slot it arrived in. A failing credential
is reported with the lanes that run on it, since those are what break.

Nothing a provider sends back is trusted to be free of key material: OpenAI-style
servers echo a key's ends in their 401, and OpenRouter labels a key with a
masked copy of itself. Every provider message is scrubbed before it is shown.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

from . import auth, codex_auth
from .theme import MODE_CYCLE

# A probe's timeout bounds each phase of a request separately, and name
# resolution is outside it altogether; the deadline bounds the whole check, so
# /doctor answers within seconds even offline or behind a hung resolver.
_PROBE_TIMEOUT = 5.0
_DEADLINE = 8.0
# A reply worth reading is a few hundred bytes; past this, stop reading.
_BODY_LIMIT = 64 * 1024

# Where each provider sends requests when its block names no base_url, as the
# provider constructors default it. A name missing here gets no probe: doctor
# never sends a key anywhere Cascade itself would not.
_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "claude": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
    "openai": "https://api.openai.com/v1",
    "vercel": "https://ai-gateway.vercel.sh/v1",
    "kimi": _LOCAL_BASE_URL,
    "glm": _LOCAL_BASE_URL,
    "local": _LOCAL_BASE_URL,
    "deepseek": _LOCAL_BASE_URL,
}

_FAILING = frozenset({"missing", "rejected", "malformed", "expired", "unreadable"})

# Only a conventional variable name is ever shown: wrapping the key itself in
# ${...} is an easy mistake, and the name slot would print it whole.
_VARIABLE = re.compile(r"[A-Z_][A-Z0-9_]{0,63}")

# A key is random and prose is not, so a word sharing three characters in a row
# with the key is carrying part of it -- usually the visible end of a mask.
_SECRET_RUN = 3
# How providers hide the middle of a key they echo; a word wearing one is a key.
_MASK = re.compile(r"\*|\.\.\.|[•…●]|xxx|##", re.IGNORECASE)
_MESSAGE_LIMIT = 120

# Where login files state when their access token lapses: the Gemini CLI and
# Claude Code in epoch milliseconds, google-auth and Go's oauth2 in ISO-8601.
_EXPIRY_FIELDS = ("expiry_date", "expiresAt", "expires_at", "expiry")


@dataclass(frozen=True)
class CredentialCheck:
    """One provider's credential and what /doctor learned about it.

    ``state`` is ok; missing, rejected, malformed, expired or unreadable (the
    failing ones); unverified or unreachable (nothing learned about the
    credential itself); or keyless. ``source`` names the credential -- the
    variable a key comes from, or the login -- and never holds any part of it.
    """

    provider: str
    state: str
    source: str = ""
    detail: str = ""
    lanes: tuple[str, ...] = ()

    @property
    def failing(self) -> bool:
        """The credential is known bad, not merely unconfirmed."""
        return self.state in _FAILING


@dataclass(frozen=True)
class _Probe:
    """One authenticated GET; the key rides along only to be scrubbed from replies."""

    provider: str
    source: str
    url: str
    route: str
    headers: dict = field(repr=False, compare=False)
    secret: str = field(repr=False, compare=False)
    reads_credit: bool = False


@dataclass(frozen=True)
class _Login:
    """A subscription lane's login file, which its own agent maintains."""

    label: str
    files: tuple[Path, ...]
    renews: bool  # an expired access token renews itself on the next request
    hint: str  # how to sign in again


def check_credentials(
    config, *, transport: Optional[httpx.BaseTransport] = None,
) -> tuple[CredentialCheck, ...]:
    """Check every enabled provider's credential: keys live, logins on disk."""
    plans = [_plan(config, name) for name in config.get_enabled_providers()]
    probes = [plan for plan in plans if isinstance(plan, _Probe)]
    answers = _run_probes(probes, transport) if probes else {}
    checks = [answers[plan.provider] if isinstance(plan, _Probe) else plan for plan in plans]
    lanes = lane_dependencies(config)
    return tuple(replace(check, lanes=lanes.get(check.provider, ())) for check in checks)


def lane_dependencies(config) -> dict[str, tuple[str, ...]]:
    """Each provider, mapped to the lanes the live configuration runs on it."""
    from .swarm.roles import RECON, VERIFIER, WORKER, resolve_roles, resolve_router

    roles = resolve_roles(config)
    lanes = [(f"{mode} mode", config.get_mode_provider(mode)) for mode in MODE_CYCLE]
    lanes += [
        ("router", resolve_router(config).provider),
        ("recon", roles[RECON].provider),
        ("escalation", roles[VERIFIER].provider),
        ("workers", roles[WORKER].provider),
    ]
    reviewer = config.get_permissions_config()["reviewer"]
    if reviewer["enabled"]:
        # An unpinned reviewer resolves through the router's provider first.
        router = config.get_orchestration_config()["router_provider"]
        lanes.append(("permission reviewer", reviewer["provider"] or router))
    by_provider: dict[str, tuple[str, ...]] = {}
    for lane, provider in lanes:
        by_provider[provider] = (*by_provider.get(provider, ()), lane)
    return by_provider


def _plan(config, name: str) -> CredentialCheck | _Probe:
    """What checking *name* takes: a verdict already, or a request to send."""
    if name not in _BASE_URLS:
        return CredentialCheck(name, "unverified", detail="no probe for this provider")
    block = config.data.get("providers", {}).get(name) or {}
    reference = str(block.get("api_key") or "")
    key = config._resolve_env_var(reference)
    login = _login(name, block, reference, key)
    if login is not None:
        return _check_login(name, login)
    source = _key_source(reference)
    if not key:
        if not block.get("requires_key", True):
            return CredentialCheck(name, "keyless")
        return CredentialCheck(name, "missing", source, "" if source else "no api_key configured")
    base = str(block.get("base_url") or _BASE_URLS[name]).rstrip("/")
    return _probe_for(name, source, base, key)


def _key_source(reference: str) -> str:
    """The variable a ${VAR} reference names, or how else the key is held."""
    if reference.startswith("${") and reference.endswith("}"):
        name = reference[2:-1]
        return name if _VARIABLE.fullmatch(name) else "api_key ${...}"
    return "inline api_key" if reference else ""


def _probe_for(name: str, source: str, base: str, key: str) -> _Probe:
    """The cheapest authenticated GET each kind of provider answers."""
    bearer = {"Authorization": f"Bearer {key}"}
    if name == "openrouter":
        return _Probe(name, source, f"{base}/key", "/key", bearer, key, reads_credit=True)
    if name == "claude":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        return _Probe(name, source, f"{base}/models", "/models", headers, key)
    if name == "gemini":
        # Its base already ends in /models, and the key goes in a header, not the URL.
        return _Probe(name, source, base, "/models", {"x-goog-api-key": key}, key)
    return _Probe(name, source, f"{base}/models", "/models", bearer, key)


def _subscription_token(name: str, key: str) -> bool:
    """Whether *name*'s provider treats *key* as a subscription token, not an API key.

    Mirrors the providers (claude.py, gemini.py, openai_provider.py): they hand
    such a token to their CLI or to the Codex backend, never to the API, and a
    Codex token is refused a custom base_url outright.
    """
    if name == "claude":
        return key.startswith("sk-ant-oat01")
    if name == "gemini":
        return key.startswith("ya29.")
    return name == "openai" and key.startswith("eyJ") and key.count(".") >= 2


def _login(name: str, block: dict, reference: str, key: str) -> Optional[_Login]:
    """The login a subscription lane runs on, found where its provider looks.

    auth_mode decides first, as it does in the providers: a stale @gemini-cli
    beside antigravity-acp still runs on ACP.
    """
    mode = block.get("auth_mode")
    token = _subscription_token(name, key)
    if mode == "antigravity-acp":
        from .providers._antigravity_acp import agent_home
        from .providers.base import ProviderConfig

        home = agent_home(ProviderConfig(api_key="", model="", acp_home=block.get("acp_home")))
        token_file = home / "antigravity-acp/acp_token.json"
        return _Login("Antigravity login", (token_file,), True, "run cascade-cli login gemini")
    if mode == "codex" or reference == "@codex-cli" or (name == "openai" and token):
        pinned = block.get("auth_file")
        files = (
            (Path(pinned).expanduser(),) if pinned
            else (codex_auth.native_auth_path(), codex_auth.cli_auth_path())
        )
        return _Login("Codex login", files, True, "run cascade-cli login openai")
    if reference == "@claude-cli" or (name == "claude" and token):
        path = auth.claude_credentials_path()
        return _Login("Claude Code login", (path,), True, "run claude to sign in")
    if reference == "@gemini-cli" or (name == "gemini" and token):
        # Cascade reads this token as-is and drops it once it has expired.
        path = auth.gemini_credentials_path()
        return _Login("Gemini CLI login", (path,), False, "run gemini to sign in")
    return None


def _check_login(name: str, login: _Login) -> CredentialCheck:
    """Present, parseable and unexpired, judged from the file alone."""
    present = [path for path in login.files if path.is_file()]
    if not present:
        return CredentialCheck(name, "missing", login.label, login.hint)
    data = next((data for data in map(_read_object, present) if data is not None), None)
    if data is None:
        detail = f"{present[0]} is not a readable JSON object"
        return CredentialCheck(name, "unreadable", login.label, detail)
    expiry, now = _stated_expiry(data), time.time()
    if expiry is None:
        return CredentialCheck(name, "ok", login.label)
    if expiry > now:
        return CredentialCheck(name, "ok", login.label, f"expires in {_span(expiry - now)}")
    lapsed = _span(now - expiry)
    if login.renews:
        detail = f"token expired {lapsed} ago, renews on next use"
        return CredentialCheck(name, "ok", login.label, detail)
    return CredentialCheck(name, "expired", login.label, f"{lapsed} ago, {login.hint}")


def _read_object(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _stated_expiry(data: dict) -> Optional[float]:
    """Epoch seconds at which the file says its access token lapses, if it says."""
    scopes = [data, *(value for value in data.values() if isinstance(value, dict))]
    for scope in scopes:
        for name in _EXPIRY_FIELDS:
            value = scope.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # 1e11 is 1973 in milliseconds and the year 5138 in seconds.
                return value / 1000 if value > 1e11 else float(value)
            if isinstance(value, str):
                try:
                    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
                except ValueError:
                    continue
    return None


def _span(seconds: float) -> str:
    """A duration the way a person says it: 42m, 5h, 3d."""
    minutes = max(1, round(seconds / 60))
    if minutes < 90:
        return f"{minutes}m"
    hours = round(minutes / 60)
    return f"{hours}h" if hours < 48 else f"{round(hours / 24)}d"


def _run_probes(
    probes: list[_Probe], transport: Optional[httpx.BaseTransport],
) -> dict[str, CredentialCheck]:
    """Every probe at once, answered by provider, none later than the deadline.

    Daemon threads, not an executor: an executor's workers are joined at exit,
    so a straggler -- a hung resolver, a server dripping its reply -- would keep
    a finished `cascade doctor` process alive past every deadline.
    """
    answers: dict[str, CredentialCheck] = {}

    def run(probe: _Probe) -> None:
        answers[probe.provider] = _send(probe, transport)

    threads = [
        threading.Thread(target=run, args=(probe,), name=f"doctor-{probe.provider}", daemon=True)
        for probe in probes
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + _DEADLINE
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    late = f"no answer within {_DEADLINE:g}s"
    return {
        probe.provider: answers.get(probe.provider) or _answer(probe, "unreachable", late)
        for probe in probes
    }


def _send(probe: _Probe, transport: Optional[httpx.BaseTransport]) -> CredentialCheck:
    """One authenticated GET, read as: works, refused, or could not tell.

    Each probe owns its client, so nothing is shared or closed across threads,
    and redirects stay off: following one would carry the key to another host.
    """
    try:
        with httpx.Client(
            transport=transport, timeout=_PROBE_TIMEOUT, follow_redirects=False,
        ) as client:
            with client.stream("GET", probe.url, headers=probe.headers) as response:
                body = _read_capped(response)
        return _verdict(probe, response.status_code, body)
    except httpx.TimeoutException:
        return _answer(probe, "unreachable", f"timed out after {_PROBE_TIMEOUT:g}s")
    except (httpx.LocalProtocolError, UnicodeEncodeError):
        # The request never left: the key cannot be written into a header.
        return _answer(probe, "malformed", "the key holds characters no header can carry")
    except httpx.TransportError as exc:
        reason = type(exc).__name__ + (f": {exc}" if str(exc) else "")
        return _answer(probe, "unreachable", _scrubbed(reason, probe.secret))
    except Exception as exc:
        # A malformed base_url or a reply nothing can parse; doctor reports the
        # misconfiguration it exists to find rather than dying of it.
        return _answer(probe, "unverified", f"probe failed ({type(exc).__name__})")


def _read_capped(response: httpx.Response) -> bytes:
    body = bytearray()
    for chunk in response.iter_bytes():
        body += chunk
        if len(body) >= _BODY_LIMIT:
            break
    return bytes(body[:_BODY_LIMIT])


def _verdict(probe: _Probe, status: int, body: bytes) -> CredentialCheck:
    """Only 401 and 403 speak to the key; any other refusal leaves it unverified."""
    if 200 <= status < 300:
        return _answer(probe, "ok", _credit(body) if probe.reads_credit else "")
    if status == 404:
        return _answer(probe, "unverified", f"no {probe.route} on this endpoint (HTTP 404)")
    reason = _scrubbed(_provider_message(body), probe.secret)
    detail = f"HTTP {status}: {reason}" if reason else f"HTTP {status}"
    return _answer(probe, "rejected" if status in (401, 403) else "unverified", detail)


def _answer(probe: _Probe, state: str, detail: str) -> CredentialCheck:
    return CredentialCheck(probe.provider, state, probe.source, detail)


def _provider_message(body: bytes) -> str:
    """The short reason a provider gives in its JSON error body, if it gives one."""
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    message = error.get("message") if isinstance(error, dict) else error
    if not isinstance(message, str):
        message = payload.get("message")
    return message if isinstance(message, str) else ""


def _scrubbed(text: str, secret: str) -> str:
    """*text* on one short line, minus every word that carries part of *secret*.

    A masked word goes too, whatever it shows: providers print a key's ends
    around asterisks, dots or bullets, and those ends are still the key.
    """
    run = min(_SECRET_RUN, len(secret))
    pieces = {secret[i:i + run] for i in range(len(secret) - run + 1)}

    def carries_key(word: str) -> bool:
        if _MASK.search(word):
            return True
        return any(word[i:i + run] in pieces for i in range(len(word) - run + 1))

    words = ("[redacted]" if carries_key(word) else word for word in text.split())
    return " ".join(words)[:_MESSAGE_LIMIT]


def _credit(body: bytes) -> str:
    """'$8.79 of $30 left' for an OpenRouter key with a spending limit."""
    try:
        data = json.loads(body)["data"]
        limit = data["limit"]
        if limit is None:
            return ""
        remaining = data.get("limit_remaining")
        if remaining is None:
            remaining = limit - data["usage"]
        return f"{_dollars(remaining)} of {_dollars(limit)} left"
    except (ValueError, LookupError, TypeError, OverflowError, RecursionError):
        return ""


def _dollars(amount: float) -> str:
    return f"${amount:,.2f}".replace(".00", "")
