"""/doctor says whether each configured credential works, and what leans on it.

A dead OpenRouter key once broke the router, recon, escalation, test mode and
the permission reviewer for weeks while /doctor reported nothing. No real
network and no real credential files here: every exchange goes through
httpx.MockTransport, HOME is a tmp dir, and conftest points Codex at tmp_path.
"""

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from click.testing import CliRunner

from cascade import credentials
from cascade.capabilities import CliCapability, DoctorReport, format_doctor, run_doctor
from cascade.commands import CommandHandler
from cascade.config import ConfigManager
from cascade.credentials import CredentialCheck, check_credentials, lane_dependencies

OPENROUTER_KEY = "sk-or-v1-7QXZKJ93WVPM5RTY"
GLM_KEY = "9f3c7e2a5b8d.QX7KJ4MPRVZW"
CLAUDE_KEY = "sk-ant-api03-ZQ9XW7KJ4MPRV8HF"

OPENROUTER_KEY_ROUTE = ("openrouter.ai", "/api/v1/key")
GLM_MODELS_ROUTE = ("api.z.ai", "/api/coding/paas/v4/models")
CLAUDE_MODELS_ROUTE = ("api.anthropic.com", "/v1/models")

# The owner's live configuration shape (no secrets: keys are ${VAR} references).
OWNER_CONFIG = """\
modes:
  build: {provider: gemini, model: gemini-3.8-flash-low}
  plan: {provider: openai, model: gpt-6-astra}
  test: {provider: openrouter}
orchestration:
  router_provider: openrouter
  recon_provider: openrouter
  escalation_provider: openrouter
permissions:
  reviewer: {provider: openrouter}
providers:
  claude:
    enabled: true
    api_key: "${CLAUDE_API_KEY}"
  gemini:
    enabled: true
    auth_mode: antigravity-acp
    requires_key: false
    api_key: ''
    model: gemini-3.8-flash-low
  glm:
    enabled: true
    api_key: "${GLM_API_KEY}"
    base_url: https://api.z.ai/api/coding/paas/v4
  openai:
    enabled: true
    api_key: '@codex-cli'
    auth_mode: codex
    model: gpt-6-astra
  openrouter:
    enabled: true
    api_key: "${OPENROUTER_API_KEY}"
"""

OPENROUTER_LANES = ("test mode", "router", "recon", "escalation", "permission reviewer")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


def _config(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return ConfigManager(str(path))


@pytest.fixture
def owner_config(tmp_path, home, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv("GLM_API_KEY", GLM_KEY)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    return _config(tmp_path, OWNER_CONFIG)


def _transport(routes, seen=None):
    """A transport that answers only the routes given."""

    def handle(request):
        if seen is not None:
            seen.append(request)
        route = routes[(request.url.host, request.url.path)]
        return route(request) if callable(route) else route

    return httpx.MockTransport(handle)


def _by_provider(checks):
    return {check.provider: check for check in checks}


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))


def _sign_in_codex(tmp_path):
    # conftest points codex_auth.native_auth_path at this file.
    _write(tmp_path / "native-codex.json",
           {"tokens": {"access_token": "eyJ.e30.sig", "refresh_token": "refresh"}})


def _antigravity_token(home):
    return home / ".config/cascade/antigravity/default/antigravity-acp/acp_token.json"


def _ok_key_routes():
    return {
        OPENROUTER_KEY_ROUTE: httpx.Response(200, json={"data": {"limit": None}}),
        GLM_MODELS_ROUTE: httpx.Response(200, json={"object": "list", "data": []}),
    }


def test_a_dead_openrouter_key_is_rejected_with_the_lanes_it_strands(owner_config):
    seen = []
    transport = _transport({
        OPENROUTER_KEY_ROUTE: httpx.Response(
            401, json={"error": {"message": "User not found.", "code": 401}}
        ),
        GLM_MODELS_ROUTE: httpx.Response(200, json={"object": "list", "data": []}),
    }, seen)

    checks = _by_provider(check_credentials(owner_config, transport=transport))

    dead = checks["openrouter"]
    assert (dead.state, dead.source, dead.detail) == (
        "rejected", "OPENROUTER_API_KEY", "HTTP 401: User not found."
    )
    assert dead.failing
    assert dead.lanes == OPENROUTER_LANES
    assert checks["glm"].state == "ok"
    sent = {request.url.host: request.headers["authorization"] for request in seen}
    assert sent == {
        "openrouter.ai": f"Bearer {OPENROUTER_KEY}",
        "api.z.ai": f"Bearer {GLM_KEY}",
    }


def test_the_lanes_follow_the_live_bindings(owner_config):
    assert lane_dependencies(owner_config) == {
        "openai": ("plan mode",),
        "gemini": ("build mode", "workers"),
        "openrouter": OPENROUTER_LANES,
    }


def test_a_reviewer_without_its_own_provider_rides_the_router(tmp_path, home):
    config = _config(tmp_path, (
        "orchestration: {router_provider: glm}\n"
        "permissions: {reviewer: {provider: ''}}\n"
        "providers: {}\n"
    ))

    assert lane_dependencies(config)["glm"] == ("router", "permission reviewer")


def test_an_unset_or_empty_key_is_missing_and_never_probed(owner_config, monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "")
    seen = []
    transport = _transport(_ok_key_routes(), seen)

    checks = _by_provider(check_credentials(owner_config, transport=transport))

    assert (checks["claude"].state, checks["claude"].source) == ("missing", "CLAUDE_API_KEY")
    assert (checks["glm"].state, checks["glm"].source) == ("missing", "GLM_API_KEY")
    assert checks["glm"].failing
    assert [request.url.host for request in seen] == ["openrouter.ai"]


@pytest.mark.parametrize(("body", "credit"), [
    ({"data": {"label": f"{OPENROUTER_KEY[:12]}...{OPENROUTER_KEY[-3:]}",
               "limit": 30, "usage": 21.21, "limit_remaining": 8.79}}, "$8.79 of $30 left"),
    ({"data": {"limit": 12.5, "usage": 2.5}}, "$10 of $12.50 left"),
    ({"data": {"limit": None, "usage": 4.2, "limit_remaining": None}}, ""),
])
def test_an_openrouter_key_with_a_limit_shows_its_remaining_credit(owner_config, body, credit):
    routes = {**_ok_key_routes(), OPENROUTER_KEY_ROUTE: httpx.Response(200, json=body)}

    openrouter = _by_provider(check_credentials(owner_config, transport=_transport(routes)))["openrouter"]

    assert (openrouter.state, openrouter.detail) == ("ok", credit)


def test_a_missing_models_route_is_unverified_not_rejected(owner_config):
    routes = {**_ok_key_routes(), GLM_MODELS_ROUTE: httpx.Response(404, text="<h1>Not Found</h1>")}

    glm = _by_provider(check_credentials(owner_config, transport=_transport(routes)))["glm"]

    assert (glm.state, glm.detail) == ("unverified", "no /models on this endpoint (HTTP 404)")
    assert not glm.failing


def test_a_server_error_is_unverified_in_the_providers_words(owner_config):
    routes = {
        **_ok_key_routes(),
        GLM_MODELS_ROUTE: httpx.Response(503, json={"error": {"message": "upstream  overloaded"}}),
    }

    glm = _by_provider(check_credentials(owner_config, transport=_transport(routes)))["glm"]

    assert (glm.state, glm.detail) == ("unverified", "HTTP 503: upstream overloaded")


def test_timeouts_and_network_errors_are_unreachable_not_fatal(owner_config):
    def timeout(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    def refused(request):
        raise httpx.ConnectError("[Errno 111] Connection refused", request=request)

    transport = _transport({OPENROUTER_KEY_ROUTE: timeout, GLM_MODELS_ROUTE: refused})

    checks = _by_provider(check_credentials(owner_config, transport=transport))

    assert (checks["openrouter"].state, checks["openrouter"].detail) == (
        "unreachable", "timed out after 5s"
    )
    assert (checks["glm"].state, checks["glm"].detail) == (
        "unreachable", "ConnectError: [Errno 111] Connection refused"
    )
    assert not checks["openrouter"].failing


def test_a_hung_endpoint_cannot_hold_doctor_past_its_deadline(owner_config, monkeypatch):
    monkeypatch.setattr(credentials, "_DEADLINE", 0.5)
    release = threading.Event()

    def hang(request):
        release.wait(10)
        return httpx.Response(200, json={"data": {}})

    transport = _transport({**_ok_key_routes(), OPENROUTER_KEY_ROUTE: hang})
    started = time.monotonic()
    try:
        checks = _by_provider(check_credentials(owner_config, transport=transport))
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert elapsed < 2
    assert (checks["openrouter"].state, checks["openrouter"].detail) == (
        "unreachable", "no answer within 0.5s"
    )
    assert checks["glm"].state == "ok"


def test_probes_run_concurrently_not_one_after_another(owner_config, monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", CLAUDE_KEY)
    # Passable only while all three probes are in flight at once; a serial
    # sweep breaks the barrier and the probes come back unverified.
    together = threading.Barrier(3, timeout=2)

    def meet(request):
        together.wait()
        return httpx.Response(200, json={"data": []})

    transport = _transport({route: meet for route in (
        OPENROUTER_KEY_ROUTE, GLM_MODELS_ROUTE, CLAUDE_MODELS_ROUTE,
    )})

    checks = _by_provider(check_credentials(owner_config, transport=transport))

    assert [checks[name].state for name in ("claude", "glm", "openrouter")] == ["ok"] * 3


def test_the_anthropic_probe_speaks_anthropic(owner_config, monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", CLAUDE_KEY)
    seen = []
    routes = {**_ok_key_routes(), CLAUDE_MODELS_ROUTE: httpx.Response(200, json={"data": []})}

    claude = _by_provider(check_credentials(owner_config, transport=_transport(routes, seen)))["claude"]

    assert (claude.state, claude.source) == ("ok", "CLAUDE_API_KEY")
    (request,) = [request for request in seen if request.url.host == "api.anthropic.com"]
    assert request.headers["x-api-key"] == CLAUDE_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in request.headers


def test_subscription_logins_are_checked_on_disk_without_the_network(
    owner_config, home, tmp_path,
):
    _sign_in_codex(tmp_path)
    later = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    _write(_antigravity_token(home), {"refresh_token": "refresh", "expiry": later})
    seen = []

    checks = _by_provider(check_credentials(owner_config, transport=_transport(_ok_key_routes(), seen)))

    openai, gemini = checks["openai"], checks["gemini"]
    assert (openai.state, openai.source, openai.detail) == ("ok", "Codex login", "")
    assert (gemini.state, gemini.source, gemini.detail) == (
        "ok", "Antigravity login", "expires in 2h"
    )
    assert {request.url.host for request in seen} == {"openrouter.ai", "api.z.ai"}


def test_a_missing_or_corrupt_login_fails_with_the_way_back_in(owner_config, home, tmp_path):
    _write(tmp_path / "native-codex.json", "{not json")

    checks = _by_provider(check_credentials(owner_config, transport=_transport(_ok_key_routes())))

    openai, gemini = checks["openai"], checks["gemini"]
    assert openai.state == "unreadable" and openai.failing
    assert openai.detail.endswith("native-codex.json is not a readable JSON object")
    assert (gemini.state, gemini.detail) == ("missing", "run cascade-cli login gemini")
    assert gemini.lanes == ("build mode", "workers")


def test_a_lapsed_cli_login_fails_only_when_nothing_renews_it(tmp_path, home):
    config = _config(tmp_path, (
        "providers:\n"
        "  claude: {enabled: true, api_key: '@claude-cli'}\n"
        "  gemini: {enabled: true, api_key: '@gemini-cli'}\n"
    ))
    three_hours_ago_ms = int((time.time() - 3 * 3600) * 1000)
    _write(home / ".claude/.credentials.json", {"claudeAiOauth": {
        "accessToken": "token", "refreshToken": "refresh", "expiresAt": three_hours_ago_ms,
    }})
    _write(home / ".gemini/oauth_creds.json", {
        "access_token": "token", "refresh_token": "refresh", "expiry_date": three_hours_ago_ms,
    })

    checks = _by_provider(check_credentials(config, transport=_transport({})))

    claude, gemini = checks["claude"], checks["gemini"]
    # The claude CLI renews its own token; Cascade drops an expired Gemini CLI one.
    assert (claude.state, claude.source, claude.detail) == (
        "ok", "Claude Code login", "token expired 3h ago, renews on next use"
    )
    assert (gemini.state, gemini.source, gemini.detail) == (
        "expired", "Gemini CLI login", "3h ago, run gemini to sign in"
    )


def test_a_keyless_endpoint_has_nothing_to_check(tmp_path, home):
    config = _config(tmp_path, (
        "providers:\n"
        "  local: {enabled: true, requires_key: false, base_url: 'http://127.0.0.1:8080/v1'}\n"
    ))

    (local,) = check_credentials(config, transport=_transport({}))

    assert (local.state, local.failing) == ("keyless", False)


def _unused_runner(command, _timeout):
    raise AssertionError(f"no CLI should be probed: {command}")


def _doctor(config, transport, tmp_path):
    return run_doctor(
        config,
        cache_path=tmp_path / "capabilities.json",
        which=lambda _name: None,
        runner=_unused_runner,
        credential_check=partial(check_credentials, transport=transport),
    )


def test_no_key_material_reaches_any_output(owner_config, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", CLAUDE_KEY)
    masked_glm = f"{GLM_KEY[:4]}{'*' * 20}{GLM_KEY[-4:]}"
    transport = _transport({
        # OpenRouter labels a key with a masked copy of itself.
        OPENROUTER_KEY_ROUTE: httpx.Response(200, json={"data": {
            "label": f"{OPENROUTER_KEY[:12]}...{OPENROUTER_KEY[-3:]}",
            "limit": 30, "limit_remaining": 8.79,
        }}),
        # OpenAI-style servers echo the key's ends; this one echoes all of it.
        GLM_MODELS_ROUTE: httpx.Response(401, json={"error": {"message": (
            f"Incorrect API key provided: {masked_glm}. "
            "You can find your API key at https://example.test/keys."
        )}}),
        CLAUDE_MODELS_ROUTE: httpx.Response(403, json={"error": {"message": (
            f"key {CLAUDE_KEY} lacks access; it ends in {CLAUDE_KEY[-6:]}"
        )}}),
    })

    report = _doctor(owner_config, transport, tmp_path)
    rendered = format_doctor(report) + "\n" + json.dumps(report.to_dict())

    for key in (OPENROUTER_KEY, GLM_KEY, CLAUDE_KEY):
        fragments = {key[i:i + 4] for i in range(len(key) - 3)}
        assert sorted(f for f in fragments if f in rendered) == [], key
    # Redaction takes the key out of the provider's reason, not the reason itself.
    assert "Incorrect API key provided: [redacted]" in rendered
    assert "lacks access" in rendered


def test_doctor_prints_each_credential_and_what_a_failure_strands(
    owner_config, home, tmp_path,
):
    _sign_in_codex(tmp_path)
    _write(_antigravity_token(home), {"refresh_token": "refresh"})
    transport = _transport({
        OPENROUTER_KEY_ROUTE: httpx.Response(
            401, json={"error": {"message": "User not found.", "code": 401}}
        ),
        GLM_MODELS_ROUTE: httpx.Response(404, json={"detail": "Not Found"}),
    })

    text = format_doctor(_doctor(owner_config, transport, tmp_path))

    assert text.split("Credentials:\n", 1)[1] == (
        "  claude (CLAUDE_API_KEY): missing\n"
        "  gemini (Antigravity login): ok\n"
        "  glm (GLM_API_KEY): unverified, no /models on this endpoint (HTTP 404)\n"
        "  openai (Codex login): ok\n"
        "  openrouter (OPENROUTER_API_KEY): rejected, HTTP 401: User not found.\n"
        "    needed by: test mode, router, recon, escalation, permission reviewer"
    )


def _report(*checks):
    return DoctorReport(
        generated_at="now",
        python="3.12",
        python_ok=True,
        git=CliCapability(name="git", available=True, version="git test"),
        provider_clis=(),
        configured_providers=("openrouter",),
        permission_posture="auto",
        credentials=checks,
    )


DEAD_OPENROUTER = CredentialCheck(
    "openrouter", "rejected", source="OPENROUTER_API_KEY",
    detail="HTTP 401: User not found.", lanes=("router", "recon"),
)


def test_tui_doctor_probes_off_the_ui_thread(monkeypatch):
    monkeypatch.setattr(
        "cascade.capabilities.run_doctor",
        lambda config, refresh=False: _report(DEAD_OPENROUTER),
    )
    handler = CommandHandler(MagicMock())
    workers = []
    handler._run_in_worker = lambda fn, label="": workers.append((label, fn))
    handler._post_system = lambda text: pytest.fail(f"posted on the UI thread: {text}")

    handler._cmd_doctor([])

    ((label, work),) = workers
    assert label == "doctor"
    text = work()
    assert "openrouter (OPENROUTER_API_KEY): rejected, HTTP 401: User not found." in text
    assert "needed by: router, recon" in text


def test_cli_doctor_prints_the_credential_section(monkeypatch):
    import importlib

    cli_module = importlib.import_module("cascade.cli")
    monkeypatch.setattr(cli_module, "get_app", lambda: SimpleNamespace(config=object()))
    monkeypatch.setattr(
        "cascade.capabilities.run_doctor", lambda *_args, **_kwargs: _report(DEAD_OPENROUTER)
    )

    result = CliRunner().invoke(cli_module.cli, ["doctor"])
    as_json = CliRunner().invoke(cli_module.cli, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    assert "Cascade doctor: needs attention" in result.output
    assert "needed by: router, recon" in result.output
    payload = json.loads(as_json.output)
    assert payload["ok"] is False
    assert payload["credentials"][0]["state"] == "rejected"


# -- what a probe must never do ----------------------------------------------


def test_a_subscription_token_in_a_key_slot_never_leaves_the_machine(
    tmp_path, home, monkeypatch,
):
    # The providers route these shapes to their logins, never to the API: a
    # Codex JWT is even refused a custom base_url, so a probe there would hand
    # the subscription to a host Cascade never talks to.
    monkeypatch.setenv("OPENAI_TOKEN", "eyJhbGciOiJub25lIn0.eyJleHAiOjF9.c2ln")
    monkeypatch.setenv("CLAUDE_TOKEN", "sk-ant-oat01-" + "Q7ZX" * 5)
    monkeypatch.setenv("GEMINI_TOKEN", "ya29." + "Q7ZX" * 5)
    config = _config(tmp_path, (
        "providers:\n"
        "  openai: {enabled: true, api_key: '${OPENAI_TOKEN}',"
        " base_url: 'https://proxy.example.test/v1'}\n"
        "  claude: {enabled: true, api_key: '${CLAUDE_TOKEN}'}\n"
        "  gemini: {enabled: true, api_key: '${GEMINI_TOKEN}'}\n"
    ))
    seen = []

    checks = _by_provider(check_credentials(config, transport=_transport({}, seen)))

    assert seen == []
    assert {name: (check.state, check.source) for name, check in checks.items()} == {
        "openai": ("missing", "Codex login"),
        "claude": ("missing", "Claude Code login"),
        "gemini": ("missing", "Gemini CLI login"),
    }


def test_a_key_mistaken_for_a_variable_name_is_not_printed(tmp_path, home):
    config = _config(tmp_path, (
        "providers:\n"
        "  openrouter: {enabled: true, api_key: '${" + OPENROUTER_KEY + "}'}\n"
    ))

    (check,) = check_credentials(config, transport=_transport({}))

    assert (check.state, check.source) == ("missing", "api_key ${...}")
    assert OPENROUTER_KEY[9:] not in format_doctor(_report(check))


def test_short_and_masked_key_fragments_are_scrubbed(owner_config):
    tail = OPENROUTER_KEY[-3:]
    reason = (
        f"Key sk-...{tail} rejected, it ends in {tail} and shows as ••••{tail}"
    )
    routes = {
        **_ok_key_routes(),
        OPENROUTER_KEY_ROUTE: httpx.Response(401, json={"error": {"message": reason}}),
    }

    dead = _by_provider(check_credentials(owner_config, transport=_transport(routes)))["openrouter"]

    assert dead.detail == (
        "HTTP 401: Key [redacted] rejected, it ends in [redacted] and shows as [redacted]"
    )


def test_a_name_cascade_cannot_run_is_never_probed(tmp_path, home, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_" + "Q7ZX" * 5)
    config = _config(tmp_path, "providers:\n  groq: {enabled: true, api_key: '${GROQ_API_KEY}'}\n")
    seen = []

    (groq,) = check_credentials(config, transport=_transport({}, seen))

    assert (groq.state, groq.detail, seen) == ("unverified", "no probe for this provider", [])


def test_a_key_no_header_can_carry_is_malformed_not_unreachable(owner_config, monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", GLM_KEY + "é")

    def illegal(request):
        # What h11 says of a key with a stray CR or LF: the whole header, key included.
        raise httpx.LocalProtocolError(f"Illegal header value b'Bearer {OPENROUTER_KEY}\\r'")

    routes = {**_ok_key_routes(), OPENROUTER_KEY_ROUTE: illegal}

    checks = _by_provider(check_credentials(owner_config, transport=_transport(routes)))

    for name in ("glm", "openrouter"):
        assert (checks[name].state, checks[name].detail) == (
            "malformed", "the key holds characters no header can carry"
        )
        assert checks[name].failing


def test_probes_run_on_daemon_threads_and_never_follow_redirects(owner_config):
    # Daemon threads cannot keep a finished `cascade doctor` alive; a redirect
    # would carry an x-api-key header to a host nobody configured.
    daemons = []

    def redirect(request):
        daemons.append(threading.current_thread().daemon)
        return httpx.Response(302, headers={"location": "https://elsewhere.example.test/key"})

    seen = []
    routes = {**_ok_key_routes(), OPENROUTER_KEY_ROUTE: redirect}

    checks = _by_provider(check_credentials(owner_config, transport=_transport(routes, seen)))

    assert daemons == [True]
    assert "elsewhere.example.test" not in {request.url.host for request in seen}
    assert (checks["openrouter"].state, checks["openrouter"].detail) == (
        "unverified", "HTTP 302"
    )


def test_a_hostile_reply_cannot_crash_doctor(owner_config):
    routes = {
        OPENROUTER_KEY_ROUTE: httpx.Response(
            200, content=json.dumps({"data": {"limit": 10**400, "limit_remaining": 1}})
        ),
        GLM_MODELS_ROUTE: httpx.Response(401, content=b"[" * 5000),
    }

    checks = _by_provider(check_credentials(owner_config, transport=_transport(routes)))

    assert (checks["openrouter"].state, checks["openrouter"].detail) == ("ok", "")
    assert (checks["glm"].state, checks["glm"].detail) == ("rejected", "HTTP 401")
