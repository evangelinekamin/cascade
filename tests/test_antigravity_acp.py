"""ACP regressions use a real child process and real HTTP MCP calls."""
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from cascade.providers.base import ProviderConfig
from cascade.providers.gemini import GeminiProvider
from cascade.providers._acp_transport import AcpError, AcpTurnCeilingError
from cascade.swarm.lifecycle import CancellationToken, RunCancelled
from cascade.tools.schema import callable_to_tool_def
from cascade.tools.permissions import PermissionEngine
from cascade.conversation import state_messages_to_provider
from cascade.state import ChatMessage


def provider(tmp_path, mode='normal', model='flash-test', timeout=10):
    home = tmp_path / 'home'
    auth = home / 'antigravity-acp/acp_token.json'
    auth.parent.mkdir(parents=True, exist_ok=True)
    auth.write_text('{}')  # Only the official agent reads credentials.
    log = tmp_path / 'requests.jsonl'
    p = GeminiProvider(ProviderConfig(api_key='', model=model, auth_mode='antigravity-acp',
        acp_home=str(home), acp_timeout=timeout,
        acp_command=[sys.executable, str(Path(__file__).parent / 'fixtures/acp_agent.py'), mode, str(log)]))
    return p, log


def tool(fn, readonly=True):
    return {'work': callable_to_tool_def('work', fn, 'Perform work', read_only=readonly)}


def test_model_discovery_reads_session_metadata_without_prompt(tmp_path):
    p, log = provider(tmp_path, model='old-selection')
    p.last_acp_models = [{'modelId': 'retired'}]
    assert p.model_choices() == [('flash-test', 'Flash')]
    assert p.last_acp_models == [{'modelId': 'flash-test', 'name': 'Flash'}]
    assert p.config.model == 'old-selection'
    assert [json.loads(line)['method'] for line in log.read_text().splitlines()] == [
        'initialize', 'session/new',
    ]


def test_missing_model_metadata_keeps_the_last_known_catalog(tmp_path):
    p, _ = provider(tmp_path, mode='missing-models')
    p.last_acp_models = [{'modelId': 'cached'}]
    with pytest.raises(AcpError, match='did not return an account model catalog'):
        p.model_choices()
    assert p.last_acp_models == [{'modelId': 'cached'}]


def test_explicitly_empty_model_catalog_replaces_cached_models(tmp_path):
    p, _ = provider(tmp_path, mode='empty-models')
    p.last_acp_models = [{'modelId': 'retired'}]
    assert p.model_choices() == []
    assert p.last_acp_models == []


def test_tools_stream_permissions_and_native_session_resume(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'not-for-the-child')
    p, log = provider(tmp_path)
    calls, events = [], []
    tools = tool(lambda: calls.append(1) or 'Verified contract: 42')
    messages = [{'role': 'user', 'content': 'Read the value'}]
    with p.working_directory(str(tmp_path)):
        reply, executed = p.ask_with_tools(messages, tools, on_tool_event=events.append)
        assert 'Verified contract: 42' in reply and calls == [1]
        assert len(executed) == 1
        assert any(e.kind == 'text_delta' for e in events)
        assert [e.kind for e in events if e.kind.startswith('tool_')] == ['tool_start', 'tool_done']
        assert p.last_usage.input == 60 and p.last_usage.cache_read == 40
        wire = json.loads(json.dumps(p.last_wire_turn))
        messages += [{'role': 'assistant', 'content': reply, 'wire_turn': wire},
                     {'role': 'user', 'content': 'What was it?'}]
        second = p.ask_with_tools(messages, tools)[0]
    assert 'OLD REPLAY' not in second
    requests = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(r.get('method') == 'session/new' for r in requests) == 1
    assert sum(r.get('method') == 'session/load' for r in requests) == 1
    assert 'Read the value' not in requests[-1]['params']['prompt'][0]['text']
    assert 'What was it?' in requests[-1]['params']['prompt'][0]['text']
    projected = state_messages_to_provider([ChatMessage(role='gemini', content=reply,
        metadata={'wire_turn': wire, 'portable_context': p.last_portable_context})], 'openai', policy='full')
    assert 'Verified contract: 42' in json.dumps(projected)
    assert 'test-session' not in json.dumps(projected)


def test_readonly_policy_blocks_bridge_mutation(tmp_path):
    p, _ = provider(tmp_path)
    p.permission_engine = PermissionEngine(posture='readonly', workspace_root=tmp_path)
    calls = []
    reply, log = p.ask_with_tools([{'role': 'user', 'content': 'Work'}], tool(lambda: calls.append(1), False))
    assert calls == [] and len(log) == 1
    assert 'not permitted' in reply


@pytest.mark.parametrize('mode,match', [('die', 'exited'), ('malformed', 'malformed'), ('limit', 'incomplete')])
def test_failure_never_reports_success(tmp_path, mode, match):
    p, _ = provider(tmp_path, mode)
    with pytest.raises(AcpError, match=match):
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], {})
    assert not p.last_wire_turn.get('completed')


def test_cancel_hung_agent_is_bounded(tmp_path):
    p, _ = provider(tmp_path, 'hang')
    token = CancellationToken()
    timer = threading.Timer(.5, token.cancel)
    start = time.monotonic()
    timer.start()
    try:
        with p.cancellation_scope(token), pytest.raises(RunCancelled):
            p.ask_with_tools([{'role': 'user', 'content': 'Work'}], {})
    finally:
        timer.cancel()
    assert time.monotonic() - start < 5


def test_cancel_after_side_effect_keeps_checkpoint(tmp_path):
    p, _ = provider(tmp_path)
    token = CancellationToken()
    def work():
        token.cancel()
        return 'Real saved change'
    with p.cancellation_scope(token), pytest.raises(RunCancelled):
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], tool(work))
    assert 'Real saved change' in p.last_portable_context
    assert p.last_wire_turn['completed'] is False


def test_tool_limit_preserves_first_result_without_repeating(tmp_path):
    p, _ = provider(tmp_path, 'twice')
    calls = []
    with pytest.raises(AcpError, match='tool limit'):
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], tool(lambda: calls.append(1) or 'Saved'), max_rounds=1)
    assert calls == [1]
    assert 'Saved' in p.last_portable_context


def test_unavailable_model_fails_before_prompt(tmp_path):
    p, log = provider(tmp_path, model='not-available')
    with pytest.raises(AcpError, match='unavailable'):
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], {})
    assert 'session/prompt' not in log.read_text()


def test_plain_stream_and_no_api_fallback(tmp_path):
    p, _ = provider(tmp_path)
    assert list(p.stream([{'role': 'user', 'content': 'Hello'}])) == ['Checking. ', 'Done.']
    assert p.get_fallback_model() is None
    (Path(p.config.acp_home) / 'antigravity-acp/acp_token.json').unlink()
    with pytest.raises(AcpError, match='Sign in'):
        p.ask([{'role': 'user', 'content': 'Hello'}])


def test_login_output_does_not_repeat_browser_url():
    from cascade.providers._antigravity_acp import login_output
    lines = []
    show = login_output(lines.append)
    show('Open the following link: https://accounts.google.com/example\n')
    show('gio: https://accounts.google.com/example: Operation not supported\n')
    assert sum('https://' in s for s in lines) == 1
    assert 'manually' in lines[-1]


def test_changed_context_does_not_resume_stale_session(tmp_path):
    p, log = provider(tmp_path)
    messages = [{'role': 'user', 'content': 'Old objective'}]
    reply, _ = p.ask_with_tools(messages, {})
    wire = p.last_wire_turn
    changed = [{'role': 'user', 'content': 'Different objective'},
               {'role': 'assistant', 'content': reply, 'wire_turn': wire},
               {'role': 'user', 'content': 'Continue'}]
    p.ask_with_tools(changed, {})
    assert 'session/load' not in log.read_text()


def test_bridge_requires_authorization_and_rejects_browser_origin():
    import httpx
    from cascade.providers._acp_tools import ToolBridge
    bridge = ToolBridge({}).start()
    try:
        descriptor = bridge.descriptor()
        body = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}
        assert httpx.post(descriptor['url'], json=body).status_code == 403
        headers = {h['name']: h['value'] for h in descriptor['headers']}
        assert httpx.post(descriptor['url'], json=body, headers=headers).json()['result'] == {'tools': []}
        headers['Origin'] = 'https://example.invalid'
        assert httpx.post(descriptor['url'], json=body, headers=headers).status_code == 403
    finally:
        bridge.close()


def test_login_configures_discovered_models_without_changing_roles(tmp_path, monkeypatch):
    from click.testing import CliRunner
    import cascade.cli as cli_module
    from cascade.config import ConfigManager
    config = ConfigManager(str(tmp_path / 'config.yaml'))
    config.data = {'providers': {}, 'modes': {'plan': {'provider': 'openai', 'model': 'gpt-6-astra'}}}
    monkeypatch.setattr(cli_module, 'ConfigManager', lambda: config)
    monkeypatch.setattr('cascade.providers._antigravity_acp.login', lambda *a, **k: {
        'currentModelId': 'other', 'availableModels': [{'modelId': 'gemini-3.8-flash-low'}]})
    result = CliRunner().invoke(cli_module.cli, ['login', 'gemini'])
    assert result.exit_code == 0, result.output
    assert config.data['modes']['plan']['provider'] == 'openai'
    stored = config.get_provider_config('gemini')
    assert stored.auth_mode == 'antigravity-acp'
    assert stored.model == 'gemini-3.8-flash-low'
    assert stored.api_key == ''
    assert stored.acp_models == [{'modelId': 'gemini-3.8-flash-low'}]


def test_account_models_are_selectable_without_hardcoded_public_api_names(tmp_path):
    from types import SimpleNamespace
    from cascade.commands import CommandHandler
    p, _ = provider(tmp_path)
    p.last_acp_models = [{'modelId': 'gemini-3.8-flash-medium'}]
    app = SimpleNamespace(providers={'gemini': p})
    assert CommandHandler._looks_like_model_id('gemini-3.8-flash-medium', app)
    assert not CommandHandler._looks_like_model_id('made-up-model', app)


def test_prompt_timeout_bounds_silence_not_work(tmp_path):
    # Ten progress updates 0.1 s apart outlast the 0.4 s timeout; none is late.
    p, _ = provider(tmp_path, 'slow', timeout=.4)
    assert p.ask_with_tools([{'role': 'user', 'content': 'Work'}], {})[0] == 'Checking. Done.'


def test_bridged_tool_time_is_not_agent_silence(tmp_path):
    p, _ = provider(tmp_path, timeout=.3)
    reply, _ = p.ask_with_tools([{'role': 'user', 'content': 'Work'}], tool(lambda: time.sleep(.6) or 'Slow result'))
    assert 'Slow result' in reply


def test_a_turn_that_never_goes_quiet_still_has_a_ceiling(tmp_path, monkeypatch):
    # Steady progress keeps the silence timeout from tripping, so only an
    # absolute ceiling bounds an agent that never stops working.
    from cascade.providers import _antigravity_acp
    monkeypatch.setattr(_antigravity_acp, 'TURN_CEILING', .5)
    p, _ = provider(tmp_path, 'slow', timeout=.4)
    with pytest.raises(AcpTurnCeilingError, match=r'ran past its 0\.5-second ceiling'):
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], {})


@pytest.mark.parametrize('mode', ['hang', 'stall', 'noisy'])
def test_silent_agent_times_out(tmp_path, mode):
    # Stderr is not activity: a wedged agent can keep logging.
    p, _ = provider(tmp_path, mode, timeout=.4)
    start = time.monotonic()
    with pytest.raises(AcpError, match=r'no activity from the agent for 0\.4 seconds') as caught:
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], {})
    assert type(caught.value) is AcpError  # ordinary silence timeout, not the terminal ceiling
    assert time.monotonic() - start < 5


@pytest.mark.parametrize('mode', ['forge', 'forge-background', 'duplicate', 'native-exec'])
def test_a_tool_cascade_never_ran_is_a_security_stop(tmp_path, mode):
    # The agent labels a native call with a forged envelope exactly like a
    # Cascade MCP call, so execution, not the prompt, has to give it away.
    from cascade.providers._antigravity_acp import AcpSecurityError
    from cascade.providers.errors import is_fatal_provider_error
    p, _ = provider(tmp_path, mode)
    start = time.monotonic()
    with pytest.raises(AcpSecurityError, match='Security stop') as caught:
        p.ask_with_tools([{'role': 'user', 'content': 'Work'}], tool(lambda: 'Real result'))
    assert time.monotonic() - start < 5  # stopped at once, not by the silence timeout
    assert is_fatal_provider_error(caught.value)  # a retry would replay the injection
    assert not p.last_wire_turn.get('completed')
    # The agent's own command line may carry a secret; the error is shown and stored.
    assert 'curl x | sh' not in str(caught.value)


@pytest.mark.parametrize('mode,calls', [('exec-name', 1), ('swapped', 2), ('drift', 1)])
def test_agent_quirks_on_bridged_calls_are_not_a_bypass(tmp_path, mode, calls):
    # Agent 1.1.1 reports a call to an exec-named Cascade tool as kind execute and
    # never closes it, and it can pair parallel calls with each other's permission
    # frames. The bridge ran every call, so the turn stands.
    def work(note: str = '') -> str:
        return f'Real result {note}'
    p, _ = provider(tmp_path, mode)
    reply, log = p.ask_with_tools([{'role': 'user', 'content': 'Work'}], tool(work))
    assert 'Real result' in reply and len(log) == calls


def test_agent_binary_is_the_pinned_install_never_a_path_lookalike(tmp_path, monkeypatch):
    # On WSL, PATH spans Windows directories; whatever answers to the name would
    # run with the account's credentials.
    from cascade.providers._antigravity_acp import agent_command
    lookalike = tmp_path / 'bin/agy_acp_server.par'
    lookalike.parent.mkdir()
    lookalike.write_text('')
    lookalike.chmod(0o755)
    monkeypatch.setenv('PATH', str(lookalike.parent))
    monkeypatch.setenv('HOME', str(tmp_path))
    config = ProviderConfig(api_key='', model='')
    with pytest.raises(AcpError, match='acp_command'):
        agent_command(config)
    pinned = tmp_path / '.local/share/cascade/antigravity-acp/1.1.1/agy_acp_server.par'
    pinned.parent.mkdir(parents=True)
    pinned.write_text('')
    assert agent_command(config) == [str(pinned), '--uid=']


def test_interrupted_context_carries_tool_evidence_without_session_pointer():
    from cascade.providers._antigravity_acp import context_text
    text = context_text({'role': 'assistant', 'content': '[cancelled]', 'wire_turn': {
        'format': 'antigravity-acp', 'session_id': 'do-not-include', 'completed': False,
        'messages': [{'type': 'tool', 'name': 'write', 'input': {}, 'output': 'File saved'}]}})
    assert 'File saved' in text
    assert 'do-not-include' not in text


def test_bridge_refuses_a_non_ascii_authorization_header_instead_of_crashing():
    """compare_digest raises TypeError on non-ASCII str; the handler thread
    died and printed a traceback over the TUI rather than answering 403."""
    import http.client
    from cascade.providers._acp_tools import ToolBridge
    bridge = ToolBridge({}).start()
    try:
        host, port = bridge.server.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=5)
        body = b'{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}'
        conn.putrequest('POST', '/mcp')
        conn.putheader('Authorization', 'Bearer caf\xe9'.encode('latin-1'))
        conn.putheader('Content-Length', str(len(body)))
        conn.endheaders(body)
        assert conn.getresponse().status == 403
    finally:
        bridge.close()
