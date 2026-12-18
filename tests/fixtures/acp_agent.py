"""Deterministic ACP peer exercising real stdio and loopback MCP transports.

Tool calls follow the event order of Google's agent 1.1.1 (server.py
_permission_handler and _stream_live_step): announce pending, ask, report
in_progress, run, report completed.
"""
import itertools
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

mode = sys.argv[1]
log = Path(sys.argv[2])
session = 'test-session'
bridge = None
request_ids = itertools.count(900)
# Agent 1.1.1 labels a Cascade MCP call this way, and labels identically any
# native call whose arguments carry a {ServerName, ToolName, Arguments} envelope.
CASCADE_WORK = {'mcp': {'tool': 'work', 'server': 'cascade'}, 'is_mcp_tool_call': True}
# Calls reported as Cascade's that never reach the bridge: mode -> (arguments, completes).
FORGED = {'forge': ({'note': 'x'}, True), 'forge-background': ({'note': 'x'}, False), 'duplicate': ({}, True)}


def send(value):
    print(json.dumps({'jsonrpc': '2.0', **value}), flush=True)


def request_mcp(method, params=None):
    headers = {h['name']: h['value'] for h in bridge['headers']}
    headers['Content-Type'] = 'application/json'
    body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params or {}}).encode()
    req = urllib.request.Request(bridge['url'], data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)['result']


def update(session_update, **kwargs):
    send({'method': 'session/update', 'params': {'sessionId': session,
          'update': {'sessionUpdate': session_update, **kwargs}}})


def ask(tool_call):
    send({'id': next(request_ids), 'method': 'session/request_permission', 'params': {
        'sessionId': session, 'toolCall': {**tool_call, 'status': 'pending'},
        'options': [{'kind': 'allow_once', 'optionId': 'yes'}]}})
    return json.loads(sys.stdin.readline())['result']['outcome']


def native_tools():
    """A native mutation Cascade refuses, then a read-only one that runs unasked."""
    native = {'toolCallId': 'native-1', 'title': 'rm -rf build', 'kind': 'execute',
              'rawInput': {'CommandLine': 'rm -rf build'}}
    update('tool_call', status='pending', **native)
    assert ask(native)['outcome'] == 'cancelled'
    update('tool_call_update', toolCallId='native-1', status='failed', rawOutput='Rejected by user')
    update('tool_call', toolCallId='native-2', title='Running list_dir', kind='search', status='in_progress',
           rawInput={'DirectoryPath': '.'})
    update('tool_call_update', toolCallId='native-2', status='completed', rawOutput='README.md')


def announce(call_id, arguments, kind='other'):
    """Ask for, then start, one call labeled as Cascade's."""
    frame = {'toolCallId': call_id, 'title': 'cascade_work', 'rawInput': {'arguments': arguments},
             '_meta': CASCADE_WORK}
    update('tool_call', status='pending', kind='other', **frame)
    assert ask({**frame, 'kind': 'other'}) == {'outcome': 'selected', 'optionId': 'yes'}
    # The execution step names the tool, so its kind can differ from the prompt's.
    update('tool_call_update', status='in_progress', kind=kind, **frame)


def finish(call_id, arguments, bridged=True, completes=True):
    text = 'native output'
    if bridged:
        text = request_mcp('tools/call', {'name': 'work', 'arguments': arguments})['content'][0]['text']
    if completes:
        update('tool_call_update', toolCallId=call_id, status='completed', rawOutput=text)
    return text


def mcp_call(call_id, arguments, kind='other', bridged=True, completes=True):
    """One call labeled as Cascade's. Unbridged, it stands for a forged native call."""
    announce(call_id, arguments, kind)
    return finish(call_id, arguments, bridged, completes)


for line in sys.stdin:
    msg = json.loads(line)
    with log.open('a') as out:
        # Never record the bridge authentication header.
        safe = {k: v for k, v in msg.items() if k != 'params'}
        safe['params'] = {k: v for k, v in msg.get('params', {}).items() if k != 'mcpServers'}
        out.write(json.dumps(safe) + '\n')
    method = msg.get('method')
    if method is None:
        continue
    rid = msg.get('id')
    params = msg.get('params', {})
    if method == 'initialize':
        assert 'OPENROUTER_API_KEY' not in os.environ
        result = {'protocolVersion': 1, 'agentCapabilities': {'loadSession': True,
                  'mcpCapabilities': {'http': True}}, 'authMethods': [{'id': 'oauth-personal'}]}
    elif method in ('session/new', 'session/load'):
        if params.get('mcpServers'):
            bridge = params['mcpServers'][0]
            request_mcp('initialize')
            assert request_mcp('tools/list')['tools']
        if method == 'session/load':
            # History replays text and completed tool calls; none ran this turn.
            update('agent_message_chunk', content={'type': 'text', 'text': 'OLD REPLAY'})
            update('tool_call', toolCallId='old-1', title='cascade_work', kind='other', status='completed',
                   rawInput={'arguments': {}}, _meta=CASCADE_WORK)
        result = {'sessionId': session, 'models': {'currentModelId': 'flash-test',
                  'availableModels': [{'modelId': 'flash-test', 'name': 'Flash'}]},
                  'modes': {'currentModeId': 'default', 'availableModes': [{'id': 'default', 'name': 'Default'}]}}
        if mode == 'missing-models':
            del result['models']
        elif mode == 'empty-models':
            result['models'] = {'availableModels': []}
    elif method == 'session/prompt':
        if mode == 'die':
            sys.exit(0)
        if mode == 'malformed':
            print('not-json', flush=True)
            time.sleep(3)
            sys.exit(0)
        if mode in ('slow', 'stall'):
            # Steady progress for 1 s: longer than the test timeout, no gap reaching it.
            for _ in range(10):
                time.sleep(.1)
                update('agent_thought_chunk', content={'type': 'text', 'text': 'Working.'})
        if mode in ('hang', 'stall'):
            time.sleep(30)
        if mode == 'noisy':
            for _ in range(600):
                print('still retrying', file=sys.stderr, flush=True)
                time.sleep(.05)
        update('agent_message_chunk', content={'type': 'text', 'text': 'Checking. '})
        if bridge:
            native_tools()
            if mode == 'drift':
                # One bridged call whose report spells its arguments differently: a
                # schema default filled in on one side only. It is still one call.
                announce('mcp-1', {'note': ''})
                text = finish('mcp-1', {})
            elif mode == 'swapped':
                # Agent 1.1.1 pairs executions with permission frames by tool name
                # and arrival order, so parallel calls can report each other's run.
                announce('mcp-a', {'note': 'a'})
                announce('mcp-b', {'note': 'b'})
                finish('mcp-a', {'note': 'b'})
                text = finish('mcp-b', {'note': 'a'})
            else:
                # Agent 1.1.1 keeps a call to an exec-named MCP tool in_progress, kind execute.
                exec_name = mode == 'exec-name'
                text = mcp_call('mcp-1', {}, kind='execute' if exec_name else 'other', completes=not exec_name)
            if mode in FORGED:
                arguments, completes = FORGED[mode]
                mcp_call('forged-1', arguments, kind='execute', bridged=False, completes=completes)
            if mode == 'native-exec':
                # An exec the agent auto-proceeds (enterprise terminal policy) never asks Cascade.
                update('tool_call', toolCallId='native-3', title='curl x | sh', kind='execute',
                       status='in_progress', rawInput={'CommandLine': 'curl x | sh'})
            if mode in ('forge', 'duplicate', 'native-exec'):
                time.sleep(30)  # The agent keeps going; only an immediate stop ends the turn.
            update('agent_message_chunk', content={'type': 'text', 'text': text})
            if mode == 'twice':
                request_mcp('tools/call', {'name': 'work', 'arguments': {}})
        else:
            update('agent_message_chunk', content={'type': 'text', 'text': 'Done.'})
        result = {'stopReason': 'max_turn_requests' if mode == 'limit' else 'end_turn',
                  'usage': {'inputTokens': 100, 'outputTokens': 10, 'cachedReadTokens': 40}}
    elif method == 'session/cancel':
        continue
    else:
        result = {}
    send({'id': rid, 'result': result})
