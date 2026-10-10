"""Deterministic ACP peer exercising real stdio and loopback MCP transports."""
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


def send(value):
    print(json.dumps({'jsonrpc': '2.0', **value}), flush=True)


def request_mcp(method, params=None):
    headers = {h['name']: h['value'] for h in bridge['headers']}
    headers['Content-Type'] = 'application/json'
    body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params or {}}).encode()
    req = urllib.request.Request(bridge['url'], data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)['result']


def update(kind, **kwargs):
    send({'method': 'session/update', 'params': {'sessionId': session,
          'update': {'sessionUpdate': kind, **kwargs}}})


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
            update('agent_message_chunk', content={'type': 'text', 'text': 'OLD REPLAY'})
        result = {'sessionId': session, 'models': {'currentModelId': 'flash-test',
                  'availableModels': [{'modelId': 'flash-test', 'name': 'Flash'}]},
                  'modes': {'currentModeId': 'default', 'availableModes': [{'id': 'default', 'name': 'Default'}]}}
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
            permission_id = 900
            send({'id': permission_id, 'method': 'session/request_permission', 'params': {
                'sessionId': session, 'toolCall': {'title': 'Native mutation', 'kind': 'execute'},
                'options': [{'kind': 'allow_once', 'optionId': 'yes'}]}})
            response = json.loads(sys.stdin.readline())
            assert response['result']['outcome']['outcome'] == 'cancelled'
            send({'id': 901, 'method': 'session/request_permission', 'params': {
                'sessionId': session,
                'toolCall': {'_meta': {'mcp': {'server': 'cascade', 'tool': 'work'}}},
                'options': [{'kind': 'allow_once', 'optionId': 'yes'}]}})
            response = json.loads(sys.stdin.readline())
            assert response['result']['outcome'] == {'outcome': 'selected', 'optionId': 'yes'}
            value = request_mcp('tools/call', {'name': 'work', 'arguments': {}})
            update('agent_message_chunk', content={'type': 'text', 'text': value['content'][0]['text']})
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
