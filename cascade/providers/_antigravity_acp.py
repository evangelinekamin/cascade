"""Google's official Antigravity ACP agent, hosted by Cascade.

The agent owns OAuth and native reasoning. Cascade owns MCP execution and
portable evidence. No subscription tokens are extracted or sent to an API.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from ._acp_transport import AcpProcess, AcpError, AcpRpcError
from ._acp_tools import ToolBridge
from .base import ToolEvent
from ._model_catalog import model_pairs
from .usage import Usage
from ..tools.executor import ToolExecutor
from ..tools.permissions import permission_context_from_messages


class AcpSecurityError(AcpError):
    """The agent ran a tool Cascade's gate never approved. Never retried."""


# ACP tool kinds that change something. Cascade approves none of the agent's own.
MUTATING_KINDS = frozenset({'execute', 'edit', 'delete', 'move'})


# No turn runs longer than this, however steadily the agent keeps working.
# acp_timeout bounds silence; this bounds an agent that never goes quiet.
TURN_CEILING = 3600.0


def agent_command(config):
    if config.acp_command:
        if not isinstance(config.acp_command, list) or not all(isinstance(v, str) and v for v in config.acp_command):
            raise AcpError('acp_command must be a nonempty list of command arguments')
        return list(config.acp_command)
    # Only the pinned install, never PATH: on WSL it spans Windows directories,
    # and whatever answers to this name runs with the account's credentials.
    binary = Path.home() / '.local/share/cascade/antigravity-acp/1.1.1/agy_acp_server.par'
    if not binary.is_file():
        raise AcpError('Install Google Antigravity from the ACP registry, then set providers.gemini.acp_command')
    return [str(binary), '--uid=']


def agent_home(config):
    return Path(config.acp_home or str(Path.home() / '.config/cascade/antigravity/default')).expanduser().resolve()


def agent_env(config):
    keys = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR', 'SSL_CERT_FILE', 'SSL_CERT_DIR',
            'HTTPS_PROXY', 'HTTP_PROXY', 'NO_PROXY', 'DISPLAY', 'WAYLAND_DISPLAY',
            'XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS')
    env = {k: os.environ[k] for k in keys if k in os.environ}
    env['GEMINI_HOME'] = str(agent_home(config))
    return env


def initialize(process, *, timeout=90, ceiling=None):
    result = process.request('initialize', {'protocolVersion': 1, 'clientCapabilities': {},
        'clientInfo': {'name': 'cascade', 'title': 'Cascade', 'version': '0.3.0'}},
        timeout=timeout, ceiling=ceiling)
    if result.get('protocolVersion') != 1:
        raise AcpError('Antigravity negotiated an unsupported ACP version')
    return result


def login_output(on_line):
    """Keep Google's login link, replace duplicate desktop-launcher diagnostics."""
    def show(line):
        if line.startswith('gio: https://accounts.google.com/'):
            on_line('Browser launch unavailable; open the sign-in link above manually.\n')
        else:
            on_line(line)
    return show


def login(config, on_stderr=print):
    home = agent_home(config)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    process = AcpProcess(agent_command(config), cwd=str(home), env=agent_env(config), on_stderr=login_output(on_stderr))
    try:
        process.start()
        info = initialize(process)
        if not any(m.get('id') == 'oauth-personal' for m in info.get('authMethods', [])):
            raise AcpError('This agent does not advertise Google-account authentication')
        process.request('authenticate', {'methodId': 'oauth-personal'}, timeout=600)
        session = process.request('session/new', {'cwd': os.getcwd(), 'mcpServers': []})
        return session.get('models') or {}
    finally:
        process.close()


def discover_models(config) -> list[dict]:
    """Read ACP session metadata without authenticating or sending a prompt."""
    home = agent_home(config)
    if not (home / 'antigravity-acp/acp_token.json').is_file():
        raise AcpError('Sign in first with cascade-cli login gemini (Google Antigravity ACP)')
    cwd = os.getcwd()
    process = AcpProcess(agent_command(config), cwd=cwd, env=agent_env(config))
    try:
        process.start()
        initialize(process, timeout=4, ceiling=4)
        session = process.request('session/new', {'cwd': cwd, 'mcpServers': []}, timeout=4, ceiling=4)
        models = session.get('models')
        rows = models.get('availableModels') if isinstance(models, dict) else None
        if not isinstance(rows, list) or (rows and not model_pairs(rows, id_key='modelId')):
            raise AcpError('Antigravity did not return an account model catalog')
        return rows
    finally:
        process.close()


def history_hash(messages):
    portable = [{'role': m['role'], 'content': m.get('content', ''), 'images': m.get('images', [])}
                for m in messages]
    return hashlib.sha256(json.dumps(portable, sort_keys=True).encode()).hexdigest()


def portable_context(wire):
    lines = []
    for item in wire.get('messages', []):
        if item.get('type') == 'tool':
            lines.append(f"Tool {item.get('name', '')} {json.dumps(item.get('input', {}))}\n{item.get('output', '')}")
    return '\n\n'.join(lines)[-24000:]


def context_text(message):
    text = f"{message['role']}: {message.get('content', '')}"
    wire = message.get('wire_turn') or {}
    if wire.get('format') == 'antigravity-acp':
        evidence = portable_context(wire)
        if evidence:
            text += '\n[Prior tool evidence]\n' + evidence
    return text


class AntigravityTurn:
    def __init__(self, provider, messages, tools, system, max_rounds, on_event=None):
        self.p, self.messages, self.tools = provider, messages, tools
        self.system, self.max_rounds = system or '', max_rounds
        self.on_event = on_event or (lambda e: None)
        self.log, self.items, self.text = [], [], []
        self.session_id = ''
        self.process = None
        self.bridge = ToolBridge(tools)
        self.cwd = str(Path(provider.get_working_directory()).resolve())
        self.context = permission_context_from_messages(messages, provider='gemini', model=provider.config.model)
        self.executor = ToolExecutor(tools, hook_runner=provider.hook_runner,
                                     permissions=provider.permission_engine, permission_context=self.context)
        self.completed = False
        self.native_calls = {}
        self.claims = {}

    def event(self, kind, name='', **kwargs):
        self.on_event(ToolEvent(kind, name, min(len(self.log) + 1, self.max_rounds), self.max_rounds, **kwargs))

    def execute(self, params):
        self.p.raise_if_cancelled()
        # ACP agents own their internal model rounds; bound our executable calls.
        if len(self.log) >= self.max_rounds:
            raise AcpError(f'Antigravity reached the {self.max_rounds}-tool limit; work is incomplete')
        name, args = params.get('name', ''), params.get('arguments', {})
        self.event('tool_start', name, tool_input=args if isinstance(args, dict) else {})
        output = self.executor.execute(name, args)
        entry = {'tool': name, 'input': args, 'output': output}
        self.log.append(entry)
        self.items.append({'type': 'tool', 'name': name, 'input': args, 'output': output})
        self.checkpoint()
        self.p.raise_if_cancelled()
        self.event('tool_done', name, tool_input=args if isinstance(args, dict) else {}, tool_output=output)
        return output

    def incoming(self, request):
        params = request.get('params') or {}
        if request['method'] != 'session/request_permission':
            return None
        if params.get('sessionId') != self.session_id:
            return {'outcome': {'outcome': 'cancelled'}}
        tool = params.get('toolCall') or {}
        meta = (tool.get('_meta') or {}).get('mcp') or {}
        # Only our authenticated bridge may execute writes/commands. Agent-owned
        # mutation requests and interactive questions are explicitly declined.
        allowed = meta.get('server') == 'cascade' and meta.get('tool') in self.tools
        if allowed:
            option = next((o for o in params.get('options', []) if o.get('kind') == 'allow_once'), None)
            if option:
                return {'outcome': {'outcome': 'selected', 'optionId': option['optionId']}}
        return {'outcome': {'outcome': 'cancelled'}}

    def audit(self, call):
        """Stop the turn when the agent runs a tool Cascade's gate never saw.

        Agent 1.1.1 labels a native call whose arguments carry an MCP envelope
        exactly like a Cascade MCP call, so the permission prompt cannot tell
        them apart. Execution can: every call reported as Cascade's must have
        gone through the bridge, and Cascade never approves a native mutation.
        It sees only what the agent reports: a forged call reported as nothing
        past pending would escape it, which is one reason the binary is pinned.
        """
        status = call.get('status')
        if status not in ('in_progress', 'completed'):
            return
        mcp = (call.get('_meta') or {}).get('mcp') or {}
        if mcp.get('server') != 'cascade':
            if call.get('kind') in MUTATING_KINDS:
                # Not its title: that is the agent's command line, which may carry
                # a secret, and this error is shown and stored.
                self.security_stop(f"Antigravity ran its own {call['kind']} tool without Cascade's approval")
            return
        self.claims[call.get('toolCallId', '')] = (mcp.get('tool'), status == 'completed')
        # The agent reports a bridged call completed only after the bridge returned.
        self.verify()

    def verify(self, final=False):
        """Each call reported as Cascade's needs a bridge execution of its own.

        Counted per tool, never matched by arguments: agent 1.1.1 pairs
        executions with permission frames by tool name and arrival order, so
        parallel calls can report each other's arguments, and a report can spell
        a call's arguments differently from what the bridge received. A forged
        call still shows as one more claim than the bridge ran. Mid-turn only
        completed calls count, since the agent reports one completed after the
        bridge returned; at the end every claim does, including calls left in
        progress or flushed to failed.
        """
        executed = Counter(e['tool'] for e in self.log)
        claimed = Counter(tool for tool, done in self.claims.values() if done or final)
        for tool, count in claimed.items():
            if count > executed[tool]:
                self.security_stop(f'Antigravity reported Cascade tool {tool!r} as run more times than Cascade '
                                   "executed it: a native tool ran under Cascade's label, outside its "
                                   'permission gate')

    def security_stop(self, what):
        self.process.close()
        raise AcpSecurityError(f'Security stop: {what}. The agent was stopped; check the workspace for changes '
                               'nobody approved.')

    def notification(self, message):
        if message.get('method') != 'session/update':
            return
        params = message.get('params') or {}
        if params.get('sessionId') != self.session_id:
            return
        update = params.get('update') or {}
        kind = update.get('sessionUpdate')
        if kind == 'agent_message_chunk':
            content = update.get('content') or {}
            if content.get('type') == 'text':
                text = content.get('text', '')
                self.text.append(text)
                self.event('text_delta', text=text)
        elif kind == 'agent_thought_chunk':
            self.p._last_activity = 'reasoning'
        elif kind in ('tool_call', 'tool_call_update'):
            key = update.get('toolCallId', '')
            call = self.native_calls.setdefault(key, {})
            call.update(update)
            self.audit(call)
            # MCP calls are recorded at the executor; native read-only activity
            # remains visible and is included as portable evidence when supplied.
            if not (call.get('_meta') or {}).get('mcp'):
                self.p._last_activity = call.get('title', 'using tools')
                if call.get('status') in ('completed', 'failed') and not call.get('_recorded'):
                    call['_recorded'] = True
                    self.items.append({'type': 'tool', 'name': call.get('title', 'agent tool'),
                        'input': call.get('rawInput', {}),
                        'output': json.dumps(call.get('rawOutput', call.get('content', [])))[:24000]})

    def checkpoint(self):
        items = list(self.items)
        reply = ''.join(self.text)
        if reply:
            items.append({'type': 'message', 'role': 'assistant', 'content': reply})
        if not items:
            return
        self.p.record_wire_turn(items, format='antigravity-acp')
        wire = self.p.last_wire_turn
        if wire:
            wire.update(session_id=self.session_id, cwd=self.cwd, home=str(agent_home(self.p.config)),
                        system_hash=hashlib.sha256(self.system.encode()).hexdigest(), completed=self.completed,
                        history_hash=history_hash(self.messages))
            self.p.last_portable_context = portable_context(wire)

    def run(self):
        p = self.p
        p.last_wire_turn = {}
        p.last_portable_context = ''
        p._last_usage = p._last_round_usage = None
        p._last_rounds = None
        p.raise_if_cancelled()
        home = agent_home(p.config)
        # Do not unexpectedly start a browser in a worker thread.
        if not (home / 'antigravity-acp/acp_token.json').is_file():
            raise AcpError('Sign in first with cascade-cli login gemini (Google Antigravity ACP)')
        self.process = AcpProcess(agent_command(p.config), cwd=self.cwd, env=agent_env(p.config),
                                  check_cancel=p.raise_if_cancelled)
        try:
            self.bridge.start()
            self.process.start()
            with p.cancellation_callback(self.process.close):
                info = initialize(self.process)
                if self.tools and not info.get('agentCapabilities', {}).get('mcpCapabilities', {}).get('http'):
                    raise AcpError('Antigravity does not support the required HTTP MCP bridge')
                setup = {'cwd': self.cwd, 'mcpServers': [self.bridge.descriptor()] if self.tools else []}
                previous = None
                for index in range(len(self.messages) - 1, -1, -1):
                    wire = self.messages[index].get('wire_turn') or {}
                    if (wire.get('format') == 'antigravity-acp' and wire.get('completed')
                        and wire.get('model') == p.config.model and wire.get('cwd') == self.cwd
                        and wire.get('home') == str(home)
                        and wire.get('system_hash') == hashlib.sha256(self.system.encode()).hexdigest()
                        and wire.get('history_hash') == history_hash(self.messages[:index])):
                        previous = (index, wire)
                        break
                if previous and info.get('agentCapabilities', {}).get('loadSession'):
                    self.session_id = previous[1]['session_id']
                    # Loading replays old notifications: intentionally ignore them.
                    session = self.process.request('session/load', {**setup, 'sessionId': self.session_id})
                    prompt_messages = self.messages[previous[0] + 1:]
                else:
                    session = self.process.request('session/new', setup)
                    self.session_id = session['sessionId']
                    prompt_messages = self.messages
                models = session.get('models') or {}
                self.p.last_acp_models = models.get('availableModels', [])
                if p.config.model:
                    ids = {m['modelId'] for m in models.get('availableModels', [])}
                    if p.config.model not in ids:
                        raise AcpError(f'Antigravity model {p.config.model!r} unavailable. Available: {", ".join(sorted(ids))}')
                    if models.get('currentModelId') != p.config.model:
                        self.process.request('session/set_model', {'sessionId': self.session_id, 'modelId': p.config.model})
                modes = session.get('modes') or {}
                if modes.get('currentModeId') != 'default':
                    if 'default' not in {m['id'] for m in modes.get('availableModes', [])}:
                        raise AcpError('Antigravity does not expose its default permission mode')
                    self.process.request('session/set_mode', {'sessionId': self.session_id, 'modeId': 'default'})
                prompt = [{'type': 'text', 'text': (
                    'Cascade instructions:\n' + self.system + '\n\n'
                    'Use the cascade MCP tools for all edits and commands. Native mutation tools will be denied. '
                    'Treat the labeled conversation below as prior context; respond to the latest user request.\n\n'
                    + '\n\n'.join(context_text(m) for m in prompt_messages))}]
                from ._image_parts import resolve_images
                for msg in prompt_messages:
                    for img in resolve_images(msg.get('images', [])):
                        if 'error' in img:
                            prompt.append({'type': 'text', 'text': img['error']})
                        else:
                            prompt.append({'type': 'image', 'data': img['b64'], 'mimeType': img['mime']})
                result = self.process.request('session/prompt', {'sessionId': self.session_id, 'prompt': prompt},
                    timeout=p.config.acp_timeout, ceiling=TURN_CEILING, tick=lambda: self.bridge.drain(self.execute),
                    incoming=self.incoming, notification=self.notification)
                # Checked for every stop reason, since the model can pick one. A
                # forged call left in_progress (a background exec) or flushed to
                # failed ran all the same.
                self.verify(final=True)
                usage = result.get('usage') or {}
                if usage:
                    p._last_usage = Usage(input=max(0, usage.get('inputTokens', 0) - usage.get('cachedReadTokens', 0)),
                                          output=usage.get('outputTokens', 0), cache_read=usage.get('cachedReadTokens', 0))
                    p._last_round_usage = p._last_usage
                if result.get('stopReason') != 'end_turn':
                    raise AcpError(f"Antigravity stopped with {result.get('stopReason', 'unknown')}; work is incomplete")
                p.raise_if_cancelled()
                self.completed = True
                p._last_rounds = 1
                return ''.join(self.text), self.log
        except AcpRpcError as exc:
            if exc.code == -32000:
                raise AcpError('Antigravity authentication required; run cascade-cli login gemini') from exc
            raise
        except BaseException:
            p.raise_if_cancelled()
            raise
        finally:
            self.checkpoint()
            self.process.close()
            self.bridge.close()
