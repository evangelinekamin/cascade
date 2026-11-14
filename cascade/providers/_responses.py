"""Responses transport and Cascade-owned tool execution for OpenAI/Codex.

Only completed response items can execute tools. Encrypted reasoning and call
IDs are replayed verbatim to the same model; portable context is separate.
"""
from __future__ import annotations

import copy
import json

from .base import ToolEvent
from ._image_parts import content_for_openai
from .usage import Usage
from ..context.budget import window_for
from ..tools.executor import ToolExecutor
from ..tools.permissions import permission_context_from_messages

CODEX_URL = "https://chatgpt.com/backend-api/codex/responses"


def payload_ceiling(config):
    """JSON characters a request may carry: the lane's window, the one
    compaction and the history budget read, so the conversation compacts
    before this refuses it."""
    return window_for("openai", config.model, config.context_window) * 4


def input_items(messages, model):
    result = []
    for message in messages:
        wire = message.get("wire_turn") or {}
        if wire.get("model") == model and wire.get("format") == "responses":
            result.extend(copy.deepcopy(wire["messages"]))
            continue
        role = message["role"]
        content = content_for_openai(message)
        if isinstance(content, str):
            content = [{"type": "output_text" if role == "assistant" else "input_text", "text": content}]
        else:
            content = [({"type": "input_image", "image_url": p["image_url"]["url"]}
                        if p["type"] == "image_url" else
                        {"type": "output_text" if role == "assistant" else "input_text", "text": p["text"]})
                       for p in content]
        result.append({"role": role, "content": content})
    return result


def portable_context(items):
    """Readable evidence for other models, never opaque reasoning ciphertext."""
    parts = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            parts.append(f"Called {item.get('name', '')}: {str(item.get('arguments', ''))[:2000]}")
        elif kind == "function_call_output":
            parts.append(f"Tool result: {str(item.get('output', ''))[:4000]}")
        elif kind == "reasoning":
            for part in item.get("summary", []):
                if part.get("text"):
                    parts.append("Reasoning summary: " + part["text"])
        elif kind == "message":
            parts.extend(p["text"] for p in item.get("content", []) if p.get("text"))
    return "\n".join(parts)[-24000:]


def sse_events(response):
    lines = []
    size = 0
    for line in response.iter_lines():
        if not line:
            if lines:
                data = "\n".join(lines)
                lines = []
                size = 0
                if data != "[DONE]":
                    yield json.loads(data)
        elif line.startswith("data:"):
            value = line[5:].lstrip(" ")
            size += len(value)
            if size > 16_000_000:
                raise RuntimeError("Responses stream event exceeds the supported size")
            lines.append(value)
    if lines and "\n".join(lines) != "[DONE]":
        yield json.loads("\n".join(lines))


class ResponsesTurn:
    def __init__(self, provider):
        self.provider = provider
        self.reply = ""
        self.log = []
        self.items = []
        self.start = 0

    def _checkpoint(self, interrupted=False):
        items = copy.deepcopy(self.items[self.start:])
        if interrupted and items:
            answered = {i.get("call_id") for i in items if i.get("type") == "function_call_output"}
            for item in list(items):
                if item.get("type") == "function_call" and item.get("call_id") not in answered:
                    items.append({"type": "function_call_output", "call_id": item["call_id"],
                                  "output": "Not executed: the turn was interrupted."})
            items.append({"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "[Turn interrupted before completion.]"}]})
        self.provider.record_wire_turn(items, format="responses")
        self.provider.last_portable_context = portable_context(items)

    def _headers(self, *, rejected_token=None):
        p = self.provider
        if p._use_codex_oauth:
            token, account = p._credentials.get(p.client, rejected_token=rejected_token)
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                       "Accept": "text/event-stream", "User-Agent": "cascade/native-codex"}
            if account:
                headers["ChatGPT-Account-Id"] = account
            return headers
        return {**p._headers(), "Accept": "text/event-stream"}

    def events(self, messages, tools, system=None, max_rounds=5, on_pending_message=None):
        try:
            yield from self._events(messages, tools, system, max_rounds, on_pending_message)
        except BaseException:
            self._checkpoint(interrupted=True)
            raise

    def _events(self, messages, tools, system=None, max_rounds=5, on_pending_message=None):
        p = self.provider
        p.last_wire_turn = {}
        p.last_portable_context = ""
        p._last_usage = None
        p._last_round_usage = None
        p._last_rounds = 0
        items = input_items(messages, p.config.model)
        start = len(items)
        self.items, self.start = items, start
        executor = ToolExecutor(tools, hook_runner=p.hook_runner, permissions=p.permission_engine,
            permission_context=permission_context_from_messages(messages, provider="openai", model=p.config.model))
        previous_call, repeats = None, 0
        for round_num in range(1, max_rounds + 1):
            p.raise_if_cancelled()
            if on_pending_message:
                pending = on_pending_message()
                if pending:
                    items.append({"role": "user", "content": str(pending)})
            # Elide old tool output without splitting native call/result pairs.
            # Characters, as compaction counts them: ASCII escapes would make
            # each non-ASCII character six and refuse prose long before that.
            budget = payload_ceiling(p.config)
            if len(json.dumps(items, ensure_ascii=False)) > budget:
                for item in items[:-4]:
                    if item.get("type") == "function_call_output" and len(str(item.get("output", ""))) > 1000:
                        item["output"] = "[Earlier tool result elided to fit context; read again if needed.]"
                if len(json.dumps(items, ensure_ascii=False)) > budget:
                    raise RuntimeError("Codex context is full; compact the conversation before continuing")
            payload = {"model": p.config.model, "instructions": system or "You are Cascade's coding assistant.",
                "input": items, "stream": True, "store": False,
                "include": ["reasoning.encrypted_content"],
                "reasoning": {"effort": p.config.reasoning_effort, "summary": "auto"},
                "tools": [{"type": "function", "name": td.name, "description": td.description,
                           "parameters": td.parameters, "strict": False} for td in tools.values()]}
            if p.config.max_tokens and not p._use_codex_oauth:
                payload["max_output_tokens"] = p.config.max_tokens
            url = CODEX_URL if p._use_codex_oauth else p.base_url.rstrip("/") + "/responses"
            completed = None
            finished_items = {}
            streamed = ""
            headers = self._headers()
            for auth_attempt in range(2):
                p.raise_if_cancelled()
                try:
                    with p.client.stream("POST", url, headers=headers, json=payload) as response:
                        if response.status_code == 401 and p._use_codex_oauth and auth_attempt == 0:
                            response.read()
                            headers = self._headers(rejected_token=headers["Authorization"][7:])
                            continue
                        if response.status_code >= 400:
                            response.read()
                            hint = {401: "sign in again with cascade-cli login openai",
                                    403: "this account is not permitted to use the requested model",
                                    429: "the account is rate-limited or its usage allowance is exhausted"}.get(
                                        response.status_code, "check model access and request configuration")
                            raise RuntimeError(f"OpenAI Responses returned HTTP {response.status_code}; {hint}")
                        with p.cancellation_callback(response.close):
                            for event in sse_events(response):
                                p.raise_if_cancelled()
                                kind = event.get("type", "")
                                if kind == "response.output_text.delta":
                                    delta = event.get("delta", "")
                                    streamed += delta
                                    yield ToolEvent("text_delta", "", round_num, max_rounds, text=delta)
                                elif kind == "response.reasoning_summary_text.delta":
                                    p._last_activity = "reasoning"
                                elif kind == "response.output_item.added" and event.get("item", {}).get("type") == "function_call":
                                    yield ToolEvent("tool_pending", event["item"].get("name", ""), round_num, max_rounds)
                                elif kind == "response.output_item.done":
                                    finished_items[event["output_index"]] = event["item"]
                                elif kind == "response.completed":
                                    completed = event["response"]
                                    break
                                elif kind in ("error", "response.failed", "response.incomplete"):
                                    raise RuntimeError(f"OpenAI Responses ended with {kind}; incomplete tools were not executed")
                    break
                except Exception:
                    p.raise_if_cancelled()
                    raise
            if completed is None or completed.get("status", "completed") != "completed":
                raise RuntimeError("OpenAI Responses stream ended before completion; incomplete tools were not executed")
            output = completed.get("output") or [finished_items[i] for i in sorted(finished_items)]
            if not output and not streamed:
                raise RuntimeError("OpenAI Responses completed without a message or tool call")
            raw = completed.get("usage") or {}
            usage = Usage.from_openai({**raw, "prompt_tokens_details": raw.get("input_tokens_details", {})})
            p._last_round_usage = usage
            p._last_usage = usage if p._last_usage is None else p._last_usage.add(usage)
            p._last_rounds = round_num
            items.extend(copy.deepcopy(output))
            text = "".join(part.get("text", "") for item in output if item.get("type") == "message"
                           for part in item.get("content", []) if part.get("type") in ("output_text", "text"))
            if text and not streamed:
                yield ToolEvent("text_delta", "", round_num, max_rounds, text=text)
            calls = [item for item in output if item.get("type") == "function_call"]
            if not calls:
                self.reply = text or streamed
                p.record_wire_turn(items[start:], format="responses")
                p.last_portable_context = portable_context(items[start:])
                return
            for call in calls:
                p.raise_if_cancelled()
                name, call_id = call.get("name", ""), call.get("call_id")
                if not call_id:
                    raise RuntimeError("Responses tool call has no call_id")
                signature = (name, call.get("arguments", ""))
                repeats = repeats + 1 if signature == previous_call else 1
                previous_call = signature
                if repeats >= 4:
                    raise RuntimeError("Codex repeated the same tool call four times; stopped the loop")
                try:
                    arguments = json.loads(call.get("arguments", "{}"))
                except (TypeError, ValueError):
                    arguments = None
                yield ToolEvent("tool_start", name, round_num, max_rounds,
                                tool_input=arguments if isinstance(arguments, dict) else {})
                result = executor.execute(name, arguments)
                self.log.append({"tool": name, "input": arguments, "output": result})
                items.append({"type": "function_call_output", "call_id": call_id, "output": result})
                p.raise_if_cancelled()
                yield ToolEvent("tool_done", name, round_num, max_rounds,
                                tool_input=arguments if isinstance(arguments, dict) else {}, tool_output=result)
            # Save each fully paired checkpoint, including tool side effects.
            p.record_wire_turn(items[start:], format="responses")
            p.last_portable_context = portable_context(items[start:])
        raise RuntimeError(f"Codex reached its {max_rounds}-round limit; work is incomplete")
