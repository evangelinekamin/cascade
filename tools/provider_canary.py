"""Opt-in, budget-capped live test of the production OpenRouter tool loop.

Run from the project root: PYTHONPATH=. python tools/provider_canary.py
It uses configured credentials, edits only a temporary fixture, and prints no
credentials or native reasoning/signatures. This is compatibility, not a coding
benchmark. Acceptance checks run outside the model's tools.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time

import httpx

from cascade.config import ConfigManager
from cascade.providers.openrouter import OpenRouterProvider
from cascade.swarm.workspace import WorkspaceTools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["google/gemini-3.8-flash", "xiaomi/mimo-v2.5"])
    parser.add_argument("--budget", type=float, default=0.50)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--key-file", type=Path, help="Read a test credential without changing saved configuration")
    args = parser.parse_args()
    config = ConfigManager().get_provider_config("openrouter")
    if args.key_file and config is not None:
        config = replace(config, api_key=args.key_file.read_text().strip())
    if config is None or not config.api_key:
        raise SystemExit("OpenRouter is not configured")
    catalog_response = httpx.get("https://openrouter.ai/api/v1/models", timeout=30)
    catalog_response.raise_for_status()
    catalog = {m["id"]: m for m in catalog_response.json()["data"]}
    remaining = args.budget
    results = []
    for model in args.models:
        price = catalog[model]["pricing"]
        input_rate, output_rate = float(price["prompt"]), float(price["completion"])
        if float(price.get("request", 0)) or not input_rate or not output_rate:
            raise SystemExit("Unsupported pricing for conservative budget reservation")
        provider = OpenRouterProvider(replace(config, model=model, max_tokens=4096,
            fallback_model=None, fallback_provider=None, stream_tool_loop=True,
            provider_preferences={"allow_fallbacks": False}))
        requests = 0
        def reserve(request):
            nonlocal remaining, requests
            if request.url.path.endswith("/chat/completions"):
                payload = json.loads(request.content)
                # UTF-8 bytes upper-bound text tokens; including the whole JSON
                # over-reserves schema overhead too. Reserve every HTTP retry.
                bound = len(request.content) * input_rate + payload["max_tokens"] * output_rate
                if bound > remaining:
                    raise RuntimeError("Canary budget exhausted before request")
                remaining -= bound
                requests += 1
        provider.client.event_hooks.setdefault("request", []).append(reserve)
        started = time.monotonic()
        row = {"model": model, "stream": True, "passed": False}
        costs = []
        try:
            with tempfile.TemporaryDirectory(prefix="cascade-canary-") as directory:
                root = Path(directory)
                (root / "requirements.txt").write_text("The answer is 42. Session marker: cobalt-fern.\n")
                tools = WorkspaceTools(directory).build()
                tools = {k: v for k, v in tools.items() if k in ("read_file", "write_file")}
                prompt = ("Read requirements.txt, then write answer.json containing exactly "
                          'the JSON object {"answer": 42, "marker": "cobalt-fern"}. '
                          "Use the file tools; do not just describe the edit. Finish with one short sentence.")
                history = [{"role": "user", "content": prompt}]
                reply, log = provider.ask_with_tools(history, tools, max_rounds=5)
                costs.append(provider.last_usage.cost if provider.last_usage else None)
                native = json.loads(json.dumps(provider.last_wire_turn))
                first = json.loads((root / "answer.json").read_text())
                assert first == {"answer": 42, "marker": "cobalt-fern"}
                assert native.get("messages"), "Native turn was not captured"
                history.extend([{"role": "assistant", "content": reply, "wire_turn": native},
                    {"role": "user", "content": "What session marker did you read? Reply with only the marker; no tools needed."}])
                second, _ = provider.ask_with_tools(history, tools, max_rounds=2)
                costs.append(provider.last_usage.cost if provider.last_usage else None)
                assert "cobalt-fern" in second
                row.update(passed=True, tool_calls=len(log),
                           native_messages=len(native["messages"]),
                           native_reasoning_present=any(m.get("reasoning_details") for m in native["messages"]))
        except Exception as exc:
            # Avoid printing arbitrary provider error payloads or credentials.
            row["error_type"] = type(exc).__name__
            row["error"] = str(exc).replace(config.api_key, "[redacted]")[:500]
        finally:
            provider.client.close()
        row.update(seconds=round(time.monotonic()-started, 2), requests=requests,
                   reported_cost=sum(c for c in costs if c is not None),
                   all_turn_costs_reported=bool(costs) and all(c is not None for c in costs))
        results.append(row)
        print(json.dumps(row), flush=True)
    report = {"budget": args.budget, "reserved_upper_bound": args.budget-remaining, "results": results}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2)+"\n")
    return 0 if all(row["passed"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
