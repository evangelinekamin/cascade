"""Per-model behavioral settings for the tool-calling loop.

One seam that adapts the loop to a model's known quirks -- the pattern every
mature cheap-model harness (aider's ModelSettings, opencode's per-model
temperature table, Roo's provider settings) relies on. Cheap open models need
different handling from frontier ones: coding-appropriate sampling, and runtime
enforcement that a text-only "I'll now edit..." round is not the end of the turn.

Matched by case-insensitive substring of the model id, most specific first;
models with no entry get the neutral default (nothing overridden).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSettings:
    """How the tool loop should treat a given model.

    ``temperature`` overrides the provider default when set (cheap coders are far
    more reliable at low sampling for tool use). ``nudge_on_narration`` bounces a
    text-only round back at models prone to narrating a plan instead of calling
    their tools. ``reasoning`` is the OpenRouter reasoning payload to send for a
    model that supports it (e.g. ``{"effort": "medium"}``), so it thinks between
    tool calls rather than blindly chaining them; ``None`` sends nothing.

    ``reasoning`` is gated per-model on purpose. With ``require_parameters`` set
    (as the live config does), sending it to a model whose endpoints do not
    support reasoning would filter out every endpoint -- exactly the trap the
    temperature omission already avoids -- so only models known to support it
    carry an entry.
    """

    temperature: float | None = None
    nudge_on_narration: bool = False
    reasoning: dict | None = None


_NEUTRAL = ModelSettings()

# Substring -> settings, checked in order (put more specific ids first if needed).
# Temperatures are the vendor's tool-use / coding recommendations (DeepSeek 0.0
# for coding; Moonshot ~0.6 for Kimi tool use; Qwen 0.55) rather than their
# creative defaults, which raise the prose-instead-of-tool-call prior.
_REGISTRY: tuple[tuple[str, ModelSettings], ...] = (
    # GPT-5 lanes reason between tool calls instead of chaining blindly. Low
    # effort, deliberately: it still thinks over each tool result but keeps the
    # per-round reasoning-token cost modest -- raise to "medium"/"high" per lane
    # if a harder job wants it. Confirmed accepted on the live GPT-5.6 hosts with
    # require_parameters on. The router does not run through the tool loop, so
    # its fast classify is unaffected.
    ("gpt-5", ModelSettings(reasoning={"effort": "low"})),
    ("deepseek", ModelSettings(temperature=0.0, nudge_on_narration=True)),
    ("kimi", ModelSettings(temperature=0.6, nudge_on_narration=True)),
    ("glm", ModelSettings(temperature=0.6, nudge_on_narration=True)),
    ("minimax", ModelSettings(temperature=0.6, nudge_on_narration=True)),
    ("qwen", ModelSettings(temperature=0.55, nudge_on_narration=True)),
    ("mimo", ModelSettings(nudge_on_narration=True)),
    ("mercury", ModelSettings(nudge_on_narration=True)),
    ("gpt-oss", ModelSettings(nudge_on_narration=True)),
)


def settings_for(model: str) -> ModelSettings:
    """The settings for *model*, or the neutral default when none match."""
    model_id = (model or "").lower()
    for needle, settings in _REGISTRY:
        if needle in model_id:
            return settings
    return _NEUTRAL
