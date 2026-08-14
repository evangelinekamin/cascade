"""Every default model name in Cascade, in one place.

Swap a model here and every consumer follows: the mode bindings, the
generated default config, CLI-credential auto-enable, the setup flow, and
orchestration routing. A live install overrides any of these per user in
~/.config/cascade/config.yaml; this module only defines what ships.
"""

from __future__ import annotations


# Frontier model per provider -- what a provider runs unless a mode or the
# user's config says otherwise.
DEFAULT_MODELS: dict[str, str] = {
    "claude": "claude-opus-5",
    "openai": "gpt-5.6-terra",
    "openrouter": "z-ai/glm-5.2",
    "gemini": "gemini-3.1-pro-preview",
    "kimi": "kimi-k3",
    "local": "qwen36",
    "glm": "pipenetwork/GLM-5.2-MLX-8bit",
    # Self-hosted DeepSeek on a mesh endpoint; openrouter runs the same model
    # as its latency fallback (see LATENCY_FALLBACKS).
    "deepseek": "deepseek-v4-flash-ga-0731-dspark-abliterated-32-32",
}

# Speed tier (/fast, /ultrafast). Never /solve's builder -- see get_bulk_model.
FAST_MODELS: dict[str, str] = {
    "claude": "claude-sonnet-5",
    "gemini": "gemini-3-flash-preview",
    "openrouter": "stepfun/step-3.7-flash",
}

# Same-provider fallback when the primary model errors.
FALLBACK_MODELS: dict[str, str] = {
    "openrouter": "minimax/minimax-m2.5",
}

# Cross-provider handoff when a /solve run keeps failing. Escalation must
# reach a genuinely STRONGER model: with openrouter itself now running GLM
# 5.2, the old "glm" target pointed at the same model in 8-bit with a 32K
# window -- a downgrade dressed as an escalation.
ESCALATION_TARGETS: dict[str, str] = {
    "openrouter": "claude",
    "deepseek": "glm",
}

# Transport-level fallback: when the primary endpoint has produced NOTHING
# (connection refused, or no first token within its deadline), the request
# reruns on this provider. Distinct from escalation, which is about model
# strength after a verified failure.
LATENCY_FALLBACKS: dict[str, str] = {
    "deepseek": "openrouter",
}

# Mode -> provider/model bindings. Data, not literals: user-configurable via
# the config's `modes:` section and the per-mode /model picker.
MODE_BINDINGS: dict[str, dict[str, str]] = {
    "design": {"provider": "kimi", "model": DEFAULT_MODELS["kimi"]},
    "plan": {"provider": "claude", "model": DEFAULT_MODELS["claude"]},
    "build": {"provider": "openrouter", "model": DEFAULT_MODELS["openrouter"]},
    "test": {"provider": "openrouter", "model": "openai/gpt-5.6-terra-pro"},
}

# Orchestration lanes: the per-prompt route classifier and the recon scout.
# Two knobs, not one -- the workloads only look alike. The router makes a single
# non-streaming call with no tools and a ~600-token input, so it needs
# `structured_outputs` and low tail latency and costs nothing whatever it runs.
# Recon drives a read-only tool loop for up to `recon_max_rounds`, re-sending a
# growing transcript each round, so it needs `tools`, a real usable window, and
# a cheap cache read.
#
# Both were `openai/gpt-oss-120b`, which measured badly at each: 71% router
# accuracy with 8/47 misroutes across capability classes, and 38% recon
# completion over 39 trials. Its recon failure is an empty stop -- valid tool
# calls, then `finish_reason: stop` with null content -- reproduced outside
# Cascade on all six hosts and at three temperatures, so it is the model, not
# our loop.
ROUTER_MODEL = "openai/gpt-5.6-luna-pro"
RECON_MODEL = "openai/gpt-5.6-luna-pro"


# Vision-capable model families. A model whose id contains one of these tags
# can accept image inputs; everything else (deepseek, local qwen, kimi, glm,
# gpt-oss) is treated as text-only. An allowlist, not a denylist: sending an
# image to a text-only model wastes tokens or errors, so the default when a
# family is unconfirmed is OFF. glm/kimi are deliberately excluded until their
# current chat models are confirmed multimodal.
VISION_MODEL_TAGS: tuple[str, ...] = (
    "claude",   # every modern Claude (opus/sonnet/fable) is multimodal
    "gpt-5",    # gpt-5.x terra/luna families
    "gemini",   # gemini 3.x pro/flash
)


def model_supports_vision(model: str) -> bool:
    """True when *model* names a known vision-capable family (substring match)."""
    if not model:
        return False
    lowered = model.lower()
    return any(tag in lowered for tag in VISION_MODEL_TAGS)


def lane_supports_vision(provider_obj) -> bool:
    """True when this live provider lane can actually deliver an image.

    Two ways a lane cannot: the model is text-only (see model_supports_vision),
    or the lane proxies through a subscription CLI (``claude -p`` / ``gemini
    -p`` / codex), which flattens the whole turn to a text prompt and silently
    drops any attached image. Duck-typed so it needs no provider import.
    """
    if provider_obj is None:
        return False
    if getattr(provider_obj, "_use_cli_proxy", False):
        return False
    model = getattr(getattr(provider_obj, "config", None), "model", "") or ""
    return model_supports_vision(model)
