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
ROUTER_MODEL = "openai/gpt-oss-120b"
RECON_MODEL = "openai/gpt-oss-120b"
