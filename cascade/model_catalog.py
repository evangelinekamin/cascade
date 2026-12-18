"""Model choices for configured Cascade providers."""

from dataclasses import dataclass

from .providers._model_catalog import model_pairs


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    model: str
    label: str
    source: str


def configured_models(provider, bound_models: list[str]) -> list[tuple[str, str, str]]:
    """Include local choices immediately, even when discovery is offline."""
    config = provider.config
    return [
        *((model, label, "configured") for model, label in model_pairs(
            [config.model, *bound_models, getattr(config, "fallback_model", None)],
        )),
        *((model, label, "configured") for model, label in model_pairs(getattr(config, "models", None))),
        *((model, label, "cached") for model, label in model_pairs(
            getattr(provider, "last_acp_models", None), id_key="modelId",
        )),
    ]


def discover_models(provider) -> list[tuple[str, str]]:
    """Read current choices from the provider's metadata interface."""
    if getattr(provider.config, "discover_models", True) is False:
        return []
    discovery = getattr(provider, "model_choices", None)
    if not callable(discovery):
        return []
    rows = discovery()
    if not isinstance(rows, list):
        return []
    return model_pairs([
        {"id": item[0], "name": item[1]}
        for item in rows
        if isinstance(item, (list, tuple)) and len(item) == 2
    ])
