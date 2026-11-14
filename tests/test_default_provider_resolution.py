"""Default-provider resolution never points at an absent lane.

``config.get_default_provider()`` can name a provider that is disabled or simply
not built this session (a stale ``defaults.provider: gemini`` while gemini is
off). Returning that name makes every caller that trusts the default -- notably
``run_automatic(provider=None)`` -- raise on the next ``get_provider``.
``CascadeCore.default_provider_name`` validates against the live provider set and
falls back to an available one instead.
"""

from types import SimpleNamespace

from cascade.cli import CascadeCore


def _core_with(providers, default):
    core = CascadeCore()
    core.providers = {name: SimpleNamespace(name=name) for name in providers}
    core.config.data.setdefault("defaults", {})["provider"] = default
    return core


def test_absent_default_falls_back_to_an_available_provider():
    core = _core_with(["openrouter", "openai"], default="gemini")

    resolved = core.default_provider_name()

    assert resolved in core.providers
    assert resolved != "gemini"


def test_present_default_is_returned_unchanged():
    core = _core_with(["openrouter", "openai"], default="openai")

    assert core.default_provider_name() == "openai"


def test_get_provider_none_uses_resilient_default():
    core = _core_with(["openrouter", "openai"], default="gemini")

    # get_provider(None) trusts the default; with the old resolver it would raise
    # ClickException for the absent gemini. It must now hand back a live provider.
    prov = core.get_provider(None)

    assert prov is core.providers[core.default_provider_name()]


def test_no_providers_returns_configured_name_so_the_error_still_surfaces():
    core = _core_with([], default="gemini")

    # Nothing is live: that is a genuine misconfiguration, so the configured
    # name is returned unchanged (and get_provider then raises, as before).
    assert core.default_provider_name() == "gemini"
