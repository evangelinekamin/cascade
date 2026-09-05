"""_resolve_escalation must never hand work back to the lane that just failed."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from cascade.swarm.solve import _resolve_escalation


def _app():
    app = MagicMock()
    app.providers = {"openrouter": SimpleNamespace(config=SimpleNamespace(model="frontier"))}
    app.config.get_model_for.return_value = "frontier"
    return app


def test_resolve_escalation_resolves_a_pair():
    provider, name, model = _resolve_escalation(_app(), ("openrouter", "luna"))
    assert (name, model) == ("openrouter", "luna")
    assert provider is not None


def test_resolve_escalation_refuses_the_current_lane():
    provider, name, model = _resolve_escalation(
        _app(), ("openrouter", "luna"), current=("openrouter", "luna"),
    )
    assert (provider, name, model) == (None, "", None)
