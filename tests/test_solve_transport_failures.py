"""A provider blowing up mid-iteration is a failed ITERATION, not a dead task.

Before this, an exception from ``run_agent_in_worktree`` escaped the verify loop
entirely, so the run's retry and escalation budget was never spent: one flaky
502 killed a task that a second attempt on the escalation model would have
finished. These tests pin the retry-and-escalate behaviour, and the cap that
stops a genuinely dead endpoint from burning every retry.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from cascade.swarm import solve as solve_mod
from cascade.swarm.budget import budget_for
from cascade.swarm.solve import run_verified_task


def _prov(model="bulk-x"):
    prov = MagicMock()
    prov.config = SimpleNamespace(model=model)
    prov.last_usage = None
    prov.last_cost = None
    prov.last_rounds = None
    return prov


def _patch(monkeypatch, agent, test_results=None):
    monkeypatch.setattr(solve_mod, "run_agent_in_worktree", agent)
    monkeypatch.setattr(solve_mod, "_preflight_gate", lambda *a, **k: None)
    monkeypatch.setattr(solve_mod, "_snapshot_test_files", lambda path: {})
    monkeypatch.setattr(solve_mod, "_establish_guardrail_baseline", lambda path: None)
    results = iter(test_results or [("ok", 0)] * 8)
    monkeypatch.setattr(solve_mod, "_run_tests_in", lambda *a, **k: next(results))


def test_transport_failure_retries_on_the_escalation_model(monkeypatch):
    calls: list[str] = []

    def agent(provider, prompt, path, **kwargs):
        calls.append(provider.config.model)
        if len(calls) == 1:
            raise RuntimeError("upstream 502")
        return "edited"

    _patch(monkeypatch, agent, [("ok", 0)])

    result, models, _providers, _tok, _cost = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
        max_iterations=3, escalate_after=1,
    )

    assert result.passed is True
    assert result.iterations == 2
    assert models == ["bulk-x", "frontier-x"]
    # the failed iteration is recorded, with the provider error as its feedback
    assert result.attempts[0].passed is False
    assert "upstream 502" in result.attempts[0].test_output


def test_consecutive_transport_failures_abort_with_the_error_preserved(monkeypatch):
    # Deliberately a retryable 502: a FATAL error (dead key, session limit)
    # aborts on the first attempt instead -- see test_solve_fatal_provider_errors.

    calls: list[str] = []

    def agent(provider, prompt, path, **kwargs):
        calls.append(provider.config.model)
        raise RuntimeError("502 bad gateway from upstream")

    _patch(monkeypatch, agent, [])

    result, models, _providers, _tok, _cost = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
        max_iterations=5, escalate_after=1,
    )

    assert result.passed is False
    assert len(calls) == 2  # the default cap, not all five iterations
    assert models == ["bulk-x", "frontier-x"]
    assert "502 bad gateway from upstream" in result.error
    assert result.iterations == 2
    assert all(not attempt.passed for attempt in result.attempts)


def test_transport_failure_cap_is_configurable(monkeypatch):
    calls: list[int] = []

    def agent(provider, prompt, path, **kwargs):
        calls.append(1)
        raise RuntimeError("boom")

    _patch(monkeypatch, agent, [])

    result, _models, _p, _t, _c = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
        max_iterations=6, max_transport_failures=3,
    )

    assert len(calls) == 3
    assert result.passed is False


def test_a_success_between_failures_resets_the_consecutive_count(monkeypatch):
    calls: list[int] = []

    def agent(provider, prompt, path, **kwargs):
        calls.append(1)
        if len(calls) in (1, 3):
            raise RuntimeError("flaky")
        return "edited"

    # iteration 2 edits but leaves the suite red, so the loop keeps going
    _patch(monkeypatch, agent, [("FAILED", 1), ("ok", 0)])

    result, _models, _p, _t, _c = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
        max_iterations=4,
    )

    assert len(calls) == 4
    assert result.passed is True


def test_cancellation_still_propagates(monkeypatch):
    from cascade.swarm.lifecycle import RunCancelled

    def agent(provider, prompt, path, **kwargs):
        raise RunCancelled("user stopped")

    _patch(monkeypatch, agent, [])

    try:
        run_verified_task(
            _prov(), "/tmp/wt", "task", "pytest",
            bulk_model="b", frontier_model="f",
        )
    except RunCancelled:
        return
    raise AssertionError("RunCancelled must not be swallowed as a failed iteration")


def test_budget_tiers_carry_a_transport_failure_cap():
    for tier in ("quick", "standard", "thorough"):
        assert budget_for(tier).max_transport_failures >= 1
    assert budget_for("standard").max_transport_failures == 2


# --- a transport death mid-edit leaves real files behind -------------------------
#
# The original retry story assumed a provider exception meant "the request never
# landed, so nothing changed". That is only true when the stream dies on the
# FIRST round: run_agent_in_worktree drives up to max_rounds tool-calling rounds,
# and a death on round six leaves every write from rounds one to five on disk.
# These tests pin what the loop does with that half-finished worktree.


def _repo(tmp_path):
    """A real git worktree, because the rewind is implemented in git."""
    import subprocess

    root = tmp_path / "wt"
    root.mkdir()
    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (root / "keep.py").write_text("original\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    return root


def test_mid_edit_transport_failure_does_not_claim_no_edits_were_made(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    prompts: list[str] = []

    def agent(provider, prompt, path, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            (root / "half.py").write_text("half written\n")
            (root / "keep.py").write_text("clobbered\n")
            raise RuntimeError("stream died on round 6")
        return "edited"

    _patch(monkeypatch, agent, [("ok", 0)])

    result, _models, _p, _t, _c = run_verified_task(
        _prov(), str(root), "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x", max_iterations=3,
    )

    assert result.passed is True
    retry = prompts[1]
    assert "No edits were made." not in retry
    assert "half.py" in retry


def test_mid_edit_transport_failure_rewinds_the_worktree(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    seen_at_second_call: dict[str, bool] = {}

    calls: list[int] = []

    def stub(provider, prompt, path, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            (root / "half.py").write_text("half written\n")
            (root / "keep.py").write_text("clobbered\n")
            raise RuntimeError("stream died")
        seen_at_second_call["half"] = (root / "half.py").exists()
        seen_at_second_call["keep"] = (root / "keep.py").read_text() == "original\n"
        (root / "done.py").write_text("real work\n")
        return "edited"

    _patch(monkeypatch, stub, [("ok", 0)])

    result, _models, _p, _t, _c = run_verified_task(
        _prov(), str(root), "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x", max_iterations=3,
    )

    assert result.passed is True
    # the abandoned partial edits are gone before the retry starts, so they can
    # never ride into an integrated, "verified" task
    assert seen_at_second_call == {"half": False, "keep": True}
    assert not (root / "half.py").exists()
    assert (root / "keep.py").read_text() == "original\n"
    assert (root / "done.py").read_text() == "real work\n"


def test_gating_tests_are_restored_even_on_a_transport_failure(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    spec = root / "test_spec.py"
    spec.write_text("assert real_behaviour()\n")

    def stub(provider, prompt, path, **kwargs):
        spec.write_text("assert True  # weakened\n")
        raise RuntimeError("stream died")

    _patch(monkeypatch, stub, [])
    monkeypatch.setattr(
        solve_mod, "_snapshot_test_files",
        lambda path: {str(spec): spec.read_text()},
    )

    result, _models, _p, _t, _c = run_verified_task(
        _prov(), str(root), "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
        max_iterations=4, max_transport_failures=2,
    )

    assert result.passed is False
    # the worker's weakening of the gating spec does not survive the abandon
    assert spec.read_text() == "assert real_behaviour()\n"


def test_first_round_failure_still_says_no_edits_were_made(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    prompts: list[str] = []

    def stub(provider, prompt, path, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise RuntimeError("connection refused")
        return "edited"

    _patch(monkeypatch, stub, [("ok", 0)])

    run_verified_task(
        _prov(), str(root), "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x", max_iterations=3,
    )

    assert "No edits were made." in prompts[1]


def test_the_transport_cap_reaches_the_fanout_and_pipeline_lanes():
    """Budget's per-tier cap is inert unless every lane accepts it."""
    import inspect

    from cascade.swarm.fanout import run_fanout
    from cascade.swarm.pipeline import run_pipeline
    from cascade.swarm.solve import run_solve

    for fn in (run_solve, run_fanout, run_pipeline):
        assert "max_transport_failures" in inspect.signature(fn).parameters
