"""Saving a launched plan, and replaying it without an orchestrator."""

import json

import pytest

from cascade.swarm.plan_session import PlanSession, session_from_file
from cascade.swarm.plan_store import latest_plan, save_plan, saved_plans


@pytest.fixture(autouse=True)
def _isolated_plan_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_PLAN_ROOT", str(tmp_path / "plans"))


def _payload(count=2):
    return {
        "tasks": [
            {"id": str(i), "description": f"t{i}", "prompt": f"do {i}",
             "owns": [f"f{i}.py"]}
            for i in range(1, count + 1)
        ],
        "budget": "thorough",
        "notes": "a note",
    }


def test_launching_saves_the_plan_before_the_run_starts():
    """Planning is the expensive half; a harness bug must not cost it twice."""
    session = PlanSession(prompt="build the thing")
    tool = session.build_tool()

    tool.handler(**_payload())

    assert session.launched
    assert session.saved_path
    written = json.loads(open(session.saved_path, encoding="utf-8").read())
    assert len(written["tasks"]) == 2
    assert written["prompt"] == "build the thing"


def test_a_saved_plan_replays_without_an_orchestrator():
    path = save_plan(_payload(3), "the original request")

    replayed = session_from_file(path)

    assert replayed.launched
    assert len(replayed.request.plan) == 3
    assert replayed.request.tier == "thorough"
    assert replayed.prompt == "the original request"


def test_an_invalid_plan_reports_rather_than_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")

    session = session_from_file(str(bad))

    assert not session.launched
    assert "not valid JSON" in session.request.error


def test_a_missing_plan_file_reports_rather_than_raises(tmp_path):
    session = session_from_file(str(tmp_path / "nope.json"))

    assert not session.launched
    assert "could not read" in session.request.error


def test_a_replayed_plan_is_revalidated():
    """A file can be hand-edited; only a coherent plan is worth replaying."""
    payload = _payload(2)
    payload["tasks"][0]["depends_on"] = ["2"]
    payload["tasks"][1]["depends_on"] = ["1"]
    path = save_plan(payload)

    session = session_from_file(path)

    assert not session.launched
    assert "cycle" in session.request.error.lower()


def test_two_plans_saved_in_the_same_second_both_survive():
    """Second-resolution names collide exactly when a failed run is relaunched."""
    older = save_plan(_payload(1), "older")
    newer = save_plan(_payload(4), "newer")

    assert older != newer
    assert len(saved_plans()) == 2
    assert latest_plan() == newer
    assert len(session_from_file(older).request.plan) == 1
    assert len(session_from_file(newer).request.plan) == 4


def test_no_saved_plans_is_an_empty_answer_not_a_crash():
    assert latest_plan() == ""
    assert saved_plans() == []
