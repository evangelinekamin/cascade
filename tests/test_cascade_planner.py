"""Parsing an orchestrator's plan: forgiving in shape, strict in structure."""

import json

from cascade.swarm.budget import DEFAULT_TIER
from cascade.swarm.dag import Plan
from cascade.swarm.planner import (
    budget_tier_of,
    describe_plan,
    orchestrator_system,
    parse_plan,
    plan_cascade,
)


def _response(tasks, budget="standard", notes=""):
    return json.dumps({"tasks": tasks, "budget": budget, "notes": notes})


def test_a_well_formed_plan_parses_with_its_dependencies():
    plan, tier, error = parse_plan(
        "add rate limiting",
        _response([
            {"id": "1", "description": "core limiter", "prompt": "write it",
             "owns": ["limiter.py"]},
            {"id": "2", "description": "wire it up", "prompt": "wire it",
             "depends_on": ["1"], "owns": ["app.py"]},
        ]),
    )

    assert error == ""
    assert tier == "standard"
    assert [t.id for t in plan] == ["1", "2"]
    assert plan.get("2").depends_on == ("1",)
    assert [[t.id for t in w] for w in plan.waves()] == [["1"], ["2"]]


def test_prose_around_the_json_is_tolerated():
    noisy = "Here is my plan:\n\n" + _response(
        [{"id": "1", "description": "d", "prompt": "p"}]
    ) + "\n\nLet me know."

    plan, _tier, error = parse_plan("obj", noisy)

    assert error == "" and len(plan) == 1


def test_unparseable_output_degrades_to_a_single_task():
    """A worse outcome than a cascade, but a working one."""
    plan, tier, error = parse_plan("do the thing", "I'm afraid I can't do that")

    assert error == ""
    assert len(plan) == 1
    assert plan.tasks[0].prompt == "do the thing"
    assert tier == DEFAULT_TIER


def test_a_cycle_is_reported_rather_than_run():
    plan, _tier, error = parse_plan(
        "obj",
        _response([
            {"id": "1", "description": "a", "prompt": "a", "depends_on": ["2"]},
            {"id": "2", "description": "b", "prompt": "b", "depends_on": ["1"]},
        ]),
    )

    assert "cycle" in error.lower()
    assert len(plan) == 1  # fell back rather than executing something incoherent


def test_two_concurrent_tasks_claiming_one_file_is_reported():
    _plan, _tier, error = parse_plan(
        "obj",
        _response([
            {"id": "1", "description": "a", "prompt": "a", "owns": ["app.py"]},
            {"id": "2", "description": "b", "prompt": "b", "owns": ["app.py"]},
        ]),
    )

    assert "app.py" in error


def test_a_dangling_dependency_is_dropped_not_fatal():
    """The orchestrator's slip should not refuse work we can still order."""
    plan, _tier, error = parse_plan(
        "obj",
        _response([
            {"id": "1", "description": "a", "prompt": "a", "depends_on": ["ghost"]},
        ]),
    )

    assert error == ""
    assert plan.get("1").depends_on == ()


def test_a_self_dependency_is_stripped():
    plan, _tier, error = parse_plan(
        "obj",
        _response([{"id": "1", "description": "a", "prompt": "a", "depends_on": ["1"]}]),
    )

    assert error == "" and plan.get("1").depends_on == ()


def test_duplicate_ids_are_disambiguated_rather_than_rejected():
    plan, _tier, error = parse_plan(
        "obj",
        _response([
            {"id": "1", "description": "a", "prompt": "a"},
            {"id": "1", "description": "b", "prompt": "b"},
        ]),
    )

    assert error == ""
    assert len({t.id for t in plan}) == 2


def test_every_task_survives_parsing_however_many_there_are():
    """Parsing never drops the tail.

    A silent slice here once turned a fifteen-task plan into a twelve-task run
    with no mention of the three that vanished, leaving the orchestrator's
    description and the executed run disagreeing. Whether that many tasks may
    run is the budget's decision, made once, out loud, in the run.
    """
    plan, _tier, _error = parse_plan(
        "obj",
        _response([
            {"id": str(i), "description": f"t{i}", "prompt": "p"}
            for i in range(1, 18)
        ]),
    )

    assert len(plan) == 17


def test_a_task_without_a_prompt_falls_back_to_its_description():
    plan, _tier, _error = parse_plan(
        "obj", _response([{"id": "1", "description": "just this", "prompt": ""}])
    )

    assert plan.get("1").prompt == "just this"


def test_an_invented_budget_tier_falls_back():
    _plan, tier, _error = parse_plan(
        "obj",
        _response([{"id": "1", "description": "a", "prompt": "a"}], budget="lavish"),
    )

    assert tier == DEFAULT_TIER


def test_the_orchestrator_is_told_not_to_pick_models():
    """Escalation is decided by test evidence, not by a planner's guess."""
    assert "never choose models" in orchestrator_system().lower()


def test_planning_without_an_orchestrator_yields_one_task():
    plan, tier, error = plan_cascade(None, "do it")

    assert len(plan) == 1 and error == "" and tier == DEFAULT_TIER


def test_a_planning_exception_degrades_instead_of_crashing():
    class Broken:
        def ask_single(self, *a, **k):
            raise RuntimeError("upstream is down")

    plan, _tier, error = plan_cascade(Broken(), "do it")

    assert len(plan) == 1
    assert "upstream is down" in error


def test_describe_plan_numbers_tasks_and_groups_them_into_waves():
    plan, tier, _error = parse_plan(
        "obj",
        _response([
            {"id": "a", "description": "first", "prompt": "p"},
            {"id": "b", "description": "second", "prompt": "p", "depends_on": ["a"]},
        ]),
    )

    text = describe_plan(plan, tier, notes="a note")

    assert "2 tasks in 2 wave(s)" in text
    assert "a note" in text
    assert "wave 1:" in text and "wave 2:" in text
    assert "1. first" in text
    assert "needs 1" in text  # by number, not by raw id


def test_the_tier_is_sized_to_the_plan_when_not_requested():
    small = Plan(tasks=parse_plan("o", _response(
        [{"id": "1", "description": "a", "prompt": "a"}]))[0].tasks)

    assert budget_tier_of(small) == "quick"
    assert budget_tier_of(small, "thorough") == "thorough"


def test_deeply_nested_json_degrades_instead_of_raising():
    """RecursionError is not a ValueError, so it escaped the fallback."""
    hostile = "{" * 6000 + "}" * 6000

    plan, tier, error = parse_plan("do it", hostile)

    assert len(plan) == 1
    assert plan.tasks[0].prompt == "do it"
    assert error == "" and tier == DEFAULT_TIER


def test_a_pathological_response_parses_in_linear_time():
    """`\\{[\\s\\S]*\\}` backtracks from every brace when none closes."""
    import time

    hostile = "{" * 200_000

    start = time.monotonic()
    plan, _tier, _error = parse_plan("do it", hostile)
    elapsed = time.monotonic() - start

    assert len(plan) == 1
    assert elapsed < 1.0, f"took {elapsed:.1f}s"
