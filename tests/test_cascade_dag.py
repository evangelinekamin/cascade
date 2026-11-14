"""The task graph: waves, cycles, stranding, and ownership within a wave."""

import pytest

from cascade.swarm.dag import CascadeTask, CycleError, Plan


def _task(task_id, deps=(), owns=()):
    return CascadeTask(
        id=task_id, description=f"task {task_id}", depends_on=tuple(deps), owns=tuple(owns)
    )


def test_independent_tasks_form_one_wave():
    plan = Plan(tasks=(_task("1"), _task("2"), _task("3")))

    assert [len(w) for w in plan.waves()] == [3]


def test_a_chain_is_one_task_per_wave():
    plan = Plan(tasks=(_task("1"), _task("2", ["1"]), _task("3", ["2"])))

    assert [[t.id for t in w] for w in plan.waves()] == [["1"], ["2"], ["3"]]


def test_a_diamond_collapses_to_three_waves():
    """2 and 3 both need 1 and are independent of each other, so they pair up."""
    plan = Plan(
        tasks=(_task("1"), _task("2", ["1"]), _task("3", ["1"]), _task("4", ["2", "3"]))
    )

    assert [[t.id for t in w] for w in plan.waves()] == [["1"], ["2", "3"], ["4"]]


def test_wave_order_follows_the_plan_not_the_dependency_scan():
    """The checklist must not reorder itself under the user mid-run."""
    plan = Plan(tasks=(_task("a"), _task("b"), _task("c"), _task("d", ["a"])))

    first = plan.waves()[0]
    assert [t.id for t in first] == ["a", "b", "c"]


def test_a_cycle_is_rejected_with_the_tasks_named():
    plan = Plan(tasks=(_task("1", ["2"]), _task("2", ["1"])))

    with pytest.raises(CycleError) as excinfo:
        plan.waves()
    assert "1" in str(excinfo.value) and "2" in str(excinfo.value)


def test_self_dependency_is_rejected_at_construction():
    with pytest.raises(CycleError):
        CascadeTask(id="1", description="x", depends_on=("1",))


def test_an_unknown_dependency_is_rejected_at_plan_time():
    with pytest.raises(ValueError) as excinfo:
        Plan(tasks=(_task("1", ["nope"]),))
    assert "nope" in str(excinfo.value)


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError):
        Plan(tasks=(_task("1"), _task("1")))


def test_a_failure_strands_its_dependents_transitively():
    plan = Plan(
        tasks=(_task("1"), _task("2"), _task("3", ["1"]), _task("5", ["3"]), _task("6", ["2"]))
    )

    assert plan.dependents_of("1") == ("3", "5")
    assert plan.dependents_of("2") == ("6",)


def test_a_failure_with_no_dependents_strands_nothing():
    plan = Plan(tasks=(_task("1"), _task("2")))

    assert plan.dependents_of("1") == ()


def test_two_tasks_in_one_wave_may_not_claim_the_same_file():
    plan = Plan(tasks=(_task("1", owns=["a.py"]), _task("2", owns=["a.py"])))

    conflicts = plan.ownership_conflicts()
    assert len(conflicts) == 1
    assert "a.py" in conflicts[0]


def test_sharing_a_file_across_a_dependency_edge_is_not_a_conflict():
    """Different waves run against different bases -- that is just editing."""
    plan = Plan(tasks=(_task("1", owns=["a.py"]), _task("2", ["1"], owns=["a.py"])))

    assert plan.ownership_conflicts() == ()


def test_an_empty_plan_has_no_waves():
    assert Plan().waves() == ()
    assert len(Plan()) == 0


def test_lookup_by_id():
    plan = Plan(tasks=(_task("1"), _task("2")))

    assert plan.get("2").description == "task 2"
    assert plan.get("nope") is None
