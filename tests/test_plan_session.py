"""The planning conversation, and the tool that ends it."""

from cascade.swarm.plan_session import (
    LAUNCH_TOOL,
    PlanSession,
    planning_system,
    planning_tools,
)


def _tasks(*specs):
    return [
        {"id": i, "description": d, "prompt": p, "depends_on": list(deps), "owns": list(owns)}
        for i, d, p, deps, owns in specs
    ]


def _launch(session, **kwargs):
    return session.build_tool().handler(**kwargs)


def test_a_session_starts_unlaunched():
    session = PlanSession()

    assert not session.launched
    assert session.request.plan is None


def test_a_valid_plan_launches_with_a_plain_status():
    session = PlanSession()

    out = _launch(session, tasks=_tasks(
        ("1", "limiter core", "write the limiter", (), ("limiter.py",)),
        ("2", "wire it up", "wire the middleware", ("1",), ("app.py",)),
    ), budget="standard", notes="core then wiring")

    assert session.launched
    assert [t.id for t in session.request.plan] == ["1", "2"]
    assert session.request.tier == "standard"
    # A status, not an echo: the plan is shown to the user once, by the run,
    # and the orchestrator wrote it, so it does not need it read back.
    assert out == "Launched: 2 tasks queued."


def test_the_launch_result_carries_no_instruction_to_the_model():
    """The result used to end with "Stop now; the run takes over from here" --
    an imperative the model paraphrased into its reply, which then rendered
    in the transcript as if it were addressed to the user."""
    session = PlanSession()

    out = _launch(session, tasks=_tasks(("1", "a", "a", (), ())))

    assert "stop" not in out.lower()
    assert "takes over" not in out.lower()


def test_a_second_launch_in_the_same_turn_is_refused():
    """The first launch is the commitment. A later call must neither replace
    the plan that is about to run nor save a second file."""
    session = PlanSession()
    _launch(session, tasks=_tasks(("1", "first", "first", (), ())))
    first_plan, first_path = session.request.plan, session.saved_path

    out = _launch(session, tasks=_tasks(("2", "second", "second", (), ())))

    assert session.request.plan is first_plan
    assert session.saved_path == first_path
    assert "already launched" in out.lower()


def test_dependencies_survive_into_the_plan():
    session = PlanSession()

    _launch(session, tasks=_tasks(
        ("1", "a", "a", (), ()), ("2", "b", "b", ("1",), ()),
    ))

    assert session.request.plan.get("2").depends_on == ("1",)
    assert [[t.id for t in w] for w in session.request.plan.waves()] == [["1"], ["2"]]


def test_a_cycle_is_refused_in_conversation_not_mid_run():
    """The orchestrator gets to fix its own plan before anything is spent."""
    session = PlanSession()

    out = _launch(session, tasks=_tasks(
        ("1", "a", "a", ("2",), ()), ("2", "b", "b", ("1",), ()),
    ))

    assert not session.launched
    assert "cycle" in out.lower()
    assert "call launch_cascade again" in out


def test_two_concurrent_tasks_claiming_one_file_are_refused():
    session = PlanSession()

    out = _launch(session, tasks=_tasks(
        ("1", "a", "a", (), ("app.py",)), ("2", "b", "b", (), ("app.py",)),
    ))

    assert not session.launched
    assert "app.py" in out


def test_an_empty_plan_does_not_launch():
    session = PlanSession()

    out = _launch(session, tasks=[])

    assert not session.launched
    assert "no tasks" in out.lower()


def test_a_refusal_can_be_followed_by_a_successful_launch():
    """The conversation continues after a rejected plan."""
    session = PlanSession()
    _launch(session, tasks=_tasks(("1", "a", "a", ("2",), ()), ("2", "b", "b", ("1",), ())))
    assert not session.launched

    _launch(session, tasks=_tasks(("1", "a", "a", (), ()), ("2", "b", "b", ("1",), ())))

    assert session.launched
    assert session.request.error == ""


def test_the_launch_tool_is_added_to_the_read_only_set():
    session = PlanSession()
    workspace = {"read_file": object(), "list_files": object()}

    tools = planning_tools(workspace, session)

    assert set(tools) == {"read_file", "list_files", LAUNCH_TOOL}


def test_read_run_log_joins_the_planning_set_when_passed():
    """The orchestrator-only run-log tool is slotted in like consult is."""
    from cascade.tools.schema import callable_to_tool_def

    session = PlanSession()
    workspace = {"read_file": object()}
    run_log_tool = callable_to_tool_def("read_run_log", lambda: "", read_only=True)

    tools = planning_tools(workspace, session, read_run_log_tool=run_log_tool)

    assert "read_run_log" in tools
    assert tools["read_run_log"] is run_log_tool


def test_planning_tools_without_the_run_log_tool_are_unaffected():
    """Callers that pass no run-log tool (the default) get the old set exactly."""
    session = PlanSession()
    workspace = {"read_file": object(), "list_files": object()}

    tools = planning_tools(workspace, session)

    assert "read_run_log" not in tools
    assert set(tools) == {"read_file", "list_files", LAUNCH_TOOL}


def test_planning_never_gets_write_tools():
    """A failed attempt belongs in a worker's worktree, not the user's checkout."""
    session = PlanSession()
    workspace = {"read_file": object(), "search_files": object()}

    tools = planning_tools(workspace, session)

    assert not {"write_file", "edit_file", "run_command"} & set(tools)


def test_the_tool_warns_that_it_costs_money():
    session = PlanSession()

    description = session.build_tool().description.lower()

    assert "costs real money" in description
    assert "draft" in description  # tells it how to show one without launching


def test_the_system_prompt_forbids_drafting_via_the_tool():
    system = planning_system().lower()

    assert "do not call it to show the user a draft" in system
    assert "never choose models" in system


def test_project_instructions_are_appended_not_substituted():
    system = planning_system("Always use tabs.")

    assert "Always use tabs." in system
    assert "launch_cascade" in system


def test_the_schema_requires_the_fields_a_worker_cannot_work_without():
    session = PlanSession()

    task_schema = session.build_tool().parameters["properties"]["tasks"]["items"]

    assert set(task_schema["required"]) == {"id", "description", "prompt"}


def test_the_orchestrator_is_told_how_the_run_it_starts_behaves():
    """The plan has to fit the machine, so the machine has to be described.

    Every clause here was learned from a run that failed for want of it: a task
    that gated twelve others, a package that passed a test command which never
    reached it, and work discarded on a merge because the file was never
    declared.
    """
    system = planning_system().lower()

    assert "owns" in system and "list every path" in system
    assert "never silently dropped" in system
    assert "single task for cohesive work" in system
    assert "downstream" in system and "skipped" in system
    assert "test command" in system
    assert "only write inside its own worktree" in system
    assert "git ignores" in system
