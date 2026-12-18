"""Hard exits around integration must neither repeat workers nor duplicate merges."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.run_checkpoint import RunCheckpoint, plan_from
from cascade.swarm.verify_loop import WorkerResult

CHILD = r"""
import sys, os, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import cascade.swarm.cascade_run as mod
from cascade.swarm.dag import Plan, CascadeTask
from cascade.swarm.verify_loop import WorkerResult
root, counts, mode = sys.argv[2:]
mod._test_command=lambda app, **kw: "true"
mod.classify_verification=lambda cmd: "tests"
mod._run_tests_in=lambda *args: ("",0)
mod._annotate_verification=lambda err, passed, kind: (passed,err)
def worker(provider,path,task,command,**kw):
    data=json.loads(Path(counts).read_text()) if Path(counts).exists() else []
    data.append(task);Path(counts).write_text(json.dumps(data))
    if task=="two": assert Path(path,"one.txt").read_text()=="one\n"
    kw["on_cost"](.125,"reported")
    if task=="two" and mode=="native":
        import httpx
        from cascade.providers.openrouter import OpenRouterProvider
        from cascade.providers.base import ProviderConfig
        from cascade.swarm.solve import run_verified_task
        p=OpenRouterProvider(ProviderConfig(api_key="test",model="fake",stream_tool_loop=False))
        p.get_fallback_model=lambda: None
        calls=0
        def response(request):
            nonlocal calls
            calls+=1
            if calls>1: os._exit(73)
            return httpx.Response(200,json={"choices":[{"finish_reason":"tool_calls","message":{
                "role":"assistant","content":None,"tool_calls":[{"id":"saved","type":"function",
                "function":{"name":"write_file","arguments":json.dumps({"path":"two.txt","content":"two\n"})}}]}}]})
        p.client=httpx.Client(transport=httpx.MockTransport(response))
        return run_verified_task(p,path,task,command,**kw)
    Path(path,task+".txt").write_text(task+"\n")
    if task=="two" and mode=="worker": os._exit(73)
    return WorkerResult(task=task,passed=True,iterations=1,attempts=(),worktree_path=path),["fake"],[]
mod.run_verified_task=worker
apply=mod.WorktreeManager.apply_patch
def crash_after_apply(self,path,patch):
    answer=apply(self,path,patch)
    if "two.txt" in patch and mode=="apply": os._exit(73)
    return answer
mod.WorktreeManager.apply_patch=crash_after_apply
plan=Plan((CascadeTask("one","one",prompt="one"),CascadeTask("two","two",prompt="two",depends_on=("one",)),CascadeTask("three","three",prompt="three",depends_on=("two",))))
supervisor=None
if mode=="supervisor":
    from cascade.swarm.continuation import FollowUp, PlanningSpend
    from cascade.swarm.run_checkpoint import RunCheckpoint
    supervisor=object()
    mod.plan_follow_up=lambda *a,**kw: FollowUp(plan=Plan((CascadeTask("four","four",prompt="four"),)),spend=PlanningSpend(cost=.1,cost_source="reported"))
    update=RunCheckpoint.update
    def crash_after_decision(self,**fields):
        update(self,**fields)
        if "planning_spend" in fields and self.metadata.get("supervisor"): os._exit(73)
    RunCheckpoint.update=crash_after_decision
mod.run_cascade(None,"three files",root=root,worker_provider=None,worker_model="fake",orchestrator_plan=plan,orchestrator=supervisor)
"""


@pytest.fixture
def crashed(tmp_path, monkeypatch, request):
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("CASCADE_WORKTREE_ROOT", str(tmp_path / "trees"))
    root = tmp_path / "repo"
    root.mkdir()
    for args in [
        ("init", "-q"),
        ("config", "user.email", "test@example.invalid"),
        ("config", "user.name", "Test"),
        ("commit", "--allow-empty", "-qm", "base"),
    ]:
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    counts = tmp_path / "counts.json"
    child = subprocess.run(
        [sys.executable, "-B", "-c", CHILD, str(Path.cwd()), str(root), str(counts), request.param],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 73, child.stdout + child.stderr
    checkpoint = next((cache / "cascade/run-checkpoints").glob("*.json"))
    return root, counts, checkpoint


@pytest.mark.parametrize("crashed", ["worker", "apply"], indirect=True)
def test_graph_resumes_pending_tasks_and_preserves_spend(crashed, monkeypatch):
    root, counts, path = crashed
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(mod, "_annotate_verification", lambda err, passed, kind: (passed, err))
    monkeypatch.setattr(mod, "_run_tests_in", lambda *args: ("", 0))
    calls = []

    def worker(provider, where, task, command, **kw):
        calls.append(task)
        assert Path(where, "one.txt").read_text() == "one\n"
        if task == "three":
            assert Path(where, "two.txt").read_text() == "two\n"
        Path(where, task + ".txt").write_text(task + "\n")
        kw["on_cost"](0.125, "reported")
        return (
            WorkerResult(task=task, passed=True, iterations=1, attempts=(), worktree_path=where),
            ["fake"],
            [],
        )

    monkeypatch.setattr(mod, "run_verified_task", worker)
    saved = RunCheckpoint.load(path)
    original_cost = saved.metadata["spend"]["cost"]
    ready = saved.metadata.get("ready", {}).get("two")
    if ready:
        # Recovery must use the saved verified patch, not later workspace edits.
        Path(ready["outcome"]["worktree_path"], "two.txt").write_text("unverified later edit\n")
    assert original_cost == 0.25
    with pytest.raises(ValueError, match="already in use"):
        RunCheckpoint.load(path)
    result = run_cascade(
        None,
        "three files",
        worker_provider=None,
        worker_model="fake",
        orchestrator_plan=plan_from(saved.metadata["initial_plan"]),
        checkpoint=saved,
    )
    assert result.passed, result.error
    assert "one" not in calls
    assert result.spend.cost == original_cost + len(calls) * 0.125
    assert len(result.outcomes) == 3
    for name in ("one", "two", "three"):
        assert Path(result.worktree_path, name + ".txt").read_text() == name + "\n"
        assert not (root / (name + ".txt")).exists()
    assert json.loads(path.read_text())["status"] == "succeeded"


@pytest.mark.parametrize("crashed", ["native"], indirect=True)
def test_graph_recovers_real_worker_conversation(crashed, monkeypatch):
    import httpx

    import cascade.swarm.cascade_run as mod
    from cascade.providers.base import ProviderConfig
    from cascade.providers.openrouter import OpenRouterProvider
    from cascade.swarm.solve import run_verified_task

    root, _, path = crashed
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(mod, "_annotate_verification", lambda err, passed, kind: (passed, err))
    requests = []

    def worker(provider, where, task, command, **kw):
        if task == "two":
            assert Path(where, "two.txt").read_text() == "two\n"
            assert kw["worker_session"].attempts_used == 1
            p = OpenRouterProvider(
                ProviderConfig(api_key="test", model="fake", stream_tool_loop=False)
            )

            def reply(request):
                requests.append(json.loads(request.content))
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Complete."},
                            }
                        ]
                    },
                )

            p.client = httpx.Client(transport=httpx.MockTransport(reply))
            return run_verified_task(p, where, task, command, **kw)
        assert task == "three"
        Path(where, "three.txt").write_text("three\n")
        return (
            WorkerResult(task=task, passed=True, iterations=1, attempts=(), worktree_path=where),
            [],
            [],
        )

    monkeypatch.setattr(mod, "run_verified_task", worker)
    saved = RunCheckpoint.load(path)
    result = run_cascade(
        None,
        "three files",
        worker_provider=None,
        worker_model="fake",
        orchestrator_plan=plan_from(saved.metadata["initial_plan"]),
        checkpoint=saved,
    )
    assert result.passed, result.error
    assert "Wrote two.txt" in json.dumps(requests)
    assert (root / "two.txt").exists() is False


@pytest.mark.parametrize("crashed", ["supervisor"], indirect=True)
def test_saved_supervisor_decision_and_round_budget_survive(crashed, monkeypatch):
    import cascade.swarm.cascade_run as mod
    from cascade.swarm.continuation import FollowUp

    _, _, path = crashed
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(mod, "_annotate_verification", lambda err, passed, kind: (passed, err))
    calls = []

    def worker(provider, where, task, command, **kw):
        calls.append(task)
        assert task == "four"
        Path(where, "four.txt").write_text("four\n")
        return (
            WorkerResult(task=task, passed=True, iterations=1, attempts=(), worktree_path=where),
            [],
            [],
        )

    monkeypatch.setattr(mod, "run_verified_task", worker)
    planning = []
    monkeypatch.setattr(
        mod, "plan_follow_up", lambda *a, **kw: planning.append(1) or FollowUp(done=True)
    )
    saved = RunCheckpoint.load(path)
    result = run_cascade(
        None,
        "three files",
        worker_provider=None,
        worker_model="fake",
        orchestrator_plan=plan_from(saved.metadata["initial_plan"]),
        checkpoint=saved,
        orchestrator=object(),
        max_rounds=99,
        budget_tier="thorough",
    )
    assert result.passed, result.error
    assert result.rounds == 2 and calls == ["four"] and planning == [1]
    assert result.spend.cost == pytest.approx(0.475)
    assert result.spend.budget.tier == "standard"
    assert result.planning_spend.cost == 0.1


@pytest.mark.parametrize("crashed", ["apply"], indirect=True)
def test_changed_checkout_is_refused_before_worker_calls(crashed):
    root, _, path = crashed
    (root / "new-user-file.txt").write_text("user change")
    saved = RunCheckpoint.load(path)
    try:
        with pytest.raises(ValueError, match="checkout changed"):
            saved.restore_manager()
    finally:
        saved.release()


@pytest.mark.parametrize("crashed", ["apply"], indirect=True)
def test_resume_cli_preserves_exhausted_budget(crashed, monkeypatch):
    from types import SimpleNamespace

    from click.testing import CliRunner

    import cascade.swarm.cascade_run as mod
    from cascade.cli import cli

    _, _, path = crashed
    saved = RunCheckpoint.load(path)
    saved.metadata["budget"]["max_cost"] = 0.25
    saved.save()
    saved.release()
    monkeypatch.setattr(
        "cascade.cli.get_app", lambda: SimpleNamespace(get_provider=lambda name: None)
    )
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(
        mod, "run_verified_task", lambda *a, **kw: pytest.fail("exhausted run called a worker")
    )
    result = CliRunner().invoke(
        cli, ["resume-run", str(path), "--provider", "openrouter", "--json"]
    )
    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    assert not receipt["passed"] and not receipt["applied"]
    assert receipt["reported_and_estimated_cost"] == 0.25
