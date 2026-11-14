"""The words a finished or failed run leaves behind.

Two rows, one vocabulary: `review:` shows the change, `land:` commits it (IBM
Carbon action labels, pp. 68-70). Anything else -- "Review + apply", a `land:`
that is really a diff command -- teaches the user two names for one idea.
"""

import ast
import os
import subprocess
from pathlib import Path

import pytest

from cascade.swarm import auto
from cascade.swarm.auto import RouteDecision, WorkflowKind
from cascade.swarm.events import RunFinished, apply_command, transcript_lines
from cascade.swarm.fanout import FanoutResult, FanoutSub
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.pipeline import PipelineResult, PipelineStep
from cascade.swarm.solve import SolveResult
from cascade.swarm.worktree import WorktreeManager, WorktreeSetupError

# Every other way this codebase has named the same two actions.
_RIVAL_VOCABULARY = ("Review + apply", "Review:", "land: git", "git merge")

_DECISION = RouteDecision(WorkflowKind.SOLVE, "one focused edit", 0.8)


def _solve(**overrides) -> SolveResult:
    fields = dict(
        task="fix a.py",
        provider="openai",
        passed=True,
        iterations=1,
        attempts=(),
        worktree_path="/tmp/solve-wt",
        outcome=RunOutcome.SUCCEEDED,
        diff_stat=" a.py | 2 +-",
        changed_files=("a.py",),
        patch="diff --git a/a.py b/a.py\n",
        apply_ref="abc1234",
    )
    fields.update(overrides)
    return SolveResult(**fields)


def _pipeline(**overrides) -> PipelineResult:
    fields = dict(
        objective="two steps",
        provider="openai",
        worktree_path="/tmp/pipe-wt",
        steps=(PipelineStep(id="step_1", description="first", passed=True, iterations=1),),
        passed=True,
        outcome=RunOutcome.SUCCEEDED,
        apply_ref="def5678",
    )
    fields.update(overrides)
    return PipelineResult(**fields)


def _fanout(**overrides) -> FanoutResult:
    fields = dict(
        objective="two independent things",
        provider="openai",
        worktree_path="/tmp/fan-wt",
        subs=(FanoutSub(id="sub_1", description="first", passed=True, integrated=True),),
        passed=True,
        outcome=RunOutcome.SUCCEEDED,
    )
    fields.update(overrides)
    return FanoutResult(**fields)


def _no_rival_vocabulary(text: str) -> None:
    for phrase in _RIVAL_VOCABULARY:
        assert phrase not in text, f"{phrase!r} is a second name for one idea"


def test_every_result_offers_the_same_two_labels():
    solve = auto._format_solve(_DECISION, _solve())
    pipeline = auto._format_pipeline(_DECISION, _pipeline())
    fanout = auto._format_fanout(_DECISION, _fanout())
    run = "\n".join(transcript_lines([
        RunFinished(
            seconds=12,
            worktree="/tmp/int-wt",
            baseline_ref="9f9f9f9",
            land_command=apply_command("a1b2c3d4e5f6"),
        )
    ]))

    for text in (solve, pipeline, fanout, run):
        assert "review: git -C " in text
        _no_rival_vocabulary(text)

    # Landing is always the same command, never a git incantation.
    assert "land: /apply" in solve
    assert "land: /apply a1b2c3d4" in run


def test_the_review_row_names_the_baseline_the_diff_is_against():
    """A bare `git diff` in the worktree shows only the last step's leftovers."""
    assert "review: git -C /tmp/solve-wt diff abc1234" in auto._format_solve(
        _DECISION, _solve()
    )
    assert "review: git -C /tmp/pipe-wt diff def5678" in auto._format_pipeline(
        _DECISION, _pipeline()
    )


def test_a_result_with_nothing_appliable_omits_the_land_row():
    unverified = auto._format_solve(
        _DECISION, _solve(passed=False, outcome=RunOutcome.FAILED, patch="")
    )
    assert "review: git -C " in unverified
    assert "land:" not in unverified
    # A pipeline builds no re-appliable patch at all.
    assert "land:" not in auto._format_pipeline(_DECISION, _pipeline())
    assert "land:" not in "\n".join(
        transcript_lines([RunFinished(seconds=3, worktree="/tmp/int-wt")])
    )


def test_apply_command_names_the_run_by_its_short_id():
    assert apply_command("a1b2c3d4e5f6") == "/apply a1b2c3d4"
    assert apply_command() == "/apply"


def test_the_route_decision_reads_as_a_fact_about_the_run():
    """Postable the moment it is decided, not only as a preamble to the result."""
    line = auto.route_decision_line(
        RouteDecision(WorkflowKind.SOLVE, "one focused edit", 0.8, worker_tier="bulk")
    )
    assert "solve" in line
    assert "bulk worker" in line
    assert "isolated worktree" in line
    assert "one focused edit" in line

    chat = auto.route_decision_line(RouteDecision(WorkflowKind.CHAT, "a question", 0.9))
    assert "isolated worktree" not in chat
    assert "this tree" in chat


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (
        ("init", "-q"),
        ("config", "user.email", "test@example.invalid"),
        ("config", "user.name", "Test"),
    ):
        subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True)
    (repo / "a.py").write_text("VALUE = 1\n")
    subprocess.run(("git", "add", "a.py"), cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ("git", "commit", "-qm", "baseline"), cwd=repo, check=True, capture_output=True
    )
    return repo


def test_a_failed_worktree_says_what_happened_and_what_to_do(tmp_path, monkeypatch):
    """git's stderr is the detail, never the headline (Norman, pp. 39-40)."""
    monkeypatch.setenv("CASCADE_WORKTREE_ROOT", str(tmp_path / "wt"))
    repo = _repo(tmp_path)
    manager = WorktreeManager(cwd=str(repo))
    # The target path already exists with content, which git refuses.
    occupied = Path(manager.temp_root) / "worker"
    occupied.mkdir(parents=True)
    (occupied / "squatter.txt").write_text("in the way\n")

    with pytest.raises(RuntimeError) as caught:
        manager.prepare("worker")

    message = str(caught.value)
    assert not message.startswith("fatal:")  # git's text is not the headline
    assert "worktree" in message
    assert "nothing in your working tree changed" in message  # the consequence
    assert "git worktree prune" in message  # the next step
    assert "already exists" in message  # git's own text, kept as the detail
    manager.cleanup()


def test_an_undiagnosable_git_failure_states_the_consequence_and_stays_quiet(
    tmp_path, monkeypatch
):
    """No invented advice: say it failed, say nothing changed, show git's text."""
    monkeypatch.setenv("CASCADE_WORKTREE_ROOT", str(tmp_path / "wt"))
    repo = _repo(tmp_path)
    manager = WorktreeManager(cwd=str(repo))

    def _boom(*args, **kwargs):
        raise RuntimeError("fatal: the vogons demolished the object store")

    monkeypatch.setattr(WorktreeManager, "_git", staticmethod(_boom))

    with pytest.raises(RuntimeError) as caught:
        manager.prepare("worker")

    message = str(caught.value)
    assert "nothing in your working tree changed" in message
    assert "vogons" in message
    assert "prune" not in message  # advice for a failure we cannot diagnose


def _unwritable_cache(tmp_path, monkeypatch) -> None:
    """Point the worktree cache at a directory nothing may create children in."""
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o500)
    monkeypatch.setenv("CASCADE_WORKTREE_ROOT", str(locked / "cache"))


def test_a_cache_it_cannot_write_says_the_consequence_and_the_next_step(
    tmp_path, monkeypatch
):
    """The advice table anticipates this failure, so it has to be reachable.

    Everything before `prepare()` -- the cache directory, the temp root, the
    source patch -- ran outside the wrapper, so the single most likely setup
    failure arrived as a bare OSError repr.
    """
    repo = _repo(tmp_path)
    _unwritable_cache(tmp_path, monkeypatch)

    with pytest.raises(WorktreeSetupError) as caught:
        WorktreeManager(cwd=str(repo))

    message = str(caught.value)
    assert "nothing in your working tree changed" in message  # the consequence
    assert "CASCADE_WORKTREE_ROOT" in message  # the next step
    assert "Permission denied" in message  # the OS's own text, kept as detail


def test_outside_a_repository_the_manager_itself_says_so(tmp_path):
    """Not a cryptic `rev-parse` fatal: the reason worktree workflows need one."""
    plain = tmp_path / "plain"
    plain.mkdir()

    with pytest.raises(RuntimeError) as caught:
        WorktreeManager(cwd=str(plain))

    assert "not a git repository" in str(caught.value)


def _manager_is_built_inside_a_try(path: Path) -> bool:
    """Whether every ``WorktreeManager()`` construction sits under a ``try``.

    Structure, not text: the lane's outer ``except`` is what turns a setup
    failure into a result the user reads instead of an exception the screen
    prints as ``Error: <repr>``.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    guarded: list[bool] = []

    def walk(node: ast.AST, protected: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call) and getattr(
                child.func, "id", ""
            ) == "WorktreeManager":
                guarded.append(protected)
            if isinstance(child, ast.Try):
                for stmt in child.body:
                    walk(stmt, True)
                for stmt in (*child.orelse, *child.finalbody):
                    walk(stmt, protected)
                for handler in child.handlers:
                    for stmt in handler.body:
                        walk(stmt, protected)
            else:
                walk(child, protected)

    walk(tree, False)
    return bool(guarded) and all(guarded)


def test_a_worktree_setup_failure_is_a_result_not_an_exception():
    """It escaped the lane and reached the screen as a raw ``Error: <repr>``."""
    from cascade.swarm import fanout as fanout_mod
    from cascade.swarm import pipeline as pipeline_mod
    from cascade.swarm import solve as solve_mod

    for module in (solve_mod, pipeline_mod, fanout_mod):
        assert _manager_is_built_inside_a_try(
            Path(module.__file__)
        ), f"{module.__name__} builds its worktree manager outside the try"


def test_the_export_receipt_offers_the_same_two_landing_rows():
    """`/export` still taught a third and fourth name for the same two actions."""
    from cascade import receipts

    payload = receipts.build_receipt_payload(
        {"id": "s1", "title": "t"},
        [],
        [{
            "id": "a1b2c3d4e5f6",
            "status": "succeeded",
            "workflow": "solve",
            "worktree_path": "/tmp/wt",
        }],
        {},
    )
    text = receipts.format_receipt_markdown(payload)

    assert "review: git -C /tmp/wt diff" in text
    assert "land: /apply a1b2c3d4" in text
    _no_rival_vocabulary(text)
    assert "Reproduce review" not in text
    assert "Review the verified changes" not in text


def test_the_route_wording_has_one_home():
    """Two implementations drifted: only one of them was ever on screen."""
    from cascade.screens import main as main_module

    assert not hasattr(main_module, "describe_route")
    source = Path(main_module.__file__).read_text(encoding="utf-8")
    assert "route_decision_line" in source

    line = auto.route_decision_line(
        RouteDecision(WorkflowKind.SOLVE, "one focused edit", 0.8, worker_tier="quick"),
        lane="isolated worktree",
        stop_hint="esc stops it",
    )
    assert line.startswith("route: solve · quick worker · isolated worktree")
    assert line.endswith("esc stops it")


def test_a_result_states_the_route_in_the_one_route_wording():
    """`Auto route: ... / Reason: ...` was a second wording for the live row."""
    for text in (
        auto._format_solve(_DECISION, _solve()),
        auto._format_pipeline(_DECISION, _pipeline()),
        auto._format_fanout(_DECISION, _fanout()),
    ):
        assert text.startswith("route: ")
        assert "Auto route:" not in text
        assert "\nReason:" not in text


def test_no_other_wording_for_landing_survives_in_any_formatter():
    """The guard covered swarm/ only, so /export and /sweep kept their own."""
    import cascade.commands as commands_module
    from cascade import receipts

    for module in (commands_module, receipts):
        source = Path(module.__file__).read_text(encoding="utf-8")
        for phrase in ("Winner worktree:", "Inspect any run with"):
            assert phrase not in source, f"{phrase!r} is a second name for one idea"
