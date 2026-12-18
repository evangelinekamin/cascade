import pytest

from cascade.swarm.goal_benchmark import project_benchmark


def test_benchmark_uses_repo_config_from_subdirectory(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".cascade").mkdir()
    (tmp_path / ".cascade" / "agents.yaml").write_text(
        "workflows:\n  goal:\n    benchmark:\n"
        "      command: python3 'bench score.py'\n"
        "      direction: minimize\n      protect: [fixture.txt]\n"
    )
    (tmp_path / ".cascade.yml").write_text("verify: {test: pytest}\n")
    for name in ("bench score.py", "fixture.txt"):
        (tmp_path / name).touch()
    sub = tmp_path / "src"
    sub.mkdir()
    spec = project_benchmark(sub)
    assert spec.direction == "minimize"
    assert set(spec.protected_paths(str(tmp_path))) == {
        ".cascade/agents.yaml",
        ".cascade.yml",
        "bench score.py",
        "fixture.txt",
    }


@pytest.mark.parametrize(
    "setting",
    [
        "{command: python3, direction: sideways}",
        "{direction: maximize}",
        "{command: pwd, direction: maximize, protect: [../file]}",
    ],
)
def test_invalid_benchmark_contract_identifies_setting(tmp_path, setting):
    (tmp_path / ".cascade.yml").write_text(f"workflows:\n  goal:\n    benchmark: {setting}\n")
    with pytest.raises(ValueError, match=r"workflows\.goal\.benchmark"):
        project_benchmark(tmp_path)
