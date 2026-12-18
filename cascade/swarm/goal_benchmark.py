"""Project settings for Goal's optional measured optimization loop."""

import hashlib
import json
import os
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml


def project_config_paths(start=None) -> list[Path]:
    """Project settings in lookup order, stopping at the repository root."""
    root = Path(start or ".").resolve()
    primary = None
    agent_configs = []
    for parent in (root, *root.parents):
        candidate = parent / ".cascade.yml"
        if primary is None and candidate.is_file():
            primary = candidate
        agent_file = parent / ".cascade" / "agents.yaml"
        if agent_file.is_file():
            agent_configs.append(agent_file)
        if (parent / ".git").exists():
            break
    return ([primary] if primary else []) + agent_configs


@dataclass(frozen=True)
class GoalBenchmark:
    command: str
    direction: str
    protect: tuple[str, ...] = ()

    def protected_paths(self, worktree: str) -> tuple[str, ...]:
        """Pin the benchmark entry point and any declared fixtures to their baseline."""
        root = Path(worktree).resolve()
        paths = list(self.protect)
        args = shlex.split(self.command)
        entry = args[0]
        if Path(entry).name.startswith(("python", "node", "ruby", "bash")) or entry == "sh":
            entry = next(iter(args[1:2]), "")
        if entry and not Path(entry).is_absolute() and (root / entry).is_file():
            paths.append(entry)
        paths.extend(str(p.relative_to(root)) for p in project_config_paths(root))
        protected = set()
        for name in paths:
            path = root / name
            resolved = path.resolve()
            if not resolved.is_relative_to(root) or resolved == root or not path.exists():
                raise ValueError(f"Benchmark protection requires an existing project path: {name}")
            protected.update(
                (path.relative_to(root).as_posix(), resolved.relative_to(root).as_posix())
            )
        return tuple(sorted(protected))


def project_benchmark(start=None) -> GoalBenchmark | None:
    """Read an objective evaluator once, before creating or editing candidates."""
    for path in project_config_paths(start):
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
        workflows = data.get("workflows") if isinstance(data, dict) else None
        goal = workflows.get("goal") if isinstance(workflows, dict) else None
        if not isinstance(goal, dict) or "benchmark" not in goal:
            continue
        spec = goal["benchmark"]
        setting = f"{path}: workflows.goal.benchmark"
        if not isinstance(spec, dict) or not spec:
            raise ValueError(f"{setting} must specify command and direction")
        command = spec.get("command")
        direction = spec.get("direction")
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"{setting}.command must be a nonempty shell command")
        if direction not in ("minimize", "maximize"):
            raise ValueError(f"{setting}.direction must be minimize or maximize")
        protect = spec.get("protect", [])
        if not isinstance(protect, list) or any(
            not isinstance(item, str)
            or not item.strip()
            or Path(item).is_absolute()
            or ".." in Path(item).parts
            for item in protect
        ):
            raise ValueError(f"{setting}.protect must list project-relative files or directories")
        return GoalBenchmark(command.strip(), direction, tuple(protect))
    return None


def _publish(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_benchmark_best(
    worktree: str,
    *,
    benchmark: GoalBenchmark,
    baseline: str,
    patch: bytes,
    score: str,
    iteration: int,
    measurements: tuple[str, ...],
) -> str:
    """Publish an immutable patch before advancing the pointer to the best result."""
    from ..runtime import ensure_private_dir

    directory = ensure_private_dir(Path(worktree).parent / "goal-results")
    digest = hashlib.sha256(patch).hexdigest()
    artifact = directory / f"{digest}.patch"
    _publish(artifact, patch)
    receipt = directory / "best.json"
    data = {
        "version": 1,
        "worktree": worktree,
        "baseline_ref": baseline,
        "command": benchmark.command,
        "direction": benchmark.direction,
        "patch": artifact.name,
        "sha256": digest,
        "score": score,
        "attempt": iteration,
        "measurements": measurements,
    }
    _publish(receipt, json.dumps(data, indent=2).encode())
    return str(receipt)
