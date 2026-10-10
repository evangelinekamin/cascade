import subprocess
from dataclasses import replace

from cascade.capabilities import format_doctor, run_doctor
from cascade.credentials import CredentialCheck


class _Config:
    def get_enabled_providers(self):
        return ["claude", "openai"]

    def get_permissions_config(self):
        return {"posture": "auto"}


def _which(name):
    return f"/fake/{name}" if name != "gemini" else None


def _runner(command, _timeout):
    text = {
        ("git", "--version"): "git version 2.50",
        ("git", "worktree", "-h"): "usage: git worktree add",
        ("claude", "--help"): "--print --output-format stream-json "
        "--permission-mode --dangerously-skip-permissions --add-dir",
        ("claude", "--version"): "claude 2.1",
        ("codex", "exec", "--help"): "codex exec --json --sandbox "
        "--dangerously-bypass-approvals-and-sandbox --add-dir resume",
        ("codex", "--version"): "codex 1.2",
    }.get(tuple(command), "")
    return subprocess.CompletedProcess(command, 0, stdout=text, stderr="")


def test_doctor_probes_and_caches_binary_capabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cascade.capabilities._binary_fingerprint",
        lambda _which: {"stable": True},
    )
    cache = tmp_path / "capabilities.json"
    first = run_doctor(
        _Config(), cache_path=cache, which=_which, runner=_runner,
        credential_check=lambda _config: (),
    )
    second = run_doctor(
        _Config(),
        cache_path=cache,
        which=_which,
        runner=lambda *_args: (_ for _ in ()).throw(AssertionError("cache missed")),
        credential_check=lambda _config: (),
    )

    assert first.ok and not first.cache_hit
    assert second.cache_hit
    assert second.permission_posture == "auto"
    assert "permission-bypass" in next(
        item for item in second.provider_clis if item.name == "claude"
    ).features
    gemini = next(item for item in second.provider_clis if item.name == "gemini")
    assert not gemini.available


def test_a_failing_credential_puts_doctor_in_need_of_attention(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cascade.capabilities._binary_fingerprint",
        lambda _which: {"stable": True},
    )
    dead = CredentialCheck(
        "openrouter", "rejected", source="OPENROUTER_API_KEY",
        detail="HTTP 401: User not found.", lanes=("router",),
    )
    seen = []

    def doctor(*checks):
        return run_doctor(
            _Config(), cache_path=tmp_path / "capabilities.json", which=_which,
            runner=_runner, credential_check=lambda config: seen.append(config) or checks,
        )

    report = doctor(dead)

    assert isinstance(seen[0], _Config)
    assert report.credentials == (dead,) and not report.ok
    assert format_doctor(report).startswith("Cascade doctor: needs attention")
    # Offline is not broken: an unreachable endpoint proves nothing about the key.
    assert doctor(replace(dead, state="unreachable", detail="timed out after 5s")).ok


def test_a_credential_check_that_breaks_does_not_take_the_report_with_it(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        "cascade.capabilities._binary_fingerprint",
        lambda _which: {"stable": True},
    )

    def broken(_config):
        raise PermissionError("[Errno 13] Permission denied: '/home/someone/.codex'")

    report = run_doctor(
        _Config(), cache_path=tmp_path / "capabilities.json", which=_which,
        runner=_runner, credential_check=broken,
    )

    assert report.git.available
    assert report.credentials == (
        CredentialCheck("credentials", "unverified", detail="check failed (PermissionError)"),
    )
