"""Background git status checks never take the user's index lock.

`git status` refreshes the index opportunistically, holding .git/index.lock
while it does. These checks run with a 1-2 s timeout, and subprocess.run
kills a git that overruns it -- still holding the lock, which then breaks
the user's next commit ("index.lock exists"). On 2026-10-28 a test run left
exactly that lock in this repository. --no-optional-locks is git's switch
for background status checks.
"""

import subprocess

from cascade.widgets import header, status_bar


def _status_calls(monkeypatch, module, run):
    seen = []

    def fake(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="main\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake)
    run()
    return [argv for argv in seen if "status" in argv]


def test_the_welcome_header_status_check_takes_no_lock(monkeypatch, tmp_path):
    calls = _status_calls(monkeypatch, header, lambda: header._project_snapshot(str(tmp_path)))

    assert calls and all("--no-optional-locks" in argv for argv in calls)


def test_the_status_bar_dirty_check_takes_no_lock(monkeypatch):
    calls = _status_calls(monkeypatch, status_bar, status_bar._git_info)

    assert calls and all("--no-optional-locks" in argv for argv in calls)
