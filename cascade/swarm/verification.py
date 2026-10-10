"""Run checks without turning their side effects into the candidate patch."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .artifacts import is_churn


def _git(root, *args, data=None):
    return subprocess.run(["git", *args], cwd=root, input=data, capture_output=True,
                          timeout=30, check=True).stdout


def _sections(patch):
    """Patch sections keyed by their ``diff --git`` header line."""
    return {part.split(b"\n", 1)[0]: part for part in patch.split(b"diff --git ")[1:]}


def _path(header):
    """The new-side path of a ``a/x b/x`` header, quoted or not."""
    text = header.decode(errors="replace")
    if text.endswith('"'):
        return text[:-1].rpartition(' "b/')[2]
    return text.rpartition(" b/")[2]


def _rewritten(before, after):
    """Paths of the candidate that the check modified or deleted.

    A file the check created where neither HEAD nor the candidate had one is
    the check's output (.coverage, coverage/lcov.info, .hypothesis/): it is
    cleaned up without voiding the verdict, as is churn in caches, build
    output and lockfiles.
    """
    old, new = _sections(before), _sections(after)
    paths = []
    for header in old.keys() | new.keys():
        if old.get(header) == new.get(header):
            continue
        created = header not in old and b"\nnew file mode " in new[header]
        if not created and not is_churn(_path(header)):
            paths.append(_path(header))
    return sorted(paths)


def check_candidate(root, run):
    """Execute checks in a disposable worker, restoring its exact candidate.

    Dependencies and ignored caches remain warm between attempts. Changes to
    source by the verification command invalidate its verdict; lock/build churn
    is restored without being included in the worker's contribution. Binary and
    CRLF data stay bytes throughout. Ordinary user repositories are not reset.
    """
    if not (Path(root) / ".git").is_file():
        return run()
    head = _git(root, "rev-parse", "HEAD")
    index = _git(root, "diff", "--cached", "--binary", "HEAD")
    _git(root, "add", "-N", ".")
    before = _git(root, "diff", "--binary", "HEAD")
    output, code = "", 1
    changed = False
    try:
        output, code = run()
    finally:
        if _git(root, "rev-parse", "HEAD") != head:
            raise RuntimeError("Verification changed git history; the candidate was not accepted")
        _git(root, "add", "-N", ".")
        after = _git(root, "diff", "--binary", "HEAD")
        if before != after:
            changed = True
            # Compare patch sections, including modes/deletions/binary changes.
            rewritten = _rewritten(before, after)
            _git(root, "reset", "-q", "HEAD")
            _git(root, "restore", "--source=HEAD", "--worktree", "--", ".")
            _git(root, "clean", "-fdq")
            if before:
                _git(root, "apply", "--binary", "--whitespace=nowarn", "-", data=before)
            if index:
                _git(root, "apply", "--cached", "--binary", "--whitespace=nowarn", "-", data=index)
            if rewritten:
                shown = ", ".join(rewritten[:5]) + (", ..." if len(rewritten) > 5 else "")
                output += (f"\nVerification modified source or test files ({shown}); restored the "
                           "candidate. Use checks that do not rewrite source.")
                code = 1
        if not changed:
            # Remove intent-to-add marks introduced by the snapshot.
            _git(root, "reset", "-q", "HEAD")
            if index:
                _git(root, "apply", "--cached", "--binary", "--whitespace=nowarn", "-", data=index)
    return output, code
