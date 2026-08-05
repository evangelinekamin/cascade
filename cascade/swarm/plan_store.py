"""Keeping the plans a launch produced.

A plan is the expensive part of a cascade. The orchestrator reads the
repository, argues with the user and writes a self-contained prompt per task,
and that conversation costs real money -- far more than the run it starts. When
a run then dies on a bug in the harness, re-deriving the identical plan is
paying twice for the same thinking.

So every validated launch is written to disk before the run begins. Replaying
one skips the orchestrator entirely: the plan was already checked for cycles,
dangling dependencies and ownership collisions on the way in, and none of that
depends on the conversation that produced it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

_KEEP = 50


def plans_root() -> Path:
    """Where saved plans live.

    ``CASCADE_PLAN_ROOT`` redirects the store wholesale, which is what the test
    suite uses: launching is what saves a plan, so without an override every
    test that exercises a launch would deposit junk in the user's real store
    and bury the plans they actually want to replay.
    """
    override = os.environ.get("CASCADE_PLAN_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache_home).expanduser() if xdg_cache_home else Path.home() / ".cache"
    return base / "cascade" / "plans"


def save_plan(payload: dict, prompt: str = "") -> str:
    """Write a launch payload, returning its path (empty string if it could not).

    Never raises: failing to save a plan is a lost convenience, and taking down
    a run the user is paying for to report it would be the worse trade.
    """
    try:
        root = plans_root()
        root.mkdir(parents=True, exist_ok=True)
        # Second-resolution timestamps collide exactly when a failed run is
        # relaunched promptly, and overwriting the earlier plan would lose the
        # thing this module exists to keep. The ordinal is always present and
        # always padded so that every name has one shape -- sorting by name is
        # then the same as sorting by age, which is what `latest_plan` needs.
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        ordinal = 1
        path = root / f"{stamp}-{ordinal:02d}.json"
        while path.exists():
            ordinal += 1
            path = root / f"{stamp}-{ordinal:02d}.json"
        record = {**payload, "prompt": prompt}
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        _prune(root)
        return str(path)
    except Exception:
        return ""


def saved_plans() -> list[Path]:
    """Every saved plan, newest first."""
    try:
        return sorted(plans_root().glob("*.json"), reverse=True)
    except Exception:
        return []


def latest_plan() -> str:
    """Path of the most recently saved plan, or an empty string."""
    plans = saved_plans()
    return str(plans[0]) if plans else ""


def _prune(root: Path) -> None:
    for stale in sorted(root.glob("*.json"), reverse=True)[_KEEP:]:
        stale.unlink(missing_ok=True)
