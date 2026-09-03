"""Boot dashboard: project, provider, and resume instrument checks."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.text import Text
from textual._context import NoActiveAppError
from textual.widgets import Static

from ..commands import live_mode_bindings
from ..theme import MODES, PALETTE, PROVIDER_ORDER, get_provider_tint
from ..ui.banner import render_banner
from ..ui.ledger import fields, section_rule, stack


def _project_snapshot(cwd: str) -> dict[str, str | bool]:
    root = Path(cwd)
    branch = ""
    changed = 0
    untracked = 0
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1,
        ).stdout.splitlines()
        changed = sum(1 for line in status if not line.startswith("??"))
        untracked = sum(1 for line in status if line.startswith("??"))
    except Exception:
        pass
    if (root / "pyproject.toml").exists():
        runtime, tests = "python · uv", "pytest -q"
    elif (root / "package.json").exists():
        runtime, tests = "node · npm", "npm test"
    elif (root / "Cargo.toml").exists():
        runtime, tests = "rust · cargo", "cargo test"
    else:
        runtime, tests = "project", "—"
    return {
        "name": root.name or str(root),
        "path": "~" + str(root)[len(str(Path.home())):] if str(root).startswith(str(Path.home())) else str(root),
        "runtime": runtime,
        "branch": branch or "not a git repo",
        "changes": f"{changed} changed · {untracked} untracked",
        "tree": "dirty tree" if changed or untracked else "clean tree",
        "dirty": bool(changed or untracked),
        "tests": tests,
    }


def _relative_time(value: str) -> str:
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        delta = datetime.now(timezone.utc) - stamp.astimezone(timezone.utc)
        if delta.days >= 2:
            return f"{delta.days}d ago"
        if delta.days == 1:
            return "yesterday"
        hours = max(0, int(delta.total_seconds() // 3600))
        return f"{hours}h ago" if hours else "just now"
    except Exception:
        return "recently"


class WelcomeHeader(Static):
    """Responsive first-frame dashboard; hidden after the first prompt."""

    DEFAULT_CSS = f"""
    WelcomeHeader {{
        height: auto;
        width: 100%;
        padding: 1 0;
        background: {PALETTE.bg};
    }}
    """

    def __init__(
        self,
        active_provider: str = "kimi",
        providers: dict | None = None,
        version: str = "0.3.0",
        sessions: list[dict] | None = None,
        session_total: int = 0,
        first_launch: bool = False,
        cwd: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._active_provider = active_provider
        self._providers = providers or {}
        self._version = version
        self._sessions = list(sessions or [])[:3]
        self._session_total = max(session_total, len(self._sessions))
        self._first_launch = first_launch
        self._wordmark_stage = 3
        self._wordmark_timer = None
        self._project = _project_snapshot(cwd or os.getcwd())
        self._probes: dict[str, tuple[bool, int] | None] = {
            name: None for name in self._providers
        }

    @property
    def resumable_sessions(self) -> tuple[dict, ...]:
        return tuple(self._sessions)

    def set_active(self, provider: str) -> None:
        self._active_provider = provider
        self.refresh()

    def on_mount(self) -> None:
        # Each provider resolves independently; the initial frame already shows
        # an ellipsis and never waits for the 600 ms probe budget.
        for name, provider in self._providers.items():
            self.run_worker(
                lambda n=name, p=provider: self._probe(n, p),
                thread=True,
                exclusive=False,
                group=f"provider-probe-{name}",
            )
        no_motion = bool(
            os.environ.get("NO_COLOR")
            or os.environ.get("CASCADE_NO_MOTION")
            or not getattr(sys.stderr, "isatty", lambda: False)()
        )
        if self._first_launch and not no_motion:
            self._wordmark_stage = 1
            self._wordmark_timer = self.set_interval(0.08, self._reveal_wordmark)

    def _reveal_wordmark(self) -> None:
        self._wordmark_stage += 1
        if self._wordmark_stage >= 3 and self._wordmark_timer is not None:
            self._wordmark_stage = 3
            self._wordmark_timer.stop()
            self._wordmark_timer = None
        self.refresh()

    def _probe(self, name: str, provider) -> None:
        started = time.monotonic()
        try:
            healthy = bool(provider.validate())
        except Exception:
            healthy = False
        latency = min(9999, int((time.monotonic() - started) * 1000))
        try:
            self.app.call_from_thread(self._set_probe, name, healthy, latency)
        except Exception:
            pass

    def _set_probe(self, name: str, healthy: bool, latency: int) -> None:
        self._probes[name] = (healthy, latency)
        self.refresh()

    def render(self) -> Text:
        width = max(1, self.size.width or 100)
        lines: list[Text] = [
            render_banner(
                version=self._version,
                first_launch=self._first_launch,
                reveal_rows=self._wordmark_stage,
            ),
            Text(),
            section_rule("project", width),
            *self._project_rows(width),
            Text(),
            section_rule("providers", width, hint="/model to switch"),
            *self._provider_rows(width),
        ]
        if self._sessions:
            lines.extend([
                Text(),
                section_rule(
                    "resume",
                    width,
                    hint=f"/history for all {self._session_total}",
                ),
                *self._resume_rows(width),
            ])
        return stack(lines)

    def _project_rows(self, width: int) -> list[Text]:
        p = self._project
        specs = [
            ("", p["name"], p["path"], p["runtime"], False),
            ("", p["branch"], p["changes"], p["tree"], bool(p["dirty"])),
            ("", "tests", p["tests"], "not run yet", False),
        ]
        rows = []
        for index, (label, first, second, third, warn) in enumerate(specs):
            rows.append(fields([
                (label, min(12, width), PALETTE.text_dim, "left"),
                (first, min(26, max(0, width - 12)), f"bold {PALETTE.bright}" if index == 0 else PALETTE.text, "left"),
                (second, min(38, max(0, width - 38)), PALETTE.text, "left"),
                (third, max(0, width - 76), PALETTE.warn if warn else PALETTE.text_dim, "left"),
            ], fill=width))
        return rows

    def _provider_rows(self, width: int) -> list[Text]:
        table = ProviderGhostTable(self._providers, self._active_provider)
        table._probes = self._probes
        return table.rows(width)

    def _resume_rows(self, width: int) -> list[Text]:
        rows = []
        for index, session in enumerate(self._sessions):
            title = str(session.get("title") or "untitled session")
            count = int(session.get("message_count") or 0)
            action = "↵ resume" if index == 0 else ""
            rows.append(fields([
                ("", min(4, width), None, "left"),
                (_relative_time(str(session.get("updated_at") or "")), min(10, max(0, width - 4)), PALETTE.text_dim, "left"),
                (str(session.get("id") or ""), min(18, max(0, width - 14)), PALETTE.bright if index == 0 else PALETTE.text, "left"),
                (title, min(56, max(0, width - 32)), PALETTE.text, "left"),
                (f"{count} msgs", min(20, max(0, width - 88)), PALETTE.text_dim, "left"),
                (action, max(0, width - 108), PALETTE.accent, "left"),
            ], fill=width))
        return rows


class ProviderGhostTable(Static):
    """Borderless provider ledger, including unavailable bindings."""

    DEFAULT_CSS = """
    ProviderGhostTable {
        width: 100%;
        height: auto;
    }
    """

    def __init__(
        self,
        providers: dict | None = None,
        active_provider: str = "kimi",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._providers = providers or {}
        self._active_provider = active_provider
        self._probes: dict[str, tuple[bool, int] | None] = {}

    def set_active(self, provider: str) -> None:
        self._active_provider = provider
        self.refresh()

    def _mode_labels(self) -> dict[str, list[str]]:
        """Provider -> the modes bound to it, from the live table.

        WelcomeHeader builds a throwaway table for its own rows, so the app is
        reached through the context rather than the DOM; with no app at all
        (unit tests) the static table stands in.
        """
        try:
            app = self.app
        except NoActiveAppError:
            bindings = MODES
        else:
            bindings = live_mode_bindings(getattr(app, "cli_app", None))
        labels: dict[str, list[str]] = {}
        for mode, binding in bindings.items():
            labels.setdefault(binding["provider"], []).append(mode)
        return labels

    def rows(self, width: int) -> list[Text]:
        result = []
        mode_labels = self._mode_labels()
        # A live binding may name a provider the theme's order does not carry.
        # Seeding the rows from the order alone would drop that lane's label
        # with no row to hold it, so the bound providers join the order.
        bound = [name for name in mode_labels if name not in PROVIDER_ORDER]
        for name in (*PROVIDER_ORDER, *sorted(bound)):
            provider = self._providers.get(name)
            configured = provider is not None
            active = configured and name == self._active_provider
            model = str(getattr(getattr(provider, "config", None), "model", "") or "—")
            probe = self._probes.get(name)
            latency = "…" if configured and probe is None else (
                f"{probe[1]}ms" if probe and probe[0] else "—"
            )
            auth = "configured" if configured else "no key"
            # Each fact stands on its own: the active provider says so even
            # when a config has rebound every mode away from it, and a lane
            # bound to a provider with no key still shows next to that key's
            # absence rather than vanishing behind it.
            state = " · ".join(
                (["active"] if active else [])
                + ([] if configured else ["not configured"])
                + mode_labels.get(name, [])
            )
            # An unconfigured lane is quieter than a live one but it is still
            # a row of data the reader has to read -- so it bottoms out at the
            # quietest readable tier, not at the 3.0:1 hint tier.
            base = PALETTE.bright if active else PALETTE.text if configured else PALETTE.muted
            tint = get_provider_tint(name) if configured else PALETTE.ghost
            row = fields([
                ("", min(2, width), None, "left"),
                ("▌", min(2, max(0, width - 2)), tint, "left"),
                (name, min(12, max(0, width - 4)), base, "left"),
                (model, min(32, max(0, width - 16)), base, "left"),
                (auth, min(14, max(0, width - 48)), PALETTE.text_dim if configured else PALETTE.muted, "left"),
                # Trailing spaces: a right-aligned value would otherwise end
                # flush against the state column and read as one word.
                (f"{latency}  ", min(10, max(0, width - 62)), PALETTE.text_dim if configured else PALETTE.muted, "right"),
                (state, max(0, width - 72), PALETTE.accent if active else PALETTE.text_dim if configured else PALETTE.muted, "left"),
            ], fill=width)
            if active:
                row.stylize(f"on {PALETTE.surface}")
            result.append(row)
        return result

    def render(self) -> Text:
        return stack(self.rows(max(1, self.size.width or 100)))
