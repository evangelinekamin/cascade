"""Search and select a provider's exact model ID."""

import asyncio
from collections import Counter
from collections.abc import Iterator
from typing import ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from ..model_catalog import ModelChoice, configured_models, discover_models
from ..theme import PALETTE, get_provider_tint


def _openrouter_publisher(model: str) -> str:
    publisher, slash, _ = model.partition("/")
    return publisher.removeprefix("~") if slash else ""


class ModelPickerScreen(ModalScreen[ModelChoice | None]):
    DEFAULT_CSS = f"""
    ModelPickerScreen {{
        align: center middle;
    }}
    ModelPickerScreen > Vertical {{
        width: 92;
        max-width: 95%;
        height: 26;
        max-height: 90%;
        padding: 1 2;
        border: solid {PALETTE.accent};
        background: {PALETTE.bg};
    }}
    ModelPickerScreen OptionList {{
        height: 1fr;
        background: {PALETTE.bg};
        border: none;
    }}
    """

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("up", "move(-1)", "Up", show=False, priority=True),
        Binding("down", "move(1)", "Down", show=False, priority=True),
    ]

    def __init__(self, providers: dict, active: str, bindings: dict, *, cascade_mode: bool):
        super().__init__()
        self._providers = providers
        self._active = (
            active,
            getattr(getattr(providers.get(active), "config", None), "model", ""),
        )
        self._title = "General / Goal model" if cascade_mode else "Model"
        self._pending = set(providers)
        self._unavailable: set[str] = set()
        self._choices: dict[str, dict[str, ModelChoice]] = {}
        self._provider = next(iter(providers)) if len(providers) == 1 else None
        self._publisher: str | None = None
        self._parents: list[tuple[str, str]] = []
        self._entries: dict[str, str | ModelChoice] = {}
        for name, provider in providers.items():
            bound = [
                binding["model"] for binding in bindings.values() if binding["provider"] == name
            ]
            self._choices[name] = {}
            for model, label, source in configured_models(provider, bound):
                self._choices[name].setdefault(model, ModelChoice(name, model, label, source))

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="model-title")
            yield Input(placeholder="Search by model or provider", id="model-search")
            yield OptionList(id="model-results")
            yield Static(id="model-discovery")
            yield Static(id="model-keys")

    def on_mount(self) -> None:
        self.query_one(Input).focus()
        self._render_choices()
        for name, provider in self._providers.items():
            self.run_worker(self._discover(name, provider), exit_on_error=False)

    async def _discover(self, name: str, provider) -> None:
        try:
            rows = await asyncio.to_thread(discover_models, provider)
        except Exception:  # noqa: BLE001 -- one adapter must not hide other choices
            self._unavailable.add(name)
        else:
            if (
                getattr(provider, "last_acp_models", None) is not None
                and getattr(provider.config, "discover_models", True) is not False
            ):
                self._choices[name] = {
                    model: row
                    for model, row in self._choices[name].items()
                    if row.source != "cached"
                }
            for model, label in rows:
                self._choices[name][model] = ModelChoice(name, model, label, "discovered")
        self._pending.discard(name)
        self._render_choices()

    def _matching_entries(self, terms: list[str]) -> Iterator[tuple[str | ModelChoice, Text]]:
        def matches(row: ModelChoice) -> bool:
            text = f"{row.provider} {row.model} {row.label}".casefold()
            return all(term in text for term in terms)

        if self._provider is None:
            for name in sorted(self._choices, key=lambda n: (n != self._active[0], n)):
                rows = self._choices[name].values()
                count = sum(matches(row) for row in rows)
                if terms and not count and not all(term in name.casefold() for term in terms):
                    continue
                label = Text(f"▸ {name}", style=get_provider_tint(name))
                label.append(f"  {count} model{'s' if count != 1 else ''}", style=PALETTE.text_dim)
                if name == self._active[0]:
                    label.append(f"  ·  {self._active[1]}", style=PALETTE.text_dim)
                yield name, label
            return

        rows = sorted(
            self._choices[self._provider].values(),
            key=lambda row: (
                (row.provider, row.model) != self._active,
                row.source != "discovered",
            ),
        )
        # OpenRouter prefixes IDs with the publisher. Keep a large routed
        # catalog browsable, including IDs without a publisher prefix.
        if self._provider == "openrouter" and self._publisher is None and not terms:
            counts = Counter(_openrouter_publisher(row.model) for row in rows)
            for publisher, count in sorted(counts.items()):
                label = Text(f"▸ {publisher or 'Unprefixed models'}")
                label.append(f"  {count}", style=PALETTE.text_dim)
                yield publisher, label
            return

        for row in rows:
            if self._publisher is not None and _openrouter_publisher(row.model) != self._publisher:
                continue
            if not matches(row):
                continue
            label = Text(row.model)
            if row.label != row.model:
                label.append(f"  {row.label}", style=PALETTE.text_dim)
            if (row.provider, row.model) == self._active:
                label.append("  current", style=PALETTE.text_dim)
            if row.source == "cached":
                label.append("  cached", style=PALETTE.text_dim)
            elif row.source == "configured" and (row.provider, row.model) != self._active:
                label.append("  configured", style=PALETTE.text_dim)
            yield row, label

    def _render_choices(self, highlight: str | None = None) -> None:
        search = self.query_one(Input)
        results = self.query_one(OptionList)
        if highlight is None and results.highlighted is not None:
            highlight = results.get_option_at_index(results.highlighted).id
        self._entries.clear()
        options = []
        for entry, label in self._matching_entries(search.value.casefold().split()):
            key = repr(entry) if isinstance(entry, str) else repr((entry.provider, entry.model))
            self._entries[key] = entry
            options.append(Option(label, id=key))
        results.clear_options().add_options(options)
        if highlight is not None and highlight in self._entries:
            results.highlighted = results.get_option_index(highlight)
        else:
            results.highlighted = 0 if options else None
        title = self._title
        if self._provider is not None:
            title += f" / {self._provider}"
        if self._publisher is not None:
            title += f" / {self._publisher or 'Unprefixed models'}"
        self.query_one("#model-title", Static).update(Text(title, style=f"bold {PALETTE.accent}"))
        search.placeholder = (
            "Search providers or models" if self._provider is None else "Search models"
        )
        escape = "back" if self._parents else "close"
        self.query_one("#model-keys", Static).update(
            f"↑/↓ move  ·  Enter open/select  ·  Esc {escape}"
        )
        statuses = []
        scope = set(self._providers) if self._provider is None else {self._provider}
        if pending := self._pending & scope:
            statuses.append("Looking up " + ", ".join(sorted(pending)))
        if unavailable := self._unavailable & scope:
            statuses.append("Catalog unavailable for " + ", ".join(sorted(unavailable)))
        if not options and not pending:
            statuses.append("No matching models")
        self.query_one("#model-discovery", Static).update(Text("  ·  ".join(statuses)))

    def on_input_changed(self, event: Input.Changed) -> None:
        self._render_choices()

    def _select(self, key: str | None) -> None:
        if key is None or key not in self._entries:
            return
        entry = self._entries[key]
        if isinstance(entry, ModelChoice):
            self.dismiss(entry)
            return
        search = self.query_one(Input)
        self._parents.append((search.value, key))
        if self._provider is None:
            self._provider = entry
            if search.value.strip() and all(
                term in entry.casefold() for term in search.value.casefold().split()
            ):
                search.value = ""
        else:
            self._publisher = entry
        self._render_choices()
        search.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        results = self.query_one(OptionList)
        if results.highlighted is not None:
            self._select(results.get_option_at_index(results.highlighted).id)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self._select(event.option_id)

    def action_move(self, step: int) -> None:
        options = self.query_one(OptionList)
        if step < 0:
            options.action_cursor_up()
        else:
            options.action_cursor_down()

    def action_cancel(self) -> None:
        if not self._parents:
            self.dismiss(None)
            return
        query, key = self._parents.pop()
        if self._publisher is not None:
            self._publisher = None
        else:
            self._provider = None
        search = self.query_one(Input)
        search.value = query
        self._render_choices(highlight=key)
        search.focus()
