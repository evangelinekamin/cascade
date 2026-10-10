"""Who does what in a `/cascade` run.

A run needs a model to plan it, models to do the work, and a model to check the
work. Those are the same three judgements the mode bindings already encode --
plan/build/test exist precisely because plan wants reasoning, build wants a good
cheap coder, and test wants a second opinion from another family. Giving the
roles their own configuration table would duplicate that and let the two drift,
so the roles read the bindings instead. Retune the build model and the workers
follow.

Recon is deliberately not in that scheme. Which model reads a repository fastest
and most faithfully is measurable rather than a matter of taste, so Cascade picks
it centrally (alongside the router, in the orchestration config) and the user
never has to have an opinion.
"""

from dataclasses import dataclass

from ..models import NAME_WIDTH, display_name

ROUTER = "router"
ORCHESTRATOR = "orchestrator"
WORKER = "worker"
VERIFIER = "verifier"
RECON = "recon"

# The mode each role borrows from. Order is the order a run uses them, which is
# also the order they are shown in.
#
# Escalation is NOT in here, though it was. "What takes over when the cheap
# worker cannot get the tests green" and "what model do I want in test mode"
# read like the same question and are not: test mode is a chat lane the user
# picks for its own reasons, while escalation is a rung on a ladder above the
# worker. Tying them meant retuning one silently retuned the other in a
# direction that made no sense. It gets its own setting, alongside recon.
ROLE_MODES: dict[str, str] = {
    ORCHESTRATOR: "plan",
    WORKER: "build",
}

# What each role is for, in the user's terms rather than ours.
#
# Note what the verifier is NOT: the project's checks are run by the harness, not
# by a model, so calling it "the model that runs the tests" would be a
# comfortable description of something that never happens. What it actually does
# is take over a task the worker could not get green -- which is also why it
# wants to be a different model family from the worker. A second opinion from
# the same family tends to make the same mistake twice.
ROLE_PURPOSE: dict[str, str] = {
    ROUTER: "decides what kind of work each prompt is",
    ORCHESTRATOR: "breaks the request into tasks and orders them",
    WORKER: "does the work, one task at a time, in its own worktree",
    VERIFIER: "takes over a task the worker could not get past the tests",
    RECON: "reads the repository before planning starts",
}


@dataclass(frozen=True)
class Role:
    """One participant in a run, and where its model came from.

    ``source`` is the provenance -- ``mode:build`` or ``cascade`` -- so the UI
    can tell the user which knob to turn instead of leaving them to guess.
    """

    name: str
    provider: str
    model: str
    source: str

    @property
    def purpose(self) -> str:
        return ROLE_PURPOSE.get(self.name, "")


def resolve_roles(config) -> dict[str, Role]:
    """Resolve every role against the user's live configuration.

    Reads through ``ConfigManager`` rather than the defaults in
    ``cascade.models`` so that per-mode overrides -- the ``modes:`` block and
    the /model picker -- are honoured. A run must use the models the user
    believes it is using.
    """
    roles = {
        name: Role(
            name=name,
            provider=config.get_mode_provider(mode),
            model=config.get_model_for(config.get_mode_provider(mode), mode),
            source=f"mode:{mode}",
        )
        for name, mode in ROLE_MODES.items()
    }
    orchestration = config.get_orchestration_config()
    roles[RECON] = Role(
        name=RECON,
        provider=orchestration["recon_provider"],
        model=orchestration["recon_model"],
        source="cascade",
    )
    # Falls back to the test binding only so an existing config keeps working;
    # set escalation_model to decouple the two.
    escalation_model = str(orchestration.get("escalation_model") or "").strip()
    escalation_provider = str(orchestration.get("escalation_provider") or "").strip()
    if escalation_model or escalation_provider:
        roles[VERIFIER] = Role(
            name=VERIFIER,
            provider=escalation_provider or "openrouter",
            model=escalation_model or config.get_model_for(escalation_provider, "test"),
            source="cascade",
        )
    else:
        provider = config.get_mode_provider("test")
        roles[VERIFIER] = Role(
            name=VERIFIER,
            provider=provider,
            model=config.get_model_for(provider, "test"),
            source="mode:test",
        )
    return roles


def resolve_router(config) -> Role:
    """The lane that classifies every prompt before anything else runs.

    Display-only: nothing here dispatches the router, which lives in the
    routing path. It is resolved as a Role anyway because it IS one -- it is
    the first participant of every turn and it spends real tokens, and a role
    listing that omits it describes a machine the user cannot account for.
    """
    orchestration = config.get_orchestration_config()
    return Role(
        name=ROUTER,
        provider=str(orchestration.get("router_provider") or "openrouter"),
        model=str(orchestration.get("router_model") or ""),
        source="cascade",
    )


# The order every surface writes a participant in, and the width of each cell.
# Universal Principles, Consistency pp.1996-1997: /status, /providers and
# /cascade were printing the same triple in three different orders, so a reader
# had to re-learn the line on each screen. One order, one set of widths.
_LANE_COLUMNS: tuple[int, ...] = (13, NAME_WIDTH, 12, 18)


def format_participant_line(
    role: str, model: str, lane: str, source: str = "", note: str = "",
) -> str:
    """One participant, in the one column order: role, model, lane, source.

    The model is its display name rather than its id -- the id is a routing
    key, and a reader comparing lines wants the thing's name. A trailing
    *note* (a purpose, a mode) rides in a free-width fifth cell.
    """
    cells = [role, display_name(model) or "—", lane, f"from {source}" if source else ""]
    padded = [
        value.ljust(width) for value, width in zip(cells, _LANE_COLUMNS)
    ]
    return " ".join([*padded, note]).rstrip()


def describe_roles(config) -> list[str]:
    """One line per role: what it does, what runs it, and which knob set it."""
    roles = dict(resolve_roles(config))
    roles[ROUTER] = resolve_router(config)
    # Run order, which is also reading order: classify, plan, scout, work,
    # escalate.
    order = (ROUTER, ORCHESTRATOR, RECON, WORKER, VERIFIER)
    return [
        format_participant_line(
            roles[name].name, roles[name].model, roles[name].provider,
            source=roles[name].source, note=roles[name].purpose,
        )
        for name in order
        if name in roles
    ]
