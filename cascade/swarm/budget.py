"""How much a run is allowed to spend before it stops and asks.

A cascade run costs several times a single solve. That is a quality purchase
rather than a saving, and it is fine right up until something goes structurally
wrong -- at which point a retry loop can burn twenty minutes of frontier calls
on a task that was never going to pass. A swarm that does that silently is a
cost incident, not a retry.

So the orchestrator picks a *tier*, not models. Which model does the work is
already decided by evidence: ``run_verified_task`` escalates when tests fail,
which is a better signal than anything a planner could guess up front. What the
planner does know is how big the job is, and that is exactly what a tier says.
"""

import threading
from dataclasses import dataclass, field

from ..context.cost_source import ESTIMATED, estimated_part


@dataclass(frozen=True)
class Budget:
    """The ceiling for one run."""

    tier: str
    max_tasks: int
    max_retries: int
    max_parallel: int
    max_cost: float
    # Tool-calling rounds one worker gets per attempt. A cascade task is a whole
    # unit of work -- "build this package", "refactor that module" -- and a
    # read-heavy one spends its first several rounds just reading. At the
    # chat-scale default of 15 such a task ran out of rounds before writing
    # anything and was reported, accurately but uselessly, as having changed
    # nothing.
    max_rounds: int = 40
    # Consecutive provider/transport failures on ONE task before it is abandoned.
    # A transport failure is retried like a test failure, because most are
    # transient; but a dead key or a removed model fails identically every time,
    # and without this cap it would spend the whole retry budget discovering
    # that. Two is enough to distinguish a blip from a broken lane.
    max_transport_failures: int = 2

    def exceeded_by(self, spent: float) -> bool:
        return self.max_cost > 0 and spent >= self.max_cost


# Deliberately few, and named for the size of the job rather than the money:
# "thorough" is a thing a user wants, "$4.00" is not.
TIERS: dict[str, Budget] = {
    "quick": Budget(
        tier="quick", max_tasks=3, max_retries=1, max_parallel=3, max_cost=1.0,
        max_rounds=25, max_transport_failures=2,
    ),
    "standard": Budget(
        tier="standard", max_tasks=6, max_retries=2, max_parallel=4, max_cost=4.0,
        max_rounds=40, max_transport_failures=2,
    ),
    # 24, not 12: a real decomposition of a multi-package repository runs to
    # fifteen or twenty tasks, and the ceiling that should stop a runaway run is
    # `max_cost`, which is checked against actual spend. Capping the task count
    # below what the work needs only pushes the orchestrator into bundling
    # unrelated work into one task, which is worse on every axis.
    "thorough": Budget(
        tier="thorough", max_tasks=24, max_retries=3, max_parallel=6, max_cost=12.0,
        max_rounds=80, max_transport_failures=3,
    ),
}

DEFAULT_TIER = "standard"


def budget_for(tier: str) -> Budget:
    """Resolve a tier name, falling back rather than failing.

    An orchestrator that invents a tier name should not take the run down with
    it; the standard tier is a safe reading of "some amount of work".
    """
    return TIERS.get((tier or "").strip().lower(), TIERS[DEFAULT_TIER])


@dataclass
class Spend:
    """Running total for one cascade run.

    Mutable on purpose: it is the one piece of a run that genuinely accumulates
    across threads, and every worker credits into it as calls complete. Which is
    also why it locks -- ``+=`` is a read-modify-write, so concurrent workers can
    interleave and lose an update, and a budget that silently undercounts is a
    budget that does not stop the run it was meant to stop.
    """

    budget: Budget
    cost: float = 0.0
    # The share of ``cost`` priced from the rate table rather than reported by a
    # provider. A run whose total is part arithmetic must be able to say so.
    estimated_cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    # Cached prompt tokens WITHIN input_tokens, kept split because they bill at
    # a fraction of fresh input and are most of the volume on a warm chain.
    cache_read: int = 0
    cache_write: int = 0
    # Round trips spent across every worker call. Tracked as its own term
    # because turn count predicts a run's cost better than any per-token rate.
    turns: int = 0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False,
    )

    def credit(
        self,
        cost: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        *,
        cost_source: str = ESTIMATED,
        cache_read: int = 0,
        cache_write: int = 0,
        turns: int = 0,
    ) -> None:
        with self._lock:
            self.cost += max(0.0, cost)
            self.estimated_cost += estimated_part(max(0.0, cost), cost_source)
            self.input_tokens += max(0, input_tokens)
            self.output_tokens += max(0, output_tokens)
            self.cache_read += max(0, cache_read)
            self.cache_write += max(0, cache_write)
            self.turns += max(0, turns)

    @property
    def exhausted(self) -> bool:
        return self.budget.exceeded_by(self.cost)

    @property
    def remaining(self) -> float:
        if self.budget.max_cost <= 0:
            return float("inf")
        return max(0.0, self.budget.max_cost - self.cost)

    def stop_reason(self) -> str:
        """Why a run halted, in terms the user can act on."""
        if not self.exhausted:
            return ""
        return (
            f"stopped at the {self.budget.tier} budget "
            f"(${self.cost:.2f} of ${self.budget.max_cost:.2f}). "
            f"Re-run with a larger budget to continue."
        )
