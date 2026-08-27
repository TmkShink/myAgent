from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from craft_agent.core.state import AgentState


@dataclass(slots=True, frozen=True)
class BudgetLimits:
    max_turns: int
    max_cost_usd: float | None = None
    max_seconds: float | None = None


@dataclass(slots=True, frozen=True)
class BudgetDecision:
    allowed: bool
    reason: str = ""
    summary: str = ""


class BudgetController:
    def __init__(self, limits: BudgetLimits) -> None:
        if limits.max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if limits.max_cost_usd is not None and limits.max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive")
        if limits.max_seconds is not None and limits.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        self.limits = limits

    def start(self, state: AgentState, *, reset: bool = False) -> None:
        if reset or not state.task_started_at:
            state.task_started_at = datetime.now(UTC).isoformat()

    def elapsed_seconds(self, state: AgentState) -> float:
        if not state.task_started_at:
            return 0.0
        try:
            started = datetime.fromisoformat(state.task_started_at)
        except ValueError:
            return 0.0
        if started.tzinfo is None:
            started = started.replace(tzinfo=UTC)
        return max(0.0, (datetime.now(UTC) - started).total_seconds())

    def check(self, state: AgentState) -> BudgetDecision:
        if state.turn_count >= self.limits.max_turns:
            return BudgetDecision(False, "max_turns", "Maximum agent turns reached.")
        if (
            self.limits.max_cost_usd is not None
            and state.estimated_cost_usd >= self.limits.max_cost_usd
        ):
            return BudgetDecision(False, "max_cost", "Maximum estimated cost reached.")
        if (
            self.limits.max_seconds is not None
            and self.elapsed_seconds(state) >= self.limits.max_seconds
        ):
            return BudgetDecision(False, "max_time", "Maximum wall-clock time reached.")
        return BudgetDecision(True)

    def snapshot(self, state: AgentState) -> dict[str, float | int | None]:
        return {
            "turns_used": state.turn_count,
            "turns_limit": self.limits.max_turns,
            "cost_used_usd": state.estimated_cost_usd,
            "cost_limit_usd": self.limits.max_cost_usd,
            "elapsed_seconds": round(self.elapsed_seconds(state), 3),
            "seconds_limit": self.limits.max_seconds,
        }
