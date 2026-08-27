from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from craft_agent.core.state import AgentState

from .budget import BudgetController, BudgetLimits
from .events import HarnessHook, HookManager, HookPoint, HookResult, JsonlTraceHook, MetricsHook


class AgentHarness:
    """Owns policy hooks, execution budgets, metrics, and optional neutral traces."""

    def __init__(
        self,
        *,
        budget: BudgetController,
        hooks: Iterable[HarnessHook] = (),
        trace_path: str | Path | None = None,
    ) -> None:
        self.budget = budget
        self.metrics = MetricsHook()
        builtins: list[HarnessHook] = [self.metrics]
        if trace_path is not None:
            builtins.append(JsonlTraceHook(trace_path))
        self.hooks = HookManager([*builtins, *hooks])
        self.trace_path = Path(trace_path) if trace_path is not None else None

    @classmethod
    def create(
        cls,
        *,
        max_turns: int,
        max_cost_usd: float | None = None,
        max_seconds: float | None = None,
        hooks: Iterable[HarnessHook] = (),
        trace_path: str | Path | None = None,
    ) -> AgentHarness:
        return cls(
            budget=BudgetController(BudgetLimits(max_turns, max_cost_usd, max_seconds)),
            hooks=hooks,
            trace_path=trace_path,
        )

    def emit(self, point: HookPoint, state: AgentState, **data: Any) -> HookResult:
        return self.hooks.emit(point, state.session_id, **data)

    def snapshot(self, state: AgentState) -> dict[str, Any]:
        return {
            "budget": self.budget.snapshot(state),
            "metrics": self.metrics.snapshot(),
            "trace_path": str(self.trace_path) if self.trace_path is not None else None,
        }
