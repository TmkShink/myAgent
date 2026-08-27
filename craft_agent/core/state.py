from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class AgentPhase(StrEnum):
    INSPECT = "inspect"
    PLAN = "plan"
    EXECUTE = "execute"
    VERIFY = "verify"
    REPAIR = "repair"
    REVIEW = "review"
    DONE = "done"
    FAILED = "failed"


class PlanStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass(slots=True)
class PlanItem:
    step: str
    status: PlanStatus = PlanStatus.PENDING
    evidence: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PlanItem:
        return cls(
            step=raw["step"],
            status=PlanStatus(raw.get("status", "pending")),
            evidence=raw.get("evidence"),
        )


@dataclass(slots=True)
class AgentState:
    workspace: str
    session_id: str = field(default_factory=lambda: str(uuid4()))
    current_task: str = ""
    run_mode: str = "execute"
    permission_mode: str = "standard"
    provider: str = "openai"
    model_name: str = ""
    phase: AgentPhase = AgentPhase.INSPECT
    messages: list[dict[str, Any]] = field(default_factory=list)
    plan_items: list[PlanItem] = field(default_factory=list)
    turn_count: int = 0
    task_started_at: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    consecutive_errors: int = 0
    repeated_call_count: int = 0
    last_call_fingerprint: str | None = None
    modified_files: set[str] = field(default_factory=set)
    reviewed_files: set[str] = field(default_factory=set)
    verification_runs: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_id: str | None = None
    summary: str = ""
    conversation_summary: str = ""
    compacted_message_count: int = 0
    terminal_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["phase"] = self.phase.value
        raw["modified_files"] = sorted(self.modified_files)
        raw["reviewed_files"] = sorted(self.reviewed_files)
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AgentState:
        state = cls(workspace=raw["workspace"], session_id=raw["session_id"])
        state.phase = AgentPhase(raw.get("phase", "inspect"))
        state.current_task = raw.get("current_task", "")
        state.run_mode = raw.get("run_mode", "execute")
        state.permission_mode = raw.get("permission_mode", "standard")
        state.provider = raw.get("provider", "openai")
        state.model_name = raw.get("model_name", "")
        state.messages = raw.get("messages", [])
        state.plan_items = [PlanItem.from_dict(item) for item in raw.get("plan_items", [])]
        state.turn_count = raw.get("turn_count", 0)
        state.task_started_at = raw.get("task_started_at")
        state.input_tokens = raw.get("input_tokens", 0)
        state.output_tokens = raw.get("output_tokens", 0)
        state.estimated_cost_usd = raw.get("estimated_cost_usd", 0.0)
        state.consecutive_errors = raw.get("consecutive_errors", 0)
        state.repeated_call_count = raw.get("repeated_call_count", 0)
        state.last_call_fingerprint = raw.get("last_call_fingerprint")
        state.modified_files = set(raw.get("modified_files", []))
        state.reviewed_files = set(raw.get("reviewed_files", []))
        state.verification_runs = raw.get("verification_runs", [])
        state.checkpoint_id = raw.get("checkpoint_id")
        state.summary = raw.get("summary", "")
        state.conversation_summary = raw.get("conversation_summary", "")
        state.compacted_message_count = raw.get("compacted_message_count", 0)
        state.terminal_reason = raw.get("terminal_reason")
        return state

    @property
    def all_plan_items_completed(self) -> bool:
        return bool(self.plan_items) and all(
            item.status is PlanStatus.COMPLETED for item in self.plan_items
        )
