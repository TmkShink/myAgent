from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

EventType = Literal[
    "user_message",
    "model_request",
    "model_response",
    "tool_requested",
    "permission_decision",
    "tool_result",
    "state_transition",
    "context_compacted",
    "checkpoint_created",
    "error",
    "session_finished",
    "state_snapshot",
]


@dataclass(slots=True)
class Event:
    type: EventType
    data: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Event:
        return cls(
            type=raw["type"],
            data=raw.get("data", {}),
            id=raw.get("id", str(uuid4())),
            timestamp=raw.get("timestamp", datetime.now(UTC).isoformat()),
        )
