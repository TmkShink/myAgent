from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from threading import Lock
from typing import Any, Protocol


class HookPoint(StrEnum):
    TASK_START = "task_start"
    TURN_START = "turn_start"
    BEFORE_MODEL = "before_model"
    AFTER_MODEL = "after_model"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"
    STATE_TRANSITION = "state_transition"
    ERROR = "error"
    TASK_END = "task_end"


@dataclass(slots=True, frozen=True)
class HarnessEvent:
    point: HookPoint
    session_id: str
    sequence: int
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["point"] = self.point.value
        return raw


@dataclass(slots=True, frozen=True)
class HookResult:
    allow: bool = True
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def deny(cls, reason: str, **metadata: Any) -> HookResult:
        return cls(False, reason, metadata)


class HarnessHook(Protocol):
    def on_event(self, event: HarnessEvent) -> HookResult | None: ...


class HookManager:
    """Ordered synchronous middleware chain with fail-closed pre-action hooks."""

    _PRE_ACTIONS = {HookPoint.BEFORE_MODEL, HookPoint.BEFORE_TOOL}

    def __init__(self, hooks: Iterable[HarnessHook] = ()) -> None:
        self._hooks = list(hooks)
        self._sequence = 0
        self._lock = Lock()

    def add(self, hook: HarnessHook) -> HarnessHook:
        self._hooks.append(hook)
        return hook

    def emit(self, point: HookPoint, session_id: str, **data: Any) -> HookResult:
        with self._lock:
            self._sequence += 1
            event = HarnessEvent(point, session_id, self._sequence, data)
        merged: dict[str, Any] = {}
        for hook in tuple(self._hooks):
            try:
                result = hook.on_event(event)
            except Exception as exc:
                if point in self._PRE_ACTIONS:
                    return HookResult.deny(
                        f"harness hook {type(hook).__name__} failed: {type(exc).__name__}: {exc}"
                    )
                continue
            if result is None:
                continue
            merged.update(result.metadata)
            if not result.allow:
                return HookResult(False, result.reason or "blocked by harness hook", merged)
        return HookResult(metadata=merged)


class JsonlTraceHook:
    """Write provider-neutral harness events without persisting obvious secrets."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def on_event(self, event: HarnessEvent) -> None:
        payload = _redact(event.to_dict())
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())


class MetricsHook:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.tool_successes = 0
        self.tool_failures = 0

    def on_event(self, event: HarnessEvent) -> None:
        key = event.point.value
        self.counts[key] = self.counts.get(key, 0) + 1
        if event.point is HookPoint.AFTER_TOOL:
            if event.data.get("success"):
                self.tool_successes += 1
            else:
                self.tool_failures += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "events": dict(self.counts),
            "tool_successes": self.tool_successes,
            "tool_failures": self.tool_failures,
        }


def _redact(value: Any, *, key: str = "") -> Any:
    lowered = key.lower()
    if any(marker in lowered for marker in ("secret", "token", "password", "api_key", "cookie")):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(item_key): _redact(item, key=str(item_key)) for item_key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return [_redact(item) for item in value]
    return value
