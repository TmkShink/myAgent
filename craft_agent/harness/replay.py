from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from craft_agent.core.events import Event


@dataclass(slots=True)
class ReplayReport:
    session_id: str
    event_count: int
    turns: int
    model_requests: int
    tool_requests: int
    tool_results: int
    phases: list[str] = field(default_factory=list)
    duplicate_tool_calls: list[str] = field(default_factory=list)
    duplicate_tool_results: list[str] = field(default_factory=list)
    unmatched_tool_calls: list[str] = field(default_factory=list)
    orphan_tool_results: list[str] = field(default_factory=list)
    success: bool | None = None
    terminal_reason: str | None = None
    summary: str = ""

    @property
    def valid(self) -> bool:
        return not any(
            (
                self.duplicate_tool_calls,
                self.duplicate_tool_results,
                self.unmatched_tool_calls,
                self.orphan_tool_results,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "valid": self.valid}


class SessionReplay:
    """Deterministically reconstruct and validate a persisted event trajectory."""

    def build(self, session_id: str, events: list[Event]) -> ReplayReport:
        requested: dict[str, str] = {}
        resolved: set[str] = set()
        orphaned: list[str] = []
        duplicate_calls: list[str] = []
        duplicate_results: list[str] = []
        phases: list[str] = []
        turns = 0
        model_requests = 0
        tool_request_count = 0
        tool_result_count = 0
        terminal: dict[str, Any] | None = None

        for event in events:
            if event.type == "model_request":
                model_requests += 1
                turns = max(turns, int(event.data.get("turn", 0)))
            elif event.type == "tool_requested":
                tool_request_count += 1
                call_id = str(event.data.get("id", ""))
                if call_id:
                    if call_id in requested:
                        duplicate_calls.append(call_id)
                    requested[call_id] = str(event.data.get("name", "unknown"))
                else:
                    duplicate_calls.append("<missing-id>")
            elif event.type == "tool_result":
                tool_result_count += 1
                call_id = str(event.data.get("tool_call_id", ""))
                if call_id not in requested:
                    orphaned.append(call_id or "<missing-id>")
                elif call_id in resolved:
                    duplicate_results.append(call_id)
                else:
                    resolved.add(call_id)
            elif event.type == "state_transition":
                phase = str(event.data.get("to", ""))
                if phase and (not phases or phases[-1] != phase):
                    phases.append(phase)
            elif event.type == "session_finished":
                terminal = event.data

        unmatched = [call_id for call_id in requested if call_id not in resolved]
        return ReplayReport(
            session_id=session_id,
            event_count=len(events),
            turns=turns,
            model_requests=model_requests,
            tool_requests=tool_request_count,
            tool_results=tool_result_count,
            phases=phases,
            duplicate_tool_calls=duplicate_calls,
            duplicate_tool_results=duplicate_results,
            unmatched_tool_calls=unmatched,
            orphan_tool_results=orphaned,
            success=None if terminal is None else bool(terminal.get("success")),
            terminal_reason=None if terminal is None else str(terminal.get("reason", "")),
            summary="" if terminal is None else str(terminal.get("summary", "")),
        )

    def timeline(self, events: list[Event]) -> list[str]:
        lines: list[str] = []
        for event in events:
            label = event.type
            if event.type == "model_request":
                label += f" turn={event.data.get('turn', '?')}"
            elif event.type == "tool_requested":
                label += f" {event.data.get('name', '?')} id={event.data.get('id', '?')}"
            elif event.type == "tool_result":
                result = event.data.get("result", {})
                success = result.get("success") if isinstance(result, dict) else None
                label += f" {event.data.get('name', '?')} success={success}"
            elif event.type == "state_transition":
                label += f" {event.data.get('from', '?')} -> {event.data.get('to', '?')}"
            elif event.type == "session_finished":
                label += f" success={event.data.get('success')} reason={event.data.get('reason')}"
            lines.append(f"{event.timestamp}  {label}")
        return lines
