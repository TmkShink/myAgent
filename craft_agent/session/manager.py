from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from craft_agent.core.events import Event
from craft_agent.core.state import AgentState

from .store import EventStore, StateStore


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_id: str
    workspace: str
    phase: str
    updated_at: str
    event_count: int
    summary: str = ""


@dataclass(slots=True)
class Session:
    state: AgentState
    events: list[Event]


class SessionManager:
    """Create, list, resume, and replay persisted agent sessions."""

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()

    def create(self, state: AgentState) -> AgentState:
        self._session_dir(state.session_id).mkdir(parents=True, exist_ok=False)
        self.state_store(state.session_id).save(state)
        return state

    create_session = create

    def append(self, session_id: str, event: Event | dict[str, object]) -> None:
        self.event_store(session_id).append(event)

    append_event = append

    def save(self, state: AgentState) -> None:
        self._session_dir(state.session_id).mkdir(parents=True, exist_ok=True)
        self.state_store(state.session_id).save(state)

    save_state = save

    def resume(self, session_id: str) -> AgentState:
        snapshot = self.state_store(session_id).load()
        for event in reversed(self.event_store(session_id).load()):
            if event.type == "state_snapshot" and isinstance(event.data.get("state"), dict):
                return AgentState.from_dict(event.data["state"])
        return snapshot

    resume_session = resume

    def load_session(self, session_id: str) -> Session:
        return Session(state=self.resume(session_id), events=self.replay(session_id))

    def replay(
        self,
        session_id: str,
        handler: Callable[[Event], None] | None = None,
    ) -> list[Event]:
        events = self.event_store(session_id).load()
        if handler is not None:
            for event in events:
                handler(event)
        return events

    replay_session = replay

    def list_sessions(self) -> list[SessionInfo]:
        if not self.storage_dir.is_dir():
            return []
        sessions: list[SessionInfo] = []
        for directory in self.storage_dir.iterdir():
            if not directory.is_dir() or not (directory / "state.json").is_file():
                continue
            try:
                state = self.resume(directory.name)
                timestamp = (
                    datetime.fromtimestamp((directory / "state.json").stat().st_mtime)
                    .astimezone()
                    .isoformat()
                )
                sessions.append(
                    SessionInfo(
                        session_id=state.session_id,
                        workspace=state.workspace,
                        phase=state.phase.value,
                        updated_at=timestamp,
                        event_count=len(EventStore(directory)),
                        summary=state.summary or state.conversation_summary,
                    )
                )
            except (OSError, ValueError, KeyError):
                # A partially written or externally damaged session must not make
                # all healthy sessions undiscoverable.
                continue
        sessions.sort(key=lambda session: session.updated_at, reverse=True)
        return sessions

    def list(self) -> list[SessionInfo]:
        return self.list_sessions()

    def event_store(self, session_id: str) -> EventStore:
        return EventStore(self._session_dir(session_id))

    def state_store(self, session_id: str) -> StateStore:
        return StateStore(self._session_dir(session_id))

    def _session_dir(self, session_id: str) -> Path:
        if not session_id or session_id in {".", ".."} or Path(session_id).name != session_id:
            raise ValueError(f"invalid session id: {session_id!r}")
        path = (self.storage_dir / session_id).resolve()
        if path.parent != self.storage_dir:
            raise ValueError(f"invalid session id: {session_id!r}")
        return path
