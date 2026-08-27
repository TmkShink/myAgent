from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from craft_agent.core.events import Event
from craft_agent.core.state import AgentState


class EventStore:
    """Append-only JSON Lines storage for a single session's events."""

    def __init__(self, path: str | Path) -> None:
        candidate = Path(path).expanduser()
        self.path = candidate if candidate.suffix == ".jsonl" else candidate / "events.jsonl"

    def append(self, event: Event | dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = event.to_dict() if isinstance(event, Event) else event
        line = json.dumps(raw, ensure_ascii=False, separators=(",", ":"), default=str)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def load(self) -> list[Event]:
        return list(self.iter_events())

    def iter_events(self) -> Iterator[Event]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    yield Event.from_dict(raw)
                except (json.JSONDecodeError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"invalid event at {self.path}:{line_number}: {error}"
                    ) from error

    def __len__(self) -> int:
        return sum(1 for _ in self.iter_events())


class StateStore:
    """Atomic JSON snapshot storage for ``AgentState``."""

    def __init__(self, path: str | Path) -> None:
        candidate = Path(path).expanduser()
        self.path = candidate if candidate.suffix == ".json" else candidate / "state.json"

    def save(self, state: AgentState | dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = state.to_dict() if isinstance(state, AgentState) else state
        payload = json.dumps(raw, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    def load(self) -> AgentState:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid state snapshot {self.path}: {error}") from error
        return AgentState.from_dict(raw)
