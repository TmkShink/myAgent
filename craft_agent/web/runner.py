from __future__ import annotations

import asyncio
import inspect
import os
import queue
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from craft_agent.config import AgentConfig, PermissionMode, Provider
from craft_agent.core.loop import AgentLoop, AgentRunResult
from craft_agent.core.state import AgentPhase, AgentState
from craft_agent.model import ModelClient
from craft_agent.runtime import create_model_client, create_registry
from craft_agent.session.manager import SessionManager


@dataclass(frozen=True, slots=True)
class WebEvent:
    id: int
    type: str
    data: dict[str, Any]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventHub:
    """Small thread-safe fan-out bus used by SSE clients."""

    def __init__(self, *, history_limit: int = 500) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[queue.Queue[WebEvent]] = set()
        self._history: list[WebEvent] = []
        self._next_id = 1
        self.history_limit = history_limit

    def publish(self, event_type: str, **data: Any) -> WebEvent:
        with self._lock:
            event = WebEvent(
                id=self._next_id,
                type=event_type,
                data=data,
                timestamp=datetime.now(UTC).isoformat(),
            )
            self._next_id += 1
            self._history.append(event)
            del self._history[: max(0, len(self._history) - self.history_limit)]
            subscribers = tuple(self._subscribers)
        for subscriber in subscribers:
            subscriber.put(event)
        return event

    def subscribe(self, after_id: int = 0) -> queue.Queue[WebEvent]:
        subscriber: queue.Queue[WebEvent] = queue.Queue()
        with self._lock:
            for event in self._history:
                if event.id > after_id:
                    subscriber.put(event)
            self._subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue[WebEvent]) -> None:
        with self._lock:
            self._subscribers.discard(subscriber)


@dataclass(slots=True)
class ApprovalRequest:
    id: str
    tool: str
    reason: str
    resolved: threading.Event
    approved: bool = False


class ApprovalBroker:
    def __init__(self, events: EventHub, *, timeout_seconds: float = 300) -> None:
        self.events = events
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._pending: dict[str, ApprovalRequest] = {}

    def request(self, tool: str, reason: str) -> bool:
        approval = ApprovalRequest(str(uuid4()), tool, reason, threading.Event())
        with self._lock:
            self._pending[approval.id] = approval
        self.events.publish("approval_requested", approval_id=approval.id, tool=tool, reason=reason)
        approval.resolved.wait(self.timeout_seconds)
        with self._lock:
            self._pending.pop(approval.id, None)
        self.events.publish(
            "approval_resolved", approval_id=approval.id, approved=approval.approved
        )
        return approval.approved

    def resolve(self, approval_id: str, approved: bool) -> bool:
        with self._lock:
            approval = self._pending.get(approval_id)
            if approval is None:
                return False
            approval.approved = approved
            approval.resolved.set()
            return True

    def deny_all(self) -> None:
        with self._lock:
            pending = tuple(self._pending.values())
        for approval in pending:
            approval.approved = False
            approval.resolved.set()

    def pending(self) -> list[dict[str, str]]:
        with self._lock:
            return [
                {"id": item.id, "tool": item.tool, "reason": item.reason}
                for item in self._pending.values()
            ]


ModelFactory = Callable[[AgentConfig, AgentState], ModelClient]


class WebRunManager:
    """Runs one AgentLoop at a time on a dedicated asyncio worker thread."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        default_provider: Provider | None = None,
        default_model: str | None = None,
        model_factory: ModelFactory = create_model_client,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.sessions = SessionManager(self.workspace / ".craft" / "sessions")
        self.events = EventHub()
        self.approvals = ApprovalBroker(self.events)
        selected_provider = default_provider or os.getenv("CRAFT_PROVIDER", "trae")
        if selected_provider not in {"openai", "trae"}:
            raise ValueError("provider must be openai or trae")
        self.default_provider = selected_provider
        self.default_model = (
            default_model
            or os.getenv("CRAFT_MODEL")
            or ("DeepSeek-V4-Flash" if selected_provider == "trae" else "gpt-4.1-mini")
        )
        self.model_factory = model_factory
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[AgentRunResult] | None = None
        self._state: AgentState | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def switch_workspace(self, workspace: str | Path) -> Path:
        selected = Path(workspace).expanduser().resolve()
        if not selected.is_dir():
            raise ValueError(f"Workspace does not exist or is not a directory: {selected}")
        if not os.access(selected, os.R_OK | os.W_OK | os.X_OK):
            raise ValueError(f"Workspace must be readable and writable: {selected}")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("cannot switch workspace while an agent run is active")
            self.workspace = selected
            self.sessions = SessionManager(selected / ".craft" / "sessions")
            self._state = None
        self.events.publish("workspace_changed", workspace=str(selected))
        return selected

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = self._state
            active = self._thread is not None and self._thread.is_alive()
        return {
            "active": active,
            "session_id": state.session_id if state else None,
            "phase": state.phase.value if state else None,
            "turn": state.turn_count if state else 0,
            "provider": state.provider if state else self.default_provider,
            "model": state.model_name if state else self.default_model,
            "input_tokens": state.input_tokens if state else 0,
            "output_tokens": state.output_tokens if state else 0,
            "plan": [
                {"step": item.step, "status": item.status.value, "evidence": item.evidence}
                for item in (state.plan_items if state else ())
            ],
            "pending_approvals": self.approvals.pending(),
        }

    def start(
        self,
        task: str,
        *,
        provider: Provider | None = None,
        model: str | None = None,
        permission_mode: PermissionMode = "standard",
        run_mode: str = "execute",
        max_turns: int = 40,
        trace: bool = True,
        reasoning_effort: str | None = None,
        session_id: str | None = None,
    ) -> str:
        if not task.strip() and not session_id:
            raise ValueError("task must not be empty")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("another agent run is already active")

        if session_id:
            state = self.sessions.resume(session_id)
            if Path(state.workspace).resolve() != self.workspace:
                raise ValueError("session belongs to a different workspace")
            selected_provider = provider or state.provider or self.default_provider
            selected_model = model or state.model_name or self.default_model
            mode = state.run_mode
        else:
            selected_provider = provider or self.default_provider
            selected_model = model or self.default_model
            mode = run_mode
            state = AgentState(
                workspace=str(self.workspace),
                run_mode=mode,
                permission_mode=permission_mode,
                provider=selected_provider or "",
                model_name=selected_model or "",
            )

        config = AgentConfig.from_env(
            provider=selected_provider,
            model=selected_model,
            permission_mode=permission_mode,
            max_turns=max_turns,
            trace=trace,
            reasoning_effort=reasoning_effort,
        )
        state.provider = config.provider
        state.model_name = config.model
        state.permission_mode = permission_mode
        if session_id:
            if state.phase in {AgentPhase.DONE, AgentPhase.FAILED} and not task.strip():
                raise ValueError("a terminal session requires a new task")
            self.sessions.save(state)
        else:
            self.sessions.create(state)

        thread = threading.Thread(
            target=self._thread_main,
            args=(state, config, task, bool(session_id)),
            name=f"craft-agent-{state.session_id[:8]}",
            daemon=True,
        )
        with self._lock:
            self._state = state
            self._thread = thread
        self.events.publish(
            "run_started",
            session_id=state.session_id,
            task=task,
            provider=config.provider,
            model=config.model,
            run_mode=mode,
        )
        thread.start()
        return state.session_id

    def cancel(self) -> bool:
        with self._lock:
            loop = self._loop
            task = self._task
        if loop is None or task is None or task.done():
            return False
        self.approvals.deny_all()
        loop.call_soon_threadsafe(task.cancel)
        self.events.publish("cancellation_requested")
        return True

    def _thread_main(
        self, state: AgentState, config: AgentConfig, user_message: str, resumed: bool
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with self._lock:
            self._loop = loop
        try:
            model = self.model_factory(config, state)
            agent = AgentLoop(
                state=state,
                config=config,
                model=model,
                registry=create_registry(state.run_mode),
                sessions=self.sessions,
                approval_handler=self.approvals.request,
                on_model_text=lambda text: self.events.publish("model_delta", text=text),
                on_tool_start=lambda name, arguments: self.events.publish(
                    "tool_started", name=name, arguments=arguments
                ),
                on_tool_end=lambda name, success, summary: self.events.publish(
                    "tool_finished", name=name, success=success, summary=summary
                ),
                run_mode=state.run_mode,
            )
        except Exception as exc:
            state.phase = AgentPhase.FAILED
            state.terminal_reason = "web_runtime_error"
            state.summary = f"{type(exc).__name__}: {exc}"
            self.sessions.save(state)
            self.events.publish(
                "run_failed",
                session_id=state.session_id,
                error=f"{type(exc).__name__}: {exc}",
            )
            with self._lock:
                self._loop = None
            loop.close()
            return

        async def execute() -> AgentRunResult:
            try:
                if resumed and state.phase not in {AgentPhase.DONE, AgentPhase.FAILED}:
                    return await agent.continue_task(user_message or None)
                return await agent.run(user_message)
            except asyncio.CancelledError:
                return agent.cancel()
            finally:
                close = getattr(model, "aclose", None)
                if close is not None:
                    result = close()
                    if inspect.isawaitable(result):
                        await result

        task = loop.create_task(execute())
        with self._lock:
            self._task = task
        try:
            result = loop.run_until_complete(task)
            self.events.publish(
                "run_finished",
                session_id=state.session_id,
                success=result.success,
                summary=result.summary,
                reason=result.reason,
                state=self._public_state(result.state),
            )
        except Exception as exc:
            state.phase = AgentPhase.FAILED
            state.terminal_reason = "web_runtime_error"
            state.summary = f"{type(exc).__name__}: {exc}"
            self.sessions.save(state)
            self.events.publish(
                "run_failed",
                session_id=state.session_id,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self.approvals.deny_all()
            with self._lock:
                self._task = None
                self._loop = None
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    @staticmethod
    def _public_state(state: AgentState) -> dict[str, Any]:
        return {
            "phase": state.phase.value,
            "turn": state.turn_count,
            "input_tokens": state.input_tokens,
            "output_tokens": state.output_tokens,
            "modified_files": sorted(state.modified_files),
            "summary": state.summary,
            "plan": [
                {"step": item.step, "status": item.status.value, "evidence": item.evidence}
                for item in state.plan_items
            ],
        }
