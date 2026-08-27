from __future__ import annotations

from pathlib import Path

import pytest

from craft_agent.context import ContextManager, ProjectInstructions, estimate_tokens
from craft_agent.core.events import Event
from craft_agent.core.state import AgentPhase, AgentState
from craft_agent.session import EventStore, SessionManager, StateStore


def test_project_instructions_are_layered_by_task_path(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("root rule", encoding="utf-8")
    package = tmp_path / "src" / "package"
    package.mkdir(parents=True)
    (tmp_path / "src" / "CLAUDE.md").write_text("source rule", encoding="utf-8")
    (package / "CRAFT.md").write_text("package rule", encoding="utf-8")

    instructions = ProjectInstructions(tmp_path)
    content = instructions.load(package / "module.py")

    assert content.index("root rule") < content.index("source rule") < content.index("package rule")
    with pytest.raises(ValueError):
        instructions.load(tmp_path.parent)


def test_context_layers_truncates_tools_and_compacts_deterministically() -> None:
    manager = ContextManager(
        "fixed",
        "project",
        "task",
        max_tokens=60,
        recent_tokens=15,
        tool_result_limit=20,
    )
    messages = [
        {"role": "user", "content": "first request " * 15},
        {"role": "assistant", "content": "first answer " * 15},
        {"role": "tool", "content": "x" * 100},
        {"role": "user", "content": "latest"},
    ]

    built = manager.prepare_messages(messages)

    assert built[0]["role"] == "system"
    assert "Fixed instructions" in built[0]["content"]
    assert "Compacted conversation" in built[0]["content"]
    assert built[-1] == {"role": "user", "content": "latest"}
    assert manager.summary
    assert estimate_tokens(built) > 0

    summary = manager.summary
    built_again = manager.prepare_messages(messages)
    assert manager.summary == summary
    assert built_again[0]["content"].count("Previous rolling summary") == 0


def test_context_supports_structured_summarizer() -> None:
    manager = ContextManager(
        max_tokens=1,
        recent_tokens=1,
        summarizer=lambda messages, previous: {"count": len(messages), "previous": previous},
    )
    result = manager.compact(
        [{"role": "user", "content": "old"}, {"role": "user", "content": "new"}],
        force=True,
    )
    assert '"count": 1' in result.summary
    assert result.compacted_count == 1


def test_context_compaction_keeps_tool_transactions_together() -> None:
    manager = ContextManager(max_tokens=25, recent_tokens=30)
    messages = [
        {"role": "user", "content": "old " * 100},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
        {"role": "user", "content": "latest"},
    ]

    built = manager.prepare_messages(messages)
    roles = [message["role"] for message in built[1:]]

    assert roles[-3:] == ["assistant", "tool", "user"]


def test_event_store_and_atomic_state_snapshot(tmp_path: Path) -> None:
    event_store = EventStore(tmp_path / "session")
    event = Event(type="user_message", data={"content": "hello"})
    event_store.append(event)
    event_store.append(Event(type="state_transition", data={"phase": "plan"}))
    assert [item.id for item in event_store.load()][0] == event.id

    state = AgentState(workspace=str(tmp_path), session_id="test-session")
    state.phase = AgentPhase.PLAN
    state.modified_files.add("a.py")
    store = StateStore(tmp_path / "session")
    store.save(state)
    restored = store.load()
    assert restored.phase is AgentPhase.PLAN
    assert restored.modified_files == {"a.py"}
    assert not list((tmp_path / "session").glob("*.tmp"))


def test_session_manager_list_resume_and_replay(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    state = AgentState(workspace="/workspace", session_id="abc")
    state.summary = "working"
    manager.create(state)
    manager.append("abc", Event(type="user_message", data={"content": "hello"}))

    assert manager.resume("abc").summary == "working"
    assert [event.type for event in manager.replay("abc")] == ["user_message"]
    assert manager.list_sessions()[0].event_count == 1
    assert manager.load_session("abc").state.workspace == "/workspace"


def test_resume_recovers_newer_state_snapshot_from_event_log(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    stale = AgentState(workspace="/workspace", session_id="abc")
    stale.summary = "stale"
    manager.create(stale)
    newer = AgentState.from_dict(stale.to_dict())
    newer.summary = "recovered from event"
    manager.append(
        "abc",
        Event(type="state_snapshot", data={"state": newer.to_dict()}),
    )

    assert manager.resume("abc").summary == "recovered from event"
