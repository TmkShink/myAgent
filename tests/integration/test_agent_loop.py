from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from craft_agent.config import AgentConfig
from craft_agent.core.loop import AgentLoop
from craft_agent.core.state import AgentPhase, AgentState
from craft_agent.model import ModelResponse, ScriptedModel, ToolCall, Usage
from craft_agent.session.manager import SessionManager
from craft_agent.tools import ToolResult, create_default_registry


def call(call_id: str, name: str, arguments: dict) -> ModelResponse:
    return ModelResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name=name,
                arguments=arguments,
                raw_arguments=json.dumps(arguments),
            )
        ],
        finish_reason="tool_calls",
        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
    )


def test_verification_detection_is_structural() -> None:
    assert AgentLoop._is_verification_command([sys.executable, "-m", "pytest", "-q"])
    assert AgentLoop._is_verification_command(["npm", "run", "lint"])
    assert not AgentLoop._is_verification_command(["echo", "pytest"])
    assert not AgentLoop._is_verification_command("echo 'pytest passed'")


@pytest.mark.asyncio
async def test_agent_edits_verifies_reviews_and_finishes(tmp_path: Path) -> None:
    await asyncio.to_thread(subprocess.run, ["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "test_hello.py").write_text(
        "from hello import greet\n\ndef test_greet():\n    assert greet() == 'hello'\n",
        encoding="utf-8",
    )
    scripts = [
        call(
            "1",
            "update_plan",
            {
                "items": [
                    {"step": "implement greeting", "status": "in_progress"},
                    {"step": "verify and review", "status": "pending"},
                ]
            },
        ),
        call(
            "2",
            "write_file",
            {"path": "hello.py", "content": "def greet():\n    return 'bad'\n"},
        ),
        call(
            "3",
            "update_plan",
            {
                "items": [
                    {"step": "implement greeting", "status": "completed"},
                    {"step": "verify and review", "status": "in_progress"},
                ]
            },
        ),
        call(
            "4",
            "run_command",
            {"command": [sys.executable, "-m", "pytest", "-q"], "timeout": 30},
        ),
        call(
            "5",
            "write_file",
            {"path": "hello.py", "content": "def greet():\n    return 'hello'\n"},
        ),
        call(
            "6",
            "run_command",
            {"command": [sys.executable, "-m", "pytest", "-q"], "timeout": 30},
        ),
        call(
            "7",
            "update_plan",
            {
                "items": [
                    {"step": "implement greeting", "status": "completed"},
                    {
                        "step": "verify and review",
                        "status": "completed",
                        "evidence": "pytest passed",
                    },
                ]
            },
        ),
        call("8", "git_diff", {}),
        call("9", "read_file", {"path": "hello.py"}),
        call("10", "finish", {"summary": "Implemented and tested greeting", "success": True}),
    ]
    model = ScriptedModel(scripts)
    state = AgentState(workspace=str(tmp_path))
    sessions = SessionManager(tmp_path / ".craft" / "sessions")
    sessions.create(state)
    config = AgentConfig(
        model="fake",
        api_key="fake",
        max_turns=12,
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
    )
    loop = AgentLoop(
        state=state,
        config=config,
        model=model,
        registry=create_default_registry(),
        sessions=sessions,
    )

    result = await loop.run("Create hello.py so the existing test passes")

    assert result.success
    assert result.summary == "Implemented and tested greeting"
    assert result.state.phase is AgentPhase.DONE
    assert (tmp_path / "hello.py").read_text(encoding="utf-8").endswith("'hello'\n")
    assert [run["exit_code"] for run in result.state.verification_runs] == [1, 0]
    assert result.state.verification_runs[0]["resolved"] is True
    assert result.state.verification_runs[0]["stale"] is True
    assert result.state.all_plan_items_completed
    assert result.state.input_tokens == 100
    assert result.state.estimated_cost_usd == pytest.approx(0.0002)
    event_types = [event.type for event in sessions.replay(state.session_id)]
    assert "tool_requested" in event_types
    assert "permission_decision" in event_types
    assert event_types[-1] == "state_snapshot"


@pytest.mark.asyncio
async def test_completion_gate_returns_actionable_tool_error(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            call("1", "write_file", {"path": "x.py", "content": "x = 1\n"}),
            call("2", "finish", {"summary": "done", "success": True}),
        ]
    )
    state = AgentState(workspace=str(tmp_path))
    sessions = SessionManager(tmp_path / ".craft" / "sessions")
    sessions.create(state)
    loop = AgentLoop(
        state=state,
        config=AgentConfig(model="fake", api_key="fake", max_turns=2),
        model=model,
        registry=create_default_registry(),
        sessions=sessions,
    )

    result = await loop.run("Write x.py")

    assert not result.success
    assert result.reason == "max_turns"
    finish_result = json.loads(state.messages[-1]["content"])
    assert "verification" in finish_result["error"].lower()


def test_git_diff_review_extracts_only_paths_present_in_diff() -> None:
    diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n"

    assert AgentLoop._paths_from_git_diff(diff) == {"a.py"}


@pytest.mark.asyncio
async def test_continue_task_resumes_without_starting_a_new_task(tmp_path: Path) -> None:
    state = AgentState(
        workspace=str(tmp_path),
        current_task="inspect the project",
        run_mode="plan",
    )
    state.messages.append({"role": "user", "content": "inspect the project"})
    sessions = SessionManager(tmp_path / ".craft" / "sessions")
    sessions.create(state)
    model = ScriptedModel(
        [call("resume-finish", "finish", {"summary": "inspection complete", "success": True})]
    )
    loop = AgentLoop(
        state=state,
        config=AgentConfig(model="fake", api_key="fake"),
        model=model,
        registry=create_default_registry(),
        sessions=sessions,
        run_mode="plan",
    )

    result = await loop.continue_task()

    assert result.success
    user_messages = [message for message in state.messages if message["role"] == "user"]
    assert user_messages == [{"role": "user", "content": "inspect the project"}]


def test_write_marks_existing_verification_stale(tmp_path: Path) -> None:
    state = AgentState(workspace=str(tmp_path))
    state.verification_runs.append(
        {"command": ["pytest"], "exit_code": 0, "resolved": True, "stale": False}
    )
    sessions = SessionManager(tmp_path / ".craft" / "sessions")
    sessions.create(state)
    loop = AgentLoop(
        state=state,
        config=AgentConfig(model="fake", api_key="fake"),
        model=ScriptedModel(),
        registry=create_default_registry(),
        sessions=sessions,
    )

    loop._update_state_from_tool(
        ToolCall(id="write", name="write_file", arguments={"path": "x.py"}),
        ToolResult.ok({"path": "x.py"}),
    )

    assert state.verification_runs[0]["stale"] is True
