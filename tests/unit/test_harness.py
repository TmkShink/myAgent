from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from craft_agent.config import AgentConfig
from craft_agent.core.events import Event
from craft_agent.core.loop import AgentLoop, AgentRunResult
from craft_agent.core.state import AgentPhase, AgentState
from craft_agent.harness import (
    AgentHarness,
    BudgetController,
    BudgetLimits,
    EvalRunner,
    EvalSuite,
    HarnessEvent,
    HookPoint,
    HookResult,
    SessionReplay,
)
from craft_agent.harness.events import JsonlTraceHook
from craft_agent.model import ScriptedModel, ToolCall
from craft_agent.session import SessionManager
from craft_agent.tools import create_default_registry


class DenyWrites:
    def on_event(self, event: HarnessEvent) -> HookResult | None:
        if event.point is HookPoint.BEFORE_TOOL and event.data.get("name") == "write_file":
            return HookResult.deny("writes disabled by test policy")
        return None


class BrokenPolicy:
    def on_event(self, event: HarnessEvent) -> None:
        if event.point is HookPoint.BEFORE_TOOL:
            raise RuntimeError("policy unavailable")


@pytest.mark.asyncio
async def test_harness_hook_can_veto_tool_execution(tmp_path: Path) -> None:
    state = AgentState(workspace=str(tmp_path))
    sessions = SessionManager(tmp_path / ".craft" / "sessions")
    sessions.create(state)
    harness = AgentHarness.create(max_turns=5, hooks=[DenyWrites()])
    loop = AgentLoop(
        state=state,
        config=AgentConfig(model="fake", api_key="fake"),
        model=ScriptedModel(),
        registry=create_default_registry(),
        sessions=sessions,
        harness=harness,
    )

    results = await loop._execute_calls(
        [
            ToolCall(
                id="write-1",
                name="write_file",
                arguments={"path": "blocked.py", "content": "secret = 1\n"},
            )
        ],
        block_repeated=False,
    )

    assert not results[0].success
    assert "harness policy" in (results[0].error or "")
    assert not (tmp_path / "blocked.py").exists()
    assert harness.metrics.tool_failures == 1


def test_broken_pre_action_policy_fails_closed() -> None:
    harness = AgentHarness.create(max_turns=5, hooks=[BrokenPolicy()])
    state = AgentState(workspace=".")

    decision = harness.emit(HookPoint.BEFORE_TOOL, state, name="write_file")

    assert not decision.allow
    assert "policy unavailable" in decision.reason


def test_trace_hook_redacts_sensitive_fields(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    hook = JsonlTraceHook(path)
    hook.on_event(
        HarnessEvent(
            point=HookPoint.BEFORE_TOOL,
            session_id="s1",
            sequence=1,
            data={"arguments": {"api_key": "super-secret", "path": "main.py"}},
        )
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["data"]["arguments"]["api_key"] == "[REDACTED]"
    assert payload["data"]["arguments"]["path"] == "main.py"


def test_budget_controller_enforces_wall_clock_limit() -> None:
    state = AgentState(workspace=".")
    state.task_started_at = (datetime.now(UTC) - timedelta(seconds=10)).isoformat()
    budget = BudgetController(BudgetLimits(max_turns=20, max_seconds=1))

    decision = budget.check(state)

    assert not decision.allowed
    assert decision.reason == "max_time"


def test_session_replay_matches_tool_transactions() -> None:
    events = [
        Event(type="model_request", data={"turn": 1}),
        Event(type="tool_requested", data={"id": "a", "name": "read_file"}),
        Event(
            type="tool_result",
            data={"tool_call_id": "a", "name": "read_file", "result": {"success": True}},
        ),
        Event(type="state_transition", data={"from": "inspect", "to": "review"}),
        Event(
            type="session_finished",
            data={"success": True, "reason": "completed", "summary": "done"},
        ),
    ]

    report = SessionReplay().build("s1", events)

    assert report.valid
    assert report.tool_requests == report.tool_results == 1
    assert report.phases == ["review"]
    assert report.success is True


def test_session_replay_rejects_duplicate_tool_results() -> None:
    result = Event(
        type="tool_result",
        data={"tool_call_id": "a", "name": "read_file", "result": {"success": True}},
    )
    report = SessionReplay().build(
        "s1",
        [Event(type="tool_requested", data={"id": "a", "name": "read_file"}), result, result],
    )

    assert not report.valid
    assert report.duplicate_tool_results == ["a"]
    assert report.tool_results == 2


@pytest.mark.asyncio
async def test_yaml_eval_suite_runs_assertions(tmp_path: Path) -> None:
    spec = tmp_path / "eval.yaml"
    spec.write_text(
        """
name: smoke
cases:
  - id: greeting
    task: Create greeting.txt
    expect:
      success: true
      files_exist: [greeting.txt]
      files_contain:
        greeting.txt: hello
""".strip(),
        encoding="utf-8",
    )
    suite = EvalSuite.load(spec)

    async def fake_run(case, workspace: Path) -> AgentRunResult:
        (workspace / "greeting.txt").write_text("hello\n", encoding="utf-8")
        state = AgentState(workspace=str(workspace), phase=AgentPhase.DONE, turn_count=2)
        return AgentRunResult(True, "done", "completed", state)

    report = await EvalRunner(fake_run).run(suite, base_workspace=tmp_path)

    assert report.total == report.passed == 1
    assert report.to_dict()["success_rate"] == 1.0
