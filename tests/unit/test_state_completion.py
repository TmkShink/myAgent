from craft_agent.core.completion import CompletionGate
from craft_agent.core.state import AgentPhase, AgentState, PlanItem, PlanStatus


def test_state_round_trip() -> None:
    state = AgentState(workspace="/tmp/example")
    state.phase = AgentPhase.EXECUTE
    state.current_task = "fix it"
    state.run_mode = "plan"
    state.permission_mode = "safe"
    state.plan_items = [PlanItem("change code", PlanStatus.IN_PROGRESS)]
    state.modified_files.add("src/app.py")

    restored = AgentState.from_dict(state.to_dict())

    assert restored.phase is AgentPhase.EXECUTE
    assert restored.current_task == "fix it"
    assert restored.run_mode == "plan"
    assert restored.permission_mode == "safe"
    assert restored.plan_items[0].status is PlanStatus.IN_PROGRESS
    assert restored.modified_files == {"src/app.py"}


def test_completion_gate_rejects_unverified_changes() -> None:
    state = AgentState(workspace="/tmp/example", phase=AgentPhase.REVIEW)
    state.plan_items = [PlanItem("change code", PlanStatus.COMPLETED)]
    state.modified_files.add("src/app.py")

    decision = CompletionGate().evaluate(state, requested_finish=True)

    assert not decision.accepted
    assert "verification" in decision.feedback.lower()


def test_completion_gate_accepts_completed_verified_work() -> None:
    state = AgentState(workspace="/tmp/example", phase=AgentPhase.REVIEW)
    state.plan_items = [PlanItem("change code", PlanStatus.COMPLETED)]
    state.modified_files.add("src/app.py")
    state.verification_runs.append({"command": "pytest", "exit_code": 0})
    state.reviewed_files.add("src/app.py")

    decision = CompletionGate().evaluate(state, requested_finish=True)

    assert decision.accepted


def test_completion_gate_rejects_unreviewed_changes() -> None:
    state = AgentState(workspace="/tmp/example", phase=AgentPhase.VERIFY)
    state.plan_items = [PlanItem("change code", PlanStatus.COMPLETED)]
    state.modified_files.add("src/app.py")
    state.verification_runs.append({"command": ["echo", "pytest"], "exit_code": 0})

    decision = CompletionGate().evaluate(state, requested_finish=True)

    assert not decision.accepted
    assert "not been reviewed" in decision.feedback


def test_completion_gate_rejects_verification_made_stale_by_later_write() -> None:
    state = AgentState(workspace="/tmp/example", phase=AgentPhase.REVIEW)
    state.plan_items = [PlanItem("change code", PlanStatus.COMPLETED)]
    state.modified_files.add("src/app.py")
    state.reviewed_files.add("src/app.py")
    state.verification_runs.append({"command": ["pytest"], "exit_code": 0, "stale": True})

    decision = CompletionGate().evaluate(state, requested_finish=True)

    assert not decision.accepted
    assert "no current successful verification" in decision.feedback
