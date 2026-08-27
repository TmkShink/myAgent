from __future__ import annotations

import hashlib
import json
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from craft_agent.config import AgentConfig
from craft_agent.context.instructions import ProjectInstructions
from craft_agent.context.manager import ContextManager
from craft_agent.harness import AgentHarness, HookPoint
from craft_agent.model import ModelClient, ModelEvent, ModelEventType, ModelResponse, ToolCall
from craft_agent.session.manager import SessionManager
from craft_agent.tools import ToolContext, ToolDispatcher, ToolRegistry, ToolResult

from .completion import CompletionGate
from .events import Event
from .prompt import SYSTEM_PROMPT, mode_addendum
from .state import AgentPhase, AgentState, PlanStatus


@dataclass(slots=True)
class AgentRunResult:
    success: bool
    summary: str
    reason: str
    state: AgentState


class AgentLoop:
    """Explicit model → tools → results loop with local evidence-based stopping."""

    def __init__(
        self,
        *,
        state: AgentState,
        config: AgentConfig,
        model: ModelClient,
        registry: ToolRegistry,
        sessions: SessionManager,
        context: ContextManager | None = None,
        approval_handler: Callable[[str, str], bool] | None = None,
        on_model_text: Callable[[str], None] | None = None,
        on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_end: Callable[[str, bool, str], None] | None = None,
        run_mode: str = "execute",
        harness: AgentHarness | None = None,
    ) -> None:
        self.state = state
        self.config = config
        self.model = model
        self.registry = registry
        self.sessions = sessions
        self.run_mode = run_mode
        self.state.run_mode = run_mode
        self.state.permission_mode = config.permission_mode
        project_context = ProjectInstructions(state.workspace).load()
        self.context = context or ContextManager(
            fixed_context=SYSTEM_PROMPT + mode_addendum(run_mode),
            project_context=project_context,
            max_tokens=max(1_000, config.context_char_budget // 4),
            tool_result_limit=config.max_tool_output_chars,
        )
        self.context.summary = state.conversation_summary
        self.context.compacted_message_count = state.compacted_message_count
        self.tool_context = ToolContext(
            workspace=state.workspace,
            state=state,
            approval_handler=approval_handler,
            timeout=config.command_timeout_seconds,
            max_output_chars=config.max_tool_output_chars,
        )
        # Honor the selected profile without coupling the core to an enum class.
        self.tool_context.permissions.profile = type(self.tool_context.permissions.profile)(
            config.permission_mode
        )
        self.dispatcher = ToolDispatcher(registry, self.tool_context)
        trace_path = (
            sessions.event_store(state.session_id).path.with_name("harness.jsonl")
            if config.trace
            else None
        )
        self.harness = harness or AgentHarness.create(
            max_turns=config.max_turns,
            max_cost_usd=config.max_cost_usd,
            max_seconds=config.max_seconds,
            trace_path=trace_path,
        )
        self.completion_gate = CompletionGate()
        self.on_model_text = on_model_text
        self.on_tool_start = on_tool_start
        self.on_tool_end = on_tool_end

    async def run(self, task: str) -> AgentRunResult:
        self._start_task(task)
        return await self._drive(task)

    async def continue_task(self, user_message: str | None = None) -> AgentRunResult:
        task = self.state.current_task
        if not task:
            raise ValueError("session has no current task to continue")
        if self.state.phase in {AgentPhase.DONE, AgentPhase.FAILED}:
            raise ValueError("terminal sessions require a new task")
        if user_message:
            self.state.messages.append({"role": "user", "content": user_message})
            self._event("user_message", {"content": user_message, "continuation": True})
            self._persist()
        return await self._drive(task)

    def cancel(self, summary: str = "Cancelled by user.") -> AgentRunResult:
        """Persist a cooperative cancellation requested by a client surface."""
        if self.state.phase in {AgentPhase.DONE, AgentPhase.FAILED}:
            return AgentRunResult(
                success=self.state.phase is AgentPhase.DONE,
                summary=self.state.summary,
                reason=self.state.terminal_reason or self.state.phase.value,
                state=self.state,
            )
        return self._terminate(False, "cancelled", summary)

    async def _drive(self, task: str) -> AgentRunResult:
        while self.state.phase not in {AgentPhase.DONE, AgentPhase.FAILED}:
            budget_result = self._check_budgets()
            if budget_result is not None:
                return budget_result
            self.state.turn_count += 1
            self.harness.emit(
                HookPoint.TURN_START,
                self.state,
                turn=self.state.turn_count,
                phase=self.state.phase.value,
                budget=self.harness.budget.snapshot(self.state),
            )
            self.context.set_task_context(self._task_context(task))
            old_summary = self.context.summary
            request_messages = self.context.prepare_messages(self.state.messages)
            if self.context.summary != old_summary:
                self.state.conversation_summary = self.context.summary
                self._event(
                    "context_compacted",
                    {"summary_chars": len(self.context.summary), "turn": self.state.turn_count},
                )
            self._event(
                "model_request",
                {
                    "turn": self.state.turn_count,
                    "message_count": len(request_messages),
                    "tool_count": len(self.registry),
                },
            )
            model_decision = self.harness.emit(
                HookPoint.BEFORE_MODEL,
                self.state,
                turn=self.state.turn_count,
                message_count=len(request_messages),
                tool_count=len(self.registry),
            )
            if not model_decision.allow:
                return self._terminate(
                    False,
                    "harness_blocked",
                    f"Harness blocked model request: {model_decision.reason}",
                )
            try:
                response = await self.model.complete(
                    request_messages,
                    self.registry.schemas(),
                    on_event=self._on_model_event,
                )
            except Exception as exc:
                self.state.consecutive_errors += 1
                self._event(
                    "error",
                    {
                        "source": "model",
                        "error": f"{type(exc).__name__}: {exc}",
                        "attempt": self.state.consecutive_errors,
                    },
                )
                self.harness.emit(
                    HookPoint.ERROR,
                    self.state,
                    source="model",
                    error=f"{type(exc).__name__}: {exc}",
                )
                if self.state.consecutive_errors >= 3:
                    return self._terminate(False, "model_error", f"Model failed repeatedly: {exc}")
                self.state.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"The model request failed transiently: {exc}. Continue carefully."
                        ),
                    }
                )
                self._persist()
                continue

            self._record_usage(response)
            self.harness.emit(
                HookPoint.AFTER_MODEL,
                self.state,
                turn=self.state.turn_count,
                content_chars=len(response.content),
                tool_calls=len(response.tool_calls),
                finish_reason=response.finish_reason,
                usage=None
                if response.usage is None
                else {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
            )
            self._event(
                "model_response",
                {
                    "content": response.content,
                    "tool_calls": [self._tool_call_dict(call) for call in response.tool_calls],
                    "finish_reason": response.finish_reason,
                },
            )
            self.state.messages.append(self._assistant_message(response))

            if response.tool_calls:
                repeated = self._track_repetition(response.tool_calls)
                if self.state.repeated_call_count >= 5:
                    return self._terminate(
                        False,
                        "repeated_tool_loop",
                        "Stopped after five identical consecutive tool-call batches.",
                    )
                results = await self._execute_calls(response.tool_calls, block_repeated=repeated)
                self._append_tool_results(response.tool_calls, results)
                self.state.consecutive_errors = (
                    self.state.consecutive_errors + 1
                    if results and all(not result.success for result in results)
                    else 0
                )
                if self.state.consecutive_errors >= 4:
                    return self._terminate(
                        False, "tool_error_limit", "Four consecutive tool batches failed."
                    )
                self._persist()
                continue

            self.state.repeated_call_count = 0
            self.state.last_call_fingerprint = None
            # Plain assistant prose is not sufficient proof of completion.
            self.state.messages.append(
                {
                    "role": "user",
                    "content": (
                        "Continue the task. When objective evidence is ready, call the "
                        "finish tool. "
                        "Do not merely state that you are done."
                    ),
                }
            )
            self._persist()

        success = self.state.phase is AgentPhase.DONE
        self._event(
            "session_finished",
            {
                "success": success,
                "reason": self.state.terminal_reason or self.state.phase.value,
                "summary": self.state.summary,
            },
        )
        self.harness.emit(
            HookPoint.TASK_END,
            self.state,
            success=success,
            reason=self.state.terminal_reason or self.state.phase.value,
            summary=self.state.summary,
            metrics=self.harness.snapshot(self.state),
        )
        self._persist()
        return AgentRunResult(
            success=success,
            summary=self.state.summary,
            reason=self.state.terminal_reason or self.state.phase.value,
            state=self.state,
        )

    def _start_task(self, task: str) -> None:
        if not task.strip():
            raise ValueError("task must not be empty")
        if self.state.current_task and self.state.phase not in {
            AgentPhase.DONE,
            AgentPhase.FAILED,
        }:
            raise ValueError("session already has an active task; use continue_task")
        self.state.current_task = task
        reset_budget = self.state.phase in {AgentPhase.DONE, AgentPhase.FAILED}
        if self.state.phase in {AgentPhase.DONE, AgentPhase.FAILED}:
            self.state.phase = AgentPhase.INSPECT
            self.state.plan_items.clear()
            self.state.modified_files.clear()
            self.state.reviewed_files.clear()
            self.state.verification_runs.clear()
            self.state.turn_count = 0
            self.state.terminal_reason = None
            self.state.consecutive_errors = 0
            self.state.repeated_call_count = 0
            self.state.last_call_fingerprint = None
        self.harness.budget.start(self.state, reset=reset_budget)
        self.state.messages.append({"role": "user", "content": task})
        self._event("user_message", {"content": task})
        self.harness.emit(
            HookPoint.TASK_START,
            self.state,
            task=task,
            run_mode=self.run_mode,
            workspace=self.state.workspace,
        )
        self._persist()

    def _check_budgets(self) -> AgentRunResult | None:
        decision = self.harness.budget.check(self.state)
        if not decision.allowed:
            return self._terminate(False, decision.reason, decision.summary)
        return None

    async def _execute_calls(
        self, calls: Sequence[ToolCall], *, block_repeated: bool
    ) -> list[ToolResult]:
        if block_repeated:
            return [
                ToolResult.fail(
                    "identical tool batch repeated three or more times; choose a different approach"
                )
                for _ in calls
            ]
        if any(call.name == "finish" for call in calls) and len(calls) != 1:
            return [
                ToolResult.fail("finish must be the only tool call in its response") for _ in calls
            ]

        call = calls[0] if len(calls) == 1 else None
        if call is not None and call.name == "finish":
            success = bool(call.arguments.get("success", True))
            if success:
                decision = self.completion_gate.evaluate(
                    self.state,
                    requested_finish=True,
                    read_only_task=self.run_mode == "plan",
                )
                if not decision.accepted:
                    return [ToolResult.fail(decision.feedback)]

        results: list[ToolResult | None] = [None] * len(calls)
        allowed: list[tuple[int, ToolCall]] = []
        for index, tool_call in enumerate(calls):
            self._event("tool_requested", self._tool_call_dict(tool_call))
            harness_decision = self.harness.emit(
                HookPoint.BEFORE_TOOL,
                self.state,
                tool_call_id=tool_call.id,
                name=tool_call.name,
                arguments=tool_call.arguments,
            )
            if not harness_decision.allow:
                results[index] = ToolResult.fail(
                    f"blocked by harness policy: {harness_decision.reason}"
                )
                self._event(
                    "permission_decision",
                    {
                        "tool_call_id": tool_call.id,
                        "action": "deny",
                        "reason": f"harness: {harness_decision.reason}",
                    },
                )
                continue
            allowed.append((index, tool_call))
            if self.on_tool_start:
                self.on_tool_start(tool_call.name, tool_call.arguments)
            permissions = self.tool_context.permissions
            assert permissions is not None
            if tool_call.name == "run_shell":
                decision = permissions.decide_shell(str(tool_call.arguments.get("command", "")))
            elif tool_call.name == "run_command":
                decision = permissions.decide_command(tool_call.arguments.get("command", ""))
            else:
                decision = permissions.decide_tool(tool_call.name)
            self._event(
                "permission_decision",
                {
                    "tool_call_id": tool_call.id,
                    "action": decision.action.value,
                    "reason": decision.reason,
                },
            )
        old_phase = self.state.phase
        dispatched = await self.dispatcher.dispatch_many(
            [(call.name, call.arguments) for _, call in allowed]
        )
        for (index, _), result in zip(allowed, dispatched, strict=True):
            results[index] = result
        complete_results = [
            result if result is not None else ToolResult.fail("internal harness dispatch error")
            for result in results
        ]
        for tool_call, result in zip(calls, complete_results, strict=True):
            self._update_state_from_tool(tool_call, result)
            self._event(
                "tool_result",
                {
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "result": result.to_dict(),
                },
            )
            self.harness.emit(
                HookPoint.AFTER_TOOL,
                self.state,
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=result.success,
                error=result.error,
                metadata=result.metadata,
            )
            if self.on_tool_end:
                summary = result.error or self._result_summary(result.output)
                self.on_tool_end(tool_call.name, result.success, summary)
        if self.state.phase is not old_phase:
            self._event("state_transition", {"from": old_phase.value, "to": self.state.phase.value})
            self.harness.emit(
                HookPoint.STATE_TRANSITION,
                self.state,
                from_phase=old_phase.value,
                to_phase=self.state.phase.value,
            )
        return complete_results

    def _update_state_from_tool(self, call: ToolCall, result: ToolResult) -> None:
        if call.name == "run_command" and self._is_verification_command(
            call.arguments.get("command")
        ):
            exit_code = int(result.metadata.get("exit_code", 1 if not result.success else 0))
            command = call.arguments.get("command")
            if exit_code == 0:
                for run in self.state.verification_runs:
                    if run.get("command") == command and run.get("exit_code") != 0:
                        run["resolved"] = True
            self.state.verification_runs.append(
                {
                    "command": command,
                    "exit_code": exit_code,
                    "resolved": exit_code == 0,
                    "stale": False,
                }
            )
            self.state.phase = AgentPhase.VERIFY if exit_code == 0 else AgentPhase.REPAIR
            return
        if not result.success:
            return
        if call.name == "update_plan":
            self.state.phase = (
                AgentPhase.EXECUTE
                if any(item.status is PlanStatus.IN_PROGRESS for item in self.state.plan_items)
                else AgentPhase.PLAN
            )
        elif call.name in {"apply_patch", "replace_text", "write_file"}:
            self.state.phase = AgentPhase.EXECUTE
            for run in self.state.verification_runs:
                run["stale"] = True
                if run.get("exit_code") != 0:
                    run["resolved"] = True
            changed = set(result.metadata.get("files", []))
            if call.name in {"replace_text", "write_file"} and call.arguments.get("path"):
                changed.add(str(call.arguments["path"]))
            self.state.reviewed_files.difference_update(changed)
        elif call.name == "git_diff" and self.state.modified_files and result.output:
            self.state.reviewed_files.update(self._paths_from_git_diff(str(result.output)))
            if self.state.modified_files <= self.state.reviewed_files:
                self.state.phase = AgentPhase.REVIEW
        elif call.name == "read_file" and call.arguments.get("path") in self.state.modified_files:
            self.state.reviewed_files.add(str(call.arguments["path"]))
            if self.state.modified_files <= self.state.reviewed_files:
                self.state.phase = AgentPhase.REVIEW
        elif call.name == "create_checkpoint":
            self._event(
                "checkpoint_created",
                {
                    "id": self.state.checkpoint_id,
                    "label": call.arguments.get("label", "checkpoint"),
                },
            )

    def _append_tool_results(
        self, calls: Sequence[ToolCall], results: Sequence[ToolResult]
    ) -> None:
        for call, result in zip(calls, results, strict=True):
            self.state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(
                        result.to_dict(), ensure_ascii=False, default=str, separators=(",", ":")
                    ),
                }
            )

    def _track_repetition(self, calls: Sequence[ToolCall]) -> bool:
        payload = [{"name": call.name, "arguments": call.arguments} for call in calls]
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()
        if fingerprint == self.state.last_call_fingerprint:
            self.state.repeated_call_count += 1
        else:
            self.state.repeated_call_count = 1
            self.state.last_call_fingerprint = fingerprint
        return self.state.repeated_call_count >= 3

    def _record_usage(self, response: ModelResponse) -> None:
        if response.usage is None:
            return
        self.state.input_tokens += response.usage.input_tokens
        self.state.output_tokens += response.usage.output_tokens
        self.state.estimated_cost_usd += (
            response.usage.input_tokens * self.config.input_cost_per_million
            + response.usage.output_tokens * self.config.output_cost_per_million
        ) / 1_000_000

    def _assistant_message(self, response: ModelResponse) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": response.content or None}
        if response.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments
                        or json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in response.tool_calls
            ]
        return message

    def _task_context(self, task: str) -> str:
        plan = (
            "\n".join(
                f"- [{item.status.value}] {item.step}"
                + (f" — evidence: {item.evidence}" if item.evidence else "")
                for item in self.state.plan_items
            )
            or "No plan has been recorded yet."
        )
        return (
            f"Task: {task}\nPhase: {self.state.phase.value}\nTurn: {self.state.turn_count}\n"
            f"Modified files: {sorted(self.state.modified_files)}\n"
            f"Verification runs: {self.state.verification_runs}\nPlan:\n{plan}"
        )

    def _on_model_event(self, event: ModelEvent) -> None:
        if event.type is ModelEventType.TEXT_DELTA and self.on_model_text:
            self.on_model_text(event.text)

    def _event(self, event_type: str, data: dict[str, Any]) -> None:
        self.sessions.append(self.state.session_id, Event(type=event_type, data=data))  # type: ignore[arg-type]

    def _persist(self) -> None:
        self.state.conversation_summary = self.context.summary
        self.state.compacted_message_count = self.context.compacted_message_count
        self.sessions.append(
            self.state.session_id,
            Event(type="state_snapshot", data={"state": self.state.to_dict()}),
        )
        self.sessions.save(self.state)

    def _terminate(self, success: bool, reason: str, summary: str) -> AgentRunResult:
        self.state.phase = AgentPhase.DONE if success else AgentPhase.FAILED
        self.state.terminal_reason = reason
        self.state.summary = summary
        self._event("session_finished", {"success": success, "reason": reason, "summary": summary})
        self.harness.emit(
            HookPoint.TASK_END,
            self.state,
            success=success,
            reason=reason,
            summary=summary,
            metrics=self.harness.snapshot(self.state),
        )
        self._persist()
        return AgentRunResult(success=success, summary=summary, reason=reason, state=self.state)

    @staticmethod
    def _tool_call_dict(call: ToolCall) -> dict[str, Any]:
        return {"id": call.id, "name": call.name, "arguments": call.arguments}

    @staticmethod
    def _result_summary(output: Any) -> str:
        text = (
            output
            if isinstance(output, str)
            else json.dumps(output, ensure_ascii=False, default=str)
        )
        return text[:300] + ("…" if len(text) > 300 else "")

    @staticmethod
    def _paths_from_git_diff(diff: str) -> set[str]:
        return {
            line.removeprefix("+++ b/") for line in diff.splitlines() if line.startswith("+++ b/")
        }

    @staticmethod
    def _is_verification_command(command: Any) -> bool:
        if isinstance(command, Sequence) and not isinstance(command, str):
            argv = [str(part) for part in command]
        else:
            try:
                argv = shlex.split(str(command or ""))
            except ValueError:
                return False
        if not argv:
            return False
        executable = Path(argv[0]).name.lower()
        args = [part.lower() for part in argv[1:]]
        if executable.startswith("python"):
            return (
                len(args) >= 2
                and args[0] == "-m"
                and args[1]
                in {
                    "pytest",
                    "unittest",
                    "ruff",
                    "mypy",
                    "compileall",
                }
            )
        if executable in {"pytest", "py.test", "mypy", "pyright"}:
            return True
        if executable == "ruff":
            return bool(args) and args[0] == "check"
        if executable in {"npm", "pnpm", "yarn"}:
            return bool(args) and (
                args[0] == "test"
                or (len(args) >= 2 and args[0] == "run" and args[1] in {"test", "lint", "build"})
            )
        if executable == "cargo":
            return bool(args) and args[0] in {"test", "check", "clippy"}
        if executable == "go":
            return bool(args) and args[0] == "test"
        if executable == "make":
            return bool(args) and args[0] in {"test", "check", "lint"}
        return False
