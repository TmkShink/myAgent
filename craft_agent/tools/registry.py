from __future__ import annotations

import asyncio
import inspect
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from craft_agent.safety import CommandRisk, PermissionAction, PermissionDecision

from .base import Tool, ToolContext, ToolResult


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def unregister(self, name: str) -> Tool:
        return self._tools.pop(name)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def require(self, name: str) -> Tool:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"unknown tool: {name}")
        return tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self._tools.values()]

    list_tools = schemas
    definitions = schemas

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)


class ToolDispatcher:
    def __init__(self, registry: ToolRegistry, context: ToolContext) -> None:
        self.registry = registry
        self.context = context

    def _permission_error(self, name: str, arguments: Mapping[str, Any]) -> ToolResult | None:
        assert self.context.permissions is not None
        if name == "run_shell":
            decision = self.context.permissions.decide_shell(str(arguments.get("command", "")))
        elif name == "run_command":
            command = arguments.get("command", "")
            decision = self.context.permissions.decide_command(command)
            if decision.risk is CommandRisk.VERIFY and not _verification_paths_are_confined(
                self.context, arguments
            ):
                decision = PermissionDecision(
                    PermissionAction.ASK,
                    "verification command references a path that cannot be confined",
                    CommandRisk.VERIFY,
                )
        else:
            decision = self.context.permissions.decide_tool(name)
        if decision.action is PermissionAction.DENY:
            return ToolResult.fail(f"permission denied: {decision.reason}")
        if decision.action is PermissionAction.ASK:
            approved = bool(
                self.context.approval_handler
                and self.context.approval_handler(name, decision.reason)
            )
            if not approved:
                return ToolResult.fail(f"approval required: {decision.reason}")
        return None

    def dispatch(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        arguments = dict(arguments or {})
        tool = self.registry.get(name)
        if tool is None:
            return ToolResult.fail(f"unknown tool: {name}")
        denied = self._permission_error(name, arguments)
        if denied is not None:
            return denied
        try:
            value = tool.invoke(self.context, arguments)
            if inspect.isawaitable(value):
                return ToolResult.fail("async tool requires adispatch")
            return value if isinstance(value, ToolResult) else ToolResult.ok(value)
        except Exception as exc:  # tools must report errors, not tear down the agent loop
            return ToolResult.fail(f"{type(exc).__name__}: {exc}")

    async def adispatch(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        arguments = dict(arguments or {})
        tool = self.registry.get(name)
        if tool is None:
            return ToolResult.fail(f"unknown tool: {name}")
        denied = self._permission_error(name, arguments)
        if denied is not None:
            return denied
        try:
            value = await tool.ainvoke(self.context, arguments)
            return value if isinstance(value, ToolResult) else ToolResult.ok(value)
        except Exception as exc:
            return ToolResult.fail(f"{type(exc).__name__}: {exc}")

    async def dispatch_many(
        self, calls: Iterable[tuple[str, Mapping[str, Any]]]
    ) -> list[ToolResult]:
        """Execute adjacent safe reads concurrently and all side effects in order."""

        results: list[ToolResult] = []
        read_batch: list[tuple[str, Mapping[str, Any]]] = []

        async def flush_reads() -> None:
            if not read_batch:
                return
            batch_results = await asyncio.gather(
                *(self.adispatch(name, arguments) for name, arguments in read_batch)
            )
            results.extend(batch_results)
            read_batch.clear()

        for name, arguments in calls:
            tool = self.registry.get(name)
            if tool is not None and tool.read_only and tool.concurrency_safe:
                read_batch.append((name, arguments))
                continue
            await flush_reads()
            results.append(await self.adispatch(name, arguments))
        await flush_reads()
        return results

    execute = dispatch
    aexecute = adispatch


Dispatcher = ToolDispatcher


def _verification_paths_are_confined(context: ToolContext, arguments: Mapping[str, Any]) -> bool:
    assert context.guard is not None
    command = arguments.get("command", "")
    try:
        argv = shlex.split(command) if isinstance(command, str) else [str(item) for item in command]
        working = context.guard.validate_read(str(arguments.get("cwd", ".")))
    except (OSError, ValueError):
        return False
    skip_next_module = False
    for index, raw in enumerate(argv[1:], start=1):
        if skip_next_module:
            skip_next_module = False
            continue
        if raw == "-m" and index == 1:
            skip_next_module = True
            continue
        candidate_text = raw.split("=", 1)[1] if raw.startswith("-") and "=" in raw else raw
        if candidate_text.startswith("-") or candidate_text in {"test", "check", "lint", "build"}:
            continue
        candidate = Path(candidate_text).expanduser()
        path_like = (
            candidate.is_absolute() or "/" in candidate_text or (working / candidate).exists()
        )
        if not path_like:
            continue
        target = candidate if candidate.is_absolute() else working / candidate
        try:
            resolved = context.guard.resolve(target, must_exist=False)
        except (OSError, ValueError):
            return False
        if context.guard.is_sensitive(resolved):
            return False
    return True
