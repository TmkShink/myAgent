from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from .types import (
    EventCallback,
    ModelEvent,
    ModelEventType,
    ModelResponse,
    ToolCall,
    ToolDefinition,
    Usage,
)


class IncompleteToolCallError(ValueError):
    """The provider ended before a tool call could be assembled safely."""


class StreamingModelClient:
    """Convenience base class that assembles a streamed response."""

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelEvent]:
        raise NotImplementedError

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        on_event: EventCallback | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        content: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        usage: Usage | None = None
        finish_reason: str | None = None
        model: str | None = None

        async for event in self.stream(messages, tools=tools, **kwargs):
            if on_event is not None:
                callback_result = on_event(event)
                if inspect.isawaitable(callback_result):
                    await callback_result
            model = event.model or model
            if event.type is ModelEventType.TEXT_DELTA:
                content.append(event.text)
            elif event.type is ModelEventType.TOOL_CALL_DELTA:
                delta = event.tool_call_delta
                if delta is None:
                    raise IncompleteToolCallError("tool-call event did not contain a delta")
                call = calls.setdefault(delta.index, {"id": "", "name": "", "arguments": ""})
                if delta.id:
                    call["id"] = delta.id
                if delta.name:
                    call["name"] = delta.name
                call["arguments"] += delta.arguments
            elif event.type is ModelEventType.USAGE:
                usage = event.usage
            elif event.type is ModelEventType.FINISH:
                finish_reason = event.finish_reason

        tool_calls: list[ToolCall] = []
        for index in sorted(calls):
            call = calls[index]
            if not call["id"] or not call["name"]:
                raise IncompleteToolCallError(
                    f"tool call {index} is missing an id or function name"
                )
            try:
                arguments = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError as exc:
                raise IncompleteToolCallError(
                    f"tool call {call['id']} has incomplete or invalid JSON arguments"
                ) from exc
            if not isinstance(arguments, dict):
                raise IncompleteToolCallError(
                    f"tool call {call['id']} arguments must decode to a JSON object"
                )
            tool_calls.append(
                ToolCall(
                    id=call["id"],
                    name=call["name"],
                    arguments=arguments,
                    raw_arguments=call["arguments"],
                )
            )

        return ModelResponse(
            content="".join(content),
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
            model=model,
        )
