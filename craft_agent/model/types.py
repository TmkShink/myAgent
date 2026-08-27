from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class ModelEventType(StrEnum):
    TEXT_DELTA = "text_delta"
    TOOL_CALL_DELTA = "tool_call_delta"
    USAGE = "usage"
    FINISH = "finish"


@dataclass(slots=True, frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True, frozen=True)
class ToolCallDelta:
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass(slots=True)
class ModelResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: str | None = None
    model: str | None = None


@dataclass(slots=True, frozen=True)
class ModelEvent:
    type: ModelEventType
    text: str = ""
    tool_call_delta: ToolCallDelta | None = None
    usage: Usage | None = None
    finish_reason: str | None = None
    model: str | None = None

    @classmethod
    def text_delta(cls, text: str, *, model: str | None = None) -> ModelEvent:
        return cls(ModelEventType.TEXT_DELTA, text=text, model=model)

    @classmethod
    def tool_delta(cls, delta: ToolCallDelta, *, model: str | None = None) -> ModelEvent:
        return cls(ModelEventType.TOOL_CALL_DELTA, tool_call_delta=delta, model=model)

    @classmethod
    def usage_update(cls, usage: Usage, *, model: str | None = None) -> ModelEvent:
        return cls(ModelEventType.USAGE, usage=usage, model=model)

    @classmethod
    def finish(cls, reason: str | None, *, model: str | None = None) -> ModelEvent:
        return cls(ModelEventType.FINISH, finish_reason=reason, model=model)


Message = Mapping[str, Any]
ToolDefinition = Mapping[str, Any]
EventCallback = Callable[[ModelEvent], Awaitable[None] | None]


@runtime_checkable
class ModelClient(Protocol):
    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelEvent]: ...

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        on_event: EventCallback | None = None,
        **kwargs: Any,
    ) -> ModelResponse: ...
