from __future__ import annotations

import json
from collections import deque
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from typing import Any

from .base import StreamingModelClient
from .types import ModelEvent, ModelResponse, ToolCallDelta, ToolDefinition

Script = ModelResponse | Iterable[ModelEvent] | BaseException


class ScriptedModel(StreamingModelClient):
    """Deterministic model used by integration tests and examples."""

    def __init__(self, scripts: Iterable[Script] = ()) -> None:
        self._scripts = deque(scripts)
        self.requests: list[dict[str, Any]] = []

    def add(self, script: Script) -> None:
        self._scripts.append(script)

    async def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelEvent]:
        self.requests.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": None if tools is None else [dict(tool) for tool in tools],
                **kwargs,
            }
        )
        if not self._scripts:
            raise RuntimeError("ScriptedModel has no responses remaining")
        script = self._scripts.popleft()
        if isinstance(script, BaseException):
            raise script
        if isinstance(script, ModelResponse):
            if script.content:
                yield ModelEvent.text_delta(script.content, model=script.model)
            for index, call in enumerate(script.tool_calls):
                yield ModelEvent.tool_delta(
                    ToolCallDelta(
                        index=index,
                        id=call.id,
                        name=call.name,
                        arguments=call.raw_arguments or json.dumps(call.arguments),
                    ),
                    model=script.model,
                )
            if script.usage is not None:
                yield ModelEvent.usage_update(script.usage, model=script.model)
            yield ModelEvent.finish(script.finish_reason, model=script.model)
            return
        for event in script:
            yield event


class FakeModel(ScriptedModel):
    """Backwards-friendly name for the deterministic scripted model."""
