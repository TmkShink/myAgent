from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from .base import StreamingModelClient
from .types import ModelEvent, ToolCallDelta, ToolDefinition, Usage


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = _get(response, "status_code")
    return status if isinstance(status, int) else None


def _retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = _get(response, "headers", {}) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


class OpenAIModelClient(StreamingModelClient):
    """Adapter for OpenAI and OpenAI-compatible chat-completions APIs."""

    def __init__(
        self,
        model: str,
        *,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        retry_base_seconds: float = 0.5,
        retry_max_seconds: float = 8.0,
        **client_kwargs: Any,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover - packaging/environment failure
                raise RuntimeError(
                    "Install the 'openai' dependency to use OpenAIModelClient"
                ) from exc
            client_options = dict(client_kwargs)
            if api_key is not None:
                client_options["api_key"] = api_key
            if base_url is not None:
                client_options["base_url"] = base_url
            # Retry here so the SDK cannot add a second, opaque retry loop.
            client_options.setdefault("max_retries", 0)
            client = AsyncOpenAI(**client_options)
        self.model = model
        self.client = client
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds

    async def _open_stream(self, request: dict[str, Any]) -> Any:
        for attempt in range(self.max_retries + 1):
            try:
                result = self.client.chat.completions.create(**request)
                return await result if inspect.isawaitable(result) else result
            except Exception as exc:
                status = _status_code(exc)
                retryable = status == 429 or (status is not None and 500 <= status <= 599)
                if not retryable or attempt >= self.max_retries:
                    raise
                retry_after = _retry_after(exc)
                delay = min(
                    self.retry_max_seconds,
                    retry_after
                    if retry_after is not None
                    else self.retry_base_seconds * (2**attempt),
                )
                await asyncio.sleep(delay)
        raise AssertionError("retry loop exhausted unexpectedly")

    async def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelEvent]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
            **kwargs,
        }
        if tools:
            request["tools"] = [dict(tool) for tool in tools]

        # Only creation is retried. Once a stream yields data, replaying it could
        # duplicate text or turn an interrupted tool call into a corrupt one.
        provider_stream = await self._open_stream(request)
        async for chunk in provider_stream:
            model = _get(chunk, "model")
            usage = _get(chunk, "usage")
            if usage is not None:
                prompt = int(_get(usage, "prompt_tokens", 0) or 0)
                completion = int(_get(usage, "completion_tokens", 0) or 0)
                total = int(_get(usage, "total_tokens", prompt + completion) or 0)
                yield ModelEvent.usage_update(
                    Usage(input_tokens=prompt, output_tokens=completion, total_tokens=total),
                    model=model,
                )

            choices = _get(chunk, "choices", ()) or ()
            for choice in choices:
                delta = _get(choice, "delta") or {}
                content = _get(delta, "content")
                if content:
                    yield ModelEvent.text_delta(str(content), model=model)
                for tool_delta in _get(delta, "tool_calls", ()) or ():
                    function = _get(tool_delta, "function") or {}
                    yield ModelEvent.tool_delta(
                        ToolCallDelta(
                            index=int(_get(tool_delta, "index", 0) or 0),
                            id=_get(tool_delta, "id"),
                            name=_get(function, "name"),
                            arguments=_get(function, "arguments", "") or "",
                        ),
                        model=model,
                    )
                finish_reason = _get(choice, "finish_reason")
                if finish_reason is not None:
                    yield ModelEvent.finish(str(finish_reason), model=model)


# Short alias for callers that name adapters by provider.
OpenAICompatibleModel = OpenAIModelClient
