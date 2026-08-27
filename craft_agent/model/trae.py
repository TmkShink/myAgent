from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from .base import StreamingModelClient
from .trae_auth import load_credential
from .trae_catalog import TraeModel, load_models, resolve_model
from .trae_protocol import encode_messages, encode_tools, iter_sse
from .types import ModelEvent, ToolCallDelta, ToolDefinition, Usage

DEFAULT_TRAE_BASE_URL = "https://copilot-cn.bytedance.net"
TRAE_APP_ID = "6eefa01c-1036-4c7e-9ca5-d891f63bfcd8"


class TraeProviderError(RuntimeError):
    def __init__(
        self, message: str, *, code: str = "trae_error", status: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class TraeModelClient(StreamingModelClient):
    """Native adapter for TRAE CLI's raw-chat endpoint.

    Credentials are reloaded for every request, so login refreshes take effect
    without restarting CraftAgent. This adapter never invokes or wraps traecli.
    """

    def __init__(
        self,
        model: str,
        *,
        conversation_id: str | None = None,
        auth_path: str | Path | None = None,
        models_cache_path: str | Path | None = None,
        base_url: str = DEFAULT_TRAE_BASE_URL,
        reasoning_effort: str | None = None,
        max_tokens: int = 32_768,
        max_retries: int = 3,
        idle_timeout_seconds: float = 300,
        client: Any | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("TRAE base URL must use HTTPS (except localhost test servers)")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.model_selector = model
        self.conversation_id = conversation_id or str(uuid4())
        self.auth_path = auth_path
        self.models_cache_path = models_cache_path
        self.base_url = base_url.rstrip("/")
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.idle_timeout_seconds = idle_timeout_seconds
        self._owns_client = client is None
        if client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("Install the 'httpx' dependency to use TRAE") from exc
            client = httpx.AsyncClient(timeout=httpx.Timeout(idle_timeout_seconds))
        self.client = client

    def list_models(self) -> list[TraeModel]:
        return load_models(self.models_cache_path)

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    def _request(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolDefinition] | None
    ) -> tuple[dict[str, Any], dict[str, str], str]:
        model = resolve_model(self.model_selector, self.models_cache_path)
        credential = load_credential(self.auth_path)
        session_id = str(uuid4())
        wire_messages = encode_messages(messages)
        payload: dict[str, Any] = {
            "config_name": model.config_name,
            "model_name": model.backend_model,
            "messages": wire_messages,
            "session_id": session_id,
            "conversation_id": self.conversation_id,
            "is_preset": True,
            "max_tokens": self.max_tokens,
            "parallel_tool_calls": True,
        }
        for message in reversed(messages):
            if message.get("role") == "user":
                payload["user_input"] = str(message.get("content") or "")
                break
        if tools:
            payload["tools"] = encode_tools(tools)
        if self.reasoning_effort:
            if model.reasoning_levels and self.reasoning_effort not in model.reasoning_levels:
                supported = ", ".join(model.reasoning_levels)
                raise ValueError(
                    f"Reasoning effort {self.reasoning_effort!r} is unsupported by "
                    f"{model.slug}; supported: {supported}"
                )
            payload["reasoning_effort"] = self.reasoning_effort
        trace_id = uuid4().hex
        headers = {
            **credential.headers(),
            "accept": "text/event-stream",
            "content-type": "application/json",
            "version": "craft-agent/0.3.0",
            "x-app-id": TRAE_APP_ID,
            "x-ide-function": "traecli_next",
            "x-ide-version-code": datetime.now().strftime("%Y%m%d"),
            "x-flow-traceparent": f"00-{trace_id}-{trace_id[:16]}-01",
        }
        return payload, headers, model.slug

    async def _send(self, payload: dict[str, Any], headers: dict[str, str]) -> Any:
        url = f"{self.base_url}/api/ide/v2/llm_raw_chat"
        for attempt in range(self.max_retries + 1):
            try:
                request = self.client.build_request("POST", url, headers=headers, json=payload)
                response = await self.client.send(request, stream=True)
            except Exception:
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
                continue
            if response.status_code < 400:
                return response
            retryable = response.status_code == 429 or response.status_code >= 500
            if retryable and attempt < self.max_retries:
                delay = _retry_after(response.headers.get("retry-after"))
                await response.aclose()
                await asyncio.sleep(min(8.0, delay if delay is not None else 0.5 * (2**attempt)))
                continue
            error = await _http_error(response)
            await response.aclose()
            raise error
        raise AssertionError("retry loop exhausted unexpectedly")

    async def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelEvent]:
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported TRAE request options: {unknown}")
        payload, headers, model = self._request(messages, tools)
        response = await self._send(payload, headers)
        done = False
        try:
            async for event_name, data in iter_sse(response.aiter_bytes()):
                stripped = data.strip()
                if stripped == "[DONE]":
                    done = True
                    yield ModelEvent.finish("stop", model=model)
                    break
                if event_name not in {"output", "token_usage", "error", "done"}:
                    # TRAE may add keepalive/diagnostic events. They are not part
                    # of the model response and must not break a long-running turn.
                    continue
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    if event_name == "error":
                        raise TraeProviderError(data[:300], code="stream_error") from exc
                    raise TraeProviderError(
                        "TRAE returned malformed SSE JSON", code="invalid_stream"
                    ) from exc
                if event_name == "output":
                    if text := event.get("response"):
                        yield ModelEvent.text_delta(str(text), model=model)
                    for call in event.get("tool_calls") or ():
                        function = call.get("function_call") or call.get("function") or {}
                        yield ModelEvent.tool_delta(
                            ToolCallDelta(
                                index=int(call.get("index", 0) or 0),
                                id=call.get("id"),
                                name=function.get("name"),
                                arguments=str(function.get("arguments") or ""),
                            ),
                            model=model,
                        )
                elif event_name == "token_usage":
                    prompt = int(event.get("prompt_tokens", 0) or 0)
                    completion = int(event.get("completion_tokens", 0) or 0)
                    total = int(event.get("total_tokens", prompt + completion) or 0)
                    yield ModelEvent.usage_update(Usage(prompt, completion, total), model=model)
                elif event_name == "error":
                    message = event.get("message") or event.get("error") or "TRAE stream failed"
                    raise TraeProviderError(
                        str(message), code=str(event.get("code") or "stream_error")
                    )
                elif event_name == "done":
                    done = True
                    yield ModelEvent.finish(str(event.get("finish_reason") or "stop"), model=model)
                    break
        finally:
            await response.aclose()
        if not done:
            raise TraeProviderError(
                "TRAE stream closed before the done event", code="incomplete_stream"
            )


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(
                0.0, (parsedate_to_datetime(value) - datetime.now().astimezone()).total_seconds()
            )
        except (TypeError, ValueError, OverflowError):
            return None


async def _http_error(response: Any) -> TraeProviderError:
    status = int(response.status_code)
    try:
        body = json.loads((await response.aread()).decode("utf-8"))
        message = body.get("message") or body.get("error") or body.get("detail")
    except (ValueError, UnicodeDecodeError):
        message = None
    labels = {
        400: "invalid request",
        401: "authentication failed",
        403: "access denied",
        429: "rate limited",
    }
    safe = labels.get(status, "server error" if status >= 500 else "request failed")
    if isinstance(message, str) and len(message) <= 300:
        safe = f"{safe}: {message}"
    return TraeProviderError(f"TRAE {safe} (HTTP {status})", code=f"http_{status}", status=status)


TraeRawChatModel = TraeModelClient
