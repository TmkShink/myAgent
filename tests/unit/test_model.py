from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from craft_agent.model import (
    IncompleteToolCallError,
    ModelEventType,
    ModelResponse,
    OpenAIModelClient,
    ScriptedModel,
    ToolCall,
    Usage,
)


class StatusError(Exception):
    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.response = type(
            "Response",
            (),
            {"headers": {} if retry_after is None else {"Retry-After": retry_after}},
        )()


class AsyncChunks:
    def __init__(self, chunks: list[dict[str, Any]], error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error


@dataclass
class Completions:
    outcomes: list[Any]
    calls: int = 0

    async def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Client:
    def __init__(self, outcomes: list[Any]) -> None:
        self.chat = type("Chat", (), {"completions": Completions(outcomes)})()


def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "model": "test-model",
        "choices": [{"delta": delta, "finish_reason": finish_reason}],
    }


async def test_openai_adapter_assembles_text_tool_calls_usage_and_callback() -> None:
    stream = AsyncChunks(
        [
            chunk({"content": "hel"}),
            chunk(
                {
                    "content": "lo",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "read", "arguments": '{"pa'},
                        }
                    ],
                }
            ),
            chunk(
                {"tool_calls": [{"index": 0, "function": {"arguments": 'th":"README.md"}'}}]},
                "tool_calls",
            ),
            {
                "model": "test-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        ]
    )
    client = Client([stream])
    adapter = OpenAIModelClient("test-model", client=client)
    seen: list[ModelEventType] = []

    async def record(event: Any) -> None:
        seen.append(event.type)

    response = await adapter.complete([{"role": "user", "content": "hi"}], [], on_event=record)

    assert response == ModelResponse(
        content="hello",
        tool_calls=[
            ToolCall(
                id="call_1",
                name="read",
                arguments={"path": "README.md"},
                raw_arguments='{"path":"README.md"}',
            )
        ],
        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
        finish_reason="tool_calls",
        model="test-model",
    )
    assert seen.count(ModelEventType.TEXT_DELTA) == 2
    assert ModelEventType.FINISH in seen


@pytest.mark.parametrize("status", [401, 400])
async def test_authentication_and_bad_request_are_not_retried(status: int) -> None:
    client = Client([StatusError(status)])
    adapter = OpenAIModelClient("test-model", client=client, max_retries=3)

    with pytest.raises(StatusError):
        await adapter.complete([])

    assert client.chat.completions.calls == 1


async def test_rate_limit_and_server_errors_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("craft_agent.model.openai.asyncio.sleep", fake_sleep)
    client = Client(
        [
            StatusError(429, "1.25"),
            StatusError(503),
            AsyncChunks([chunk({"content": "ok"}, "stop")]),
        ]
    )
    adapter = OpenAIModelClient("test-model", client=client, max_retries=3, retry_base_seconds=0.5)

    response = await adapter.complete([])

    assert response.content == "ok"
    assert sleeps == [1.25, 1.0]
    assert client.chat.completions.calls == 3


async def test_stream_interruption_does_not_return_partial_tool_call() -> None:
    stream = AsyncChunks(
        [
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "write", "arguments": '{"path":'},
                        }
                    ]
                }
            )
        ],
        ConnectionError("stream disconnected"),
    )
    adapter = OpenAIModelClient("test-model", client=Client([stream]))

    with pytest.raises(ConnectionError, match="disconnected"):
        await adapter.complete([])


async def test_invalid_completed_tool_call_is_not_returned() -> None:
    stream = AsyncChunks(
        [
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "write", "arguments": '{"path":'},
                        }
                    ]
                },
                "tool_calls",
            )
        ]
    )
    adapter = OpenAIModelClient("test-model", client=Client([stream]))

    with pytest.raises(IncompleteToolCallError, match="invalid JSON"):
        await adapter.complete([])


async def test_scripted_model_records_requests_and_supports_sync_callback() -> None:
    scripted = ScriptedModel(
        [
            ModelResponse(
                content="done",
                finish_reason="stop",
                usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
            )
        ]
    )
    seen: list[str] = []

    response = await scripted.complete(
        [{"role": "user", "content": "go"}],
        [],
        on_event=lambda event: seen.append(event.type.value),
    )

    assert response.content == "done"
    assert response.finish_reason == "stop"
    assert scripted.requests[0]["messages"][0]["content"] == "go"
    assert seen == ["text_delta", "usage", "finish"]
