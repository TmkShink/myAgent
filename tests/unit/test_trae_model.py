from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from craft_agent.config import AgentConfig
from craft_agent.model.trae import TraeModelClient, TraeProviderError
from craft_agent.model.trae_auth import TraeAuthError, load_credential
from craft_agent.model.trae_catalog import load_models, resolve_model
from craft_agent.model.trae_protocol import encode_messages, encode_tools, iter_sse
from craft_agent.tools import create_default_registry


def _write_auth(path: Path, *, token: str = "secret-token", expired: bool = False) -> None:
    expiry = datetime.now(UTC) + (timedelta(hours=-1) if expired else timedelta(hours=1))
    path.write_text(
        json.dumps(
            {
                "trae": {
                    "access_token": token,
                    "credential_kind": "cloud_ide_jwt",
                    "expires_at": expiry.isoformat(),
                }
            }
        ),
        encoding="utf-8",
    )


def _write_models(path: Path) -> None:
    path.write_text(
        json.dumps(
            [
                {
                    "slug": "Test-Model",
                    "config_name": "test-model",
                    "context_window": 1000,
                    "supported_in_api": True,
                    "business_metadata": {
                        "variants": {
                            "standard_key": "test-model__dev",
                            "standard_context_window": 900,
                            "standard_supported_reasoning_levels": [
                                {"effort": "low"},
                                {"effort": "high"},
                            ],
                            "max_key": "test-model__max",
                            "max_context_window": 2000,
                        }
                    },
                },
                {"slug": "Hidden", "config_name": "hidden", "supported_in_api": False},
            ]
        ),
        encoding="utf-8",
    )


def test_auth_is_validated_without_leaking_token(tmp_path: Path) -> None:
    auth = tmp_path / "auth.json"
    _write_auth(auth, expired=True)
    with pytest.raises(TraeAuthError) as caught:
        load_credential(auth)
    assert "secret-token" not in str(caught.value)


def test_catalog_exposes_standard_and_max_variants(tmp_path: Path) -> None:
    cache = tmp_path / "models.json"
    _write_models(cache)
    models = load_models(cache)
    assert [model.slug for model in models] == ["Test-Model", "Test-Model-max"]
    assert models[0].reasoning_levels == ("low", "high")
    assert resolve_model("test-model-max", cache).backend_model == "test-model__max"


def test_protocol_encodes_tool_history_and_schema() -> None:
    messages = encode_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "read_file", "arguments": '{"path":"a"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "hello"},
        ]
    )
    assert messages[0]["tool_calls"][0]["function_call"]["name"] == "read_file"
    assert messages[1]["name"] == "read_file"
    tools = encode_tools(
        [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    )
    assert json.loads(tools[0]["function"]["parameters"]) == {"type": "object"}


def test_trae_protocol_preserves_nested_update_plan_contract() -> None:
    registry = create_default_registry()
    encoded = encode_tools([registry.require("update_plan").schema])[0]
    parameters = json.loads(encoded["function"]["parameters"])
    item_schema = parameters["properties"]["items"]["items"]

    assert item_schema["required"] == ["step", "status"]
    assert item_schema["additionalProperties"] is False
    assert item_schema["properties"]["status"]["enum"] == [
        "pending",
        "in_progress",
        "completed",
    ]


@pytest.mark.asyncio
async def test_sse_parser_handles_utf8_chunk_boundaries() -> None:
    data = 'event: output\r\ndata: {"response":"你好"}\r\n\r\nevent: done\ndata: {}\n\n'.encode()

    async def chunks():
        for byte in data:
            yield bytes([byte])

    assert [item async for item in iter_sse(chunks())] == [
        ("output", '{"response":"你好"}'),
        ("done", "{}"),
    ]


@pytest.mark.asyncio
async def test_client_ignores_unknown_keepalive_and_accepts_done_sentinel(
    tmp_path: Path,
) -> None:
    auth = tmp_path / "auth.json"
    cache = tmp_path / "models.json"
    _write_auth(auth)
    _write_models(cache)

    async def handler(request: httpx.Request) -> httpx.Response:
        stream = (
            "event: ping\ndata: keepalive\n\n"
            'event: output\ndata: {"response":"OK"}\n\n'
            "event: done\ndata: [DONE]\n\n"
        )
        return httpx.Response(200, text=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = TraeModelClient(
            "Test-Model",
            auth_path=auth,
            models_cache_path=cache,
            base_url="http://localhost",
            client=http,
        )
        response = await client.complete([{"role": "user", "content": "hi"}])

    assert response.content == "OK"
    assert response.finish_reason == "stop"


@pytest.mark.asyncio
async def test_client_maps_named_sse_and_request(tmp_path: Path) -> None:
    auth = tmp_path / "auth.json"
    cache = tmp_path / "models.json"
    _write_auth(auth)
    _write_models(cache)
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = request.headers
        captured["body"] = json.loads(request.content)
        output = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "c1",
                    "function_call": {
                        "name": "read_file",
                        "arguments": '{"path":"a"}',
                    },
                }
            ]
        }
        usage = {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
        stream = "".join(
            (
                f"event: output\ndata: {json.dumps(output)}\n\n",
                f"event: token_usage\ndata: {json.dumps(usage)}\n\n",
                'event: done\ndata: {"finish_reason":"tool_calls"}\n\n',
            )
        )
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = TraeModelClient(
            "Test-Model",
            auth_path=auth,
            models_cache_path=cache,
            base_url="http://localhost",
            reasoning_effort="high",
            client=http,
        )
        response = await client.complete(
            [{"role": "user", "content": "read a"}],
            tools=[{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
        )
    assert response.tool_calls[0].arguments == {"path": "a"}
    assert response.usage and response.usage.total_tokens == 7
    assert captured["headers"]["x-ide-token"] == "secret-token"
    assert captured["body"]["conversation_id"]
    assert captured["body"]["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_client_rejects_stream_without_done(tmp_path: Path) -> None:
    auth = tmp_path / "auth.json"
    cache = tmp_path / "models.json"
    _write_auth(auth)
    _write_models(cache)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='event: output\ndata: {"response":"partial"}\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = TraeModelClient(
            "Test-Model",
            auth_path=auth,
            models_cache_path=cache,
            base_url="http://localhost",
            client=http,
        )
        with pytest.raises(TraeProviderError, match="before the done event"):
            await client.complete([{"role": "user", "content": "hi"}])


def test_trae_config_does_not_require_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRAFT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = AgentConfig.from_env(provider="trae")
    assert config.provider == "trae"
    assert config.model == "DeepSeek-V4-Flash"
