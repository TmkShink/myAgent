from __future__ import annotations

import codecs
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any


def _text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return "".join(
            str(part.get("text", "")) if isinstance(part, Mapping) else str(part)
            for part in content
        )
    return str(content)


def encode_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    for message in messages:
        role = str(message.get("role", "user"))
        wire: dict[str, Any] = {
            "role": role,
            "content": [{"type": "text", "text": _text_content(message.get("content"))}],
        }
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for index, call in enumerate(message["tool_calls"]):
                function = call.get("function") or {}
                call_id = str(call.get("id") or f"call_{index}")
                name = str(function.get("name") or "")
                names[call_id] = name
                calls.append(
                    {
                        "index": index,
                        "id": call_id,
                        "type": "function",
                        "function_call": {
                            "name": name,
                            "arguments": function.get("arguments") or "{}",
                        },
                    }
                )
            wire["tool_calls"] = calls
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            wire["tool_call_id"] = call_id
            if name := message.get("name") or names.get(call_id):
                wire["name"] = str(name)
        encoded.append(wire)
    return encoded


def encode_tools(tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for tool in tools or ():
        function = tool.get("function") or tool
        result.append(
            {
                "type": "function",
                "function": {
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "parameters": json.dumps(
                        function.get("parameters") or {}, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            }
        )
    return result


async def iter_sse(chunks: AsyncIterator[bytes]) -> AsyncIterator[tuple[str, str]]:
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""

    def blocks(final: bool = False) -> list[str]:
        nonlocal buffer
        result: list[str] = []
        while match := re.search(r"\r\n\r\n|\n\n|\r\r", buffer):
            result.append(buffer[: match.start()])
            buffer = buffer[match.end() :]
        if final and buffer:
            result.append(buffer)
            buffer = ""
        return result

    async for chunk in chunks:
        buffer += decoder.decode(chunk)
        for block in blocks():
            parsed = _parse_sse_block(block)
            if parsed is not None:
                yield parsed
    buffer += decoder.decode(b"", final=True)
    for block in blocks(final=True):
        parsed = _parse_sse_block(block)
        if parsed is not None:
            yield parsed


def _parse_sse_block(block: str) -> tuple[str, str] | None:
    event = "message"
    data: list[str] = []
    for line in block.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line or line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    return (event, "\n".join(data)) if data else None
