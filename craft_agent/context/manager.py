from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

Message = dict[str, Any]
Summarizer = Callable[..., Any]


def estimate_tokens(value: str | Message | Sequence[Message]) -> int:
    """Return a deterministic, dependency-free token approximation.

    The approximation intentionally errs slightly high for message metadata.
    Exact accounting belongs to a model-specific tokenizer at the API edge.
    """

    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    if not value:
        return 0
    ascii_chars = sum(ord(char) < 128 for char in value)
    non_ascii_chars = len(value) - ascii_chars
    return max(1, math.ceil(ascii_chars / 4 + non_ascii_chars / 2))


@dataclass(slots=True)
class CompactionResult:
    messages: list[Message]
    summary: str
    compacted_count: int
    tokens_before: int
    tokens_after: int


class ContextManager:
    """Build layered model context and compact older conversation turns."""

    def __init__(
        self,
        fixed_context: str = "",
        project_context: str = "",
        task_context: str = "",
        *,
        max_tokens: int = 16_000,
        recent_tokens: int | None = None,
        tool_result_limit: int = 12_000,
        summarizer: Summarizer | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if tool_result_limit <= 0:
            raise ValueError("tool_result_limit must be positive")
        self.fixed_context = fixed_context.strip()
        self.project_context = project_context.strip()
        self.task_context = task_context.strip()
        self.max_tokens = max_tokens
        self.recent_tokens = recent_tokens or max(1, max_tokens // 2)
        self.tool_result_limit = tool_result_limit
        self.summarizer = summarizer
        self.summary = ""
        self.compacted_message_count = 0

    def set_project_context(self, context: str) -> None:
        self.project_context = context.strip()

    def set_task_context(self, context: str) -> None:
        self.task_context = context.strip()

    def prepare_messages(self, messages: Sequence[Message]) -> list[Message]:
        recent = [self._truncate_tool_result(message) for message in messages]
        result = self.compact(recent)
        self.summary = result.summary
        return self._layered(result.messages, result.summary)

    # ``build`` is convenient at call sites and kept equivalent to prepare_messages.
    build = prepare_messages

    def compact(self, messages: Sequence[Message], *, force: bool = False) -> CompactionResult:
        normalized = [dict(message) for message in messages]
        before = estimate_tokens(normalized) + estimate_tokens(self._system_content())
        if not force and before <= self.max_tokens:
            return CompactionResult(normalized, self.summary, 0, before, before)

        split_at = self._recent_split(normalized)
        if split_at == 0 and normalized:
            split_at = len(normalized) - 1
        start = min(self.compacted_message_count, split_at)
        older, recent = normalized[start:split_at], normalized[split_at:]
        if not older:
            after = (
                estimate_tokens(recent)
                + estimate_tokens(self.summary)
                + estimate_tokens(self._system_content())
            )
            return CompactionResult(recent, self.summary, 0, before, after)

        summary = self._summarize(older, self.summary)
        self.compacted_message_count = split_at
        after = (
            estimate_tokens(recent)
            + estimate_tokens(summary)
            + estimate_tokens(self._system_content())
        )
        return CompactionResult(recent, summary, len(older), before, after)

    def token_estimate(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(self._layered(list(messages), self.summary))

    def _layered(self, messages: list[Message], summary: str) -> list[Message]:
        layers = []
        for title, content in (
            ("Fixed instructions", self.fixed_context),
            ("Project instructions", self.project_context),
            ("Current task", self.task_context),
        ):
            if content:
                layers.append(f"## {title}\n{content}")
        if summary:
            layers.append(f"## Earlier conversation (compacted)\n{summary}")
        if not layers:
            return messages
        return [{"role": "system", "content": "\n\n".join(layers)}, *messages]

    def _system_content(self) -> str:
        contexts = (self.fixed_context, self.project_context, self.task_context)
        return "\n".join(value for value in contexts if value)

    def _recent_split(self, messages: list[Message]) -> int:
        tokens = 0
        split_at = len(messages)
        for index in range(len(messages) - 1, -1, -1):
            cost = estimate_tokens(messages[index])
            if tokens and tokens + cost > self.recent_tokens:
                break
            tokens += cost
            split_at = index
        return _transaction_safe_split(messages, split_at)

    def _truncate_tool_result(self, message: Message) -> Message:
        copied = dict(message)
        is_tool = copied.get("role") == "tool" or copied.get("type") == "tool_result"
        content = copied.get("content")
        if not is_tool or not isinstance(content, str) or len(content) <= self.tool_result_limit:
            return copied
        removed = len(content) - self.tool_result_limit
        copied["content"] = (
            content[: self.tool_result_limit]
            + f"\n\n[tool result truncated: {removed} characters omitted]"
        )
        return copied

    def _summarize(self, older: list[Message], previous_summary: str) -> str:
        if self.summarizer is not None:
            parameters = inspect.signature(self.summarizer).parameters
            result = (
                self.summarizer(older, previous_summary)
                if len(parameters) >= 2
                else self.summarizer(older)
            )
            if isinstance(result, str):
                return result.strip()
            return json.dumps(result, ensure_ascii=False, sort_keys=True)
        return _deterministic_summary(older, previous_summary)


def _deterministic_summary(messages: Sequence[Message], previous_summary: str = "") -> str:
    sections: list[str] = []
    if previous_summary:
        sections.append(f"Previous rolling summary:\n{previous_summary}")
    sections.append("Compacted conversation:")
    for message in messages:
        role = str(message.get("role", message.get("type", "unknown")))
        content = message.get("content", message.get("data", ""))
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
        content = " ".join(content.split())
        if len(content) > 500:
            content = content[:500] + "…"
        sections.append(f"- {role}: {content or '[empty]'}")
    return "\n".join(sections)


def _transaction_safe_split(messages: Sequence[Message], split_at: int) -> int:
    """Never retain tool results without their preceding assistant tool call."""

    if split_at >= len(messages) or messages[split_at].get("role") != "tool":
        return split_at
    index = split_at
    while index > 0 and messages[index].get("role") == "tool":
        index -= 1
    if messages[index].get("role") == "assistant" and messages[index].get("tool_calls"):
        return index
    return split_at
