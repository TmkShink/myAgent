"""Provider-neutral model types and adapters."""

from .base import IncompleteToolCallError, StreamingModelClient
from .fake import FakeModel, ScriptedModel
from .openai import OpenAICompatibleModel, OpenAIModelClient
from .types import (
    EventCallback,
    Message,
    ModelClient,
    ModelEvent,
    ModelEventType,
    ModelResponse,
    ToolCall,
    ToolCallDelta,
    ToolDefinition,
    Usage,
)

__all__ = [
    "FakeModel",
    "EventCallback",
    "IncompleteToolCallError",
    "Message",
    "ModelClient",
    "ModelEvent",
    "ModelEventType",
    "ModelResponse",
    "OpenAICompatibleModel",
    "OpenAIModelClient",
    "ScriptedModel",
    "StreamingModelClient",
    "ToolCall",
    "ToolCallDelta",
    "ToolDefinition",
    "Usage",
]
