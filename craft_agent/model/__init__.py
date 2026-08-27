"""Provider-neutral model types and adapters."""

from .base import IncompleteToolCallError, StreamingModelClient
from .fake import FakeModel, ScriptedModel
from .openai import OpenAICompatibleModel, OpenAIModelClient
from .trae import TraeModelClient, TraeProviderError, TraeRawChatModel
from .trae_catalog import TraeModel
from .trae_catalog import load_models as load_trae_models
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
    "TraeModel",
    "TraeModelClient",
    "TraeProviderError",
    "TraeRawChatModel",
    "ToolCall",
    "ToolCallDelta",
    "ToolDefinition",
    "Usage",
    "load_trae_models",
]
