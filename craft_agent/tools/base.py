from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from craft_agent.core.state import AgentState
from craft_agent.safety import PermissionEngine, WorkspaceGuard

ToolHandler = Callable[..., Any]
ApprovalHandler = Callable[[str, str], bool]


@dataclass(slots=True)
class ToolResult:
    success: bool
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, output: Any = None, **metadata: Any) -> ToolResult:
        return cls(True, output=output, metadata=metadata)

    @classmethod
    def fail(cls, error: str, output: Any = None, **metadata: Any) -> ToolResult:
        return cls(False, output=output, error=error, metadata=metadata)

    @property
    def content(self) -> Any:
        return self.output

    @property
    def data(self) -> Any:
        return self.output

    @property
    def is_error(self) -> bool:
        return not self.success

    def __bool__(self) -> bool:
        return self.success

    def to_dict(self) -> dict[str, Any]:
        raw = {"success": self.success, "output": self.output}
        if self.error is not None:
            raw["error"] = self.error
        if self.metadata:
            raw["metadata"] = self.metadata
        return raw


@dataclass(slots=True)
class ToolContext:
    workspace: str | Path | None = None
    state: AgentState | None = None
    guard: WorkspaceGuard | None = None
    permissions: PermissionEngine | None = None
    approval_handler: ApprovalHandler | None = None
    timeout: float = 30.0
    max_output_chars: int = 20_000

    def __post_init__(self) -> None:
        workspace = self.workspace or (self.state.workspace if self.state is not None else None)
        if workspace is None:
            raise ValueError("ToolContext requires workspace or state.workspace")
        self.workspace = Path(workspace).expanduser().resolve()
        self.guard = self.guard or WorkspaceGuard(self.workspace)
        self.permissions = self.permissions or PermissionEngine()


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    handler: ToolHandler
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )
    read_only: bool = False
    destructive: bool = False
    concurrency_safe: bool = False

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    to_openai_schema = schema.fget

    def invoke(self, context: ToolContext, arguments: Mapping[str, Any] | None = None) -> Any:
        validated = dict(arguments or {})
        self.validate_arguments(validated)
        return self.handler(context, **validated)

    def validate_arguments(self, arguments: Mapping[str, Any]) -> None:
        _validate_schema(arguments, self.parameters, path=self.name)

    async def ainvoke(
        self, context: ToolContext, arguments: Mapping[str, Any] | None = None
    ) -> Any:
        value = self.invoke(context, arguments)
        return await value if inspect.isawaitable(value) else value


def _validate_schema(value: Any, schema: Mapping[str, Any], *, path: str) -> None:
    """Validate the small JSON-Schema subset used by built-in tools."""

    alternatives = schema.get("oneOf")
    if isinstance(alternatives, list):
        if not any(_schema_matches(value, option, path=path) for option in alternatives):
            raise ValueError(f"{path} does not match any allowed schema")
        return
    expected = schema.get("type")
    type_checks = {
        "object": lambda item: isinstance(item, Mapping),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "boolean": lambda item: isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
    }
    if expected in type_checks and not type_checks[expected](value):
        raise ValueError(f"{path} must be {expected}")
    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(item) for item in schema["enum"])
        raise ValueError(f"{path} must be one of: {allowed}")
    if expected == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        missing = [name for name in required if name not in value]
        if missing:
            raise ValueError(f"{path} is missing required fields: {', '.join(missing)}")
        if schema.get("additionalProperties") is False:
            unknown = set(value) - set(properties)
            if unknown:
                raise ValueError(f"{path} has unknown fields: {', '.join(sorted(unknown))}")
        for name, item in value.items():
            child_schema = properties.get(name)
            if isinstance(child_schema, Mapping):
                _validate_schema(item, child_schema, path=f"{path}.{name}")
    elif expected == "array" and isinstance(schema.get("items"), Mapping):
        for index, item in enumerate(value):
            _validate_schema(item, schema["items"], path=f"{path}[{index}]")
    if "minLength" in schema and len(value) < schema["minLength"]:
        raise ValueError(f"{path} must contain at least {schema['minLength']} characters")
    if "minItems" in schema and len(value) < schema["minItems"]:
        raise ValueError(f"{path} must contain at least {schema['minItems']} items")
    if "minimum" in schema and value < schema["minimum"]:
        raise ValueError(f"{path} must be at least {schema['minimum']}")
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        raise ValueError(f"{path} must be greater than {schema['exclusiveMinimum']}")


def _schema_matches(value: Any, schema: Mapping[str, Any], *, path: str) -> bool:
    try:
        _validate_schema(value, schema, path=path)
    except (TypeError, ValueError):
        return False
    return True
