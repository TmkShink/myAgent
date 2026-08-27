from __future__ import annotations

from typing import Any

from .base import Tool
from .commands import git_diff, git_status, run_command, run_shell
from .filesystem import (
    apply_patch,
    file_info,
    list_files,
    read_file,
    replace_text,
    search_text,
    write_file,
)
from .lifecycle import create_checkpoint, finish, restore_checkpoint, update_plan
from .registry import ToolRegistry


def _object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


BUILTIN_TOOLS = (
    Tool(
        "list_files",
        "List files within the workspace. Use a workspace-relative path such as '.'.",
        list_files,
        _object(
            {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative directory; use '.' for the root, never '/'.",
                },
                "recursive": {"type": "boolean"},
                "max_entries": {"type": "integer", "minimum": 1},
            }
        ),
        read_only=True,
        concurrency_safe=True,
    ),
    Tool(
        "read_file",
        "Read a UTF-8 text file using a workspace-relative path; never use an absolute path.",
        read_file,
        _object(
            {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative file path, for example 'src/app.py'.",
                },
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 0},
            },
            ["path"],
        ),
        read_only=True,
        concurrency_safe=True,
    ),
    Tool(
        "search_text",
        "Search workspace text files.",
        search_text,
        _object(
            {
                "query": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
                "regex": {"type": "boolean"},
                "case_sensitive": {"type": "boolean"},
                "max_results": {"type": "integer"},
            },
            ["query"],
        ),
        read_only=True,
        concurrency_safe=True,
    ),
    Tool(
        "file_info",
        "Return metadata for a workspace path.",
        file_info,
        _object({"path": {"type": "string"}}, ["path"]),
        read_only=True,
        concurrency_safe=True,
    ),
    Tool(
        "apply_patch",
        "Apply a unified diff inside the workspace.",
        apply_patch,
        _object({"patch": {"type": "string"}}, ["patch"]),
        destructive=True,
    ),
    Tool(
        "replace_text",
        "Replace an exact text fragment in a file.",
        replace_text,
        _object(
            {
                "path": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
                "count": {"type": "integer", "minimum": 1},
            },
            ["path", "old", "new"],
        ),
        destructive=True,
    ),
    Tool(
        "write_file",
        "Write a file atomically inside the workspace.",
        write_file,
        _object(
            {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            ["path", "content"],
        ),
        destructive=True,
    ),
    Tool(
        "run_command",
        "Run an argv-style command without a shell.",
        run_command,
        _object(
            {
                "command": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
                "cwd": {"type": "string"},
                "timeout": {"type": "number", "exclusiveMinimum": 0},
                "env": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            ["command"],
        ),
    ),
    Tool(
        "run_shell",
        "Run a command through the system shell.",
        run_shell,
        _object(
            {
                "command": {"type": "string"},
                "cwd": {"type": "string"},
                "timeout": {"type": "number", "exclusiveMinimum": 0},
                "env": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            ["command"],
        ),
        destructive=True,
    ),
    Tool(
        "git_status",
        "Show repository status.",
        git_status,
        _object({"short": {"type": "boolean"}}),
        read_only=True,
        concurrency_safe=True,
    ),
    Tool(
        "git_diff",
        "Show repository changes.",
        git_diff,
        _object(
            {
                "staged": {"type": "boolean"},
                "path": {"type": "string"},
            }
        ),
        read_only=True,
        concurrency_safe=True,
    ),
    Tool(
        "create_checkpoint",
        "Snapshot workspace files before making changes.",
        create_checkpoint,
        _object({"label": {"type": "string"}}),
    ),
    Tool(
        "restore_checkpoint",
        "Restore files changed by this session to a prior checkpoint.",
        restore_checkpoint,
        _object({"checkpoint_id": {"type": "string"}}),
        destructive=True,
    ),
    Tool(
        "update_plan",
        "Replace the execution plan. Each item uses step, status, and optional evidence fields.",
        update_plan,
        _object(
            {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": _object(
                        {
                            "step": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Concrete, independently verifiable plan step.",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                            },
                            "evidence": {
                                "type": "string",
                                "description": "Evidence for a completed step, when available.",
                            },
                        },
                        ["step", "status"],
                    ),
                },
            },
            ["items"],
        ),
    ),
    Tool(
        "finish",
        "Mark the agent session complete or failed.",
        finish,
        _object(
            {
                "summary": {"type": "string"},
                "success": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            ["summary"],
        ),
    ),
)


def create_default_registry() -> ToolRegistry:
    return ToolRegistry(BUILTIN_TOOLS)


default_registry = create_default_registry
