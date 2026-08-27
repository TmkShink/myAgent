"""Local tools available to the model."""

from .base import Tool, ToolContext, ToolResult
from .builtin import BUILTIN_TOOLS, create_default_registry, default_registry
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
from .registry import Dispatcher, ToolDispatcher, ToolRegistry

__all__ = [
    "BUILTIN_TOOLS",
    "Dispatcher",
    "Tool",
    "ToolContext",
    "ToolDispatcher",
    "ToolRegistry",
    "ToolResult",
    "apply_patch",
    "create_default_registry",
    "create_checkpoint",
    "default_registry",
    "file_info",
    "finish",
    "git_diff",
    "git_status",
    "list_files",
    "read_file",
    "replace_text",
    "restore_checkpoint",
    "run_command",
    "run_shell",
    "search_text",
    "update_plan",
    "write_file",
]
