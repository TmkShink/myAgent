"""Prompt construction, project instructions, and context compaction."""

from .instructions import (
    DEFAULT_INSTRUCTION_FILES,
    InstructionDocument,
    ProjectInstructions,
)
from .manager import CompactionResult, ContextManager, estimate_tokens

__all__ = [
    "DEFAULT_INSTRUCTION_FILES",
    "CompactionResult",
    "ContextManager",
    "InstructionDocument",
    "ProjectInstructions",
    "estimate_tokens",
]
