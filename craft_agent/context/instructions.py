from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_INSTRUCTION_FILES = (
    "AGENTS.md",
    "CLAUDE.md",
    "CRAFT.md",
    ".github/copilot-instructions.md",
)


@dataclass(frozen=True, slots=True)
class InstructionDocument:
    path: Path
    content: str


class ProjectInstructions:
    """Discover and render repository-local agent instruction files.

    Root instructions are always considered.  When ``task_path`` is supplied,
    instruction files in directories between the workspace and that path are
    included as increasingly specific overrides.
    """

    def __init__(
        self,
        workspace: str | Path,
        filenames: tuple[str, ...] = DEFAULT_INSTRUCTION_FILES,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.filenames = filenames

    def discover(self, task_path: str | Path | None = None) -> list[Path]:
        directories = self._directories_for(task_path)
        found: list[Path] = []
        seen: set[Path] = set()
        for directory in directories:
            for filename in self.filenames:
                candidate = (directory / filename).resolve()
                if candidate in seen or not self._is_within_workspace(candidate):
                    continue
                if candidate.is_file():
                    seen.add(candidate)
                    found.append(candidate)
        return found

    def read(self, task_path: str | Path | None = None) -> list[InstructionDocument]:
        documents: list[InstructionDocument] = []
        for path in self.discover(task_path):
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            if content.strip():
                documents.append(InstructionDocument(path=path, content=content.strip()))
        return documents

    def load(self, task_path: str | Path | None = None) -> str:
        sections = []
        for document in self.read(task_path):
            relative = document.path.relative_to(self.workspace)
            sections.append(f"## Project instructions: {relative}\n\n{document.content}")
        return "\n\n".join(sections)

    @property
    def content(self) -> str:
        return self.load()

    def _directories_for(self, task_path: str | Path | None) -> list[Path]:
        if task_path is None:
            return [self.workspace]

        raw = Path(task_path).expanduser()
        target = (self.workspace / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if target.is_file() or (not target.exists() and target.suffix):
            target = target.parent
        if not self._is_within_workspace(target):
            raise ValueError(f"task path is outside workspace: {task_path}")

        relative = target.relative_to(self.workspace)
        directories = [self.workspace]
        current = self.workspace
        for part in relative.parts:
            current /= part
            directories.append(current)
        return directories

    def _is_within_workspace(self, path: Path) -> bool:
        return path == self.workspace or self.workspace in path.parents
