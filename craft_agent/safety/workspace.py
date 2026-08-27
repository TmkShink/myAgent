from __future__ import annotations

import os
from pathlib import Path


class WorkspaceViolation(ValueError):
    """Raised when a path would escape or compromise the workspace."""


class WorkspaceGuard:
    """Resolve paths without allowing traversal or symlink escapes.

    Reads may access ordinary files below the workspace. Writes additionally
    reject metadata, secret, and version-control paths.
    """

    _SENSITIVE_NAMES = {
        ".env",
        ".git",
        ".hg",
        ".svn",
        ".ssh",
        ".aws",
        ".craft",
        ".gnupg",
        "credentials",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
    }

    def __init__(self, workspace: str | os.PathLike[str]) -> None:
        root = Path(workspace).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise WorkspaceViolation(f"workspace is not a directory: {root}")
        self.root = root

    def _candidate(self, path: str | os.PathLike[str]) -> Path:
        raw = Path(path).expanduser()
        if ".." in raw.parts:
            raise WorkspaceViolation(f"path traversal is not allowed: {path}")
        return raw if raw.is_absolute() else self.root / raw

    def is_sensitive(self, path: str | os.PathLike[str]) -> bool:
        candidate = self._candidate(path)
        try:
            relative = candidate.relative_to(self.root)
        except ValueError:
            return True
        lowered = [part.lower() for part in relative.parts]
        return any(part in self._SENSITIVE_NAMES or part.startswith(".env.") for part in lowered)

    def resolve(
        self,
        path: str | os.PathLike[str],
        *,
        must_exist: bool = False,
        allow_symlinks: bool = False,
    ) -> Path:
        candidate = self._candidate(path)
        try:
            relative = candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceViolation(f"path is outside workspace: {path}") from exc

        current = self.root
        for part in relative.parts:
            current /= part
            if current.is_symlink() and not allow_symlinks:
                raise WorkspaceViolation(f"symlink paths are not allowed: {path}")

        resolved = candidate.resolve(strict=False)
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceViolation(f"path escapes workspace: {path}") from exc
        if must_exist and not candidate.exists():
            raise WorkspaceViolation(f"path does not exist: {path}")
        return resolved

    def validate_read(self, path: str | os.PathLike[str], *, must_exist: bool = True) -> Path:
        resolved = self.resolve(path, must_exist=must_exist)
        if self.is_sensitive(resolved):
            raise WorkspaceViolation(f"reading sensitive path is not allowed: {path}")
        return resolved

    def validate_write(self, path: str | os.PathLike[str]) -> Path:
        resolved = self.resolve(path)
        if self.is_sensitive(resolved):
            raise WorkspaceViolation(f"writing sensitive path is not allowed: {path}")
        return resolved

    def relative(self, path: str | os.PathLike[str]) -> str:
        return self.resolve(path).relative_to(self.root).as_posix()
