from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .base import ToolContext, ToolResult


def _display(context: ToolContext, path: Path) -> str:
    assert context.guard is not None
    return path.relative_to(context.guard.root).as_posix() or "."


def list_files(
    context: ToolContext,
    path: str = ".",
    *,
    recursive: bool = False,
    max_entries: int = 1_000,
) -> ToolResult:
    assert context.guard is not None
    directory = context.guard.validate_read(path)
    if not directory.is_dir():
        return ToolResult.fail(f"not a directory: {path}")
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    entries: list[dict[str, Any]] = []
    truncated = False
    for item in sorted(iterator, key=lambda value: value.as_posix()):
        if item.is_symlink() or context.guard.is_sensitive(item):
            continue
        entries.append(
            {
                "path": _display(context, item),
                "type": "directory" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            }
        )
        if len(entries) >= max_entries:
            truncated = True
            break
    return ToolResult.ok(entries, truncated=truncated, count=len(entries))


def read_file(
    context: ToolContext,
    path: str,
    *,
    offset: int = 0,
    limit: int | None = None,
    encoding: str = "utf-8",
) -> ToolResult:
    assert context.guard is not None
    file_path = context.guard.validate_read(path)
    if not file_path.is_file():
        return ToolResult.fail(f"not a file: {path}")
    if offset < 0 or (limit is not None and limit < 0):
        return ToolResult.fail("offset and limit must be non-negative")
    text = file_path.read_text(encoding=encoding)
    selected = text[offset:] if limit is None else text[offset : offset + limit]
    truncated = offset + len(selected) < len(text)
    if len(selected) > context.max_output_chars:
        selected = selected[: context.max_output_chars]
        truncated = True
    return ToolResult.ok(selected, truncated=truncated, total_chars=len(text), offset=offset)


def search_text(
    context: ToolContext,
    query: str,
    *,
    path: str = ".",
    glob: str = "*",
    regex: bool = False,
    case_sensitive: bool = True,
    max_results: int = 200,
) -> ToolResult:
    assert context.guard is not None
    root = context.guard.validate_read(path)
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(query if regex else re.escape(query), flags)
    candidates = [root] if root.is_file() else root.rglob(glob)
    matches: list[dict[str, Any]] = []
    for candidate in candidates:
        if (
            not candidate.is_file()
            or candidate.is_symlink()
            or context.guard.is_sensitive(candidate)
        ):
            continue
        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for line_number, line in enumerate(lines, 1):
            if pattern.search(line):
                matches.append(
                    {"path": _display(context, candidate), "line": line_number, "text": line}
                )
                if len(matches) >= max_results:
                    return ToolResult.ok(matches, truncated=True, count=len(matches))
    return ToolResult.ok(matches, truncated=False, count=len(matches))


def file_info(context: ToolContext, path: str) -> ToolResult:
    assert context.guard is not None
    target = context.guard.validate_read(path)
    stat = target.stat()
    return ToolResult.ok(
        {
            "path": _display(context, target),
            "type": "directory" if target.is_dir() else "file",
            "size": stat.st_size,
            "mode": oct(stat.st_mode & 0o777),
            "modified_ns": stat.st_mtime_ns,
        }
    )


def _record_modified(context: ToolContext, target: Path) -> None:
    if context.state is not None:
        context.state.modified_files.add(_display(context, target))


def write_file(
    context: ToolContext,
    path: str,
    content: str,
    *,
    overwrite: bool = True,
    encoding: str = "utf-8",
) -> ToolResult:
    assert context.guard is not None
    target = context.guard.validate_write(path)
    if target.exists() and not overwrite:
        return ToolResult.fail(f"file already exists: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(content)
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    _record_modified(context, target)
    return ToolResult.ok(
        {"path": _display(context, target), "bytes": len(content.encode(encoding))}
    )


def replace_text(
    context: ToolContext,
    path: str,
    old: str,
    new: str,
    *,
    count: int | None = None,
) -> ToolResult:
    assert context.guard is not None
    target = context.guard.validate_write(path)
    if not target.is_file():
        return ToolResult.fail(f"not a file: {path}")
    original = target.read_text(encoding="utf-8")
    occurrences = original.count(old)
    if not old or occurrences == 0:
        return ToolResult.fail("text to replace was not found")
    if count is None and occurrences != 1:
        return ToolResult.fail(
            f"text occurs {occurrences} times; provide count to make replacement explicit"
        )
    replacement_count = occurrences if count is None else count
    updated = original.replace(old, new, replacement_count)
    result = write_file(context, path, updated)
    if result.success:
        result.metadata["replacements"] = min(occurrences, replacement_count)
    return result


def _patch_paths(patch: str) -> tuple[list[str], int]:
    paths: list[str] = []
    strip = 0
    for line in patch.splitlines():
        if line.startswith(("*** Add File: ", "*** Update File: ", "*** Delete File: ")):
            paths.append(line.split(": ", 1)[1])
        elif line.startswith(("--- ", "+++ ")):
            raw = line[4:].split("\t", 1)[0]
            if raw != "/dev/null":
                paths.append(raw[2:] if raw.startswith(("a/", "b/")) else raw)
                strip = max(strip, int(raw.startswith(("a/", "b/"))))
    return paths, strip


def _apply_codex_patch(context: ToolContext, patch: str) -> ToolResult:
    assert context.guard is not None
    lines = patch.splitlines()
    if not lines or lines[0] != "*** Begin Patch" or lines[-1] != "*** End Patch":
        return ToolResult.fail("invalid Codex patch envelope")
    index = 1
    changed: list[str] = []
    while index < len(lines) - 1:
        header = lines[index]
        index += 1
        if header.startswith("*** Add File: "):
            path = header.removeprefix("*** Add File: ")
            content: list[str] = []
            while index < len(lines) - 1 and not lines[index].startswith("*** "):
                if not lines[index].startswith("+"):
                    return ToolResult.fail(f"invalid add-file line for {path}")
                content.append(lines[index][1:])
                index += 1
            result = write_file(context, path, "\n".join(content) + "\n", overwrite=False)
            if not result.success:
                return result
            changed.append(path)
        elif header.startswith("*** Delete File: "):
            path = header.removeprefix("*** Delete File: ")
            target = context.guard.validate_write(path)
            if not target.is_file():
                return ToolResult.fail(f"not a file: {path}")
            target.unlink()
            _record_modified(context, target)
            changed.append(path)
        elif header.startswith("*** Update File: "):
            path = header.removeprefix("*** Update File: ")
            target = context.guard.validate_write(path)
            if not target.is_file():
                return ToolResult.fail(f"not a file: {path}")
            source = target.read_text(encoding="utf-8")
            source_lines = source.splitlines()
            trailing_newline = source.endswith("\n")
            cursor = 0
            output: list[str] = []
            while index < len(lines) - 1 and not lines[index].startswith("*** "):
                if lines[index].startswith("@@"):
                    index += 1
                old: list[str] = []
                new: list[str] = []
                while index < len(lines) - 1 and not lines[index].startswith(("@@", "*** ")):
                    line = lines[index]
                    index += 1
                    if line == "*** End of File":
                        continue
                    if not line or line[0] not in " +-":
                        return ToolResult.fail(f"invalid update line for {path}: {line}")
                    if line[0] in " -":
                        old.append(line[1:])
                    if line[0] in " +":
                        new.append(line[1:])
                location = _find_subsequence(source_lines, old, cursor)
                if location < 0:
                    return ToolResult.fail(f"patch context not found in {path}")
                output.extend(source_lines[cursor:location])
                output.extend(new)
                cursor = location + len(old)
            output.extend(source_lines[cursor:])
            updated = "\n".join(output) + ("\n" if trailing_newline else "")
            result = write_file(context, path, updated)
            if not result.success:
                return result
            changed.append(path)
        else:
            return ToolResult.fail(f"unknown patch directive: {header}")
    return ToolResult.ok("patch applied", files=changed)


def _find_subsequence(haystack: list[str], needle: list[str], start: int) -> int:
    if not needle:
        return start
    for index in range(start, len(haystack) - len(needle) + 1):
        if haystack[index : index + len(needle)] == needle:
            return index
    return -1


def apply_patch(context: ToolContext, patch: str) -> ToolResult:
    """Apply a unified diff or Codex ``*** Begin Patch`` patch atomically per file."""

    assert context.guard is not None
    if patch.startswith("*** Begin Patch"):
        return _apply_codex_patch(context, patch)
    paths, strip = _patch_paths(patch)
    if not paths:
        return ToolResult.fail("patch contains no file paths")
    validated = [context.guard.validate_write(path) for path in paths]
    command = ["patch", f"-p{strip}", "--batch", "--forward"]
    # A dry run ensures malformed or partially applicable patches make no changes.
    dry = subprocess.run(
        [*command, "--dry-run"],
        cwd=context.guard.root,
        input=patch,
        text=True,
        capture_output=True,
        timeout=context.timeout,
        check=False,
    )
    if dry.returncode != 0:
        return ToolResult.fail(
            "patch did not apply cleanly",
            output=(dry.stdout + dry.stderr)[: context.max_output_chars],
        )
    applied = subprocess.run(
        command,
        cwd=context.guard.root,
        input=patch,
        text=True,
        capture_output=True,
        timeout=context.timeout,
        check=False,
    )
    if applied.returncode != 0:
        return ToolResult.fail(
            "patch failed", output=(applied.stdout + applied.stderr)[: context.max_output_chars]
        )
    for target in validated:
        _record_modified(context, target)
    return ToolResult.ok((applied.stdout + applied.stderr).strip(), files=sorted(set(paths)))
