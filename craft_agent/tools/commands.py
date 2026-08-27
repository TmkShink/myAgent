from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from typing import Any

from .base import ToolContext, ToolResult

_SECRET_ENV_MARKERS = (
    "API_KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "AUTHORIZATION",
    "COOKIE",
    "CREDENTIAL",
    "PRIVATE_KEY",
)


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    marker = f"\n... output truncated ({len(text) - limit} chars omitted) ...\n"
    if limit <= len(marker):
        return text[:limit], True
    head_size = max(0, (limit - len(marker)) // 2)
    tail_size = max(0, limit - len(marker) - head_size)
    return text[:head_size] + marker + text[-tail_size:], True


def _safe_child_environment(
    additions: Mapping[str, str] | None,
) -> tuple[dict[str, str], list[str]]:
    child: dict[str, str] = {}
    removed_values: list[str] = []
    for key, value in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_ENV_MARKERS):
            if len(value) >= 6:
                removed_values.append(value)
            continue
        child[key] = value
    if additions:
        child.update({str(key): str(value) for key, value in additions.items()})
    return child, removed_values


def _redact(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, "[REDACTED]")
    return text


def _run(
    context: ToolContext,
    command: str | Sequence[str],
    *,
    shell: bool,
    cwd: str = ".",
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> ToolResult:
    assert context.guard is not None
    working_directory = context.guard.validate_read(cwd)
    if not working_directory.is_dir():
        return ToolResult.fail(f"working directory is not a directory: {cwd}")
    if shell:
        if not isinstance(command, str):
            return ToolResult.fail("run_shell requires command to be a string")
        argv: str | list[str] = command
    else:
        try:
            argv = (
                shlex.split(command) if isinstance(command, str) else [str(arg) for arg in command]
            )
        except ValueError as exc:
            return ToolResult.fail(f"invalid command: {exc}")
        if not argv:
            return ToolResult.fail("command must not be empty")

    child_env, removed_secrets = _safe_child_environment(env)
    started = time.monotonic()
    if timeout is not None and timeout <= 0:
        return ToolResult.fail("timeout must be positive")
    effective_timeout = context.timeout if timeout is None else min(timeout, context.timeout)
    process: subprocess.Popen[str] | None = None
    try:
        process = subprocess.Popen(
            argv,
            cwd=working_directory,
            env=child_env,
            shell=shell,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=os.name != "nt",
        )
        stdout, stderr = process.communicate(timeout=effective_timeout)
    except subprocess.TimeoutExpired:
        assert process is not None
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:  # pragma: no cover - exercised on Windows
            process.kill()
        stdout, stderr = process.communicate()
        partial = _redact(stdout + stderr, removed_secrets)
        output, truncated = _truncate(partial, context.max_output_chars)
        return ToolResult.fail(
            f"command timed out after {effective_timeout:g}s",
            output=output,
            timeout=True,
            truncated=truncated,
            duration_seconds=time.monotonic() - started,
        )
    except OSError as exc:
        return ToolResult.fail(f"could not execute command: {exc}")

    stdout = _redact(stdout, removed_secrets)
    stderr = _redact(stderr, removed_secrets)
    combined = stdout
    if stderr:
        combined += ("\n" if combined and not combined.endswith("\n") else "") + stderr
    output, truncated = _truncate(combined, context.max_output_chars)
    metadata: dict[str, Any] = {
        "exit_code": process.returncode,
        "stdout": _truncate(stdout, context.max_output_chars)[0],
        "stderr": _truncate(stderr, context.max_output_chars)[0],
        "truncated": truncated,
        "duration_seconds": time.monotonic() - started,
    }
    if process.returncode:
        return ToolResult.fail(
            f"command exited with status {process.returncode}", output=output, **metadata
        )
    return ToolResult.ok(output, **metadata)


def run_command(
    context: ToolContext,
    command: str | Sequence[str],
    *,
    cwd: str = ".",
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> ToolResult:
    return _run(context, command, shell=False, cwd=cwd, timeout=timeout, env=env)


def run_shell(
    context: ToolContext,
    command: str,
    *,
    cwd: str = ".",
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> ToolResult:
    return _run(context, command, shell=True, cwd=cwd, timeout=timeout, env=env)


def git_status(context: ToolContext, *, short: bool = True) -> ToolResult:
    command = ["git", "status", "--short"] if short else ["git", "status"]
    return run_command(context, command)


def git_diff(
    context: ToolContext,
    *,
    staged: bool = False,
    path: str | None = None,
) -> ToolResult:
    command = ["git", "diff"]
    if staged:
        command.append("--cached")
    if path is not None:
        assert context.guard is not None
        safe_path = context.guard.relative(path)
        command.extend(["--", safe_path])
    return run_command(context, command)
