from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class PermissionProfile(StrEnum):
    SAFE = "safe"
    STANDARD = "standard"
    YOLO = "yolo"


class CommandRisk(StrEnum):
    READ_ONLY = "read_only"
    VERIFY = "verify"
    WRITE = "write"
    NETWORK = "network"
    INSTALL = "install"
    GIT_WRITE = "git_write"
    DESTRUCTIVE = "destructive"
    PROHIBITED = "prohibited"


class PermissionAction(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    action: PermissionAction
    reason: str
    risk: CommandRisk | None = None

    @property
    def allowed(self) -> bool:
        return self.action is PermissionAction.ALLOW

    @property
    def requires_approval(self) -> bool:
        return self.action is PermissionAction.ASK


_READ_COMMANDS = {
    "basename",
    "cat",
    "cut",
    "diff",
    "dirname",
    "du",
    "env",
    "find",
    "git",
    "grep",
    "head",
    "jq",
    "ls",
    "pwd",
    "rg",
    "sed",
    "sort",
    "stat",
    "tail",
    "test",
    "tree",
    "uname",
    "uniq",
    "wc",
    "which",
}
_WRITE_COMMANDS = {
    "cargo",
    "cp",
    "go",
    "make",
    "mkdir",
    "mv",
    "npm",
    "npx",
    "pip",
    "pip3",
    "pytest",
    "python",
    "python3",
    "ruff",
    "touch",
}
_DESTRUCTIVE_COMMANDS = {
    "chmod",
    "chown",
    "dd",
    "kill",
    "killall",
    "mkfs",
    "rm",
    "rmdir",
    "shutdown",
}
_NETWORK_COMMANDS = {"curl", "ftp", "nc", "netcat", "scp", "ssh", "wget"}
_INSTALL_PATTERNS = {
    ("npm", "install"),
    ("npm", "i"),
    ("pip", "install"),
    ("pip3", "install"),
    ("python", "-m", "pip"),
    ("python3", "-m", "pip"),
    ("cargo", "install"),
}
_SHELL_OPERATORS = re.compile(r"(?:^|\s)(?:&&|\|\||;|>|>>|<|\|)(?:\s|$)")


def classify_command(command: str | Sequence[str]) -> CommandRisk:
    """Conservatively classify a command before execution."""

    if isinstance(command, str):
        if "\n" in command or _SHELL_OPERATORS.search(command):
            return CommandRisk.DESTRUCTIVE
        try:
            argv = shlex.split(command)
        except ValueError:
            return CommandRisk.PROHIBITED
    else:
        argv = [str(value) for value in command]
    if not argv:
        return CommandRisk.PROHIBITED

    executable = argv[0].rsplit("/", 1)[-1].lower()
    joined = " ".join(argv).lower()
    if executable in {"sudo", "su"} or any(
        token in joined for token in ("/dev/", "--no-preserve-root")
    ):
        return CommandRisk.PROHIBITED
    is_python = executable.startswith("python")
    if is_python:
        safe_modules = {"pytest", "ruff", "mypy", "compileall", "unittest"}
        if len(argv) >= 3 and argv[1] == "-m" and argv[2] in safe_modules:
            if argv[2] != "ruff" or (len(argv) >= 4 and argv[3] == "check"):
                return CommandRisk.VERIFY
            return CommandRisk.WRITE
        return CommandRisk.DESTRUCTIVE
    if executable in {"node", "ruby", "perl", "bash", "sh", "zsh"}:
        return CommandRisk.DESTRUCTIVE
    if executable == "rm" and any(
        argument in {"/", ".", "./", "~", "*", "./*"} for argument in argv[1:]
    ):
        return CommandRisk.PROHIBITED
    lowered_argv = tuple(arg.lower() for arg in argv)
    if executable in {"pytest", "py.test", "mypy", "pyright"}:
        return CommandRisk.VERIFY
    if executable == "ruff" and len(lowered_argv) >= 2 and lowered_argv[1] == "check":
        return CommandRisk.VERIFY
    if executable in {"npm", "pnpm", "yarn"} and (
        len(lowered_argv) >= 2
        and lowered_argv[1] == "test"
        or len(lowered_argv) >= 3
        and lowered_argv[1] == "run"
        and lowered_argv[2] in {"test", "lint", "build"}
    ):
        return CommandRisk.VERIFY
    if (
        executable == "cargo"
        and len(lowered_argv) >= 2
        and lowered_argv[1]
        in {
            "test",
            "check",
            "clippy",
        }
    ):
        return CommandRisk.VERIFY
    if executable == "go" and len(lowered_argv) >= 2 and lowered_argv[1] == "test":
        return CommandRisk.VERIFY
    if (
        executable == "make"
        and len(lowered_argv) >= 2
        and lowered_argv[1]
        in {
            "test",
            "check",
            "lint",
        }
    ):
        return CommandRisk.VERIFY
    if executable in _DESTRUCTIVE_COMMANDS:
        return CommandRisk.DESTRUCTIVE
    if executable in _NETWORK_COMMANDS:
        return CommandRisk.NETWORK
    if any(lowered_argv[: len(pattern)] == pattern for pattern in _INSTALL_PATTERNS):
        return CommandRisk.INSTALL
    if executable == "git":
        subcommand = next((arg for arg in argv[1:] if not arg.startswith("-")), "")
        if subcommand in {"status", "diff", "log", "show", "branch", "rev-parse", "ls-files"}:
            return CommandRisk.READ_ONLY
        if subcommand in {"reset", "clean", "checkout", "restore"}:
            return CommandRisk.DESTRUCTIVE
        return CommandRisk.GIT_WRITE
    if executable in _READ_COMMANDS:
        return CommandRisk.READ_ONLY
    if executable in _WRITE_COMMANDS:
        return CommandRisk.WRITE
    return CommandRisk.WRITE


class PermissionEngine:
    def __init__(self, profile: PermissionProfile | str = PermissionProfile.STANDARD) -> None:
        self.profile = PermissionProfile(profile)

    def decide_tool(self, tool_name: str) -> PermissionDecision:
        read_tools = {
            "list_files",
            "read_file",
            "search_text",
            "file_info",
            "git_status",
            "git_diff",
        }
        write_tools = {"apply_patch", "replace_text", "write_file", "update_plan", "finish"}
        if tool_name == "restore_checkpoint":
            return PermissionDecision(
                PermissionAction.ASK, "restoring a checkpoint overwrites session changes"
            )
        if tool_name == "create_checkpoint":
            action = (
                PermissionAction.ASK
                if self.profile is PermissionProfile.SAFE
                else PermissionAction.ALLOW
            )
            return PermissionDecision(action, "checkpoint snapshot writes internal state")
        if tool_name in read_tools:
            return PermissionDecision(PermissionAction.ALLOW, "read-only workspace tool")
        if tool_name in write_tools:
            if self.profile is PermissionProfile.SAFE:
                return PermissionDecision(
                    PermissionAction.ASK, "safe profile requires approval for writes"
                )
            return PermissionDecision(PermissionAction.ALLOW, "workspace write allowed by profile")
        return PermissionDecision(PermissionAction.ALLOW, "tool has no elevated side effects")

    def decide_command(self, command: str | Sequence[str]) -> PermissionDecision:
        risk = classify_command(command)
        if risk is CommandRisk.PROHIBITED:
            return PermissionDecision(PermissionAction.DENY, "command is prohibited", risk)
        if self.profile is PermissionProfile.SAFE:
            return PermissionDecision(
                PermissionAction.ASK, "safe profile requires approval for commands", risk
            )
        if risk is CommandRisk.READ_ONLY:
            return PermissionDecision(
                PermissionAction.ASK,
                "generic commands are not confined to workspace paths",
                risk,
            )
        if risk is CommandRisk.VERIFY:
            return PermissionDecision(
                PermissionAction.ALLOW,
                "recognized verification command",
                risk,
            )
        if self.profile is PermissionProfile.YOLO:
            if risk is CommandRisk.DESTRUCTIVE:
                return PermissionDecision(
                    PermissionAction.ASK,
                    "destructive commands still require approval in yolo mode",
                    risk,
                )
            return PermissionDecision(
                PermissionAction.ALLOW, "command allowed by yolo profile", risk
            )
        return PermissionDecision(
            PermissionAction.ASK, f"{risk.value} command requires approval", risk
        )

    def decide_shell(self, command: str) -> PermissionDecision:
        risk = classify_command(command)
        if risk is CommandRisk.PROHIBITED:
            return PermissionDecision(PermissionAction.DENY, "shell command is prohibited", risk)
        return PermissionDecision(
            PermissionAction.ASK,
            "shell syntax cannot be reliably confined to workspace paths",
            risk,
        )

    # Friendly aliases for callers that use policy-oriented names.
    check_tool = decide_tool
    check_command = decide_command
