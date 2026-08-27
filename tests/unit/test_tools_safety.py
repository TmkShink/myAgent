from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from craft_agent.core.state import AgentState
from craft_agent.safety import (
    CommandRisk,
    PermissionAction,
    PermissionEngine,
    WorkspaceGuard,
    WorkspaceViolation,
    classify_command,
)
from craft_agent.tools import ToolContext, ToolDispatcher, create_default_registry


def test_workspace_guard_rejects_traversal_symlinks_and_secrets(tmp_path: Path) -> None:
    guard = WorkspaceGuard(tmp_path)
    (tmp_path / "plain.txt").write_text("ok", encoding="utf-8")
    assert guard.validate_read("plain.txt") == tmp_path / "plain.txt"

    with pytest.raises(WorkspaceViolation, match="traversal"):
        guard.validate_read("folder/../plain.txt")
    with pytest.raises(WorkspaceViolation, match="sensitive"):
        guard.validate_write(".env")

    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(WorkspaceViolation, match="symlink"):
        guard.validate_read("link.txt")


def test_permission_profiles_and_command_classification() -> None:
    assert classify_command(["git", "status"]) is CommandRisk.READ_ONLY
    assert classify_command(["pytest", "-q"]) is CommandRisk.VERIFY
    assert classify_command(["git", "commit", "-m", "x"]) is CommandRisk.GIT_WRITE
    assert classify_command(["pip", "install", "demo"]) is CommandRisk.INSTALL
    assert classify_command(["curl", "https://example.test"]) is CommandRisk.NETWORK
    assert classify_command(["rm", "-rf", "build"]) is CommandRisk.DESTRUCTIVE

    assert PermissionEngine("safe").decide_command(["ls"]).action is PermissionAction.ASK
    assert PermissionEngine("standard").decide_command(["ls"]).requires_approval
    assert PermissionEngine("standard").decide_command(["pytest", "-q"]).allowed
    assert PermissionEngine("standard").decide_command(["curl", "example.test"]).requires_approval
    assert PermissionEngine("yolo").decide_command(["rm", "file"]).requires_approval
    assert not PermissionEngine("yolo").decide_command(["sudo", "rm", "file"]).allowed
    assert not PermissionEngine("yolo").decide_command(["rm", "-rf", "/"]).allowed
    assert (
        PermissionEngine("standard")
        .decide_command(["python", "-c", "print('x')"])
        .requires_approval
    )


def test_dispatcher_files_commands_plan_and_output_limit(tmp_path: Path) -> None:
    state = AgentState(workspace=str(tmp_path))
    context = ToolContext(
        state=state,
        max_output_chars=30,
        approval_handler=lambda _name, _reason: True,
    )
    dispatcher = ToolDispatcher(create_default_registry(), context)

    assert dispatcher.dispatch(
        "write_file", {"path": "notes.txt", "content": "alpha\nbeta\n"}
    ).success
    assert dispatcher.dispatch(
        "replace_text", {"path": "notes.txt", "old": "beta", "new": "gamma"}
    ).success
    assert dispatcher.dispatch("search_text", {"query": "gamma"}).output[0]["line"] == 2
    assert state.modified_files == {"notes.txt"}

    command = dispatcher.dispatch("run_command", {"command": ["printf", "x" * 100]})
    assert command.success and command.metadata["truncated"]
    assert len(command.output) <= 30

    plan = dispatcher.dispatch(
        "update_plan", {"items": [{"step": "verify", "status": "completed"}]}
    )
    assert plan.success
    assert dispatcher.dispatch("finish", {"summary": "done"}).success


def test_update_plan_schema_and_validation_require_canonical_fields(tmp_path: Path) -> None:
    registry = create_default_registry()
    schema = registry.require("update_plan").parameters["properties"]["items"]
    item_schema = schema["items"]

    assert schema["minItems"] == 1
    assert item_schema["required"] == ["step", "status"]
    assert item_schema["properties"]["status"]["enum"] == [
        "pending",
        "in_progress",
        "completed",
    ]

    dispatcher = ToolDispatcher(registry, ToolContext(workspace=tmp_path))
    description_alias = dispatcher.dispatch(
        "update_plan",
        {"items": [{"description": "build game", "status": "in_progress"}]},
    )
    invalid_status = dispatcher.dispatch(
        "update_plan",
        {"items": [{"step": "build game", "status": "working"}]},
    )
    empty_plan = dispatcher.dispatch("update_plan", {"items": []})

    assert not description_alias.success and "required fields: step" in description_alias.error
    assert not invalid_status.success and "must be one of" in invalid_status.error
    assert not empty_plan.success and "at least 1 items" in empty_plan.error


def test_apply_patch_supports_unified_and_codex_formats(tmp_path: Path) -> None:
    context = ToolContext(workspace=tmp_path)
    dispatcher = ToolDispatcher(create_default_registry(), context)
    (tmp_path / "sample.txt").write_text("one\ntwo\n", encoding="utf-8")
    unified = """--- sample.txt
+++ sample.txt
@@ -1,2 +1,2 @@
 one
-two
+three
"""
    assert dispatcher.dispatch("apply_patch", {"patch": unified}).success
    codex = """*** Begin Patch
*** Update File: sample.txt
@@
-three
+four
*** End Patch"""
    assert dispatcher.dispatch("apply_patch", {"patch": codex}).success
    assert (tmp_path / "sample.txt").read_text(encoding="utf-8") == "one\nfour\n"


def test_safe_dispatch_requires_explicit_approval(tmp_path: Path) -> None:
    context = ToolContext(workspace=tmp_path, permissions=PermissionEngine("safe"))
    dispatcher = ToolDispatcher(create_default_registry(), context)
    denied = dispatcher.dispatch("write_file", {"path": "x", "content": "x"})
    assert not denied.success
    assert not (tmp_path / "x").exists()

    context.approval_handler = lambda _name, _reason: True
    assert dispatcher.dispatch("write_file", {"path": "x", "content": "x"}).success


def test_standard_commands_cannot_silently_read_outside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-secret.txt"
    outside.write_text("secret", encoding="utf-8")
    dispatcher = ToolDispatcher(create_default_registry(), ToolContext(workspace=tmp_path))

    direct = dispatcher.dispatch("run_command", {"command": ["cat", str(outside)]})
    shell = dispatcher.dispatch("run_shell", {"command": f"cat {outside}"})
    write = dispatcher.dispatch("run_command", {"command": ["cp", "missing", str(outside)]})
    disguised_verification = dispatcher.dispatch(
        "run_command", {"command": ["pytest", str(outside)]}
    )

    assert not direct.success and "approval required" in direct.error
    assert not shell.success and "approval required" in shell.error
    assert not write.success and "approval required" in write.error
    assert not disguised_verification.success
    assert "approval required" in disguised_verification.error


def test_search_skips_sensitive_paths(tmp_path: Path) -> None:
    (tmp_path / "visible.txt").write_text("needle", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=needle", encoding="utf-8")
    result = ToolDispatcher(create_default_registry(), ToolContext(workspace=tmp_path)).dispatch(
        "search_text", {"query": "needle"}
    )

    assert result.success
    assert [match["path"] for match in result.output] == ["visible.txt"]


def test_command_timeout(tmp_path: Path) -> None:
    context = ToolContext(
        workspace=tmp_path,
        timeout=0.05,
        approval_handler=lambda _name, _reason: True,
    )
    dispatcher = ToolDispatcher(create_default_registry(), context)
    result = dispatcher.dispatch(
        "run_command",
        {"command": [os.environ.get("PYTHON", "python3"), "-c", "import time; time.sleep(1)"]},
    )
    assert not result.success
    assert result.metadata["timeout"] is True


def test_command_environment_does_not_inherit_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRAFT_API_KEY", "super-secret-test-value")
    context = ToolContext(
        workspace=tmp_path,
        approval_handler=lambda _name, _reason: True,
    )
    result = ToolDispatcher(create_default_registry(), context).dispatch(
        "run_command",
        {
            "command": [
                sys.executable,
                "-c",
                "import os; print(os.environ.get('CRAFT_API_KEY', 'missing'))",
            ]
        },
    )
    assert result.success
    assert result.output.strip() == "missing"


def test_tool_schema_validation_and_checkpoint_restore(tmp_path: Path) -> None:
    state = AgentState(workspace=str(tmp_path))
    context = ToolContext(
        state=state,
        approval_handler=lambda _name, _reason: True,
    )
    dispatcher = ToolDispatcher(create_default_registry(), context)
    invalid = dispatcher.dispatch("read_file", {"path": "missing", "surprise": True})
    assert not invalid.success
    assert "unknown fields" in invalid.error

    original = tmp_path / "tracked.txt"
    original.write_text("before\n", encoding="utf-8")
    checkpoint = dispatcher.dispatch("create_checkpoint", {"label": "before edit"})
    assert checkpoint.success
    assert dispatcher.dispatch("write_file", {"path": "tracked.txt", "content": "after\n"}).success
    restored = dispatcher.dispatch("restore_checkpoint", {"checkpoint_id": checkpoint.output["id"]})
    assert restored.success
    assert original.read_text(encoding="utf-8") == "before\n"
    assert not state.modified_files


def test_checkpoint_refuses_to_delete_files_skipped_by_size_limit(tmp_path: Path) -> None:
    large = tmp_path / "large.bin"
    large.write_bytes(b"a" * 2_000_001)
    state = AgentState(workspace=str(tmp_path))
    context = ToolContext(
        state=state,
        approval_handler=lambda _name, _reason: True,
    )
    dispatcher = ToolDispatcher(create_default_registry(), context)
    checkpoint = dispatcher.dispatch("create_checkpoint", {})
    large.write_bytes(b"changed")
    state.modified_files.add("large.bin")

    restored = dispatcher.dispatch("restore_checkpoint", {"checkpoint_id": checkpoint.output["id"]})

    assert not restored.success
    assert large.read_bytes() == b"changed"
