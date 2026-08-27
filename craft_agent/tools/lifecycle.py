from __future__ import annotations

import json
import shutil
from typing import Any
from uuid import uuid4

from craft_agent.core.state import AgentPhase, PlanItem, PlanStatus

from .base import ToolContext, ToolResult


def create_checkpoint(context: ToolContext, label: str = "checkpoint") -> ToolResult:
    """Snapshot ordinary workspace files for later restoration of agent changes."""

    assert context.guard is not None
    if context.state is None:
        return ToolResult.fail("create_checkpoint requires an AgentState in ToolContext")
    checkpoint_id = f"{context.state.session_id}-{uuid4().hex[:8]}"
    destination = context.guard.root / ".craft" / "checkpoints" / checkpoint_id / "files"
    destination.mkdir(parents=True, exist_ok=False)
    copied = 0
    snapshotted: list[str] = []
    skipped: list[str] = []
    total_bytes = 0
    for source in context.guard.root.rglob("*"):
        relative = source.relative_to(context.guard.root)
        if (
            relative.parts[0] in {".git", ".craft"}
            or source.is_symlink()
            or not source.is_file()
            or context.guard.is_sensitive(source)
        ):
            continue
        size = source.stat().st_size
        if size > 2_000_000 or total_bytes + size > 20_000_000:
            skipped.append(relative.as_posix())
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
        snapshotted.append(relative.as_posix())
        total_bytes += size
    manifest = {
        "id": checkpoint_id,
        "label": label,
        "snapshotted": snapshotted,
        "skipped": skipped,
    }
    manifest_path = destination.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    context.state.checkpoint_id = checkpoint_id
    return ToolResult.ok(
        {"id": checkpoint_id, "label": label, "files": copied, "bytes": total_bytes},
        skipped=len(skipped),
    )


def restore_checkpoint(context: ToolContext, checkpoint_id: str | None = None) -> ToolResult:
    """Restore only files recorded as modified by this agent session."""

    assert context.guard is not None
    if context.state is None:
        return ToolResult.fail("restore_checkpoint requires an AgentState in ToolContext")
    selected = checkpoint_id or context.state.checkpoint_id
    if not selected or "/" in selected or ".." in selected:
        return ToolResult.fail("invalid or missing checkpoint id")
    source_root = context.guard.root / ".craft" / "checkpoints" / selected / "files"
    manifest_path = source_root.parent / "manifest.json"
    if not source_root.is_dir() or not manifest_path.is_file():
        return ToolResult.fail(f"checkpoint not found: {selected}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshotted = set(manifest["snapshotted"])
        skipped = set(manifest["skipped"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return ToolResult.fail(f"invalid checkpoint manifest: {exc}")
    uncovered = sorted(context.state.modified_files & skipped)
    if uncovered:
        return ToolResult.fail(
            "checkpoint cannot restore files skipped due to size limits",
            output={"uncovered": uncovered},
        )
    missing_snapshots = sorted(
        path
        for path in context.state.modified_files
        if path in snapshotted and not (source_root / path).is_file()
    )
    if missing_snapshots:
        return ToolResult.fail(
            "checkpoint snapshot is incomplete",
            output={"missing": missing_snapshots},
        )
    restored: list[str] = []
    for relative_text in sorted(context.state.modified_files):
        target = context.guard.validate_write(relative_text)
        snapshot = source_root / relative_text
        if relative_text in snapshotted:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snapshot, target)
        elif target.is_file():
            target.unlink()
        restored.append(relative_text)
    context.state.modified_files.clear()
    context.state.reviewed_files.clear()
    return ToolResult.ok({"id": selected, "restored": restored})


def update_plan(context: ToolContext, items: list[dict[str, Any]]) -> ToolResult:
    if context.state is None:
        return ToolResult.fail("update_plan requires an AgentState in ToolContext")
    try:
        plan_items = [PlanItem.from_dict(item) for item in items]
    except (KeyError, TypeError, ValueError) as exc:
        return ToolResult.fail(f"invalid plan: {exc}")
    in_progress = sum(item.status is PlanStatus.IN_PROGRESS for item in plan_items)
    if in_progress > 1:
        return ToolResult.fail("at most one plan item may be in progress")
    context.state.plan_items = plan_items
    if context.state.phase is AgentPhase.INSPECT:
        context.state.phase = AgentPhase.PLAN
    return ToolResult.ok([{"step": item.step, "status": item.status.value} for item in plan_items])


def finish(
    context: ToolContext,
    summary: str,
    *,
    success: bool = True,
    reason: str | None = None,
) -> ToolResult:
    if context.state is None:
        return ToolResult.fail("finish requires an AgentState in ToolContext")
    if success and context.state.plan_items and not context.state.all_plan_items_completed:
        return ToolResult.fail("cannot finish successfully while plan items remain incomplete")
    context.state.summary = summary
    context.state.phase = AgentPhase.DONE if success else AgentPhase.FAILED
    context.state.terminal_reason = reason or summary
    return ToolResult.ok(
        {"phase": context.state.phase.value, "summary": summary, "reason": reason or summary}
    )
