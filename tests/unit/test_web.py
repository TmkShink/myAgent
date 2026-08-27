from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from craft_agent.model import ModelResponse, ScriptedModel, ToolCall
from craft_agent.web import native_picker
from craft_agent.web.runner import ApprovalBroker, EventHub, WebRunManager
from craft_agent.web.server import WebServer


def _finishing_model() -> ScriptedModel:
    return ScriptedModel(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        id="finish-1",
                        name="finish",
                        arguments={"summary": "Inspection complete", "success": True},
                        raw_arguments='{"summary":"Inspection complete","success":true}',
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )


def test_event_hub_replays_history_and_fans_out() -> None:
    hub = EventHub()
    first = hub.publish("one", value=1)
    subscriber = hub.subscribe(after_id=0)

    assert subscriber.get_nowait() == first
    second = hub.publish("two", value=2)
    assert subscriber.get_nowait() == second
    hub.unsubscribe(subscriber)


def test_web_defaults_to_trae(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CRAFT_PROVIDER", raising=False)
    monkeypatch.delenv("CRAFT_MODEL", raising=False)

    manager = WebRunManager(tmp_path)

    assert manager.default_provider == "trae"
    assert manager.default_model == "DeepSeek-V4-Flash"


def test_web_uses_a_real_select_for_trae_models() -> None:
    static_dir = Path(__file__).parents[2] / "craft_agent" / "web" / "static"
    page = (static_dir / "index.html").read_text(encoding="utf-8")
    script = (static_dir / "app.js").read_text(encoding="utf-8")

    assert '<select id="trae-model"' in page
    assert '<input id="custom-model"' in page
    assert "<datalist" not in page
    assert "for (const item of state.traeModels)" in script
    assert 'id="choose-workspace"' in page
    assert 'id="workspace-modal"' not in page
    assert 'api("/api/workspace/picker"' in script


def test_web_manager_switches_workspace_and_session_store(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    manager = WebRunManager(first)

    selected = manager.switch_workspace(second)

    assert selected == second.resolve()
    assert manager.workspace == second.resolve()
    assert manager.sessions.storage_dir == (second / ".craft" / "sessions").resolve()


def test_macos_native_picker_returns_selected_directory(
    tmp_path: Path, monkeypatch
) -> None:
    selected = tmp_path / "selected"
    selected.mkdir()
    monkeypatch.setattr(native_picker.sys, "platform", "darwin")
    monkeypatch.setattr(native_picker.shutil, "which", lambda name: "/usr/bin/osascript")
    monkeypatch.setattr(
        native_picker.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=f"{selected}\n", stderr=""
        ),
    )

    assert native_picker.choose_directory(tmp_path) == selected.resolve()


def test_native_picker_cancel_keeps_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(native_picker.sys, "platform", "darwin")
    monkeypatch.setattr(native_picker.shutil, "which", lambda name: "/usr/bin/osascript")
    monkeypatch.setattr(
        native_picker.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=f"{native_picker._CANCELLED}\n",
            stderr="",
        ),
    )

    assert native_picker.choose_directory(tmp_path) is None


def test_approval_broker_blocks_until_browser_resolves() -> None:
    hub = EventHub()
    broker = ApprovalBroker(hub, timeout_seconds=2)
    result: list[bool] = []
    thread = threading.Thread(
        target=lambda: result.append(broker.request("run_command", "network"))
    )
    thread.start()

    approval = hub.subscribe().get(timeout=1)
    assert approval.type == "approval_requested"
    assert broker.resolve(approval.data["approval_id"], True)
    thread.join(timeout=1)

    assert result == [True]


def test_web_run_manager_executes_real_agent_loop(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CRAFT_API_KEY", "test-key")
    manager = WebRunManager(
        tmp_path,
        default_provider="openai",
        default_model="fake",
        model_factory=lambda _config, _state: _finishing_model(),
    )
    subscriber = manager.events.subscribe()

    session_id = manager.start("Inspect only", run_mode="plan")
    assert manager._thread is not None
    manager._thread.join(timeout=3)

    events = []
    while not subscriber.empty():
        events.append(subscriber.get_nowait().type)
    state = manager.sessions.resume(session_id)
    assert "run_started" in events
    assert "run_finished" in events
    assert state.summary == "Inspection complete"
    assert not manager.active


def test_local_http_server_serves_ui_and_protects_post_routes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CRAFT_API_KEY", "test-key")
    manager = WebRunManager(tmp_path, default_provider="openai", default_model="fake")
    try:
        server = WebServer(tmp_path, port=0, manager=manager)
    except PermissionError:
        pytest.skip("sandbox does not allow binding a localhost socket")
    server.start()
    try:
        page = httpx.get(server.url, timeout=3)
        bootstrap = httpx.get(f"{server.url}/api/bootstrap", timeout=3)
        rejected = httpx.post(
            f"{server.url}/api/cancel",
            headers={"content-type": "application/json"},
            content=json.dumps({}),
            timeout=3,
        )
    finally:
        server.shutdown()

    assert page.status_code == 200
    assert "CraftAgent" in page.text
    assert bootstrap.json()["workspace"] == str(tmp_path)
    assert rejected.status_code == 403
