from __future__ import annotations

import json
import mimetypes
import os
import queue
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from craft_agent.config import ensure_workspace
from craft_agent.model import load_trae_models
from craft_agent.safety import WorkspaceGuard

from .runner import WebRunManager

STATIC_DIR = Path(__file__).with_name("static")


class CraftHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], manager: WebRunManager) -> None:
        super().__init__(address, CraftRequestHandler)
        self.manager = manager

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exception(), (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class CraftRequestHandler(BaseHTTPRequestHandler):
    server: CraftHTTPServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/bootstrap":
                self._bootstrap()
            elif parsed.path == "/api/status":
                self._json(HTTPStatus.OK, self.server.manager.status())
            elif parsed.path == "/api/sessions":
                self._sessions()
            elif parsed.path.startswith("/api/sessions/"):
                self._session(unquote(parsed.path.removeprefix("/api/sessions/")))
            elif parsed.path == "/api/files":
                self._files(parse_qs(parsed.query).get("path", ["."])[0])
            elif parsed.path == "/api/directories":
                self._directories(parse_qs(parsed.query).get("path", [""])[0])
            elif parsed.path == "/api/events":
                self._event_stream()
            elif parsed.path == "/healthz":
                self._json(HTTPStatus.OK, {"ok": True})
            else:
                self._static(parsed.path)
        except (OSError, RuntimeError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if self.headers.get("X-Craft-Client") != "web":
            self._json(HTTPStatus.FORBIDDEN, {"error": "missing local client header"})
            return
        try:
            payload = self._read_json()
            if parsed.path == "/api/runs":
                self._start_run(payload)
            elif parsed.path == "/api/workspace":
                self._switch_workspace(payload)
            elif parsed.path == "/api/cancel":
                cancelled = self.server.manager.cancel()
                self._json(HTTPStatus.OK, {"cancelled": cancelled})
            elif parsed.path.startswith("/api/approvals/"):
                approval_id = unquote(parsed.path.removeprefix("/api/approvals/"))
                found = self.server.manager.approvals.resolve(
                    approval_id, bool(payload.get("approved"))
                )
                self._json(
                    HTTPStatus.OK if found else HTTPStatus.NOT_FOUND,
                    {"resolved": found},
                )
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

    def _bootstrap(self) -> None:
        try:
            trae_models = [
                {
                    "model": item.slug,
                    "context_window": item.context_window,
                    "reasoning_levels": list(item.reasoning_levels),
                }
                for item in load_trae_models()
            ]
            trae_error = None
        except RuntimeError as exc:
            trae_models = []
            trae_error = str(exc)
        self._json(
            HTTPStatus.OK,
            {
                "workspace": str(self.server.manager.workspace),
                "defaults": {
                    "provider": self.server.manager.default_provider or "trae",
                    "model": self.server.manager.default_model,
                },
                "trae_models": trae_models,
                "trae_error": trae_error,
                "status": self.server.manager.status(),
            },
        )

    def _sessions(self) -> None:
        sessions = [
            {
                "session_id": item.session_id,
                "phase": item.phase,
                "updated_at": item.updated_at,
                "event_count": item.event_count,
                "summary": item.summary,
            }
            for item in self.server.manager.sessions.list_sessions()
        ]
        self._json(HTTPStatus.OK, {"sessions": sessions})

    def _session(self, session_id: str) -> None:
        session = self.server.manager.sessions.load_session(session_id)
        events = [event.to_dict() for event in session.events if event.type != "state_snapshot"][
            -400:
        ]
        timeline: list[dict[str, Any]] = []
        for event in session.events[-500:]:
            if event.type == "user_message":
                timeline.append(
                    {"type": "message", "role": "user", "content": event.data.get("content", "")}
                )
            elif event.type == "model_response" and event.data.get("content"):
                timeline.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": event.data["content"],
                    }
                )
            elif event.type == "tool_requested":
                timeline.append(
                    {
                        "type": "tool_started",
                        "name": event.data.get("name", "tool"),
                        "arguments": event.data.get("arguments", {}),
                    }
                )
            elif event.type == "tool_result":
                result = event.data.get("result") or {}
                summary = result.get("error") or result.get("output") or ""
                rendered = (
                    summary
                    if isinstance(summary, str)
                    else json.dumps(summary, ensure_ascii=False, default=str)
                )
                timeline.append(
                    {
                        "type": "tool_finished",
                        "name": event.data.get("name", "tool"),
                        "success": bool(result.get("success")),
                        "summary": rendered[:2_000] + ("…" if len(rendered) > 2_000 else ""),
                    }
                )
        self._json(
            HTTPStatus.OK,
            {
                "session": {
                    "session_id": session.state.session_id,
                    "phase": session.state.phase.value,
                    "provider": session.state.provider,
                    "model": session.state.model_name,
                    "permission_mode": session.state.permission_mode,
                    "run_mode": session.state.run_mode,
                    "current_task": session.state.current_task,
                    "summary": session.state.summary,
                    "turn": session.state.turn_count,
                    "input_tokens": session.state.input_tokens,
                    "output_tokens": session.state.output_tokens,
                    "plan": [
                        {
                            "step": item.step,
                            "status": item.status.value,
                            "evidence": item.evidence,
                        }
                        for item in session.state.plan_items
                    ],
                    "timeline": timeline,
                    "events": events,
                }
            },
        )

    def _files(self, relative: str) -> None:
        guard = WorkspaceGuard(self.server.manager.workspace)
        target = guard.validate_read(relative)
        if not target.is_dir():
            raise ValueError("path is not a directory")
        items = []
        for child in sorted(
            target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())
        ):
            if child.name in {".git", ".craft", ".env", ".venv", "__pycache__"}:
                continue
            try:
                resolved = guard.validate_read(child.relative_to(self.server.manager.workspace))
            except (OSError, ValueError):
                continue
            items.append(
                {
                    "name": child.name,
                    "path": str(resolved.relative_to(self.server.manager.workspace)),
                    "directory": child.is_dir(),
                    "size": None if child.is_dir() else child.stat().st_size,
                }
            )
        self._json(HTTPStatus.OK, {"path": relative, "items": items[:500]})

    def _directories(self, requested: str) -> None:
        target = Path(requested).expanduser().resolve() if requested else Path.home().resolve()
        if not target.is_dir():
            raise ValueError(f"directory does not exist: {target}")
        if not os.access(target, os.R_OK | os.X_OK):
            raise ValueError(f"directory is not readable: {target}")
        directories = []
        for child in sorted(target.iterdir(), key=lambda item: item.name.casefold()):
            try:
                if not child.is_dir() or not os.access(child, os.R_OK | os.X_OK):
                    continue
                directories.append({"name": child.name, "path": str(child.resolve())})
            except OSError:
                continue
        self._json(
            HTTPStatus.OK,
            {
                "path": str(target),
                "parent": str(target.parent) if target.parent != target else None,
                "directories": directories[:500],
            },
        )

    def _switch_workspace(self, payload: dict[str, Any]) -> None:
        path = str(payload.get("path") or "").strip()
        if not path:
            raise ValueError("workspace path must not be empty")
        workspace = self.server.manager.switch_workspace(path)
        self._json(HTTPStatus.OK, {"workspace": str(workspace)})

    def _start_run(self, payload: dict[str, Any]) -> None:
        task = str(payload.get("task") or "")
        provider = payload.get("provider")
        if provider not in {None, "openai", "trae"}:
            raise ValueError("provider must be openai or trae")
        permission = payload.get("permission_mode", "standard")
        if permission not in {"safe", "standard", "yolo"}:
            raise ValueError("invalid permission mode")
        run_mode = payload.get("run_mode", "execute")
        if run_mode not in {"execute", "plan"}:
            raise ValueError("run mode must be execute or plan")
        session_id = self.server.manager.start(
            task,
            provider=provider,
            model=str(payload.get("model") or "") or None,
            permission_mode=permission,
            run_mode=run_mode,
            max_turns=max(1, min(int(payload.get("max_turns", 40)), 200)),
            trace=bool(payload.get("trace", True)),
            reasoning_effort=str(payload.get("reasoning_effort") or "") or None,
            session_id=str(payload.get("session_id") or "") or None,
        )
        self._json(HTTPStatus.ACCEPTED, {"session_id": session_id})

    def _event_stream(self) -> None:
        try:
            after_id = int(self.headers.get("Last-Event-ID", "0") or 0)
        except ValueError:
            after_id = 0
        subscriber = self.server.manager.events.subscribe(after_id)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    event = subscriber.get(timeout=15)
                    payload = json.dumps(event.to_dict(), ensure_ascii=False, default=str)
                    frame = f"id: {event.id}\ndata: {payload}\n\n".encode()
                except queue.Empty:
                    frame = b": heartbeat\n\n"
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.server.manager.events.unsubscribe(subscriber)

    def _static(self, request_path: str) -> None:
        relative = "index.html" if request_path in {"", "/"} else request_path.lstrip("/")
        target = (STATIC_DIR / relative).resolve()
        if target.parent != STATIC_DIR.resolve() or not target.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        content = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self._security_headers()
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json(self) -> dict[str, Any]:
        if "application/json" not in self.headers.get("Content-Type", ""):
            raise ValueError("Content-Type must be application/json")
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 1_000_000:
            raise ValueError("request body is too large")
        raw = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(raw, dict):
            raise ValueError("request body must be a JSON object")
        return raw

    def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        content = json.dumps(payload, ensure_ascii=False, default=str).encode()
        self.send_response(status)
        self._security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'",
        )

    def log_message(self, format: str, *args: Any) -> None:
        return


class WebServer:
    def __init__(
        self,
        workspace: str | Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        default_provider: str | None = None,
        default_model: str | None = None,
        manager: WebRunManager | None = None,
    ) -> None:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Web client only binds to localhost")
        selected_workspace = ensure_workspace(workspace)
        self.manager = manager or WebRunManager(
            selected_workspace,
            default_provider=default_provider,  # type: ignore[arg-type]
            default_model=default_model,
        )
        self.httpd = CraftHTTPServer((host, port), self.manager)
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        return f"http://{display_host}:{port}"

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.manager.cancel()
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.thread:
            self.thread.join(timeout=5)


def serve(
    workspace: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    provider: str | None = None,
    model: str | None = None,
    open_browser: bool = True,
) -> None:
    server = WebServer(
        workspace,
        host=host,
        port=port,
        default_provider=provider,
        default_model=model,
    )
    print(f"CraftAgent Web: {server.url}")
    print(f"Workspace: {server.manager.workspace}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(server.url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping CraftAgent Web…")
    finally:
        server.shutdown()
