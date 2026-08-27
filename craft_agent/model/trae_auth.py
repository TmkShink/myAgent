from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TraeAuthError(RuntimeError):
    """TRAE CLI credentials are unavailable or invalid."""


@dataclass(frozen=True, slots=True)
class TraeCredential:
    token: str
    kind: str
    expires_at: datetime | None = None

    def headers(self) -> dict[str, str]:
        if self.kind in {"", "cloud_ide_jwt", "trae_oauth"}:
            return {"x-ide-token": self.token}
        schemes = {
            "byte_cloud_jwt": "Byte-Cloud-JWT",
            "cloud_cli_jwt": "Cloud-CLI-JWT",
            "codebase_user_jwt": "Codebase-User-JWT",
            "proxy_bearer": "Bearer",
        }
        scheme = schemes.get(self.kind)
        if scheme is None:
            raise TraeAuthError(f"Unsupported TRAE credential kind: {self.kind}")
        return {"Authorization": f"{scheme} {self.token}"}


def default_auth_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if value := os.getenv("TRAE_AUTH_PATH"):
        return Path(value).expanduser()
    if value := os.getenv("TRAECLI_HOME"):
        return Path(value).expanduser() / "auth.json"
    if value := os.getenv("TRAE_HOME"):
        return Path(value).expanduser() / "cli" / "auth.json"
    return Path.home() / ".trae" / "cli" / "auth.json"


def _parse_expiry(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise TraeAuthError("TRAE credential has an invalid expiration timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def load_credential(path: str | Path | None = None) -> TraeCredential:
    auth_path = default_auth_path(path)
    try:
        raw = json.loads(auth_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TraeAuthError(
            f"TRAE credentials not found at {auth_path}; run `traecli login` first"
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise TraeAuthError(f"Unable to read TRAE credentials at {auth_path}") from exc

    data = raw.get("trae", raw)
    if not isinstance(data, dict):
        raise TraeAuthError("TRAE credential file has an invalid shape")
    auth_mode = data.get("auth_mode")
    if auth_mode not in {None, "trae"}:
        raise TraeAuthError(f"Unsupported TRAE auth mode: {auth_mode}")
    token = data.get("access_token")
    if not isinstance(token, str) or not token.strip():
        raise TraeAuthError("TRAE credential file does not contain an access token")
    expires_at = _parse_expiry(data.get("expires_at"))
    if expires_at is not None and expires_at <= datetime.now(UTC):
        raise TraeAuthError("TRAE credentials have expired; run `traecli login` again")
    return TraeCredential(
        token=token.strip(),
        kind=str(data.get("credential_kind") or "cloud_ide_jwt"),
        expires_at=expires_at,
    )
