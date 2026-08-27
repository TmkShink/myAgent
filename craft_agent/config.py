from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PermissionMode = Literal["safe", "standard", "yolo"]
Provider = Literal["openai", "trae"]


@dataclass(frozen=True, slots=True)
class AgentConfig:
    model: str
    api_key: str = ""
    provider: Provider = "openai"
    base_url: str | None = None
    reasoning_effort: str | None = None
    max_output_tokens: int = 32_768
    trae_auth_path: str | None = None
    trae_models_cache: str | None = None
    permission_mode: PermissionMode = "standard"
    max_turns: int = 40
    max_cost_usd: float | None = None
    max_seconds: float | None = None
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0
    command_timeout_seconds: int = 120
    max_tool_output_chars: int = 24_000
    context_char_budget: int = 240_000
    compact_at_ratio: float = 0.78
    max_api_retries: int = 3
    stream: bool = True
    trace: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        provider: Provider | None = None,
        permission_mode: PermissionMode = "standard",
        max_turns: int = 40,
        max_cost_usd: float | None = None,
        max_seconds: float | None = None,
        trace: bool = False,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        trae_auth_path: str | None = None,
        trae_models_cache: str | None = None,
        trae_base_url: str | None = None,
    ) -> AgentConfig:
        selected_provider = provider or os.getenv("CRAFT_PROVIDER", "openai").lower()
        if selected_provider not in {"openai", "trae"}:
            raise ValueError("CRAFT_PROVIDER must be 'openai' or 'trae'")
        api_key = os.getenv("CRAFT_API_KEY") or os.getenv("OPENAI_API_KEY")
        if selected_provider == "openai" and not api_key:
            raise ValueError("Set CRAFT_API_KEY or OPENAI_API_KEY in the environment")
        default_model = "DeepSeek-V4-Flash" if selected_provider == "trae" else "gpt-4.1-mini"
        selected_model = model or os.getenv("CRAFT_MODEL") or default_model
        base_url = (
            trae_base_url or os.getenv("TRAE_BASE_URL")
            if selected_provider == "trae"
            else os.getenv("CRAFT_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        )
        input_price = float(os.getenv("CRAFT_INPUT_COST_PER_MILLION", "0"))
        output_price = float(os.getenv("CRAFT_OUTPUT_COST_PER_MILLION", "0"))
        if max_cost_usd is not None and input_price == output_price == 0:
            raise ValueError(
                "--max-cost requires CRAFT_INPUT_COST_PER_MILLION and/or "
                "CRAFT_OUTPUT_COST_PER_MILLION"
            )
        return cls(
            model=selected_model,
            api_key=api_key or "",
            provider=selected_provider,  # type: ignore[arg-type]
            base_url=base_url,
            reasoning_effort=reasoning_effort or os.getenv("CRAFT_REASONING_EFFORT"),
            max_output_tokens=max_output_tokens
            or int(os.getenv("CRAFT_MAX_OUTPUT_TOKENS", "32768")),
            trae_auth_path=trae_auth_path or os.getenv("TRAE_AUTH_PATH"),
            trae_models_cache=trae_models_cache or os.getenv("TRAE_MODELS_CACHE"),
            permission_mode=permission_mode,
            max_turns=max_turns,
            max_cost_usd=max_cost_usd,
            max_seconds=max_seconds,
            input_cost_per_million=input_price,
            output_cost_per_million=output_price,
            trace=trace,
        )


def ensure_workspace(path: str | Path) -> Path:
    workspace = Path(path).expanduser().resolve()
    if not workspace.is_dir():
        raise ValueError(f"Workspace does not exist or is not a directory: {workspace}")
    return workspace
