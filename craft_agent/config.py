from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PermissionMode = Literal["safe", "standard", "yolo"]


@dataclass(frozen=True, slots=True)
class AgentConfig:
    model: str
    api_key: str
    base_url: str | None = None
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
        permission_mode: PermissionMode = "standard",
        max_turns: int = 40,
        max_cost_usd: float | None = None,
        max_seconds: float | None = None,
        trace: bool = False,
    ) -> AgentConfig:
        api_key = os.getenv("CRAFT_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set CRAFT_API_KEY or OPENAI_API_KEY in the environment")
        selected_model = model or os.getenv("CRAFT_MODEL") or "gpt-4.1-mini"
        base_url = os.getenv("CRAFT_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        input_price = float(os.getenv("CRAFT_INPUT_COST_PER_MILLION", "0"))
        output_price = float(os.getenv("CRAFT_OUTPUT_COST_PER_MILLION", "0"))
        if max_cost_usd is not None and input_price == output_price == 0:
            raise ValueError(
                "--max-cost requires CRAFT_INPUT_COST_PER_MILLION and/or "
                "CRAFT_OUTPUT_COST_PER_MILLION"
            )
        return cls(
            model=selected_model,
            api_key=api_key,
            base_url=base_url,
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
