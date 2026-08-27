from __future__ import annotations

from craft_agent.config import AgentConfig
from craft_agent.core.state import AgentState
from craft_agent.model import ModelClient, OpenAIModelClient, TraeModelClient
from craft_agent.tools import ToolRegistry, create_default_registry


def create_model_client(config: AgentConfig, state: AgentState) -> ModelClient:
    """Create the selected provider adapter without coupling it to a UI."""
    if config.provider == "trae":
        return TraeModelClient(
            config.model,
            conversation_id=state.session_id,
            auth_path=config.trae_auth_path,
            models_cache_path=config.trae_models_cache,
            base_url=config.base_url or "https://copilot-cn.bytedance.net",
            reasoning_effort=config.reasoning_effort,
            max_tokens=config.max_output_tokens,
            max_retries=config.max_api_retries,
        )
    return OpenAIModelClient(
        config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        max_retries=config.max_api_retries,
    )


def create_registry(run_mode: str) -> ToolRegistry:
    registry = create_default_registry()
    if run_mode != "plan":
        return registry
    allowed = {
        "list_files",
        "read_file",
        "search_text",
        "file_info",
        "git_status",
        "git_diff",
        "update_plan",
        "finish",
    }
    return ToolRegistry(tool for tool in registry if tool.name in allowed)
