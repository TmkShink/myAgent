from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class TraeCatalogError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class TraeModel:
    slug: str
    config_name: str
    backend_model: str
    context_window: int | None = None
    reasoning_levels: tuple[str, ...] = ()
    variant: str = "standard"


def model_cache_candidates(explicit: str | Path | None = None) -> list[Path]:
    if explicit:
        return [Path(explicit).expanduser()]
    paths: list[Path] = []
    if value := os.getenv("TRAECLI_HOME"):
        paths.append(Path(value).expanduser() / "models_cache.json")
    if value := os.getenv("TRAE_HOME"):
        home = Path(value).expanduser()
        paths.extend(
            (
                home / "cli" / "models_cache.json",
                home / "model-provider" / "trae" / "models_cache.json",
            )
        )
    paths.extend(
        (
            Path.home() / ".trae" / "cli" / "models_cache.json",
            Path.home() / ".trae" / "model-provider" / "trae" / "models_cache.json",
        )
    )
    return paths


def _model_records(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("models", "data", "model_list"):
            value = raw.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise TraeCatalogError("TRAE model cache has an unsupported shape")


def load_models(path: str | Path | None = None) -> list[TraeModel]:
    cache_path = next((item for item in model_cache_candidates(path) if item.is_file()), None)
    if cache_path is None:
        raise TraeCatalogError("TRAE model cache not found; run `traecli` once to refresh it")
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TraeCatalogError(f"Unable to read TRAE model cache at {cache_path}") from exc

    result: list[TraeModel] = []
    for item in _model_records(raw):
        if item.get("supported_in_api") is False:
            continue
        visibility = item.get("visibility")
        if visibility not in {None, "list"}:
            continue
        slug = item.get("slug") or item.get("name")
        config_name = item.get("config_name")
        if not slug or not config_name:
            continue
        metadata = item.get("business_metadata") or {}
        variants = metadata.get("variants") or {}
        standard_key = variants.get("standard_key") or f"{config_name}__dev"
        standard_levels = (
            variants.get("standard_supported_reasoning_levels")
            or variants.get("reasoning_levels")
            or item.get("supported_reasoning_levels")
            or item.get("reasoning_levels")
            or ()
        )
        context = variants.get("standard_context_window") or item.get("context_window")
        result.append(
            TraeModel(
                str(slug),
                str(config_name),
                str(standard_key),
                _int_or_none(context),
                _reasoning_levels(standard_levels),
            )
        )
        if max_key := variants.get("max_key"):
            result.append(
                TraeModel(
                    f"{slug}-max",
                    str(config_name),
                    str(max_key),
                    _int_or_none(variants.get("max_context_window") or context),
                    _reasoning_levels(
                        variants.get("max_supported_reasoning_levels")
                        or variants.get("max_reasoning_levels")
                        or standard_levels
                    ),
                    "max",
                )
            )
    if not result:
        raise TraeCatalogError("TRAE model cache contains no API-supported models")
    return result


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _reasoning_levels(values: Any) -> tuple[str, ...]:
    result: list[str] = []
    for value in values if isinstance(values, list | tuple) else ():
        effort = value.get("effort") if isinstance(value, dict) else value
        if effort:
            result.append(str(effort))
    return tuple(result)


def resolve_model(selector: str, path: str | Path | None = None) -> TraeModel:
    models = load_models(path)
    lowered = selector.casefold()
    for model in models:
        if lowered in {
            model.slug.casefold(),
            model.config_name.casefold(),
            model.backend_model.casefold(),
        }:
            return model
    available = ", ".join(model.slug for model in models[:12])
    suffix = " …" if len(models) > 12 else ""
    raise TraeCatalogError(f"Unknown TRAE model {selector!r}. Available: {available}{suffix}")
