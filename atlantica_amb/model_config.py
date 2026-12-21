"""Named model configurations for AMB runs.

Configs are stored as JSON so the harness stays dependency-free. A config ties a
friendly name to a provider, model id, endpoint, pricing, and generation
settings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    name: str
    provider: str
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 60.0
    prompt_usd_per_million: float | None = None
    completion_usd_per_million: float | None = None
    # Extra request fields merged into the chat-completions payload, e.g.
    # {"chat_template_kwargs": {"enable_thinking": false}} for vLLM.
    extra_body: dict[str, Any] | None = None
    merge_system: bool = False


def _optional_float(value: Any, field_name: str, config_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"model {config_name!r}: {field_name} must be a number")
    return float(value)


def load_model_configs(path: str | Path) -> dict[str, ModelConfig]:
    path = Path(path)
    if not path.exists():
        raise ValueError(f"model config not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc

    models = data.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"{path}: expected a top-level 'models' object")

    configs: dict[str, ModelConfig] = {}
    for name, raw in models.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: model names must be non-empty strings")
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: model {name!r} must be an object")
        provider = raw.get("provider")
        model = raw.get("model")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError(f"{path}: model {name!r} needs a provider")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{path}: model {name!r} needs a model id")
        temperature = _optional_float(
            raw.get("temperature", 0.0), "temperature", name
        )
        max_tokens = raw.get("max_tokens", 512)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError(f"{path}: model {name!r}: max_tokens must be an integer")
        timeout = _optional_float(raw.get("timeout", 60.0), "timeout", name)
        extra_body = raw.get("extra_body")
        if extra_body is not None and not isinstance(extra_body, dict):
            raise ValueError(f"{path}: model {name!r}: extra_body must be an object")
        merge_system = raw.get("merge_system", False)
        if not isinstance(merge_system, bool):
            raise ValueError(f"{path}: model {name!r}: merge_system must be a boolean")
        configs[name] = ModelConfig(
            name=name,
            provider=provider,
            model=model,
            base_url=str(raw.get("base_url", "https://openrouter.ai/api/v1")),
            api_key_env=str(raw.get("api_key_env", "OPENROUTER_API_KEY")),
            temperature=0.0 if temperature is None else temperature,
            max_tokens=max_tokens,
            timeout=60.0 if timeout is None else timeout,
            prompt_usd_per_million=_optional_float(
                raw.get("prompt_usd_per_million"),
                "prompt_usd_per_million",
                name,
            ),
            completion_usd_per_million=_optional_float(
                raw.get("completion_usd_per_million"),
                "completion_usd_per_million",
                name,
            ),
            extra_body=extra_body,
            merge_system=merge_system,
        )
    return configs
