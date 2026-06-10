"""Configuration loading from YAML, JSON, and environment variables."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agent.core.agent_config import AgentConfig, ReasoningStrategy, MemoryBackend


def load_config(path: str | Path) -> AgentConfig:
    """Load agent configuration from a JSON or YAML file.

    Supports:
    - JSON (.json)
    - YAML (.yaml, .yml) — requires pyyaml to be installed

    Also interpolates environment variables in the form ${VAR_NAME}.

    Args:
        path: Path to the configuration file.

    Returns:
        Configured AgentConfig instance.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
        ValueError: If the file format is unsupported or content is invalid.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    raw_text = _interpolate_env(raw_text)

    data = _parse_file(path, raw_text)
    return _dict_to_config(data)


def load_config_from_env() -> AgentConfig:
    """Load configuration from environment variables.

    Environment variables:
        AGENT_MODEL: Model name (default: claude-sonnet-4-6)
        AGENT_MAX_STEPS: Max steps per loop (default: 50)
        AGENT_TEMPERATURE: LLM temperature (default: 0.7)
        AGENT_STRATEGY: Reasoning strategy (default: react)
        AGENT_MEMORY_BACKEND: Memory backend (default: in_memory)
        AGENT_TOOLS: Comma-separated tool names

    Returns:
        AgentConfig from environment variables.
    """
    return AgentConfig(
        model=os.getenv("AGENT_MODEL", "claude-sonnet-4-6"),
        max_steps=int(os.getenv("AGENT_MAX_STEPS", "50")),
        temperature=float(os.getenv("AGENT_TEMPERATURE", "0.7")),
        reasoning_strategy=ReasoningStrategy(
            os.getenv("AGENT_STRATEGY", "react")
        ),
        memory_backend=MemoryBackend(
            os.getenv("AGENT_MEMORY_BACKEND", "in_memory")
        ),
        tools=_parse_tools_env(os.getenv("AGENT_TOOLS", "")),
    )


def _parse_file(path: Path, raw_text: str) -> dict[str, Any]:
    """Parse file content based on extension."""
    suffix = path.suffix.lower()

    if suffix == ".json":
        return json.loads(raw_text)

    if suffix in (".yaml", ".yml"):
        try:
            import yaml

            return yaml.safe_load(raw_text)
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML config files. Run: pip install pyyaml"
            )

    raise ValueError(f"Unsupported config format: {suffix}. Use .json or .yaml")


def _dict_to_config(data: dict[str, Any]) -> AgentConfig:
    """Convert a raw config dict to AgentConfig, handling nested values."""
    strategy = data.get("reasoning_strategy", "react")
    backend = data.get("memory_backend", "in_memory")

    return AgentConfig(
        model=data.get("model", "claude-sonnet-4-6"),
        max_steps=data.get("max_steps", 50),
        temperature=data.get("temperature", 0.7),
        reasoning_strategy=ReasoningStrategy(strategy),
        memory_backend=MemoryBackend(backend),
        working_memory_limit=data.get("working_memory_limit", 100_000),
        tools=data.get("tools", []),
        system_prompt=data.get("system_prompt"),
        allow_sandbox=data.get("allow_sandbox", True),
        max_retries=data.get("max_retries", 3),
        extra=data.get("extra", {}),
    )


def _interpolate_env(text: str) -> str:
    """Replace ${VAR_NAME} with environment variable values."""
    import re

    def _replace(match: re.Match) -> str:
        var_name = match.group(1)
        return os.getenv(var_name, match.group(0))

    return re.sub(r"\$\{(\w+)\}", _replace, text)


def _parse_tools_env(tools_str: str) -> list[str]:
    """Parse comma-separated tool names from env var."""
    if not tools_str.strip():
        return []
    return [t.strip() for t in tools_str.split(",") if t.strip()]
