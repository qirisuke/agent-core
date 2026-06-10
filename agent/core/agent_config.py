"""Agent configuration management."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ReasoningStrategy(str, Enum):
    """Supported reasoning strategies for the decision module."""

    REACT = "react"            # Reasoning + Acting interleaved
    PLAN_EXECUTE = "plan_execute"  # Plan first, then execute step-by-step
    TREE_OF_THOUGHT = "tree_of_thought"  # Tree search over reasoning paths
    REFLEXION = "reflexion"    # Self-reflection and improvement


class MemoryBackend(str, Enum):
    """Supported memory storage backends."""

    IN_MEMORY = "in_memory"    # Ephemeral, session-only
    SQLITE = "sqlite"          # Persistent, local
    CHROMADB = "chromadb"      # Vector store for semantic search


@dataclass
class AgentConfig:
    """Configuration for an Agent instance.

    Attributes:
        model: LLM model identifier (e.g., 'claude-sonnet-4-6', 'gpt-4o').
        max_steps: Maximum steps per agent loop execution.
        temperature: LLM sampling temperature.
        reasoning_strategy: Which reasoning strategy to use.
        memory_backend: Storage backend for long-term memory.
        working_memory_limit: Max tokens in working memory context window.
        tools: List of tool names available to this agent.
        system_prompt: Custom system prompt override.
        allow_sandbox: Whether to allow code execution in sandbox.
        max_retries: Max retries for failed tool executions.
        extra: Additional configuration overrides.
    """

    model: str = "claude-sonnet-4-6"
    max_steps: int = 50
    temperature: float = 0.7
    reasoning_strategy: ReasoningStrategy = ReasoningStrategy.REACT
    memory_backend: MemoryBackend = MemoryBackend.IN_MEMORY
    working_memory_limit: int = 100_000  # tokens
    tools: list[str] = field(default_factory=list)
    system_prompt: str | None = None
    allow_sandbox: bool = True
    max_retries: int = 3
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to dictionary."""
        return {
            "model": self.model,
            "max_steps": self.max_steps,
            "temperature": self.temperature,
            "reasoning_strategy": self.reasoning_strategy.value,
            "memory_backend": self.memory_backend.value,
            "working_memory_limit": self.working_memory_limit,
            "tools": self.tools,
            "system_prompt": self.system_prompt,
            "allow_sandbox": self.allow_sandbox,
            "max_retries": self.max_retries,
            **self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentConfig":
        """Deserialize config from dictionary."""
        extra = {k: v for k, v in data.items() if k not in cls.__dataclass_fields__}
        return cls(
            model=data.get("model", "claude-sonnet-4-6"),
            max_steps=data.get("max_steps", 50),
            temperature=data.get("temperature", 0.7),
            reasoning_strategy=ReasoningStrategy(data.get("reasoning_strategy", "react")),
            memory_backend=MemoryBackend(data.get("memory_backend", "in_memory")),
            working_memory_limit=data.get("working_memory_limit", 100_000),
            tools=data.get("tools", []),
            system_prompt=data.get("system_prompt"),
            allow_sandbox=data.get("allow_sandbox", True),
            max_retries=data.get("max_retries", 3),
            extra=extra,
        )
