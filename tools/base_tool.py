"""Base tool definition for the Agent tool system."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """Result of a tool execution."""

    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTool(ABC):
    """Abstract base class for all Agent tools.

    Subclasses must implement:
    - name: unique tool identifier
    - description: human-readable description for LLM
    - parameters: JSON Schema for tool parameters
    - execute: the actual tool logic
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool name (e.g., 'read_file', 'web_search')."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description used by the LLM to decide when to call this tool."""
        ...

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema describing the tool's parameters (OpenAI function-calling format)."""
        ...

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given parameters.

        Args:
            **kwargs: Tool parameters matching the JSON Schema.

        Returns:
            ToolResult with success status and output/error.
        """
        ...

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert tool to OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        """Convert tool to Anthropic tool-use schema."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }
