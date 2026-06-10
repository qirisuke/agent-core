"""Tool registry — registration, discovery, and schema generation."""

from __future__ import annotations

from typing import Any

from tools.base_tool import BaseTool


class ToolRegistry:
    """Central registry for Agent tools.

    Handles:
    - Tool registration and discovery
    - Schema generation for LLM providers (OpenAI / Anthropic)
    - Tool lookup by name or capability

    Usage:
        registry = ToolRegistry()
        registry.register(ReadFileTool())
        schemas = registry.get_schemas(format="openai")
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool.

        Args:
            tool: The tool instance to register.

        Raises:
            ValueError: If a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def register_many(self, tools: list[BaseTool]) -> None:
        """Register multiple tools at once."""
        for tool in tools:
            self.register(tool)

    def unregister(self, name: str) -> bool:
        """Unregister a tool by name.

        Returns:
            True if the tool was removed, False if not found.
        """
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get(self, name: str) -> BaseTool:
        """Get a tool by name.

        Raises:
            KeyError: If tool is not found.
        """
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found in registry")
        return self._tools[name]

    def has(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    def list_all(self) -> list[BaseTool]:
        """Get all registered tools."""
        return list(self._tools.values())

    def list_names(self) -> list[str]:
        """Get all registered tool names."""
        return list(self._tools.keys())

    def get_schemas(
        self, format: str = "openai", names: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Get tool schemas for LLM consumption.

        Args:
            format: "openai" or "anthropic" — which schema format.
            names: Optional subset of tool names. All tools if None.

        Returns:
            List of tool schemas ready for LLM API.
        """
        tools = self.list_all()
        if names:
            tools = [t for t in tools if t.name in names]

        if format == "anthropic":
            return [t.to_anthropic_schema() for t in tools]
        else:
            return [t.to_openai_schema() for t in tools]

    def find_by_capability(self, capability: str) -> list[BaseTool]:
        """Find tools that match a capability description.

        Simple keyword matching on tool names and descriptions.

        Args:
            capability: Description of the capability needed.

        Returns:
            Matching tools.
        """
        cap_lower = capability.lower()
        results: list[BaseTool] = []

        for tool in self._tools.values():
            searchable = f"{tool.name} {tool.description}".lower()
            if any(word in searchable for word in cap_lower.split()):
                results.append(tool)

        return results

    def count(self) -> int:
        """Number of registered tools."""
        return len(self._tools)

    def clear(self) -> None:
        """Remove all registered tools."""
        self._tools.clear()
