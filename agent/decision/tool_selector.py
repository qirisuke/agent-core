"""Intent-to-tool mapping — selects the most appropriate tools for a given task."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolMatch:
    """A tool match for a given intent.

    Attributes:
        tool_name: Name of the matched tool.
        score: Relevance score (0.0 - 1.0).
        reason: Why this tool was selected.
    """

    tool_name: str
    score: float
    reason: str = ""


class ToolSelector:
    """Selects the most appropriate tools based on user intent.

    Uses keyword matching and LLM-based selection for intent classification.

    Usage:
        selector = ToolSelector()
        matches = selector.select_tools(
            "Read the file and search for errors",
            available_tools,
        )
    """

    # Keyword mappings: intent → tool patterns
    INTENT_PATTERNS: dict[str, list[str]] = {
        "read_file": ["read", "open", "view", "show", "display", "cat", "look at"],
        "write_file": ["write", "create", "save", "generate file", "output to"],
        "edit_file": ["edit", "modify", "change", "update", "fix", "replace"],
        "delete_file": ["delete", "remove", "rm ", "clean up"],
        "shell": ["run", "execute", "bash", "shell", "command", "terminal", "sh "],
        "web_search": ["search", "find", "google", "look up", "query"],
        "web_fetch": ["fetch", "get url", "download", "read url", "scrape"],
        "code_execute": ["code", "python", "javascript", "run script", "evaluate"],
        "grep": ["grep", "search in", "find in files", "look for", "pattern"],
        "glob": ["find files", "list files", "ls ", "directory", "folder"],
    }

    def __init__(self, llm_client: Any = None) -> None:
        self.llm_client = llm_client

    def select_tools(
        self,
        intent: str,
        available_tools: list[str] | list[dict[str, Any]],
        *,
        top_k: int = 5,
    ) -> list[ToolMatch]:
        """Select the most relevant tools for a given intent.

        Args:
            intent: The user's task description or intent.
            available_tools: List of tool names or tool schemas.
            top_k: Maximum number of tools to return.

        Returns:
            Ranked list of ToolMatch results.
        """
        # Normalize available tools to names
        tool_names = self._normalize_tool_list(available_tools)

        intent_lower = intent.lower()
        matches: list[ToolMatch] = []

        for tool_name in tool_names:
            patterns = self.INTENT_PATTERNS.get(tool_name, [tool_name.lower()])
            score = self._score_tool(intent_lower, patterns, tool_name)
            if score > 0:
                matches.append(ToolMatch(
                    tool_name=tool_name,
                    score=score,
                    reason=f"Intent matches pattern for {tool_name}",
                ))

        # Sort by score descending
        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    async def select_tools_with_llm(
        self,
        intent: str,
        available_tools: list[dict[str, Any]],
        *,
        top_k: int = 5,
    ) -> list[ToolMatch]:
        """Use LLM to select the best tools for the intent.

        Args:
            intent: User intent description.
            available_tools: Full tool schemas (with name + description).
            top_k: Max tools to return.

        Returns:
            Ranked ToolMatch results.
        """
        if self.llm_client is None:
            # Fall back to keyword matching
            return self.select_tools(intent, available_tools, top_k=top_k)

        tool_descriptions = "\n".join(
            f"- {t['function']['name']}: {t['function']['description']}"
            if isinstance(t, dict) and "function" in t
            else f"- {t}"
            for t in available_tools[:20]
        )

        prompt = [
            {
                "role": "system",
                "content": (
                    "Given a user request and available tools, select the most relevant tools. "
                    f"Return up to {top_k} tool names, one per line, most relevant first."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Available tools:\n{tool_descriptions}\n\n"
                    f"User request: {intent}\n\n"
                    f"Most relevant tools (up to {top_k}):"
                ),
            },
        ]

        try:
            response = await self.llm_client.complete(prompt)
            selected = [
                line.strip()
                for line in response.content.split("\n")
                if line.strip()
            ][:top_k]

            return [
                ToolMatch(tool_name=name, score=1.0 - i * 0.1, reason="LLM selected")
                for i, name in enumerate(selected)
            ]
        except Exception:
            return self.select_tools(intent, available_tools, top_k=top_k)

    def classify_intent(self, intent: str) -> str:
        """Classify the primary intent category.

        Args:
            intent: User intent description.

        Returns:
            Intent category string.
        """
        categories = {
            "file_operation": ["read", "write", "edit", "delete", "create file", "open file"],
            "code": ["code", "python", "javascript", "function", "class", "debug", "fix bug"],
            "search": ["search", "find", "grep", "look for", "locate"],
            "execution": ["run", "execute", "command", "bash", "shell", "script"],
            "analysis": ["analyze", "explain", "review", "understand", "what does"],
            "question": ["what", "how", "why", "when", "where", "who", "explain"],
        }

        intent_lower = intent.lower()
        for category, keywords in categories.items():
            if any(kw in intent_lower for kw in keywords):
                return category

        return "general"

    # ── internal ──────────────────────────────────────────────

    def _score_tool(
        self, intent: str, patterns: list[str], tool_name: str
    ) -> float:
        """Score a tool against the intent using pattern matching."""
        score = 0.0
        for pattern in patterns:
            if pattern.lower() in intent:
                # Exact match scores higher
                score += 0.3
                # Multiple matches increase score
                count = intent.count(pattern.lower())
                score += count * 0.1
        # Bonus for tool name appearing in intent
        if tool_name.lower().replace("_", " ") in intent:
            score += 0.2
        return min(score, 1.0)

    @staticmethod
    def _normalize_tool_list(
        tools: list[str] | list[dict[str, Any]],
    ) -> list[str]:
        """Normalize tool list to names only."""
        result: list[str] = []
        for t in tools:
            if isinstance(t, str):
                result.append(t)
            elif isinstance(t, dict):
                if "function" in t:
                    result.append(t["function"]["name"])
                elif "name" in t:
                    result.append(t["name"])
        return result
