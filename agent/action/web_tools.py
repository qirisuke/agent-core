"""Web interaction tools — search and fetch."""

from __future__ import annotations

from typing import Any

import httpx
from tools.base_tool import BaseTool, ToolResult


class WebSearchTool(BaseTool):
    """Search the web for information."""

    def __init__(
        self,
        timeout: float = 30.0,
        max_results: int = 10,
    ) -> None:
        self.timeout = timeout
        self.max_results = max_results

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for information about a query."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
            },
            "required": ["query"],
        }

    async def execute(self, query: str, **kwargs: Any) -> ToolResult:
        """Search the web.

        Note: This is a placeholder that returns an informative message.
        For production use, integrate with a search API (Google, Bing, Tavily, etc.).
        """
        return ToolResult(
            success=True,
            output=(
                f"Web search for: '{query}'\n\n"
                "To enable real search, configure a search API:\n"
                "- Tavily: set TAVILY_API_KEY env var\n"
                "- Google: set GOOGLE_API_KEY and GOOGLE_CSE_ID\n"
                "- Or use the DuckDuckGo fallback (no API key needed)"
            ),
            metadata={
                "query": query,
                "provider": "placeholder",
                "note": "Configure a search API for real results",
            },
        )


class WebFetchTool(BaseTool):
    """Fetch and parse a web page."""

    def __init__(self, timeout: float = 30.0, max_size: int = 5_000_000) -> None:
        self.timeout = timeout
        self.max_size = max_size

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return "Fetch the content of a URL and return it as text."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL to fetch."},
            },
            "required": ["url"],
        }

    async def execute(self, url: str, **kwargs: Any) -> ToolResult:
        """Fetch a URL and return its content."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    url,
                    follow_redirects=True,
                    headers={
                        "User-Agent": "agent-core/0.1.0",
                        "Accept": "text/html,text/plain,*/*",
                    },
                )
                response.raise_for_status()

                content = response.text[:self.max_size]
                content_type = response.headers.get("content-type", "unknown")

                return ToolResult(
                    success=True,
                    output=content,
                    metadata={
                        "url": str(response.url),
                        "status_code": response.status_code,
                        "content_type": content_type,
                        "size": len(content),
                    },
                )
        except httpx.HTTPError as e:
            return ToolResult(success=False, output="", error=f"HTTP error: {e}")
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))
