"""Streaming response handling for real-time token delivery and tool-call accumulation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StreamEvent:
    """A single event from a streaming LLM response."""

    type: str  # "token", "tool_call_start", "tool_call_delta", "tool_call_end", "done"
    content: str = ""
    tool_name: str = ""
    tool_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class StreamHandler:
    """Handles streaming LLM responses, accumulating tokens and tool calls.

    Usage:
        handler = StreamHandler()
        async for event in handler.process(llm_stream):
            if event.type == "token":
                print(event.content, end="")
            elif event.type == "tool_call_end":
                print(f"Tool call: {event.tool_name}")
    """

    def __init__(self) -> None:
        self._content_buffer: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._finished = False

    @property
    def accumulated_content(self) -> str:
        """Get the full accumulated text content so far."""
        return "".join(self._content_buffer)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        """Get completed tool calls."""
        return list(self._tool_calls.values())

    def reset(self) -> None:
        """Reset the handler for a new stream."""
        self._content_buffer.clear()
        self._tool_calls.clear()
        self._finished = False

    async def process(
        self, stream: AsyncIterator[dict[str, Any]]
    ) -> AsyncIterator[StreamEvent]:
        """Process a streaming LLM response.

        Args:
            stream: Async iterator yielding stream chunks.
                Each chunk is a dict with:
                - 'type': 'token' or 'tool_calls'
                - 'content': token text (for token type)
                - 'tool_calls': list of tool call dicts (for tool_calls type)

        Yields:
            StreamEvent for each piece of the response.
        """
        self.reset()

        async for chunk in stream:
            chunk_type = chunk.get("type", "token")

            if chunk_type == "token":
                token = chunk.get("content", "")
                self._content_buffer.append(token)
                yield StreamEvent(type="token", content=token)

            elif chunk_type == "tool_calls":
                # Accumulate tool calls
                for tc in chunk.get("tool_calls", []):
                    idx = tc.get("index", len(self._tool_calls))
                    if idx not in self._tool_calls:
                        self._tool_calls[idx] = {
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                        yield StreamEvent(
                            type="tool_call_start",
                            tool_name=tc.get("function", {}).get("name", ""),
                            tool_id=tc.get("id", ""),
                        )

                    existing = self._tool_calls[idx]
                    if tc.get("id"):
                        existing["id"] = tc["id"]
                    func = tc.get("function", {})
                    if func:
                        if func.get("name"):
                            existing["function"]["name"] += func["name"]
                        if func.get("arguments"):
                            existing["function"]["arguments"] += func["arguments"]

        self._finished = True

        # Yield completed tool calls
        for tc in self.tool_calls:
            yield StreamEvent(
                type="tool_call_end",
                tool_name=tc["function"]["name"],
                tool_id=tc["id"],
                content=tc["function"]["arguments"],
            )

        yield StreamEvent(type="done", content=self.accumulated_content)


class StreamingAssistant:
    """High-level streaming assistant for agent response handling.

    Coordinates between the LLM stream and tool execution callback.
    """

    def __init__(self) -> None:
        self.handler = StreamHandler()

    async def run(
        self,
        stream: AsyncIterator[dict[str, Any]],
        *,
        on_token: callable | None = None,
        on_tool_call: callable | None = None,
    ) -> dict[str, Any]:
        """Run a streaming completion with optional callbacks.

        Args:
            stream: The streaming LLM response.
            on_token: Called with each token string.
            on_tool_call: Called with each completed tool call dict.

        Returns:
            Dict with 'content' and 'tool_calls' keys.
        """
        self.handler.reset()

        async for event in self.handler.process(stream):
            if event.type == "token" and on_token:
                if asyncio.iscoroutinefunction(on_token):
                    await on_token(event.content)
                else:
                    on_token(event.content)

            elif event.type == "tool_call_end" and on_tool_call:
                tc = {
                    "id": event.tool_id,
                    "name": event.tool_name,
                    "arguments": event.content,
                }
                if asyncio.iscoroutinefunction(on_tool_call):
                    await on_tool_call(tc)
                else:
                    on_tool_call(tc)

        return {
            "content": self.handler.accumulated_content,
            "tool_calls": self.handler.tool_calls,
        }
