"""Unified LLM client using LiteLLM for multi-model support."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

try:
    from tenacity import (
        retry,
        stop_after_attempt,
        wait_exponential,
        retry_if_exception_type,
    )
    HAS_TENACITY = True
except ImportError:
    HAS_TENACITY = False

    def _no_retry_decorator(*args, **kwargs):
        """No-op decorator when tenacity is unavailable."""
        def decorator(func):
            return func
        return decorator

    retry = _no_retry_decorator
    stop_after_attempt = lambda n: None
    wait_exponential = lambda **kw: None
    retry_if_exception_type = lambda exc: None

from agent.core.agent_config import AgentConfig


@dataclass
class LLMResponse:
    """Structured LLM response."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    raw: Any = None


class LLMError(Exception):
    """Base exception for LLM client errors."""


class LLMClient:
    """Unified LLM client using LiteLLM.

    Supports 100+ model providers through a single interface.
    """

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.model = config.model
        self.temperature = config.temperature
        self.max_retries = config.max_retries

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((LLMError, ConnectionError, TimeoutError)),
    )
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to the LLM.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool schemas (OpenAI format).
            temperature: Override the configured temperature.
            max_tokens: Max tokens in the response.

        Returns:
            LLMResponse with content, tool_calls, and usage info.
        """
        try:
            import litellm

            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature or self.temperature,
            }

            if tools:
                kwargs["tools"] = tools

            if max_tokens:
                kwargs["max_tokens"] = max_tokens

            response = await litellm.acompletion(**kwargs)
            return self._parse_response(response)

        except ImportError:
            raise LLMError(
                "litellm is not installed. Run: pip install litellm"
            )
        except Exception as e:
            raise LLMError(f"LLM completion failed: {e}") from e

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        """Stream a chat completion from the LLM.

        Yields tokens as they arrive, plus tool calls when complete.
        """
        try:
            import litellm

            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature or self.temperature,
                "stream": True,
            }

            if tools:
                kwargs["tools"] = tools

            if max_tokens:
                kwargs["max_tokens"] = max_tokens

            response = await litellm.acompletion(**kwargs)

            accumulated_content = ""
            tool_calls_acc: dict[int, dict[str, Any]] = {}

            async for chunk in response:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is None:
                    continue

                # Handle text content
                if delta.content:
                    accumulated_content += delta.content
                    yield {"type": "token", "content": delta.content}

                # Handle tool calls
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_acc:
                            tool_calls_acc[idx] = {
                                "id": tc.id or "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc.id:
                            tool_calls_acc[idx]["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                tool_calls_acc[idx]["function"]["name"] += tc.function.name
                            if tc.function.arguments:
                                tool_calls_acc[idx]["function"]["arguments"] += tc.function.arguments

            # Yield final tool calls if any
            if tool_calls_acc:
                yield {
                    "type": "tool_calls",
                    "tool_calls": list(tool_calls_acc.values()),
                }

        except ImportError:
            raise LLMError("litellm is not installed. Run: pip install litellm")
        except Exception as e:
            raise LLMError(f"LLM streaming failed: {e}") from e

    def _parse_response(self, response: Any) -> LLMResponse:
        """Parse a LiteLLM response into our LLMResponse format."""
        choice = response.choices[0] if response.choices else None
        if choice is None:
            return LLMResponse(content="", finish_reason="error")

        content = choice.message.content or ""
        finish_reason = choice.finish_reason or "stop"

        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })

        usage = {}
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0),
            }

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            model=getattr(response, "model", ""),
            raw=response,
        )


def create_llm_client(config: AgentConfig) -> LLMClient:
    """Factory function to create an LLMClient from configuration.

    Args:
        config: Agent configuration specifying model and parameters.

    Returns:
        Configured LLMClient instance.
    """
    return LLMClient(config)
