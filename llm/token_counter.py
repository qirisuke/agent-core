"""Token counting and context window management."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Model token limits (approximate, updated regularly)
MODEL_TOKEN_LIMITS: dict[str, int] = {
    "claude-opus-4-8": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-haiku-4-5": 200_000,
    "gpt-4o": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-3.5-turbo": 16_385,
    "gemini-2.0-flash": 1_000_000,
    "gemini-2.5-pro": 1_000_000,
    "deepseek-v3": 128_000,
}

# Characters-per-token estimate for fallback (when tiktoken unavailable)
CHARS_PER_TOKEN_ESTIMATE = 4.0


@dataclass
class TokenCount:
    """Token count breakdown."""

    prompt_tokens: int
    estimated_completion_tokens: int = 0
    total: int = 0

    def __post_init__(self) -> None:
        if not self.total:
            self.total = self.prompt_tokens + self.estimated_completion_tokens


class TokenCounter:
    """Token counting with tiktoken support and fallback estimation.

    Usage:
        counter = TokenCounter("claude-sonnet-4-6")
        count = counter.count("Hello, world!")
        msg_count = counter.count_messages([{"role": "user", "content": "Hi"}])
    """

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._encoder = self._init_encoder(model)

    def _init_encoder(self, model: str) -> Any:
        """Initialize the tiktoken encoder for the given model."""
        try:
            import tiktoken

            # Map model to encoding
            if "claude" in model.lower():
                return tiktoken.get_encoding("cl100k_base")
            elif "gpt-4" in model.lower() or "gpt-3.5" in model.lower():
                return tiktoken.encoding_for_model(model)
            else:
                return tiktoken.get_encoding("cl100k_base")
        except ImportError:
            return None
        except Exception:
            return None

    def count(self, text: str) -> int:
        """Count tokens in a string.

        Args:
            text: The text to count tokens for.

        Returns:
            Estimated token count.
        """
        if self._encoder is not None:
            try:
                return len(self._encoder.encode(text))
            except Exception:
                pass
        # Fallback: approximate 4 chars per token
        return max(1, int(len(text) / CHARS_PER_TOKEN_ESTIMATE))

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        """Count tokens across a list of chat messages.

        Accounts for message format overhead (~4 tokens per message).

        Args:
            messages: List of message dicts with 'role' and 'content'.

        Returns:
            Total token count.
        """
        total = 0
        for msg in messages:
            # Format overhead per message
            total += 4
            # Role
            total += self.count(msg.get("role", ""))
            # Content
            content = msg.get("content", "")
            if isinstance(content, str):
                total += self.count(content)
            elif isinstance(content, list):
                # Multi-part content (e.g., text + image)
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        total += self.count(part["text"])

            # Tool calls in assistant messages
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    total += self.count(str(tc))

            # Tool results
            if msg.get("tool_call_id"):
                total += self.count(str(msg.get("content", "")))

        return total

    def count_tools(self, tools: list[dict[str, Any]]) -> int:
        """Count tokens consumed by tool definitions.

        Args:
            tools: List of tool schemas.

        Returns:
            Token count for tool definitions.
        """
        return sum(self.count(str(tool)) for tool in tools)

    def get_model_limit(self) -> int:
        """Get the context window limit for the configured model."""
        return MODEL_TOKEN_LIMITS.get(self.model, 128_000)

    def remaining(self, used: int) -> int:
        """Calculate remaining tokens in the context window."""
        return max(0, self.get_model_limit() - used)

    def is_near_limit(self, used: int, threshold: float = 0.85) -> bool:
        """Check if token usage is near the limit.

        Args:
            used: Tokens currently used.
            threshold: Fraction of limit considered "near". Default 85%.

        Returns:
            True if usage exceeds the threshold.
        """
        return used >= self.get_model_limit() * threshold
