"""Token window management — counting, trimming, and compression strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm.token_counter import TokenCounter


class TrimStrategy:
    """Constants for context trimming strategies."""

    SLIDING_WINDOW = "sliding_window"   # Keep N most recent messages
    SUMMARIZE = "summarize"             # Summarize older messages
    DROP_OLDEST = "drop_oldest"         # Drop oldest messages first


@dataclass
class TrimResult:
    """Result of a context trimming operation."""

    messages: list[dict[str, Any]]
    removed_count: int
    summary: str | None = None  # Set if SUMMARIZE strategy was used


class TokenManager:
    """Manages the token budget for an agent's context window.

    Handles:
    - Token counting and limit checking
    - Context trimming when approaching limits
    - Multiple trim strategies

    Usage:
        tm = TokenManager("claude-sonnet-4-6", max_tokens=100_000)
        if tm.needs_trim(messages):
            result = tm.trim(messages, strategy="sliding_window")
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 100_000,
    ) -> None:
        self.counter = TokenCounter(model)
        self.model = model
        self.max_tokens = max_tokens

    def count(self, messages: list[dict[str, Any]]) -> int:
        """Count tokens in a message list."""
        return self.counter.count_messages(messages)

    def needs_trim(self, messages: list[dict[str, Any]]) -> bool:
        """Check if the message list exceeds the token budget."""
        return self.count(messages) > self.max_tokens

    def budget_remaining(self, messages: list[dict[str, Any]]) -> int:
        """Calculate remaining token budget."""
        return max(0, self.max_tokens - self.count(messages))

    def trim(
        self,
        messages: list[dict[str, Any]],
        strategy: str = TrimStrategy.SLIDING_WINDOW,
        *,
        keep_system: bool = True,
        min_to_keep: int = 2,
    ) -> TrimResult:
        """Trim messages to fit within the token budget.

        Args:
            messages: The message list to trim.
            strategy: Which trim strategy to use.
            keep_system: Always keep the system message.
            min_to_keep: Minimum number of messages to retain.

        Returns:
            TrimResult with trimmed messages and metadata.
        """
        if not self.needs_trim(messages):
            return TrimResult(messages=messages, removed_count=0)

        start_idx = 1 if (keep_system and messages and messages[0]["role"] == "system") else 0
        system_msg = messages[:start_idx]
        body = messages[start_idx:]

        if strategy == TrimStrategy.SLIDING_WINDOW:
            return self._trim_sliding_window(system_msg, body, min_to_keep)

        if strategy == TrimStrategy.DROP_OLDEST:
            return self._trim_drop_oldest(system_msg, body, min_to_keep)

        if strategy == TrimStrategy.SUMMARIZE:
            return self._trim_summarize(system_msg, body, min_to_keep)

        raise ValueError(f"Unknown trim strategy: {strategy}")

    def optimize_messages(
        self,
        messages: list[dict[str, Any]],
        target_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Optimize message list to stay within a target token count.

        This is a convenience method that tries SLIDING_WINDOW first,
        then falls back to more aggressive strategies.

        Args:
            messages: Message list to optimize.
            target_tokens: Target token count (defaults to 80% of max).

        Returns:
            Optimized message list.
        """
        target = target_tokens or int(self.max_tokens * 0.8)
        current = messages

        # Try sliding window first
        result = self.trim(current, strategy=TrimStrategy.SLIDING_WINDOW)
        if self.count(result.messages) <= target:
            return result.messages

        # If still too large, try dropping oldest
        result = self.trim(current, strategy=TrimStrategy.DROP_OLDEST)
        if self.count(result.messages) <= target:
            return result.messages

        # Last resort: summarize
        result = self.trim(current, strategy=TrimStrategy.SUMMARIZE)
        return result.messages

    # ── strategy implementations ──────────────────────────────

    def _trim_sliding_window(
        self,
        system_msg: list[dict[str, Any]],
        body: list[dict[str, Any]],
        min_to_keep: int,
    ) -> TrimResult:
        """Keep the most recent messages, drop older ones."""
        removed = 0
        while (
            len(body) > min_to_keep
            and self.count(system_msg + body) > self.max_tokens
        ):
            # Remove oldest non-system message
            body.pop(0)
            removed += 1

        return TrimResult(
            messages=system_msg + body,
            removed_count=removed,
        )

    def _trim_drop_oldest(
        self,
        system_msg: list[dict[str, Any]],
        body: list[dict[str, Any]],
        min_to_keep: int,
    ) -> TrimResult:
        """Drop oldest messages until under budget."""
        removed = 0
        while (
            len(body) > min_to_keep
            and self.count(system_msg + body) > self.max_tokens
        ):
            body.pop(0)
            removed += 1

        return TrimResult(
            messages=system_msg + body,
            removed_count=removed,
        )

    def _trim_summarize(
        self,
        system_msg: list[dict[str, Any]],
        body: list[dict[str, Any]],
        min_to_keep: int,
    ) -> TrimResult:
        """Generate a summary of removed messages.

        Note: Actual LLM-based summarization is delegated to the
        MemoryCompressor in the memory module. This provides a
        placeholder summary for the trim.
        """
        removed = 0
        dropped_content: list[str] = []

        while (
            len(body) > min_to_keep
            and self.count(system_msg + body) > self.max_tokens
        ):
            msg = body.pop(0)
            content = msg.get("content", "")
            if isinstance(content, str):
                dropped_content.append(content[:200])
            removed += 1

        summary = None
        if dropped_content:
            summary = (
                f"[Previous conversation summary: {len(dropped_content)} messages. "
                f"Key topics: {'; '.join(dropped_content[:3])}]"
            )

        return TrimResult(
            messages=system_msg + body,
            removed_count=removed,
            summary=summary,
        )
