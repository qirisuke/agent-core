"""Memory compression — LLM-based summarization and forgetting strategies."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ForgettingCurve:
    """Ebbinghaus-inspired forgetting curve for memory importance decay.

    Importance decays over time: I(t) = I₀ * e^(-λt)
    where λ is the decay rate and t is time in hours since storage.
    """

    decay_rate: float = 0.01  # λ — higher = faster forgetting
    min_importance: float = 0.05

    def current_importance(
        self,
        initial_importance: float,
        stored_at: float,  # Unix timestamp
    ) -> float:
        """Calculate current importance after time decay.

        Args:
            initial_importance: Original importance score (0.0-1.0).
            stored_at: Unix timestamp when the memory was stored.

        Returns:
            Decayed importance score.
        """
        hours_elapsed = (time.time() - stored_at) / 3600.0
        decayed = initial_importance * math.exp(-self.decay_rate * hours_elapsed)
        return max(decayed, self.min_importance)


@dataclass
class CompressionResult:
    """Result of memory compression."""

    summary: str
    original_message_count: int
    compressed_count: int
    compression_ratio: float


class MemoryCompressor:
    """Compresses conversation history using LLM-based summarization.

    Implements:
    - Summarization: condense N messages into a concise summary
    - Forgetting: apply decay to importance scores
    - Pruning: remove low-importance memories below threshold

    Usage:
        mc = MemoryCompressor(llm_client)
        result = await mc.summarize(messages)
    """

    def __init__(self, llm_client: Any = None) -> None:
        """Initialize the compressor.

        Args:
            llm_client: An LLMClient for generating summaries.
                        If None, only simple heuristic compression is available.
        """
        self.llm_client = llm_client
        self.forgetting_curve = ForgettingCurve()

    async def summarize(
        self,
        messages: list[dict[str, Any]],
        *,
        max_summary_length: int = 500,
    ) -> CompressionResult:
        """Generate a summary of conversation messages.

        Uses LLM if available, falls back to heuristic extraction.

        Args:
            messages: Messages to summarize.
            max_summary_length: Maximum length of the summary in chars.

        Returns:
            CompressionResult with summary and stats.
        """
        if not messages:
            return CompressionResult(
                summary="", original_message_count=0, compressed_count=0, compression_ratio=0.0
            )

        if self.llm_client is not None:
            summary = await self._llm_summarize(messages, max_summary_length)
        else:
            summary = self._heuristic_summarize(messages, max_summary_length)

        return CompressionResult(
            summary=summary,
            original_message_count=len(messages),
            compressed_count=1,
            compression_ratio=len(messages) / 1.0,
        )

    async def compress_history(
        self,
        messages: list[dict[str, Any]],
        *,
        keep_last_n: int = 5,
    ) -> tuple[list[dict[str, Any]], str]:
        """Compress conversation history: summarize old messages, keep recent ones.

        Args:
            messages: Full message list to compress.
            keep_last_n: Number of most recent messages to keep verbatim.

        Returns:
            Tuple of (trimmed messages, summary of removed messages).
        """
        if len(messages) <= keep_last_n:
            return messages, ""

        to_summarize = messages[:-keep_last_n]
        to_keep = messages[-keep_last_n:]

        result = await self.summarize(to_summarize)

        # Insert summary as a system message
        summary_msg = {
            "role": "system",
            "content": f"[Conversation Summary] {result.summary}",
        }

        return [summary_msg] + to_keep, result.summary

    # ── forgetting / pruning ──────────────────────────────────

    def should_forget(
        self,
        importance: float,
        stored_at: float,
        threshold: float = 0.1,
    ) -> bool:
        """Determine if a memory should be forgotten.

        Args:
            importance: Initial importance score.
            stored_at: Unix timestamp of storage.
            threshold: Below this importance, memory is forgotten.

        Returns:
            True if the memory should be removed.
        """
        current = self.forgetting_curve.current_importance(importance, stored_at)
        return current < threshold

    def prune_memories(
        self,
        episodes: list[dict[str, Any]],
        threshold: float = 0.1,
    ) -> tuple[list[dict[str, Any]], int]:
        """Remove memories that have decayed below threshold.

        Args:
            episodes: List of episode-like dicts with 'importance' and 'timestamp'.
            threshold: Forgetting threshold.

        Returns:
            Tuple of (kept episodes, count removed).
        """
        kept: list[dict[str, Any]] = []
        removed = 0

        for ep in episodes:
            importance = ep.get("importance", 0.5)
            timestamp = ep.get("timestamp", time.time())

            if self.should_forget(importance, timestamp, threshold):
                removed += 1
            else:
                kept.append(ep)

        return kept, removed

    # ── internal ──────────────────────────────────────────────

    async def _llm_summarize(
        self,
        messages: list[dict[str, Any]],
        max_length: int,
    ) -> str:
        """Use LLM to generate a summary."""
        texts = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                texts.append(f"[{msg.get('role', '?')}]: {content[:300]}")

        conversation = "\n".join(texts)

        prompt = [
            {
                "role": "system",
                "content": (
                    "Summarize the following conversation in a concise paragraph. "
                    "Focus on: key decisions, important facts, user preferences, "
                    "and action items. Be specific and factual."
                ),
            },
            {
                "role": "user",
                "content": f"Summarize this conversation (max {max_length} chars):\n\n{conversation}",
            },
        ]

        try:
            response = await self.llm_client.complete(prompt, max_tokens=max_length)
            return response.content[:max_length]
        except Exception:
            return self._heuristic_summarize(messages, max_length)

    def _heuristic_summarize(
        self,
        messages: list[dict[str, Any]],
        max_length: int,
    ) -> str:
        """Simple heuristic summary without LLM."""
        user_msgs = [
            m.get("content", "")
            for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ]
        assistant_msgs = [
            m.get("content", "")
            for m in messages
            if m.get("role") == "assistant" and isinstance(m.get("content"), str)
        ]

        parts: list[str] = []

        if user_msgs:
            parts.append(f"User asked about: {', '.join(m[:100] for m in user_msgs[:5])}")
        if assistant_msgs:
            last_response = assistant_msgs[-1]
            parts.append(f"Assistant discussed: {last_response[:200]}")

        summary = " | ".join(parts)

        # Include tool call info
        tool_calls = sum(
            1 for m in messages
            if m.get("role") == "assistant" and m.get("tool_calls")
        )
        if tool_calls:
            summary += f" | Tools called: {tool_calls} times"

        return summary[:max_length]
