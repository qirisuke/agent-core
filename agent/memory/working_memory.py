"""Working memory — current conversation context with capacity management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkingMemory:
    """Short-term memory holding the current conversation context.

    This is the most immediate memory layer — everything the agent
    is actively "thinking about" right now. Similar to RAM in a computer.

    Capacity is measured in messages and estimated tokens.

    Usage:
        wm = WorkingMemory(max_messages=100, max_tokens=100_000)
        wm.add_message({"role": "user", "content": "Hello"})
        messages = wm.get_context()
    """

    max_messages: int = 100
    max_tokens: int = 100_000

    _messages: list[dict[str, Any]] = field(default_factory=list)
    _token_count: int = 0

    def add_message(self, message: dict[str, Any]) -> None:
        """Add a message to working memory.

        If capacity is exceeded, oldest non-system messages are evicted.

        Args:
            message: A chat message dict with 'role' and 'content'.
        """
        self._messages.append(message)
        self._token_count += self._estimate_tokens(message)

        # Evict if over capacity
        while self._should_evict():
            self._evict_one()

    def add_messages(self, messages: list[dict[str, Any]]) -> None:
        """Add multiple messages at once."""
        for msg in messages:
            self.add_message(msg)

    def get_context(self) -> list[dict[str, Any]]:
        """Get all messages currently in working memory."""
        return list(self._messages)

    def get_last_n(self, n: int) -> list[dict[str, Any]]:
        """Get the last N messages."""
        return self._messages[-n:] if n > 0 else []

    def get_system_prompt(self) -> str | None:
        """Get the system prompt if set."""
        for msg in self._messages:
            if msg.get("role") == "system":
                return msg.get("content", None)
        return None

    def set_system_prompt(self, content: str) -> None:
        """Set or replace the system prompt."""
        # Remove existing system message
        self._messages = [m for m in self._messages if m["role"] != "system"]
        # Insert at beginning
        self._messages.insert(0, {"role": "system", "content": content})

    def clear(self, keep_system: bool = True) -> None:
        """Clear working memory.

        Args:
            keep_system: Whether to preserve the system message.
        """
        if keep_system:
            system_msg = self.get_system_prompt()
            self._messages = []
            self._token_count = 0
            if system_msg:
                self.set_system_prompt(system_msg)
        else:
            self._messages = []
            self._token_count = 0

    def compact(self) -> int:
        """Remove redundant or empty messages to free space.

        Returns:
            Number of messages removed.
        """
        before = len(self._messages)
        self._messages = [
            m for m in self._messages
            if m.get("content") or m.get("tool_calls")
        ]
        return before - len(self._messages)

    # ── properties ────────────────────────────────────────────

    @property
    def message_count(self) -> int:
        return len(self._messages)

    @property
    def token_usage(self) -> int:
        return self._token_count

    @property
    def is_empty(self) -> bool:
        return len(self._messages) <= 1  # Just system prompt

    # ── internal ──────────────────────────────────────────────

    def _should_evict(self) -> bool:
        """Check if eviction is needed."""
        too_many_messages = len(self._messages) > self.max_messages
        too_many_tokens = self._token_count > self.max_tokens
        return (too_many_messages or too_many_tokens) and not self.is_empty

    def _evict_one(self) -> None:
        """Evict the oldest non-system message."""
        system_idx = 0 if (self._messages and self._messages[0]["role"] == "system") else -1

        for i, msg in enumerate(self._messages):
            if i == system_idx:
                continue
            evicted = self._messages.pop(i)
            self._token_count -= self._estimate_tokens(evicted)
            return

    @staticmethod
    def _estimate_tokens(message: dict[str, Any]) -> int:
        """Rough token estimate for a message."""
        content = message.get("content", "")
        if isinstance(content, str):
            return len(content) // 4 + 4
        elif isinstance(content, list):
            return sum(
                len(part.get("text", "")) // 4
                for part in content
                if isinstance(part, dict)
            ) + 4
        return 4
