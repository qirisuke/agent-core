"""LLM context window construction from parsed inputs, history, tools, and memories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.perception.input_parser import ParsedInput


@dataclass
class ContextMessages:
    """Complete message list ready for LLM consumption.

    Attributes:
        messages: The full message list for the LLM API.
        system_prompt: The system prompt used.
        token_estimate: Approximate token count.
    """

    messages: list[dict[str, Any]]
    system_prompt: str = ""
    token_estimate: int = 0


class ContextBuilder:
    """Builds the LLM context window from various sources.

    Assembles:
    1. System prompt
    2. Memory context (from memory module)
    3. Tool definitions
    4. Conversation history
    5. Current user input

    Usage:
        builder = ContextBuilder()
        ctx = builder.build(parsed_input, history=[], tools=[], memories=[])
    """

    def __init__(self, system_prompt: str | None = None) -> None:
        self.system_prompt = system_prompt or (
            "You are an AI Agent with access to tools. "
            "Think step by step, use tools when needed, and provide clear answers."
        )

    def build(
        self,
        user_input: ParsedInput,
        *,
        history: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        memories: list[str] | None = None,
    ) -> ContextMessages:
        """Build the full context window for an LLM call.

        Args:
            user_input: The parsed current user input.
            history: Previous conversation turns.
            tools: Available tool schemas.
            memories: Retrieved memory strings.

        Returns:
            ContextMessages ready for LLM API consumption.
        """
        messages: list[dict[str, Any]] = []

        # 1. System prompt
        system_content = self.system_prompt

        # 2. Inject memories into system prompt
        if memories:
            memory_block = "\n".join(f"- {m}" for m in memories)
            system_content += f"\n\n## Relevant Context (from memory):\n{memory_block}"

        messages.append({"role": "system", "content": system_content})

        # 3. Conversation history
        if history:
            messages.extend(history)

        # 4. Current user input
        if user_input.metadata.get("images"):
            # Multi-modal: send as content array
            content_parts: list[dict[str, Any]] = [
                {"type": "text", "text": user_input.content}
            ]
            content_parts.extend(user_input.metadata["images"])
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": user_input.content})

        # 5. Estimate tokens
        token_estimate = self._estimate_tokens(messages, tools or [])

        return ContextMessages(
            messages=messages,
            system_prompt=system_content,
            token_estimate=token_estimate,
        )

    def build_tool_result_context(
        self,
        messages: list[dict[str, Any]],
        tool_call_id: str,
        tool_name: str,
        tool_result: str,
    ) -> list[dict[str, Any]]:
        """Append a tool result to the message list.

        Args:
            messages: Current message list.
            tool_call_id: The tool call ID to match.
            tool_name: Name of the tool executed.
            tool_result: The tool's output.

        Returns:
            Updated message list with tool result appended.
        """
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": tool_result,
        })
        return messages

    def build_assistant_message(
        self,
        messages: list[dict[str, Any]],
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Append an assistant response to the message list.

        Args:
            messages: Current message list.
            content: Text content from assistant.
            tool_calls: Tool calls made by assistant.

        Returns:
            Updated message list.
        """
        msg: dict[str, Any] = {"role": "assistant"}

        if content:
            msg["content"] = content
        if tool_calls:
            msg["tool_calls"] = tool_calls

        messages.append(msg)
        return messages

    def _estimate_tokens(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> int:
        """Estimate total tokens in the message list."""
        total = 0
        for msg in messages:
            total += 4  # Format overhead
            total += len(str(msg.get("content", ""))) // 4
            total += len(str(msg.get("role", ""))) // 4

        for tool in tools:
            total += len(str(tool)) // 4

        return max(1, total)
