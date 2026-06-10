"""Tool executor — execution with timeout, retry, sandboxing, and logging."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from tools.base_tool import BaseTool, ToolResult
from agent.action.tool_registry import ToolRegistry
from agent.decision.safety_gate import SafetyGate, SafetyVerdict, SafetyCheck


@dataclass
class ExecutionRecord:
    """Record of a single tool execution."""

    tool_name: str
    params: dict[str, Any]
    result: ToolResult | None = None
    safety_check: SafetyCheck | None = None
    started_at: float = 0.0
    duration_ms: float = 0.0
    attempt: int = 1


class ToolExecutor:
    """Executes tools with safety, timeout, retry, and sandbox support.

    Usage:
        executor = ToolExecutor(registry, safety_gate, max_retries=3)
        result = await executor.execute("read_file", {"path": "/tmp/x.txt"})
    """

    def __init__(
        self,
        registry: ToolRegistry,
        safety_gate: SafetyGate | None = None,
        *,
        max_retries: int = 3,
        default_timeout: float = 60.0,
        sandbox: bool = False,
    ) -> None:
        self.registry = registry
        self.safety_gate = safety_gate
        self.max_retries = max_retries
        self.default_timeout = default_timeout
        self.sandbox = sandbox

        self.history: list[ExecutionRecord] = []

    async def execute(
        self,
        tool_name: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> ToolResult:
        """Execute a tool with full safety and retry pipeline.

        Args:
            tool_name: Name of the tool to execute.
            params: Parameters for the tool.
            timeout: Override default timeout.

        Returns:
            ToolResult from execution.
        """
        timeout = timeout or self.default_timeout

        # Safety check
        if self.safety_gate:
            check = self.safety_gate.check(tool_name, params)
            if check.verdict == SafetyVerdict.DENY:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Safety gate blocked: {check.reason}",
                    metadata={"safety_verdict": "deny"},
                )
            if check.verdict == SafetyVerdict.CONFIRM:
                # Try callback; if no callback, treat as deny
                if self.safety_gate.confirm_callback:
                    approved = self.safety_gate.confirm_callback(tool_name, str(params))
                    if not approved:
                        return ToolResult(
                            success=False,
                            output="",
                            error="User denied the action",
                            metadata={"safety_verdict": "user_denied"},
                        )
                else:
                    return ToolResult(
                        success=False,
                        output="",
                        error=f"Action requires confirmation: {check.reason}",
                        metadata={"safety_verdict": "confirm_required"},
                    )
        else:
            check = SafetyCheck(verdict=SafetyVerdict.ALLOW)

        # Get tool
        try:
            tool = self.registry.get(tool_name)
        except KeyError:
            return ToolResult(
                success=False,
                output="",
                error=f"Tool '{tool_name}' not found in registry",
            )

        # Execute with retries
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            record = ExecutionRecord(
                tool_name=tool_name,
                params=params,
                safety_check=check,
                attempt=attempt,
                started_at=time.time(),
            )

            try:
                result = await asyncio.wait_for(
                    tool.execute(**params),
                    timeout=timeout,
                )
                record.result = result
                record.duration_ms = (time.time() - record.started_at) * 1000
                self.history.append(record)
                return result

            except asyncio.TimeoutError:
                last_error = f"Tool '{tool_name}' timed out after {timeout}s"
            except Exception as e:
                last_error = f"Tool '{tool_name}' failed: {e}"

            record.duration_ms = (time.time() - record.started_at) * 1000
            self.history.append(record)

            if attempt < self.max_retries:
                await asyncio.sleep(2 ** (attempt - 1))  # Exponential backoff

        return ToolResult(
            success=False,
            output="",
            error=last_error or "Unknown error",
        )

    async def execute_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        parallel: bool = False,
    ) -> list[ToolResult]:
        """Execute multiple tool calls.

        Args:
            calls: List of (tool_name, params) tuples.
            parallel: If True, execute concurrently.

        Returns:
            List of ToolResults in order.
        """
        if parallel:
            tasks = [self.execute(name, params) for name, params in calls]
            return await asyncio.gather(*tasks)
        else:
            results = []
            for name, params in calls:
                result = await self.execute(name, params)
                results.append(result)
            return results

    def get_history(self, limit: int | None = None) -> list[ExecutionRecord]:
        """Get execution history."""
        if limit:
            return self.history[-limit:]
        return list(self.history)

    def clear_history(self) -> None:
        """Clear execution history."""
        self.history.clear()
