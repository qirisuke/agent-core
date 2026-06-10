"""Observation collection — gather, filter, and aggregate environment observations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ObservationType(str, Enum):
    """Type of observation."""

    TOOL_RESULT = "tool_result"
    ENVIRONMENT_CHANGE = "environment_change"
    USER_FEEDBACK = "user_feedback"
    SYSTEM_EVENT = "system_event"
    ERROR = "error"


@dataclass
class Observation:
    """A single observation from the agent's environment.

    Attributes:
        type: What kind of observation.
        content: The observation content.
        source: Where it came from (tool name, system, user).
        timestamp: When it was observed.
        metadata: Additional context.
    """

    type: ObservationType
    content: str
    source: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class ObservationCollector:
    """Collects and manages observations during agent execution.

    Provides filtering, aggregation, and pattern detection over observations.

    Usage:
        collector = ObservationCollector()
        collector.record(Observation(
            type=ObservationType.TOOL_RESULT,
            content="File read successfully",
            source="read_file",
        ))
    """

    def __init__(self, max_history: int = 1000) -> None:
        self.max_history = max_history
        self._observations: list[Observation] = []

    def record(self, observation: Observation) -> None:
        """Record an observation."""
        self._observations.append(observation)
        # Trim if over capacity
        if len(self._observations) > self.max_history:
            self._observations = self._observations[-self.max_history:]

    def record_tool_result(
        self,
        tool_name: str,
        result: str,
        success: bool,
        **metadata: Any,
    ) -> Observation:
        """Convenience method to record a tool result observation."""
        obs = Observation(
            type=ObservationType.TOOL_RESULT,
            content=result,
            source=tool_name,
            metadata={"success": success, **metadata},
        )
        self.record(obs)
        return obs

    def record_error(
        self,
        error: str,
        source: str = "system",
    ) -> Observation:
        """Record an error observation."""
        obs = Observation(
            type=ObservationType.ERROR,
            content=error,
            source=source,
        )
        self.record(obs)
        return obs

    # ── queries ────────────────────────────────────────────

    def get_recent(self, n: int = 10) -> list[Observation]:
        """Get the N most recent observations."""
        return self._observations[-n:]

    def get_by_type(self, obs_type: ObservationType) -> list[Observation]:
        """Get all observations of a given type."""
        return [o for o in self._observations if o.type == obs_type]

    def get_by_source(self, source: str) -> list[Observation]:
        """Get all observations from a given source."""
        return [o for o in self._observations if o.source == source]

    def get_errors(self) -> list[Observation]:
        """Get all error observations."""
        return self.get_by_type(ObservationType.ERROR)

    def get_success_rate(self) -> float:
        """Calculate tool execution success rate."""
        tool_results = self.get_by_type(ObservationType.TOOL_RESULT)
        if not tool_results:
            return 1.0
        successful = sum(
            1 for o in tool_results if o.metadata.get("success", False)
        )
        return successful / len(tool_results)

    # ── aggregation ────────────────────────────────────────

    def summarize(self, last_n: int = 20) -> str:
        """Generate a human-readable summary of recent observations."""
        recent = self.get_recent(last_n)
        if not recent:
            return "No observations recorded."

        lines = []
        error_count = 0
        tool_count = 0

        for obs in recent:
            if obs.type == ObservationType.ERROR:
                error_count += 1
                lines.append(f"  ❌ [{obs.source}] {obs.content[:100]}")
            elif obs.type == ObservationType.TOOL_RESULT:
                tool_count += 1
                status = "✅" if obs.metadata.get("success") else "❌"
                lines.append(f"  {status} [{obs.source}] {obs.content[:100]}")

        summary = f"Observations: {len(recent)} recent"
        if tool_count:
            summary += f" | {tool_count} tool calls"
        if error_count:
            summary += f" | {error_count} errors"
        summary += "\n" + "\n".join(lines[:10])

        return summary

    def count(self) -> int:
        """Total observation count."""
        return len(self._observations)

    def clear(self) -> None:
        """Clear all observations."""
        self._observations.clear()
