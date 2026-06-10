"""Agent state machine for tracking execution lifecycle."""

from __future__ import annotations

from enum import Enum, auto
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


class AgentStatus(str, Enum):
    """Agent lifecycle status."""

    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"          # Waiting for user input / tool result
    ERROR = "error"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass
class StepRecord:
    """Record of a single agent loop step."""

    step_index: int
    thought: str | None = None
    action: str | None = None
    observation: str | None = None
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: str | None = None
    error: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "thought": self.thought,
            "action": self.action,
            "observation": self.observation,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "tool_output": self.tool_output,
            "error": self.error,
            "timestamp": self.timestamp,
        }


@dataclass
class AgentState:
    """Mutable state for an Agent instance during execution.

    Tracks the agent's status, progress, step history, and task context.
    """

    status: AgentStatus = AgentStatus.IDLE
    task: str | None = None
    current_step: int = 0
    steps: list[StepRecord] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None

    # ── lifecycle ────────────────────────────────────────────

    def start(self, task: str) -> None:
        """Transition to RUNNING state."""
        self.task = task
        self.status = AgentStatus.RUNNING
        self.current_step = 0
        self.steps = []
        self.errors = []
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.finished_at = None

    def record_step(self, step: StepRecord) -> None:
        """Record a completed step."""
        self.steps.append(step)
        self.current_step = len(self.steps)

    def finish(self) -> None:
        """Transition to FINISHED state."""
        self.status = AgentStatus.FINISHED
        self.finished_at = datetime.now(timezone.utc).isoformat()

    def cancel(self) -> None:
        """Transition to CANCELLED state."""
        self.status = AgentStatus.CANCELLED
        self.finished_at = datetime.now(timezone.utc).isoformat()

    def set_error(self, error: str) -> None:
        """Transition to ERROR state."""
        self.status = AgentStatus.ERROR
        self.errors.append(error)

    def set_waiting(self) -> None:
        """Transition to WAITING state."""
        self.status = AgentStatus.WAITING

    # ── queries ──────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        return self.status in (AgentStatus.RUNNING, AgentStatus.WAITING)

    @property
    def is_terminal(self) -> bool:
        return self.status in (AgentStatus.FINISHED, AgentStatus.CANCELLED, AgentStatus.ERROR)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def last_step(self) -> StepRecord | None:
        return self.steps[-1] if self.steps else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "task": self.task,
            "current_step": self.current_step,
            "step_count": self.step_count,
            "errors": self.errors,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "steps": [s.to_dict() for s in self.steps],
        }
