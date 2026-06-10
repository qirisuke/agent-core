"""Task decomposition and planning — break complex tasks into executable steps."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepStatus(str, Enum):
    """Status of a plan step."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"  # Waiting on dependencies


@dataclass
class PlanStep:
    """A single step in an execution plan.

    Attributes:
        id: Unique step identifier.
        description: What this step does.
        status: Current execution status.
        dependencies: IDs of steps that must complete before this one.
        result: Output from executing this step.
        tool_name: Tool used (if any).
        assigned_agent: Agent assigned (for multi-agent).
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    description: str = ""
    status: StepStatus = StepStatus.PENDING
    dependencies: list[str] = field(default_factory=list)
    result: str | None = None
    tool_name: str | None = None
    assigned_agent: str | None = None

    @property
    def is_ready(self) -> bool:
        """Check if this step is ready to execute (dependencies satisfied)."""
        return self.status == StepStatus.PENDING

    @property
    def is_terminal(self) -> bool:
        """Check if this step is in a terminal state."""
        return self.status in (
            StepStatus.COMPLETED,
            StepStatus.FAILED,
            StepStatus.SKIPPED,
        )


@dataclass
class Plan:
    """An execution plan with ordered steps and dependency tracking.

    Attributes:
        id: Unique plan identifier.
        task: The original task description.
        steps: Ordered list of plan steps.
        metadata: Additional plan metadata.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task: str = ""
    steps: list[PlanStep] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── step management ────────────────────────────────────

    def add_step(
        self,
        description: str,
        dependencies: list[str] | None = None,
        tool_name: str | None = None,
    ) -> PlanStep:
        """Add a step to the plan.

        Args:
            description: What the step does.
            dependencies: IDs of steps this depends on.
            tool_name: Expected tool for this step.

        Returns:
            The created PlanStep.
        """
        step = PlanStep(
            description=description,
            dependencies=dependencies or [],
            tool_name=tool_name,
        )
        self.steps.append(step)
        return step

    def get_ready_steps(self) -> list[PlanStep]:
        """Get steps that are ready to execute (no unsatisfied dependencies)."""
        completed_ids = {
            s.id for s in self.steps if s.status == StepStatus.COMPLETED
        }
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            if all(dep in completed_ids for dep in step.dependencies):
                ready.append(step)
        return ready

    def get_next_step(self) -> PlanStep | None:
        """Get the next ready step, or None if all done/blocked."""
        ready = self.get_ready_steps()
        return ready[0] if ready else None

    def mark_completed(self, step_id: str, result: str | None = None) -> None:
        """Mark a step as completed."""
        for step in self.steps:
            if step.id == step_id:
                step.status = StepStatus.COMPLETED
                step.result = result
                return

    def mark_failed(self, step_id: str, error: str) -> None:
        """Mark a step as failed."""
        for step in self.steps:
            if step.id == step_id:
                step.status = StepStatus.FAILED
                step.result = error
                return

    def mark_in_progress(self, step_id: str) -> None:
        """Mark a step as in progress."""
        for step in self.steps:
            if step.id == step_id:
                step.status = StepStatus.IN_PROGRESS
                return

    # ── queries ────────────────────────────────────────────

    @property
    def is_complete(self) -> bool:
        """Check if all steps are in a terminal state."""
        return all(s.is_terminal for s in self.steps) if self.steps else False

    @property
    def is_successful(self) -> bool:
        """Check if all steps completed successfully."""
        return all(s.status == StepStatus.COMPLETED for s in self.steps) if self.steps else False

    @property
    def completed_count(self) -> int:
        return sum(1 for s in self.steps if s.status == StepStatus.COMPLETED)

    @property
    def failed_count(self) -> int:
        return sum(1 for s in self.steps if s.status == StepStatus.FAILED)

    @property
    def progress(self) -> float:
        """Progress as fraction 0.0-1.0."""
        if not self.steps:
            return 0.0
        terminal = self.completed_count + self.failed_count
        return terminal / len(self.steps)

    def summary(self) -> str:
        """Human-readable plan summary."""
        lines = [f"Plan: {self.task}", f"Progress: {self.progress:.0%}"]
        for i, step in enumerate(self.steps):
            status_icon = {
                StepStatus.PENDING: "⏳",
                StepStatus.IN_PROGRESS: "🔄",
                StepStatus.COMPLETED: "✅",
                StepStatus.FAILED: "❌",
                StepStatus.SKIPPED: "⏭️",
                StepStatus.BLOCKED: "🔒",
            }.get(step.status, "❓")
            lines.append(f"  {status_icon} Step {i + 1}: {step.description}")
        return "\n".join(lines)


class Planner:
    """Plans and manages task execution.

    Decomposes high-level tasks into ordered, dependency-aware steps.

    Usage:
        planner = Planner()
        plan = await planner.decompose("Build a web app", llm_client)
        while not plan.is_complete:
            step = plan.get_next_step()
            # ... execute step ...
            plan.mark_completed(step.id)
    """

    async def decompose(
        self,
        task: str,
        llm_client: Any,
        *,
        max_steps: int = 10,
    ) -> Plan:
        """Decompose a task into a structured plan using the LLM.

        Args:
            task: The high-level task description.
            llm_client: LLM client for generating the plan.
            max_steps: Maximum number of steps to generate.

        Returns:
            A Plan with ordered steps.
        """
        prompt = [
            {
                "role": "system",
                "content": (
                    "Break down the task into a numbered list of concrete, "
                    "executable steps. Each step should be specific and actionable. "
                    f"Maximum {max_steps} steps. Output ONLY the numbered list."
                ),
            },
            {"role": "user", "content": f"Task: {task}\n\nSteps:"},
        ]

        try:
            response = await llm_client.complete(prompt)
            steps_text = response.content
        except Exception:
            # Fallback: single-step plan
            return Plan(
                task=task,
                steps=[PlanStep(description=task)],
            )

        # Parse steps from the response
        plan = Plan(task=task)
        import re

        # Match numbered/bulleted steps
        step_pattern = r'(?:^|\n)\s*(?:\d+[\.\)]\s*|[-*]\s+)(.+?)(?=\n\s*(?:\d+[\.\)]|[-*])|\Z)'
        matches = re.findall(step_pattern, steps_text, re.DOTALL)

        if not matches:
            # Try line-by-line
            lines = [l.strip() for l in steps_text.split("\n") if l.strip()]
            matches = [l.lstrip("0123456789.)-* ") for l in lines]

        for desc in matches[:max_steps]:
            desc = desc.strip()
            if desc:
                plan.add_step(description=desc)

        if not plan.steps:
            plan.add_step(description=task)

        return plan

    def create_manual_plan(self, task: str, steps: list[str]) -> Plan:
        """Create a plan from a manual list of steps.

        Args:
            task: Task description.
            steps: List of step descriptions.

        Returns:
            Plan instance.
        """
        plan = Plan(task=task)
        for desc in steps:
            plan.add_step(description=desc)
        return plan
