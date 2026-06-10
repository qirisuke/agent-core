"""Task queue — priority-based task distribution with dependency tracking."""

from __future__ import annotations

import heapq
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskPriority(int, Enum):
    """Task priority levels."""

    LOW = 0
    NORMAL = 5
    HIGH = 10
    CRITICAL = 15


class TaskStatus(str, Enum):
    """Task lifecycle status."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class Task:
    """A task in the queue.

    Attributes:
        id: Unique task identifier.
        description: What needs to be done.
        priority: Task priority.
        status: Current status.
        dependencies: IDs of tasks that must complete first.
        assigned_agent: Which agent is working on it.
        result: Task output when completed.
        created_at: Creation order for FIFO tie-breaking.
    """

    description: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    dependencies: list[str] = field(default_factory=list)
    assigned_agent: str | None = None
    result: str | None = None
    _created_at: int = field(default_factory=lambda: id(Task))

    # For heapq ordering (higher priority first, then FIFO)
    def __lt__(self, other: "Task") -> bool:
        if self.priority != other.priority:
            return self.priority > other.priority  # Higher priority first
        return self._created_at < other._created_at  # FIFO


class TaskQueue:
    """Priority task queue with dependency tracking.

    Supports:
    - Priority-based ordering
    - Dependency resolution (task blocked until deps complete)
    - Agent assignment
    - Status tracking

    Usage:
        queue = TaskQueue()
        queue.enqueue(Task("Read the data file", priority=TaskPriority.HIGH))
        task = queue.dequeue()  # Gets highest priority ready task
    """

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._ready_queue: list[Task] = []
        self._completed_ids: set[str] = set()

    def enqueue(self, task: Task) -> None:
        """Add a task to the queue.

        Args:
            task: The task to enqueue.
        """
        self._tasks[task.id] = task
        self._update_ready(task)

    def enqueue_batch(self, tasks: list[Task]) -> None:
        """Add multiple tasks."""
        for task in tasks:
            self.enqueue(task)

    def dequeue(self) -> Task | None:
        """Get the highest priority ready task.

        Returns:
            A ready Task, or None if no tasks are ready.
        """
        # Rebuild ready queue if needed
        if not self._ready_queue:
            self._rebuild_ready()

        while self._ready_queue:
            task = heapq.heappop(self._ready_queue)
            if task.status == TaskStatus.PENDING:
                task.status = TaskStatus.IN_PROGRESS
                return task

        return None

    def complete(self, task_id: str, result: str | None = None) -> bool:
        """Mark a task as completed.

        Args:
            task_id: The task to complete.
            result: Optional task output.

        Returns:
            True if the task was found and completed.
        """
        if task_id not in self._tasks:
            return False

        task = self._tasks[task_id]
        task.status = TaskStatus.COMPLETED
        task.result = result
        self._completed_ids.add(task_id)

        # Unblock dependent tasks
        self._unblock_dependents(task_id)
        return True

    def fail(self, task_id: str, error: str) -> bool:
        """Mark a task as failed.

        Args:
            task_id: The task ID.
            error: Error description.

        Returns:
            True if found.
        """
        if task_id not in self._tasks:
            return False
        task = self._tasks[task_id]
        task.status = TaskStatus.FAILED
        task.result = error
        return True

    def assign(self, task_id: str, agent_name: str) -> bool:
        """Assign a task to an agent.

        Args:
            task_id: Task to assign.
            agent_name: Agent name.

        Returns:
            True if assignment succeeded.
        """
        if task_id not in self._tasks:
            return False
        self._tasks[task_id].assigned_agent = agent_name
        return True

    # ── queries ────────────────────────────────────────────

    def get_task(self, task_id: str) -> Task | None:
        """Get a task by ID."""
        return self._tasks.get(task_id)

    def get_ready(self) -> list[Task]:
        """Get all ready (unblocked, pending) tasks."""
        return [
            t for t in self._tasks.values()
            if t.status == TaskStatus.PENDING and self._deps_satisfied(t)
        ]

    def get_by_status(self, status: TaskStatus) -> list[Task]:
        """Get tasks by status."""
        return [t for t in self._tasks.values() if t.status == status]

    def get_by_agent(self, agent_name: str) -> list[Task]:
        """Get tasks assigned to an agent."""
        return [t for t in self._tasks.values() if t.assigned_agent == agent_name]

    def is_complete(self) -> bool:
        """Check if all tasks are in a terminal state."""
        if not self._tasks:
            return True
        return all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
            for t in self._tasks.values()
        )

    def progress(self) -> dict[str, int]:
        """Get progress statistics."""
        total = len(self._tasks)
        completed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.FAILED)
        in_progress = sum(1 for t in self._tasks.values() if t.status == TaskStatus.IN_PROGRESS)
        pending = sum(1 for t in self._tasks.values() if t.status == TaskStatus.PENDING)
        blocked = sum(1 for t in self._tasks.values() if t.status == TaskStatus.BLOCKED)

        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "in_progress": in_progress,
            "pending": pending,
            "blocked": blocked,
        }

    def summary(self) -> str:
        """Human-readable queue summary."""
        prog = self.progress()
        lines = [
            f"Task Queue: {prog['completed']}/{prog['total']} done "
            f"({prog['failed']} failed, {prog['in_progress']} active)"
        ]
        for task in sorted(
            self._tasks.values(),
            key=lambda t: (t.status != TaskStatus.IN_PROGRESS, -t.priority),
        ):
            icon = {
                TaskStatus.PENDING: "⏳",
                TaskStatus.IN_PROGRESS: "🔄",
                TaskStatus.COMPLETED: "✅",
                TaskStatus.FAILED: "❌",
                TaskStatus.BLOCKED: "🔒",
            }.get(task.status, "❓")
            lines.append(f"  {icon} [{task.priority.name}] {task.description[:80]}")
        return "\n".join(lines)

    def count(self) -> int:
        return len(self._tasks)

    def clear(self) -> None:
        """Remove all tasks."""
        self._tasks.clear()
        self._ready_queue.clear()
        self._completed_ids.clear()

    # ── internal ──────────────────────────────────────────────

    def _deps_satisfied(self, task: Task) -> bool:
        """Check if all dependencies of a task are satisfied."""
        return all(dep in self._completed_ids for dep in task.dependencies)

    def _update_ready(self, task: Task) -> None:
        """Mark task as ready if dependencies are satisfied."""
        if task.status == TaskStatus.PENDING and self._deps_satisfied(task):
            heapq.heappush(self._ready_queue, task)
        elif not self._deps_satisfied(task) and task.status == TaskStatus.PENDING:
            task.status = TaskStatus.BLOCKED

    def _rebuild_ready(self) -> None:
        """Rebuild the ready queue."""
        self._ready_queue = []
        for task in self._tasks.values():
            if task.status == TaskStatus.PENDING and self._deps_satisfied(task):
                heapq.heappush(self._ready_queue, task)

    def _unblock_dependents(self, completed_id: str) -> None:
        """Check and unblock tasks that depended on the completed task."""
        for task in self._tasks.values():
            if task.status == TaskStatus.BLOCKED and completed_id in task.dependencies:
                if self._deps_satisfied(task):
                    task.status = TaskStatus.PENDING
                    heapq.heappush(self._ready_queue, task)
