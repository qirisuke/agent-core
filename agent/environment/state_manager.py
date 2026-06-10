"""Agent state manager — track, snapshot, and restore agent state."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StateSnapshot:
    """A point-in-time snapshot of agent state.

    Used for checkpoint/restore functionality.
    """

    data: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    description: str = ""


class StateManager:
    """Manages mutable state for an agent during execution.

    Provides:
    - Key-value state storage
    - Checkpoint snapshots for rollback
    - Task progress tracking
    - Environment variable management

    Usage:
        sm = StateManager()
        sm.set("current_file", "/tmp/test.txt")
        sm.snapshot("before risky operation")
        # ... do risky operation ...
        sm.restore()  # rollback if needed
    """

    def __init__(self, initial_state: dict[str, Any] | None = None) -> None:
        self._state: dict[str, Any] = initial_state or {}
        self._snapshots: list[StateSnapshot] = []
        self._task_progress: dict[str, Any] = {}
        self._env_vars: dict[str, str] = {}

    # ── key-value operations ───────────────────────────────

    def set(self, key: str, value: Any) -> None:
        """Set a state value."""
        self._state[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get a state value."""
        return self._state.get(key, default)

    def delete(self, key: str) -> bool:
        """Delete a state key.

        Returns:
            True if the key existed.
        """
        return self._state.pop(key, None) is not None

    def has(self, key: str) -> bool:
        """Check if a key exists."""
        return key in self._state

    def get_all(self) -> dict[str, Any]:
        """Get all state as a dict (shallow copy)."""
        return dict(self._state)

    # ── snapshot / rollback ─────────────────────────────────

    def snapshot(self, description: str = "") -> StateSnapshot:
        """Create a checkpoint snapshot of current state.

        Args:
            description: Human-readable description of when/why.

        Returns:
            The created snapshot.
        """
        snap = StateSnapshot(
            data=copy.deepcopy(self._state),
            description=description,
        )
        self._snapshots.append(snap)
        return snap

    def restore(self, snapshot_index: int = -1) -> bool:
        """Restore state from a snapshot.

        Args:
            snapshot_index: Index of snapshot to restore (-1 = most recent).

        Returns:
            True if restore succeeded.
        """
        if not self._snapshots:
            return False

        snap = self._snapshots[snapshot_index]
        self._state = copy.deepcopy(snap.data)
        return True

    def pop_snapshot(self) -> StateSnapshot | None:
        """Remove and return the most recent snapshot."""
        return self._snapshots.pop() if self._snapshots else None

    def clear_snapshots(self) -> None:
        """Remove all snapshots."""
        self._snapshots.clear()

    @property
    def snapshot_count(self) -> int:
        return len(self._snapshots)

    # ── task progress ───────────────────────────────────────

    def set_task(self, task_id: str, description: str) -> None:
        """Start tracking a task."""
        self._task_progress[task_id] = {
            "description": description,
            "status": "in_progress",
            "started_at": time.time(),
            "steps_completed": 0,
            "steps_total": 0,
        }

    def update_task(self, task_id: str, **kwargs: Any) -> None:
        """Update task progress fields."""
        if task_id in self._task_progress:
            self._task_progress[task_id].update(kwargs)

    def complete_task(self, task_id: str) -> None:
        """Mark a task as completed."""
        if task_id in self._task_progress:
            self._task_progress[task_id]["status"] = "completed"
            self._task_progress[task_id]["completed_at"] = time.time()

    def fail_task(self, task_id: str, error: str) -> None:
        """Mark a task as failed."""
        if task_id in self._task_progress:
            self._task_progress[task_id]["status"] = "failed"
            self._task_progress[task_id]["error"] = error

    def get_task_progress(self, task_id: str) -> dict[str, Any] | None:
        """Get progress for a specific task."""
        return self._task_progress.get(task_id)

    # ── environment variables ───────────────────────────────

    def set_env(self, key: str, value: str) -> None:
        """Set an environment variable for tool execution context."""
        self._env_vars[key] = value

    def get_env(self, key: str, default: str = "") -> str:
        """Get an environment variable."""
        return self._env_vars.get(key, default)

    def get_all_env(self) -> dict[str, str]:
        """Get all managed environment variables."""
        return dict(self._env_vars)

    # ── reset ───────────────────────────────────────────────

    def reset(self) -> None:
        """Reset all state, snapshots, and progress."""
        self._state.clear()
        self._snapshots.clear()
        self._task_progress.clear()
        self._env_vars.clear()
