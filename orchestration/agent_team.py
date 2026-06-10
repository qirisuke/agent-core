"""Agent team management — role-based team composition and coordination."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TeamStatus(str, Enum):
    """Status of the agent team."""

    IDLE = "idle"
    WORKING = "working"
    BLOCKED = "blocked"
    FINISHED = "finished"


@dataclass
class AgentRole:
    """A role definition for an agent in a team.

    Attributes:
        name: Role name (e.g., "researcher", "coder", "reviewer").
        capabilities: What this role can do.
        responsibilities: What this role is responsible for.
    """

    name: str
    capabilities: list[str] = field(default_factory=list)
    responsibilities: list[str] = field(default_factory=list)


@dataclass
class TeamMember:
    """A member of an agent team.

    Attributes:
        name: Member name.
        role: The role this member fulfills.
        agent: The underlying agent instance (if wired).
        status: Current status.
    """

    name: str
    role: AgentRole
    agent: Any = None
    status: TeamStatus = TeamStatus.IDLE
    tasks_completed: int = 0


class AgentTeam:
    """Manages a team of agents with role-based task assignment.

    Usage:
        team = AgentTeam("code-review-squad")
        team.add_agent("reviewer", AgentRole("reviewer", ["code_review"]))
        team.assign_task("reviewer", "Review PR #42")
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._members: dict[str, TeamMember] = {}
        self.status = TeamStatus.IDLE

    def add_agent(
        self,
        name: str,
        role: AgentRole,
        agent: Any = None,
    ) -> TeamMember:
        """Add an agent to the team.

        Args:
            name: Unique member name.
            role: The role definition.
            agent: Optional underlying agent instance.

        Returns:
            The created TeamMember.
        """
        member = TeamMember(name=name, role=role, agent=agent)
        self._members[name] = member
        return member

    def remove_agent(self, name: str) -> bool:
        """Remove an agent from the team.

        Returns:
            True if removed, False if not found.
        """
        if name in self._members:
            del self._members[name]
            return True
        return False

    def get_agent(self, name: str) -> TeamMember:
        """Get a team member by name."""
        if name not in self._members:
            raise KeyError(f"Agent '{name}' not found in team '{self.name}'")
        return self._members[name]

    def list_agents(self) -> list[TeamMember]:
        """List all team members."""
        return list(self._members.values())

    def find_by_capability(self, capability: str) -> list[TeamMember]:
        """Find team members with a specific capability."""
        return [
            m for m in self._members.values()
            if capability in m.role.capabilities
        ]

    def find_by_status(self, status: TeamStatus) -> list[TeamMember]:
        """Find team members with a specific status."""
        return [m for m in self._members.values() if m.status == status]

    def get_available(self) -> list[TeamMember]:
        """Get idle team members available for assignment."""
        return self.find_by_status(TeamStatus.IDLE)

    def assign_task(self, member_name: str, task: str) -> bool:
        """Assign a task to a team member.

        Args:
            member_name: Name of the member.
            task: Task description.

        Returns:
            True if assignment succeeded.
        """
        try:
            member = self.get_agent(member_name)
            member.status = TeamStatus.WORKING
            return True
        except KeyError:
            return False

    def mark_completed(self, member_name: str) -> None:
        """Mark a member's current task as completed."""
        try:
            member = self.get_agent(member_name)
            member.status = TeamStatus.IDLE
            member.tasks_completed += 1
        except KeyError:
            pass

    def mark_blocked(self, member_name: str) -> None:
        """Mark a member as blocked."""
        try:
            member = self.get_agent(member_name)
            member.status = TeamStatus.BLOCKED
        except KeyError:
            pass

    # ── team status ─────────────────────────────────────────

    def update_team_status(self) -> TeamStatus:
        """Update overall team status based on member statuses."""
        statuses = {m.status for m in self._members.values()}

        if not statuses:
            self.status = TeamStatus.IDLE
        elif all(s == TeamStatus.FINISHED for s in statuses):
            self.status = TeamStatus.FINISHED
        elif all(s == TeamStatus.IDLE for s in statuses):
            self.status = TeamStatus.IDLE
        elif TeamStatus.WORKING in statuses:
            self.status = TeamStatus.WORKING
        else:
            self.status = TeamStatus.BLOCKED

        return self.status

    def summary(self) -> str:
        """Human-readable team summary."""
        lines = [f"Team: {self.name} [{self.status.value}]"]
        for member in self._members.values():
            icon = {
                TeamStatus.IDLE: "💤",
                TeamStatus.WORKING: "🔧",
                TeamStatus.BLOCKED: "🔒",
                TeamStatus.FINISHED: "✅",
            }.get(member.status, "❓")
            lines.append(
                f"  {icon} {member.name} ({member.role.name}) — "
                f"{member.tasks_completed} tasks completed"
            )
        return "\n".join(lines)

    @property
    def size(self) -> int:
        return len(self._members)
