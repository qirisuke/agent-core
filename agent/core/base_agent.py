"""Base agent class — the central orchestrator tying together all five modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from agent.core.agent_config import AgentConfig
from agent.core.agent_state import AgentState, AgentStatus, StepRecord

if TYPE_CHECKING:
    from agent.perception.input_parser import InputParser
    from agent.perception.context_builder import ContextBuilder
    from agent.memory.memory_manager import MemoryManager
    from agent.decision.reasoning import ReasoningEngine
    from agent.decision.safety_gate import SafetyGate
    from agent.action.tool_registry import ToolRegistry
    from agent.environment.state_manager import StateManager
    from agent.environment.feedback_loop import FeedbackLoop


class BaseAgent(ABC):
    """Abstract base for all Agent implementations.

    Composes the five core modules:
    - Perception: parse input, build context, manage tokens
    - Memory: working / episodic / semantic memory
    - Decision: reasoning, planning, tool selection, safety
    - Action: tool registry, execution, sandbox
    - Environment: state, feedback, observation
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.state = AgentState()

        # Sub-modules — set by subclass or factory
        self.perception: InputParser | None = None
        self.context_builder: ContextBuilder | None = None
        self.memory: MemoryManager | None = None
        self.reasoning: ReasoningEngine | None = None
        self.safety_gate: SafetyGate | None = None
        self.tool_registry: ToolRegistry | None = None
        self.state_manager: StateManager | None = None
        self.feedback_loop: FeedbackLoop | None = None

    # ── lifecycle ──────────────────────────────────────────────

    @abstractmethod
    async def run(self, task: str) -> str:
        """Execute the agent loop for a given task.

        Args:
            task: The user's task description.

        Returns:
            The agent's final response.
        """
        ...

    async def step(self) -> StepRecord:
        """Execute a single step of the agent loop (perception → decision → action → observation).

        Subclasses should implement the detailed logic.
        """
        raise NotImplementedError("Subclasses must implement step()")

    # ── module wiring ──────────────────────────────────────────

    def wire_perception(self, parser: "InputParser", builder: "ContextBuilder") -> None:
        """Wire the perception module components."""
        self.perception = parser
        self.context_builder = builder

    def wire_memory(self, memory: "MemoryManager") -> None:
        """Wire the memory module."""
        self.memory = memory

    def wire_decision(self, reasoning: "ReasoningEngine", safety: "SafetyGate") -> None:
        """Wire the decision module components."""
        self.reasoning = reasoning
        self.safety_gate = safety

    def wire_action(self, registry: "ToolRegistry") -> None:
        """Wire the action module."""
        self.tool_registry = registry

    def wire_environment(
        self, state_mgr: "StateManager", feedback: "FeedbackLoop"
    ) -> None:
        """Wire the environment module components."""
        self.state_manager = state_mgr
        self.feedback_loop = feedback

    # ── helpers ─────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        """Check if all required modules are wired."""
        return all([
            self.perception is not None,
            self.context_builder is not None,
            self.memory is not None,
            self.reasoning is not None,
            self.safety_gate is not None,
            self.tool_registry is not None,
            self.state_manager is not None,
            self.feedback_loop is not None,
        ])

    def status_summary(self) -> str:
        """Return a human-readable status summary."""
        return (
            f"Agent status={self.state.status.value} step={self.state.current_step} "
            f"task={self.state.task[:60] if self.state.task else 'N/A'}"
        )
