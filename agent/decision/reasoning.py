"""Multi-strategy reasoning engine — ReAct, Plan-Execute, Tree-of-Thought, Reflexion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from agent.core.agent_config import ReasoningStrategy


@dataclass
class ReasoningOutput:
    """Output from a reasoning step.

    Attributes:
        thought: The agent's internal reasoning.
        action: The chosen action description.
        tool_name: Tool to call, if any.
        tool_params: Parameters for the tool call.
        is_finished: Whether the agent considers the task complete.
        final_answer: The final answer if finished.
        reflection: Self-critique (used by Reflexion).
    """

    thought: str = ""
    action: str = ""
    tool_name: str | None = None
    tool_params: dict[str, Any] = field(default_factory=dict)
    is_finished: bool = False
    final_answer: str = ""
    reflection: str = ""


class ReasoningEngine(ABC):
    """Abstract base for reasoning strategies."""

    @abstractmethod
    async def reason(
        self,
        context: list[dict[str, Any]],
        llm_client: Any,
        tools: list[dict[str, Any]] | None = None,
        *,
        task: str = "",
        previous_steps: list[dict[str, Any]] | None = None,
    ) -> ReasoningOutput:
        """Generate the next reasoning step.

        Args:
            context: Current message context.
            llm_client: LLM client for completion.
            tools: Available tool schemas.
            task: The original task description.
            previous_steps: Records of previous steps.

        Returns:
            ReasoningOutput with thought, action, and tool selection.
        """
        ...


class ReActEngine(ReasoningEngine):
    """ReAct (Reasoning + Acting) strategy.

    Alternates between thinking and acting:
    Thought → Action → Observation → Thought → Action → ...

    Best for: interactive tasks, tool use, exploration.
    Reference: Yao et al., 2022
    """

    REACT_SYSTEM_PROMPT = """You are an AI Agent using the ReAct (Reasoning + Acting) approach.

For each step, follow this format:
1. **Thought**: Analyze the situation, decide what to do next
2. **Action**: Choose a tool to call OR provide final answer

When you have enough information, provide your final answer clearly."""

    async def reason(
        self,
        context: list[dict[str, Any]],
        llm_client: Any,
        tools: list[dict[str, Any]] | None = None,
        *,
        task: str = "",
        previous_steps: list[dict[str, Any]] | None = None,
    ) -> ReasoningOutput:
        try:
            response = await llm_client.complete(context, tools=tools)
        except Exception as e:
            return ReasoningOutput(
                thought=f"Error during reasoning: {e}",
                is_finished=True,
                final_answer=f"I encountered an error: {e}",
            )

        # Parse tool calls
        if response.tool_calls:
            tc = response.tool_calls[0]
            func = tc.get("function", {})
            return ReasoningOutput(
                thought=response.content or "",
                action=f"Calling {func.get('name', 'unknown')}",
                tool_name=func.get("name"),
                tool_params=_parse_tool_args(func.get("arguments", "{}")),
            )

        # No tool calls → might be finished
        return ReasoningOutput(
            thought=response.content or "",
            action="Respond to user",
            is_finished=True,
            final_answer=response.content or "",
        )


class PlanExecuteEngine(ReasoningEngine):
    """Plan-Execute strategy.

    1. Generate a step-by-step plan
    2. Execute each step sequentially
    3. Verify results after each step

    Best for: complex multi-step tasks.
    """

    PLAN_SYSTEM_PROMPT = """You are an AI Agent using a Plan-Execute approach.

First, create a step-by-step plan to solve the task.
Then execute each step, marking progress as you go.
If a step fails, adjust the plan and continue.

Format:
**Plan:**
1. [Step description]
2. [Step description]
...

**Execution:**
Step 1: [Execute and observe]"""

    async def reason(
        self,
        context: list[dict[str, Any]],
        llm_client: Any,
        tools: list[dict[str, Any]] | None = None,
        *,
        task: str = "",
        previous_steps: list[dict[str, Any]] | None = None,
    ) -> ReasoningOutput:
        # On first call or if no steps yet, ask for planning
        try:
            response = await llm_client.complete(context, tools=tools)
        except Exception as e:
            return ReasoningOutput(
                thought=f"Error: {e}",
                is_finished=True,
                final_answer=f"Error: {e}",
            )

        if response.tool_calls:
            tc = response.tool_calls[0]
            func = tc.get("function", {})
            return ReasoningOutput(
                thought=response.content or "",
                action=f"Execute: {func.get('name')}",
                tool_name=func.get("name"),
                tool_params=_parse_tool_args(func.get("arguments", "{}")),
            )

        return ReasoningOutput(
            thought=response.content or "",
            action="Task completed",
            is_finished=True,
            final_answer=response.content or "",
        )


class TreeOfThoughtEngine(ReasoningEngine):
    """Tree-of-Thought strategy.

    Explores multiple reasoning paths, evaluates each, and selects the best.

    Best for: problems with multiple possible approaches, creative tasks.
    Reference: Yao et al., 2023
    """

    def __init__(self, num_branches: int = 3, max_depth: int = 3) -> None:
        self.num_branches = num_branches
        self.max_depth = max_depth
        self._branches: list[list[dict[str, Any]]] = []

    async def reason(
        self,
        context: list[dict[str, Any]],
        llm_client: Any,
        tools: list[dict[str, Any]] | None = None,
        *,
        task: str = "",
        previous_steps: list[dict[str, Any]] | None = None,
    ) -> ReasoningOutput:
        # Generate multiple thought branches
        thoughts: list[str] = []
        for i in range(self.num_branches):
            try:
                branch_prompt = context + [{
                    "role": "user",
                    "content": f"Generate a different approach (path {i + 1}) for: {task}",
                }]
                response = await llm_client.complete(branch_prompt)
                if response.content:
                    thoughts.append(response.content)
            except Exception:
                pass

        if not thoughts:
            return ReasoningOutput(
                thought="Unable to generate reasoning paths",
                is_finished=True,
                final_answer="I couldn't determine the best approach.",
            )

        # Evaluate and select best thought
        eval_prompt = context + [{
            "role": "user",
            "content": (
                f"Evaluate these approaches for '{task}' and pick the best one "
                f"(respond with just the best approach):\n\n"
                + "\n---\n".join(f"Path {i+1}: {t}" for i, t in enumerate(thoughts))
            ),
        }]
        try:
            eval_response = await llm_client.complete(eval_prompt)
            best = eval_response.content or thoughts[0]
        except Exception:
            best = thoughts[0]

        # Now use the selected approach to decide next action
        final_context = context + [{
            "role": "user",
            "content": f"Based on this approach: {best}\n\nWhat is the next action? Execute it or provide the final answer.",
        }]

        try:
            response = await llm_client.complete(final_context, tools=tools)
        except Exception as e:
            return ReasoningOutput(
                thought=str(e), is_finished=True, final_answer=str(e)
            )

        if response.tool_calls:
            tc = response.tool_calls[0]
            func = tc.get("function", {})
            return ReasoningOutput(
                thought=best,
                action=f"Calling {func.get('name')}",
                tool_name=func.get("name"),
                tool_params=_parse_tool_args(func.get("arguments", "{}")),
            )

        return ReasoningOutput(
            thought=best,
            action="Respond with answer",
            is_finished=True,
            final_answer=response.content or "",
        )


class ReflexionEngine(ReasoningEngine):
    """Reflexion strategy — self-critique and improvement.

    1. Act
    2. Observe result
    3. Reflect on what went well/badly
    4. Improve and retry

    Best for: tasks requiring quality improvement, code generation.
    Reference: Shinn et al., 2023
    """

    REFLEXION_PROMPT = """Reflect on your previous action. What went well? What could be improved?
Use this reflection to guide your next action."""

    async def reason(
        self,
        context: list[dict[str, Any]],
        llm_client: Any,
        tools: list[dict[str, Any]] | None = None,
        *,
        task: str = "",
        previous_steps: list[dict[str, Any]] | None = None,
    ) -> ReasoningOutput:
        # If we have previous steps, ask for reflection first
        if previous_steps:
            reflection_context = context + [{
                "role": "user",
                "content": self.REFLEXION_PROMPT,
            }]
            try:
                reflection_resp = await llm_client.complete(reflection_context)
                reflection = reflection_resp.content or ""
            except Exception:
                reflection = ""

            # Add reflection to context
            context = context + [{
                "role": "assistant",
                "content": f"[Self-Reflection] {reflection}",
            }]

        try:
            response = await llm_client.complete(context, tools=tools)
        except Exception as e:
            return ReasoningOutput(
                thought=str(e), is_finished=True, final_answer=str(e)
            )

        reflection = previous_steps[-1].get("reflection", "") if previous_steps else ""

        if response.tool_calls:
            tc = response.tool_calls[0]
            func = tc.get("function", {})
            return ReasoningOutput(
                thought=response.content or "",
                action=f"Calling {func.get('name')}",
                tool_name=func.get("name"),
                tool_params=_parse_tool_args(func.get("arguments", "{}")),
                reflection=reflection,
            )

        return ReasoningOutput(
            thought=response.content or "",
            action="Final response",
            is_finished=True,
            final_answer=response.content or "",
            reflection=reflection,
        )


# ── Factory ──────────────────────────────────────────────────

def create_reasoning_engine(strategy: ReasoningStrategy) -> ReasoningEngine:
    """Factory function to create a reasoning engine by strategy.

    Args:
        strategy: The reasoning strategy to use.

    Returns:
        A ReasoningEngine instance.

    Raises:
        ValueError: If strategy is unknown.
    """
    engines = {
        ReasoningStrategy.REACT: ReActEngine,
        ReasoningStrategy.PLAN_EXECUTE: PlanExecuteEngine,
        ReasoningStrategy.TREE_OF_THOUGHT: TreeOfThoughtEngine,
        ReasoningStrategy.REFLEXION: ReflexionEngine,
    }

    engine_cls = engines.get(strategy)
    if engine_cls is None:
        raise ValueError(f"Unknown reasoning strategy: {strategy}")

    return engine_cls()


# ── Helpers ───────────────────────────────────────────────────

def _parse_tool_args(args_str: str) -> dict[str, Any]:
    """Parse tool arguments from JSON string."""
    import json

    if not args_str:
        return {}
    try:
        return json.loads(args_str)
    except json.JSONDecodeError:
        return {"raw_args": args_str}
