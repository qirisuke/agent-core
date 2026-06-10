"""Agent Loop — the central execution engine: Perception → Memory → Decision → Action → Environment."""

from __future__ import annotations

from typing import Any

from agent.core.agent_config import AgentConfig
from agent.core.agent_state import AgentState, AgentStatus, StepRecord
from agent.core.base_agent import BaseAgent

from agent.perception.input_parser import InputParser, ParsedInput
from agent.perception.context_builder import ContextBuilder
from agent.perception.token_manager import TokenManager

from agent.memory.memory_manager import MemoryManager

from agent.decision.reasoning import (
    create_reasoning_engine,
    ReasoningEngine,
    ReasoningOutput,
)
from agent.decision.safety_gate import SafetyGate, SafetyVerdict
from agent.decision.planner import Planner

from agent.action.tool_registry import ToolRegistry
from agent.action.tool_executor import ToolExecutor

from agent.environment.state_manager import StateManager
from agent.environment.feedback_loop import FeedbackLoop
from agent.environment.observation import ObservationCollector, ObservationType

from llm.llm_client import LLMClient, create_llm_client
from llm.prompt_manager import PromptManager
from utils.logging import AgentLogger


class AgentLoop(BaseAgent):
    """Full agent loop implementation.

    This is the primary Agent implementation that orchestrates all five modules
    through the Perception → Memory → Decision → Action → Environment cycle.

    Usage:
        # Create with defaults
        agent = AgentLoop(AgentConfig(model="claude-sonnet-4-6"))

        # Or build manually (for custom components)
        agent = AgentLoop.builder() \\
            .with_model("claude-sonnet-4-6") \\
            .with_tools(["read_file", "shell", "web_search"]) \\
            .build()

        result = await agent.run("Analyze the test coverage of this project")
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(config)

        # ── Initialize all submodules ────────────────────────
        self.logger = AgentLogger("agent-loop")

        # LLM
        self.llm_client = create_llm_client(self.config)
        self.prompt_manager = PromptManager()

        # Perception
        self.input_parser = InputParser()
        self.context_builder = ContextBuilder(self.config.system_prompt)
        self.token_manager = TokenManager(
            model=self.config.model,
            max_tokens=self.config.working_memory_limit,
        )

        # Memory
        self._memory_manager = MemoryManager(backend=self.config.memory_backend)

        # Decision
        self._reasoning_engine = create_reasoning_engine(self.config.reasoning_strategy)
        self._safety_gate = SafetyGate()
        self._planner = Planner()

        # Action
        self._tool_registry = ToolRegistry()
        self._tool_executor = ToolExecutor(
            registry=self._tool_registry,
            safety_gate=self._safety_gate,
            max_retries=self.config.max_retries,
            sandbox=self.config.allow_sandbox,
        )

        # Environment
        self._state_manager = StateManager()
        self._feedback_loop = FeedbackLoop()
        self._observation_collector = ObservationCollector()

        # Wire all modules to the base agent
        self.wire_perception(self.input_parser, self.context_builder)
        self.wire_memory(self._memory_manager)
        self.wire_decision(self._reasoning_engine, self._safety_gate)
        self.wire_action(self._tool_registry)
        self.wire_environment(self._state_manager, self._feedback_loop)

    # ── Main entry point ─────────────────────────────────────

    async def run(self, task: str) -> str:
        """Execute the full agent loop for a given task.

        Args:
            task: The user's task description.

        Returns:
            The agent's final response.
        """
        self.state.start(task)
        self.logger.info(f"Starting agent run: {task[:100]}")

        try:
            # Step 1: Perceive — parse input and build initial context
            parsed = self.input_parser.parse(task)
            ctx = self.context_builder.build(
                parsed,
                tools=self._tool_registry.get_schemas("openai"),
            )
            messages = ctx.messages
            self._memory_manager.add_messages(messages)

            # Step 2: Main loop
            for step_idx in range(self.config.max_steps):
                if self.state.status == AgentStatus.CANCELLED:
                    break

                self.logger.step_start(step_idx + 1)

                # 2a: Retrieve memories
                memory_bundle = self._memory_manager.retrieve(
                    query=task if step_idx == 0 else None,
                )
                if memory_bundle.combined_summary:
                    # Inject episodic/semantic memories into context
                    messages = self._inject_memories(messages, memory_bundle.combined_summary)

                # 2b: Check token budget, trim if needed
                if self.token_manager.needs_trim(messages):
                    trim_result = self.token_manager.trim(messages)
                    messages = trim_result.messages
                    self.logger.info(
                        f"Context trimmed: {trim_result.removed_count} messages removed"
                    )

                # 2c: Reason — generate next thought + action
                try:
                    reasoning: ReasoningOutput = await self._reasoning_engine.reason(
                        context=messages,
                        llm_client=self.llm_client,
                        tools=self._tool_registry.get_schemas("openai"),
                        task=task,
                        previous_steps=[s.to_dict() for s in self.state.steps],
                    )
                except Exception as e:
                    self.logger.error(f"Reasoning failed: {e}")
                    step = StepRecord(
                        step_index=step_idx + 1,
                        thought=f"Reasoning error: {e}",
                        error=str(e),
                    )
                    self.state.record_step(step)
                    continue

                # 2d: Check if finished
                if reasoning.is_finished:
                    self.logger.info("Task completed by agent")
                    self.state.finish()
                    return reasoning.final_answer or reasoning.thought

                # 2e: Act — execute tool if selected
                tool_result_output = ""
                if reasoning.tool_name:
                    # Safety check
                    safety = self._safety_gate.check(
                        reasoning.tool_name,
                        reasoning.tool_params,
                    )
                    self.logger.safety_check(reasoning.tool_name, safety.verdict.value)

                    if safety.verdict == SafetyVerdict.DENY:
                        tool_result_output = f"[BLOCKED] {safety.reason}"
                    else:
                        # Execute tool
                        tool_result = await self._tool_executor.execute(
                            reasoning.tool_name,
                            reasoning.tool_params,
                        )
                        tool_result_output = tool_result.output if tool_result.success else (
                            f"[ERROR] {tool_result.error}"
                        )

                        # Record observation
                        self._observation_collector.record_tool_result(
                            reasoning.tool_name,
                            tool_result_output,
                            tool_result.success,
                        )

                        # Update messages with tool call + result
                        self.context_builder.build_assistant_message(
                            messages,
                            content=reasoning.thought,
                            tool_calls=[{
                                "id": f"call_{step_idx}",
                                "type": "function",
                                "function": {
                                    "name": reasoning.tool_name,
                                    "arguments": str(reasoning.tool_params),
                                },
                            }],
                        )
                        self.context_builder.build_tool_result_context(
                            messages,
                            f"call_{step_idx}",
                            reasoning.tool_name,
                            tool_result_output,
                        )

                        # Store important observations
                        self._memory_manager.store_observation(
                            f"{reasoning.tool_name}: {tool_result_output[:500]}",
                            importance=0.7 if tool_result.success else 0.3,
                        )
                else:
                    # No tool call — reasoning output is the response
                    self.context_builder.build_assistant_message(
                        messages, content=reasoning.thought
                    )

                # 2f: Environment feedback & self-correction
                observation_text = tool_result_output or reasoning.thought
                feedback = self._feedback_loop.evaluate(
                    action=reasoning.action,
                    observation=observation_text,
                    success="ERROR" not in observation_text and "BLOCKED" not in observation_text,
                )

                if feedback.needs_correction:
                    correction = self._feedback_loop.suggest_correction(feedback)
                    self.logger.feedback(
                        f"Correction needed: {correction.suggested_fix[:100]}",
                    )
                    # Add correction hint to context
                    messages.append({
                        "role": "system",
                        "content": f"[Correction Hint] {correction.suggested_fix}",
                    })

                # 2g: Record step
                step = StepRecord(
                    step_index=step_idx + 1,
                    thought=reasoning.thought,
                    action=reasoning.action,
                    observation=observation_text,
                    tool_name=reasoning.tool_name,
                    tool_input=reasoning.tool_params,
                    tool_output=tool_result_output,
                    error=None if feedback.type.value != "error" else observation_text,
                )
                self.state.record_step(step)

            # Max steps reached
            self.logger.warning(f"Max steps ({self.config.max_steps}) reached")
            self.state.finish()
            return (
                "I reached the maximum number of steps without completing the task. "
                "Here's what I have so far:\n\n" +
                "\n".join(s.observation or "" for s in self.state.steps[-5:])
            )

        except Exception as e:
            self.logger.error(f"Agent loop error: {e}")
            self.state.set_error(str(e))
            return f"An error occurred during execution: {e}"

    # ── Step execution (used by orchestrator) ─────────────────

    async def step(self) -> StepRecord:
        """Execute a single step. Used by multi-agent orchestrators."""
        # Simplified single-step execution
        messages = self._memory_manager.get_context()

        reasoning = await self._reasoning_engine.reason(
            context=messages,
            llm_client=self.llm_client,
            tools=self._tool_registry.get_schemas("openai"),
            task=self.state.task or "",
        )

        step = StepRecord(
            step_index=self.state.current_step + 1,
            thought=reasoning.thought,
            action=reasoning.action,
            tool_name=reasoning.tool_name,
            tool_input=reasoning.tool_params,
        )
        self.state.record_step(step)
        return step

    # ── Tool management ─────────────────────────────────────

    def register_tool(self, tool: Any) -> None:
        """Register a tool with the agent."""
        from tools.base_tool import BaseTool

        if isinstance(tool, BaseTool):
            self._tool_registry.register(tool)
        else:
            raise TypeError(f"Expected BaseTool, got {type(tool)}")

    def register_tools(self, tools: list[Any]) -> None:
        """Register multiple tools."""
        for tool in tools:
            self.register_tool(tool)

    def get_registry(self) -> ToolRegistry:
        """Get the tool registry for external inspection."""
        return self._tool_registry

    # ── Memory management ───────────────────────────────────

    def get_memory_stats(self) -> dict[str, Any]:
        """Get memory system statistics."""
        return self._memory_manager.stats()

    # ── State inspection ────────────────────────────────────

    def get_observation_summary(self) -> str:
        """Get a summary of recent observations."""
        return self._observation_collector.summarize()

    # ── Internal helpers ────────────────────────────────────

    def _inject_memories(
        self,
        messages: list[dict[str, Any]],
        memory_summary: str,
    ) -> list[dict[str, Any]]:
        """Inject retrieved memories into the message context."""
        # Add as a system-level context message
        memory_msg = {
            "role": "system",
            "content": f"[Retrieved Memories]\n{memory_summary}",
        }
        # Insert after any system message, before conversation
        insert_idx = 1 if (messages and messages[0]["role"] == "system") else 0
        messages.insert(insert_idx, memory_msg)
        return messages

    # ── Builder pattern ──────────────────────────────────────

    @classmethod
    def builder(cls) -> "AgentLoopBuilder":
        """Create a builder for fluent agent construction."""
        return AgentLoopBuilder()


class AgentLoopBuilder:
    """Fluent builder for AgentLoop construction.

    Usage:
        agent = (AgentLoop.builder()
            .with_model("claude-sonnet-4-6")
            .with_strategy("react")
            .with_tools(["read_file", "shell", "web_search"])
            .with_memory_backend("sqlite")
            .build())
    """

    def __init__(self) -> None:
        self._config = AgentConfig()

    def with_model(self, model: str) -> "AgentLoopBuilder":
        self._config.model = model
        return self

    def with_strategy(self, strategy: str) -> "AgentLoopBuilder":
        from agent.core.agent_config import ReasoningStrategy

        self._config.reasoning_strategy = ReasoningStrategy(strategy)
        return self

    def with_tools(self, tools: list[str]) -> "AgentLoopBuilder":
        self._config.tools = tools
        return self

    def with_memory_backend(self, backend: str) -> "AgentLoopBuilder":
        from agent.core.agent_config import MemoryBackend

        self._config.memory_backend = MemoryBackend(backend)
        return self

    def with_system_prompt(self, prompt: str) -> "AgentLoopBuilder":
        self._config.system_prompt = prompt
        return self

    def with_temperature(self, temp: float) -> "AgentLoopBuilder":
        self._config.temperature = temp
        return self

    def with_max_steps(self, steps: int) -> "AgentLoopBuilder":
        self._config.max_steps = steps
        return self

    def with_sandbox(self, allow: bool) -> "AgentLoopBuilder":
        self._config.allow_sandbox = allow
        return self

    def build(self) -> AgentLoop:
        """Build the AgentLoop instance."""
        agent = AgentLoop(self._config)

        # Register built-in tools if specified
        if self._config.tools:
            agent.register_tools(self._resolve_tools(self._config.tools))

        return agent

    @staticmethod
    def _resolve_tools(tool_names: list[str]) -> list[Any]:
        """Resolve tool names to tool instances."""
        from agent.action.file_tools import ReadFileTool, WriteFileTool, EditFileTool, DeleteFileTool
        from agent.action.shell_tools import ShellTool
        from agent.action.web_tools import WebSearchTool, WebFetchTool
        from agent.action.code_executor import CodeExecutor

        tool_map = {
            "read_file": ReadFileTool,
            "write_file": WriteFileTool,
            "edit_file": EditFileTool,
            "delete_file": DeleteFileTool,
            "shell": ShellTool,
            "web_search": WebSearchTool,
            "web_fetch": WebFetchTool,
            "execute_code": CodeExecutor,
        }

        resolved = []
        for name in tool_names:
            if name in tool_map:
                resolved.append(tool_map[name]())
            else:
                # Unknown tool — will need to be registered manually
                pass

        return resolved
