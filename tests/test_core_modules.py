"""Tests for agent-core core modules.

Run with: pytest tests/ -v
"""

import pytest
from agent.core.agent_config import AgentConfig, ReasoningStrategy, MemoryBackend
from agent.core.agent_state import AgentState, AgentStatus, StepRecord
from agent.core.base_agent import BaseAgent


# ── Config Tests ──────────────────────────────────────────

class TestAgentConfig:
    def test_default_config(self):
        config = AgentConfig()
        assert config.model == "claude-sonnet-4-6"
        assert config.max_steps == 50
        assert config.temperature == 0.7
        assert config.reasoning_strategy == ReasoningStrategy.REACT
        assert config.memory_backend == MemoryBackend.IN_MEMORY

    def test_custom_config(self):
        config = AgentConfig(
            model="gpt-4o",
            max_steps=20,
            temperature=0.3,
            reasoning_strategy=ReasoningStrategy.PLAN_EXECUTE,
            tools=["read_file", "shell"],
        )
        assert config.model == "gpt-4o"
        assert config.max_steps == 20
        assert config.tools == ["read_file", "shell"]

    def test_serialization(self):
        config = AgentConfig(model="test-model", tools=["a", "b"])
        d = config.to_dict()
        restored = AgentConfig.from_dict(d)
        assert restored.model == "test-model"
        assert restored.tools == ["a", "b"]

    def test_deserialization_defaults(self):
        config = AgentConfig.from_dict({})
        assert config.model == "claude-sonnet-4-6"
        assert config.max_steps == 50


# ── State Tests ───────────────────────────────────────────

class TestAgentState:
    def test_initial_state(self):
        state = AgentState()
        assert state.status == AgentStatus.IDLE
        assert state.task is None
        assert state.step_count == 0

    def test_lifecycle(self):
        state = AgentState()
        state.start("Test task")
        assert state.status == AgentStatus.RUNNING
        assert state.task == "Test task"
        assert state.started_at is not None

    def test_record_step(self):
        state = AgentState()
        state.start("Test")
        state.record_step(StepRecord(
            step_index=1, thought="Thinking...", action="Acting"
        ))
        assert state.step_count == 1
        assert state.last_step.thought == "Thinking..."

    def test_finish(self):
        state = AgentState()
        state.start("Test")
        state.finish()
        assert state.status == AgentStatus.FINISHED
        assert state.finished_at is not None

    def test_cancel(self):
        state = AgentState()
        state.start("Test")
        state.cancel()
        assert state.status == AgentStatus.CANCELLED

    def test_error(self):
        state = AgentState()
        state.start("Test")
        state.set_error("Something broke")
        assert state.status == AgentStatus.ERROR
        assert "Something broke" in state.errors

    def test_is_active(self):
        state = AgentState()
        assert not state.is_active
        state.start("Test")
        assert state.is_active
        state.finish()
        assert not state.is_active

    def test_is_terminal(self):
        state = AgentState()
        state.start("Test")
        assert not state.is_terminal
        state.finish()
        assert state.is_terminal

    def test_serialization(self):
        state = AgentState()
        state.start("Test")
        state.record_step(StepRecord(step_index=1, thought="T"))
        d = state.to_dict()
        assert d["status"] == "running"
        assert d["task"] == "Test"
        assert d["step_count"] == 1


# ── Perception Tests ──────────────────────────────────────

class TestInputParser:
    def test_parse_plain_text(self):
        from agent.perception.input_parser import InputParser, InputType
        parser = InputParser()
        result = parser.parse("Hello, world!")
        assert result.type == InputType.TEXT
        assert result.content == "Hello, world!"

    def test_parse_with_file_reference(self):
        from agent.perception.input_parser import InputParser, InputType
        parser = InputParser()
        result = parser.parse("Read the file test.py and analyze it")
        assert result.type in (InputType.TEXT, InputType.FILE)

    def test_parse_batch(self):
        from agent.perception.input_parser import InputParser
        parser = InputParser()
        results = parser.parse_batch(["Hello", "World"])
        assert len(results) == 2


class TestContextBuilder:
    def test_build_basic(self):
        from agent.perception.input_parser import InputParser, InputType
        from agent.perception.context_builder import ContextBuilder, ContextMessages
        parser = InputParser()
        builder = ContextBuilder("You are a helpful assistant.")
        parsed = parser.parse("Hello!")
        ctx = builder.build(parsed)
        assert len(ctx.messages) == 2  # system + user
        assert ctx.messages[0]["role"] == "system"
        assert ctx.messages[1]["role"] == "user"
        assert ctx.messages[1]["content"] == "Hello!"

    def test_build_with_history(self):
        from agent.perception.input_parser import InputParser
        from agent.perception.context_builder import ContextBuilder
        parser = InputParser()
        builder = ContextBuilder()
        parsed = parser.parse("Continue")
        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ]
        ctx = builder.build(parsed, history=history)
        assert len(ctx.messages) == 4  # system + 2 history + user

    def test_build_with_memories(self):
        from agent.perception.input_parser import InputParser
        from agent.perception.context_builder import ContextBuilder
        parser = InputParser()
        builder = ContextBuilder("System prompt")
        parsed = parser.parse("Query")
        ctx = builder.build(parsed, memories=["Memory 1", "Memory 2"])
        assert "Memory 1" in ctx.messages[0]["content"]


class TestTokenManager:
    def test_count(self):
        from agent.perception.token_manager import TokenManager
        tm = TokenManager()
        msgs = [{"role": "user", "content": "Hello world"}]
        count = tm.count(msgs)
        assert count > 0

    def test_budget_remaining(self):
        from agent.perception.token_manager import TokenManager
        tm = TokenManager(max_tokens=10000)
        msgs = [{"role": "user", "content": "Short message"}]
        remaining = tm.budget_remaining(msgs)
        assert remaining > 0
        assert remaining <= 10000

    def test_trim_when_under_budget(self):
        from agent.perception.token_manager import TokenManager
        tm = TokenManager(max_tokens=100000)
        msgs = [{"role": "user", "content": "Hello"}]
        result = tm.trim(msgs)
        assert result.removed_count == 0


# ── Memory Tests ──────────────────────────────────────────

class TestWorkingMemory:
    def test_add_message(self):
        from agent.memory.working_memory import WorkingMemory
        wm = WorkingMemory()
        wm.add_message({"role": "user", "content": "Hello"})
        assert wm.message_count == 1

    def test_get_context(self):
        from agent.memory.working_memory import WorkingMemory
        wm = WorkingMemory()
        wm.add_message({"role": "user", "content": "Hello"})
        ctx = wm.get_context()
        assert ctx[0]["content"] == "Hello"

    def test_system_prompt(self):
        from agent.memory.working_memory import WorkingMemory
        wm = WorkingMemory()
        wm.set_system_prompt("You are a bot.")
        assert wm.get_system_prompt() == "You are a bot."

    def test_clear_keeps_system(self):
        from agent.memory.working_memory import WorkingMemory
        wm = WorkingMemory()
        wm.set_system_prompt("System prompt")
        wm.add_message({"role": "user", "content": "Hello"})
        wm.clear(keep_system=True)
        assert wm.message_count == 1
        assert wm.get_system_prompt() == "System prompt"


class TestEpisodicMemory:
    def test_store_and_retrieve(self):
        from agent.memory.episodic_memory import EpisodicMemory, Episode
        em = EpisodicMemory()  # in-memory SQLite
        episode = Episode(id="ep1", summary="Test episode", importance=0.8)
        em.store(episode)
        assert em.count() == 1
        recent = em.retrieve_recent()
        assert recent[0].summary == "Test episode"

    def test_retrieve_important(self):
        from agent.memory.episodic_memory import EpisodicMemory, Episode
        em = EpisodicMemory()
        em.store(Episode(id="1", summary="Low importance", importance=0.1))
        em.store(Episode(id="2", summary="High importance", importance=0.9))
        important = em.retrieve_important(min_importance=0.5)
        assert len(important) == 1
        assert important[0].summary == "High importance"

    def test_search(self):
        from agent.memory.episodic_memory import EpisodicMemory, Episode
        em = EpisodicMemory()
        em.store(Episode(id="1", summary="Discussed Python programming"))
        em.store(Episode(id="2", summary="Talked about weather"))
        results = em.search("Python")
        assert len(results) == 1


class TestSemanticMemory:
    def test_store_and_search(self):
        from agent.memory.semantic_memory import SemanticMemory
        sm = SemanticMemory()
        sm.store("Python is a programming language")
        sm.store("The weather is sunny today")
        results = sm.search("programming")
        assert len(results) >= 1


class TestMemoryManager:
    def test_init(self):
        from agent.memory.memory_manager import MemoryManager, MemoryBundle
        from agent.core.agent_config import MemoryBackend
        mm = MemoryManager(backend=MemoryBackend.IN_MEMORY)
        stats = mm.stats()
        assert stats["working_messages"] == 0
        assert stats["episodic_count"] == 0

    def test_add_and_retrieve(self):
        from agent.memory.memory_manager import MemoryManager
        from agent.core.agent_config import MemoryBackend
        mm = MemoryManager(backend=MemoryBackend.IN_MEMORY)
        mm.add_message({"role": "user", "content": "Test"})
        bundle = mm.retrieve()
        assert len(bundle.working_context) == 1

    def test_store_knowledge(self):
        from agent.memory.memory_manager import MemoryManager
        from agent.core.agent_config import MemoryBackend
        mm = MemoryManager(backend=MemoryBackend.IN_MEMORY)
        eid = mm.store_knowledge("Important fact")
        assert eid
        results = mm.retrieve("Important fact")
        assert len(results.semantic_results) >= 1


# ── Tool Tests ────────────────────────────────────────────

class TestBaseTool:
    def test_schema_generation(self):
        from tools.base_tool import BaseTool, ToolResult

        class DummyTool(BaseTool):
            @property
            def name(self): return "dummy"
            @property
            def description(self): return "A test tool"
            @property
            def parameters(self):
                return {"type": "object", "properties": {}}
            async def execute(self, **kwargs):
                return ToolResult(success=True, output="done")

        tool = DummyTool()
        openai_schema = tool.to_openai_schema()
        assert openai_schema["type"] == "function"
        assert openai_schema["function"]["name"] == "dummy"

        anthropic_schema = tool.to_anthropic_schema()
        assert anthropic_schema["name"] == "dummy"


class TestToolRegistry:
    def test_register_and_get(self):
        from agent.action.tool_registry import ToolRegistry
        from agent.action.file_tools import ReadFileTool
        registry = ToolRegistry()
        registry.register(ReadFileTool())
        assert registry.has("read_file")
        assert registry.count() == 1

    def test_get_schemas(self):
        from agent.action.tool_registry import ToolRegistry
        from agent.action.file_tools import ReadFileTool
        registry = ToolRegistry()
        registry.register(ReadFileTool())
        schemas = registry.get_schemas("openai")
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"

    def test_unregister(self):
        from agent.action.tool_registry import ToolRegistry
        from agent.action.file_tools import ReadFileTool
        registry = ToolRegistry()
        registry.register(ReadFileTool())
        registry.unregister("read_file")
        assert registry.count() == 0


# ── Decision Tests ────────────────────────────────────────

class TestReasoningFactory:
    def test_create_react(self):
        from agent.decision.reasoning import create_reasoning_engine, ReActEngine
        from agent.core.agent_config import ReasoningStrategy
        engine = create_reasoning_engine(ReasoningStrategy.REACT)
        assert isinstance(engine, ReActEngine)

    def test_create_plan_execute(self):
        from agent.decision.reasoning import create_reasoning_engine, PlanExecuteEngine
        from agent.core.agent_config import ReasoningStrategy
        engine = create_reasoning_engine(ReasoningStrategy.PLAN_EXECUTE)
        assert isinstance(engine, PlanExecuteEngine)

    def test_create_tot(self):
        from agent.decision.reasoning import create_reasoning_engine, TreeOfThoughtEngine
        from agent.core.agent_config import ReasoningStrategy
        engine = create_reasoning_engine(ReasoningStrategy.TREE_OF_THOUGHT)
        assert isinstance(engine, TreeOfThoughtEngine)

    def test_create_reflexion(self):
        from agent.decision.reasoning import create_reasoning_engine, ReflexionEngine
        from agent.core.agent_config import ReasoningStrategy
        engine = create_reasoning_engine(ReasoningStrategy.REFLEXION)
        assert isinstance(engine, ReflexionEngine)


class TestPlanner:
    def test_create_manual_plan(self):
        from agent.decision.planner import Planner
        planner = Planner()
        plan = planner.create_manual_plan("Test", ["Step 1", "Step 2", "Step 3"])
        assert len(plan.steps) == 3
        assert plan.progress == 0.0

    def test_plan_steps_flow(self):
        from agent.decision.planner import Planner, StepStatus
        planner = Planner()
        plan = planner.create_manual_plan("Test", ["A", "B"])
        step = plan.get_next_step()
        assert step is not None
        assert step.description == "A"
        plan.mark_completed(step.id, "Done")
        assert plan.progress == 0.5
        step2 = plan.get_next_step()
        assert step2.description == "B"
        plan.mark_completed(step2.id)
        assert plan.is_complete


class TestSafetyGate:
    def test_allow_safe_action(self):
        from agent.decision.safety_gate import SafetyGate, SafetyVerdict
        gate = SafetyGate()
        check = gate.check("read_file", {"path": "test.txt"})
        assert check.verdict == SafetyVerdict.ALLOW

    def test_deny_dangerous_action(self):
        from agent.decision.safety_gate import SafetyGate, SafetyVerdict
        gate = SafetyGate()
        check = gate.check("shell", {"command": "sudo rm -rf /"})
        assert check.verdict == SafetyVerdict.DENY

    def test_confirm_delete(self):
        from agent.decision.safety_gate import SafetyGate, SafetyVerdict
        gate = SafetyGate()
        check = gate.check("delete_file", {"path": "important.txt"})
        assert check.verdict == SafetyVerdict.CONFIRM


# ── Environment Tests ─────────────────────────────────────

class TestStateManager:
    def test_set_get(self):
        from agent.environment.state_manager import StateManager
        sm = StateManager()
        sm.set("key", "value")
        assert sm.get("key") == "value"

    def test_snapshot_restore(self):
        from agent.environment.state_manager import StateManager
        sm = StateManager()
        sm.set("x", 1)
        sm.snapshot("initial")
        sm.set("x", 2)
        sm.restore()
        assert sm.get("x") == 1

    def test_delete(self):
        from agent.environment.state_manager import StateManager
        sm = StateManager()
        sm.set("x", 1)
        assert sm.delete("x")
        assert not sm.has("x")


class TestFeedbackLoop:
    def test_success_feedback(self):
        from agent.environment.feedback_loop import FeedbackLoop, FeedbackType
        fl = FeedbackLoop()
        feedback = fl.evaluate("read_file", "file contents", success=True)
        assert feedback.type == FeedbackType.SUCCESS
        assert not feedback.needs_correction

    def test_error_feedback(self):
        from agent.environment.feedback_loop import FeedbackLoop, FeedbackType
        fl = FeedbackLoop()
        feedback = fl.evaluate(
            "read_file", "", success=False, error="File not found"
        )
        assert feedback.type == FeedbackType.ERROR
        assert feedback.needs_correction


# ── Orchestration Tests ───────────────────────────────────

class TestTaskQueue:
    def test_enqueue_dequeue(self):
        from orchestration.task_queue import TaskQueue, Task, TaskStatus
        from orchestration.task_queue import TaskPriority
        q = TaskQueue()
        q.enqueue(Task("Task 1", priority=TaskPriority.NORMAL))
        q.enqueue(Task("Task 2", priority=TaskPriority.HIGH))
        t = q.dequeue()
        assert t is not None
        assert t.description == "Task 2"  # Higher priority first

    def test_dependencies(self):
        from orchestration.task_queue import TaskQueue, Task, TaskStatus
        t1 = Task("Task 1")
        t2 = Task("Task 2", dependencies=[t1.id])
        q = TaskQueue()
        q.enqueue(t1)
        q.enqueue(t2)
        # Only t1 should be ready
        ready = q.get_ready()
        assert len(ready) == 1
        assert ready[0].id == t1.id
        # Complete t1, now t2 should be ready
        q.complete(t1.id)
        ready = q.get_ready()
        assert len(ready) == 1
        assert ready[0].id == t2.id


class TestAgentTeam:
    def test_add_agent(self):
        from orchestration.agent_team import AgentTeam, AgentRole
        team = AgentTeam("test-team")
        team.add_agent("alice", AgentRole("developer", ["code"]))
        assert team.size == 1
        assert team.get_agent("alice").role.name == "developer"

    def test_find_by_capability(self):
        from orchestration.agent_team import AgentTeam, AgentRole
        team = AgentTeam("test-team")
        team.add_agent("alice", AgentRole("dev", ["code", "test"]))
        team.add_agent("bob", AgentRole("reviewer", ["review"]))
        coders = team.find_by_capability("code")
        assert len(coders) == 1
        assert coders[0].name == "alice"


# ── Run ───────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
