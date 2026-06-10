"""Basic chat agent example — demonstrates the simplest AgentLoop usage.

Usage:
    python examples/basic_chat_agent.py
"""

from agent.core.agent_config import AgentConfig, ReasoningStrategy
from agent.core.agent_loop import AgentLoop
from agent.action.file_tools import ReadFileTool, WriteFileTool
from agent.action.shell_tools import ShellTool


async def main():
    # Create agent with default configuration
    config = AgentConfig(
        model="claude-sonnet-4-6",
        max_steps=20,
        temperature=0.7,
        reasoning_strategy=ReasoningStrategy.REACT,
        system_prompt="You are a helpful AI assistant.",
    )

    agent = AgentLoop(config)

    # Register some tools
    agent.register_tools([
        ReadFileTool(),
        WriteFileTool(),
        ShellTool(),
    ])

    print("=" * 60)
    print("🤖 Agent Core — Basic Chat Demo")
    print("=" * 60)

    # Run a simple task
    task = "Hello! Introduce yourself and tell me what tools you have available."
    print(f"\n📝 Task: {task}\n")

    result = await agent.run(task)

    print(f"\n🤖 Response:\n{result}")
    print(f"\n📊 Stats:")
    print(f"   Steps taken: {agent.state.step_count}")
    print(f"   Status: {agent.state.status.value}")
    memory_stats = agent.get_memory_stats()
    print(f"   Memory: {memory_stats}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
