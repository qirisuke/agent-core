"""Code assistant agent example — file operations, code execution, and shell.

Usage:
    python examples/code_assistant.py
"""

from agent.core.agent_config import AgentConfig
from agent.core.agent_loop import AgentLoop
from agent.action.file_tools import ReadFileTool, WriteFileTool, EditFileTool
from agent.action.shell_tools import ShellTool
from agent.action.code_executor import CodeExecutor


async def main():
    agent = AgentLoop.builder() \
        .with_model("claude-sonnet-4-6") \
        .with_strategy("react") \
        .with_system_prompt(
            "You are a code assistant. You can read, write, and edit files, "
            "run shell commands, and execute Python/JavaScript code. "
            "Always read before you write. Match existing code style."
        ) \
        .with_tools(["read_file", "write_file", "edit_file", "shell", "execute_code"]) \
        .with_max_steps(30) \
        .build()

    print("=" * 60)
    print("💻 Agent Core — Code Assistant Demo")
    print("=" * 60)

    # Example: analyze the project structure
    task = "List all Python files in the current directory and read the pyproject.toml file."
    print(f"\n📝 Task: {task}\n")

    result = await agent.run(task)

    print(f"\n🤖 Response:\n{result}")
    print(f"\n📊 Stats: {agent.state.step_count} steps, "
          f"status={agent.state.status.value}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
