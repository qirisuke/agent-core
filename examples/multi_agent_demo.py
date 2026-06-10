"""Multi-agent orchestration demo — sequential, parallel, debate, and hierarchical patterns.

Usage:
    python examples/multi_agent_demo.py
"""

from agent.core.agent_config import AgentConfig
from agent.core.agent_loop import AgentLoop
from orchestration.multi_agent import MultiAgentOrchestrator, OrchestrationPattern


async def main():
    # Create agents with different personalities
    researcher = AgentLoop(AgentConfig(
        model="claude-sonnet-4-6",
        system_prompt="You are a researcher. Analyze problems thoroughly and provide evidence-based answers.",
        max_steps=10,
    ))

    writer = AgentLoop(AgentConfig(
        model="claude-sonnet-4-6",
        system_prompt="You are a writer. Take research findings and craft clear, engaging responses.",
        max_steps=10,
    ))

    reviewer = AgentLoop(AgentConfig(
        model="claude-sonnet-4-6",
        system_prompt="You are a reviewer. Critically evaluate content for accuracy, clarity, and completeness.",
        max_steps=10,
    ))

    orchestrator = MultiAgentOrchestrator()

    print("=" * 60)
    print("🔗 Agent Core — Multi-Agent Orchestration Demos")
    print("=" * 60)

    # Demo 1: Sequential pipeline (Research → Write → Review)
    print("\n--- Pattern 1: Sequential Pipeline ---")
    result = await orchestrator.run_sequential(
        [researcher, writer, reviewer],
        "Explain the concept of AI Agent memory systems",
    )
    print(f"Success: {result.success}")
    print(f"Output preview: {result.output[:300]}...")

    # Demo 2: Parallel execution
    print("\n--- Pattern 2: Parallel Execution ---")
    agents = [researcher, writer, reviewer]
    result = await orchestrator.run_parallel(
        agents,
        "What are the key challenges in edge-cloud AI collaboration?",
    )
    print(f"Success: {result.success}")
    print(f"Contributors: {list(result.agent_outputs.keys())}")

    print("\n✅ Multi-agent demo complete!")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
