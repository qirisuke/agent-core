"""Multi-agent orchestration — sequential, parallel, debate, and hierarchical patterns."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class OrchestrationPattern(str, Enum):
    """Multi-agent orchestration patterns."""

    SEQUENTIAL = "sequential"     # A → B → C → Result
    PARALLEL = "parallel"         # A ─┐
                                  # B ─┼→ Aggregator → Result
                                  # C ─┘
    DEBATE = "debate"             # A ←→ B (debate) → Judge → Result
    HIERARCHICAL = "hierarchical" # Leader → Workers → Result


@dataclass
class AgentMessage:
    """Message passed between agents in a multi-agent system."""

    sender: str
    content: str
    message_type: str = "info"  # info, request, response, error
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestrationResult:
    """Result from a multi-agent orchestration run."""

    success: bool
    output: str
    pattern: OrchestrationPattern
    agent_outputs: dict[str, str] = field(default_factory=dict)
    error: str | None = None


class MultiAgentOrchestrator:
    """Orchestrates multiple agent instances using different collaboration patterns.

    Usage:
        orch = MultiAgentOrchestrator()
        result = await orch.run_sequential(
            [agent_a, agent_b, agent_c],
            "Analyze this data and generate a report",
        )
    """

    # ── sequential pipeline ──────────────────────────────────

    async def run_sequential(
        self,
        agents: list[Any],  # List of BaseAgent instances
        task: str,
        *,
        pass_context: bool = True,
    ) -> OrchestrationResult:
        """Run agents in a sequential pipeline.

        Each agent receives the output of the previous agent as additional context.

        Args:
            agents: Ordered list of agent instances.
            task: The initial task.
            pass_context: Whether to pass previous agent's output to the next.

        Returns:
            OrchestrationResult with combined outputs.
        """
        agent_outputs: dict[str, str] = {}
        current_task = task

        for i, agent in enumerate(agents):
            agent_name = getattr(agent, "name", f"agent_{i}")
            try:
                if pass_context and i > 0:
                    current_task = f"{task}\n\nPrevious agent output:\n{agent_outputs[list(agent_outputs.keys())[-1]]}"

                output = await agent.run(current_task)
                agent_outputs[agent_name] = output
            except Exception as e:
                return OrchestrationResult(
                    success=False,
                    output="",
                    pattern=OrchestrationPattern.SEQUENTIAL,
                    agent_outputs=agent_outputs,
                    error=f"Agent '{agent_name}' failed: {e}",
                )

        final_output = agent_outputs[list(agent_outputs.keys())[-1]] if agent_outputs else ""

        return OrchestrationResult(
            success=True,
            output=final_output,
            pattern=OrchestrationPattern.SEQUENTIAL,
            agent_outputs=agent_outputs,
        )

    # ── parallel execution ───────────────────────────────────

    async def run_parallel(
        self,
        agents: list[Any],
        task: str,
        *,
        aggregator: Any = None,
    ) -> OrchestrationResult:
        """Run agents in parallel and optionally aggregate results.

        Args:
            agents: List of agent instances to run concurrently.
            task: The common task for all agents.
            aggregator: Optional agent to synthesize parallel results.

        Returns:
            OrchestrationResult with aggregated output.
        """
        async def _run_agent(agent: Any, idx: int) -> tuple[str, str]:
            agent_name = getattr(agent, "name", f"agent_{idx}")
            try:
                output = await agent.run(task)
                return agent_name, output
            except Exception as e:
                return agent_name, f"ERROR: {e}"

        tasks_list = [_run_agent(agent, i) for i, agent in enumerate(agents)]
        results = await asyncio.gather(*tasks_list)

        agent_outputs = dict(results)

        if aggregator:
            # Use aggregator to synthesize parallel results
            synthesis_task = (
                f"Synthesize these parallel analyses into a unified response:\n\n" +
                "\n---\n".join(f"{name}: {output}" for name, output in results)
            )
            try:
                final = await aggregator.run(synthesis_task)
            except Exception as e:
                final = f"Aggregation failed: {e}\n\nRaw results:\n" + "\n\n".join(
                    f"### {name}\n{output}" for name, output in results
                )
        else:
            final = "\n\n".join(f"### {name}\n{output}" for name, output in results)

        return OrchestrationResult(
            success=True,
            output=final,
            pattern=OrchestrationPattern.PARALLEL,
            agent_outputs=agent_outputs,
        )

    # ── debate pattern ───────────────────────────────────────

    async def run_debate(
        self,
        agents: list[Any],
        topic: str,
        *,
        rounds: int = 3,
        judge: Any = None,
    ) -> OrchestrationResult:
        """Run agents in a debate pattern.

        Two or more agents debate a topic; a judge agent selects the best answer.

        Args:
            agents: List of agent instances (usually 2).
            topic: The debate topic/question.
            rounds: Number of debate rounds.
            judge: Agent that evaluates and selects the winner.

        Returns:
            OrchestrationResult with the judge's verdict.
        """
        if len(agents) < 2:
            raise ValueError("Debate requires at least 2 agents")

        debate_history: list[dict[str, str]] = []

        for r in range(rounds):
            for i, agent in enumerate(agents):
                agent_name = getattr(agent, "name", f"debater_{i}")
                context = f"Debate topic: {topic}\n\nDebate history:\n"

                for entry in debate_history:
                    context += f"[{entry['agent']}]: {entry['content']}\n"

                if r == 0 and i == 0:
                    context += "\nYou are the first speaker. Present your position."
                else:
                    context += "\nRespond to the previous arguments and strengthen your position."

                try:
                    output = await agent.run(context)
                    debate_history.append({"agent": agent_name, "content": output})
                except Exception as e:
                    debate_history.append({"agent": agent_name, "content": f"ERROR: {e}"})

        # Judge evaluates
        agent_outputs = {}
        for entry in debate_history:
            agent_outputs[entry["agent"]] = entry["content"]

        if judge:
            judge_prompt = (
                f"Debate topic: {topic}\n\nDebate transcript:\n" +
                "\n".join(f"[{e['agent']}]: {e['content'][:500]}" for e in debate_history) +
                "\n\nYou are the judge. Select the most convincing position and explain why."
            )
            try:
                final = await judge.run(judge_prompt)
            except Exception as e:
                final = f"Judging failed: {e}"
        else:
            final = f"Debate concluded after {rounds} rounds.\n\n" + "\n\n".join(
                f"### {e['agent']}\n{e['content'][:300]}" for e in debate_history
            )

        return OrchestrationResult(
            success=True,
            output=final,
            pattern=OrchestrationPattern.DEBATE,
            agent_outputs=agent_outputs,
        )

    # ── hierarchical delegation ──────────────────────────────

    async def run_hierarchical(
        self,
        leader: Any,
        workers: list[Any],
        task: str,
    ) -> OrchestrationResult:
        """Run agents in a hierarchical leader-worker pattern.

        The leader decomposes the task and delegates to workers.

        Args:
            leader: The leader agent.
            workers: Worker agent instances.
            task: The overall task.

        Returns:
            OrchestrationResult with leader's final synthesis.
        """
        # Leader decomposes and delegates
        delegation_prompt = (
            f"Task: {task}\n\n"
            f"You have {len(workers)} workers available. "
            f"Decompose this task and assign sub-tasks to each worker. "
            f"Format: For each worker, describe their sub-task."
        )

        try:
            plan = await leader.run(delegation_prompt)
        except Exception as e:
            return OrchestrationResult(
                success=False,
                output="",
                pattern=OrchestrationPattern.HIERARCHICAL,
                error=f"Leader planning failed: {e}",
            )

        # Distribute sub-tasks to workers (simple round-robin for now)
        # In a real implementation, parse the plan for task assignments
        worker_tasks = [f"{task}\n\nContext from leader:\n{plan}" for _ in workers]

        # Run workers in parallel
        async def _run_worker(worker: Any, sub_task: str, idx: int) -> tuple[str, str]:
            wname = getattr(worker, "name", f"worker_{idx}")
            try:
                output = await worker.run(sub_task)
                return wname, output
            except Exception as e:
                return wname, f"ERROR: {e}"

        worker_results = await asyncio.gather(*[
            _run_worker(w, t, i) for i, (w, t) in enumerate(zip(workers, worker_tasks))
        ])

        agent_outputs = dict(worker_results)
        agent_outputs["leader_plan"] = plan

        # Leader synthesizes results
        synthesis_prompt = (
            f"Original task: {task}\n\nWorker results:\n" +
            "\n---\n".join(f"{name}: {output}" for name, output in worker_results) +
            "\n\nSynthesize these into a final response."
        )

        try:
            final = await leader.run(synthesis_prompt)
        except Exception as e:
            final = f"Synthesis failed: {e}"

        return OrchestrationResult(
            success=True,
            output=final,
            pattern=OrchestrationPattern.HIERARCHICAL,
            agent_outputs=agent_outputs,
        )
