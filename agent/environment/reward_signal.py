"""Reward signal — quality scoring and RLHF data collection placeholder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RewardSignal:
    """A reward/quality signal for an agent action or episode.

    Attributes:
        score: Overall quality score (0.0 - 1.0).
        dimensions: Per-dimension scores (helpfulness, accuracy, efficiency, safety).
        feedback: Human-readable feedback.
        source: Where the reward came from (heuristic, llm_judge, user).
    """

    score: float
    dimensions: dict[str, float] = field(default_factory=dict)
    feedback: str = ""
    source: str = "heuristic"


class RewardEvaluator:
    """Evaluates agent performance and generates reward signals.

    Provides:
    - Task completion scoring
    - Step-level quality assessment
    - RLHF data collection placeholder for future fine-tuning

    Usage:
        evaluator = RewardEvaluator()
        reward = evaluator.evaluate_task(success=True, steps_used=3, max_steps=10)
    """

    def __init__(self) -> None:
        self._episode_rewards: list[RewardSignal] = []
        self._step_rewards: list[RewardSignal] = []

    def evaluate_task(
        self,
        *,
        success: bool,
        steps_used: int,
        max_steps: int,
        errors: int = 0,
        user_feedback: str = "",
    ) -> RewardSignal:
        """Evaluate overall task completion quality.

        Args:
            success: Whether the task was completed successfully.
            steps_used: Number of steps taken.
            max_steps: Maximum steps allowed.
            errors: Number of errors encountered.
            user_feedback: Optional user feedback.

        Returns:
            RewardSignal with scores.
        """
        if not success:
            reward = RewardSignal(
                score=0.0,
                dimensions={
                    "success": 0.0,
                    "efficiency": 0.0,
                    "reliability": 0.0,
                },
                feedback="Task failed",
                source="heuristic",
            )
            self._episode_rewards.append(reward)
            return reward

        # Calculate dimension scores
        success_score = 1.0

        # Efficiency: fewer steps is better
        efficiency_score = max(0.0, 1.0 - (steps_used / max(max_steps, 1)))

        # Reliability: fewer errors is better
        reliability_score = max(0.0, 1.0 - (errors / max(steps_used, 1)))

        dimensions = {
            "success": success_score,
            "efficiency": round(efficiency_score, 2),
            "reliability": round(reliability_score, 2),
        }

        overall = sum(dimensions.values()) / len(dimensions)

        reward = RewardSignal(
            score=round(overall, 2),
            dimensions=dimensions,
            feedback=user_feedback or f"Completed in {steps_used}/{max_steps} steps",
            source="heuristic",
        )

        self._episode_rewards.append(reward)
        return reward

    def evaluate_step(
        self,
        *,
        step_type: str,
        success: bool,
        duration_ms: float = 0,
        token_cost: int = 0,
    ) -> RewardSignal:
        """Evaluate a single step's quality.

        Args:
            step_type: Type of step (reasoning, tool_call, etc.).
            success: Whether the step succeeded.
            duration_ms: Step duration in milliseconds.
            token_cost: Tokens consumed by this step.

        Returns:
            RewardSignal for the step.
        """
        if not success:
            reward = RewardSignal(
                score=0.0,
                dimensions={"success": 0.0},
                feedback=f"Step failed: {step_type}",
                source="heuristic",
            )
        else:
            reward = RewardSignal(
                score=1.0,
                dimensions={"success": 1.0},
                feedback=f"Step succeeded: {step_type}",
                source="heuristic",
                metadata={
                    "duration_ms": duration_ms,
                    "token_cost": token_cost,
                },
            )

        self._step_rewards.append(reward)
        return reward

    # ── RLHF data collection (placeholder) ───────────────────

    def collect_rlhf_sample(
        self,
        prompt: str,
        response: str,
        reward: RewardSignal,
    ) -> dict[str, Any]:
        """Collect a training sample for potential RLHF fine-tuning.

        Args:
            prompt: The input prompt/context.
            response: The agent's response.
            reward: The reward signal.

        Returns:
            RLHF training sample dict.
        """
        return {
            "prompt": prompt,
            "response": response,
            "score": reward.score,
            "dimensions": reward.dimensions,
            "feedback": reward.feedback,
            "timestamp": "",  # Will be filled by collector
        }

    # ── stats ───────────────────────────────────────────────

    def average_episode_score(self) -> float:
        """Average score across all episodes."""
        if not self._episode_rewards:
            return 0.0
        return sum(r.score for r in self._episode_rewards) / len(self._episode_rewards)

    def average_step_score(self) -> float:
        """Average score across all steps."""
        if not self._step_rewards:
            return 0.0
        return sum(r.score for r in self._step_rewards) / len(self._step_rewards)

    def reset(self) -> None:
        """Clear all reward history."""
        self._episode_rewards.clear()
        self._step_rewards.clear()
