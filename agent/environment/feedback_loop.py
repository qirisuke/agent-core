"""Feedback loop — self-evaluation and correction mechanism."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FeedbackType(str, Enum):
    """Type of feedback."""

    SUCCESS = "success"
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class Feedback:
    """Feedback on an action execution."""

    type: FeedbackType
    message: str
    action: str = ""
    observation: str = ""
    needs_correction: bool = False
    correction_hint: str = ""


@dataclass
class CorrectionPlan:
    """A plan to correct a failed action."""

    original_action: str
    error: str
    suggested_fix: str
    retry_count: int = 0
    max_retries: int = 3


class FeedbackLoop:
    """Self-correction loop for agent actions.

    Evaluates action results, detects errors, and suggests corrections.
    Implements the 'Observation → Feedback → Correction' cycle.

    Usage:
        fl = FeedbackLoop(max_corrections=3)
        feedback = fl.evaluate(tool_result)
        if feedback.needs_correction:
            plan = fl.suggest_correction(feedback)
    """

    def __init__(self, max_corrections: int = 3) -> None:
        self.max_corrections = max_corrections
        self._correction_history: list[CorrectionPlan] = []

    def evaluate(
        self,
        action: str,
        observation: str,
        *,
        success: bool = True,
        error: str | None = None,
    ) -> Feedback:
        """Evaluate an action result and generate feedback.

        Args:
            action: The action that was taken.
            observation: The result/observation of the action.
            success: Whether the action succeeded.
            error: Error message if any.

        Returns:
            Feedback with evaluation and correction hints.
        """
        if not success or error:
            feedback_type = FeedbackType.ERROR
            needs_correction = True
            correction_hint = self._generate_correction_hint(action, error or observation)

            return Feedback(
                type=feedback_type,
                message=f"Action failed: {error or observation[:100]}",
                action=action,
                observation=observation,
                needs_correction=needs_correction,
                correction_hint=correction_hint,
            )

        # Check for warning signs in output
        warning_keywords = ["error", "failed", "denied", "permission", "not found", "timeout"]
        if any(kw in observation.lower() for kw in warning_keywords):
            return Feedback(
                type=FeedbackType.WARNING,
                message="Action completed but output contains warning signs",
                action=action,
                observation=observation,
                needs_correction=False,
            )

        return Feedback(
            type=FeedbackType.SUCCESS,
            message="Action completed successfully",
            action=action,
            observation=observation,
            needs_correction=False,
        )

    def suggest_correction(
        self,
        feedback: Feedback,
        llm_client: Any = None,
    ) -> CorrectionPlan:
        """Generate a correction plan for a failed action.

        Args:
            feedback: The feedback about the failure.
            llm_client: Optional LLM client for smarter suggestions.

        Returns:
            CorrectionPlan with suggested fix.
        """
        # Check if we've already tried to correct this action
        existing = [
            c for c in self._correction_history
            if c.original_action == feedback.action
        ]
        retry_count = len(existing)

        if retry_count >= self.max_corrections:
            return CorrectionPlan(
                original_action=feedback.action,
                error=feedback.message,
                suggested_fix="Max correction attempts reached. Try a different approach.",
                retry_count=retry_count,
                max_retries=self.max_corrections,
            )

        # Generate heuristic suggestion
        suggestion = feedback.correction_hint

        plan = CorrectionPlan(
            original_action=feedback.action,
            error=feedback.message,
            suggested_fix=suggestion,
            retry_count=retry_count,
            max_retries=self.max_corrections,
        )

        self._correction_history.append(plan)
        return plan

    def should_retry(self, correction_count: int) -> bool:
        """Check if another retry is allowed."""
        return correction_count < self.max_corrections

    def reset(self) -> None:
        """Clear correction history."""
        self._correction_history.clear()

    # ── internal ──────────────────────────────────────────────

    def _generate_correction_hint(self, action: str, error: str) -> str:
        """Generate a heuristic correction hint based on error patterns."""
        error_lower = error.lower()

        if "not found" in error_lower:
            return "The target was not found. Check the path/name and try again with the correct one."
        elif "permission" in error_lower:
            return "Permission denied. Try a different approach or request elevated access."
        elif "timeout" in error_lower:
            return "The operation timed out. Try with a smaller scope or increase the timeout."
        elif "syntax" in error_lower:
            return "Syntax error detected. Review and fix the syntax before retrying."
        elif "connection" in error_lower:
            return "Connection failed. Check network/endpoint and retry."
        else:
            return f"The action '{action}' failed. Review the error and try a modified approach."
