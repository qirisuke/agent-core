"""Environment module — state, feedback, observation, and reward signals."""

from agent.environment.state_manager import StateManager, StateSnapshot
from agent.environment.feedback_loop import FeedbackLoop, Feedback, FeedbackType, CorrectionPlan
from agent.environment.observation import ObservationCollector, Observation, ObservationType
from agent.environment.reward_signal import RewardEvaluator, RewardSignal

__all__ = [
    "StateManager",
    "StateSnapshot",
    "FeedbackLoop",
    "Feedback",
    "FeedbackType",
    "CorrectionPlan",
    "ObservationCollector",
    "Observation",
    "ObservationType",
    "RewardEvaluator",
    "RewardSignal",
]
