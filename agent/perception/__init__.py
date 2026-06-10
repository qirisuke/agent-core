"""Perception module — input parsing, context building, token management, and multi-modal support."""

from agent.perception.input_parser import InputParser, ParsedInput, InputType
from agent.perception.context_builder import ContextBuilder, ContextMessages
from agent.perception.token_manager import TokenManager, TrimResult, TrimStrategy
from agent.perception.multimodal import MultimodalAdapter, MultimodalContent

__all__ = [
    "InputParser",
    "ParsedInput",
    "InputType",
    "ContextBuilder",
    "ContextMessages",
    "TokenManager",
    "TrimResult",
    "TrimStrategy",
    "MultimodalAdapter",
    "MultimodalContent",
]
