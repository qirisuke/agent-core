"""LLM module — unified model interface, prompt management, streaming, and token counting."""

from llm.llm_client import LLMClient, LLMResponse, LLMError, create_llm_client
from llm.prompt_manager import PromptManager, PromptTemplate, DEFAULT_SYSTEM_PROMPT
from llm.token_counter import TokenCounter, TokenCount, MODEL_TOKEN_LIMITS
from llm.streaming import StreamHandler, StreamEvent, StreamingAssistant

__all__ = [
    "LLMClient",
    "LLMResponse",
    "LLMError",
    "create_llm_client",
    "PromptManager",
    "PromptTemplate",
    "DEFAULT_SYSTEM_PROMPT",
    "TokenCounter",
    "TokenCount",
    "MODEL_TOKEN_LIMITS",
    "StreamHandler",
    "StreamEvent",
    "StreamingAssistant",
]
