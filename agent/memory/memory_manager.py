"""Memory Manager — orchestrates working, episodic, and semantic memory."""

from __future__ import annotations

import uuid
import time
from dataclasses import dataclass, field
from typing import Any

from agent.core.agent_config import MemoryBackend
from agent.memory.working_memory import WorkingMemory
from agent.memory.episodic_memory import EpisodicMemory, Episode
from agent.memory.semantic_memory import SemanticMemory, SearchResult


@dataclass
class MemoryBundle:
    """Result of a memory retrieval across all three memory types.

    Attributes:
        working_context: Current conversation messages.
        episodes: Relevant past episodes.
        semantic_results: Relevant knowledge entries.
        combined_summary: Human-readable summary of retrieved memories.
    """

    working_context: list[dict[str, Any]] = field(default_factory=list)
    episodes: list[Episode] = field(default_factory=list)
    semantic_results: list[SearchResult] = field(default_factory=list)
    combined_summary: str = ""


class MemoryManager:
    """Central orchestrator for the three-layer memory system.

    Routes storage and retrieval across:
    - Working Memory  (current conversation)
    - Episodic Memory (past conversation summaries)
    - Semantic Memory (knowledge/vector store)

    Usage:
        mm = MemoryManager(backend=MemoryBackend.SQLITE)
        mm.add_message({"role": "user", "content": "Hello"})
        bundle = mm.retrieve("What did we discuss about Python?")
    """

    def __init__(
        self,
        backend: MemoryBackend = MemoryBackend.IN_MEMORY,
        db_path: str | None = None,
    ) -> None:
        self.working = WorkingMemory()
        self.episodic = EpisodicMemory(
            db_path=db_path or f"episodic_{backend.value}.db"
        )
        self.semantic = SemanticMemory(
            collection_name="agent_memory",
            persist_dir=db_path if backend == MemoryBackend.CHROMADB else None,
        )
        self.backend = backend

    # ── working memory passthrough ──────────────────────────

    def add_message(self, message: dict[str, Any]) -> None:
        """Add a message to working memory."""
        self.working.add_message(message)

    def add_messages(self, messages: list[dict[str, Any]]) -> None:
        """Add multiple messages to working memory."""
        self.working.add_messages(messages)

    def get_context(self) -> list[dict[str, Any]]:
        """Get current working memory context."""
        return self.working.get_context()

    # ── episodic memory passthrough ─────────────────────────

    def store_episode(self, summary: str, importance: float = 0.5, tags: list[str] | None = None) -> str:
        """Store a conversation episode summary.

        Args:
            summary: Summary of what happened.
            importance: Importance score (0.0-1.0).
            tags: Optional categorization tags.

        Returns:
            Episode ID.
        """
        episode = Episode(
            id=str(uuid.uuid4()),
            summary=summary,
            importance=importance,
            tags=tags or [],
        )
        self.episodic.store(episode)
        return episode.id

    # ── semantic memory passthrough ─────────────────────────

    def store_knowledge(self, content: str, metadata: dict[str, Any] | None = None) -> str:
        """Store a knowledge entry in semantic memory.

        Args:
            content: Knowledge text.
            metadata: Optional metadata.

        Returns:
            Entry ID.
        """
        return self.semantic.store(content, metadata)

    # ── retrieval ────────────────────────────────────────────

    def retrieve(
        self,
        query: str | None = None,
        *,
        recent_episodes: int = 5,
        semantic_top_k: int = 5,
    ) -> MemoryBundle:
        """Retrieve from all three memory layers.

        Args:
            query: Search query for episodic and semantic retrieval.
                   If None, returns only working context + recent episodes.
            recent_episodes: How many recent episodes to retrieve.
            semantic_top_k: How many semantic results to retrieve.

        Returns:
            MemoryBundle with results from all layers.
        """
        # Working memory always available
        working_context = self.working.get_context()

        # Episodic: get recent + search if query provided
        episodes = self.episodic.retrieve_recent(limit=recent_episodes)
        if query:
            search_eps = self.episodic.search(query, limit=recent_episodes)
            # Merge, avoiding duplicates
            seen = {e.id for e in episodes}
            for ep in search_eps:
                if ep.id not in seen:
                    episodes.append(ep)
                    seen.add(ep.id)

        # Sort by importance
        episodes.sort(key=lambda e: e.importance, reverse=True)

        # Semantic: search if query provided
        semantic_results: list[SearchResult] = []
        if query:
            semantic_results = self.semantic.search(query, top_k=semantic_top_k)

        # Build combined summary
        parts: list[str] = []
        if episodes:
            parts.append(f"Past episodes ({len(episodes)}):")
            for ep in episodes[:3]:
                parts.append(f"  - {ep.summary[:120]}")
        if semantic_results:
            parts.append(f"Knowledge ({len(semantic_results)}):")
            for sr in semantic_results[:3]:
                parts.append(f"  - {sr.entry.content[:120]}")

        return MemoryBundle(
            working_context=working_context,
            episodes=episodes,
            semantic_results=semantic_results,
            combined_summary="\n".join(parts),
        )

    # ── storage orchestration ───────────────────────────────

    def store_observation(self, observation: str, importance: float = 0.5) -> None:
        """Store an observation, routing to appropriate memory layers.

        Based on heuristics:
        - Everything goes to working memory
        - Important observations become knowledge in semantic memory
        - After enough turns, working memory is compressed to episodic

        Args:
            observation: The observation text.
            importance: Importance score (0.0-1.0).
        """
        # Always add to working memory
        self.add_message({"role": "system", "content": f"[Observation] {observation}"})

        # Important things go to semantic memory
        if importance > 0.6:
            self.store_knowledge(
                observation,
                metadata={"importance": importance, "timestamp": time.time()},
            )

    def compress(self, episode_summary: str) -> str:
        """Compress working memory into an episodic memory entry.

        This is called when working memory is approaching capacity.
        It:
        1. Stores current conversation as an episode
        2. Optionally clears older messages from working memory

        Args:
            episode_summary: Summary of the compressed conversation.

        Returns:
            Episode ID of the stored summary.
        """
        return self.store_episode(
            summary=episode_summary,
            importance=0.7,  # Compressed episodes are moderately important
            tags=["compressed", "auto-summary"],
        )

    # ── maintenance ──────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Get memory system statistics."""
        return {
            "working_messages": self.working.message_count,
            "working_tokens": self.working.token_usage,
            "episodic_count": self.episodic.count(),
            "semantic_count": self.semantic.count(),
            "backend": self.backend.value,
        }

    def close(self) -> None:
        """Close persistent connections."""
        self.episodic.close()
