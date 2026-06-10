"""Semantic memory — long-term knowledge storage with vector similarity search."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class KnowledgeEntry:
    """A piece of knowledge stored in semantic memory.

    Attributes:
        id: Unique identifier.
        content: The stored knowledge text.
        metadata: Additional structured data (source, timestamp, etc.).
        embedding: Optional pre-computed embedding vector.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class SearchResult:
    """A search result from semantic memory."""

    entry: KnowledgeEntry
    score: float
    rank: int


class SemanticMemory:
    """Long-term knowledge storage backed by a vector database.

    Uses ChromaDB for semantic similarity search. Falls back to
    in-memory storage if ChromaDB is unavailable.

    Usage:
        sm = SemanticMemory()
        sm.store("Python is a programming language")
        results = sm.search("What is Python?", top_k=5)
    """

    def __init__(
        self,
        collection_name: str = "agent_semantic_memory",
        persist_dir: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_dir = persist_dir

        self._collection = None
        self._fallback: list[KnowledgeEntry] = []
        self._use_chromadb = False

        try:
            self._init_chromadb()
        except Exception:
            self._use_chromadb = False

    def _init_chromadb(self) -> None:
        """Initialize ChromaDB collection."""
        try:
            import chromadb
            from chromadb.config import Settings

            settings = Settings(
                anonymized_telemetry=False,
                is_persistent=self.persist_dir is not None,
            )

            client = chromadb.Client(settings) if not self.persist_dir else chromadb.PersistentClient(
                path=self.persist_dir,
                settings=settings,
            )

            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Agent semantic memory"},
            )
            self._use_chromadb = True
        except Exception:
            self._use_chromadb = False

    def store(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        entry_id: str | None = None,
    ) -> str:
        """Store a knowledge entry.

        Args:
            content: The text content to store.
            metadata: Optional metadata.
            entry_id: Optional pre-defined ID (generated if not provided).

        Returns:
            The entry's ID.
        """
        eid = entry_id or str(uuid.uuid4())
        entry = KnowledgeEntry(
            id=eid,
            content=content,
            metadata=metadata or {},
        )

        if self._use_chromadb and self._collection is not None:
            meta = metadata or {"source": "agent"}
            self._collection.add(
                ids=[eid],
                documents=[content],
                metadatas=[meta],
            )
        else:
            self._fallback.append(entry)

        return eid

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search semantic memory for entries similar to the query.

        Args:
            query: The search query.
            top_k: Maximum number of results.
            where: Optional metadata filter (ChromaDB where clause).

        Returns:
            Ranked search results with similarity scores.
        """
        if self._use_chromadb and self._collection is not None:
            return self._search_chromadb(query, top_k, where)
        else:
            return self._search_fallback(query, top_k)

    def get(self, entry_id: str) -> KnowledgeEntry | None:
        """Get a specific entry by ID."""
        if self._use_chromadb and self._collection is not None:
            result = self._collection.get(ids=[entry_id])
            if result and result["documents"]:
                return KnowledgeEntry(
                    id=result["ids"][0],
                    content=result["documents"][0],
                    metadata=result["metadatas"][0] if result["metadatas"] else {},
                )
        else:
            for entry in self._fallback:
                if entry.id == entry_id:
                    return entry
        return None

    def delete(self, entry_id: str) -> bool:
        """Delete an entry by ID."""
        if self._use_chromadb and self._collection is not None:
            self._collection.delete(ids=[entry_id])
            return True
        else:
            before = len(self._fallback)
            self._fallback = [e for e in self._fallback if e.id != entry_id]
            return len(self._fallback) < before

    def count(self) -> int:
        """Get total entry count."""
        if self._use_chromadb and self._collection is not None:
            return self._collection.count()
        return len(self._fallback)

    def clear(self) -> None:
        """Delete all entries."""
        if self._use_chromadb and self._collection is not None:
            self._collection.delete(where={})
        else:
            self._fallback.clear()

    # ── internal search methods ──────────────────────────────

    def _search_chromadb(
        self,
        query: str,
        top_k: int,
        where: dict[str, Any] | None,
    ) -> list[SearchResult]:
        """Search using ChromaDB."""
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)  # type: ignore[union-attr]

        search_results: list[SearchResult] = []
        if results and results["ids"] and results["ids"][0]:
            for i, (eid, doc, dist) in enumerate(zip(
                results["ids"][0],
                results["documents"][0],
                results["distances"][0],
            )):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                search_results.append(SearchResult(
                    entry=KnowledgeEntry(id=eid, content=doc, metadata=meta or {}),
                    score=1.0 - min(dist, 1.0),  # Convert distance to similarity
                    rank=i + 1,
                ))

        return search_results

    def _search_fallback(
        self, query: str, top_k: int
    ) -> list[SearchResult]:
        """Simple keyword-based fallback search."""
        query_lower = query.lower()
        scored: list[tuple[KnowledgeEntry, float]] = []

        for entry in self._fallback:
            content_lower = entry.content.lower()
            # Simple word overlap scoring
            query_words = set(query_lower.split())
            content_words = set(content_lower.split())
            overlap = len(query_words & content_words)
            if overlap > 0:
                score = overlap / max(len(query_words), 1)
                scored.append((entry, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            SearchResult(entry=entry, score=score, rank=i + 1)
            for i, (entry, score) in enumerate(scored[:top_k])
        ]
