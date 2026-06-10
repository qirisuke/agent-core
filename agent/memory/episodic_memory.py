"""Episodic memory — summarized historical conversation episodes with temporal retrieval."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Episode:
    """A summarized episode from a past conversation.

    Attributes:
        id: Unique episode identifier.
        summary: Summarized content of the episode.
        timestamp: When the episode was created (Unix timestamp).
        importance: Importance score (0.0 - 1.0) for retention priority.
        tags: Optional tags for categorization.
        metadata: Additional structured data.
    """

    id: str
    summary: str
    timestamp: float = field(default_factory=time.time)
    importance: float = 0.5
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "summary": self.summary,
            "timestamp": self.timestamp,
            "importance": self.importance,
            "tags": self.tags,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Episode":
        return cls(
            id=data["id"],
            summary=data["summary"],
            timestamp=data.get("timestamp", time.time()),
            importance=data.get("importance", 0.5),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
        )


class EpisodicMemory:
    """Stores summarized episodes from past conversations.

    Provides temporal retrieval — recent and important episodes are
    prioritized. Backed by SQLite for persistence.

    Usage:
        em = EpisodicMemory(db_path="memory.db")
        em.store(episode)
        recent = em.retrieve_recent(limit=5)
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        """Create the episodes table if it doesn't exist."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                timestamp REAL NOT NULL,
                importance REAL DEFAULT 0.5,
                tags TEXT DEFAULT '[]',
                metadata TEXT DEFAULT '{}'
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_episodes_time
            ON episodes(timestamp DESC)
        """)
        self._conn.commit()

    def store(self, episode: Episode) -> None:
        """Store an episode.

        Args:
            episode: The episode to store.
        """
        self._conn.execute(
            """
            INSERT OR REPLACE INTO episodes (id, summary, timestamp, importance, tags, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                episode.id,
                episode.summary,
                episode.timestamp,
                episode.importance,
                json.dumps(episode.tags),
                json.dumps(episode.metadata),
            ),
        )
        self._conn.commit()

    def retrieve_recent(self, limit: int = 10) -> list[Episode]:
        """Retrieve the most recent episodes.

        Args:
            limit: Maximum number of episodes to return.

        Returns:
            List of episodes, newest first.
        """
        rows = self._conn.execute(
            "SELECT * FROM episodes ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_episode(row) for row in rows]

    def retrieve_important(self, limit: int = 10, min_importance: float = 0.3) -> list[Episode]:
        """Retrieve episodes by importance.

        Args:
            limit: Maximum number of episodes.
            min_importance: Minimum importance score.

        Returns:
            List of episodes, highest importance first.
        """
        rows = self._conn.execute(
            "SELECT * FROM episodes WHERE importance >= ? ORDER BY importance DESC LIMIT ?",
            (min_importance, limit),
        ).fetchall()
        return [self._row_to_episode(row) for row in rows]

    def retrieve_by_tags(self, tags: list[str], limit: int = 10) -> list[Episode]:
        """Retrieve episodes matching any of the given tags.

        Args:
            tags: Tags to match (OR logic).
            limit: Maximum episodes to return.

        Returns:
            Matching episodes.
        """
        results: list[Episode] = []
        seen: set[str] = set()

        for tag in tags:
            rows = self._conn.execute(
                "SELECT * FROM episodes WHERE tags LIKE ? ORDER BY timestamp DESC LIMIT ?",
                (f"%{tag}%", limit),
            ).fetchall()
            for row in rows:
                ep = self._row_to_episode(row)
                if ep.id not in seen:
                    results.append(ep)
                    seen.add(ep.id)

        return results[:limit]

    def search(self, query: str, limit: int = 10) -> list[Episode]:
        """Simple text search over episode summaries.

        Args:
            query: Search query.
            limit: Maximum results.

        Returns:
            Episodes whose summaries contain the query.
        """
        rows = self._conn.execute(
            "SELECT * FROM episodes WHERE summary LIKE ? ORDER BY timestamp DESC LIMIT ?",
            (f"%{query}%", limit),
        ).fetchall()
        return [self._row_to_episode(row) for row in rows]

    def delete(self, episode_id: str) -> bool:
        """Delete an episode by ID.

        Returns:
            True if deleted, False if not found.
        """
        cursor = self._conn.execute(
            "DELETE FROM episodes WHERE id = ?", (episode_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def count(self) -> int:
        """Get total episode count."""
        row = self._conn.execute("SELECT COUNT(*) as cnt FROM episodes").fetchone()
        return row["cnt"] if row else 0

    def clear(self) -> None:
        """Delete all episodes."""
        self._conn.execute("DELETE FROM episodes")
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        """Convert a database row to an Episode."""
        return Episode(
            id=row["id"],
            summary=row["summary"],
            timestamp=row["timestamp"],
            importance=row["importance"],
            tags=json.loads(row["tags"]),
            metadata=json.loads(row["metadata"]),
        )
