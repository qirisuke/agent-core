"""Structured logging for agent execution tracing."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class AgentLogger:
    """Structured logger for agent execution.

    Provides step-level logging with JSON output for machine readability
    and console output for human readability.

    Usage:
        logger = AgentLogger("my-agent")
        logger.step_start(1, "Analyzing task...")
        logger.tool_call("read_file", {"path": "/tmp/x.txt"})
        logger.step_end(1, {"output": "..."})
    """

    def __init__(
        self,
        name: str = "agent",
        level: int = logging.INFO,
        json_output: bool = False,
    ) -> None:
        self.name = name
        self.json_output = json_output

        self._logger = logging.getLogger(f"agent.{name}")
        self._logger.setLevel(level)

        if not self._logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(level)
            if json_output:
                handler.setFormatter(JSONFormatter())
            else:
                handler.setFormatter(
                    ConsoleFormatter(f"[{name}] %(message)s")
                )
            self._logger.addHandler(handler)

    # ── step lifecycle ──────────────────────────────────────

    def step_start(self, step: int, thought: str = "") -> None:
        """Log the start of a step."""
        self._log("STEP_START", step=step, thought=thought)

    def step_end(self, step: int, result: dict[str, Any] | None = None) -> None:
        """Log the end of a step."""
        self._log("STEP_END", step=step, result=result or {})

    # ── module events ────────────────────────────────────────

    def perception(self, detail: str) -> None:
        """Log perception processing."""
        self._log("PERCEPTION", detail=detail)

    def memory_retrieval(self, query: str, results: int) -> None:
        """Log memory retrieval."""
        self._log("MEMORY_RETRIEVE", query=query[:100], results_count=results)

    def memory_store(self, key: str) -> None:
        """Log memory storage."""
        self._log("MEMORY_STORE", key=key[:100])

    def reasoning(self, strategy: str, output: str = "") -> None:
        """Log reasoning step."""
        self._log("REASONING", strategy=strategy, output=output[:200])

    def tool_call(
        self, tool_name: str, params: dict[str, Any], result: str = ""
    ) -> None:
        """Log a tool call and its result."""
        self._log(
            "TOOL_CALL",
            tool=tool_name,
            params=self._safe_params(params),
            result=result[:200],
        )

    def tool_error(self, tool_name: str, error: str) -> None:
        """Log a tool execution error."""
        self._error("TOOL_ERROR", tool=tool_name, error=error)

    def safety_check(self, action: str, verdict: str) -> None:
        """Log a safety gate decision."""
        self._log("SAFETY", action=action, verdict=verdict)

    def feedback(self, evaluation: str, correction: str = "") -> None:
        """Log feedback loop activity."""
        self._log("FEEDBACK", evaluation=evaluation, correction=correction[:200])

    # ── general purpose ──────────────────────────────────────

    def info(self, message: str, **kwargs: Any) -> None:
        """Log an informational message."""
        self._log("INFO", message=message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log a warning."""
        self._warning(message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        """Log an error."""
        self._error("ERROR", message=message, **kwargs)

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log a debug message."""
        self._logger.debug(self._format_msg("DEBUG", message=message, **kwargs))

    # ── internal ─────────────────────────────────────────────

    def _log(self, event: str, **kwargs: Any) -> None:
        self._logger.info(self._format_msg(event, **kwargs))

    def _warning(self, event: str, **kwargs: Any) -> None:
        self._logger.warning(self._format_msg(event, **kwargs))

    def _error(self, event: str, **kwargs: Any) -> None:
        self._logger.error(self._format_msg(event, **kwargs))

    def _format_msg(self, event: str, **kwargs: Any) -> str:
        timestamp = datetime.now(timezone.utc).isoformat()
        if self.json_output:
            return json.dumps({"event": event, "timestamp": timestamp, **kwargs})
        parts = [f"[{event}]"]
        for k, v in kwargs.items():
            parts.append(f"{k}={v}")
        return " ".join(parts)

    @staticmethod
    def _safe_params(params: dict[str, Any]) -> dict[str, Any]:
        """Truncate large parameter values for safe logging."""
        result = {}
        for k, v in params.items():
            s = str(v)
            result[k] = s[:200] + "..." if len(s) > 200 else v
        return result


class ConsoleFormatter(logging.Formatter):
    """Simple console formatter with timestamp."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        return f"{ts} {record.getMessage()}"


class JSONFormatter(logging.Formatter):
    """JSON-line formatter for machine-readable logs."""

    def format(self, record: logging.LogRecord) -> str:
        return record.getMessage()
