"""Safety gateway — intercept dangerous actions before execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class SafetyVerdict(str, Enum):
    """Safety check outcome."""

    ALLOW = "allow"          # Safe to execute
    DENY = "deny"            # Block execution
    CONFIRM = "confirm"      # Requires user confirmation


@dataclass
class SafetyCheck:
    """Result of a safety gate check.

    Attributes:
        verdict: Whether the action is allowed.
        reason: Explanation for the verdict.
        requires_user: Whether user confirmation is needed.
    """

    verdict: SafetyVerdict
    reason: str = ""
    requires_user: bool = False


class SafetyGate:
    """Safety gateway that intercepts dangerous actions.

    Checks actions against:
    - Blocklist: always deny
    - Allowlist: always allow
    - Patterns: heuristically detect dangerous operations
    - Confirm callback: ask user for confirmation

    Usage:
        gate = SafetyGate()
        check = gate.check("shell", {"command": "rm -rf /"})
        if check.verdict == SafetyVerdict.DENY:
            print(f"Blocked: {check.reason}")
    """

    # Always denied operations
    DEFAULT_BLOCKLIST: list[str] = [
        "sudo ",
        "rm -rf /",
        "mkfs.",
        "dd if=",
        ":(){ :|:& };:",  # Fork bomb
        "chmod 777 /",
        "> /dev/sda",
    ]

    # Dangerous patterns that require user confirmation
    DANGEROUS_PATTERNS: dict[str, list[str]] = {
        "file_delete": ["rm ", "del ", "delete", "remove file"],
        "system_modify": ["sudo", "apt-get", "yum", "brew install", "pip install"],
        "network_write": ["curl -X POST", "wget --post", "upload"],
        "recursive_operation": ["-rf", "-r ", "recursive"],
        "environment_modify": ["export ", "setenv", "PATH="],
        "git_destructive": ["push --force", "hard reset", "git clean"],
    }

    def __init__(
        self,
        blocklist: list[str] | None = None,
        allowlist: list[str] | None = None,
        confirm_callback: Callable[[str, str], bool] | None = None,
    ) -> None:
        self.blocklist = blocklist or self.DEFAULT_BLOCKLIST.copy()
        self.allowlist = allowlist or []
        self.confirm_callback = confirm_callback

    def check(
        self,
        tool_name: str,
        params: dict[str, Any],
    ) -> SafetyCheck:
        """Check if an action is safe to execute.

        Args:
            tool_name: Name of the tool being called.
            params: Tool parameters.

        Returns:
            SafetyCheck with verdict and reason.
        """
        action_str = f"{tool_name}: {str(params)}"

        # 1. Check allowlist first (explicitly allowed)
        if any(allowed in action_str for allowed in self.allowlist):
            return SafetyCheck(
                verdict=SafetyVerdict.ALLOW,
                reason="Action is in allowlist",
            )

        # 2. Check blocklist (always denied)
        for blocked in self.blocklist:
            if blocked.lower() in action_str.lower():
                return SafetyCheck(
                    verdict=SafetyVerdict.DENY,
                    reason=f"Action matches blocklist pattern: '{blocked}'",
                )

        # 3. Check dangerous patterns
        danger = self._check_dangerous_patterns(tool_name, params)
        if danger:
            return danger

        # 4. Default: allow
        return SafetyCheck(verdict=SafetyVerdict.ALLOW, reason="Action appears safe")

    def check_batch(
        self,
        actions: list[tuple[str, dict[str, Any]]],
    ) -> list[SafetyCheck]:
        """Check multiple actions at once."""
        return [self.check(tool_name, params) for tool_name, params in actions]

    def add_blocklist(self, pattern: str) -> None:
        """Add a pattern to the blocklist."""
        self.blocklist.append(pattern)

    def add_allowlist(self, pattern: str) -> None:
        """Add a pattern to the allowlist."""
        self.allowlist.append(pattern)

    def set_confirm_callback(self, callback: Callable[[str, str], bool]) -> None:
        """Set the user confirmation callback.

        Args:
            callback: Function that takes (tool_name, action_description)
                      and returns True to allow, False to deny.
        """
        self.confirm_callback = callback

    # ── internal ──────────────────────────────────────────────

    def _check_dangerous_patterns(
        self, tool_name: str, params: dict[str, Any]
    ) -> SafetyCheck | None:
        """Check action against dangerous patterns."""
        action_str = " ".join(str(v) for v in params.values()).lower()

        # File deletion always requires confirmation
        if tool_name in ("delete_file", "file_delete") or any(
            kw in action_str for kw in self.DANGEROUS_PATTERNS["file_delete"]
        ):
            return SafetyCheck(
                verdict=SafetyVerdict.CONFIRM,
                reason="File deletion requires user confirmation",
                requires_user=True,
            )

        # System modification requires confirmation
        if tool_name == "shell" and any(
            kw in action_str for kw in self.DANGEROUS_PATTERNS["system_modify"]
        ):
            return SafetyCheck(
                verdict=SafetyVerdict.CONFIRM,
                reason="System modification requires user confirmation",
                requires_user=True,
            )

        # Recursive operations require confirmation
        if any(kw in action_str for kw in self.DANGEROUS_PATTERNS["recursive_operation"]):
            return SafetyCheck(
                verdict=SafetyVerdict.CONFIRM,
                reason="Recursive operation requires user confirmation",
                requires_user=True,
            )

        # Git destructive operations
        if any(kw in action_str for kw in self.DANGEROUS_PATTERNS["git_destructive"]):
            return SafetyCheck(
                verdict=SafetyVerdict.CONFIRM,
                reason="Destructive git operation requires user confirmation",
                requires_user=True,
            )

        return None
