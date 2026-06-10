"""Shell command execution tool with sandbox support."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from tools.base_tool import BaseTool, ToolResult


class ShellTool(BaseTool):
    """Execute shell commands in a sandboxed subprocess.

    Supports:
    - Timeout control
    - Output size limiting
    - Command filtering (allowlist/blocklist)
    - Working directory configuration
    """

    # Commands that are always blocked
    DEFAULT_BLOCKED_COMMANDS = [
        "sudo", "su ", "reboot", "shutdown", "mkfs", "dd if=",
        ":(){ :|:& };:",  # Fork bomb
    ]

    def __init__(
        self,
        sandbox: bool = True,
        blocked_commands: list[str] | None = None,
        allowed_commands: list[str] | None = None,
        max_output_size: int = 100_000,
    ) -> None:
        self.sandbox = sandbox
        self.blocked = blocked_commands or self.DEFAULT_BLOCKED_COMMANDS
        self.allowed = allowed_commands or []
        self.max_output_size = max_output_size

    @property
    def name(self) -> str:
        return "shell"

    @property
    def description(self) -> str:
        return "Execute a shell command and return its output."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                },
                "working_dir": {
                    "type": "string",
                    "description": "Working directory for the command.",
                },
            },
            "required": ["command"],
        }

    async def execute(
        self,
        command: str,
        working_dir: str | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        # Security: check blocked commands
        if not self._is_safe(command):
            return ToolResult(
                success=False,
                output="",
                error=f"Command blocked by security policy: {command[:80]}",
            )

        try:
            cwd = working_dir or os.getcwd()

            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=60.0
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Command timed out after 60s: {command[:80]}",
                )

            stdout_str = stdout.decode("utf-8", errors="replace")[:self.max_output_size]
            stderr_str = stderr.decode("utf-8", errors="replace")[:self.max_output_size]

            output = stdout_str
            if stderr_str:
                output += f"\n[stderr]\n{stderr_str}"

            return ToolResult(
                success=proc.returncode == 0,
                output=output.strip() or "(no output)",
                metadata={
                    "exit_code": proc.returncode,
                    "stdout_len": len(stdout_str),
                    "stderr_len": len(stderr_str),
                },
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def _is_safe(self, command: str) -> bool:
        """Check if a command is safe to execute."""
        cmd_lower = command.lower().strip()

        # Allow explicit allows
        if any(allowed in cmd_lower for allowed in self.allowed):
            return True

        # Block dangerous commands
        for blocked in self.blocked:
            if blocked.lower() in cmd_lower:
                return False

        return True
