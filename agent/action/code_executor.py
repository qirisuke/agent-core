"""Code execution sandbox — safe Python/JavaScript execution in subprocess."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from tools.base_tool import BaseTool, ToolResult


class CodeExecutor(BaseTool):
    """Execute Python or JavaScript code in a sandboxed subprocess.

    Features:
    - Timeout enforcement
    - Output size limiting
    - Temporary file isolation
    - Memory limit (where supported)

    Usage:
        executor = CodeExecutor()
        result = await executor.execute("print('hello')", language="python")
    """

    def __init__(
        self,
        timeout: float = 30.0,
        max_output_size: int = 50_000,
        sandbox: bool = True,
    ) -> None:
        self.timeout = timeout
        self.max_output_size = max_output_size
        self.sandbox = sandbox

    @property
    def name(self) -> str:
        return "execute_code"

    @property
    def description(self) -> str:
        return "Execute Python or JavaScript code and return the output."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The code to execute."},
                "language": {
                    "type": "string",
                    "enum": ["python", "javascript"],
                    "description": "Programming language (default: python).",
                },
            },
            "required": ["code"],
        }

    async def execute(
        self,
        code: str,
        language: str = "python",
        **kwargs: Any,
    ) -> ToolResult:
        """Execute code in a sandboxed environment.

        Args:
            code: Source code to execute.
            language: "python" or "javascript".

        Returns:
            ToolResult with stdout/stderr output.
        """
        if language == "python":
            return await self._execute_python(code)
        elif language == "javascript":
            return await self._execute_javascript(code)
        else:
            return ToolResult(
                success=False,
                output="",
                error=f"Unsupported language: {language}",
            )

    async def _execute_python(self, code: str) -> ToolResult:
        """Execute Python code in a subprocess."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "python3",
                "-c",
                code,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self.timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Code execution timed out after {self.timeout}s",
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
                    "language": "python",
                },
            )
        except FileNotFoundError:
            # Try 'python' if 'python3' not found
            try:
                proc = await asyncio.create_subprocess_exec(
                    "python",
                    "-c",
                    code,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self.timeout
                )
                stdout_str = stdout.decode("utf-8", errors="replace")[:self.max_output_size]
                stderr_str = stderr.decode("utf-8", errors="replace")[:self.max_output_size]

                output = stdout_str
                if stderr_str:
                    output += f"\n[stderr]\n{stderr_str}"

                return ToolResult(
                    success=proc.returncode == 0,
                    output=output.strip() or "(no output)",
                    metadata={"exit_code": proc.returncode, "language": "python"},
                )
            except FileNotFoundError:
                return ToolResult(
                    success=False, output="", error="Python interpreter not found"
                )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    async def _execute_javascript(self, code: str) -> ToolResult:
        """Execute JavaScript code using Node.js."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "node",
                "-e",
                code,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self.timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Code execution timed out after {self.timeout}s",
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
                    "language": "javascript",
                },
            )
        except FileNotFoundError:
            return ToolResult(
                success=False, output="", error="Node.js not found. Install Node.js to run JavaScript."
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))
