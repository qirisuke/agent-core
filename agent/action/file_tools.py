"""File operation tools — read, write, edit, delete."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.base_tool import BaseTool, ToolResult


class ReadFileTool(BaseTool):
    """Read the contents of a file."""

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "Read the contents of a file at the given path."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to read.",
                },
                "encoding": {
                    "type": "string",
                    "description": "File encoding (default: utf-8).",
                    "default": "utf-8",
                },
            },
            "required": ["path"],
        }

    async def execute(self, path: str, encoding: str = "utf-8", **kwargs: Any) -> ToolResult:
        try:
            p = Path(path)
            if not p.exists():
                return ToolResult(success=False, output="", error=f"File not found: {path}")
            if p.is_dir():
                return ToolResult(success=False, output="", error=f"Path is a directory: {path}")
            content = p.read_text(encoding=encoding)
            return ToolResult(
                success=True,
                output=content,
                metadata={"path": str(p), "size": len(content), "lines": content.count("\n") + 1},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))


class WriteFileTool(BaseTool):
    """Write content to a file."""

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "Write content to a file, creating it if it doesn't exist, overwriting if it does."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The path to write to."},
                "content": {"type": "string", "description": "The content to write."},
                "encoding": {"type": "string", "description": "File encoding (default: utf-8)."},
            },
            "required": ["path", "content"],
        }

    async def execute(
        self, path: str, content: str, encoding: str = "utf-8", **kwargs: Any
    ) -> ToolResult:
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            existed = p.exists()
            p.write_text(content, encoding=encoding)
            return ToolResult(
                success=True,
                output=f"File {'updated' if existed else 'created'}: {path}",
                metadata={"path": str(p), "size": len(content), "created": not existed},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))


class EditFileTool(BaseTool):
    """Edit a file with find-and-replace."""

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return "Edit a file by replacing a specific string with a new one. The old string must match exactly."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The path to edit."},
                "old_string": {"type": "string", "description": "The exact text to replace."},
                "new_string": {"type": "string", "description": "The replacement text."},
            },
            "required": ["path", "old_string", "new_string"],
        }

    async def execute(
        self, path: str, old_string: str, new_string: str, **kwargs: Any
    ) -> ToolResult:
        try:
            p = Path(path)
            if not p.exists():
                return ToolResult(success=False, output="", error=f"File not found: {path}")

            content = p.read_text(encoding="utf-8")
            count = content.count(old_string)
            if count == 0:
                return ToolResult(
                    success=False,
                    output="",
                    error="The specified text was not found in the file.",
                )
            if count > 1 and old_string.strip():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Found {count} matches. The old_string must be unique.",
                )

            new_content = content.replace(old_string, new_string, 1)
            p.write_text(new_content, encoding="utf-8")
            return ToolResult(
                success=True,
                output=f"File edited: {path} (1 replacement)",
                metadata={"path": str(p), "replacements": 1},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))


class DeleteFileTool(BaseTool):
    """Delete a file."""

    @property
    def name(self) -> str:
        return "delete_file"

    @property
    def description(self) -> str:
        return "Delete a file at the given path."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The path of the file to delete."},
            },
            "required": ["path"],
        }

    async def execute(self, path: str, **kwargs: Any) -> ToolResult:
        try:
            p = Path(path)
            if not p.exists():
                return ToolResult(success=False, output="", error=f"File not found: {path}")
            if p.is_dir():
                return ToolResult(success=False, output="", error=f"Cannot delete directory: {path}")
            p.unlink()
            return ToolResult(
                success=True,
                output=f"File deleted: {path}",
                metadata={"path": str(p)},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))
