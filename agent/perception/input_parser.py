"""Multi-modal input parsing for user messages."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class InputType(str, Enum):
    """Types of user input the parser handles."""

    TEXT = "text"
    FILE = "file"
    IMAGE = "image"
    CODE = "code"
    URL = "url"


@dataclass
class ParsedInput:
    """A parsed user input, ready for context building.

    Attributes:
        type: The type of input detected.
        content: The primary text content.
        metadata: Additional structured data (file paths, image data, etc.).
        original: The raw user input for reference.
    """

    type: InputType
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    original: str = ""

    @property
    def is_multimodal(self) -> bool:
        return self.type != InputType.TEXT or bool(self.metadata.get("images"))


class InputParser:
    """Parses user input into a structured ParsedInput.

    Handles detection and preprocessing of:
    - Plain text
    - File path references
    - Image references (paths or base64)
    - Code blocks
    - URLs

    Usage:
        parser = InputParser()
        parsed = parser.parse("Look at this image: /tmp/photo.png")
        # parsed.type == InputType.IMAGE
    """

    # File extensions that indicate image files
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"}

    # File extensions that indicate code files
    CODE_EXTENSIONS = {
        ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs",
        ".c", ".cpp", ".h", ".rb", ".php", ".swift", ".kt", ".scala",
        ".sh", ".bash", ".zsh", ".yaml", ".yml", ".json", ".toml",
        ".sql", ".r", ".m", ".css", ".html", ".xml",
    }

    def parse(self, user_input: str) -> ParsedInput:
        """Parse user input into a structured representation.

        Args:
            user_input: Raw user input string.

        Returns:
            ParsedInput with detected type and metadata.
        """
        user_input = user_input.strip()

        # Check for file path references
        file_refs = self._extract_file_refs(user_input)
        if file_refs:
            return self._handle_files(user_input, file_refs)

        # Check for image references
        image_refs = self._extract_image_refs(user_input)
        if image_refs:
            return self._handle_images(user_input, image_refs)

        # Check for URLs
        urls = self._extract_urls(user_input)
        if urls and len(user_input.split()) <= 3:
            return ParsedInput(
                type=InputType.URL,
                content=user_input,
                metadata={"urls": urls},
                original=user_input,
            )

        # Default: text
        return ParsedInput(
            type=InputType.TEXT,
            content=user_input,
            original=user_input,
        )

    def parse_batch(self, inputs: list[str]) -> list[ParsedInput]:
        """Parse multiple inputs in batch."""
        return [self.parse(inp) for inp in inputs]

    # ── extraction helpers ───────────────────────────────────

    def _extract_file_refs(self, text: str) -> list[str]:
        """Extract file path references from text."""
        import re

        # Match quoted paths, markdown links, and bare paths
        patterns = [
            r'["\']([^"\']+\.\w{1,6})["\']',  # Quoted paths
            r'\[.*?\]\(([^)]+)\)',              # Markdown links
            r'(?:^|\s)([./\w][/\w.-]+\.\w{1,6})(?:\s|$)',  # Bare paths
        ]
        refs = []
        for pattern in patterns:
            refs.extend(re.findall(pattern, text))
        return list(dict.fromkeys(refs))  # Deduplicate, preserve order

    def _extract_image_refs(self, text: str) -> list[str]:
        """Extract image file references."""
        refs = self._extract_file_refs(text)
        return [r for r in refs if Path(r).suffix.lower() in self.IMAGE_EXTENSIONS]

    def _extract_urls(self, text: str) -> list[str]:
        """Extract URLs from text."""
        import re

        pattern = r'https?://[^\s<>"\']+'
        return re.findall(pattern, text)

    # ── handlers ──────────────────────────────────────────────

    def _handle_files(self, text: str, refs: list[str]) -> ParsedInput:
        """Handle input containing file references."""
        # Check if primarily about files
        is_primary_file = len(text.split()) <= 5 or all(
            Path(r).suffix.lower() in self.CODE_EXTENSIONS for r in refs
        )

        return ParsedInput(
            type=InputType.FILE if is_primary_file else InputType.TEXT,
            content=text,
            metadata={
                "files": refs,
                "file_types": [Path(r).suffix.lower() for r in refs],
            },
            original=text,
        )

    def _handle_images(self, text: str, refs: list[str]) -> ParsedInput:
        """Handle input containing image references."""
        images = []

        for ref in refs:
            path = Path(ref)
            if path.exists():
                # Read and base64-encode image
                try:
                    image_data = path.read_bytes()
                    b64 = base64.b64encode(image_data).decode("utf-8")
                    suffix = path.suffix.lower().lstrip(".")
                    media_type = f"image/{suffix}" if suffix != "jpg" else "image/jpeg"
                    images.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{b64}"},
                    })
                except Exception:
                    images.append({"type": "image_url", "image_url": {"url": ref}})
            else:
                images.append({"type": "image_url", "image_url": {"url": ref}})

        return ParsedInput(
            type=InputType.IMAGE,
            content=text,
            metadata={"images": images, "image_paths": refs},
            original=text,
        )
