"""Multi-modal perception adapter for images, files, and rich content."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MultimodalContent:
    """A piece of multi-modal content ready for LLM consumption.

    Attributes:
        type: Content type (text, image_url, etc.).
        data: The content data (text string or image URL dict).
        metadata: Additional metadata.
    """

    type: str
    data: str | dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


class MultimodalAdapter:
    """Adapts various input types for multi-modal LLM consumption.

    Handles:
    - Image encoding (base64 from path)
    - File content extraction
    - Content size validation

    Usage:
        adapter = MultimodalAdapter()
        content = adapter.encode_image("/tmp/photo.png")
    """

    # File size limits
    MAX_IMAGE_SIZE_MB = 20
    MAX_FILE_SIZE_MB = 50

    # Supported image formats
    SUPPORTED_IMAGE_FORMATS = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
    }

    def encode_image(self, source: str | Path) -> MultimodalContent:
        """Encode an image for multi-modal LLM consumption.

        Args:
            source: File path or base64 data URL.

        Returns:
            MultimodalContent with base64-encoded image data.
        """
        source_str = str(source)

        # Already a data URL?
        if source_str.startswith("data:image/"):
            return MultimodalContent(
                type="image_url",
                data={"type": "image_url", "image_url": {"url": source_str}},
                metadata={"source": "data_url"},
            )

        # File path
        path = Path(source_str)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {source_str}")

        if path.stat().st_size > self.MAX_IMAGE_SIZE_MB * 1024 * 1024:
            raise ValueError(
                f"Image too large: {path.stat().st_size} bytes "
                f"(max {self.MAX_IMAGE_SIZE_MB}MB)"
            )

        suffix = path.suffix.lower().lstrip(".")
        media_type = self.SUPPORTED_IMAGE_FORMATS.get(suffix)

        if media_type is None:
            raise ValueError(
                f"Unsupported image format: {suffix}. "
                f"Supported: {list(self.SUPPORTED_IMAGE_FORMATS.keys())}"
            )

        image_bytes = path.read_bytes()
        b64_data = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{media_type};base64,{b64_data}"

        return MultimodalContent(
            type="image_url",
            data={"type": "image_url", "image_url": {"url": data_url}},
            metadata={
                "source": str(path),
                "media_type": media_type,
                "size_bytes": len(image_bytes),
            },
        )

    def extract_file_content(self, path: str | Path) -> MultimodalContent:
        """Extract text content from a file.

        Args:
            path: Path to the file.

        Returns:
            MultimodalContent with file text.
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.stat().st_size > self.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise ValueError(
                f"File too large: {path.stat().st_size} bytes "
                f"(max {self.MAX_FILE_SIZE_MB}MB)"
            )

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = f"[Binary file: {path.name} ({path.stat().st_size} bytes)]"

        return MultimodalContent(
            type="text",
            data=text,
            metadata={
                "source": str(path),
                "file_name": path.name,
                "size_bytes": path.stat().st_size,
            },
        )

    def encode_images_batch(self, sources: list[str | Path]) -> list[MultimodalContent]:
        """Encode multiple images in batch."""
        return [self.encode_image(s) for s in sources]

    def to_message_content(
        self, text: str, images: list[MultimodalContent] | None = None
    ) -> str | list[dict[str, Any]]:
        """Build message content for the LLM API.

        If images are provided, returns a multi-part content array.
        Otherwise returns a plain string.

        Args:
            text: The text content.
            images: Optional list of encoded images.

        Returns:
            Either a string (text-only) or list of content parts.
        """
        if not images:
            return text

        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for img in images:
            parts.append(img.data)  # type: ignore[arg-type]
        return parts
