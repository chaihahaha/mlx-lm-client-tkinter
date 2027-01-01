"""Image attachment helpers.

An attachment stores the *canonical* ``data:<mime>;base64,...`` string exactly
once.  mlx-lm's vision prompt cache keys images by ``sha256(url)`` where
``url`` is the URL string from the request; therefore the same
:class:`Attachment` always yields a byte-identical content part, and history
files persist that exact string.  Images are never re-encoded when a request is
built.

Pillow is optional: without it, images can still be attached by file path
(MIME type inferred from the file extension or magic bytes) but thumbnails and
clipboard pasting are unavailable.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # Pillow is optional for pure text usage.
    from PIL import Image, ImageGrab  # type: ignore
except Exception:  # pragma: no cover - depends on environment
    Image = None  # type: ignore
    ImageGrab = None  # type: ignore

MIME_BY_FORMAT = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}
MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
SUPPORTED_EXTENSIONS = tuple(sorted(MIME_BY_EXT))
SUPPORTED_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")


def sniff_mime(data: bytes, filename: str = "") -> Optional[str]:
    """Best-effort MIME detection without Pillow."""

    if Image is not None:
        try:
            with Image.open(io.BytesIO(data)) as img:
                fmt = (img.format or "").upper()
            if fmt in MIME_BY_FORMAT:
                return MIME_BY_FORMAT[fmt]
            return None
        except Exception:
            # Fall through to magic sniffing (e.g. truncated or exotic files).
            pass
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    ext = os.path.splitext(filename)[1].lower()
    return MIME_BY_EXT.get(ext)


def make_data_url(data: bytes, mime: str) -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def parse_data_url(url: str) -> Tuple[str, bytes]:
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("不是 data URL")
    header, sep, payload = url.partition(",")
    if not sep or ";base64" not in header:
        raise ValueError("不是 base64 data URL")
    mime = header[len("data:") :].split(";", 1)[0] or "application/octet-stream"
    try:
        data = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise ValueError(f"data URL base64 解码失败: {exc}") from exc
    return mime, data


@dataclass(frozen=True)
class Attachment:
    """Immutable image attachment with a canonical data URL."""

    data_url: str
    mime: str
    filename: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    byte_size: Optional[int] = None

    def to_content_part(self) -> Dict[str, Any]:
        # Always return a fresh dict containing the exact same URL string.
        return {"type": "image_url", "image_url": {"url": self.data_url}}

    def to_pil(self):
        if Image is None:
            raise RuntimeError("需要安装 Pillow 才能解码图片")
        _mime, data = parse_data_url(self.data_url)
        img = Image.open(io.BytesIO(data))
        img.load()
        return img

    def thumbnail(self, max_size: Tuple[int, int] = (96, 96)):
        """Return a PIL thumbnail (copy) preserving aspect ratio."""

        if Image is None:
            return None
        img = self.to_pil()
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
        return img

    @property
    def label(self) -> str:
        name = self.filename or "image"
        if self.width and self.height:
            return f"{name} ({self.width}x{self.height})"
        return name

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        filename: str = "",
        mime: Optional[str] = None,
    ) -> "Attachment":
        if not data:
            raise ValueError("图片数据为空")
        detected = sniff_mime(data, filename)
        final_mime = mime or detected
        if final_mime is None:
            raise ValueError(
                "无法识别的图片格式（支持 PNG/JPEG/WebP/GIF/BMP/TIFF）"
            )
        width = height = None
        if Image is not None:
            try:
                with Image.open(io.BytesIO(data)) as img:
                    img.load()
                    width, height = img.size
            except Exception as exc:
                raise ValueError(f"无法解析图片: {filename or '(bytes)'}: {exc}") from exc
        return cls(
            data_url=make_data_url(data, final_mime),
            mime=final_mime,
            filename=filename,
            width=width,
            height=height,
            byte_size=len(data),
        )

    @classmethod
    def from_path(cls, path: str) -> "Attachment":
        with open(path, "rb") as fh:
            data = fh.read()
        return cls.from_bytes(data, filename=os.path.basename(path))

    @classmethod
    def from_pil(cls, image, filename: str = "clipboard.png") -> "Attachment":
        if Image is None:
            raise RuntimeError("需要安装 Pillow 才能从剪贴板/图像对象读取图片")
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return cls.from_bytes(buf.getvalue(), filename=filename, mime="image/png")

    @classmethod
    def from_data_url(cls, url: str, filename: str = "") -> "Attachment":
        mime, data = parse_data_url(url)
        return cls.from_bytes(data, filename=filename, mime=mime)


def from_clipboard() -> List[Attachment]:
    """Read image(s) from the system clipboard using PIL.ImageGrab."""

    if Image is None or ImageGrab is None:
        raise RuntimeError("需要安装 Pillow 才能从剪贴板粘贴图片")
    try:
        grabbed = ImageGrab.grabclipboard()
    except Exception as exc:
        raise RuntimeError(f"读取剪贴板失败: {exc}") from exc
    if grabbed is None:
        return []
    if isinstance(grabbed, list):
        attachments: List[Attachment] = []
        for item in grabbed:
            if isinstance(item, str) and os.path.isfile(item):
                if os.path.splitext(item)[1].lower() in MIME_BY_EXT:
                    attachments.append(Attachment.from_path(item))
        return attachments
    # PIL Image object
    return [Attachment.from_pil(grabbed)]


def save_data_url_to_temp(url: str, suffix: str = ".png") -> str:
    """Decode a data URL to a temporary file (used by tests/tools)."""

    _mime, data = parse_data_url(url)
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return path
