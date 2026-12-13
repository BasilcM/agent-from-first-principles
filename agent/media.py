"""Turn uploads into model-ready content blocks, safely.

* Trust the bytes, not the filename: the type is detected from magic bytes.
* Enforce limits before anything reaches the model: size, pixel count, PDF pages.
* Downscale big images to the model's visual-token budget yourself. Claude counts an image
  as ceil(w/28) * ceil(h/28) "visual tokens" and shrinks anything over its budget (1568 on
  the standard tier, 4784 on the high-resolution tier). Resizing first means smaller uploads,
  lower latency, predictable cost, and the same image works with other providers.
* For PDFs, also extract the text: it works with models that can't read PDFs, makes the
  document searchable, and lets you log what the model was shown.
"""
from __future__ import annotations

import base64
import io

from PIL import Image

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_EDGE = 1568           # standard tier; high-resolution tier models: 2576
MAX_VISUAL_TOKENS = 1568  # standard tier; high-resolution tier models: 4784
PATCH = 28
Image.MAX_IMAGE_PIXELS = 40_000_000  # refuse decompression bombs


class MediaError(ValueError):
    pass


def sniff(data: bytes) -> str | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:5] == b"%PDF-":
        return "application/pdf"
    return None


def visual_tokens(w: int, h: int) -> int:
    return -(-w // PATCH) * -(-h // PATCH)


def fit_size(w: int, h: int, max_edge: int = MAX_EDGE, max_tokens: int = MAX_VISUAL_TOKENS) -> tuple[int, int]:
    """Largest aspect-preserving size within both the edge and the visual-token limits."""
    if max(w, h) <= max_edge and visual_tokens(w, h) <= max_tokens:
        return w, h
    lo, hi = 1, min(max(w, h), max_edge)
    while lo < hi:  # binary search on the long edge
        mid = (lo + hi + 1) // 2
        sw, sh = (mid, max(1, round(h * mid / w))) if w >= h else (max(1, round(w * mid / h)), mid)
        if visual_tokens(sw, sh) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return (lo, max(1, round(h * lo / w))) if w >= h else (max(1, round(w * lo / h)), lo)


def image_block(data: bytes, name: str = "") -> dict:
    if len(data) > MAX_IMAGE_BYTES:
        raise MediaError(f"{name or 'image'} is larger than 5 MB")
    mt = sniff(data)
    if mt not in ("image/png", "image/jpeg", "image/webp"):
        raise MediaError(f"{name or 'file'} isn't a PNG, JPEG or WebP image")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Image.DecompressionBombError:
        raise MediaError("image has too many pixels") from None
    except Exception:
        raise MediaError(f"{name or 'image'} couldn't be opened; it may be damaged") from None
    meta = {"width": im.width, "height": im.height}
    caption = im.info.get("Description") if hasattr(im, "info") else None  # test fixtures only
    if caption:
        meta["caption"] = caption
    target = fit_size(im.width, im.height)
    if target != im.size:
        im = im.convert("RGB").resize(target, Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        data, mt = buf.getvalue(), "image/jpeg"
        meta.update(resized_to=list(im.size))
    meta["visual_tokens"] = visual_tokens(*im.size)
    return {"type": "image", "media_type": mt, "data": base64.b64encode(data).decode(), "meta": meta,
            "name": name}


def document_block(data: bytes, name: str = "") -> dict:
    if len(data) > MAX_PDF_BYTES:
        raise MediaError(f"{name or 'PDF'} is larger than 10 MB")
    if sniff(data) != "application/pdf":
        raise MediaError(f"{name or 'file'} isn't a PDF")
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise MediaError(f"{name or 'PDF'} is password-protected")
        pages = len(reader.pages)
    except MediaError:
        raise
    except Exception:
        raise MediaError(f"{name or 'PDF'} couldn't be read; it may be damaged") from None
    if pages > MAX_PDF_PAGES:
        raise MediaError(f"{name or 'PDF'} has {pages} pages; the limit is {MAX_PDF_PAGES}")
    text = "\n".join((p.extract_text() or "") for p in reader.pages)[:20000]
    return {"type": "document", "media_type": "application/pdf", "data": base64.b64encode(data).decode(),
            "text": text, "pages": pages, "name": name}


def from_upload(data: bytes, name: str = "") -> dict:
    kind = sniff(data)
    if kind == "application/pdf":
        return document_block(data, name)
    if kind:
        return image_block(data, name)
    raise MediaError(f"{name or 'file'}: only images (PNG, JPEG, WebP) and PDFs are supported")
