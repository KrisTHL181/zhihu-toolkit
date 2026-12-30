"""Image download and transcoding shared by the browse and agora commands.

The Zhihu CDN answers with whatever was uploaded — a JPEG screenshot, a PNG
with transparency, an animated GIF, or an anti-hotlink HTML page behind an
``image/jpeg`` URL.  Two consumers need the same repairs before an image can be
handed to a multimodal model: the browse ``--images`` path, which turns an
article's pictures into MCP image content blocks, and agora AI voting, which
attaches a reported comment's pictures to its prompt.

Both reach :func:`collect_markdown_images` (browse) or :func:`fetch_images` and
:func:`transcode_for_llm` (agora).  Pillow and lxml are imported lazily because
this module sits on the ``zhihu`` CLI startup path.
"""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from html import unescape
from urllib.parse import urlparse

from zhihu_cli.content.handlers.requests import session
from zhihu_cli.content.utils.llm_config import DEFAULT_MAX_IMAGE_SIDE

#: Upper bound on how many images one command attaches to a result.
MAX_IMAGES = 4
#: Images larger than this are skipped rather than ballooning the payload.
MAX_IMAGE_BYTES = 8 * 1024 * 1024
#: Longest side an image may keep for an MCP/browse client, in pixels.
#: Claude Code scales inline copies to roughly this size anyway.
MAX_IMAGE_SIDE = 1568
#: Images smaller than this on their longest side are inline icons/emoticons.
MIN_IMAGE_SIDE = 64
#: JPEG quality used when re-encoding a browse image.
JPEG_QUALITY = 85

#: ``![alt](url)`` — Zhihu's Markdown image reference.
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
#: An ``<img>`` tag; the source and alt are pulled out separately.
_HTML_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_HTML_SRC_RE = re.compile(r"""\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_HTML_ALT_RE = re.compile(r"""\balt\s*=\s*["']([^"']*)["']""", re.IGNORECASE)

#: URL suffix → MIME type, used when the response carries no usable header.
_IMAGE_MIME_BY_EXT: tuple[tuple[str, str], ...] = (
    (".png", "image/png"),
    (".gif", "image/gif"),
    (".webp", "image/webp"),
    (".bmp", "image/bmp"),
    (".jpeg", "image/jpeg"),
    (".jpg", "image/jpeg"),
)

#: Hosts whose images the authenticated session may be pointed at.
_ZHIHU_HOSTS: tuple[str, ...] = ("zhihu.com", "zhimg.com")

_pil_image_mod = None


def _pil_image():
    """Import and cache the ``PIL.Image`` module on first use.

    ``Pillow`` is a heavy C-extension dependency used only when an image has
    to be re-encoded, so it is pulled in lazily rather than at module import
    time — this module is on the ``zhihu`` CLI startup path.

    :returns: The ``PIL.Image`` module.
    """
    global _pil_image_mod
    if _pil_image_mod is None:
        from PIL import Image as _pil_image_mod
    return _pil_image_mod


@dataclass(frozen=True)
class ImageAttachment:
    """An image held in memory as raw bytes.

    :param url: The CDN URL the bytes were downloaded from.
    :param data: The image bytes as received, or the re-encoded bytes.
    :param mime: Best-guess MIME type for *data*.
    :param alt: Markdown alt text, when the reference carried any.
    """

    url: str
    data: bytes
    mime: str
    alt: str = ""

    def to_data_url(self) -> str:
        """Render the image as a base64 ``data:`` URL.

        :returns: A data URL suitable for a multimodal LLM message.
        """
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode('ascii')}"

    def to_payload(self) -> dict[str, str]:
        """Render the image as the JSON object the browse commands emit.

        :returns: ``mime_type``, base64 ``data``, ``alt``, and ``url`` keys.
        """
        return {
            "mime_type": self.mime,
            "data": base64.b64encode(self.data).decode("ascii"),
            "alt": self.alt,
            "url": self.url,
        }


def is_zhihu_image_url(url: str) -> bool:
    """Return whether *url* points at a Zhihu-controlled image host.

    Only ``*.zhihu.com`` and ``*.zhimg.com`` (and the bare domains) are
    allowed: the download goes through the authenticated session, so an
    answer embedding an arbitrary URL must not make it fetch that URL.

    :param url: Candidate image URL.
    :returns: True when the URL is absolute HTTP(S) on an allowed host.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return any(host == domain or host.endswith("." + domain) for domain in _ZHIHU_HOSTS)


def extract_markdown_image_urls(markdown: str) -> list[tuple[str, str]]:
    """Extract image references from Markdown and embedded HTML.

    Both ``![alt](url)`` and ``<img src="url" alt="...">`` are recognised, in
    document order.  References are de-duplicated by URL and limited to Zhihu
    hosts; ``data:`` and relative URLs are dropped.

    :param markdown: Markdown text that may contain image references.
    :returns: ``(url, alt)`` pairs in document order, de-duplicated by URL.
    """
    refs: list[tuple[int, str, str]] = []
    for match in _MD_IMAGE_RE.finditer(markdown):
        refs.append((match.start(), unescape(match.group(2)), unescape(match.group(1))))
    for match in _HTML_IMG_TAG_RE.finditer(markdown):
        tag = match.group(0)
        src = _HTML_SRC_RE.search(tag)
        if src is None:
            continue
        alt = _HTML_ALT_RE.search(tag)
        refs.append((match.start(), unescape(src.group(1)), unescape(alt.group(1)) if alt else ""))

    refs.sort(key=lambda ref: ref[0])
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _, url, alt in refs:
        url = url.strip()
        if not url or url in seen or not is_zhihu_image_url(url):
            continue
        seen.add(url)
        pairs.append((url, alt))
    return pairs


def _guess_image_mime(url: str, content_type: str) -> str:
    """Pick an image MIME type, preferring the response header over the URL suffix.

    :param url: URL the bytes came from.
    :param content_type: The response's ``Content-Type`` header, if any.
    :returns: A MIME type that Pillow and MCP clients understand.
    """
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime.startswith("image/"):
        return "image/jpeg" if mime == "image/jpg" else mime
    path = url.split("?")[0].lower()
    for ext, guess in _IMAGE_MIME_BY_EXT:
        if path.endswith(ext):
            return guess
    return "image/jpeg"


def fetch_image(
    url: str,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    timeout: int = 15,
) -> ImageAttachment | None:
    """Download one image, keeping its bytes and guessed MIME type.

    The request goes through the shared authenticated :data:`session`, so the
    Zhihu CDN sees the same cookies and headers as every other request.
    Downloads that fail, come back empty, exceed *max_bytes*, or point outside
    the Zhihu hosts are skipped.

    :param url: Image URL.
    :param max_bytes: Skip any image larger than this many bytes.
    :param timeout: Request timeout in seconds.
    :returns: The downloaded image, or None when it could not be kept.
    """
    if not is_zhihu_image_url(url):
        return None
    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        body = response.content
    except Exception:
        return None
    if not body or len(body) > max_bytes:
        return None
    mime = _guess_image_mime(url, response.headers.get("content-type", ""))
    return ImageAttachment(url=url, data=body, mime=mime)


def fetch_images(
    urls: Iterable[str],
    *,
    max_images: int = MAX_IMAGES,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> list[ImageAttachment]:
    """Download up to *max_images* images, in the order given.

    References outside the Zhihu hosts are ignored; failed downloads are
    skipped without affecting the rest.

    :param urls: Image URLs, typically from a handler's extraction helper.
    :param max_images: Maximum number of URLs to try.
    :param max_bytes: Skip any image larger than this many bytes.
    :returns: Downloaded images ready to attach to a message.
    """
    candidates = [url for url in urls if is_zhihu_image_url(url)][:max_images]
    images: list[ImageAttachment] = []
    for url in candidates:
        image = fetch_image(url, max_bytes=max_bytes)
        if image is not None:
            images.append(image)
    return images


def transcode_for_llm(
    image: ImageAttachment,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    max_side: int = DEFAULT_MAX_IMAGE_SIDE,
    min_side: int = 0,
    quality: int = 90,
) -> ImageAttachment | None:
    """Re-encode an image in memory so a multimodal LLM will accept it.

    Two things trip the model up, and both are repaired here. The Zhihu CDN
    sometimes answers with something that is not a decodable picture — an
    anti-hotlink HTML page, say — while the URL suffix still claims
    ``image/jpeg``; and content pictures are often screenshots of a whole
    thread, tall enough to blow past the model's per-side limit. The bytes are
    decoded with Pillow, re-encoded in a format the model accepts, and scaled
    down if any side is still too long.

    The work happens entirely in memory: no temporary file, no download
    directory, no disk write.

    Pictures carrying transparency become PNG; everything else (including
    CMYK and palette images) becomes JPEG. An animated GIF contributes its
    first frame only.

    :param image: An image as downloaded by :func:`fetch_image`.
    :param max_bytes: Give up when the re-encoded result exceeds this size.
    :param max_side: Scale down until the longest side fits this many pixels.
    :param min_side: Reject images whose longest side is below this many
        pixels.  ``0`` disables the check.
    :param quality: JPEG quality for re-encoded photos.
    :returns: A new :class:`ImageAttachment` with the same URL and alt text
        and the re-encoded bytes, or None when the input cannot be decoded or
        encoded, is too small, is too large after encoding, or when Pillow
        itself is unavailable.
    """
    try:
        pil_image = _pil_image()
        with pil_image.open(io.BytesIO(image.data)) as opened:
            has_alpha = opened.mode in ("RGBA", "LA") or (opened.mode == "P" and "transparency" in opened.info)
            reencoded = opened.convert("RGBA" if has_alpha else "RGB")
        width, height = reencoded.size
        if min_side > 0 and max(width, height) < min_side:
            return None
        mime, fmt, save_kwargs = ("image/png", "PNG", {}) if has_alpha else ("image/jpeg", "JPEG", {"quality": quality})
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / longest
            reencoded = reencoded.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                pil_image.Resampling.LANCZOS,
            )
        buffer = io.BytesIO()
        reencoded.save(buffer, format=fmt, **save_kwargs)
        data = buffer.getvalue()
    except Exception:
        return None
    if len(data) > max_bytes:
        return None
    return ImageAttachment(url=image.url, data=data, mime=mime, alt=image.alt)


def collect_markdown_images(
    markdown: str,
    *,
    max_images: int = MAX_IMAGES,
    max_side: int = MAX_IMAGE_SIDE,
    min_side: int = MIN_IMAGE_SIDE,
    quality: int = JPEG_QUALITY,
) -> tuple[list[ImageAttachment], list[dict[str, str]]]:
    """Download and transcode a Markdown document's images for a client.

    References are walked in order, fetched one at a time, and stopped after
    *max_images* have been kept.  Every reference that does not end up in the
    result — later references past the cap, failed downloads, images below
    *min_side*, and undecodable bytes — is counted as skipped.

    :param markdown: Markdown text that may contain image references.
    :param max_images: Maximum number of images to keep.
    :param max_side: Scale each image down to fit this longest side.
    :param min_side: Reject images smaller than this on their longest side.
    :param quality: JPEG quality for re-encoded photos.
    :returns: ``(images, skipped)`` — the attachments and skipped references
        with URL, alt text and reason, in document order.
    """
    images: list[ImageAttachment] = []
    skipped: list[dict[str, str]] = []
    for url, alt in extract_markdown_image_urls(markdown):
        if len(images) >= max_images:
            skipped.append({"url": url, "alt": alt, "reason": "max_images"})
            continue
        image = fetch_image(url)
        if image is None:
            skipped.append({"url": url, "alt": alt, "reason": "download_failed"})
            continue
        if alt:
            image = ImageAttachment(url=image.url, data=image.data, mime=image.mime, alt=alt)
        converted = transcode_for_llm(
            image,
            max_side=max_side,
            min_side=min_side,
            quality=quality,
        )
        if converted is None:
            skipped.append({"url": url, "alt": alt, "reason": "too_small_or_undecodable"})
            continue
        images.append(converted)
    return images, skipped
