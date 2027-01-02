from __future__ import annotations

import asyncio
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from domain.models import ImageAsset
from shared import logger
from shared.constants import BROWSER_USER_AGENT

from .public_fetch import open_public

_BROWSER_HEADERS = {"User-Agent": BROWSER_USER_AGENT}
# og:image / twitter:image, in preference order.
_META_IMAGE_KEYS = (
    ("property", "og:image"),
    ("property", "og:image:url"),
    ("name", "twitter:image"),
    ("name", "twitter:image:src"),
)
# The image types Meta documents as supported for Threads image posts.
_CONTENT_TYPE_EXT = {"image/jpeg": "jpg", "image/png": "png"}
_RENDERABLE_IMAGE_TYPES = frozenset(_CONTENT_TYPE_EXT)


def extension_for(content_type: str) -> str:
    """File extension for an image MIME type, defaulting to 'png'."""
    return _CONTENT_TYPE_EXT.get(content_type.split(";")[0].strip().lower(), "png")


def _meta_content(tag) -> str:
    """A meta tag's `content`. BeautifulSoup may return a list for multi-valued attributes,
    so coerce to a single string."""
    if not tag:
        return ""
    content = tag.get("content") or ""
    if isinstance(content, list):
        content = content[0] if content else ""
    return content.strip()


def _extract_image_url(html: str, page_url: str) -> tuple[str, str]:
    """Return (image_url, alt) from a page's OpenGraph/Twitter card meta tags. Relative
    image URLs are resolved against the page URL. Returns ("", "") when none is present."""
    soup = BeautifulSoup(html, "html.parser")
    for attr, value in _META_IMAGE_KEYS:
        content = _meta_content(soup.find("meta", attrs={attr: value}))
        if content:
            alt_tag = soup.find("meta", attrs={"property": "og:title"}) or soup.find(
                "meta", attrs={"name": "twitter:title"}
            )
            return urljoin(page_url, content), _meta_content(alt_tag)
    return "", ""


async def fetch_og_image(url: str, *, timeout: int, max_bytes: int) -> ImageAsset | None:
    """Fetch a page's representative image (og:image / twitter:image) and download its bytes.
    Best-effort: any network error, missing tag, non-image content-type, or oversize image
    returns None. Never raises to the caller. `timeout` bounds the page fetch and the image download
    EACH as a whole: httpx's timeout is per read, so a server trickling a byte at a time held the
    agent's tool call indefinitely."""
    try:
        return await _fetch(url, timeout=timeout, max_bytes=max_bytes)
    except Exception as e:
        logger.info("Failed to fetch og:image for '%s': %s", url, str(e) or type(e).__name__)
        return None


async def _fetch(url: str, *, timeout: int, max_bytes: int) -> ImageAsset | None:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, headers=_BROWSER_HEADERS) as client:
        async with asyncio.timeout(timeout), open_public(client, url) as resp:
            resp.raise_for_status()
            body = await _read_capped(resp, max_bytes)
            html, page_url = body.decode(resp.encoding or "utf-8", errors="replace"), str(resp.url)
        image_url, alt = _extract_image_url(html, page_url)
        if not image_url:
            logger.info("No og:image found for '%s'", url)
            return None

        async with asyncio.timeout(timeout), open_public(client, image_url) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type not in _RENDERABLE_IMAGE_TYPES:
                logger.info("og:image for '%s' is not a renderable image (%s)", url, content_type or "unknown")
                return None
            data = await _read_capped(resp, max_bytes)
        if not data:
            logger.info("og:image for '%s' was empty", url)
            return None
        return ImageAsset(data=data, source_url=url, image_url=image_url, content_type=content_type, alt=alt)


async def _read_capped(resp: httpx.Response, max_bytes: int) -> bytes:
    """The body, given up on mid-download once it outgrows `max_bytes` instead of being buffered whole first."""
    declared = resp.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_bytes:
        raise ValueError(f"declares {declared} bytes, over the {max_bytes} limit")
    body = bytearray()
    async for chunk in resp.aiter_bytes():
        body += chunk
        if len(body) > max_bytes:
            raise ValueError(f"exceeded {max_bytes} bytes")
    return bytes(body)
