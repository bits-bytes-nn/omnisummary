"""AWS's release notes as its What's New page lists them (aws.amazon.com/new): the page's own public JSON,
newest first, read back to the run's window. Every announcement carries the page's tags (product,
category), and the edition keeps the ones carrying a configured tag."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from domain.models import CollectedItem, generate_item_id
from shared import SourceType, logger, retry_async
from shared.config import AWSWhatsNewCollectorConfig

from .base import (
    FEED_FETCH_HEADERS,
    RETRIABLE_STATUS_CODES,
    BaseCollector,
    TransientStatusError,
    cutoff_datetime,
    in_collection_window,
)

API_URL = "https://aws.amazon.com/api/dirs/items/search"
SITE_URL = "https://aws.amazon.com"
PUBLISHER = "AWS What's New"
_DIRECTORY = "whats-new-v2"
# The API's own maximum page size.
_PAGE_SIZE = 100
_PRODUCT_NAMESPACE = "general-products"


class AWSWhatsNewCollector(BaseCollector):
    """One origin per product (max_per_origin keeps one service from taking the pool)."""

    config: AWSWhatsNewCollectorConfig

    async def collect(self) -> list[CollectedItem]:
        wanted = set(self.config.include_tags)
        if not wanted:
            return []
        cutoff = cutoff_datetime(self.config.lookback_hours, self.reference_time)
        items: list[CollectedItem] = []
        rows_seen = dated = 0
        async with httpx.AsyncClient(
            headers=FEED_FETCH_HEADERS, timeout=self.config.request_timeout, follow_redirects=True
        ) as client:
            for page in range(self.config.max_pages):
                rows = await self._page(client, page)
                rows_seen += len(rows)
                dated += sum(1 for row in rows if _posted(row) is not None)
                items += [item for row in rows if (item := self._to_item(row, wanted)) is not None]
                oldest = min((stamp for row in rows if (stamp := _posted(row)) is not None), default=None)
                if len(rows) < _PAGE_SIZE or (oldest is not None and oldest < cutoff):
                    break
                await asyncio.sleep(self.config.page_delay_sec)
            else:
                logger.warning(
                    "AWS What's New still had announcements inside the window after %d pages; older ones were not read",
                    self.config.max_pages,
                )
        if rows_seen and not dated:
            # Rows came back without a readable date: the API changed shape, which is not a quiet week.
            raise ValueError(f"AWS What's New returned {rows_seen} announcements with no readable postDateTime")
        # Pages are cut by offset on a list that grows while it is read, so a boundary row can come twice.
        unique = list({item.url: item for item in items}.values())
        logger.info("AWS What's New: %d of %d announcements carry a configured tag", len(unique), rows_seen)
        return unique

    async def _page(self, client: httpx.AsyncClient, page: int) -> list[dict[str, Any]]:
        async def _call() -> list[dict[str, Any]]:
            resp = await client.get(
                API_URL,
                params={
                    "item.directoryId": _DIRECTORY,
                    "sort_by": "item.additionalFields.postDateTime",
                    "sort_order": "desc",
                    "size": _PAGE_SIZE,
                    "item.locale": "en_US",
                    "page": page,
                },
            )
            if resp.status_code in RETRIABLE_STATUS_CODES:
                raise TransientStatusError(f"AWS What's New page {page} returned {resp.status_code}")
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
                raise ValueError(f"AWS What's New page {page} answered without an items list")
            return payload["items"]

        return await retry_async(
            _call,
            max_retries=self.config.max_retries,
            backoff_sec=self.config.retry_backoff_sec,
            retry_on=(httpx.TransportError, TransientStatusError),
            description=f"AWS What's New page {page}",
        )

    def _to_item(self, row: dict[str, Any], wanted: set[str]) -> CollectedItem | None:
        fields = (row.get("item") or {}).get("additionalFields") or {}
        tags = _tags(row)
        published = _posted(row)
        title = str(fields.get("headline") or "").strip()
        path = str(fields.get("headlineUrl") or "").strip()
        # A configured tag keeps a row; so does a row with no product tag at all (AWS left "Introducing the new
        # Amazon Bedrock console" untagged, 12-07): the ranker's rubric, not the tag list, judges those.
        has_product_tag = any(tag.startswith(f"{_PRODUCT_NAMESPACE}#") for tag in tags)
        if not (title and path and (wanted & set(tags) or not has_product_tag)):
            return None
        if not in_collection_window(
            published, lookback_hours=self.config.lookback_hours, reference_time=self.reference_time
        ):
            return None
        url = urljoin(SITE_URL, path)
        body = BeautifulSoup(str(fields.get("postBody") or ""), "html.parser").get_text(" ", strip=True)
        products = [tag.split("#", 1)[1] for tag in tags if tag.startswith(f"{_PRODUCT_NAMESPACE}#")]
        return CollectedItem(
            item_id=generate_item_id(url),
            source_type=SourceType.ANNOUNCEMENT,
            title=title,
            url=url,
            text=body,
            published_at=published,
            metadata={"publisher": PUBLISHER, "products": products, "tags": tags},
        )


def _posted(row: dict[str, Any]) -> datetime | None:
    stamp = ((row.get("item") or {}).get("additionalFields") or {}).get("postDateTime")
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")) if stamp else None
    except ValueError:
        return None


def _tags(row: dict[str, Any]) -> list[str]:
    """The announcement's tag ids without the directory prefix ("general-products#amazon-bedrock")."""
    prefix = f"{_DIRECTORY}#"
    return [
        tag_id.removeprefix(prefix)
        for tag in row.get("tags") or []
        if isinstance(tag, dict) and (tag_id := str(tag.get("id") or "")).startswith(prefix)
    ]
