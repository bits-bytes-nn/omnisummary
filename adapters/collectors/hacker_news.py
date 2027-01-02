"""Hacker News stories its readers voted up, from the site's public search API (hn.algolia.com, no key)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
from bs4 import BeautifulSoup

from domain.models import CollectedItem
from shared import SourceType, logger, retry_async
from shared.config import HackerNewsCollectorConfig

from .base import (
    FEED_FETCH_HEADERS,
    RETRIABLE_STATUS_CODES,
    BaseCollector,
    TransientStatusError,
    cutoff_datetime,
    in_collection_window,
)
from .pages import add_page_text, refused_urls

API_URL = "https://hn.algolia.com/api/v1/search_by_date"
DISCUSSION_URL = "https://news.ycombinator.com/item?id="
# The API's own maximum page size; a run's window holds well under a hundred stories at the default points.
_PAGE_SIZE = 1000


class HackerNewsCollector(BaseCollector):
    """One request lists the window's stories with at least `min_points`. A story is a link to somebody else's page,
    so the item carries that page's URL and text; a post written on Hacker News itself carries its own."""

    config: HackerNewsCollectorConfig

    async def collect(self) -> list[CollectedItem]:
        hits = await self._stories()
        stories = [item for hit in hits if (item := self._to_item(hit)) is not None]
        if hits and not stories:
            raise ValueError(f"Hacker News returned {len(hits)} stories and none could be read")
        items = [
            it
            for it in stories
            if in_collection_window(
                it.published_at, lookback_hours=self.config.lookback_hours, reference_time=self.reference_time
            )
        ]
        links = [it for it in items if not it.url.startswith(DISCUSSION_URL)]
        refused = await refused_urls(links)
        await add_page_text([it for it in links if it.url not in refused], stage="hacker-news-fill")
        # A story with no text is a title alone: nothing to score it by and nothing to write it from.
        opened = [it for it in items if it.url not in refused]
        readable = [it for it in opened if it.text.strip()]
        logger.info(
            "Hacker News: %d stories at %d+ points, %d refused by the page check, %d without any text",
            len(items),
            self.config.min_points,
            len(items) - len(opened),
            len(opened) - len(readable),
        )
        return readable

    async def _stories(self) -> list[dict[str, Any]]:
        since = int(cutoff_datetime(self.config.lookback_hours, self.reference_time).timestamp())
        until = int((self.reference_time or datetime.now(UTC)).timestamp())

        async def _call() -> list[dict[str, Any]]:
            async with httpx.AsyncClient(headers=FEED_FETCH_HEADERS, timeout=self.config.request_timeout) as client:
                resp = await client.get(
                    API_URL,
                    params={
                        "tags": "story",
                        "numericFilters": f"created_at_i>={since},created_at_i<={until},points>={self.config.min_points}",
                        "hitsPerPage": _PAGE_SIZE,
                    },
                )
            if resp.status_code in RETRIABLE_STATUS_CODES:
                raise TransientStatusError(f"Hacker News search returned {resp.status_code}")
            if resp.status_code != 200:
                # Not raise_for_status: its message carries the query's moving timestamp, and a source that fails the
                # same way every day would then alert as a new failure every day.
                raise RuntimeError(f"Hacker News search returned {resp.status_code}")
            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
                raise ValueError("Hacker News search answered without a hits list")
            return payload["hits"]

        return await retry_async(
            _call,
            max_retries=self.config.max_retries,
            backoff_sec=self.config.retry_backoff_sec,
            retry_on=(httpx.TransportError, TransientStatusError),
            description="Hacker News search",
        )

    def _to_item(self, hit: dict[str, Any]) -> CollectedItem | None:
        story_id, title, created = hit.get("objectID"), str(hit.get("title") or "").strip(), hit.get("created_at_i")
        if not (story_id and title and isinstance(created, int)):
            return None
        return CollectedItem(
            item_id=f"hn_{story_id}",
            source_type=SourceType.HACKER_NEWS,
            title=title,
            url=str(hit.get("url") or "") or f"{DISCUSSION_URL}{story_id}",
            text=BeautifulSoup(str(hit.get("story_text") or ""), "html.parser").get_text(" ", strip=True),
            published_at=datetime.fromtimestamp(created, UTC),
            metadata={"points": hit.get("points") or 0},
        )
