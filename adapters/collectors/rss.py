from __future__ import annotations

import asyncio
import statistics
from collections import Counter
from datetime import datetime
from urllib.parse import urlparse

from adapters.research_backends import access_controlled, extract_pages
from domain.models import CollectedItem
from shared import SourceType, logger
from shared.config import RSSCollectorConfig

from .base import (
    BaseCollector,
    capped_before_window,
    feed_entry_content,
    feed_text,
    fetch_feed_with_retry,
    gather_collector_results,
    parse_feed_entries,
)

# Feed text shorter than this is a teaser, not the post. Measured on the live feeds: the
# thin primary-source summaries ran to a median of 19 (research.google) and 149 (openai.com) chars,
# while Simon Willison's feed ships whole posts as the summary (median 1712), which the page text
# would only replace with navigation and footer; GeekNews cuts its <content> at about 320.
THIN_SUMMARY_MAX_CHARS = 500
# Metadata flag on an entry whose feed carried no <content>, only a summary.
SUMMARY_ONLY_FLAG = "summary_only"
# Metadata flag on an entry from a feed whose <content> is cut short as a rule (its median <content> this run is
# under THIN_SUMMARY_MAX_CHARS; GeekNews about 310 on every entry). Judged per FEED: a full-content feed's short
# entries are complete articles (Chosun's flashes), and checking each one's page would hit a Korean press host per
# article (an Einfomax WAF ban came from exactly that, docs/design.md 수집 원칙).
CUT_SHORT_FLAG = "cut_short_content"


class RSSCollector(BaseCollector):
    config: RSSCollectorConfig

    def __init__(self, config: RSSCollectorConfig, *, reference_time: datetime | None = None) -> None:
        super().__init__(config, reference_time=reference_time)
        # Feeds whose own entry cap ended before the window start this run: {url: (entries, hours spanned)}.
        self._capped: dict[str, tuple[int, float]] = {}

    async def collect(self) -> list[CollectedItem]:
        if not self.config.feeds:
            logger.info("No RSS feeds configured, skipping")
            return []

        # Bound the fan-out: max_concurrency feeds are in flight at a time, so the collector's
        # worst case is ceil(feeds / max_concurrency) * (max_retries * request_timeout + backoff),
        # which has to stay inside the digest Lambda's 15-minute budget. The semaphore is created
        # HERE (on the running loop, never at import/__init__). Mirrors rsshub.max_concurrency.
        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        self._capped = {}
        tasks = [self._collect_feed(feed_url, semaphore) for feed_url in self.config.feeds]
        result = await gather_collector_results(tasks, labels=self.config.feeds, raise_if_all_failed=True)
        logger.info(
            "RSS collector gathered %d items total from %d/%d feeds (%d failed, %d empty)",
            len(result.items),
            result.total - result.failed - result.empty,
            result.total,
            result.failed,
            result.empty,
        )
        # A partial outage that still returns items is neither OK nor FAILED: without this, RSS
        # could shrink to a couple of live feeds and the health report would call it healthy.
        self.record_run_health(
            total=result.total,
            failed=result.failed,
            empty=result.empty,
            what="feeds",
        )
        if self._capped:
            # The feed's own entry cap, not this window, decided what was offered: the earlier posts are lost.
            logger.warning(
                "RSS: %d feed(s) list fewer entries than the %dh window holds, so earlier posts were never offered: %s",
                len(self._capped),
                self.config.lookback_hours,
                "; ".join(f"{url} ({n} entries over {span:.1f}h)" for url, (n, span) in sorted(self._capped.items())),
            )
        return await self._fill_thin(result.items)

    @staticmethod
    async def _fill_thin(items: list[CollectedItem]) -> list[CollectedItem]:
        """Add the page text to entries whose feed text is thin. Several primary-source feeds (DeepMind,
        Google Research, Hugging Face) carry an empty or one-line description, and the ranker then scored a
        title alone: an empty "Gemini 4 Argon" post scored 0.84 and shipped as a one-sentence story. A feed's
        <content> can be cut short too (GeekNews: about 320 characters), so the length decides, not which
        feed field the text came from. The feed text alone stays when the page reads shorter or not at all.

        Only two kinds of thin entry are filled: a summary-only entry, and an entry of a feed that cuts its
        <content> short as a rule (CUT_SHORT_FLAG, judged per feed). A short entry of a full-content feed is a
        complete article and stays as is.

        A cut-short <content> is also how a newsletter feed carries a paid post's preview, so those pages go
        through the ranker's paid check (`access_controlled(refusals=False)`, the same source of truth) first
        and a page that declares itself paid is not extracted. Summary-only entries are not checked: hundreds
        a run on a few Korean press hosts, enough to trip a publisher's WAF (docs/design.md, 수집 원칙)."""
        thin = [
            it
            for it in items
            if len(it.text) < THIN_SUMMARY_MAX_CHARS
            and (it.metadata.get(SUMMARY_ONLY_FLAG) or it.metadata.get(CUT_SHORT_FLAG))
        ]
        if not thin:
            return items
        cut_short = [it.url for it in thin if it.metadata.get(CUT_SHORT_FLAG)]
        paid = await access_controlled(cut_short, refusals=False) if cut_short else set()
        to_fill = [it for it in thin if it.url not in paid]
        pages = await extract_pages(list(dict.fromkeys(it.url for it in to_fill))) if to_fill else {}
        filled = added = 0
        for item in to_fill:
            page = pages.get(item.url, "")
            if len(page) > len(item.text):
                added += len(page)
                # The publisher's own summary stays first: a news page opens on menus and other stories'
                # headlines (mk, edaily: the article began past char 1,500 on 81 of 100 pages), and the
                # ranker reads only the opening of the text.
                item.text = f"{item.text.strip()}\n\n{page}" if item.text.strip() else page
                filled += 1
        checked_hosts = Counter(urlparse(url).netloc for url in cut_short)
        logger.info(
            "RSS: added the page text to %d of %d thin feed items (+%d chars; %d with a cut-short <content>, "
            "%d of them declared paid and left as is; page checks per host: %s)",
            filled,
            len(thin),
            added,
            len(cut_short),
            len(paid),
            dict(checked_hosts.most_common()) or "none",
        )
        return items

    async def _collect_feed(self, feed_url: str, semaphore: asyncio.Semaphore) -> list[CollectedItem]:
        async with semaphore:
            logger.info("Collecting posts from feed '%s'", feed_url)
            # A hung fetch and a 429/5xx are transient: a single blip used to drop the whole feed's
            # items for the day. A dead feed (403/404, unparseable body) is a verdict retrying cannot
            # change, so it raises straight out — and raising (rather than returning []) is what lets
            # gather_collector_results report a whole-source outage as FAILED.
            feed = await fetch_feed_with_retry(
                feed_url,
                description=f"RSS feed '{feed_url}'",
                timeout=self.config.request_timeout,
                max_retries=self.config.max_retries,
                backoff_sec=self.config.retry_backoff_sec,
            )
            items = parse_feed_entries(
                feed,
                source_type=SourceType.RSS,
                lookback_hours=self.config.lookback_hours,
                reference_time=self.reference_time,
                description=f"RSS feed '{feed_url}'",
                metadata={"feed_url": feed_url, "feed_title": feed.feed.get("title", "")},
            )
            span = capped_before_window(
                feed, lookback_hours=self.config.lookback_hours, reference_time=self.reference_time
            )
            if span is not None:
                self._capped[feed_url] = (len(feed.entries), span)
            contents = {entry.get("link", ""): feed_entry_content(entry) for entry in feed.entries}
            # Text length, not raw HTML: the threshold is what a reader sees, and Atom <content> carries markup.
            lengths = [len(feed_text(text)) for text in contents.values() if text]
            cut_short_feed = bool(lengths) and statistics.median(lengths) < THIN_SUMMARY_MAX_CHARS
            for item in items:
                if not contents.get(item.url):
                    item.metadata = {**item.metadata, SUMMARY_ONLY_FLAG: True}
                elif cut_short_feed:
                    item.metadata = {**item.metadata, CUT_SHORT_FLAG: True}
            return items
