from __future__ import annotations

import asyncio
from collections import Counter
from datetime import UTC, datetime, timedelta, tzinfo
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import httpx
from langchain_core.output_parsers import StrOutputParser
from tavily import AsyncTavilyClient
from tavily.errors import TimeoutError as TavilyTimeoutError
from tavily.errors import UsageLimitExceededError

from adapters.aws import resolve_secret
from adapters.research_backends import access_controlled, extract_pages, record_tavily_usage, tavily_client
from application.ports import LanguageModels
from application.prompts import BasePrompt, RefineQueryPrompt, StoryQueryPrompt
from domain.aggregator import normalize_url, youtube_video_id
from domain.models import CollectedItem, generate_item_id
from shared import DOMAIN_TO_SOURCE, PLATFORM_HOSTS, SourceType, logger, parse_json_from_llm_output, retry_async
from shared.config import WebSearchCollectorConfig, YouTubeCollectorConfig
from shared.models import ModelStage

from .base import BaseCollector, collection_window_dates, gather_collector_results, in_collection_window
from .youtube import YOUTUBE_API_BASE, fetch_youtube_transcript

# Failures another attempt can plausibly fix: a hung request (asyncio's TimeoutError and Tavily's
# own), any transport-level error, and HTTP 429, Tavily's burst rate limit (the SDK raises it as
# UsageLimitExceededError; an exhausted plan is a different code). Every other tavily.errors type —
# a missing/invalid key, a 400, a 403 — is a VERDICT, and retrying it only delays the DEGRADED
# report the health check owes the operator.
# How much of the other sources' titles the story-query step reads: enough for a day's 600 investing titles to be
# cut rather than sent whole (one Sonnet call).
_STORY_TITLES_TOKENS = 6000

_RETRIABLE_SEARCH_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    TavilyTimeoutError,
    UsageLimitExceededError,
    httpx.HTTPError,
)


class WebSearchCollector(BaseCollector):
    config: WebSearchCollectorConfig

    def __init__(
        self,
        config: WebSearchCollectorConfig,
        models: LanguageModels | None = None,
        *,
        domain: str = "",
        reference_time: datetime | None = None,
    ) -> None:
        super().__init__(config, reference_time=reference_time)
        # The field the refine step asks for queries about: the edition's pipeline.domain.
        self.domain = domain
        self._api_key = ""
        self._client_instance: AsyncTavilyClient | None = None
        self._models = models
        self._llm = models.get_model(ModelStage.QUERY_REFINE) if models else None

    @property
    def _client(self) -> AsyncTavilyClient:
        # The key is resolved once in collect() (env -> SSM) before any search runs.
        if self._client_instance is None:
            self._client_instance = AsyncTavilyClient(api_key=self._api_key)
        return self._client_instance

    async def collect(self) -> list[CollectedItem]:
        # strict=True: a FAILED SSM read raises (source FAILED, alert) instead of reading as "no key",
        # which silently dropped the day's web source; an absent parameter still returns "" and skips.
        # Scoped to this collector: research backends keep the ""-degrades contract.
        self._api_key = await asyncio.to_thread(resolve_secret, "TAVILY_API_KEY", "tavily-api-key", strict=True)
        if not self._api_key:
            logger.warning("TAVILY_API_KEY not set, skipping web search collector")
            return []

        # Bound the fan-out. Every configured query used to hit Tavily at once, so a large trend
        # list self-throttled (429) and lost whole queries. The semaphore is created HERE (on the
        # running loop, never at import/__init__) and acquired BEFORE the per-query timeout, so the
        # timeout measures the search rather than the queue wait. Mirrors rss.max_concurrency.
        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        tasks: list[asyncio.Task] = []
        labels: list[str] = []

        for trend in self.config.trend_searches:
            for query in trend.queries:
                tasks.append(
                    asyncio.ensure_future(self._search_trend(query, trend.domains, trend.name, semaphore=semaphore))
                )
                labels.append(f"{trend.name}: {query}")

        if not tasks:
            logger.info("No web search queries configured, skipping")
            return []

        broad = await gather_collector_results(tasks, labels=labels, raise_if_all_failed=True)
        broad_items = broad.items
        logger.info(
            "Web search collector gathered %d items (broad phase) from %d/%d queries (%d failed)",
            len(broad_items),
            broad.total - broad.failed,
            broad.total,
            broad.failed,
        )
        # Items arrived, but from only a fraction of the configured queries (Tavily throttling, a
        # revoked key on some calls): reported, never filtered.
        self.record_run_health(
            total=broad.total,
            failed=broad.failed,
            empty=broad.empty,
            what="search queries",
        )

        refined_items = await self._refine_search(broad_items, semaphore)
        # Duplicates across queries are left to the aggregator, which dedups every source by URL and title.
        all_items = await self._readable(broad_items + refined_items)
        logger.info("Web search collector gathered %d items total (after refinement)", len(all_items))
        return all_items

    async def follow_up(self, others: list[CollectedItem]) -> list[CollectedItem]:
        """Searches derived from the other sources' items, run after they are collected (`story_queries`): the
        refine model names the most significant stories in their titles and a query for each finds the open
        original report or analysis. Off at 0; a failure costs only these extra results."""
        if not self.config.story_queries or not self._api_key or not self._llm or not others:
            return []
        titles = "\n".join(f"- {item.title}" for item in others if item.title)
        if self._models is not None:
            titles = self._models.truncate_to_tokens(titles, _STORY_TITLES_TOKENS)
        queries = await self._queries(
            titles, self.config.story_queries, self.config.story_query_rules, prompt=StoryQueryPrompt
        )
        if not queries:
            return []
        logger.info("Story-derived web queries: %s", queries)
        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        tasks = [asyncio.ensure_future(self._search_trend(q, [], "story", semaphore=semaphore)) for q in queries]
        found = await gather_collector_results(tasks, labels=[f"story: {q}" for q in queries])
        if found.failed:
            logger.warning("%d/%d story-derived web queries failed", found.failed, found.total)
        items = await self._readable(found.items)
        logger.info("Story-derived web search kept %d item(s) from %d queries", len(items), len(queries))
        return items

    async def _readable(self, items: list[CollectedItem]) -> list[CollectedItem]:
        """The results a reader can open, with their page text when `full_text` is on.

        Tavily reads results from its own servers: a page that is paid or bot-checked for a reader would reach
        the digest around its control. Exclude lists only learned of each such host after a story from it
        shipped. Platform pages (X, Reddit, YouTube) are not a publisher's control to respect or get around.
        Only pages that passed this check are ever extracted."""
        checked = [it.url for it in items if urlparse(normalize_url(it.url)).netloc not in PLATFORM_HOSTS]
        blocked = await access_controlled(checked)
        if blocked:
            refused = Counter(it.metadata.get("trend_name") or "" for it in items if it.url in blocked)
            logger.info(
                "Web search: the page check refused %d of %d results (%s)",
                len(blocked),
                len(checked),
                ", ".join(f"'{name}' {count}" for name, count in sorted(refused.items())),
            )
        kept = [it for it in items if it.url not in blocked]
        if self.config.full_text and kept:
            await self._add_page_text(kept)
        return kept

    @staticmethod
    async def _add_page_text(items: list[CollectedItem]) -> None:
        """Append the page text to the snippet (the snippet stays first, as with RSS fill: a news page opens on
        menus). A page that reads shorter or not at all leaves the snippet."""
        pages = await extract_pages(list(dict.fromkeys(it.url for it in items)), stage="web-fill")
        filled = added = 0
        for item in items:
            page = pages.get(item.url, "")
            if len(page) > len(item.text):
                item.text = f"{item.text.strip()}\n\n{page}" if item.text.strip() else page
                filled += 1
                added += len(page)
        logger.info("Web search: added the page text to %d of %d results (+%d chars)", filled, len(items), added)

    async def _refine_search(
        self, broad_items: list[CollectedItem], semaphore: asyncio.Semaphore | None = None
    ) -> list[CollectedItem]:
        if not self._llm:
            logger.info("Skipping web search refinement: refine LLM not configured (feature disabled)")
            return []
        if not broad_items:
            logger.info("Skipping web search refinement: no broad-phase items to refine from")
            return []

        titles = "\n".join(f"- {item.title}" for item in broad_items)
        queries = await self._queries(titles, self.config.max_refine_queries, self.config.refine_rules)
        if not queries:
            return []

        logger.info("LLM-generated refined queries: %s", queries)
        tasks = [
            asyncio.ensure_future(self._search_trend(query, [], "refined", semaphore=semaphore)) for query in queries
        ]
        # Refinement is intentionally non-fatal (broad results are the floor), but a total
        # failure should be visible to ops so degraded refinement isn't silent.
        refined = await gather_collector_results(tasks, labels=[f"refined: {query}" for query in queries])
        if refined.failed:
            logger.warning("%d/%d refined web-search queries failed", refined.failed, refined.total)
        if tasks and not refined.items:
            logger.warning("All %d refined web-search queries returned no items; using broad results only", len(tasks))
        return refined.items

    async def _queries(
        self,
        titles: str,
        max_queries: int,
        rules: str,
        *,
        prompt: type[BasePrompt] = RefineQueryPrompt,
    ) -> list[str]:
        if not self._llm:
            return []
        chain = prompt.get_prompt() | self._llm | StrOutputParser()
        try:
            raw = await chain.ainvoke(
                {
                    "titles": titles,
                    "max_queries": max_queries,
                    "domain": self.domain,
                    "refine_rules": rules,
                    # reference_time is midnight at the END of the digest date, so step back into that day.
                    "today": ((self.reference_time or datetime.now(UTC)) - timedelta(seconds=1)).date().isoformat(),
                }
            )
            queries = parse_json_from_llm_output(raw)
            if isinstance(queries, list):
                return [q for q in queries if isinstance(q, str)][:max_queries]
        except Exception:
            logger.warning("Failed to generate web queries via the refine model", exc_info=True)
        return []

    async def _search_trend(
        self,
        query: str,
        domains: list[str],
        trend_name: str,
        *,
        semaphore: asyncio.Semaphore | None = None,
    ) -> list[CollectedItem]:
        logger.info("Searching trend '%s' with query: '%s'", trend_name, query)
        # The window Tavily is asked about is the run's OWN window, not a day count derived from it:
        # `days = lookback_hours // 24` truncated a 30-hour window to 1 day for the largest source,
        # and `days` is anchored to now, so a `--date` backfill searched today either way.
        start_date, end_date = collection_window_dates(self.config.lookback_hours, self.reference_time)

        async def _search() -> dict:
            return await asyncio.wait_for(
                self._client.search(
                    query=query,
                    max_results=self.config.max_results_per_query,
                    include_domains=domains if domains else None,
                    exclude_domains=self.config.exclude_domains or None,
                    # "news" is the topic that returns published_date, which every result needs.
                    topic="news",
                    start_date=start_date,
                    end_date=end_date,
                    include_usage=True,
                ),
                timeout=self.config.request_timeout,
            )

        async def _search_with_retries() -> dict:
            return await retry_async(
                _search,
                max_retries=self.config.max_retries,
                backoff_sec=self.config.retry_backoff_sec,
                # Retry only what another attempt can fix. Retrying EVERY exception burned three
                # attempts and ~15s per query on a revoked key, a 401 or an exhausted Tavily quota —
                # the verdict never changes, and health could not report DEGRADED until every query
                # had paid that price.
                retry_on=_RETRIABLE_SEARCH_ERRORS,
                description=f"Tavily search for trend '{trend_name}' query '{query}'",
            )

        if semaphore is None:
            response = await _search_with_retries()
        else:
            async with semaphore:
                response = await _search_with_retries()
        record_tavily_usage("web-search", "search", response)
        dropped: Counter[str] = Counter()
        items = self._parse_results(response, trend_name=trend_name, dropped=dropped)
        # Per query, so a group that returns nothing useful shows up (investing's IB and Korea groups did for weeks
        # with no trace): what Tavily returned, what survived, and why the rest did not.
        logger.info(
            "Trend '%s' query returned %d result(s), %d kept%s: '%s'",
            trend_name,
            len(response.get("results") or []),
            len(items),
            f" (dropped: {', '.join(f'{reason} {n}' for reason, n in sorted(dropped.items()))})" if dropped else "",
            query,
        )
        unusable = dropped["no date"] + dropped["unparseable date"]
        if not items and unusable and unusable == sum(dropped.values()):
            # Results came back but none carried a usable date (Tavily's news index answered undated results for
            # every query at ~08:00 KST). That is the provider failing its contract, not a quiet query: counted as a
            # failed query, it reaches the run health (DEGRADED, or FAILED when every query is hit) with its reason.
            raise RuntimeError(f"Tavily returned {unusable} result(s) for '{trend_name}' with no usable published date")
        return items

    def _date_only_tz(self) -> tzinfo:
        reference = self.reference_time
        return reference.tzinfo if reference is not None and reference.tzinfo is not None else UTC

    def _parse_results(
        self,
        response: dict,
        trend_name: str | None = None,
        dropped: Counter[str] | None = None,
    ) -> list[CollectedItem]:
        """The results inside the collection window; `dropped` counts the others by reason."""
        items: list[CollectedItem] = []
        dropped = Counter() if dropped is None else dropped

        for result in response.get("results", []):
            try:
                url = result.get("url", "")
                title = result.get("title", "")
                content = result.get("content", "")
                published_date_str = result.get("published_date")

                if not published_date_str:
                    dropped["no date"] += 1
                    continue

                published_at = _parse_date(published_date_str, self._date_only_tz())
                if not published_at:
                    dropped["unparseable date"] += 1
                    continue
                if not in_collection_window(
                    published_at,
                    lookback_hours=self.config.lookback_hours,
                    reference_time=self.reference_time,
                ):
                    dropped["outside the window"] += 1
                    continue

                source_type = self._detect_source_type(url)
                item_id = generate_item_id(url)

                items.append(
                    CollectedItem(
                        item_id=item_id,
                        source_type=source_type,
                        title=title,
                        url=url,
                        text=content,
                        published_at=published_at,
                        metadata={"trend_name": trend_name},
                    )
                )
                logger.info("Collected web result: '%s'", title)
            except (AttributeError, KeyError, TypeError, ValueError):
                logger.warning("Failed to process web search result", exc_info=True)

        return items

    @staticmethod
    def _detect_source_type(url: str) -> SourceType:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().removeprefix("www.")
        return DOMAIN_TO_SOURCE.get(domain, SourceType.WEB)


def _title_from_url(url: str) -> str:
    """Fallback title when the extractor returns none. The last path segment works for
    article-style URLs (.../post/some-headline → 'some headline'); for URLs whose tail is an
    opaque id (YouTube /watch?v=ID, X /user/status/ID) it would be meaningless, so fall back
    to the host. The ranker/digest still see the full extracted body either way."""
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    slug = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    opaque = (not slug) or slug.isdigit() or slug in {"watch", "status", "video", "v"}
    if opaque:
        return host or url
    return slug.replace("-", " ").replace("_", " ").strip() or host or url


async def _fetch_youtube_pinned(url: str, video_id: str, youtube: YouTubeCollectorConfig) -> CollectedItem | None:
    """Resolve a pinned YouTube URL through the YouTube Data API + transcript API instead of
    Tavily. Tavily's extractor only returns a video page's metadata, never the spoken content,
    and YouTube videos are a common pin target — so go to the source: title + description from
    the Data API, then the transcript (best-effort; YouTube blocks transcript fetches from
    datacenter IPs, so it may be empty, in which case the description carries the body)."""
    api_key = await asyncio.to_thread(resolve_secret, "YOUTUBE_API_KEY", "youtube-api-key")
    if not api_key:
        logger.warning("YOUTUBE_API_KEY not set, cannot fetch pinned YouTube URL '%s'", url)
        return None
    try:
        async with httpx.AsyncClient(timeout=youtube.request_timeout) as client:
            resp = await client.get(
                f"{YOUTUBE_API_BASE}/videos",
                params={"part": "snippet", "id": video_id},
                headers={"X-Goog-Api-Key": api_key},
            )
        if resp.status_code != 200:
            logger.warning("YouTube Data API returned %d for pinned '%s'", resp.status_code, url)
            return None
        results = resp.json().get("items", [])
        if not results:
            logger.warning("YouTube Data API found no video for pinned '%s'", url)
            return None
        snippet = results[0].get("snippet", {})
    except (httpx.HTTPError, ValueError, KeyError) as e:
        logger.warning("Failed to fetch pinned YouTube URL '%s': %s", url, e)
        return None

    title = (snippet.get("title") or "").strip() or _title_from_url(url)
    body = snippet.get("description", "")
    transcript = await asyncio.to_thread(fetch_youtube_transcript, video_id, timeout_sec=youtube.transcript_timeout)
    if transcript:
        body = transcript
    logger.info("Fetched pinned YouTube URL: '%s' (%s)", url, title)
    return CollectedItem(
        item_id=generate_item_id(url),
        source_type=SourceType.YOUTUBE,
        title=title,
        url=url,
        text=body,
        author=snippet.get("channelTitle", ""),
        pinned=True,
    )


async def _fetch_tavily_pinned(urls: list[str]) -> list[CollectedItem]:
    """Resolve non-YouTube pinned URLs via Tavily extract (page text)."""
    client = await asyncio.to_thread(tavily_client)
    if client is None:
        logger.warning("TAVILY_API_KEY not set, cannot fetch pinned URLs")
        return []
    items: list[CollectedItem] = []
    try:
        response = await client.extract(urls=urls, format="text", include_usage=True)
        record_tavily_usage("pin-extract", "extract", response)
    except Exception:
        logger.warning("Failed to extract pinned URLs", exc_info=True)
        return []

    for result in response.get("results", []):
        url = result.get("url", "")
        content = result.get("raw_content") or result.get("content") or ""
        if not url:
            continue
        # Prefer the extractor's own title (it reads the page's <title>/og:title); fall back to
        # the URL slug only when absent. A pinned item is included regardless of score.
        title = (result.get("title") or "").strip() or _title_from_url(url)
        items.append(
            CollectedItem(
                item_id=generate_item_id(url),
                source_type=WebSearchCollector._detect_source_type(url),
                title=title,
                url=url,
                text=content,
                pinned=True,
            )
        )
        logger.info("Fetched pinned URL: '%s' (%s)", url, title)
    return items


async def fetch_pinned_items(urls: list[str], youtube: YouTubeCollectorConfig) -> list[CollectedItem]:
    """Fetch user-specified URLs (via `--pin-url`) as CollectedItems so the pipeline can force
    them into the digest regardless of ranking score. YouTube URLs go through the YouTube Data
    API (Tavily only sees a video page's metadata, never its content); everything else goes
    through Tavily extract. Best-effort: a URL that can't be fetched is logged and skipped,
    never aborting the run. Returned items carry pinned=True so the ranker
    guarantees them a slot."""
    urls = [u.strip() for u in (urls or []) if u and u.strip()]
    if not urls:
        return []

    youtube_pins = {u: vid for u in urls if (vid := youtube_video_id(u))}
    other_urls = [u for u in urls if u not in youtube_pins]

    items: list[CollectedItem] = []
    yt_results = await asyncio.gather(*(_fetch_youtube_pinned(u, vid, youtube) for u, vid in youtube_pins.items()))
    items.extend(it for it in yt_results if it is not None)
    # A pinned page goes through Tavily extract like any other, so it gets the same access check.
    refused = await access_controlled(other_urls)
    if refused:
        logger.warning("Not fetching %d pinned URL(s) behind an access control: %s", len(refused), sorted(refused))
    if readable := [u for u in other_urls if u not in refused]:
        items.extend(await _fetch_tavily_pinned(readable))

    # Surface exactly which pinned URLs didn't come back, so a silently-missing pin is visible.
    fetched_urls = {it.url for it in items}
    missing = [u for u in urls if u not in fetched_urls]
    if missing:
        logger.warning("%d of %d pinned URL(s) could not be fetched: %s", len(missing), len(urls), missing)
    return items


def _parse_date(date_str: str, date_only_tz: tzinfo = UTC) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        # A DATE-ONLY value ('2026-07-10') is read as the last second of that day in the digest's
        # timezone: that instant lies inside both that day's window and the next one, so an item
        # published after a day's run is still collected, and the published-URL ledger stops a repeat.
        # Midnight fell before the next window; end of day in UTC fell after that day's window.
        if len(date_str.strip()) == len("YYYY-MM-DD"):
            return parsed.replace(hour=23, minute=59, second=59, tzinfo=date_only_tz)
        # Tavily often returns tz-less ISO timestamps: assume UTC.
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    except (ValueError, TypeError) as e:
        logger.debug("ISO date parse failed for '%s' (%s); trying RFC2822", date_str, e)
    try:
        # A "-0000" zone parses naive; astimezone() would then read it as the HOST's local time.
        rfc = parsedate_to_datetime(date_str)
        return rfc.astimezone(UTC) if rfc.tzinfo is not None else rfc.replace(tzinfo=UTC)
    except (ValueError, TypeError) as e:
        logger.debug("RFC2822 date parse failed for '%s' (%s); giving up", date_str, e)
    return None
