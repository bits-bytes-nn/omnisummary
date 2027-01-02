import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from adapters.collectors.base import TransientStatusError
from adapters.collectors.rss import RSSCollector
from shared.config import RSSCollectorConfig
from shared.constants import SourceType

REFERENCE_TIME = datetime(2026, 6, 2, tzinfo=UTC)


def _collector(cfg, **kwargs) -> RSSCollector:
    return RSSCollector(cfg, reference_time=kwargs.pop("reference_time", REFERENCE_TIME), **kwargs)


def _config(feeds=None, **kwargs) -> RSSCollectorConfig:
    cfg = RSSCollectorConfig(feeds=feeds or ["https://example.com/feed"], **kwargs)
    cfg.lookback_hours = 24
    return cfg


class _Feed(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


def _feed(entries, *, title="Example"):
    return _Feed(entries=entries, bozo=False, feed=_Feed(title=title))


def _entry():
    return _Feed(
        title="Post",
        link="https://example.com/p/1",
        id="p1",
        summary="body",
        author="alice",
        published_parsed=(2026, 6, 2, 0, 0, 0, 0, 0, 0),
    )


def _fetch_by_url(mapping, *, record=None):
    """Stand-in for collectors.base.fetch_feed keyed by URL: an exception value is raised (the
    collector's retry/classification chain still runs on it), anything else is returned."""

    async def _fetch(url, **kwargs):
        if record is not None:
            record.append(url)
        outcome = mapping[url]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return _fetch


class TestRSSCollect:
    @pytest.mark.asyncio
    async def test_collects_entries(self):
        c = _collector(_config())
        with patch("adapters.collectors.base.fetch_feed", return_value=_feed([_entry()])):
            items = await c.collect()
        assert len(items) == 1
        assert items[0].source_type == SourceType.RSS
        assert items[0].metadata["feed_url"] == "https://example.com/feed"
        assert items[0].metadata["feed_title"] == "Example"

    @pytest.mark.asyncio
    async def test_dead_feed_among_healthy_ones_is_skipped_and_logged(self):
        # Partial tolerance: one dead feed loses only its own items, and is logged (not silent).
        c = _collector(_config(feeds=["https://dead.example/feed", "https://ok.example/feed"]))
        fetch = _fetch_by_url(
            {
                "https://dead.example/feed": RuntimeError("RSS feed returned HTTP 404"),
                "https://ok.example/feed": _feed([_entry()]),
            }
        )
        with patch("adapters.collectors.base.fetch_feed", side_effect=fetch):
            with patch("adapters.collectors.base.logger") as log:
                items = await c.collect()
        assert len(items) == 1
        assert log.warning.called  # dead feed must be logged, not silently swallowed

    @pytest.mark.asyncio
    async def test_all_feeds_http_error_raises(self):
        # Total outage (every feed 4xx/5xx) must be FAILED, not a silently empty digest.
        c = _collector(_config(feeds=["https://a.example/feed", "https://b.example/feed"]))
        with patch("adapters.collectors.base.fetch_feed", side_effect=RuntimeError("RSS feed returned HTTP 404")):
            with pytest.raises(RuntimeError, match="returned HTTP 404"):
                await c.collect()

    @pytest.mark.asyncio
    async def test_all_feeds_timing_out_raises(self):
        # A hung feed counts as a failure, so an all-hung run reports FAILED too.
        c = _collector(
            _config(feeds=["https://a.example/feed", "https://b.example/feed"], max_retries=2, retry_backoff_sec=0)
        )
        with patch("adapters.collectors.base.fetch_feed", side_effect=TransientStatusError("timed out after 30s")):
            with pytest.raises(RuntimeError, match="timed out"):
                await c.collect()

    @pytest.mark.asyncio
    async def test_one_hung_feed_among_many_is_skipped(self):
        # One feed that never answers (every attempt times out) loses only its own items.
        c = _collector(
            _config(
                feeds=["https://hang.example/feed", "https://ok.example/feed"],
                request_timeout=1,
                max_retries=1,
                retry_backoff_sec=0,
            )
        )
        fetch = _fetch_by_url(
            {
                "https://hang.example/feed": TransientStatusError("RSS feed timed out after 1s"),
                "https://ok.example/feed": _feed([_entry()]),
            }
        )
        with patch("adapters.collectors.base.fetch_feed", side_effect=fetch):
            items = await c.collect()
        assert len(items) == 1  # the healthy feed still delivered

    @pytest.mark.asyncio
    async def test_transient_status_is_retried_then_succeeds(self):
        # A single 503 used to lose that feed's whole day of items. It is retried instead, using
        # the shared classification in collectors.base: 429/5xx retry and 403/404 do not.
        c = _collector(_config(max_retries=3, retry_backoff_sec=0))
        outcomes = [TransientStatusError("returned HTTP 503"), _feed([_entry()])]

        async def _fetch(url, **kwargs):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch("adapters.collectors.base.fetch_feed", side_effect=_fetch):
            items = await c.collect()
        assert len(items) == 1
        assert outcomes == []  # both the failed attempt and the retry ran

    @pytest.mark.asyncio
    async def test_transient_status_exhausted_still_fails_the_source(self):
        # Retries must not paper over a real outage: an exhausted chain still raises, so an
        # all-feeds-down run reports FAILED rather than a silent empty digest.
        c = _collector(
            _config(feeds=["https://a.example/feed", "https://b.example/feed"], max_retries=2, retry_backoff_sec=0)
        )
        with patch(
            "adapters.collectors.base.fetch_feed", side_effect=TransientStatusError("returned HTTP 503")
        ) as fetch:
            with pytest.raises(RuntimeError, match="returned HTTP 503"):
                await c.collect()
        assert fetch.call_count == 4  # 2 feeds x 2 attempts

    @pytest.mark.asyncio
    async def test_permanent_status_is_not_retried(self):
        c = _collector(_config(max_retries=3, retry_backoff_sec=0))
        with patch("adapters.collectors.base.fetch_feed", side_effect=RuntimeError("returned HTTP 403")) as fetch:
            with pytest.raises(RuntimeError, match="returned HTTP 403"):
                await c.collect()
        assert fetch.call_count == 1  # a verdict, not a blip

    @pytest.mark.asyncio
    async def test_every_attempt_carries_the_configured_timeout(self):
        # The retry wraps the whole fetch, so every attempt gets its own request_timeout instead of
        # sharing one budget; a feed that answers on the second try still delivers.
        c = _collector(_config(max_retries=3, retry_backoff_sec=0, request_timeout=11))
        timeouts: list[float] = []
        outcomes = [TransientStatusError("returned HTTP 503"), _feed([_entry()])]

        async def _fetch(url, *, description, timeout):
            timeouts.append(timeout)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch("adapters.collectors.base.fetch_feed", side_effect=_fetch):
            items = await c.collect()
        assert len(items) == 1
        assert timeouts == [11, 11]

    @pytest.mark.asyncio
    async def test_fan_out_is_bounded_by_config(self):
        # Unbounded fan-out let a feed's timeout expire while its fetch was still QUEUED behind
        # other feeds, turning a healthy feed into a bogus FAILURE.
        feeds = [f"https://f{n}.example/feed" for n in range(8)]
        c = _collector(_config(feeds=feeds, max_concurrency=2))
        in_flight = 0
        peak = 0

        async def _fetch(url, **kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return _feed([_entry()])

        with patch("adapters.collectors.base.fetch_feed", side_effect=_fetch):
            items = await c.collect()
        assert len(items) == 8  # every feed still collected
        assert peak <= 2, f"fan-out exceeded max_concurrency: peak={peak}"

    @pytest.mark.asyncio
    async def test_raises_when_all_feeds_fail(self):
        # A total outage (every feed errors) must surface as FAILED, not a silent empty result.
        c = _collector(_config(feeds=["https://a.example/feed", "https://b.example/feed"]))
        with patch("adapters.collectors.base.fetch_feed", side_effect=OSError("network down")):
            with pytest.raises(RuntimeError):
                await c.collect()

    @pytest.mark.asyncio
    async def test_mostly_empty_feeds_report_degraded_when_configured(self):
        # Every feed answers 200 with no entries but one: no failure rate trips, and the source used
        # to report a clean OK.
        feeds = [f"https://f{n}.example/feed" for n in range(4)]
        c = _collector(_config(feeds=feeds, empty_rate_threshold=50.0))
        mapping = {url: _feed([]) for url in feeds}
        mapping[feeds[0]] = _feed([_entry()])
        with patch("adapters.collectors.base.fetch_feed", side_effect=_fetch_by_url(mapping)):
            items = await c.collect()
        assert len(items) == 1
        assert "3/4 feeds returned nothing" in c.degraded_detail


class TestTitles:
    @pytest.mark.asyncio
    async def test_a_doubly_escaped_title_reaches_the_prompts_as_text(self):
        entry = _entry()
        entry["title"] = "&amp;quot;금리 인하&amp;quot; 기대"
        with patch("adapters.collectors.base.fetch_feed", return_value=_feed([entry])):
            items = await _collector(_config()).collect()
        assert items[0].title == '"금리 인하" 기대'


class TestThinEntries:
    @pytest.mark.asyncio
    async def test_a_summary_only_entry_gets_the_page_text(self):
        c = _collector(_config())
        pages = AsyncMock(return_value={"https://example.com/p/1": "the full article text"})
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([_entry()])),
            patch("adapters.collectors.pages.extract_pages", new=pages),
        ):
            items = await c.collect()
        pages.assert_awaited_once_with(["https://example.com/p/1"], stage="page-fill")
        # The feed's own summary stays first: the ranker reads the opening, and a news page opens on menus.
        assert items[0].text == "body\n\nthe full article text"

    @pytest.mark.asyncio
    async def test_an_entry_with_full_content_is_not_fetched(self):
        entry = _entry()
        entry["content"] = [{"value": "full body in the feed. " * 40}]
        c = _collector(_config())
        pages = AsyncMock(return_value={})
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([entry])),
            patch("adapters.collectors.pages.extract_pages", new=pages),
        ):
            items = await c.collect()
        pages.assert_not_awaited()
        assert items[0].text.startswith("full body in the feed.")

    @pytest.mark.asyncio
    async def test_a_feed_content_cut_short_gets_the_page_text(self):
        """GeekNews ships <content> cut at about 320 characters: the length decides, not the feed field."""
        entry = _entry()
        entry["content"] = [{"value": "a truncated body"}]
        c = _collector(_config())
        pages = AsyncMock(return_value={"https://example.com/p/1": "the full article text, much longer"})
        check = AsyncMock(return_value=set())
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([entry])),
            patch("adapters.collectors.pages.extract_pages", new=pages),
            patch("adapters.collectors.rss.access_controlled", new=check),
        ):
            items = await c.collect()
        check.assert_awaited_once_with(["https://example.com/p/1"], refusals=False)
        pages.assert_awaited_once_with(["https://example.com/p/1"], stage="page-fill")
        assert items[0].text == "a truncated body\n\nthe full article text, much longer"

    @pytest.mark.asyncio
    async def test_a_cut_short_preview_of_a_paid_post_is_not_extracted(self):
        """A newsletter feed carries a paid post as a short preview: the ranker's paid check decides first."""
        entry = _entry()
        entry["content"] = [{"value": "a paid preview"}]
        c = _collector(_config())
        pages = AsyncMock(return_value={})
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([entry])),
            patch("adapters.collectors.pages.extract_pages", new=pages),
            patch("adapters.collectors.rss.access_controlled", new=AsyncMock(return_value={"https://example.com/p/1"})),
        ):
            items = await c.collect()
        pages.assert_not_awaited()
        assert items[0].text == "a paid preview"

    @pytest.mark.asyncio
    async def test_a_short_article_of_a_full_content_feed_is_never_page_checked(self):
        """Chosun ships whole articles in <content>; its flashes are short but complete. Judged per feed, a full-content
        feed's short entry is left as is: checking each page would hit a Korean press host per article."""
        long_entry = _entry()
        long_entry["content"] = [{"value": "a whole article in the feed. " * 40}]
        flash = _entry()
        flash["link"] = "https://example.com/p/2"
        flash["title"] = "[속보] flash"
        flash["content"] = [{"value": "a complete two-line flash"}]
        third = _entry()
        third["link"] = "https://example.com/p/3"
        third["title"] = "another"
        third["content"] = [{"value": "another whole article. " * 40}]
        c = _collector(_config())
        pages = AsyncMock(return_value={})
        check = AsyncMock(return_value=set())
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([long_entry, flash, third])),
            patch("adapters.collectors.pages.extract_pages", new=pages),
            patch("adapters.collectors.rss.access_controlled", new=check),
        ):
            items = await c.collect()
        check.assert_not_awaited()
        pages.assert_not_awaited()
        assert {it.text for it in items if it.url.endswith("/p/2")} == {"a complete two-line flash"}

    @pytest.mark.asyncio
    async def test_a_feed_that_cuts_every_entry_short_is_page_checked_and_filled(self):
        """GeekNews cuts <content> at about 310 characters on every entry: the feed's median is short."""
        entries = []
        for n in (1, 2, 3):
            entry = _entry()
            entry["link"] = f"https://news.example.com/p/{n}"
            entry["title"] = f"story {n}"
            # About 300 characters of text inside list markup that pushes the raw HTML well past the threshold.
            body = "".join(f'<li><a href="https://news.example.com/t/{i}">a truncated body</a></li>' for i in range(18))
            entry["content"] = [{"value": f"<ul>{body}</ul>"}]
            entries.append(entry)
        assert len(entries[0]["content"][0]["value"]) > 500
        c = _collector(_config())
        check = AsyncMock(return_value=set())
        pages = AsyncMock(return_value={e["link"]: "the full article text " * 40 for e in entries})
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed(entries)),
            patch("adapters.collectors.pages.extract_pages", new=pages),
            patch("adapters.collectors.rss.access_controlled", new=check),
        ):
            items = await c.collect()
        check.assert_awaited_once()
        assert sorted(check.await_args.args[0]) == sorted(e["link"] for e in entries)
        assert all("the full article text" in it.text for it in items)

    @pytest.mark.asyncio
    async def test_a_summary_only_entry_is_filled_without_a_page_check(self):
        # Hundreds of summary-only Korean press entries a run: checking each page too would trip a WAF.
        c = _collector(_config())
        check = AsyncMock(return_value=set())
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([_entry()])),
            patch("adapters.collectors.pages.extract_pages", new=AsyncMock(return_value={})),
            patch("adapters.collectors.rss.access_controlled", new=check),
        ):
            await c.collect()
        check.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_feed_text_stays_when_the_page_reads_shorter_or_fails(self):
        c = _collector(_config())
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([_entry()])),
            patch(
                "adapters.collectors.pages.extract_pages", new=AsyncMock(return_value={"https://example.com/p/1": "x"})
            ),
        ):
            items = await c.collect()
        assert items[0].text == "body"

    @pytest.mark.asyncio
    async def test_a_feed_that_ships_whole_posts_as_the_summary_is_not_fetched(self):
        entry = _entry()
        entry["summary"] = "a whole post. " * 60
        c = _collector(_config())
        pages = AsyncMock(return_value={})
        with (
            patch("adapters.collectors.base.fetch_feed", return_value=_feed([entry])),
            patch("adapters.collectors.pages.extract_pages", new=pages),
        ):
            items = await c.collect()
        pages.assert_not_awaited()
        assert items[0].text.startswith("a whole post.")


@pytest.mark.parametrize("stamp", ["Mon, 02 Nov 2026 10:00:00", "Mon, 02 Nov 2026 10:00:00 KST"])
def test_a_feed_date_with_no_known_zone_is_read_on_the_digest_clock(stamp):
    # parsedate_tz reads a missing or unknown zone as UTC: 10:00 KST landed nine hours in the future.
    from zoneinfo import ZoneInfo

    from adapters.collectors.base import _feed_instant

    instant = _feed_instant({"published": stamp}, ZoneInfo("Asia/Seoul"))
    assert instant.isoformat() == "2026-11-02T01:00:00+00:00"


def test_a_feed_date_with_its_own_offset_keeps_it():
    from zoneinfo import ZoneInfo

    from adapters.collectors.base import _feed_instant

    instant = _feed_instant({"published": "Mon, 02 Nov 2026 10:00:00 +0000"}, ZoneInfo("Asia/Seoul"))
    assert instant.isoformat() == "2026-11-02T10:00:00+00:00"


def test_a_minus_zero_offset_is_universal_time():
    # RFC 5322: "-0000" is UTC from a system that does not name its own zone (email.utils.formatdate's default).
    from zoneinfo import ZoneInfo

    from adapters.collectors.base import _feed_instant

    instant = _feed_instant({"published": "Mon, 02 Nov 2026 10:00:00 -0000"}, ZoneInfo("Asia/Seoul"))
    assert instant.isoformat() == "2026-11-02T10:00:00+00:00"
