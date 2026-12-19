from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from adapters.collectors.web_search import WebSearchCollector, fetch_pinned_items
from shared.config import TrendSearch, WebSearchCollectorConfig, YouTubeCollectorConfig
from shared.constants import SourceType


@pytest.fixture(autouse=True)
def _every_page_is_open(monkeypatch):
    monkeypatch.setattr("adapters.collectors.web_search.access_controlled", AsyncMock(return_value=set()))


def _collector(**kwargs) -> WebSearchCollector:
    cfg = WebSearchCollectorConfig(**kwargs)
    cfg.lookback_hours = 24
    # no models -> _llm stays None, no Tavily client call in _parse_results
    return WebSearchCollector(cfg, models=None, reference_time=datetime(2026, 6, 3, tzinfo=UTC))


def _result(score, *, days_old=0, title="X", url="https://example.com/a"):
    pub = datetime(2026, 6, 3, tzinfo=UTC).timestamp() - days_old * 86400
    return {
        "url": url,
        "title": title,
        "content": "body",
        "published_date": datetime.fromtimestamp(pub, tz=UTC).isoformat(),
        "score": score,
    }


class TestParseResults:
    def test_filters_stale_by_date(self):
        c = _collector()
        resp = {"results": [_result(0.9, days_old=10, title="old")]}
        assert c._parse_results(resp, trend_name="t") == []

    def test_filters_results_published_after_the_reference_time(self):
        # Only the parked path closed the upper end, so a `--date` backfill's Tavily results were
        # filtered against a cutoff alone and today's live hits were ingested as that day's.
        c = _collector()
        resp = {"results": [_result(0.9, days_old=-2, title="tomorrow")]}
        assert c._parse_results(resp, trend_name="t") == []

    def test_skips_missing_date(self):
        c = _collector()
        resp = {"results": [{"url": "u", "title": "no-date", "content": "x", "score": 0.9}]}
        assert c._parse_results(resp, trend_name="t") == []

    def test_keeps_relevant_recent(self):
        c = _collector()
        resp = {"results": [_result(0.7, days_old=0, title="good")]}
        items = c._parse_results(resp, trend_name="t")
        assert len(items) == 1
        assert items[0].source_type == SourceType.WEB

    def test_date_only_published_date_is_kept(self):
        # Tavily often returns a date-only 'published_date', which parses to a naive datetime;
        # comparing it to the tz-aware cutoff used to raise TypeError and silently drop the result.
        c = _collector()
        r = {
            "url": "https://example.com/d",
            "title": "date-only",
            "content": "x",
            "score": 0.9,
            "published_date": "2026-06-02",
        }
        items = c._parse_results({"results": [r]}, trend_name="t")
        assert len(items) == 1
        assert items[0].published_at.tzinfo is not None

    def test_an_rfc2822_date_without_a_zone_is_utc_not_host_local(self):
        from adapters.collectors.web_search import _parse_date

        assert _parse_date("Sat, 10 Oct 2026 12:00:00 -0000") == datetime(2026, 10, 10, 12, tzinfo=UTC)
        assert _parse_date("Sat, 10 Oct 2026 12:00:00 +0900") == datetime(2026, 10, 10, 3, tzinfo=UTC)

    def test_a_result_dated_today_is_collected_by_todays_run_and_tomorrows(self):
        # The shipped window is 30h back from midnight KST at the end of the digest date
        # (resolve_digest_window). Read as midnight, a result dated today but published after the run
        # fell before tomorrow's window; read as end of day UTC, it fell after today's window and
        # shipped a day late. The published-URL ledger stops the second collection from repeating it.
        kst = ZoneInfo("Asia/Seoul")
        r = {"url": "https://example.com/d", "title": "d", "content": "x", "score": 0.9, "published_date": "2026-10-10"}
        for reference in (datetime(2026, 10, 11, tzinfo=kst), datetime(2026, 10, 12, tzinfo=kst)):
            c = _collector()
            c.reference_time = reference
            c.config.lookback_hours = 30
            assert len(c._parse_results({"results": [r]}, trend_name="t")) == 1


def _search_collector(*, models=None, **kwargs) -> WebSearchCollector:
    """A collector configured with real trend searches, for exercising collect()."""
    cfg = WebSearchCollectorConfig(
        trend_searches=[
            TrendSearch(name="frontier", queries=["q1", "q2"]),
            TrendSearch(name="infra", queries=["q3"], domains=["arxiv.org"]),
        ],
        retry_backoff_sec=0,
        **kwargs,
    )
    cfg.lookback_hours = 24
    return WebSearchCollector(cfg, models=models, domain="AI/ML", reference_time=datetime(2026, 6, 3, tzinfo=UTC))


class TestCollect:
    @pytest.mark.asyncio
    async def test_skips_without_api_key(self, monkeypatch):
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "")
        c = _collector()
        assert await c.collect() == []

    @pytest.mark.asyncio
    async def test_unreadable_secret_store_fails_the_source_instead_of_emptying_it(self, monkeypatch):
        # A denied/throttled SSM read used to return "" — the same answer as "no key configured" —
        # so the digest silently lost its whole web-search source with one warning line. It must
        # raise, which reports the collector FAILED and alerts.
        from adapters.aws import SecretUnavailableError

        def _boom(*args, **kwargs):
            assert kwargs.get("strict") is True
            raise SecretUnavailableError("AccessDenied")

        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", _boom)
        c = _collector()
        with pytest.raises(SecretUnavailableError):
            await c.collect()

    @pytest.mark.asyncio
    async def test_no_queries_configured_short_circuits(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _collector()  # no trend_searches
        assert await c.collect() == []

    @pytest.mark.asyncio
    async def test_searches_every_query_and_dedups_urls(self, monkeypatch):
        # One query per trend query (3 total); the same URL returned twice collapses to one item.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector()
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[
                {"results": [_result(0.9, url="https://a.example/1", title="A")]},
                {"results": [_result(0.9, url="https://a.example/1", title="A again")]},
                {"results": [_result(0.9, url="https://b.example/2", title="B")]},
            ]
        )
        c._client_instance = client
        items = await c.collect()
        assert client.search.await_count == 3
        assert {i.url for i in items} == {"https://a.example/1", "https://b.example/2"}
        # The per-trend include_domains reach Tavily; every search is a news search (the topic that
        # returns published_date).
        last = client.search.await_args_list[-1].kwargs
        assert last["include_domains"] == ["arxiv.org"] and last["topic"] == "news"
        # The window Tavily is asked about is the run's own, anchored to reference_time.
        assert (last["start_date"], last["end_date"]) == ("2026-06-02", "2026-06-03")

    @pytest.mark.asyncio
    async def test_a_paid_or_bot_checked_result_is_dropped(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        monkeypatch.setattr(
            "adapters.collectors.web_search.access_controlled", AsyncMock(return_value={"https://a.example/1"})
        )
        c = _search_collector()
        client = MagicMock()
        client.search = AsyncMock(
            return_value={
                "results": [_result(0.9, url="https://a.example/1", title="A"), _result(0.9, url="https://b.example/2")]
            }
        )
        c._client_instance = client
        assert {i.url for i in await c.collect()} == {"https://b.example/2"}

    @pytest.mark.asyncio
    async def test_platform_pages_are_not_access_checked(self, monkeypatch):
        """X, Reddit and YouTube pages are the platform's: a 403 from the Lambda's IP dropped Reddit threads."""
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        check = AsyncMock(return_value=set())
        monkeypatch.setattr("adapters.collectors.web_search.access_controlled", check)
        c = _search_collector()
        client = MagicMock()
        client.search = AsyncMock(
            return_value={
                "results": [
                    _result(0.9, url="https://www.reddit.com/r/x/comments/1", title="R"),
                    _result(0.9, url="https://m.youtube.com/watch?v=abc", title="Y"),
                    _result(0.9, url="https://b.example/2", title="B"),
                ]
            }
        )
        c._client_instance = client
        items = await c.collect()
        assert {i.title for i in items} == {"R", "Y", "B"}
        checked = {url for call in check.await_args_list for url in call.args[0]}
        assert checked == {"https://b.example/2"}

    @pytest.mark.asyncio
    async def test_the_query_line_says_why_results_were_dropped(self, monkeypatch, caplog):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector()
        undated = _result(0.9, url="https://c.example/3", title="C")
        undated.pop("published_date", None)
        old = _result(0.9, url="https://d.example/4", title="D")
        old["published_date"] = "2020-01-01"
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [undated, old, _result(0.9, url="https://b.example/2")]})
        c._client_instance = client
        with caplog.at_level("INFO", logger="omnisummary"):
            await c._search_trend("q", [], "t")
        line = next(r.getMessage() for r in caplog.records if "query returned" in r.getMessage())
        assert "3 result(s), 1 kept (dropped: no date 1, outside the window 1)" in line

    @pytest.mark.asyncio
    async def test_a_query_whose_results_all_lack_a_date_counts_as_failed(self, monkeypatch):
        # At ~08:00 KST Tavily's news index answered every query with undated results; they were dropped and the
        # queries counted as quiet, so the source read OK. Results with no usable date are the provider failing.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector()
        undated = _result(0.9, url="https://c.example/3", title="C")
        undated.pop("published_date", None)
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [undated]})
        c._client_instance = client
        with pytest.raises(RuntimeError, match="no usable published date"):
            await c._search_trend("q", [], "t")
        # only too-old results: a quiet query, as before
        old = _result(0.9, url="https://d.example/4", title="D")
        old["published_date"] = "2020-01-01"
        client.search = AsyncMock(return_value={"results": [old]})
        assert await c._search_trend("q", [], "t") == []

    @pytest.mark.asyncio
    async def test_excluded_domains_reach_every_search_broad_and_refined(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(exclude_domains=["finance.biggo.com"])
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": []})
        c._client_instance = client
        await c.collect()
        await c._search_trend("refined q", [], "refined")
        assert all(call.kwargs["exclude_domains"] == ["finance.biggo.com"] for call in client.search.await_args_list)

    @pytest.mark.asyncio
    async def test_the_requested_window_widens_with_the_configured_lookback(self, monkeypatch):
        # `days = lookback_hours // 24` truncated the shipped 30-hour window to ONE day for the
        # largest source, so widening lookback_hours changed nothing upstream.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector()
        c.config.lookback_hours = 30
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": []})
        c._client_instance = client
        await c.collect()
        kwargs = client.search.await_args_list[0].kwargs
        assert (kwargs["start_date"], kwargs["end_date"]) == ("2026-06-01", "2026-06-03")

    @pytest.mark.asyncio
    async def test_search_fan_out_is_bounded_by_config(self, monkeypatch):
        # Unbounded fan-out threw every configured query at Tavily at once and self-throttled.
        import asyncio

        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(max_concurrency=1)
        state = {"active": 0, "peak": 0}

        async def _search(**kwargs):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await asyncio.sleep(0.01)
            state["active"] -= 1
            return {"results": []}

        client = MagicMock()
        client.search = AsyncMock(side_effect=_search)
        c._client_instance = client
        await c.collect()
        assert client.search.await_count == 3
        assert state["peak"] == 1, f"fan-out exceeded max_concurrency: peak={state['peak']}"

    @pytest.mark.asyncio
    async def test_all_queries_failing_raises(self, monkeypatch):
        # A total Tavily outage must surface as FAILED, not a silently empty web source.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(max_retries=1)
        client = MagicMock()
        client.search = AsyncMock(side_effect=RuntimeError("tavily down"))
        c._client_instance = client
        with pytest.raises(RuntimeError):
            await c.collect()

    @pytest.mark.asyncio
    async def test_permanent_tavily_rejection_is_not_retried(self, monkeypatch):
        # A revoked key / exhausted quota is a VERDICT: retrying it burned three attempts per query
        # before health could report DEGRADED. One attempt each, then the source fails.
        from tavily.errors import InvalidAPIKeyError

        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(max_retries=3)
        client = MagicMock()
        client.search = AsyncMock(side_effect=InvalidAPIKeyError("revoked key"))
        c._client_instance = client
        with pytest.raises(Exception, match="revoked key"):
            await c.collect()
        assert client.search.await_count == 3  # 3 queries x 1 attempt, not 3 x 3

    @pytest.mark.asyncio
    async def test_transient_search_failure_is_still_retried(self, monkeypatch):
        # The narrower predicate must not lose the retry that matters: a hung request still gets
        # another attempt, and the query survives.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(max_retries=2)
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[
                TimeoutError("hung"),
                {"results": [_result(0.9, url="https://ok.example/1", title="OK")]},
                {"results": []},
                {"results": []},
            ]
        )
        c._client_instance = client
        items = await c.collect()
        assert [i.url for i in items] == ["https://ok.example/1"]
        assert client.search.await_count == 4  # the timed-out query was retried

    @pytest.mark.asyncio
    async def test_a_rate_limited_search_is_retried(self, monkeypatch):
        from tavily.errors import UsageLimitExceededError

        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(max_retries=2)
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[
                UsageLimitExceededError("429"),
                {"results": [_result(0.9, url="https://ok.example/1", title="OK")]},
                {"results": []},
                {"results": []},
            ]
        )
        c._client_instance = client
        items = await c.collect()
        assert [i.url for i in items] == ["https://ok.example/1"]
        assert client.search.await_count == 4

    @pytest.mark.asyncio
    async def test_partial_query_failure_keeps_the_rest(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector(max_retries=1)
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[
                RuntimeError("one query failed"),
                {"results": [_result(0.9, url="https://ok.example/1", title="OK")]},
                {"results": []},
            ]
        )
        c._client_instance = client
        items = await c.collect()
        assert [i.url for i in items] == ["https://ok.example/1"]

    @pytest.mark.asyncio
    async def test_refinement_adds_llm_generated_queries(self, monkeypatch):
        # With a refine LLM configured, collect() runs a second phase using the LLM's queries and
        # merges the results (deduped against the broad phase).
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content='["refined query"]'))
        c = _search_collector(max_refine_queries=2, models=factory)
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[
                {"results": [_result(0.9, url="https://a.example/1", title="A")]},
                {"results": []},
                {"results": []},
                {"results": [_result(0.9, url="https://refined.example/9", title="R")]},
            ]
        )
        c._client_instance = client
        items = await c.collect()
        assert client.search.await_count == 4  # 3 broad + 1 refined
        assert {i.url for i in items} == {"https://a.example/1", "https://refined.example/9"}

    @pytest.mark.asyncio
    async def test_refinement_is_told_the_digest_date_not_the_next_day(self, monkeypatch):
        # reference_time is midnight at the END of the digest date; its .date() is the next day.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        seen: list[str] = []
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda p: (seen.append(str(p)), AIMessage(content="[]"))[1])
        c = _search_collector(max_refine_queries=2, models=factory)
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [_result(0.9, url="https://a.example/1", title="A")]})
        c._client_instance = client
        await c.collect()
        assert "Today is 2026-06-02." in seen[0]

    @pytest.mark.asyncio
    async def test_refinement_skipped_when_broad_phase_empty(self, monkeypatch):
        # Nothing to refine FROM → no extra LLM call and no extra searches.
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content='["never used"]'))
        c = _search_collector(models=factory)
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": []})
        c._client_instance = client
        assert await c.collect() == []
        assert client.search.await_count == 3  # broad only

    @pytest.mark.asyncio
    async def test_a_failed_query_is_logged_by_its_trend_and_query(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        c = _search_collector()
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[{"results": [_result(0.9, url="https://a.example/1", title="A")]}, ValueError("400"), {}]
        )
        c._client_instance = client
        with patch("adapters.collectors.base.logger") as log:
            await c.collect()
        failed = [call.args[1] for call in log.warning.call_args_list if call.args[0].startswith("Collector task")]
        assert failed == ["frontier: q2"]

    @pytest.mark.asyncio
    async def test_refinement_llm_failure_keeps_broad_results(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("bedrock down")))
        c = _search_collector(models=factory)
        client = MagicMock()
        client.search = AsyncMock(
            side_effect=[
                {"results": [_result(0.9, url="https://a.example/1", title="A")]},
                {"results": []},
                {"results": []},
            ]
        )
        c._client_instance = client
        items = await c.collect()
        assert [i.url for i in items] == ["https://a.example/1"]  # refinement is non-fatal


class TestFetchPinnedItems:
    @pytest.mark.asyncio
    async def test_a_pinned_page_behind_an_access_control_is_not_extracted(self):
        client = MagicMock()
        client.extract = AsyncMock(return_value={"results": [{"url": "https://free.example/a", "raw_content": "x"}]})
        with (
            patch("adapters.collectors.web_search.resolve_secret", return_value="key"),
            patch("adapters.collectors.web_search.tavily_client", return_value=client),
            patch(
                "adapters.collectors.web_search.access_controlled",
                new=AsyncMock(return_value={"https://paid.example/b"}),
            ),
        ):
            items = await fetch_pinned_items(
                ["https://free.example/a", "https://paid.example/b"], YouTubeCollectorConfig()
            )
        assert [it.url for it in items] == ["https://free.example/a"]
        assert client.extract.await_args.kwargs["urls"] == ["https://free.example/a"]

    @pytest.mark.asyncio
    async def test_returns_collected_items_marked_pinned(self):
        client = MagicMock()
        client.extract = AsyncMock(
            return_value={
                "results": [
                    {"url": "https://darioamodei.com/post/policy-on-the-ai-exponential", "raw_content": "body text"}
                ]
            }
        )
        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.tavily_client", return_value=client):
                items = await fetch_pinned_items(
                    ["https://darioamodei.com/post/policy-on-the-ai-exponential"], YouTubeCollectorConfig()
                )
        assert len(items) == 1
        assert items[0].pinned is True
        assert items[0].text == "body text"
        # no extractor title → fall back to the URL slug
        assert "policy on the ai exponential" in items[0].title

    @pytest.mark.asyncio
    async def test_youtube_pin_uses_data_api_not_tavily(self):
        # YouTube URLs route to the YouTube Data API, never Tavily (whose extractor only sees a
        # video page's metadata, never its content). Title + description come from the API; the
        # transcript is best-effort and may be empty (datacenter IP block), leaving the description.
        api_resp = MagicMock(status_code=200)
        api_resp.json.return_value = {
            "items": [
                {
                    "snippet": {
                        "title": "The data black hole at the center of AI",
                        "description": "It is easy to forget how much data these models train on.",
                        "channelTitle": "Dwarkesh Patel",
                    }
                }
            ]
        }
        http_client = AsyncMock()
        http_client.get = AsyncMock(return_value=api_resp)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=http_client)
        ctx.__aexit__ = AsyncMock(return_value=False)

        tavily = MagicMock()
        tavily.extract = AsyncMock()
        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.httpx.AsyncClient", return_value=ctx):
                with patch("adapters.collectors.web_search.fetch_youtube_transcript", return_value=""):
                    with patch("adapters.collectors.web_search.AsyncTavilyClient", return_value=tavily):
                        items = await fetch_pinned_items(
                            ["https://www.youtube.com/watch?v=4pG3SJQPAwk"], YouTubeCollectorConfig()
                        )
        assert len(items) == 1
        assert items[0].title == "The data black hole at the center of AI"
        assert items[0].author == "Dwarkesh Patel"
        assert items[0].source_type == SourceType.YOUTUBE
        assert items[0].pinned is True
        assert items[0].text == "It is easy to forget how much data these models train on."
        tavily.extract.assert_not_called()  # YouTube never touches Tavily

    @pytest.mark.asyncio
    async def test_youtube_pin_prefers_transcript_over_description(self):
        api_resp = MagicMock(status_code=200)
        api_resp.json.return_value = {
            "items": [{"snippet": {"title": "T", "description": "short desc", "channelTitle": "Ch"}}]
        }
        http_client = AsyncMock()
        http_client.get = AsyncMock(return_value=api_resp)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=http_client)
        ctx.__aexit__ = AsyncMock(return_value=False)
        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.httpx.AsyncClient", return_value=ctx):
                with patch("adapters.collectors.web_search.fetch_youtube_transcript", return_value="full transcript"):
                    items = await fetch_pinned_items(["https://youtu.be/4pG3SJQPAwk"], YouTubeCollectorConfig())
        assert items[0].text == "full transcript"  # transcript wins when present

    @pytest.mark.asyncio
    async def test_mixed_pins_route_youtube_and_tavily_separately(self):
        api_resp = MagicMock(status_code=200)
        api_resp.json.return_value = {"items": [{"snippet": {"title": "Vid", "description": "d", "channelTitle": "C"}}]}
        http_client = AsyncMock()
        http_client.get = AsyncMock(return_value=api_resp)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=http_client)
        ctx.__aexit__ = AsyncMock(return_value=False)
        tavily = MagicMock()
        tavily.extract = AsyncMock(return_value={"results": [{"url": "https://example.com/post", "raw_content": "b"}]})
        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.httpx.AsyncClient", return_value=ctx):
                with patch("adapters.collectors.web_search.fetch_youtube_transcript", return_value=""):
                    with patch("adapters.collectors.web_search.tavily_client", return_value=tavily):
                        items = await fetch_pinned_items(
                            ["https://www.youtube.com/watch?v=4pG3SJQPAwk", "https://example.com/post"],
                            YouTubeCollectorConfig(),
                        )
        urls = {it.url for it in items}
        assert urls == {"https://www.youtube.com/watch?v=4pG3SJQPAwk", "https://example.com/post"}
        tavily.extract.assert_awaited_once()
        assert tavily.extract.await_args.kwargs["urls"] == ["https://example.com/post"]  # YouTube excluded

    @pytest.mark.asyncio
    async def test_youtube_pin_non_200_is_dropped_and_surfaced(self):
        # A YouTube pin whose Data API lookup fails (e.g. 404) must be dropped, not crash, and
        # the missing-pin warning must fire so a silently-lost pin is visible.
        api_resp = MagicMock(status_code=404)
        api_resp.json.return_value = {}
        http_client = AsyncMock()
        http_client.get = AsyncMock(return_value=api_resp)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=http_client)
        ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.httpx.AsyncClient", return_value=ctx):
                with patch("adapters.collectors.web_search.logger") as mock_logger:
                    items = await fetch_pinned_items(
                        ["https://www.youtube.com/watch?v=4pG3SJQPAwk"], YouTubeCollectorConfig()
                    )
        assert items == []
        warned = " ".join(str(c.args) for c in mock_logger.warning.call_args_list)
        assert "could not be fetched" in warned

    @pytest.mark.asyncio
    async def test_youtube_pin_empty_items_is_dropped(self):
        api_resp = MagicMock(status_code=200)
        api_resp.json.return_value = {"items": []}
        http_client = AsyncMock()
        http_client.get = AsyncMock(return_value=api_resp)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=http_client)
        ctx.__aexit__ = AsyncMock(return_value=False)
        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.httpx.AsyncClient", return_value=ctx):
                items = await fetch_pinned_items(
                    ["https://www.youtube.com/watch?v=4pG3SJQPAwk"], YouTubeCollectorConfig()
                )
        assert items == []

    @pytest.mark.asyncio
    async def test_empty_urls_short_circuits(self):
        assert await fetch_pinned_items([], YouTubeCollectorConfig()) == []
        assert await fetch_pinned_items(["", "   "], YouTubeCollectorConfig()) == []

    @pytest.mark.asyncio
    async def test_no_api_key_returns_empty(self):
        with patch("adapters.collectors.web_search.resolve_secret", return_value=""):
            assert await fetch_pinned_items(["https://x.com/a"], YouTubeCollectorConfig()) == []

    @pytest.mark.asyncio
    async def test_extract_failure_returns_empty(self):
        client = MagicMock()
        client.extract = AsyncMock(side_effect=RuntimeError("boom"))
        with patch("adapters.collectors.web_search.resolve_secret", return_value="key"):
            with patch("adapters.collectors.web_search.tavily_client", return_value=client):
                assert await fetch_pinned_items(["https://x.com/a"], YouTubeCollectorConfig()) == []


class TestTitleFromUrl:
    def test_article_slug(self):
        from adapters.collectors.web_search import _title_from_url

        assert (
            _title_from_url("https://darioamodei.com/post/policy-on-the-ai-exponential")
            == "policy on the ai exponential"
        )

    def test_youtube_falls_back_to_host(self):
        from adapters.collectors.web_search import _title_from_url

        assert _title_from_url("https://www.youtube.com/watch?v=haK1KoQWm18") == "youtube.com"

    def test_x_status_id_falls_back_to_host(self):
        from adapters.collectors.web_search import _title_from_url

        assert _title_from_url("https://x.com/karpathy/status/1944435413395685866") == "x.com"


class TestYoutubeVideoId:
    @pytest.mark.parametrize(
        "url",
        [
            "https://www.youtube.com/watch?v=4pG3SJQPAwk",
            "https://youtu.be/4pG3SJQPAwk",
            "https://m.youtube.com/watch?v=4pG3SJQPAwk&t=10s",
            "https://www.youtube.com/shorts/4pG3SJQPAwk",
            "https://www.youtube.com/live/4pG3SJQPAwk",
            "https://www.youtube.com/embed/4pG3SJQPAwk",
        ],
    )
    def test_extracts_id_from_url_forms(self, url):
        from domain.aggregator import youtube_video_id

        assert youtube_video_id(url) == "4pG3SJQPAwk"

    def test_returns_empty_for_non_youtube(self):
        from domain.aggregator import youtube_video_id

        assert youtube_video_id("https://example.com/watch?v=4pG3SJQPAwk") == ""
        assert youtube_video_id("https://www.youtube.com/@DwarkeshPatel") == ""


class TestFullTextAndStoryQueries:
    @pytest.mark.asyncio
    async def test_full_text_reads_only_pages_that_passed_the_check(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        monkeypatch.setattr(
            "adapters.collectors.web_search.access_controlled", AsyncMock(return_value={"https://paid.example/1"})
        )
        pages = AsyncMock(return_value={"https://open.example/2": "the whole article " * 50})
        monkeypatch.setattr("adapters.collectors.web_search.extract_pages", pages)
        c = _search_collector(full_text=True)
        client = MagicMock()
        client.search = AsyncMock(
            return_value={
                "results": [
                    _result(0.9, url="https://paid.example/1", title="P"),
                    _result(0.9, url="https://open.example/2", title="O"),
                ]
            }
        )
        c._client_instance = client
        items = await c.collect()
        assert pages.await_args.args[0] == ["https://open.example/2"]
        assert pages.await_args.kwargs == {"stage": "web-fill"}
        # Three queries return the same result; the aggregator dedups them later.
        assert {i.url for i in items} == {"https://open.example/2"}
        assert all(i.text.startswith("body\n\nthe whole article") for i in items)

    @pytest.mark.asyncio
    async def test_full_text_off_extracts_nothing(self, monkeypatch):
        monkeypatch.setattr("adapters.collectors.web_search.resolve_secret", lambda *a, **k: "key")
        pages = AsyncMock(return_value={})
        monkeypatch.setattr("adapters.collectors.web_search.extract_pages", pages)
        c = _search_collector()
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [_result(0.9, url="https://open.example/2")]})
        c._client_instance = client
        await c.collect()
        pages.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_story_queries_off_by_default(self):
        c = _search_collector()
        c._api_key = "key"
        assert await c.follow_up([_item("A title")]) == []

    @pytest.mark.asyncio
    async def test_story_queries_search_what_the_other_sources_discuss(self, monkeypatch):
        seen: list[str] = []
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(
            lambda p: (seen.append(str(p)), AIMessage(content='["Acme v2 launch original report"]'))[1]
        )
        factory.truncate_to_tokens = lambda text, n: text
        c = _search_collector(models=factory, story_queries=2)
        c._api_key = "key"
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [_result(0.9, url="https://acme.example/blog", title="A")]})
        c._client_instance = client
        items = await c.follow_up([_item("Acme ships v2 (RT)")])
        assert "most significant distinct stories" in seen[0] and "Acme ships v2" in seen[0]
        assert client.search.await_args.kwargs["query"] == "Acme v2 launch original report"
        assert [(i.url, i.metadata["trend_name"]) for i in items] == [("https://acme.example/blog", "story")]


def _item(title: str):
    from domain.models import CollectedItem

    return CollectedItem(
        item_id=title,
        source_type=SourceType.RSS,
        title=title,
        url=f"https://feed.example/{abs(hash(title))}",
        text="t",
        published_at=datetime(2026, 6, 2, tzinfo=UTC),
    )
