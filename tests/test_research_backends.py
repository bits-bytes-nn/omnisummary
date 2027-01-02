from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from adapters import public_fetch
from adapters import research_backends as rb
from shared.config import AgentConfig, Config

_AGENT = AgentConfig()


class TestFormatSearchResults:
    def test_formats_with_preview(self):
        results = [{"title": "T1", "url": "u1", "content": "abc"}, {"title": "T2", "url": "u2", "content": "def"}]
        out = rb._format_search_results(results, preview_chars=300)
        assert "T1" in out and "u1" in out and "abc" in out
        assert "T2" in out and "u2" in out and "def" in out

    def test_missing_fields_use_defaults(self):
        out = rb._format_search_results([{}], preview_chars=300)
        assert "N/A" in out

    def test_explicit_null_fields_do_not_raise(self):
        # Tavily returns explicit null content/title/url for some pages. None[:n] would raise and
        # fail the ENTIRE query (a .get default only covers a MISSING key, not a null value).
        out = rb._format_search_results([{"title": None, "url": None, "content": None}], preview_chars=10)
        assert "N/A" in out  # null title coerced to the N/A placeholder, no exception

    def test_preview_truncates_content(self):
        out = rb._format_search_results([{"title": "T", "url": "u", "content": "0123456789ABC"}], preview_chars=10)
        assert "0123456789" in out
        assert "ABC" not in out


class TestTavilySearch:
    @pytest.mark.asyncio
    async def test_no_key_returns_message(self):
        with patch.object(rb, "tavily_client", return_value=None):
            result = await rb.tavily_search("q", agent=_AGENT, exclude_domains=[])
        assert "TAVILY_API_KEY not configured" in result

    @pytest.mark.asyncio
    async def test_passes_topic_and_domains(self):
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [{"title": "t", "url": "u", "content": "c"}]})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            await rb.tavily_search("q", agent=_AGENT, exclude_domains=[], topic="news", include_domains=["x.com"])
        kwargs = client.search.call_args.kwargs
        assert kwargs["topic"] == "news"
        assert kwargs["include_domains"] == ["x.com"]

    @pytest.mark.asyncio
    async def test_the_digests_content_farm_list_applies_to_research_search(self):
        config = Config()
        config.collectors.web_search.exclude_domains = ["farm.example"]
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [{"title": "t", "url": "u", "content": "c"}]})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            await rb.WebResearchSources(config).web_search("q")
        assert client.search.call_args.kwargs["exclude_domains"] == ["farm.example"]

    @pytest.mark.asyncio
    async def test_closes_client_after_search(self):
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": [{"title": "t", "url": "u", "content": "c"}]})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            await rb.tavily_search("q", agent=_AGENT, exclude_domains=[])
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_results(self):
        client = MagicMock()
        client.search = AsyncMock(return_value={"results": []})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.tavily_search("q", agent=_AGENT, exclude_domains=[])
        assert result == "No results found."

    @pytest.mark.asyncio
    async def test_search_exception_is_caught(self):
        client = MagicMock()
        client.search = AsyncMock(side_effect=RuntimeError("down"))
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.tavily_search("q", agent=_AGENT, exclude_domains=[])
        assert "Search failed" in result


class TestExtractUrl:
    @pytest.mark.asyncio
    async def test_no_key(self):
        with patch.object(rb, "tavily_client", return_value=None):
            assert await rb.extract_url("http://x", cap=_AGENT.research_content_cap_chars) == ""

    @pytest.mark.asyncio
    async def test_returns_capped_content(self):
        client = MagicMock()
        client.extract = AsyncMock(return_value={"results": [{"raw_content": "X" * 100}]})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.extract_url("http://x", cap=10)
        assert result == "X" * 10

    @pytest.mark.asyncio
    async def test_falls_back_to_content_field(self):
        # No raw_content → use the 'content' field.
        client = MagicMock()
        client.extract = AsyncMock(return_value={"results": [{"content": "Y" * 100}]})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.extract_url("http://x", cap=10)
        assert result == "Y" * 10

    @pytest.mark.asyncio
    async def test_both_fields_empty(self):
        client = MagicMock()
        client.extract = AsyncMock(return_value={"results": [{}]})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.extract_url("http://x", cap=_AGENT.research_content_cap_chars)
        assert result == ""

    @pytest.mark.asyncio
    async def test_empty_extract(self):
        client = MagicMock()
        client.extract = AsyncMock(return_value={"results": []})
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.extract_url("http://x", cap=_AGENT.research_content_cap_chars)
        assert result == ""

    @pytest.mark.asyncio
    async def test_extract_exception(self):
        client = MagicMock()
        client.extract = AsyncMock(side_effect=RuntimeError("boom"))
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            result = await rb.extract_url("http://x", cap=_AGENT.research_content_cap_chars)
        assert result == ""


class TestSearchPapers:
    WORK = {
        "id": "https://openalex.org/W1",
        "doi": "https://doi.org/10.48550/arxiv.2607.21519",
        "title": "Diffusion Language Model for Recommendation",
        "publication_date": "2026-07-23",
        "cited_by_count": 3,
        "authorships": [{"author": {"display_name": "Kim"}}, {"author": {}}, {"author": {"display_name": "Lee"}}],
        "primary_location": {"landing_page_url": "https://arxiv.org/abs/2607.21519"},
        "abstract_inverted_index": {"Diffusion": [0], "models": [1], "recommend.": [2]},
    }

    @staticmethod
    def _response(payload: dict, status: int = 200) -> MagicMock:
        resp = MagicMock(status_code=status)
        resp.json.return_value = payload
        return resp

    @pytest.mark.asyncio
    async def test_parses_works_with_date_citations_and_rebuilt_abstract(self):
        with patch.object(rb, "retry_async", new=AsyncMock(return_value=self._response({"results": [self.WORK]}))):
            result = await rb.paper_search("diffusion recommendation", agent_config=_AGENT)
        assert "Diffusion Language Model for Recommendation (2026-07-23; cited by 3) by Kim, Lee" in result
        assert "URL: https://arxiv.org/abs/2607.21519" in result
        assert "Abstract: Diffusion models recommend." in result

    @pytest.mark.asyncio
    async def test_falls_back_to_the_doi_without_a_landing_page(self):
        work = {**self.WORK, "primary_location": None}
        with patch.object(rb, "retry_async", new=AsyncMock(return_value=self._response({"results": [work]}))):
            result = await rb.paper_search("q", agent_config=_AGENT)
        assert "URL: https://doi.org/10.48550/arxiv.2607.21519" in result

    @pytest.mark.asyncio
    async def test_rate_limited_returns_message(self):
        with patch.object(
            rb,
            "retry_async",
            new=AsyncMock(side_effect=httpx.HTTPStatusError("429", request=MagicMock(), response=MagicMock())),
        ):
            result = await rb.paper_search("q", agent_config=_AGENT)
        assert "Search failed" in result

    @pytest.mark.asyncio
    async def test_no_papers(self):
        with patch.object(rb, "retry_async", new=AsyncMock(return_value=self._response({"results": []}))):
            result = await rb.paper_search("q", agent_config=_AGENT)
        assert result == "No related papers found."


class TestExtractPages:
    @pytest.mark.asyncio
    async def test_batches_and_keys_by_url_skipping_a_failed_batch(self):
        urls = [f"http://x/{i}" for i in range(rb.EXTRACT_BATCH_SIZE + 1)]
        client = MagicMock()
        client.extract = AsyncMock(
            side_effect=[
                {"results": [{"url": "http://x/0", "raw_content": "page"}, {"url": "http://x/1"}]},
                RuntimeError,
            ]
        )
        client.close = AsyncMock()
        with patch.object(rb, "tavily_client", return_value=client):
            pages = await rb.extract_pages(urls, stage="s")
        assert pages == {"http://x/0": "page"}
        assert [len(c.kwargs["urls"]) for c in client.extract.call_args_list] == [rb.EXTRACT_BATCH_SIZE, 1]
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_key_reads_nothing(self):
        with patch.object(rb, "tavily_client", return_value=None):
            assert await rb.extract_pages(["http://x"], stage="s") == {}


class TestWebResearchSources:
    """The adapter behind the research port: each port method reaches its own backend."""

    async def test_each_method_reaches_its_backend_with_its_arguments(self):
        sources = rb.WebResearchSources(Config())
        with (
            patch.object(rb, "tavily_search", new=AsyncMock(return_value="web")) as web,
            patch.object(rb, "paper_search", new=AsyncMock(return_value="papers")) as papers,
            patch.object(rb, "extract_url", new=AsyncMock(return_value="page")) as page,
            patch.object(rb, "access_controlled", new=AsyncMock(return_value=set())),
            patch.object(rb, "fetch_og_image", new=AsyncMock(return_value=None)) as image,
        ):
            assert await sources.web_search("q", topic="news", time_range="week", include_domains=["x.com"]) == "web"
            assert await sources.paper_search("p") == "papers"
            assert await sources.read_page("https://a") == "page"
            assert await sources.fetch_image("https://b") is None
        agent = sources.agent
        web.assert_awaited_once_with(
            "q",
            agent=agent,
            exclude_domains=sources.exclude_domains,
            topic="news",
            time_range="week",
            include_domains=["x.com"],
            stage="research-search",
            failures=sources.failures,
        )
        papers.assert_awaited_once_with("p", agent_config=agent, failures=sources.failures)
        page.assert_awaited_once_with("https://a", cap=agent.research_content_cap_chars)
        image.assert_awaited_once_with(
            "https://b", timeout=agent.og_image_timeout_sec, max_bytes=agent.og_image_max_bytes
        )

    @pytest.mark.asyncio
    async def test_a_paid_or_bot_checked_page_is_not_read(self):
        sources = rb.WebResearchSources(Config())
        with (
            patch.object(rb, "access_controlled", new=AsyncMock(return_value={"https://a"})),
            patch.object(rb, "extract_url", new=AsyncMock(return_value="page")) as page,
        ):
            assert await sources.read_page("https://a") == ""
        page.assert_not_awaited()


class TestAccessControlled:
    @pytest.mark.asyncio
    async def test_pages_no_reader_was_let_into_are_refused(self, monkeypatch):
        import httpx

        def answer(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/down":
                raise httpx.ConnectError("unreachable")
            return {
                "/open": httpx.Response(
                    200, text='<script type="application/ld+json">{"isAccessibleForFree": true}</script>'
                ),
                "/paid": httpx.Response(
                    200,
                    text='<script type="application/ld+json">{"@type":"NewsArticle","isAccessibleForFree":"False"}</script>',
                ),
                "/bot": httpx.Response(403, text="press and hold"),
                "/limited": httpx.Response(429),
                "/login": httpx.Response(401),
                "/gone": httpx.Response(404),
            }[path]

        real = httpx.AsyncClient
        monkeypatch.setattr(rb.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
        urls = [f"https://site.example/{p}" for p in ("open", "paid", "bot", "limited", "login", "gone", "down")]
        # A URL httpx cannot form (a malformed IDN) is refused like one that does not answer: no reader got in.
        blocked = await rb.access_controlled(urls + ["https://xn--a.com/"])
        refused = {f"https://site.example/{p}" for p in ("paid", "bot", "limited", "login", "down")}
        assert blocked == refused | {"https://xn--a.com/"}
        # Without refusals only the publisher's own paid declaration counts: a 403 to a datacenter IP
        # says nothing about a feed post a reader can open.
        assert await rb.access_controlled(urls, refusals=False) == {"https://site.example/paid"}

    @pytest.mark.asyncio
    async def test_a_private_address_is_refused_without_a_request(self, monkeypatch):
        monkeypatch.setattr(public_fetch, "_resolve_addresses", lambda host: ["169.254.169.254"])
        with patch.object(rb.httpx.AsyncClient, "stream") as stream:
            assert await rb.access_controlled(["http://metadata.example/latest"]) == {"http://metadata.example/latest"}
        stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_page_that_never_ends_is_given_up(self, monkeypatch):
        import asyncio

        class Trickle(httpx.AsyncByteStream):
            async def __aiter__(self):
                while True:
                    yield b"x"
                    await asyncio.sleep(0.01)

        real = httpx.AsyncClient
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Trickle()))
        monkeypatch.setattr(rb.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
        monkeypatch.setattr(rb, "_ACCESS_CHECK_TOTAL_SEC", 0.05)
        assert await rb.access_controlled(["https://slow.example/"]) == {"https://slow.example/"}

    @pytest.mark.asyncio
    async def test_no_urls_makes_no_request(self):
        assert await rb.access_controlled([]) == set()

    @pytest.mark.asyncio
    async def test_a_link_urlsplit_cannot_parse_passes_instead_of_failing_the_run(self):
        # A stray bracket in a feed link raised ValueError out of the per-host key and failed the digest.
        with patch.object(rb.httpx.AsyncClient, "stream", side_effect=rb.httpx.InvalidURL("bad host")):
            assert await rb.access_controlled(["https://example.com]/a"], refusals=False) == set()


class TestTavilyUsage:
    def test_credits_are_logged_and_a_missing_usage_says_so(self, monkeypatch):
        from adapters import research_backends

        logged = []
        monkeypatch.setattr(research_backends.logger, "info", lambda msg, *a: logged.append(msg % a))
        research_backends.record_tavily_usage("web-search", "search", {"results": [], "usage": {"credits": 2}})
        research_backends.record_tavily_usage("page-fill", "extract", {"results": []})
        assert logged == [
            "Search usage stage=web-search operation=search credits=2",
            "Search usage stage=page-fill operation=extract credits=unreported",
        ]


class TestDeclaresPaid:
    PAGE = "https://news.example/a"

    @staticmethod
    def _ld(obj) -> str:
        import json as _json

        return f'<script type="application/ld+json">{_json.dumps(obj)}</script>'

    def test_the_pages_own_entity_declaring_itself_paid(self):
        assert rb.declares_paid(self._ld({"@type": "NewsArticle", "isAccessibleForFree": False}), self.PAGE)
        assert rb.declares_paid(
            self._ld({"@graph": [{"@type": "WebPage"}, {"isAccessibleForFree": "false", "url": self.PAGE + "/"}]}),
            self.PAGE,
        )
        assert rb.declares_paid('<meta itemprop="isAccessibleForFree" content="false">', self.PAGE)
        assert rb.declares_paid(self._ld({"@type": "WebPage", "mainEntity": {"isAccessibleForFree": False}}), self.PAGE)

    @pytest.mark.parametrize(
        "html",
        [
            '<script type="application/ld+json; charset=utf-8">{"isAccessibleForFree": false}</script>',
            '<script type="application/ld+json">{"headline": "a\nb", "isAccessibleForFree": false,}</script>',
            '<script type="application/ld+json"><!-- {"isAccessibleForFree": "False"} --></script>',
            '<script type="application/ld+json">{"@type": "NewsArticle", "hasPart": {"@type": "WebPageElement",'
            ' "isAccessibleForFree": false, "cssSelector": ".paywall"}}</script>',
            '<script type="application/ld+json">{"isAccessibleForFree": false, "url": "/a"}</script>',
            '<script type="application/ld+json">{"isAccessibleForFree": "https://schema.org/False"}</script>',
        ],
    )
    def test_real_world_shapes_of_a_paid_declaration_are_read(self, html):
        # Each read as paid under the old pattern match; failing open lets Tavily extract a paid page.
        assert rb.declares_paid(html, self.PAGE)

    def test_an_unparseable_entity_url_does_not_raise(self):
        # A ValueError here would abort the whole ranking run, not just this page.
        html = self._ld({"@type": "NewsArticle", "isAccessibleForFree": False, "url": "https://[bad"})
        assert rb.declares_paid(html, self.PAGE) is False

    def test_a_related_articles_entity_or_text_mentioning_the_field_is_not_the_page(self):
        # A paid related-story card on a free page, and the field named in body text, both read as paid
        # under the old pattern match over the raw HTML.
        related = self._ld(
            [
                {"@type": "NewsArticle", "url": self.PAGE},
                {"isAccessibleForFree": False, "url": "https://news.example/b"},
            ]
        )
        assert not rb.declares_paid(related, self.PAGE)
        assert not rb.declares_paid('<p>"isAccessibleForFree": false is how sites mark paywalls</p>', self.PAGE)
        assert not rb.declares_paid('<script type="application/ld+json">{not json</script>', self.PAGE)


async def test_a_refused_market_call_is_counted_and_raised_not_returned_as_empty(monkeypatch):
    import httpx

    from adapters import research_backends
    from application.ports import SourceRefusedError

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Too Many Requests", request=request)

    transport = httpx.MockTransport(answer)
    real = httpx.AsyncClient
    monkeypatch.setattr(research_backends.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
    sources = research_backends.WebResearchSources.__new__(research_backends.WebResearchSources)
    sources.refused = __import__("collections").Counter()
    sources.agent = type("A", (), {"search_request_timeout": 5})()
    with pytest.raises(SourceRefusedError):
        await sources.analyst_ratings("AAPL")
    # The crumb handshake's 429 is the refusal (it used to become the crumb and look like a bad ticker).
    assert sources.refused == {"query2.finance.yahoo.com": 1}


async def test_the_tool_says_market_data_is_unavailable_when_the_source_refuses():
    from application import research
    from application.ports import SourceRefusedError

    async def refuse(symbol):
        raise SourceRefusedError("query2.finance.yahoo.com", 429)

    text = await research._market_blocks("AAPL", 5, refuse, "no analyst ratings found")
    assert "market data unavailable" in text and "check the ticker" not in text
