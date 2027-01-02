from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from adapters.collectors.hacker_news import HackerNewsCollector
from shared.config import Config, HackerNewsCollectorConfig
from shared.constants import SourceType

REFERENCE_TIME = datetime(2027, 1, 2, 15, tzinfo=UTC)
CREATED = int(datetime(2027, 1, 2, 3, tzinfo=UTC).timestamp())


def _hit(story_id="1", **fields):
    return {"objectID": story_id, "title": f"T{story_id}", "url": f"https://a.example/{story_id}"} | {
        "created_at_i": CREATED,
        "points": 250,
        **fields,
    }


def _collector(monkeypatch, *answers, refused=frozenset(), pages=None):
    """The collector over canned API answers; returns it with the requests it made and its page reader."""
    requests: list[httpx.Request] = []
    queue = list(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "adapters.collectors.hacker_news.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )
    monkeypatch.setattr("adapters.collectors.pages.access_controlled", AsyncMock(return_value=set(refused)))

    async def read(urls, *, stage):
        return dict.fromkeys(urls, "page text") if pages is None else pages

    reader = AsyncMock(side_effect=read)
    monkeypatch.setattr("adapters.collectors.pages.extract_pages", reader)
    config = HackerNewsCollectorConfig(min_points=200, lookback_hours=24, retry_backoff_sec=0)
    return HackerNewsCollector(config, reference_time=REFERENCE_TIME), requests, reader


@pytest.mark.asyncio
async def test_a_story_carries_the_linked_page_and_its_votes(monkeypatch):
    body = {"hits": [_hit()]}
    collector, requests, _ = _collector(
        monkeypatch, httpx.Response(200, json=body), pages={"https://a.example/1": "the article"}
    )
    (item,) = await collector.collect()
    assert (item.item_id, item.source_type, item.url) == ("hn_1", SourceType.HACKER_NEWS, "https://a.example/1")
    assert item.text == "the article"
    assert item.metadata == {"points": 250}
    since = int(datetime(2027, 1, 1, 15, tzinfo=UTC).timestamp())
    until = int(REFERENCE_TIME.timestamp())
    assert requests[0].url.params["numericFilters"] == f"created_at_i>={since},created_at_i<={until},points>=200"


@pytest.mark.asyncio
async def test_a_post_written_on_the_site_keeps_its_own_text_and_is_not_fetched(monkeypatch):
    hit = _hit("7", url=None, story_text="<p>Which tools avoid lock&#x2F;in?</p>")
    collector, _, reader = _collector(monkeypatch, httpx.Response(200, json={"hits": [hit]}))
    (item,) = await collector.collect()
    assert item.url == "https://news.ycombinator.com/item?id=7"
    assert item.text == "Which tools avoid lock/in?"
    reader.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_page_a_reader_cannot_open_is_dropped_and_never_read(monkeypatch):
    hits = [_hit("1"), _hit("2")]
    collector, _, reader = _collector(
        monkeypatch, httpx.Response(200, json={"hits": hits}), refused={"https://a.example/1"}
    )
    assert [i.url for i in await collector.collect()] == ["https://a.example/2"]
    assert reader.await_args.args[0] == ["https://a.example/2"]


@pytest.mark.asyncio
async def test_a_replayed_day_leaves_out_later_stories(monkeypatch):
    later = _hit("2", created_at_i=int(datetime(2027, 1, 3, tzinfo=UTC).timestamp()))
    collector, _, _ = _collector(monkeypatch, httpx.Response(200, json={"hits": [_hit("1"), later]}))
    assert [i.item_id for i in await collector.collect()] == ["hn_1"]


@pytest.mark.asyncio
async def test_a_day_with_only_later_stories_is_empty_not_a_broken_answer(monkeypatch):
    later = _hit(created_at_i=int(datetime(2027, 1, 3, tzinfo=UTC).timestamp()))
    collector, _, _ = _collector(monkeypatch, httpx.Response(200, json={"hits": [later]}))
    assert await collector.collect() == []


@pytest.mark.asyncio
async def test_a_story_whose_page_gave_no_text_is_left_out(monkeypatch):
    hits = [_hit("1"), _hit("2")]
    collector, _, _ = _collector(
        monkeypatch, httpx.Response(200, json={"hits": hits}), pages={"https://a.example/2": "the article"}
    )
    assert [i.item_id for i in await collector.collect()] == ["hn_2"]


def test_a_story_is_looked_at_again_once_it_is_a_day_old():
    # Votes come after the story: one seen hours old can be far below the points it reaches by the next day, so the
    # window must still hold it a run later. The run time is the template's, in hours before the window's end.
    config = Config.from_yaml(str(Path(__file__).resolve().parents[1] / "config" / "config-template.yaml"))
    run_to_window_end = 24 - (int(config.aws.digest_cron_hour) + 9) % 24
    assert config.collectors.hacker_news.lookback_hours >= run_to_window_end + 2 * 24


@pytest.mark.asyncio
async def test_a_transient_status_is_retried(monkeypatch):
    collector, requests, _ = _collector(monkeypatch, httpx.Response(503), httpx.Response(200, json={"hits": [_hit()]}))
    assert len(await collector.collect()) == 1
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_a_refusal_reads_the_same_every_day(monkeypatch):
    # The alert fires on a NEW reason; httpx's own message carries the query's timestamp, new every day.
    collector, _, _ = _collector(monkeypatch, httpx.Response(403))
    with pytest.raises(RuntimeError, match=r"^Hacker News search returned 403$"):
        await collector.collect()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"message": "x"}, {"hits": [{"objectID": "1", "title": "T"}]}])
async def test_an_answer_in_another_shape_raises_instead_of_reading_as_a_quiet_day(monkeypatch, body):
    collector, _, _ = _collector(monkeypatch, httpx.Response(200, json=body))
    with pytest.raises(ValueError, match="Hacker News"):
        await collector.collect()
