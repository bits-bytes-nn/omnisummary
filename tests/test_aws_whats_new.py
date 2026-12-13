"""AWS What's New: tagged AI/ML announcements, read newest first back to the run's window."""

import json
from datetime import UTC, datetime

import httpx
import pytest

from adapters.collectors import aws_whats_new
from adapters.collectors.aws_whats_new import AWSWhatsNewCollector
from domain.formatting import format_origin_label, resolve_origin_key, source_tag_and_metrics
from shared.config import AWSWhatsNewCollectorConfig
from shared.constants import SourceType

AI = "marketing-marchitecture#artificial-intelligence"
REFERENCE = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)


def _row(slug: str, posted: str, *tags: str, body: str = "<p>Today, AWS announces it.</p>") -> dict:
    """One row in the shape the What's New page's JSON answers with (recorded 2026-12-13)."""
    return {
        "item": {
            "id": f"whats-new-v2#{slug}",
            "locale": "en_US",
            "directoryId": "whats-new-v2",
            "name": slug,
            "additionalFields": {
                "nofollow": "0",
                "noindex": "0",
                "nosnippet": "0",
                "headline": f"Launch {slug}",
                "headlineUrl": f"/about-aws/whats-new/2026/12/{slug}/",
                "postDateTime": posted,
                "postBody": body,
            },
        },
        "tags": [
            {
                "id": f"whats-new-v2#{tag}",
                "locale": "en_US",
                "tagNamespaceId": f"whats-new-v2#{tag.split('#')[0]}",
                "name": tag.split("#")[-1],
                "description": "description placeholder",
            }
            for tag in tags
        ],
    }


def _collector(monkeypatch, rows: list[dict], *, page_size: int = 2, **cfg) -> tuple[AWSWhatsNewCollector, list]:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        page = int(request.url.params["page"])
        chunk = rows[page * page_size : page * page_size + page_size]
        return httpx.Response(200, content=json.dumps({"items": chunk, "metadata": {"count": len(chunk)}}))

    real = httpx.AsyncClient
    monkeypatch.setattr(aws_whats_new, "_PAGE_SIZE", page_size)
    monkeypatch.setattr(
        aws_whats_new.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer), **kw)
    )
    config = AWSWhatsNewCollectorConfig(
        enabled=True, include_tags=[AI, "general-products#amazon-bedrock"], lookback_hours=180, page_delay_sec=0, **cfg
    )
    return AWSWhatsNewCollector(config, reference_time=REFERENCE), seen


@pytest.mark.asyncio
async def test_a_tagged_announcement_becomes_an_item_with_its_body_and_products(monkeypatch):
    collector, _ = _collector(
        monkeypatch,
        [_row("gpt", "2026-12-11T18:54:00Z", AI, "general-products#amazon-bedrock", body="<p>Model <b>GA</b>.</p>")],
    )
    [item] = await collector.collect()
    assert item.source_type is SourceType.ANNOUNCEMENT
    assert item.url == "https://aws.amazon.com/about-aws/whats-new/2026/12/gpt/"
    assert item.title == "Launch gpt"
    assert item.text == "Model GA ."
    assert item.published_at == datetime(2026, 12, 11, 18, 54, tzinfo=UTC)
    assert item.metadata["products"] == ["amazon-bedrock"]


@pytest.mark.asyncio
async def test_only_announcements_with_a_configured_tag_are_kept(monkeypatch):
    collector, _ = _collector(
        monkeypatch,
        [
            _row("bedrock-only", "2026-12-11T10:00:00Z", "general-products#amazon-bedrock"),
            _row("rds", "2026-12-11T09:00:00Z", "general-products#amazon-rds"),
            _row("ai", "2026-12-11T08:00:00Z", AI),
            _row("untagged", "2026-12-11T07:00:00Z", "year#2026"),
        ],
        page_size=10,
    )
    # A row with no product tag at all reaches the ranker too (the new Bedrock console shipped that way on 12-07);
    # one tagged with an unconfigured product (RDS) does not.
    assert [item.title for item in await collector.collect()] == [
        "Launch bedrock-only",
        "Launch ai",
        "Launch untagged",
    ]


@pytest.mark.asyncio
async def test_paging_stops_at_the_first_page_reaching_past_the_window(monkeypatch):
    rows = [
        _row("a", "2026-12-12T10:00:00Z", AI),
        _row("b", "2026-12-10T10:00:00Z", AI),
        _row("c", "2026-12-06T10:00:00Z", AI),
        # 180h before the reference is 2026-12-05T03:00Z: this one is outside, and so is every later page.
        _row("d", "2026-12-04T10:00:00Z", AI),
        _row("e", "2026-12-03T10:00:00Z", AI),
    ]
    collector, seen = _collector(monkeypatch, rows)
    items = await collector.collect()
    assert [item.title for item in items] == ["Launch a", "Launch b", "Launch c"]
    assert [request.url.params["page"] for request in seen] == ["0", "1"]


@pytest.mark.asyncio
async def test_an_announcement_repeated_across_a_page_boundary_is_kept_once(monkeypatch):
    rows = [_row("a", "2026-12-12T10:00:00Z", AI), _row("b", "2026-12-11T10:00:00Z", AI)]
    collector, _ = _collector(monkeypatch, [rows[0], rows[1], rows[1], _row("old", "2026-11-01T00:00:00Z", AI)])
    assert [item.title for item in await collector.collect()] == ["Launch a", "Launch b"]


@pytest.mark.asyncio
async def test_no_configured_tag_reads_nothing(monkeypatch):
    collector, seen = _collector(monkeypatch, [_row("a", "2026-12-12T10:00:00Z", AI)])
    collector.config = AWSWhatsNewCollectorConfig(enabled=True, include_tags=[])
    assert await collector.collect() == []
    assert seen == []


@pytest.mark.asyncio
async def test_rows_without_a_readable_date_fail_the_source(monkeypatch):
    row = _row("a", "", AI)
    collector, _ = _collector(monkeypatch, [row])
    with pytest.raises(ValueError, match="no readable postDateTime"):
        await collector.collect()


@pytest.mark.asyncio
async def test_a_server_error_is_retried_then_fails_the_source(monkeypatch):
    calls = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        aws_whats_new.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer), **kw)
    )
    config = AWSWhatsNewCollectorConfig(enabled=True, include_tags=[AI], max_retries=2, retry_backoff_sec=0)
    with pytest.raises(Exception, match="503"):
        await AWSWhatsNewCollector(config, reference_time=REFERENCE).collect()
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_the_product_is_the_origin_and_the_publisher_the_source_line(monkeypatch):
    collector, _ = _collector(
        monkeypatch,
        [
            _row("x", "2026-12-12T10:00:00Z", AI, "general-products#amazon-bedrock"),
            _row("y", "2026-12-12T09:00:00Z", AI),
        ],
    )
    bedrock, untagged = await collector.collect()
    assert resolve_origin_key(bedrock) == "amazon-bedrock"
    # One vendor posts them all: an announcement with no product is its own origin, not the host's.
    assert resolve_origin_key(untagged) == untagged.url
    assert format_origin_label(bedrock) == "AWS What's New · amazon-bedrock"
    assert source_tag_and_metrics(bedrock) == ("AWS What's New", "")
