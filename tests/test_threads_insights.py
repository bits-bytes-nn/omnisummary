from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from adapters import threads


def _response(payload, status=200):
    return httpx.Response(status, json=payload, request=httpx.Request("GET", "https://graph.threads.net/x"))


async def test_each_recent_post_carries_its_reader_counts(monkeypatch):
    monkeypatch.setattr(threads, "resolve_secret", lambda *_a, **_k: "token")
    answers = {
        "/me/threads": _response({"data": [{"id": "r1", "timestamp": "2026-12-15T10:05:00+0000", "text": "루트"}]}),
        "/me/replies": _response({"data": [{"id": "p1", "timestamp": "2026-12-15T10:06:00+0000", "text": "답글"}]}),
        "/r1/insights": _response(
            {"data": [{"name": "views", "values": [{"value": 120}]}, {"name": "likes", "values": [{"value": 3}]}]}
        ),
        "/p1/insights": _response({}, status=500),
    }

    sent = []

    async def get(url, params=None):
        sent.append(params or {})
        return next(r for path, r in answers.items() if url.endswith(path))

    client = MagicMock(get=AsyncMock(side_effect=get))
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    with patch.object(threads.httpx, "AsyncClient", return_value=client) as factory:
        rows = await threads.recent_post_insights(7)
    # The token is in the header, never a query parameter: an HTTP error's message carries the URL into the logs.
    assert factory.call_args.kwargs["headers"] == {"Authorization": "Bearer token"}
    assert all("access_token" not in p for p in sent)
    assert rows[0] == {
        "id": "r1",
        "kind": "root",
        "timestamp": "2026-12-15T10:05:00+0000",
        "text": "루트",
        "views": 120,
        "likes": 3,
    }
    # An unreadable post keeps its row, without counts.
    assert rows[1]["id"] == "p1" and "views" not in rows[1]


async def test_no_token_records_nothing(monkeypatch):
    monkeypatch.setattr(threads, "resolve_secret", lambda *_a, **_k: "")
    assert await threads.recent_post_insights(7) == []


async def test_the_ai_lambda_saves_a_days_insights_and_never_fails_on_them():
    from entrypoints import digest_handler
    from tests.fakes import MemoryStateStore

    store = MemoryStateStore()
    with patch.object(digest_handler.bootstrap, "threads_insights", new=AsyncMock(return_value=[{"id": "r1"}])):
        await digest_handler._record_insights(store, date(2026, 12, 16))
    assert store.read_json("threads_insights/2026-12-16.json") == [{"id": "r1"}]
    with patch.object(digest_handler.bootstrap, "threads_insights", new=AsyncMock(side_effect=RuntimeError("down"))):
        await digest_handler._record_insights(store, date(2026, 12, 17))
    assert store.read_json("threads_insights/2026-12-17.json") is None
    with patch.object(digest_handler.bootstrap, "threads_insights", new=AsyncMock(return_value=[])):
        await digest_handler._record_insights(store, date(2026, 12, 18))
    assert store.read_json("threads_insights/2026-12-18.json") is None


async def test_an_unreadable_list_keeps_the_other_lists_rows(monkeypatch):
    monkeypatch.setattr(threads, "resolve_secret", lambda *_a, **_k: "token")

    async def get(url, params=None):
        if url.endswith("/me/threads"):
            return _response(
                {"data": [{"id": "r1"}], "paging": {"next": "https://graph.threads.net/v1.0/me/threads?page=2"}}
            )
        if "page=2" in url:
            return _response({"data": [{"id": "r2"}]})
        if url.endswith("/me/replies"):
            return _response({}, status=429)
        return _response({"data": [{"name": "views", "values": [{"value": 1}]}]})

    client = MagicMock(get=AsyncMock(side_effect=get))
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    with patch.object(threads.httpx, "AsyncClient", return_value=client):
        rows = await threads.recent_post_insights(7)
    assert [r["id"] for r in rows] == ["r1", "r2"]


def test_a_paging_url_loses_its_token():
    assert threads._without_token("https://graph.threads.net/v1.0/me/threads?access_token=SECRET&after=abc") == (
        "https://graph.threads.net/v1.0/me/threads?after=abc"
    )
    assert threads._without_token(None) is None
