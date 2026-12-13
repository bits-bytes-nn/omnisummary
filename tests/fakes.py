"""In-memory stand-ins for the application's ports (application/ports.py), handed to the core the way
entrypoints/bootstrap.py hands it the real adapters. A test that uses them cannot reach Threads,
OpenAI or AWS whatever it does."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, create_autospec

from adapters.threads import ThreadsGateway
from application.ports import StateStore
from domain.models import ThreadsDelivery


class MemoryStateStore(StateStore):
    def __init__(self) -> None:
        self.blobs: dict[str, str] = {}

    def read(self, key: str) -> str | None:
        return self.blobs.get(key)

    def write(self, key: str, content: str) -> None:
        self.blobs[key] = content


class FakeComments:
    def __init__(self, posts=None, conversation=None, publish=None) -> None:
        self.fetch_own_posts = AsyncMock(return_value=list(posts or []))
        self.fetch_conversation = AsyncMock(return_value=list(conversation or []))
        self.publish_reply = publish or AsyncMock(return_value="reply-id")


class FakeThreads:
    """`post_thread` is an AsyncMock answering `outcome`; `comments()` yields `session`."""

    publish_budget_sec = ThreadsGateway.publish_budget_sec
    reply_publish_reserve_sec = ThreadsGateway.reply_publish_reserve_sec

    def __init__(self, outcome: ThreadsDelivery | None = None, *, side_effect=None, session=None) -> None:
        # Specced on the port: a bare AsyncMock accepted any arguments, so a caller passing a renamed or
        # missing keyword still passed every test.
        self.post_thread = create_autospec(ThreadsGateway, instance=True).post_thread
        self.post_thread.return_value = outcome or ThreadsDelivery(2, 2)
        self.post_thread.side_effect = side_effect
        self.session = session or FakeComments()

    @asynccontextmanager
    async def comments(self):
        yield self.session


class FakeRenderer:
    def __init__(self, *, ready: bool = True, image: bytes = b"PNG") -> None:
        self.ready = MagicMock(return_value=ready)
        self.render = MagicMock(return_value=image)
        self.is_moderation_error = MagicMock(return_value=False)


async def nothing_paid(urls: list[str]) -> set[str]:
    return set()


async def no_note_text(item) -> str:
    return ""


def fake_models() -> MagicMock:
    """A LanguageModels whose truncator is a real no-op: a bare MagicMock would put its repr into a
    prompt while every assertion still passed."""
    models = MagicMock()
    models.truncate_to_tokens.side_effect = lambda text, max_tokens: text
    return models


class FakeSources:
    """ResearchSources answering canned text; each method is an AsyncMock to assert on."""

    def __init__(self, *, search: str = "", papers: str = "", page: str = "", image=None, quote: str = "") -> None:
        self.failures: Counter[str] = Counter()
        self.web_search = AsyncMock(return_value=search)
        self.market_quote = AsyncMock(return_value=quote)
        self.analyst_ratings = AsyncMock(return_value=quote)
        self.paper_search = AsyncMock(return_value=papers)
        self.read_page = AsyncMock(return_value=page)
        self.fetch_image = AsyncMock(return_value=image)


def snapshot(lead: str = "리드.", items=()):
    """A stored digest snapshot carrying `lead` and stories built from partial dicts (title/url/body default)."""
    from domain.digest_snapshot import DigestSnapshot
    from domain.models import DigestContent, DigestItem, DigestResult

    stories = [DigestItem(**{"title": "t", "url": "https://e.com/x", "body": "b", **it}) for it in items]
    return DigestSnapshot([], DigestResult(digest_text="t", content=DigestContent(lead=lead, items=stories)))


def StructuredLambda(runnable):  # noqa: N802 - reads as the wrapper it stands in for
    """A stand-in chat model for code that may call `.with_structured_output(...)`: the runnable itself
    answers AIMessages; the structured variant runs them through the parser langchain-aws's json_schema
    mode uses, so a Pydantic schema yields a model and an answer outside it raises OutputParserException."""
    from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
    from pydantic import BaseModel

    def structured(schema, include_raw=False, **kwargs):
        from langchain_core.exceptions import OutputParserException
        from langchain_core.runnables import RunnableLambda

        is_model = isinstance(schema, type) and issubclass(schema, BaseModel)
        parser = PydanticOutputParser(pydantic_object=schema) if is_model else JsonOutputParser()
        if not include_raw:
            return runnable | parser

        def with_raw(message):
            # langchain's include_raw shape: the parse failure is returned, not raised.
            try:
                return {"raw": message, "parsed": parser.invoke(message), "parsing_error": None}
            except OutputParserException as e:
                return {"raw": message, "parsed": None, "parsing_error": e}

        return runnable | RunnableLambda(with_raw)

    runnable.with_structured_output = structured
    return runnable
