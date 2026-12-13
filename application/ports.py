"""The ports the application core reaches the outside world through.

The core (application/, domain/) depends only on these. Adapters (adapters/) implement them, and
the entrypoints build the adapters in entrypoints/bootstrap.py and hand them in, so a test hands
in a fake instead: nothing in the core can reach AWS, Threads, OpenAI or the web on its own."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from datetime import date, datetime, timedelta
from typing import Any, Literal, NamedTuple, Protocol

from langchain_core.language_models import BaseChatModel

from domain.digest_snapshot import DigestSnapshot
from domain.models import CollectedItem, ImageAsset, SourceStatus, ThreadsComment, ThreadsDelivery
from shared.logger import logger
from shared.models import ModelStage


class StateReadError(RuntimeError):
    """The state blob could NOT be read — distinct from "there is no history yet".

    Both used to come back as None, so a throttled/denied S3 GET read as an empty ledger and the
    next read-modify-write persisted that emptiness: the published-URL ledger and the Threads idempotency
    marker were both blanked by one failed read.

    Every consumer handles this the same way: log at ERROR, treat the history as UNKNOWN, and SKIP
    the write. It must never reach a publish path — a lost digest is strictly worse than a run
    without history.
    """


class StateStore(ABC):
    """Blob store for the structured trends memory (read-modify-write each run).

    Distinct from MemoryStore by design — and NOT replaceable by it.
    trends.json is a deliberately time-varying document with explicit code-managed
    merge and retention of topic threads. AgentCore's managed strategies extract STABLE
    records (semantic facts, user preferences) or per-session summaries; even
    customMemoryStrategy can only *append to* those built-in prompts, not implement
    trend-thread maintenance. So trends.json stays the system of record for trends;
    MemoryStore holds the digest snapshots the visual Lambda, recall and the next day's run read.
    """

    @abstractmethod
    def read(self, key: str) -> str | None: ...

    @abstractmethod
    def write(self, key: str, content: str) -> None: ...

    def read_json(self, key: str, default: Any = None) -> Any:
        """Read and parse a JSON blob; return default on missing/corrupt content.

        Raises StateReadError when the blob could not be READ at all — corrupt content is a
        recoverable "start fresh", an unreadable store is not."""
        raw = self.read(key)
        if not raw:
            return default
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            logger.warning("State key '%s' held invalid JSON; using default", key)
            return default

    def write_json(self, key: str, value: Any) -> None:
        self.write(key, json.dumps(value, ensure_ascii=False))


class MemoryReadError(RuntimeError):
    """The digest snapshot could NOT be read — distinct from "there is no snapshot for that date".

    Both used to come back as None, so a throttled/denied/misconfigured AgentCore read was
    indistinguishable from a day that simply has no digest: the visual Lambda logged "nothing to
    publish", returned 200, and the day's digest — whose only delivery path that Lambda is — was
    never posted, with no alarm.

    A consumer that PUBLISHES must let this escape (a failed invoke fires the Errors alarm and
    lands in the DLQ; retry_attempts=0 means it cannot duplicate a post). A consumer that only
    ENRICHES — the cross-day dedup seed in run_pipeline — keeps catching it and degrades, because a
    lost dedup hint is harmless while a lost digest is not.
    """


class MemoryStore(ABC):
    """Persistence boundary for the structured digest snapshot, one per digest date.

    The visual Lambda reloads the day's snapshot to publish it, the pipeline reads recent ones to
    seed cross-day dedup, and the research CLI's recall_digest reads one back. Trend memory lives in
    the structured trends.json owned by the TrendTracker, not here.
    """

    @abstractmethod
    def put_raw(self, digest_date: str, state: dict[str, Any]) -> None:
        """Store the serialized snapshot for the date (adapters own the wire format and its limits)."""

    @abstractmethod
    def get_raw(self, digest_date: str) -> dict[str, Any] | None:
        """The serialized snapshot for the date, or None; raises MemoryReadError when unreadable."""

    def put_digest(self, digest_date: str, snapshot: DigestSnapshot) -> None:
        self.put_raw(digest_date, snapshot.to_dict())

    def get_digest(self, digest_date: str) -> DigestSnapshot | None:
        """The snapshot stored FOR that ISO date, or None when the date has none. Readers get the value
        object, never the dict: three of them walked `.get("digest_result").get("content")` chains that
        would have read a renamed field as an empty history.

        Keyed by the digest date rather than "the latest": digest_result.generated_at is UTC and
        would false-mismatch the KST digest date on every pre-09:00 KST run.

        Raises MemoryReadError when the snapshot could not be READ (as opposed to not existing),
        so a publish path never mistakes an unreadable store for an empty day; a stored snapshot that
        no longer parses is unreadable too.
        """
        data = self.get_raw(digest_date)
        if not data:
            return None
        try:
            return DigestSnapshot.from_dict(data)
        except (ValueError, TypeError, AttributeError) as e:
            raise MemoryReadError(f"The digest snapshot for {digest_date} does not parse: {e}") from e

    def get_recent_digests(self, before: date, days: int) -> list[DigestSnapshot]:
        """The snapshots of get_recent_digests_dated, without their dates."""
        return [snapshot for _, snapshot in self.get_recent_digests_dated(before, days)]

    def get_recent_digests_dated(self, before: date, days: int) -> list[tuple[date, DigestSnapshot]]:
        """The snapshots for the `days` dates preceding `before` (newest first), skipping dates that
        have none. Seeds cross-day dedup with the SAME window the published-URL ledger uses, and
        never includes `before` itself, so a same-day re-run keeps its own stories.

        Session ids are deterministic (`digest-YYYY-MM-DD`), so this reads exactly `days` sessions
        instead of listing every session ever stored. Best-effort per date: it only ENRICHES the
        dedup seed, so one unreadable day (a snapshot that no longer parses included) is logged and
        skipped whole rather than failing the read; the URL ledger still excludes that day's stories."""
        out: list[tuple[date, DigestSnapshot]] = []
        for offset in range(1, max(0, days) + 1):
            day = before - timedelta(days=offset)
            try:
                snapshot = self.get_digest(day.isoformat())
            except MemoryReadError as e:
                logger.warning("Skipping the digest snapshot for %s: %s", day, e)
                continue
            if snapshot is not None:
                out.append((day, snapshot))
        return out


class LanguageModels(Protocol):
    """Chat models by stage: config assigns each stage its model, and the stage tags the spend."""

    def get_model(self, stage: ModelStage, **kwargs: Any) -> BaseChatModel: ...

    def model_id(self, stage: ModelStage) -> str: ...

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str: ...


class ImageRenderer(Protocol):
    """Prompt -> image bytes (the daily comic)."""

    def ready(self) -> bool:
        """Whether a render can be attempted at all (its credential is readable and set). Logs why not."""
        ...

    def render(self, prompt: str, size: str, inputs: Sequence[bytes], label: str) -> bytes:
        """Blocking: the caller runs it off the event loop. `inputs` are reference images."""
        ...

    def is_moderation_error(self, exc: Exception) -> bool: ...


class PublishError(RuntimeError):
    """Threads refused or failed a post. `may_be_live`: the failure came back from the publish step in
    a way that can answer a post that went up, so posting the same text again may duplicate it.
    `transient`: another attempt may succeed."""

    def __init__(self, status: int, detail: str, *, may_be_live: bool, transient: bool) -> None:
        super().__init__(f"Threads publish failed ({status}): {detail}")
        self.status = status
        self.detail = detail
        self.may_be_live = may_be_live
        self.transient = transient


class ThreadsComments(Protocol):
    """One authenticated session over the account's posts and the comments under them."""

    async def fetch_own_posts(self, since: datetime) -> list[ThreadsComment]: ...

    async def fetch_conversation(self, media_id: str) -> list[ThreadsComment]: ...

    async def publish_reply(self, text: str, reply_to_id: str) -> str:
        """The reply's id. Raises PublishError when Threads refuses or fails it."""
        ...


class ThreadsPublisher(Protocol):
    # Seconds a post set may still need once its image is ready (the root and the reply chain), so a caller
    # under a deadline stops the image work in time.
    publish_budget_sec: float
    # Seconds one reply's publish may take at worst (its full retry ladder).
    reply_publish_reserve_sec: float

    async def post_thread(
        self,
        root_text: str,
        replies: list[str],
        *,
        image_bytes: bytes | None = None,
        image_content_type: str = "image/png",
        image_alt: str = "",
        deadline: float | None = None,
    ) -> ThreadsDelivery:
        """A root post (with the image when there is one) and one flat reply per entry of `replies`.
        Never raises for a Threads failure: the verdict says what landed."""
        ...

    def comments(self) -> AbstractAsyncContextManager[ThreadsComments]: ...


class PaidPageCheck(Protocol):
    """Of the given URLs, the ones whose page declares itself paid (schema.org isAccessibleForFree)."""

    async def __call__(self, urls: list[str]) -> set[str]: ...


class NoteText(Protocol):
    """The full text of a research note (its attached document), "" when it cannot be read."""

    async def __call__(self, item: CollectedItem) -> str: ...


class ContentSource(Protocol):
    """One collector. After collect(), `health_issue` is (STALE or DEGRADED, why) when its items are
    usable but not healthy (a stalled sync, a fraction of its inputs answering), else None."""

    @property
    def health_issue(self) -> tuple[SourceStatus, str] | None: ...

    async def collect(self) -> list[CollectedItem]: ...


class InferenceProfile(NamedTuple):
    """A system inference profile that serves a model from the region, with AWS's own description of where it
    routes requests ("Routes requests to … globally across all supported AWS Regions")."""

    id: str
    routing: str


class BedrockModel(NamedTuple):
    """One foundation model the region's Bedrock lists: whether the region invokes it on demand itself
    (in-Region), and the system inference profiles that serve it there."""

    name: str
    in_region: bool
    profiles: tuple[InferenceProfile, ...]


class Catalog(NamedTuple):
    """A region's availability catalog: name -> AWS's status word, and whether every page was read."""

    products: dict[str, str]
    complete: bool


class DocChunk(NamedTuple):
    title: str
    url: str
    text: str


class AvailabilityFacts(Protocol):
    """Where a provider offers what, for one region: its regional availability catalog (name -> the provider's
    status word, explained by `status_legend`), its model list, and a documentation search. `catalog_source`
    and `models_source` name where those answers come from, for the reader."""

    catalog_source: str
    models_source: str
    status_legend: str

    async def catalog(self) -> Catalog: ...

    async def bedrock_models(self) -> dict[str, BedrockModel]: ...

    async def search_documentation(self, query: str, limit: int) -> list[DocChunk]: ...


class ResearchSources(Protocol):
    """What the research agent reads. Each search answers formatted text, one "URL:" line per result."""

    # Failed searches so far, by "<backend> <status>" (counts only): a failure answers text like an empty search.
    failures: Counter[str]

    async def web_search(
        self,
        query: str,
        *,
        topic: Literal["news"] | None = None,
        time_range: str | None = None,
        include_domains: list[str] | None = None,
    ) -> str: ...

    async def paper_search(self, query: str) -> str: ...

    async def read_page(self, url: str) -> str:
        """The page's text, or "" when it could not be read."""
        ...

    async def fetch_image(self, url: str) -> ImageAsset | None:
        """The page's representative image (og:image), or None."""
        ...

    async def market_quote(self, symbol: str, period: str = "5d") -> str:
        """Closes over `period` (5d, 1mo, 6mo, 1y, 5y) with its high and low for one ticker, as one result
        block, or "" if unknown."""
        ...

    async def analyst_ratings(self, symbol: str) -> str:
        """Analyst consensus and recent dated rating/target actions for one stock, as one result block,
        or "" if unknown."""
        ...
