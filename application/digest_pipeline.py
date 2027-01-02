"""Digest orchestration: the single path from collected items to a stored digest, taken by both the
CLI (main.py) and the digest Lambda. The entrypoints hand in the sources, the models and the stores
(entrypoints/bootstrap.py); this module builds none of them."""

from __future__ import annotations

import asyncio
import gzip
import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, NamedTuple
from zoneinfo import ZoneInfo

from application.availability import add_availability_facts
from application.digest_generator import DigestGenerator
from application.history import (
    PublishedUrlLedger,
    ThreadsPostLedger,
    published_urls_from_snapshots,
)
from application.ports import (
    AvailabilityFacts,
    ContentSource,
    FollowUpSource,
    LanguageModels,
    MemoryStore,
    NoteText,
    PaidPageCheck,
    ResearchSources,
    StateStore,
)
from application.ranker import ContentRanker
from application.trend_tracker import TrendTracker
from domain.aggregator import ContentAggregator, normalize_url
from domain.digest_snapshot import DigestSnapshot
from domain.formatting import resolve_origin_key
from domain.models import CollectedItem, DigestResult, HealthReport, RankedItem, SourceHealth, SourceStatus
from shared import Config, SourceType, logger
from shared.config import PipelineConfig
from shared.naming import SCORED_TEXTS_PREFIX

if TYPE_CHECKING:
    from application.daily_visual import DailyVisualMaker


def resolve_digest_window(config: Config, date_arg: str | None = None) -> tuple[date, datetime]:
    """The digest's date and the collection cutoff derived from it.

    The reference time is MIDNIGHT AT THE END of the digest date in config.aws.timezone, and every
    collector's lookback_hours counts back from it — so a run at 19:00 KST still sees the whole day,
    and `--date` re-runs a past day with exactly the window that day had rather than the window
    ending now. Pure, so the boundary is testable without running the pipeline."""
    tz = ZoneInfo(config.aws.timezone)
    digest_date = date.fromisoformat(date_arg) if date_arg else datetime.now(tz).date()
    next_day = digest_date + timedelta(days=1)
    return digest_date, datetime(next_day.year, next_day.month, next_day.day, tzinfo=tz)


def log_story_shortfall(stories: int, target: int, candidates: int) -> None:
    """A digest under its target: INFO when the pool simply held fewer candidates above min_score (a quiet week of
    the AWS edition, every time), WARNING when candidates were there and the editor dropped them (a same-event
    duplicate legitimately does; a day that quietly halves is the same shape as a broken one)."""
    if stories >= target:
        return
    if candidates < target:
        logger.info(
            "Digest carries %d stories: the pool had %d candidates for a target of %d", stories, candidates, target
        )
        return
    logger.warning(
        "Digest carries %d stories, fewer than the target %d from %d candidates (a same-event duplicate can do this)",
        stories,
        target,
        candidates,
    )


async def run_collectors_with_health(
    config: Config, sources: list[tuple[str, ContentSource]]
) -> tuple[list[CollectedItem], HealthReport]:
    """Run every (name, source) at once and report each one's health: a failure reads FAILED, a stalled
    or unreadable park file STALE, a fraction of inputs DEGRADED."""
    if not sources:
        logger.warning("No active collectors")
        return [], HealthReport()
    labels = [label for label, _ in sources]
    collectors = [collector for _, collector in sources]
    for label in labels:
        logger.info("Starting collector: '%s'", label)
    tasks = [collector.collect() for collector in collectors]

    results = await asyncio.gather(*tasks, return_exceptions=True)
    items: list[CollectedItem] = []
    health: list[SourceHealth] = []
    for label, collector, result in zip(labels, collectors, results, strict=True):
        if isinstance(result, BaseException):
            health.append(SourceHealth(name=label, item_count=0, status=SourceStatus.FAILED, detail=str(result)))
            logger.warning("Collector '%s' failed: %s", label, result)
            continue
        items.extend(result)
        # Items arrived, but the source says they are stale or came from a fraction of its inputs.
        # Reported, never filtered: every item still reaches the aggregator.
        if (issue := collector.health_issue) is not None:
            status, detail = issue
            health.append(SourceHealth(name=label, item_count=len(result), status=status, detail=detail))
            logger.warning("Collector '%s' is %s: %s", label, status.value.upper(), detail)
            continue
        status = SourceStatus.OK if result else SourceStatus.EMPTY
        health.append(SourceHealth(name=label, item_count=len(result), status=status))
    for label, collector, result in zip(labels, collectors, results, strict=True):
        if isinstance(result, BaseException) or not isinstance(collector, FollowUpSource):
            continue
        others = [
            it
            for other, res in zip(labels, results, strict=True)
            if other != label and isinstance(res, list)
            for it in res
        ]
        try:
            extra = await collector.follow_up(others)
        except Exception as e:
            logger.warning("Collector '%s' follow-up failed (its first-pass items stand): %s", label, e)
            continue
        if extra:
            items.extend(extra)
            for entry in health:
                if entry.name == label:
                    entry.item_count += len(extra)
                    if entry.status == SourceStatus.EMPTY:
                        entry.status = SourceStatus.OK
    report = HealthReport(sources=health)
    # A source that ran clean and returned nothing is DARK: no exception, no stale park file, no
    # failure ratio. The config names which sources that is an incident for (the digest Lambda
    # alerts on the same list); log it loudly here so a local run sees it too.
    dark = report.watched_empty(config.collectors.alert_on_empty)
    if dark:
        logger.error("Source(s) returned NO items and are configured as must-not-be-empty: %s", ", ".join(dark))
    return items, report


class PipelineRun(NamedTuple):
    """What run_pipeline produced: the aggregated items, the candidate pool and the digest."""

    items: list[CollectedItem]
    ranked_items: list[RankedItem]
    digest: DigestResult


class RecentHistory(NamedTuple):
    """The recent snapshots, read once: `dedup` is the URL ledger's window, `titles` the longer title window."""

    dedup: list[DigestSnapshot]
    titles: list[DigestSnapshot]


def load_recent_history(config: Config, memory_store: MemoryStore, digest_date: date) -> RecentHistory:
    """Ages 1..ttl-1 seed cross-day dedup (today's own snapshot is excluded so a same-day re-run keeps its
    stories, and a story back on the TTL day is allowed again); ages 1..RECENT_TITLE_DAYS feed the titles.
    Raises when the store cannot be read."""
    dedup_days = config.pipeline.published_url_ttl_days - 1
    title_days = RECENT_TITLE_DAYS
    dated = memory_store.get_recent_digests_dated(digest_date, max(dedup_days, title_days))
    return RecentHistory(
        dedup=[snap for day, snap in dated if (digest_date - day).days <= dedup_days],
        titles=[snap for day, snap in dated if (digest_date - day).days <= title_days],
    )


class PublishIncomplete(RuntimeError):
    """A local run's Threads post failed or did not fully land. The digest is already persisted."""


def already_published(config: Config, digest_date: date, state_store: StateStore) -> bool:
    """True when the date's digest is already on Threads. A second run for it (a duplicate invoke, a
    local run) still persisted its own snapshot, leads and ledger entries before the post step skipped,
    so the record of the day became a digest nobody saw. With Threads posting off nothing can post, so a
    re-run is how a day's record is rebuilt."""
    if config.pipeline.enable_threads_post and ThreadsPostLedger(state_store).already_posted(digest_date):
        logger.warning("The %s digest is already on Threads; this run stops before collecting", digest_date)
        return True
    return False


async def run_pipeline(
    config: Config,
    models: LanguageModels,
    collected_items: list[CollectedItem],
    digest_date: date,
    *,
    state_store: StateStore,
    memory_store: Callable[[], MemoryStore],
    sibling_memory: Callable[[], list[MemoryStore]],
    paid_check: PaidPageCheck,
    note_text: NoteText,
    research: ResearchSources | None = None,
    availability: AvailabilityFacts | None = None,
    dry_run: bool = False,
) -> PipelineRun | None:
    """Aggregate, rank and write the day's digest, then record its stories and lead. `memory_store`
    is called once, to read the recent snapshots; a failed read costs only the dedup seed and the
    titles, never the run. The digest is neither stored nor published here: see persist_digest and
    publish_inline."""
    ledger = PublishedUrlLedger(state_store, config.pipeline.published_url_ttl_days)

    # Cross-day dedup draws from BOTH the ledger AND recent AgentCore Memory snapshots, so it
    # self-heals from existing history (and survives a lost/empty ledger) rather than only
    # suppressing dupes for runs after the ledger is first populated. URLs are normalized to the
    # ledger's canonical form so http/https + trailing-slash variants of a past story still match.
    # Re-normalized on read: a key written under an older normalize_url must still match.
    exclude_urls = {normalize_url(u) for u in ledger.recent_urls(digest_date)}
    try:
        history = await asyncio.to_thread(lambda: load_recent_history(config, memory_store(), digest_date))
    except Exception:
        logger.warning("Could not read the recent digest snapshots (non-fatal)", exc_info=True)
        history = RecentHistory([], [])
    exclude_urls |= {normalize_url(u) for u in published_urls_from_snapshots(history.dedup)}

    aggregator = ContentAggregator()
    items = aggregator.aggregate(collected_items, exclude_urls=exclude_urls)
    logger.info("Aggregated %d unique items (excluding %d recently-published URLs)", len(items), len(exclude_urls))

    if not items:
        logger.warning("No items to process after aggregation")
        return None
    # Serialized before the pool is built: require_primary and the availability facts write into the items.
    item_texts = json.dumps([i.model_dump(mode="json") for i in items], ensure_ascii=False).encode("utf-8")

    pool = await build_pool(
        config,
        models,
        items,
        history,
        sibling_snapshots(sibling_memory, digest_date),
        digest_date,
        paid_check=paid_check,
        note_text=note_text,
        availability=availability,
    )
    ranker, ranked_items, recent, availability_health = pool
    if not ranked_items:
        logger.warning("No items passed ranking threshold")
        return None

    trend_tracker = TrendTracker(config.pipeline, models, state_store)
    trends_context = trend_tracker.get_trends_context(today=digest_date)

    digest = await write_digest(
        config.pipeline,
        models,
        ranked_items,
        recent,
        trends_context=trends_context,
        today=digest_date,
        research=research if config.pipeline.evidence_remarks else None,
    )
    logger.info("Generated digest with %d ranked items", len(digest.ranked_items))
    # Carry the ranking verdict on the result so the delivery/alerting layer can say the digest was
    # built on an incomplete candidate pool — the digest itself looks normal either way.
    digest.ranking_health = ranker.health
    digest.availability_health = availability_health
    stories = len(digest.content.items) if digest.content else 0
    log_story_shortfall(stories, config.pipeline.top_n, len(ranked_items))
    if ranker.health.degraded:
        logger.error("Digest was built on an incomplete candidate pool: %s", ranker.health.summary())

    if dry_run:
        logger.info("DRY RUN - Digest output:\n%s", digest.digest_text)
        return PipelineRun(items, ranked_items, digest)

    try:
        # Trends only feed tomorrow's lead: a failed update must not cost today's post. The classifier
        # reads the stories, not the editor's lead and implications: fed those, the editor's own theses
        # came back as trends ("the digest cautioned ...") and then as tomorrow's arc.
        story_text = "\n\n".join(
            f"{item.title}\n{item.body}" for item in (digest.content.items if digest.content else [])
        )
        await trend_tracker.update_trends(story_text or digest.digest_text, digest_date.isoformat())
    except Exception:
        logger.error("Trend update failed (non-fatal; today's digest still ships)", exc_info=True)

    try:
        # Every aggregated item WITH its text, so a change to the ranking prompt, criteria, model or inputs can be
        # replayed on past days (gzipped; the stack keeps it SCORED_TEXTS_DAYS days).
        state_store.write_bytes(
            f"{SCORED_TEXTS_PREFIX}{digest_date.isoformat()}.json.gz",
            gzip.compress(item_texts),
        )
    except Exception:
        logger.warning("Failed to keep the day's item texts (non-fatal)", exc_info=True)

    try:
        # Every scored item's score and origin, not just the pool, with its same-story group, the paid-check
        # verdict and whether it took a seat: enough to replay a change to the slots, the caps or the threshold
        # on a past day without re-ranking; scored_texts/ keeps the texts a re-ranking needs.
        pooled = {r.item.url for r in ranked_items}
        state_store.write_json(
            f"{SCORED_ITEMS_PREFIX}{digest_date.isoformat()}.json",
            [
                {
                    "url": r.item.url,
                    "title": r.item.title,
                    "source": r.item.source_type.value,
                    "origin": resolve_origin_key(r.item),
                    "score": r.score,
                    "reasoning": r.reasoning,
                    # None with grouped=True: a story no other candidate told; with grouped=False: not grouped.
                    "story": ranker.story_of.get(r.item.item_id),
                    "grouped": ranker.grouped,
                    "paid": r.item.url in ranker.paid_urls,
                    "in_pool": r.item.url in pooled,
                }
                for r in ranker.scored
            ],
        )
    except Exception:
        logger.warning("Failed to keep the day's scored items (non-fatal)", exc_info=True)

    try:
        # The pool exactly as the editor read it (full text, quota flags, a note's PDF text): the stored
        # snapshot cuts each item to its share of the AgentCore event limit, so a replay from it judged
        # a shorter source than production wrote from.
        state_store.write_json(
            f"{POOLS_PREFIX}{digest_date.isoformat()}.json", [r.model_dump(mode="json") for r in ranked_items]
        )
    except Exception:
        logger.warning("Failed to keep the day's candidate pool (non-fatal)", exc_info=True)

    # Record the stories that became TODAY'S digest of record so future runs don't re-publish them.
    # Recorded at generation (post trend-update) — the same content.items the snapshot carries and
    # the visual Lambda delivers — not gated on downstream delivery, which is alarmed separately.
    try:
        if digest.content and digest.content.items:
            ledger.record([normalize_url(it.url) for it in digest.content.items], digest_date)
    except Exception:
        logger.warning("Failed to update the published-URL ledger (non-fatal)", exc_info=True)

    return PipelineRun(items, ranked_items, digest)


class CandidatePool(NamedTuple):
    """What build_pool produced: the ranker (its health and scores), the pool, the editor's context and the
    availability lookup's health."""

    ranker: ContentRanker
    ranked_items: list[RankedItem]
    recent: EditorContext
    availability_health: SourceHealth | None


async def build_pool(
    config: Config,
    models: LanguageModels,
    items: list[CollectedItem],
    history: RecentHistory,
    sibling: list[DigestSnapshot],
    digest_date: date,
    *,
    paid_check: PaidPageCheck,
    note_text: NoteText,
    availability: AvailabilityFacts | None = None,
) -> CandidatePool:
    """The aggregated items to the editor's candidate pool (ranking, story groups, slots, primary stories,
    availability facts): the one path run_pipeline and the eval harness's ranking replay share."""
    # Over-select (top_n + buffer): the editor picks the strongest top_n distinct stories from it.
    select_count = config.pipeline.top_n + config.pipeline.digest_candidate_buffer
    ranker = ContentRanker(config.pipeline, models, paid_check)
    recent = editor_context(history, sibling, config.pipeline)
    ranked_items = await ranker.rank(items, select_count=select_count, recent_titles=recent.titles)
    logger.info("Ranked %d items (from %d)", len(ranked_items), len(items))
    availability_health = None
    if ranked_items:
        await require_primary(
            ranked_items, config.pipeline.primary_quota, config.pipeline.primary_source_types, note_text
        )
        if config.pipeline.availability is not None and availability is not None:
            availability_health = await add_availability_facts(
                config.pipeline.availability, models, availability, ranked_items, digest_date
            )
    return CandidatePool(ranker, ranked_items, recent, availability_health)


async def require_primary(
    pool: list[RankedItem], quota: int, source_types: list[SourceType], note_text: NoteText
) -> None:
    """Mark the `quota` best-scored pool items of `source_types` as stories the editor must carry, and
    give each research note among them its full text: the editor picked the press report of a view over
    the view's own note or post, whose summary or post was too thin to write from."""
    if not quota:
        return
    chosen = sorted((r for r in pool if r.item.source_type in source_types), key=lambda r: -r.score)[:quota]
    for r in chosen:
        r.item.primary = True
        if r.item.source_type == SourceType.RESEARCH:
            text = await note_text(r.item)
            if text:
                r.item.text = f"{r.item.text}\n\n{text}"
    logger.info(
        "Primary stories the editor must carry: %s", ", ".join(f"{r.item.title[:50]!r} ({r.score:.2f})" for r in chosen)
    )


def sibling_snapshots(stores: Callable[[], list[MemoryStore]], digest_date: date) -> list[DigestSnapshot]:
    """The other editions' snapshots for the digest date and the day before, newest first: what this
    Threads account posted in the last day or so. The editions run at different hours (07:00 and 19:00),
    so the same date can already be live. Best-effort: it only steers the ranker and the editor."""
    out: list[DigestSnapshot] = []
    try:
        for store in stores():
            today = store.get_digest(digest_date.isoformat())
            out += ([today] if today else []) + store.get_recent_digests(digest_date, 1)
    except Exception:
        logger.warning("Could not read the other editions' recent digests (non-fatal)", exc_info=True)
    return out


class EditorContext(NamedTuple):
    """What the recent digests tell the ranker and the editor: story titles and angles, newest first."""

    titles: list[str]
    leads: list[str]
    remarks: list[str]


def editor_context(history: RecentHistory, sibling: list[DigestSnapshot], config: PipelineConfig) -> EditorContext:
    """This edition's recent snapshots joined by the other editions' on the same account."""
    return EditorContext(
        titles=list(dict.fromkeys(_recent_story_titles(history.titles) + _recent_story_titles(sibling))),
        leads=recent_angles(history.dedup, config, with_implications=False) + recent_angles(sibling, config),
        remarks=recent_remarks(history.titles, config),
    )


async def write_digest(
    config: PipelineConfig,
    models: LanguageModels,
    pool: list[RankedItem],
    recent: EditorContext,
    *,
    trends_context: str,
    today: date,
    research: ResearchSources | None = None,
) -> DigestResult:
    """The editor's call on a ranked pool: the one path run_pipeline and the eval harness's replay share,
    so an input added to the editor reaches both."""
    return await DigestGenerator(config, models).generate(
        pool,
        trends_context=trends_context,
        today=today,
        recent_leads=recent.leads,
        recent_titles=recent.titles,
        recent_remarks=recent.remarks,
        research=research,
    )


def _recent_story_titles(snapshots: list[DigestSnapshot]) -> list[str]:
    """Story titles from the recent snapshots (newest first), so the ranker can judge Novelty and the
    editor selection against what recent digests ran: information, not a filter."""
    titles = [item.title for snap in snapshots if snap.content for item in snap.content.items if item.title]
    return list(dict.fromkeys(titles))


def recent_angles(
    snapshots: list[DigestSnapshot], config: PipelineConfig, *, with_implications: bool = True
) -> list[str]:
    """The angles the next digest must not repeat (newest first): the last recent_leads_window leads (the
    editor is shown each one's thesis sentence, so the countdown gag never reaches the comparison) and
    the implications of the last RECENT_IMPLICATION_SNAPSHOTS snapshots (the other editions' angles; this
    edition's own remarks reach the editor through recent_remarks instead)."""
    leads = [snap.content.lead for snap in snapshots if snap.content and snap.content.lead.strip()]
    if not with_implications:
        return leads[: config.recent_leads_window]
    recent = [snap.content for snap in snapshots[:RECENT_IMPLICATION_SNAPSHOTS] if snap.content]
    implications = [item.implication for content in recent for item in content.items if item.implication.strip()]
    return leads[: config.recent_leads_window] + implications


def recent_remarks(snapshots: list[DigestSnapshot], config: PipelineConfig) -> list[str]:
    """This edition's closing remarks as readers saw them (the cited finding, then the view) over the last
    recent_leads_window snapshots, newest first: the editor and the evidence step see what it recently closed on,
    in their own block."""
    recent = [snap.content for snap in snapshots[: config.recent_leads_window] if snap.content]
    remarks = (
        " ".join(filter(None, (item.evidence.strip(), item.implication.strip()))) for c in recent for item in c.items
    )
    return [remark for remark in remarks if remark]


RECENT_IMPLICATION_SNAPSHOTS = 2
SCORED_ITEMS_PREFIX = "scored_items/"
POOLS_PREFIX = "pools/"
RECENT_TITLE_DAYS = 14


def persist_digest(
    ranked_items: list[RankedItem], digest: DigestResult, digest_date: date, memory: MemoryStore
) -> None:
    """Persist the digest snapshot (the single path used by both the local CLI and the Lambda handler):
    the visual Lambda publishes off it, and later runs dedup against it."""
    memory.put_digest(digest_date.isoformat(), DigestSnapshot(ranked_items, digest))


async def publish_inline(
    maker: DailyVisualMaker,
    ranked_items: list[RankedItem],
    digest: DigestResult,
    digest_date: date,
    *,
    force_republish: bool = False,
) -> None:
    """The local run's visual and Threads post, inline (in AWS the digest Lambda fires the visual
    Lambda instead). Locally there is no alert: PublishIncomplete is the only place a failed or
    partial post can show, as main.py's exit code. Persist the digest BEFORE calling this: a store
    that fails after the post went up would leave the day's posted digest stored nowhere."""
    try:
        posted = await maker.run(ranked_items, digest.content, today=digest_date, force_republish=force_republish)
    except Exception as e:
        logger.error("Daily visual step failed", exc_info=True)
        raise PublishIncomplete(f"The {digest_date} visual/Threads step failed: {e}") from e
    logger.info("Daily visual %s", "posted" if posted else "skipped")
    if maker.threads_unprotected:
        logger.error("Do NOT re-run %s: it is on Threads but not recorded as posted", digest_date)
    outcome = maker.threads_outcome
    if outcome is not None and outcome.posted < outcome.expected:
        raise PublishIncomplete(
            f"The {digest_date} Threads post did not fully land ({outcome.summary()}); root {outcome.root_id or '-'}"
            + (f", standalone {', '.join(outcome.detached)}" if outcome.detached else "")
        )
