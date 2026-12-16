from __future__ import annotations

import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from application.history import ThreadsPostLedger
from application.ports import StateStore, ThreadsPublisher
from domain.models import DigestContent, ThreadsDelivery
from domain.renderers import render_threads_posts, root_title
from shared import get_correlation_id, logger
from shared.config import Config
from shared.naming import THREADS_POSTS_PREFIX


class DigestPublisher:
    """The digest's publish path: the Threads root + reply chain and that chain's idempotency ledger.

    It stands apart from DailyVisualMaker: the image is an
    OPTIONAL argument, so a failed render is just a text-only publish and cannot short-circuit the
    day's digest by construction — and the publish path is exercisable without an OpenAI key.

    Best-effort in both directions: no failure escapes into the pipeline, and every outcome is left
    on `threads_outcome` so the caller can alert on a partial or missing delivery."""

    def __init__(self, config: Config, store: StateStore | None, threads: ThreadsPublisher) -> None:
        self.config = config
        self.threads = threads
        # Last Threads publish outcome (posted/expected posts), for the caller's metrics/alerts.
        self.threads_outcome: ThreadsDelivery | None = None
        # None means "the caller tried to build the store and it failed": publish without the ledger.
        self.threads_ledger: ThreadsPostLedger | None = ThreadsPostLedger(store) if store is not None else None
        self.store = store
        # Posts are (or may be) live but the ledger does not carry the date: a replay or a re-run would
        # post the day again. The caller alerts on it.
        self.unprotected = False

    def _record_posts(self, post_date: date, outcome: ThreadsDelivery) -> None:
        """The ids of every post the day put on the account (`threads_posts/<date>.json`, appended per publish): what
        to delete before a re-post. Best-effort: a write failure is logged, never raised."""
        if self.store is None or not (outcome.root_id or outcome.detached):
            return
        key = f"{THREADS_POSTS_PREFIX}{post_date.isoformat()}.json"
        try:
            earlier = self.store.read_json(key)
            if not isinstance(earlier, list) and self.store.read(key):
                # Unreadable, not absent: those are the ids to delete before a re-post, so never write over them.
                key = f"{THREADS_POSTS_PREFIX}{post_date.isoformat()}.{int(time.time())}.json"
                logger.warning("The %s post-id record is unreadable; writing this publish to %s", post_date, key)
                earlier = []
            earlier = earlier or []
            entry = {"root": outcome.root_id, "replies": list(outcome.reply_ids), "detached": list(outcome.detached)}
            self.store.write_json(key, [*earlier, entry])
        except Exception:
            logger.warning("Could not record the %s post ids", post_date, exc_info=True)

    def has_a_destination(self, content: DigestContent | None, post_date: date, force_republish: bool) -> bool:
        """Whether anything can still be published for this date — checked BEFORE the visual is
        rendered, so a day with no destination doesn't pay for an LLM editor pass plus a gpt-image
        render it can never publish. Owns the logging and the delivery verdict for both refusals."""
        if self._nothing_left_to_publish(post_date, force_republish):
            if self.config.pipeline.enable_threads_post:
                logger.info("Threads digest for %s already posted, skipping (use force to re-publish)", post_date)
            else:
                logger.info("Threads posting is disabled; nothing to publish for %s", post_date)
            return False
        if not (content and content.items):
            # A story-less digest is deliberately NOT posted to Threads (that shape published the
            # broken 2026-08-13/08-17 roots), so there is no destination left for an image. Record
            # the same verdict _post_threads would have, so the caller's delivery alert still fires
            # for the unpublished day.
            logger.error(
                "Digest for %s carries no stories; skipping the visual render (the day stays retryable)",
                post_date,
            )
            if self.config.pipeline.enable_threads_post:
                self.threads_outcome = ThreadsDelivery(0, 1)
            return False
        return True

    def _nothing_left_to_publish(self, post_date: date, force_republish: bool) -> bool:
        """True when the day is provably done: Threads is the only channel, and either it is off or
        it already carries this date's digest."""
        if not self.config.pipeline.enable_threads_post:
            return True
        if force_republish:
            return False
        return bool(self.threads_ledger and self.threads_ledger.already_posted(post_date))

    async def publish(
        self,
        content: DigestContent | None,
        *,
        image_bytes: bytes | None = None,
        image_alt: str = "",
        today: date | None = None,
        force_republish: bool = False,
        deadline: float | None = None,
    ) -> bool:
        """Publish the digest to Threads, with the image (and its alt text) when there is one."""

        if not self.config.pipeline.enable_threads_post:
            return False
        post_date = today or datetime.now(ZoneInfo(self.config.aws.timezone)).date()

        # Root = the lead (countdown already prepended) plus the visual; one reply per story. A digest
        # with no stories is never posted: a story-less root ships a broken post and spends the day.
        if not (content and content.items):
            logger.error("No digest stories to post to Threads for %s; skipping (day stays retryable)", post_date)
            # Record a verdict so the caller alerts: expected=1, posted=0 cannot read as success.
            self.threads_outcome = ThreadsDelivery(0, 1)
            return False
        root_text, replies = render_threads_posts(
            content,
            self.config.pipeline.threads_footer,
            self.config.pipeline.implication_label,
            root_title(self.config.pipeline.threads_root_title, post_date, self.config.aws.days_between_runs),
            self.config.pipeline.threads_source_line,
        )

        # Idempotency: a dated ledger marker, claimed BEFORE the multi-minute post so a concurrent
        # invoke skips, and rolled back on failure only if THIS run (run_id) wrote it, so a retry stays
        # possible without erasing another run's successful post.
        run_id = get_correlation_id() or ""
        was_marked = bool(self.threads_ledger and self.threads_ledger.already_posted(post_date))
        if was_marked and not force_republish:
            logger.info("Threads digest for %s already posted, skipping (use force to re-publish)", post_date)
            return False
        if self.threads_ledger and not was_marked:
            try:
                self.threads_ledger.mark(post_date, run_id)
            except Exception:
                # ERROR: without the marker nothing stops a replay of a failed day from posting again.
                logger.error("Failed to record the Threads post marker; a replay is not protected", exc_info=True)

        try:
            outcome = await self.threads.post_thread(
                root_text=root_text,
                replies=replies,
                image_bytes=image_bytes,
                image_alt=image_alt,
                deadline=deadline,
            )
        except Exception:
            # post_thread reports its own failures in the outcome, so an exception here broke that
            # contract somewhere past the request: the root may be live. Uncertain, so the tail below
            # keeps (or confirms) the marker and a replay cannot post a second root (the alert says so).
            logger.error("Threads post raised; the root may be live, keeping the post marker", exc_info=True)
            outcome = ThreadsDelivery(0, 1 + len([r for r in replies if r.strip()]), uncertain=True)
        # Expose the (posted, expected) counts so the caller can report/alert on a partial chain.
        # Branch on .published explicitly — the outcome tuple itself is ALWAYS truthy, so `if
        # outcome:` would treat a 0-of-6 post as a success and skip the ledger rollback.
        self.threads_outcome = outcome
        self._record_posts(post_date, outcome)
        # Released only when NOTHING went up. A root whose replies all failed is live on the account,
        # and so may be one whose publish step failed ambiguously: a re-run for the date would post a
        # second root next to it. The caller still alerts.
        if outcome.posted == 0 and not outcome.uncertain and not was_marked:
            self._release_threads_marker(post_date, run_id)
        elif self.threads_ledger is None:
            # No ledger at all (the store could not be built): the posts are (or may be) live and nothing
            # records it, so a replay would post the day again. Same alert as an unconfirmed marker.
            self.unprotected = bool(outcome.posted or outcome.uncertain)
            if self.unprotected:
                logger.error("The %s digest is on Threads with no post ledger; a replay is not protected", post_date)
        elif not was_marked:
            self._ensure_marked(post_date, run_id)
        return outcome.published

    def _ensure_marked(self, post_date: date, run_id: str) -> None:
        """The claim before the post can fail on a ledger read (a throttled S3 GET): the post still goes
        up, and nothing would stop the next trigger for the date from posting it again. Try once more;
        if the date still is not recorded, say so for the caller's alert."""
        assert self.threads_ledger is not None
        try:
            if not self.threads_ledger.already_posted(post_date):
                self.threads_ledger.mark(post_date, run_id)
            self.unprotected = not self.threads_ledger.already_posted(post_date)
        except Exception:
            logger.error("Could not confirm the Threads post marker", exc_info=True)
            self.unprotected = True
        if self.unprotected:
            logger.error("The %s digest is on Threads but its post marker could not be confirmed", post_date)

    def _release_threads_marker(self, post_date: date, run_id: str = "") -> None:
        if not self.threads_ledger:
            return
        try:
            self.threads_ledger.unmark(post_date, run_id)
        except Exception:
            # ERROR: the date stays marked, so a replay of this failed day skips without posting.
            logger.error("Failed to roll back the Threads post marker; a replay will skip this date", exc_info=True)
