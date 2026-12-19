from datetime import date, timedelta

from application.history import (
    PUBLISHED_URLS_KEY,
    THREADS_POSTED_KEY,
    PublishedUrlLedger,
    RollingLog,
    ThreadsPostLedger,
    published_urls_from_snapshots,
)
from application.ports import StateReadError, StateStore


class _MemStore(StateStore):
    def __init__(self) -> None:
        self.blobs: dict[str, str] = {}

    def read(self, key: str) -> str | None:
        return self.blobs.get(key)

    def write_bytes(self, key: str, data: bytes) -> None:
        pass

    def write(self, key: str, content: str) -> None:
        self.blobs[key] = content


class TestPublishedUrlLedger:
    def test_record_then_recent_within_ttl(self):
        store = _MemStore()
        ledger = PublishedUrlLedger(store, ttl_days=6)
        # Recorded yesterday → excluded on a later day within the window.
        ledger.record(["https://a.com/x", "https://b.com/y"], date(2026, 6, 8))
        assert ledger.recent_urls(date(2026, 6, 9)) == {"https://a.com/x", "https://b.com/y"}

    def test_same_day_not_excluded(self):
        # A same-day re-run must reproduce today's digest, not suppress its own just-recorded
        # stories — within-run dedup handles same-day duplicates, not the cross-day ledger.
        store = _MemStore()
        ledger = PublishedUrlLedger(store, ttl_days=6)
        today = date(2026, 6, 9)
        ledger.record(["https://a.com/x"], today)
        assert ledger.recent_urls(today) == set()

    def test_a_replayed_older_day_excludes_what_later_days_ran(self):
        store = _MemStore()
        ledger = PublishedUrlLedger(store, ttl_days=6)
        ledger.record(["https://later.com/x"], date(2026, 6, 12))
        assert ledger.recent_urls(date(2026, 6, 9)) == {"https://later.com/x"}

    def test_a_far_future_stamp_does_not_hide_a_story_until_that_date(self):
        store = _MemStore()
        ledger = PublishedUrlLedger(store, ttl_days=6)
        ledger.record(["https://typo.com/x"], date(2026, 12, 25))
        assert ledger.recent_urls(date(2026, 11, 1)) == set()

    def test_entries_outside_ttl_are_pruned(self):
        store = _MemStore()
        store.write_json(PUBLISHED_URLS_KEY, {"https://old.com": "2026-06-01", "https://new.com": "2026-06-08"})
        ledger = PublishedUrlLedger(store, ttl_days=6)
        today = date(2026, 6, 9)
        # old.com is 8 days back (>= ttl 6) → excluded; new.com is 1 day back → kept.
        assert ledger.recent_urls(today) == {"https://new.com"}

    def test_record_prunes_stale_on_write(self):
        store = _MemStore()
        store.write_json(PUBLISHED_URLS_KEY, {"https://old.com": "2026-05-01"})
        ledger = PublishedUrlLedger(store, ttl_days=6)
        today = date(2026, 6, 9)
        ledger.record(["https://fresh.com"], today)
        kept = store.read_json(PUBLISHED_URLS_KEY)
        assert "https://old.com" not in kept
        assert kept["https://fresh.com"] == "2026-06-09"

    def test_a_backfill_keeps_the_later_publish_stamp(self):
        # A --date backfill of an older day overwrote a newer stamp, aging the URL out of the window early.
        store = _MemStore()
        store.write_json(PUBLISHED_URLS_KEY, {"https://a.com/x": "2026-06-08"})
        ledger = PublishedUrlLedger(store, ttl_days=6)
        ledger.record(["https://a.com/x", "https://b.com/y"], date(2026, 6, 3))
        kept = store.read_json(PUBLISHED_URLS_KEY)
        assert kept == {"https://a.com/x": "2026-06-08", "https://b.com/y": "2026-06-03"}
        assert "https://a.com/x" in ledger.recent_urls(date(2026, 6, 13))

    def test_corrupt_ledger_degrades_to_empty(self):
        store = _MemStore()
        store.write(PUBLISHED_URLS_KEY, "{ not json")
        ledger = PublishedUrlLedger(store, ttl_days=6)
        assert ledger.recent_urls(date(2026, 6, 9)) == set()


class TestPublishedUrlsFromSnapshots:
    def test_extracts_item_urls_from_digest_snapshots(self):
        from tests.fakes import snapshot

        snaps = [
            snapshot(items=[{"url": "https://a.com/1"}, {"url": "https://b.com/2"}]),
            snapshot(items=[{"url": "https://c.com/3"}]),
        ]
        assert published_urls_from_snapshots(snaps) == {"https://a.com/1", "https://b.com/2", "https://c.com/3"}

    def test_a_story_less_or_empty_snapshot_contributes_nothing(self):
        from domain.digest_snapshot import DigestSnapshot
        from tests.fakes import snapshot

        assert published_urls_from_snapshots([DigestSnapshot(), snapshot(items=[])]) == set()
        assert published_urls_from_snapshots([]) == set()


class TestThreadsPostLedger:
    def test_a_corrupt_ledger_is_copied_aside_before_it_starts_fresh(self):
        # A corrupt ledger read as empty: the next mark kept only today and a replay of an older date posted again.
        from application.history import THREADS_POSTED_KEY

        store = _MemStore()
        store.blobs[THREADS_POSTED_KEY] = '{"2026-06-01": "r1", trunc'
        ledger = ThreadsPostLedger(store)
        ledger.mark(date(2026, 6, 10))
        aside = [k for k in store.blobs if ".corrupt." in k]
        assert len(aside) == 1 and store.blobs[aside[0]].endswith("trunc")
        assert ledger.already_posted(date(2026, 6, 10))

    def test_mark_then_already_posted(self):
        ledger = ThreadsPostLedger(_MemStore())
        today = date(2026, 6, 10)
        assert ledger.already_posted(today) is False
        ledger.mark(today)
        assert ledger.already_posted(today) is True

    def test_other_day_not_posted(self):
        ledger = ThreadsPostLedger(_MemStore())
        ledger.mark(date(2026, 6, 10))
        assert ledger.already_posted(date(2026, 6, 11)) is False

    def test_mark_is_idempotent(self):
        store = _MemStore()
        ledger = ThreadsPostLedger(store)
        ledger.mark(date(2026, 6, 10))
        ledger.mark(date(2026, 6, 10))
        assert store.read_json(THREADS_POSTED_KEY) == {"2026-06-10": ""}

    def test_dates_are_capped(self):
        store = _MemStore()
        ledger = ThreadsPostLedger(store)
        for d in range(1, 1 + ThreadsPostLedger.MAX_DATES + 5):
            ledger.mark(date(2026, 1, 1) + timedelta(days=d))
        assert len(store.read_json(THREADS_POSTED_KEY)) == ThreadsPostLedger.MAX_DATES

    def test_corrupt_blob_degrades_to_not_posted(self):
        store = _MemStore()
        store.write(THREADS_POSTED_KEY, "{ not json")
        ledger = ThreadsPostLedger(store)
        assert ledger.already_posted(date(2026, 6, 10)) is False

    def test_unmark_rolls_back_a_claimed_date(self):
        # Optimistic claim then failure → unmark restores retryability.
        ledger = ThreadsPostLedger(_MemStore())
        ledger.mark(date(2026, 6, 10))
        ledger.unmark(date(2026, 6, 10))
        assert ledger.already_posted(date(2026, 6, 10)) is False

    def test_unmark_is_noop_for_unknown_date(self):
        store = _MemStore()
        ledger = ThreadsPostLedger(store)
        ledger.mark(date(2026, 6, 10))
        ledger.unmark(date(2026, 6, 11))  # never claimed
        assert ledger.already_posted(date(2026, 6, 10)) is True

    def test_unmark_only_releases_own_run_id(self):
        # A concurrent run B failing must NOT release the marker run A wrote for a post that
        # succeeded — otherwise the next scheduled run re-posts a duplicate digest.
        ledger = ThreadsPostLedger(_MemStore())
        ledger.mark(date(2026, 6, 10), run_id="run-A")
        ledger.unmark(date(2026, 6, 10), run_id="run-B")  # B's rollback
        assert ledger.already_posted(date(2026, 6, 10)) is True  # A's marker survives

    def test_unmark_releases_matching_run_id(self):
        ledger = ThreadsPostLedger(_MemStore())
        ledger.mark(date(2026, 6, 10), run_id="run-A")
        ledger.unmark(date(2026, 6, 10), run_id="run-A")
        assert ledger.already_posted(date(2026, 6, 10)) is False


class TestRollingLog:
    def test_append_caps_to_max_entries(self):
        store = _MemStore()
        log = RollingLog(store, "leads.json", max_entries=3)
        for i in range(5):
            log.append({"lead": f"L{i}"})
        leads = [e["lead"] for e in log.entries()]
        assert leads == ["L2", "L3", "L4"]

    def test_zero_window_keeps_nothing(self):
        # log[-0:] is the WHOLE list, so a disabled window (max_entries=0) used to keep every
        # record forever — the one setting meant to keep nothing grew without bound.
        store = _MemStore()
        log = RollingLog(store, "leads.json", max_entries=0)
        for i in range(3):
            log.append({"lead": f"L{i}"})
        assert log.entries() == []

    def test_entries_empty_when_unset(self):
        assert RollingLog(_MemStore(), "k.json", max_entries=3).entries() == []

    def test_dedup_key_replaces_same_day_entry(self):
        # A --force-republish re-run must replace the same date's lead, not append a duplicate
        # that crowds out the anti-repetition window.
        store = _MemStore()
        log = RollingLog(store, "leads.json", max_entries=5)
        log.append({"date": "2026-06-10", "lead": "first"}, dedup_key="date")
        log.append({"date": "2026-06-10", "lead": "second"}, dedup_key="date")
        entries = log.entries()
        assert len(entries) == 1
        assert entries[0]["lead"] == "second"


class _UnreadableStore(StateStore):
    """A store whose reads FAIL (throttled/denied S3), as opposed to being empty."""

    def __init__(self) -> None:
        self.writes: dict[str, str] = {}

    def read(self, key: str) -> str | None:
        raise StateReadError(f"cannot read {key}")

    def write_bytes(self, key: str, data: bytes) -> None:
        pass

    def write(self, key: str, content: str) -> None:
        self.writes[key] = content


class TestUnreadableStateIsNotEmptyState:
    """Regression: an unreadable state blob read exactly like "no history yet", so the next
    read-modify-write persisted that emptiness — blanking the publish ledger, the recent-leads
    window, the visual-format window and the Threads idempotency marker. Now: log, treat history as
    unknown, and SKIP the write. Nothing may raise into a publish path."""

    def test_threads_ledger_reads_as_unposted_and_writes_nothing(self):
        store = _UnreadableStore()
        ledger = ThreadsPostLedger(store)
        today = date(2026, 6, 10)
        # Unknown history must not block the publish: a duplicate post is recoverable, a lost
        # digest is not.
        assert ledger.already_posted(today) is False
        ledger.mark(today, "run-1")
        ledger.unmark(today, "run-1")
        assert store.writes == {}

    def test_published_url_ledger_excludes_nothing_and_writes_nothing(self):
        store = _UnreadableStore()
        ledger = PublishedUrlLedger(store, ttl_days=6)
        assert ledger.recent_urls(date(2026, 6, 10)) == set()
        ledger.record(["https://a.com/x"], date(2026, 6, 10))
        assert store.writes == {}  # never replace weeks of history with today's single URL

    def test_rolling_log_returns_empty_and_skips_the_append(self):
        store = _UnreadableStore()
        log = RollingLog(store, "recent_leads.json", max_entries=7)
        assert log.entries() == []  # called from the publish path — must not raise
        log.append({"date": "2026-06-10", "lead": "a"}, dedup_key="date")
        assert store.writes == {}


class TestLedgerBoundaries:
    def test_the_threads_ledger_keeps_the_newest_dates_when_it_caps(self):
        # Keeping the OLDEST 30 would trim every new mark away on write, so a retried run re-posts.
        ledger = ThreadsPostLedger(_MemStore())
        start = date(2026, 1, 1)
        for d in range(ThreadsPostLedger.MAX_DATES + 1):
            ledger.mark(start + timedelta(days=d))
        assert ledger.already_posted(start + timedelta(days=ThreadsPostLedger.MAX_DATES))
        assert not ledger.already_posted(start)

    def test_a_second_mark_does_not_take_over_the_first_runs_marker(self):
        ledger = ThreadsPostLedger(_MemStore())
        day = date(2026, 6, 10)
        ledger.mark(day, "run-a")
        ledger.mark(day, "run-b")
        ledger.unmark(day, "run-b")  # B's rollback must not erase A's successful post
        assert ledger.already_posted(day)

    def test_a_url_is_excluded_until_the_ttl_day_and_not_on_it(self):
        store = _MemStore()
        ledger = PublishedUrlLedger(store, ttl_days=6)
        ledger.record(["https://e.com/a"], date(2026, 6, 1))
        assert "https://e.com/a" in ledger.recent_urls(date(2026, 6, 6))  # age 5
        assert "https://e.com/a" not in ledger.recent_urls(date(2026, 6, 7))  # age 6 == ttl


def test_a_backfilled_date_keeps_its_marker_behind_thirty_newer_ones():
    from datetime import date, timedelta

    from application.history import ThreadsPostLedger
    from tests.fakes import MemoryStateStore

    ledger = ThreadsPostLedger(MemoryStateStore())
    for offset in range(ThreadsPostLedger.MAX_DATES):
        ledger.mark(date(2026, 10, 31) - timedelta(days=offset))
    ledger.mark(date(2026, 8, 1))
    assert ledger.already_posted(date(2026, 8, 1))


def test_a_backfilled_marker_survives_the_next_days_marks():
    from datetime import date, timedelta

    from application.history import ThreadsPostLedger
    from tests.fakes import MemoryStateStore

    ledger = ThreadsPostLedger(MemoryStateStore())
    for offset in range(ThreadsPostLedger.MAX_DATES):
        ledger.mark(date(2026, 10, 30) - timedelta(days=offset))
    ledger.mark(date(2026, 8, 1))
    for offset in range(1, 6):
        ledger.mark(date(2026, 10, 30) + timedelta(days=offset))
    assert ledger.already_posted(date(2026, 8, 1))
