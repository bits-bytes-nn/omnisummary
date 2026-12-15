"""Orchestration tests for application.digest_pipeline — the single path both the CLI and the digest
Lambda take from collected items to a stored digest. Only the LLM collaborators (ranker, digest
generator, trend tracker) are stubbed; the aggregation, cross-day dedup, ledger, leads log and
state-store wiring under test run for real against a temp-dir state store."""

from __future__ import annotations

import tempfile
from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adapters.state_store import LocalStateStore
from application import digest_pipeline as runner
from application.history import PUBLISHED_URLS_KEY
from application.ports import MemoryReadError
from domain.digest_snapshot import DigestSnapshot
from domain.models import CollectedItem, DigestContent, DigestItem, DigestResult, RankedItem
from shared.config import Config
from shared.constants import SourceType
from tests.fakes import no_note_text, nothing_paid, snapshot

DIGEST_DATE = date(2026, 6, 3)


def _dated(snapshots: list[DigestSnapshot]) -> list[tuple[date, DigestSnapshot]]:
    return [(DIGEST_DATE - timedelta(days=age), snap) for age, snap in enumerate(snapshots, start=1)]


def _item(url: str, title: str = "t") -> CollectedItem:
    return CollectedItem(source_type=SourceType.WEB, title=title, url=url, text="body")


def _ranked(items: list[CollectedItem]) -> list[RankedItem]:
    return [RankedItem(item=it, score=0.9) for it in items]


def _digest(items: list[CollectedItem], lead: str = "리드 문장이다.") -> DigestResult:
    content = DigestContent(
        lead=lead,
        items=[DigestItem(title=it.title, url=it.url, body="본문") for it in items],
    )
    return DigestResult(digest_text="digest body", ranked_items=_ranked(items), content=content)


class _Pipeline:
    """Stubbed LLM collaborators + a real temp-dir state store, patched into application.digest_pipeline for one run."""

    def __init__(self, tmpdir: str, *, digest: DigestResult | None = None, ranked: list[RankedItem] | None = None):
        self.store = LocalStateStore(tmpdir)
        self.ranked = ranked
        self.digest = digest
        self.ranker = MagicMock()
        self.ranker.story_of, self.ranker.paid_urls, self.ranker.grouped = {}, set(), False
        self.generator = MagicMock()
        self.tracker = MagicMock()
        self.tracker.get_trends_context.return_value = "trends"
        self.tracker.update_trends = AsyncMock()
        self.memory = MagicMock()
        self.memory.get_recent_digests_dated.return_value = []

    def __enter__(self):
        ranked = self.ranked
        digest = self.digest

        async def rank(items, select_count=None, recent_titles=()):
            return ranked if ranked is not None else _ranked(items)

        async def generate(ranked_items, **kwargs):
            self.generate_kwargs = kwargs
            return digest if digest is not None else _digest([r.item for r in ranked_items])

        self.ranker.rank = AsyncMock(side_effect=rank)
        self.generator.generate = AsyncMock(side_effect=generate)
        self._patches = [
            patch.object(runner, "ContentRanker", return_value=self.ranker),
            patch.object(runner, "DigestGenerator", return_value=self.generator),
            patch.object(runner, "TrendTracker", return_value=self.tracker),
        ]
        for patcher in self._patches:
            patcher.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


def _config(**pipeline_overrides) -> Config:
    config = Config()
    config.pipeline.enable_threads_post = False
    for key, value in pipeline_overrides.items():
        setattr(config.pipeline, key, value)
    return config


async def _run(pipeline: _Pipeline, config: Config, items: list[CollectedItem], **kwargs):
    return await runner.run_pipeline(
        config,
        MagicMock(),
        items,
        DIGEST_DATE,
        state_store=pipeline.store,
        memory_store=kwargs.pop("memory_store", lambda: pipeline.memory),
        **{"paid_check": nothing_paid, "note_text": no_note_text, "sibling_memory": lambda: [], **kwargs},
    )


class TestRunPipelineShortCircuits:
    @pytest.mark.asyncio
    async def test_no_items_after_aggregation_returns_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                result = await _run(p, _config(), [])
        assert result is None
        p.ranker.rank.assert_not_called()  # never pays for a ranking call on an empty day

    @pytest.mark.asyncio
    async def test_nothing_above_threshold_returns_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir, ranked=[]) as p:
                result = await _run(p, _config(), [_item("https://a.example/1")])
        assert result is None
        p.generator.generate.assert_not_called()  # no digest generated from nothing


class TestRunPipelineHappyPath:
    @pytest.mark.asyncio
    async def test_records_ledger_leads_and_updates_trends(self):
        items = [_item("https://a.example/1", "A"), _item("https://b.example/2", "B")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                collected, ranked, digest = await _run(p, _config(), items)
                ledger = p.store.read_json(PUBLISHED_URLS_KEY)
        assert len(collected) == 2 and len(ranked) == 2 and digest is not None
        # Every published URL is stamped with today's date so tomorrow's run skips the story.
        assert set(ledger) == {"https://a.example/1", "https://b.example/2"}
        assert set(ledger.values()) == {DIGEST_DATE.isoformat()}
        p.tracker.update_trends.assert_awaited_once()
        assert p.tracker.update_trends.await_args.args[1] == DIGEST_DATE.isoformat()
        # The classifier reads the stories, never the editor's lead (its theses became trends).
        classified = p.tracker.update_trends.await_args.args[0]
        assert "본문" in classified and "리드 문장이다." not in classified

    @pytest.mark.asyncio
    async def test_a_failed_trend_update_does_not_cost_the_days_digest(self):
        # Trends only feed tomorrow's lead; a throttled Sonnet call there used to raise after the
        # digest was paid for, and nothing was persisted or posted that day.
        items = [_item("https://a.example/1", "A")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.tracker.update_trends.side_effect = RuntimeError("throttled")
                _, _, digest = await _run(p, _config(), items)
                ledger = p.store.read_json(PUBLISHED_URLS_KEY)
        assert digest is not None
        assert set(ledger) == {"https://a.example/1"}

    @pytest.mark.asyncio
    async def test_recent_leads_are_fed_back_to_the_generator(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.memory.get_recent_digests_dated.return_value = _dated([snapshot(lead="어제의 리드다.")])
                await _run(p, _config(), [_item("https://a.example/1")])
        assert p.generate_kwargs["recent_leads"] == ["어제의 리드다."]
        assert p.generate_kwargs["trends_context"] == "trends"
        assert p.generate_kwargs["today"] == DIGEST_DATE

    @pytest.mark.asyncio
    async def test_the_other_editions_last_day_joins_the_recent_context(self):
        # Both editions post to one Threads account: this morning's investing digest and yesterday's are
        # what tonight's AI digest must not repeat.
        sibling = MagicMock()
        sibling.get_digest.return_value = snapshot(
            lead="오늘 아침 리드다.", items=[{"title": "S-1 공개", "implication": "함의다."}]
        )
        sibling.get_recent_digests.return_value = [snapshot(lead="어제 아침 리드다.")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.memory.get_recent_digests_dated.return_value = _dated([snapshot(lead="어제의 리드다.")])
                await _run(p, _config(), [_item("https://a.example/1")], sibling_memory=lambda: [sibling])
        sibling.get_digest.assert_called_once_with(DIGEST_DATE.isoformat())
        sibling.get_recent_digests.assert_called_once_with(DIGEST_DATE, 1)
        assert p.generate_kwargs["recent_leads"] == [
            "어제의 리드다.",
            "오늘 아침 리드다.",
            "어제 아침 리드다.",
            "함의다.",
        ]
        assert "S-1 공개" in p.ranker.rank.await_args.kwargs["recent_titles"]
        assert "S-1 공개" in p.generate_kwargs["recent_titles"]

    @pytest.mark.asyncio
    async def test_an_unreadable_sibling_costs_only_its_context(self):
        def broken():
            raise RuntimeError("no memory")

        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                _, _, digest = await _run(p, _config(), [_item("https://a.example/1")], sibling_memory=broken)
        assert digest is not None

    @pytest.mark.asyncio
    async def test_every_scored_item_is_kept_for_replays(self):
        items = [_item("https://a.example/1", "A"), _item("https://b.example/2", "B")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir, ranked=_ranked(items[:1])) as p:
                p.ranker.scored = [RankedItem(item=it, score=0.4, reasoning="thin") for it in items]
                p.ranker.story_of, p.ranker.grouped = {items[1].item_id: 3}, True
                p.ranker.paid_urls = {"https://b.example/2"}
                await _run(p, _config(), items)
                kept = p.store.read_json(f"{runner.SCORED_ITEMS_PREFIX}{DIGEST_DATE.isoformat()}.json")
        assert [(k["url"], k["score"], k["reasoning"]) for k in kept] == [
            ("https://a.example/1", 0.4, "thin"),
            ("https://b.example/2", 0.4, "thin"),
        ]
        # What a replay of the slots and caps needs besides the score.
        assert all(k["source"] and k["origin"] for k in kept)
        assert [(k["story"], k["grouped"], k["paid"]) for k in kept] == [(None, True, False), (3, True, True)]
        assert [k["in_pool"] for k in kept] == [True, False]

    @pytest.mark.asyncio
    async def test_every_aggregated_item_is_kept_with_its_text_for_ranking_replays(self):
        import gzip
        import json
        from pathlib import Path

        from shared.naming import SCORED_TEXTS_PREFIX

        items = [_item("https://a.example/1", "A"), _item("https://b.example/2", "B")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir, ranked=_ranked(items[:1])) as p:
                await _run(p, _config(), items)
                path = Path(tmpdir) / f"{SCORED_TEXTS_PREFIX}{DIGEST_DATE.isoformat()}.json.gz"
                kept = json.loads(gzip.decompress(path.read_bytes()))
        assert [(k["url"], k["text"]) for k in kept] == [(it.url, it.text) for it in items]

    @pytest.mark.asyncio
    async def test_the_pool_is_kept_as_the_editor_read_it(self):
        items = [_item("https://a.example/1", "A")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                await _run(p, _config(), items)
                kept = p.store.read_json(f"{runner.POOLS_PREFIX}{DIGEST_DATE.isoformat()}.json")
        assert [RankedItem.model_validate(r).item.url for r in kept] == ["https://a.example/1"]

    @pytest.mark.asyncio
    async def test_the_ranker_gets_the_paid_page_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                await _run(p, _config(), [_item("https://a.example/1")], paid_check=nothing_paid)
                assert runner.ContentRanker.call_args.args[2] is nothing_paid

    @pytest.mark.asyncio
    async def test_select_count_over_selects_by_the_candidate_buffer(self):
        config = _config(top_n=5, digest_candidate_buffer=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                await _run(p, config, [_item("https://a.example/1")])
        assert p.ranker.rank.await_args.kwargs == {"select_count": 8, "recent_titles": []}


class TestRunPipelineDedup:
    @pytest.mark.asyncio
    async def test_ledger_urls_are_excluded_from_aggregation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.store.write_json(PUBLISHED_URLS_KEY, {"https://old.example/1": "2026-06-01"})
                collected, _ranked, _digest_result = await _run(
                    p, _config(), [_item("https://old.example/1"), _item("https://new.example/2")]
                )
        assert [it.url for it in collected] == ["https://new.example/2"]

    @pytest.mark.asyncio
    async def test_memory_snapshot_urls_are_excluded_and_normalized(self):
        # Cross-day dedup must also self-heal from AgentCore Memory snapshots, matching http/https
        # and trailing-slash variants of a story published earlier in the window.
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.memory.get_recent_digests_dated.return_value = _dated(
                    [snapshot(items=[{"url": "http://old.example/1/"}])]
                )
                collected, _r, _d = await _run(
                    p, _config(), [_item("https://old.example/1"), _item("https://new.example/2")]
                )
        assert [it.url for it in collected] == ["https://new.example/2"]
        # One read covers both windows: the dedup seed's (ages 1..ttl-1) and the titles' (14 days).
        assert [c.args for c in p.memory.get_recent_digests_dated.call_args_list] == [(DIGEST_DATE, 14)]

    @pytest.mark.asyncio
    async def test_a_story_past_the_ledger_window_is_allowed_back_but_its_title_is_still_shown(self):
        old = snapshot(items=[{"url": "https://old.example/1", "title": "지난주 이야기"}])
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.memory.get_recent_digests_dated.return_value = [(DIGEST_DATE - timedelta(days=6), old)]
                collected, _r, _d = await _run(p, _config(), [_item("https://old.example/1")])
        assert [it.url for it in collected] == ["https://old.example/1"]
        assert p.ranker.rank.await_args.kwargs["recent_titles"] == ["지난주 이야기"]

    @pytest.mark.asyncio
    async def test_memory_failure_is_non_fatal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                p.memory.get_recent_digests_dated.side_effect = RuntimeError("agentcore down")
                collected, ranked, digest = await _run(p, _config(), [_item("https://a.example/1")])
        assert collected and ranked and digest  # the digest still ships

    @pytest.mark.asyncio
    async def test_an_unopenable_memory_store_is_non_fatal(self):
        def unopenable():
            raise MemoryReadError("no memory on this profile")

        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                collected, ranked, digest = await _run(
                    p, _config(), [_item("https://a.example/1")], memory_store=unopenable
                )
        assert collected and ranked and digest


class TestRunPipelineDryRun:
    @pytest.mark.asyncio
    async def test_dry_run_writes_no_state(self):
        items = [_item("https://a.example/1")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                collected, ranked, digest = await _run(p, _config(), items, dry_run=True)
                assert p.store.read_json(PUBLISHED_URLS_KEY) is None
        assert collected and ranked and digest
        p.tracker.update_trends.assert_not_awaited()


class TestPublishInline:
    """The local run's visual and Threads post. In AWS the digest Lambda fires the visual Lambda
    instead, so this is main.py's path only, and its exit code is the only alert."""

    @staticmethod
    def _maker(outcome=None, error=None):
        maker = MagicMock()
        maker.run = AsyncMock(return_value=True, side_effect=error)
        maker.threads_outcome = outcome
        return maker

    @pytest.mark.asyncio
    async def test_the_visual_runs_for_the_date_and_carries_force_republish(self):
        items = [_item("https://a.example/1")]
        maker = self._maker()
        await runner.publish_inline(maker, _ranked(items), _digest(items), DIGEST_DATE, force_republish=True)
        maker.run.assert_awaited_once()
        assert maker.run.await_args.kwargs["force_republish"] is True
        assert maker.run.await_args.kwargs["today"] == DIGEST_DATE

    @pytest.mark.asyncio
    async def test_a_failed_publish_is_reported(self):
        # Locally there is no alert: a swallowed failure ended main.py with exit 0 and "completed".
        items = [_item("https://a.example/1")]
        with pytest.raises(runner.PublishIncomplete, match="openai down"):
            await runner.publish_inline(
                self._maker(error=RuntimeError("openai down")), _ranked(items), _digest(items), DIGEST_DATE
            )

    @pytest.mark.asyncio
    async def test_an_incomplete_post_is_reported(self):
        from domain.models import ThreadsDelivery

        items = [_item("https://a.example/1")]
        maker = self._maker(ThreadsDelivery(5, 6, root_id="r", detached=("s",)))
        with pytest.raises(runner.PublishIncomplete, match="5/6 posts.*standalone s"):
            await runner.publish_inline(maker, _ranked(items), _digest(items), DIGEST_DATE)


class TestRunPipelineHistory:
    @pytest.mark.asyncio
    async def test_history_write_failure_is_non_fatal(self):
        items = [_item("https://a.example/1")]
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                with patch.object(p.store, "write_json", side_effect=RuntimeError("disk full")):
                    collected, ranked, digest = await _run(p, _config(), items)
        assert collected and ranked and digest


class TestRecentStoryTitles:
    """The editor is told what recent digests ran, read off the snapshots the cross-day dedup seed
    already fetched — no extra call, and no change to the URL ledger."""

    def test_titles_come_from_every_snapshot_in_the_window_newest_first(self):
        # A weekly roundup re-surfaces a story under a new URL; one day of titles missed three
        # repeats on 2026-10-11.
        newest = snapshot(items=[{"title": "어제 1"}, {"title": "어제 2"}])
        older = snapshot(items=[{"title": "그제 1"}, {"title": "어제 1"}])
        assert runner._recent_story_titles([newest, older]) == ["어제 1", "어제 2", "그제 1"]

    def test_recent_angles_carry_the_last_two_days_implications(self):
        # The thesis shape repeated in the implications; shown them, the editor stopped ending leads on it.
        days = [snapshot(lead=f"리드 {n}.", items=[{"title": f"t{n}", "implication": f"함의 {n}."}]) for n in range(3)]
        assert runner.recent_angles(days, _config().pipeline) == ["리드 0.", "리드 1.", "리드 2.", "함의 0.", "함의 1."]

    def test_the_editor_sees_its_own_remarks_in_their_own_block(self):
        days = [snapshot(lead=f"리드 {n}.", items=[{"title": f"t{n}", "implication": f"함의 {n}."}]) for n in range(3)]
        history = runner.RecentHistory(dedup=days, titles=days)
        recent = runner.editor_context(history, [], _config().pipeline)
        assert recent.leads == ["리드 0.", "리드 1.", "리드 2."]
        assert recent.remarks == ["함의 0.", "함의 1.", "함의 2."]

    def test_a_story_less_or_missing_snapshot_degrades_to_nothing(self):
        assert runner._recent_story_titles([]) == []
        assert runner._recent_story_titles([DigestSnapshot()]) == []
        assert runner._recent_story_titles([snapshot(items=[])]) == []


class TestResolveDigestWindow:
    """The collection cutoff is load-bearing: every collector's lookback_hours counts back from it,
    so an off-by-a-day reference time silently changes what the digest can even see. Extracted as a
    pure helper (from the CLI and digest_handler._run, which each had their own copy)."""

    def test_defaults_to_today_in_the_configured_timezone(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        config = Config()
        config.aws.timezone = "Asia/Seoul"
        before = datetime.now(ZoneInfo("Asia/Seoul")).date()
        digest_date, reference_time = runner.resolve_digest_window(config)
        # Read around the call: a run straddling midnight KST saw two different "todays".
        assert digest_date in {before, datetime.now(ZoneInfo("Asia/Seoul")).date()}
        assert reference_time.tzinfo == ZoneInfo("Asia/Seoul")

    def test_explicit_date_gets_that_days_own_window(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        config = Config()
        config.aws.timezone = "Asia/Seoul"
        digest_date, reference_time = runner.resolve_digest_window(config, "2026-06-03")
        assert digest_date == date(2026, 6, 3)
        # Midnight at the END of the digest date, so a 19:00 run still sees the whole day and a
        # re-run of a past day sees that day rather than a window ending now.
        assert reference_time == datetime(2026, 6, 4, tzinfo=ZoneInfo("Asia/Seoul"))

    def test_the_boundary_follows_the_configured_timezone(self):
        from datetime import UTC, datetime
        from zoneinfo import ZoneInfo

        config = Config()
        config.aws.timezone = "America/New_York"
        _, reference_time = runner.resolve_digest_window(config, "2026-06-03")
        assert reference_time == datetime(2026, 6, 4, tzinfo=ZoneInfo("America/New_York"))
        # 04:00 UTC on the 4th, not 00:00 — the same date means a different instant per timezone.
        assert reference_time.astimezone(UTC) == datetime(2026, 6, 4, 4, 0, tzinfo=UTC)


class TestAlreadyPublished:
    def test_reads_the_threads_ledger_for_the_date(self):
        from adapters.state_store import LocalStateStore
        from application.history import ThreadsPostLedger

        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStateStore(tmp)
            ThreadsPostLedger(store).mark(date(2026, 10, 26), "run-1")
            config = Config()
            config.pipeline.enable_threads_post = True
            assert runner.already_published(config, date(2026, 10, 26), store) is True
            assert runner.already_published(config, date(2026, 10, 27), store) is False
            config.pipeline.enable_threads_post = False  # nothing can post: a re-run rebuilds the record
            assert runner.already_published(config, date(2026, 10, 26), store) is False


class TestRequirePrimary:
    @staticmethod
    def _ranked(item_id: str, source: SourceType, score: float, **metadata) -> RankedItem:
        item = CollectedItem(
            item_id=item_id, source_type=source, title=item_id, url=f"https://{item_id}.example/", text="summary"
        )
        item.metadata.update(metadata)
        return RankedItem(item=item, score=score)

    @pytest.mark.asyncio
    async def test_the_best_scored_primary_items_are_required_and_a_note_gets_its_full_text(self):
        pool = [
            self._ranked("press", SourceType.RSS, 0.9),
            self._ranked("note", SourceType.RESEARCH, 0.8, nid=1),
            self._ranked("post", SourceType.X, 0.7),
            self._ranked("weak-note", SourceType.RESEARCH, 0.6, nid=2),
        ]
        read: list[str] = []

        async def note_text(item):
            read.append(item.item_id)
            return "full note"

        await runner.require_primary(pool, 2, [SourceType.RESEARCH, SourceType.X], note_text)
        assert [r.item.item_id for r in pool if r.item.primary] == ["note", "post"]
        assert not any(r.item.pinned for r in pool)
        assert read == ["note"]
        assert pool[1].item.text == "summary\n\nfull note"
        assert pool[0].item.text == "summary"

    @pytest.mark.asyncio
    async def test_no_quota_changes_nothing(self):
        pool = [self._ranked("note", SourceType.RESEARCH, 0.8, nid=1)]
        await runner.require_primary(pool, 0, [SourceType.RESEARCH], AsyncMock(side_effect=AssertionError))
        assert not pool[0].item.primary


class TestEvidenceSwitch:
    """pipeline.evidence_remarks is the operator's off switch: off, the research port must not reach the editor."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enabled", [True, False])
    async def test_the_research_port_reaches_the_editor_only_when_switched_on(self, enabled):
        research = object()
        with tempfile.TemporaryDirectory() as tmpdir:
            with _Pipeline(tmpdir) as p:
                await _run(
                    p,
                    _config(evidence_remarks=enabled),
                    [_item(f"https://e.com/{i}", f"t{i}") for i in range(3)],
                    research=research,
                )
        assert p.generate_kwargs["research"] is (research if enabled else None)


class TestAvailabilityFacts:
    """An edition with pipeline.availability gets the facts on its candidates before the editor writes; the
    daily editions (no block) never call it."""

    @pytest.mark.asyncio
    async def test_the_facts_reach_the_editor_only_when_the_edition_asks(self):
        from shared.config import AvailabilityConfig

        calls: list = []

        async def add(config, models, facts, ranked_items, today):
            calls.append(today)
            ranked_items[0].item.text += "\n\nAVAILABILITY FACTS"

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(runner, "add_availability_facts", side_effect=add):
                with _Pipeline(tmpdir) as p:
                    await _run(p, _config(), [_item("https://a.com/1")], availability=MagicMock())
                assert calls == []
                with _Pipeline(tmpdir) as p:
                    config = _config(
                        availability=AvailabilityConfig(region="ap-northeast-2", region_name="Seoul", language="Korean")
                    )
                    await _run(p, config, [_item("https://a.com/2")], availability=MagicMock())
                    handed = p.generator.generate.await_args.args[0]
        assert calls == [DIGEST_DATE]
        assert handed[0].item.text.endswith("AVAILABILITY FACTS")
