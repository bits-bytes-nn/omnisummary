import json
from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest

from application.ports import StateReadError
from application.trend_tracker import TRENDS_KEY, TrendTracker
from domain.models import Trend, TrendEvidence, TrendMemory
from shared.config import PipelineConfig

# A fixed clock: date.today() is UTC, so tests built on it straddled the KST date at 09:00 KST.
_TODAY = date(2026, 6, 11)


class _FakeStore:
    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self.data: dict[str, str] = dict(initial or {})

    def read(self, key: str) -> str | None:
        return self.data.get(key)

    def write(self, key: str, content: str) -> None:
        self.data[key] = content


def _patched_tracker(store, observations, monkeypatch, **overrides) -> TrendTracker:
    config = PipelineConfig(**overrides)
    factory = MagicMock()
    factory.get_model.return_value = MagicMock()
    tracker = TrendTracker(config, factory, store)
    payload = observations if isinstance(observations, str) else json.dumps({"observations": observations})

    class _Chain:
        def __or__(self, _other):
            return self

        async def ainvoke(self, _inputs):
            return payload

    monkeypatch.setattr("application.trend_tracker.TrendClassifyPrompt.get_prompt", lambda: _Chain())
    return tracker


class TestMakeSlug:
    def test_basic_slug(self):
        assert TrendTracker._make_slug("Open Weight Models!", set()) == "open-weight-models"

    def test_dedup_against_existing(self):
        assert TrendTracker._make_slug("Agents", {"agents"}) == "agents-2"
        assert TrendTracker._make_slug("Agents", {"agents", "agents-2"}) == "agents-3"

    def test_empty_title_fallback(self):
        assert TrendTracker._make_slug("!!!", set()) == "trend"


class TestUpdateTrends:
    @pytest.mark.asyncio
    async def test_creates_new_trend_with_code_stamped_date(self, monkeypatch):
        store = _FakeStore()
        obs = [{"trend_id": "", "new_title": "Open Weight Models", "summary": "Meta released a new model."}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("digest body", "2026-06-05")

        memory = TrendMemory.model_validate_json(store.data[TRENDS_KEY])
        assert len(memory.trends) == 1
        t = memory.trends[0]
        assert t.id == "open-weight-models"
        assert t.first_seen == t.last_seen == "2026-06-05"
        assert t.evidence[0].date == "2026-06-05"
        assert t.evidence[0].summary == "Meta released a new model."

    @pytest.mark.asyncio
    async def test_extends_existing_trend(self, monkeypatch):
        existing = TrendMemory(
            trends=[
                Trend(
                    id="agents",
                    title="Agents",
                    first_seen="2026-06-01",
                    last_seen="2026-06-01",
                    evidence=[TrendEvidence(date="2026-06-01", summary="old")],
                )
            ]
        )
        store = _FakeStore({TRENDS_KEY: existing.model_dump_json()})
        obs = [{"trend_id": "agents", "new_title": "", "summary": "new framework launched"}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("d", "2026-06-03")

        memory = TrendMemory.model_validate_json(store.data[TRENDS_KEY])
        t = memory.by_id("agents")
        assert t is not None
        assert len(t.evidence) == 2
        assert t.last_seen == "2026-06-03"
        assert t.first_seen == "2026-06-01"

    @pytest.mark.asyncio
    async def test_idempotent_double_run(self, monkeypatch):
        store = _FakeStore()
        obs = [{"trend_id": "", "new_title": "Topic", "summary": "same evidence"}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("d", "2026-06-05")

        again = [{"trend_id": "topic", "new_title": "", "summary": "same evidence"}]
        tracker2 = _patched_tracker(store, again, monkeypatch)
        await tracker2.update_trends("d", "2026-06-05")

        memory = TrendMemory.model_validate_json(store.data[TRENDS_KEY])
        assert len(memory.trends) == 1
        assert len(memory.trends[0].evidence) == 1

    @pytest.mark.asyncio
    async def test_rerun_same_date_reworded_does_not_double_append(self, monkeypatch):
        # The real failure mode: a re-run of the same date yields a REWORDED summary.
        # Same-date evidence is dropped before re-ingest, so the count stays at 1.
        existing = TrendMemory(
            trends=[
                Trend(
                    id="agents",
                    title="Agents",
                    first_seen="2026-06-05",
                    last_seen="2026-06-05",
                    evidence=[TrendEvidence(date="2026-06-05", summary="first wording")],
                )
            ]
        )
        store = _FakeStore({TRENDS_KEY: existing.model_dump_json()})
        obs = [{"trend_id": "agents", "new_title": "", "summary": "completely different wording"}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("d", "2026-06-05")

        memory = TrendMemory.model_validate_json(store.data[TRENDS_KEY])
        t = memory.by_id("agents")
        assert t is not None
        same_date = [ev for ev in t.evidence if ev.date == "2026-06-05"]
        assert len(same_date) == 1
        assert same_date[0].summary == "completely different wording"

    @pytest.mark.asyncio
    async def test_json_without_an_observations_list_raises_too(self, monkeypatch):
        store = _FakeStore()
        tracker = _patched_tracker(store, '{"trends": []}', monkeypatch)
        with pytest.raises(ValueError):
            await tracker.update_trends("d", "2026-06-05")
        assert TRENDS_KEY not in store.data

    @pytest.mark.asyncio
    async def test_malformed_llm_output_raises_and_writes_nothing(self, monkeypatch):
        # Persisting [] here deleted the day's trends on a same-day re-run.
        store = _FakeStore()
        tracker = _patched_tracker(store, "not json at all", monkeypatch)
        with pytest.raises(ValueError):
            await tracker.update_trends("d", "2026-06-05")
        assert TRENDS_KEY not in store.data


class TestLifecycle:
    def test_retention_drops_a_trend_unseen_too_long(self):
        config = PipelineConfig(trend_retention_days=30)
        tracker = TrendTracker(config, MagicMock(), _FakeStore())

        def trend(tid: str, seen: str) -> Trend:
            return Trend(
                id=tid, title=tid, first_seen=seen, last_seen=seen, evidence=[TrendEvidence(date=seen, summary="e")]
            )

        memory = TrendMemory(trends=[trend("a", "2026-06-04"), trend("c", "2026-05-25"), trend("z", "2026-05-01")])
        tracker._run_lifecycle(memory, "2026-06-05")
        assert [t.id for t in memory.trends] == ["a", "c"]

    @pytest.mark.asyncio
    async def test_a_same_day_rerun_rederives_last_seen_from_the_remaining_evidence(self, monkeypatch):
        # The re-run strips today's evidence before re-applying; a trend the second pass does not
        # re-emit kept last_seen at today with its retention clock restarted.
        existing = TrendMemory(
            trends=[
                Trend(
                    id="t",
                    title="T",
                    first_seen="2026-06-01",
                    last_seen="2026-06-20",
                    evidence=[
                        TrendEvidence(date="2026-06-01", summary="old"),
                        TrendEvidence(date="2026-06-20", summary="today, first pass"),
                    ],
                )
            ]
        )
        store = _FakeStore({TRENDS_KEY: existing.model_dump_json()})
        tracker = _patched_tracker(store, [], monkeypatch, trend_retention_days=30)
        await tracker.update_trends("d", "2026-06-20")
        t = TrendMemory.model_validate_json(store.data[TRENDS_KEY]).by_id("t")
        assert t is not None
        assert t.last_seen == "2026-06-01"

    @pytest.mark.asyncio
    async def test_max_evidence_cap_drops_oldest(self, monkeypatch):
        ev = [TrendEvidence(date=f"2026-06-0{i}", summary=f"e{i}") for i in range(1, 6)]
        existing = TrendMemory(
            trends=[Trend(id="t", title="T", first_seen="2026-06-01", last_seen="2026-06-05", evidence=ev)]
        )
        store = _FakeStore({TRENDS_KEY: existing.model_dump_json()})
        obs = [{"trend_id": "t", "new_title": "", "summary": "newest"}]
        tracker = _patched_tracker(store, obs, monkeypatch, trend_max_evidence=3)
        await tracker.update_trends("d", "2026-06-06")

        memory = TrendMemory.model_validate_json(store.data[TRENDS_KEY])
        t = memory.by_id("t")
        assert t is not None
        assert len(t.evidence) == 3
        assert t.evidence[-1].summary == "newest"
        assert t.evidence[0].summary == "e4"

    @pytest.mark.asyncio
    async def test_a_backfilled_older_day_never_displaces_newer_evidence(self, monkeypatch):
        # A --date backfill appends an OLDER day last; capping by position then dropped a newer entry.
        ev = [TrendEvidence(date=f"2026-06-0{i}", summary=f"e{i}") for i in range(3, 6)]
        existing = TrendMemory(
            trends=[Trend(id="t", title="T", first_seen="2026-06-03", last_seen="2026-06-05", evidence=ev)]
        )
        store = _FakeStore({TRENDS_KEY: existing.model_dump_json()})
        obs = [{"trend_id": "t", "new_title": "", "summary": "backfill"}]
        tracker = _patched_tracker(store, obs, monkeypatch, trend_max_evidence=3)
        await tracker.update_trends("d", "2026-06-01")

        t = TrendMemory.model_validate_json(store.data[TRENDS_KEY]).by_id("t")
        assert t is not None
        assert [e.date for e in t.evidence] == ["2026-06-03", "2026-06-04", "2026-06-05"]

    @pytest.mark.asyncio
    async def test_a_trend_past_retention_is_dropped(self, monkeypatch):
        stale = Trend(
            id="old",
            title="Old",
            first_seen="2026-01-01",
            last_seen="2026-01-05",
            evidence=[TrendEvidence(date="2026-01-05", summary="e")],
        )
        fresh = Trend(
            id="new",
            title="New",
            first_seen="2026-06-01",
            last_seen="2026-06-05",
            evidence=[TrendEvidence(date="2026-06-05", summary="e")],
        )
        store = _FakeStore({TRENDS_KEY: TrendMemory(trends=[stale, fresh]).model_dump_json()})
        tracker = _patched_tracker(store, [], monkeypatch, trend_retention_days=30)
        await tracker.update_trends("d", "2026-06-06")
        memory = TrendMemory.model_validate_json(store.data[TRENDS_KEY])
        assert {t.id for t in memory.trends} == {"new"}


class TestLoadRecovery:
    def test_schema_drift_recovers_valid_trends(self):
        # One malformed trend record must not wipe ALL history — the valid ones survive.
        blob = json.dumps(
            {
                "trends": [
                    {"id": "good", "title": "Good", "first_seen": "2026-06-01", "last_seen": "2026-06-02"},
                    {"id": "bad"},  # missing required 'title' → invalid
                ]
            }
        )
        # A missing required field on one item makes whole-object validation fail; recovery keeps
        # the valid trend.
        store = _FakeStore({TRENDS_KEY: blob})
        tracker = TrendTracker(PipelineConfig(), MagicMock(), store)
        memory = tracker._load_memory()
        ids = {t.id for t in memory.trends}
        assert "good" in ids

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "blob", ['{"trends": [{"id": "good"', '{"trends": [{"id": "x", "title": "X"}, {"id": "bad"}]}']
    )
    async def test_a_lossy_recovery_keeps_the_original_before_the_history_moves_on(self, blob, monkeypatch):
        # 2026-10-31 review: a truncated or drifted blob was recovered to a fraction, and the day's
        # write then replaced the rest for good. Refusing to write instead froze the trends forever.
        store = _FakeStore({TRENDS_KEY: blob})
        obs = [{"trend_id": "", "new_title": "Open Weight Models", "summary": "Meta released a model."}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("digest", "2026-06-10")
        kept = [k for k in store.data if k.startswith("trends.unrecovered-")]
        assert len(kept) == 1 and store.data[kept[0]] == blob
        assert store.data[TRENDS_KEY] != blob  # today's run still updates the history

    @pytest.mark.asyncio
    async def test_no_copy_no_rewrite(self, monkeypatch):
        blob = '{"trends": [{"id": "good"'
        store = _FakeStore({TRENDS_KEY: blob})
        real_write = store.write

        def write(key, content):
            if key.startswith("trends.unrecovered-"):
                raise RuntimeError("s3 down")
            real_write(key, content)

        store.write = write
        obs = [{"trend_id": "", "new_title": "Open Weight Models", "summary": "Meta released a model."}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("digest", "2026-06-10")
        assert store.data[TRENDS_KEY] == blob


class TestUnreadableTrendStateIsNotEmptyState:
    """A throttled/denied read used to look exactly like "no trends yet", and update_trends then
    OVERWROTE trends.json with just today's observations — losing every accumulated thread."""

    class _UnreadableStore:
        def __init__(self) -> None:
            self.writes: dict[str, str] = {}

        def read(self, key: str) -> str | None:
            raise StateReadError(f"cannot read {key}")

        def write(self, key: str, content: str) -> None:
            self.writes[key] = content

    def test_load_degrades_without_raising(self):
        tracker = TrendTracker(PipelineConfig(), MagicMock(), self._UnreadableStore())
        assert tracker._load_memory().trends == []
        assert tracker.get_trends_context(today=date(2026, 6, 10)) == ""

    @pytest.mark.asyncio
    async def test_update_does_not_persist_a_blank_memory(self, monkeypatch):
        store = self._UnreadableStore()
        obs = [{"trend_id": "", "new_title": "Open Weight Models", "summary": "Meta released a model."}]
        tracker = _patched_tracker(store, obs, monkeypatch)
        await tracker.update_trends("digest", "2026-06-10")
        assert store.writes == {}


class TestGetTrendsContext:
    def test_excludes_archived_and_sorts_by_momentum(self):
        config = PipelineConfig(trend_momentum_half_life_days=7.0)
        trends = [
            Trend(
                id="low",
                title="Low",
                first_seen="2026-05-01",
                last_seen="2026-05-20",
                evidence=[TrendEvidence(date="2026-05-20", summary="old")],
            ),
            Trend(
                id="high",
                title="High",
                first_seen="2026-06-01",
                last_seen=(_TODAY - timedelta(days=1)).isoformat(),
                evidence=[TrendEvidence(date=(_TODAY - timedelta(days=1)).isoformat(), summary="fresh")],
            ),
            Trend(id="gone", title="Gone", first_seen="2026-01-01", last_seen="2026-02-01"),
        ]
        store = _FakeStore({TRENDS_KEY: TrendMemory(trends=trends).model_dump_json()})
        tracker = TrendTracker(config, MagicMock(), store)
        ctx = tracker.get_trends_context(today=_TODAY)
        assert "Gone" not in ctx
        assert ctx.index("High") < ctx.index("Low")

    def test_empty_when_no_visible_trends(self):
        store = _FakeStore({TRENDS_KEY: TrendMemory().model_dump_json()})
        tracker = TrendTracker(PipelineConfig(), MagicMock(), store)
        assert tracker.get_trends_context(today=_TODAY) == ""

    def test_context_carries_no_counts(self):
        # The model recited code-injected counts ("70일째", "3 days running"); the context has none.
        trends = [
            Trend(
                id="t",
                title="T",
                first_seen="2026-06-01",
                last_seen="2026-06-10",
                evidence=[TrendEvidence(date="2026-06-09", summary="a"), TrendEvidence(date="2026-06-10", summary="s")],
            )
        ]
        store = _FakeStore({TRENDS_KEY: TrendMemory(trends=trends).model_dump_json()})
        tracker = TrendTracker(PipelineConfig(), MagicMock(), store)
        assert tracker.get_trends_context(today=date(2026, 6, 11)) == "- T: s"


class TestDigestFacingTrendCap:
    """`visible` also holds COOLING trends, so the digest-facing block could hand the editor 20+
    lines of mostly stale threads. Capped with the SAME knob that bounds active trends — and only
    here: capping the classifier's view would orphan a cooling trend and spawn a duplicate id."""

    @staticmethod
    def _memory(n: int) -> TrendMemory:
        today = date(2026, 6, 10)
        return TrendMemory(
            trends=[
                Trend(
                    id=f"t{i}",
                    title=f"Trend {i}",
                    first_seen="2026-06-01",
                    last_seen=today.isoformat(),
                    # More evidence → more momentum, so the cap keeps the strongest threads.
                    evidence=[TrendEvidence(date=today.isoformat(), summary=f"s{i}") for _ in range(n - i)],
                )
                for i in range(n)
            ]
        )

    def test_context_is_capped_to_the_highest_momentum_trends(self):
        config = PipelineConfig(trend_max_active_trends=3)
        store = _FakeStore({TRENDS_KEY: self._memory(8).model_dump_json()})
        tracker = TrendTracker(config, MagicMock(), store)
        ctx = tracker.get_trends_context(today=date(2026, 6, 11))
        lines = [ln for ln in ctx.splitlines() if ln.startswith("- ")]
        assert len(lines) == 3
        assert "Trend 0" in ctx and "Trend 7" not in ctx

    def test_the_classifier_view_is_not_capped(self):
        config = PipelineConfig(trend_max_active_trends=3)
        memory = self._memory(8)
        store = _FakeStore({TRENDS_KEY: memory.model_dump_json()})
        tracker = TrendTracker(config, MagicMock(), store)
        existing = tracker._render_existing(memory)
        assert len([ln for ln in existing.splitlines() if ln.startswith("- ")]) == 8


def test_a_same_day_rerun_does_not_see_todays_first_run_as_history():
    # Today the 19:00 run stored its stories as evidence; a 19:25 re-run then got them back as
    # "ongoing trends from recent days". Only evidence dated before the digest date is context.
    today = date(2026, 10, 11)
    memory = TrendMemory(
        trends=[
            Trend(
                id="old",
                title="Old thread",
                first_seen="2026-10-01",
                last_seen="2026-10-10",
                evidence=[
                    TrendEvidence(date="2026-10-10", summary="yesterday's note"),
                    TrendEvidence(date="2026-10-11", summary="tonight's first run"),
                ],
            ),
            Trend(
                id="new",
                title="Born tonight",
                first_seen="2026-10-11",
                last_seen="2026-10-11",
                evidence=[TrendEvidence(date="2026-10-11", summary="first run only")],
            ),
        ]
    )
    store = _FakeStore({TRENDS_KEY: memory.model_dump_json()})
    ctx = TrendTracker(PipelineConfig(), MagicMock(), store).get_trends_context(today=today)
    assert "yesterday's note" in ctx
    assert "tonight's first run" not in ctx and "Born tonight" not in ctx


def test_trend_context_without_notes_shows_titles_only():
    # Given each trend's latest note, the AI/ML leads re-told yesterday's figures as the "wider arc".
    day = (_TODAY - timedelta(days=1)).isoformat()
    trend = Trend(
        id="t",
        title="Compute costs",
        first_seen=day,
        last_seen=day,
        evidence=[TrendEvidence(date=day, summary="compute rose to 58% of revenue")],
    )
    store = _FakeStore({TRENDS_KEY: TrendMemory(trends=[trend]).model_dump_json()})
    assert TrendTracker(PipelineConfig(), MagicMock(), store).get_trends_context(today=_TODAY) == (
        "- Compute costs: compute rose to 58% of revenue"
    )
    titles_only = TrendTracker(PipelineConfig(trend_context_notes=False), MagicMock(), store)
    assert titles_only.get_trends_context(today=_TODAY) == "- Compute costs"


@pytest.mark.parametrize("blob", ['{"trends": null}', "[]", '[{"title": "x"}]'])
def test_a_blob_without_a_trend_list_is_kept_aside_not_crashed_on(blob):
    from tests.fakes import MemoryStateStore

    store = MemoryStateStore()
    store.write(TRENDS_KEY, blob)
    tracker = TrendTracker(PipelineConfig(), MagicMock(), store)
    assert tracker.get_trends_context(today=_TODAY) == ""
    assert any(key.startswith("trends.unrecovered-") for key in store.blobs)
