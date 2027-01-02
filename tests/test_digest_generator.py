import json
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from application.digest_generator import DigestContentError, DigestGenerator, _provenance
from domain.aggregator import normalize_url
from domain.models import CollectedItem, DigestContent, DigestItem, DigestResult, RankedItem
from shared.config import PipelineConfig
from shared.constants import SourceType
from shared.models import ModelStage


def _item(source_type=SourceType.WEB, metadata=None, author=None):
    return CollectedItem(
        item_id="test",
        source_type=source_type,
        title="Test",
        url="http://test.com",
        metadata=metadata or {},
        author=author,
    )


def _generator(check_output: str):
    config = PipelineConfig()
    factory = MagicMock()
    factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=check_output))
    return DigestGenerator(config, factory)


def _ranked():
    return [
        RankedItem(
            item=CollectedItem(item_id="a", source_type=SourceType.RSS, title="T", url="u", text="body"), score=0.8
        )
    ]


def _sources():
    """What the grounding check is given: the source items that actually SHIPPED, as
    _fill_source_metadata returns them."""
    return [r.item for r in _ranked()]


def _content(lead="정확히 $7B 투자.", body="본문.", implication="시사점."):
    return DigestContent(
        lead=lead,
        items=[DigestItem(title="T", url="u", body=body, implication=implication)],
    )


class TestAgiCountdown:
    def test_computes_day_count(self):
        from datetime import date

        from domain.formatting import countdown_intro

        assert (
            countdown_intro("2029-01-01", "AGI 등장 {days}일 전이다. ", date(2026, 1, 1)) == "AGI 등장 1096일 전이다. "
        )

    def test_counts_up_after_d_day(self):
        from datetime import date

        from domain.formatting import countdown_intro

        before, after = "D-{days}", "D+{days}"
        assert countdown_intro("2029-01-01", before, date(2029, 1, 1), after) == "D+0"  # D-day
        assert countdown_intro("2029-01-01", before, date(2029, 1, 11), after) == "D+10"  # after
        assert countdown_intro("2029-01-01", before, date(2028, 12, 22), after) == "D-10"  # before

    def test_empty_past_date_or_disabled(self):
        from datetime import date

        from domain.formatting import countdown_intro

        # past D-day with NO after_template → empty (countup opt-in)
        assert countdown_intro("2029-01-01", "x{days}", date(2030, 1, 1)) == ""
        assert countdown_intro("", "x{days}", date(2026, 1, 1)) == ""  # disabled
        assert countdown_intro("not-a-date", "x{days}", date(2026, 1, 1)) == ""  # malformed

    def test_malformed_template_does_not_crash(self):
        from datetime import date

        from domain.formatting import countdown_intro

        # An operator typo in the config template must degrade to no intro, never raise mid-run
        # (it's applied AFTER the expensive collect/rank/LLM work).
        assert countdown_intro("2029-01-01", "AGI {day}일 전", date(2026, 1, 1)) == ""  # wrong placeholder
        assert countdown_intro("2029-01-01", "AGI {days", date(2026, 1, 1)) == ""  # stray brace
        # a malformed after_template on/after D-day also degrades cleanly
        assert countdown_intro("2029-01-01", "D-{days}", date(2029, 1, 2), "D+{nope}") == ""


class TestGroundingCheck:
    @pytest.mark.asyncio
    async def test_revises_unsupported_claim(self):
        out = json.dumps(
            {
                "violations": [{"claim": "$7B", "issue": "not in source", "fix": "dropped the figure"}],
                "corrected_digest": "LEAD: 대규모 투자.\nITEM 0 BODY: 본문.\nITEM 0 IMPLICATION: 시사점.",
            }
        )
        result, skipped = await _generator(out)._verify_grounding(_content(), _sources(), date(2026, 12, 14))
        assert result.lead.startswith("대규모 투자") and not skipped

    @pytest.mark.asyncio
    async def test_no_violation_keeps_original(self):
        content = _content(lead="근거 있는 문장.")
        out = json.dumps({"violations": [], "corrected_digest": "should be ignored"})
        result, skipped = await _generator(out)._verify_grounding(content, _sources(), date(2026, 12, 14))
        assert result.lead == "근거 있는 문장." and not skipped

    @pytest.mark.asyncio
    async def test_violations_without_a_correction_ship_marked_unchecked(self):
        out = json.dumps({"violations": [{"claim": "$7B", "issue": "not in source"}], "corrected_digest": ""})
        result, skipped = await _generator(out)._verify_grounding(_content(), _sources(), date(2026, 12, 14))
        assert result == _content() and skipped

    @pytest.mark.asyncio
    async def test_malformed_check_keeps_original(self):
        content = _content(lead="원본 다이제스트.")
        result, skipped = await _generator("not json")._verify_grounding(content, _sources(), date(2026, 12, 14))
        # The original ships, and says it shipped unchecked.
        assert result.lead == "원본 다이제스트." and skipped

    @pytest.mark.asyncio
    async def test_sources_carry_the_publisher_and_author(self):
        """A credit the post's own source line carries (a reporter, the account behind a post) is supported:
        without it in the sources, grounding stripped correct names."""
        seen: list[str] = []

        def capture(messages):
            seen.append(str(messages))
            return AIMessage(content=json.dumps({"violations": [], "corrected_digest": ""}))

        config = PipelineConfig()
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(capture)
        gen = DigestGenerator(config, factory)
        item = CollectedItem(
            item_id="a",
            source_type=SourceType.RSS,
            title="T",
            url="u",
            text="body",
            author="Nick Timiraos",
            metadata={"feed_title": "WSJ"},
            published_at=datetime(2026, 12, 31, 21, tzinfo=UTC),
        )
        x_item = CollectedItem(
            item_id="b", source_type=SourceType.X, title="X", url="x", text="t", author="NickTimiraos"
        )
        await gen._verify_grounding(_content(), [item, x_item], date(2027, 1, 1))
        # "올해" means one year in the source and another in the post when the year turns between them.
        assert "DIGEST DATE: 2027-01-01" in seen[0] and "Published: 2026-12-31 21:00 UTC" in seen[0]
        assert "Nick Timiraos" in seen[0]
        assert "Source: @NickTimiraos" in seen[0]
        assert "@NickTimiraos · NickTimiraos" not in seen[0]


def test_a_hacker_news_post_time_is_never_shown_as_a_publication_date():
    when = datetime(2027, 1, 2, tzinfo=UTC)
    posted, article = (
        CollectedItem(item_id="a", source_type=s, title="T (2024)", url="https://a.com/p", text="b", published_at=when)
        for s in (SourceType.HACKER_NEWS, SourceType.RSS)
    )
    gen = _generator("{}")
    assert "Published" not in gen._format_ranked_items([RankedItem(item=posted, score=0.9, reasoning="r")])
    assert "Published: 2027-01-02 00:00 UTC" in gen._format_ranked_items(
        [RankedItem(item=article, score=0.9, reasoning="r")]
    )
    assert "Published" not in _provenance(posted) and "Published" in _provenance(article)


class TestParseContent:
    def test_parses_items_with_raw_control_chars(self):
        # Reproduces the 2026-07-11 prod failure: Sonnet 5 emitted unescaped newlines/tabs
        # inside string values, which strict json.loads rejected → 0-item fallback → Threads
        # got only the lead. The lenient parse must recover all items.
        raw = (
            '{"lead": "리드 문장.", "items": ['
            '{"title": "T1", "url": "u1", "body": "본문 첫 줄.\n둘째 줄.", "implication": "시사점\t들여쓰기."},'
            '{"title": "T2", "url": "u2", "body": "다른 본문.", "implication": "또 다른 시사점."}'
            "]}"
        )
        content = _generator("")._parse_content(raw)
        assert len(content.items) == 2
        assert content.items[0].body == "본문 첫 줄.\n둘째 줄."
        assert content.items[0].implication == "시사점\t들여쓰기."

    def test_parses_items_first_lead_last_key_order(self):
        # The prompt now asks for `items` BEFORE `lead`: the lead is written after the stories
        # exist, so it comments on them instead of re-narrating the headline (measured: the
        # lead/headline-reply word overlap fell from ~0.34 to ~0.11 across five sampled days).
        # Parsing must not depend on key order.
        raw = '{"items": [{"title": "T0", "url": "u0", "body": "b0", "implication": "i0"}], "lead": "오늘의 논평."}'
        content = _generator("")._parse_content(raw)
        assert content.lead == "오늘의 논평."
        assert [it.url for it in content.items] == ["u0"]

    def test_malformed_json_raises_instead_of_shipping_an_empty_digest(self):
        # Regression (2026-08-13, 2026-08-17): the editor emitted a stray `]` after the lead
        # string, the old fallback returned lead=raw/items=[], and the day shipped a story-less
        # post whose "lead" was the raw fenced JSON. A parse failure must raise so the caller
        # re-asks — a digest with no stories is never a valid result.
        with pytest.raises(DigestContentError):
            _generator("")._parse_content("totally not json")

    def test_stray_bracket_after_lead_raises(self):
        # The exact production emission: a valid lead string closed with an extra `]`.
        raw = '{"lead": "오늘의 리드."], "items": [{"title": "T", "url": "u", "body": "b"}]}'
        with pytest.raises(DigestContentError):
            _generator("")._parse_content(raw)

    def test_valid_json_with_zero_items_raises(self):
        # Well-formed JSON is not enough: an empty items array is the same broken outcome.
        raw = json.dumps({"lead": "리드 문장.", "items": []})
        with pytest.raises(DigestContentError):
            _generator("")._parse_content(raw)

    def test_one_malformed_item_does_not_collapse_whole_digest(self):
        # Valid JSON, valid lead, but the 2nd item is missing its required `url`. Item-level
        # validation must drop only that item and keep the other three — NOT fall back to a
        # 0-item digest (the same silent-empty failure class as the control-char bug).
        raw = json.dumps(
            {
                "lead": "리드 문장.",
                "items": [
                    {"title": "T0", "url": "u0", "body": "b0"},
                    {"title": "T1", "body": "b1"},  # missing url → invalid
                    {"title": "T2", "url": "u2", "body": "b2"},
                    {"title": "T3", "url": "u3", "body": "b3"},
                ],
            }
        )
        content = _generator("")._parse_content(raw)
        assert [it.url for it in content.items] == ["u0", "u2", "u3"]
        assert content.lead == "리드 문장."

    def test_malformed_headline_item_raises(self):
        # If items[0] (the headline the lead + visual are about) fails validation, keeping the
        # rest would leave the lead/visual describing a dropped story. Raise and re-ask instead
        # of shipping a headline/lead/visual mismatch.
        raw = json.dumps(
            {
                "lead": "The headline is about the GPT-6 launch.",
                "items": [
                    {"title": "GPT-6 launches", "body": "no url"},  # headline invalid
                    {"title": "T1", "url": "u1", "body": "b1"},
                ],
            }
        )
        with pytest.raises(DigestContentError):
            _generator("")._parse_content(raw)

    def test_missing_lead_raises(self):
        # Valid JSON with items but no usable lead → re-askable failure, not a lead-less digest.
        raw = json.dumps({"items": [{"title": "T0", "url": "u0", "body": "b0"}]})
        with pytest.raises(DigestContentError):
            _generator("")._parse_content(raw)


class TestProseBudgetReachesTheEditor:
    """The renderer enforces the 500-char Threads cap by dropping trailing body sentences, but the
    editor was never told a budget: 5 of 95 sampled items lost their closing sentence (median 106
    chars — usually the concrete figures), and adding the source line pushed that to 8 of 95."""

    @pytest.mark.asyncio
    async def test_budget_is_passed_into_the_prompt(self):
        from datetime import date

        emitted = {
            "items": [{"title": "T", "url": "u", "body": "본문.", "implication": "시사점."}],
            "lead": "리드.",
        }
        seen: list[str] = []

        def _reply(prompt_value):
            seen.append(str(prompt_value))
            return AIMessage(content=json.dumps(emitted))

        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(_reply)
        config = PipelineConfig(enable_grounding_check=False)
        gen = DigestGenerator(config, factory)
        ranked = [
            RankedItem(item=CollectedItem(item_id="i", source_type=SourceType.RSS, title="T", url="u"), score=0.8)
        ]
        await gen.generate(ranked, today=date(2030, 1, 1))
        budget = gen._item_prose_budget(ranked[0].item)
        assert any(f"{budget} characters" in s for s in seen)


class TestDerivedBudgets:
    """The per-item number is computed from the parts CODE owns (URL + source line + separators)
    and now covers the TITLE too, because the editor authors it."""

    @staticmethod
    def _gen(**overrides) -> DigestGenerator:
        factory = MagicMock()
        factory.get_model.return_value = MagicMock()
        return DigestGenerator(PipelineConfig(**overrides), factory)

    @staticmethod
    def _web(url: str) -> RankedItem:
        return RankedItem(item=CollectedItem(item_id=url, source_type=SourceType.WEB, title="T", url=url), score=0.8)

    def test_budget_shrinks_with_the_real_fixed_parts(self):
        from shared.constants import THREADS_MAX_POST_CHARS

        gen = self._gen()
        short_url, long_url = "https://e.com/a", "https://e.com/" + "p" * 120
        short = gen._item_prose_budget(self._web(short_url).item)
        long_ = gen._item_prose_budget(self._web(long_url).item)
        assert short < THREADS_MAX_POST_CHARS
        assert long_ == short - (len(long_url) - len(short_url))

    def test_an_edition_without_the_source_line_gives_its_length_back(self):
        item = self._web("https://e.com/a").item
        with_line = self._gen()._item_prose_budget(item)
        without = self._gen(threads_source_line=False)._item_prose_budget(item)
        assert without > with_line

    def test_every_candidates_budget_reaches_the_editor(self):
        gen = self._gen()
        items = [self._web("https://e.com/a"), self._web("https://e.com/" + "p" * 120)]
        rendered = gen._format_ranked_items(items)
        for ranked in items:
            assert f"{gen._item_prose_budget(ranked.item)} characters" in rendered

    def test_lead_budget_reserves_the_code_owned_countdown(self):
        from shared.constants import THREADS_MAX_POST_CHARS

        gen = self._gen()
        intro = "AGI 등장 100일 전이다. "
        assert gen._lead_budget(intro) == THREADS_MAX_POST_CHARS - len(intro)
        assert gen._lead_budget("") == THREADS_MAX_POST_CHARS

    def test_lead_budget_reaches_the_prompt(self):
        import asyncio
        from datetime import date

        emitted = {"items": [{"title": "T", "url": "u", "body": "본문."}], "lead": "리드."}
        seen: list[str] = []
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(
            lambda p: (seen.append(str(p)), AIMessage(content=json.dumps(emitted)))[1]
        )
        config = PipelineConfig(enable_grounding_check=False, countdown_date="")
        gen = DigestGenerator(config, factory)
        ranked = [
            RankedItem(item=CollectedItem(item_id="i", source_type=SourceType.RSS, title="T", url="u"), score=0.8)
        ]
        asyncio.run(gen.generate(ranked, today=date(2030, 1, 1)))
        assert any("under 500 characters" in s for s in seen)


class TestReAskOnUnparseableEmission:
    """Regression (2026-08-13, 2026-08-17): the editor emitted malformed JSON once, the digest
    silently became lead=raw/items=[], and both days published a story-less post. generate() must
    re-ask, and must fail the run outright rather than return a digest with no stories."""

    @staticmethod
    def _emitted(n: int = 2) -> str:
        return json.dumps(
            {
                "lead": "리드.",
                "items": [
                    {"title": f"T{i}", "url": f"u{i}", "body": "본문.", "implication": "시사점."} for i in range(n)
                ],
            }
        )

    @staticmethod
    def _ranked(n: int = 2):
        return [
            RankedItem(
                item=CollectedItem(item_id=f"i{i}", source_type=SourceType.RSS, title=f"T{i}", url=f"u{i}"), score=0.8
            )
            for i in range(n)
        ]

    @pytest.mark.asyncio
    async def test_stray_bracket_emission_is_re_asked_and_recovers(self, monkeypatch):
        from datetime import date

        monkeypatch.setattr("shared.utils.asyncio.sleep", AsyncMock())
        # First emission carries the production defect (a stray `]` closing the lead); the re-ask
        # returns valid JSON. The digest must come back whole, not empty.
        outputs = ['{"lead": "리드."], "items": []}', self._emitted()]
        calls = {"n": 0}

        def _reply(_):
            calls["n"] += 1
            return AIMessage(content=outputs[min(calls["n"] - 1, len(outputs) - 1)])

        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(_reply)
        gen = DigestGenerator(PipelineConfig(enable_grounding_check=False), factory)
        ranked = self._ranked()

        result = await gen.generate(ranked, today=date(2030, 1, 1))
        assert calls["n"] == 2  # asked again instead of degrading
        assert len(result.content.items) == 2

    @pytest.mark.asyncio
    async def test_persistently_unparseable_emission_raises(self, monkeypatch):
        from datetime import date

        monkeypatch.setattr("shared.utils.asyncio.sleep", AsyncMock())
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content="```json\n{oops"))
        gen = DigestGenerator(PipelineConfig(enable_grounding_check=False, digest_max_retries=2), factory)
        ranked = self._ranked()

        # A failed run is the correct outcome: the Lambda reports the error (alarm fires) and no
        # broken digest reaches AgentCore Memory or Threads.
        with pytest.raises(DigestContentError):
            await gen.generate(ranked, today=date(2030, 1, 1))


class TestTargetCountTrim:
    @pytest.mark.asyncio
    async def test_overemitted_items_trimmed_to_target(self):
        from datetime import date

        # The LLM ignores "EXACTLY target_count" and emits 5 items; with top_n=3 the digest must
        # trim deterministically to 3 (headline retained) rather than trusting prompt compliance.
        emitted = {
            "lead": "리드.",
            "items": [{"title": f"T{i}", "url": f"u{i}", "body": "본문.", "implication": "시사점."} for i in range(5)],
        }
        config = PipelineConfig(enable_grounding_check=False, top_n=3)
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=json.dumps(emitted)))
        gen = DigestGenerator(config, factory)
        ranked = [
            RankedItem(
                item=CollectedItem(item_id=f"i{i}", source_type=SourceType.RSS, title=f"T{i}", url=f"u{i}"), score=0.8
            )
            for i in range(5)
        ]
        result = await gen.generate(ranked, today=date(2030, 1, 1))
        assert len(result.content.items) == 3  # trimmed to top_n

    @pytest.mark.asyncio
    async def test_an_unmatched_or_repeated_item_does_not_take_a_valid_storys_slot(self):
        from datetime import date

        # Five emitted, top_n=3: #2 has an invented URL and #3 repeats #1. Matching runs BEFORE the
        # trim, so the valid #4 ships instead of the digest coming out one story short.
        urls = [
            "https://e.com/0",
            "https://e.com/1",
            "https://invented.example/x",
            "https://e.com/1/",
            "https://e.com/4",
        ]
        emitted = {
            "lead": "리드.",
            "items": [
                {"title": f"T{i}", "url": u, "body": "본문.", "implication": "시사점."} for i, u in enumerate(urls)
            ],
        }
        config = PipelineConfig(enable_grounding_check=False, top_n=3)
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=json.dumps(emitted)))
        gen = DigestGenerator(config, factory)
        ranked = [
            RankedItem(
                item=CollectedItem(
                    item_id=f"i{i}", source_type=SourceType.RSS, title=f"T{i}", url=f"https://e.com/{i}"
                ),
                score=0.8,
            )
            for i in (0, 1, 4)
        ]
        result = await gen.generate(ranked, today=date(2030, 1, 1))
        assert [it.url for it in result.content.items] == ["https://e.com/0", "https://e.com/1", "https://e.com/4"]

    @pytest.mark.asyncio
    async def test_pins_exceeding_top_n_all_survive_with_headline(self):
        from datetime import date

        # User pins 4 URLs but top_n=3. Both the non-pinned headline (u0) AND every pin (u1..u4)
        # must survive — the target is raised to fit them rather than dropping a pin or the headline.
        emitted = {
            "lead": "리드.",
            "items": [{"title": f"T{i}", "url": f"u{i}", "body": "본문.", "implication": "시사점."} for i in range(5)],
        }
        config = PipelineConfig(enable_grounding_check=False, top_n=3)
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=json.dumps(emitted)))
        gen = DigestGenerator(config, factory)
        ranked = [
            RankedItem(
                item=CollectedItem(
                    item_id=f"i{i}",
                    source_type=SourceType.RSS,
                    title=f"T{i}",
                    url=f"u{i}",
                    pinned=i >= 1,  # u1..u4 pinned, u0 headline
                ),
                score=0.8,
            )
            for i in range(5)
        ]
        result = await gen.generate(ranked, today=date(2030, 1, 1))
        urls = [it.url for it in result.content.items]
        assert urls[0] == "u0"  # headline preserved at front
        for pin in ("u1", "u2", "u3", "u4"):
            assert pin in urls  # every pin survived

    @pytest.mark.asyncio
    async def test_pinned_item_survives_trim(self):
        from datetime import date

        # The editor emits the pinned item LAST (u4); top_n=3 would normally trim it out, but a
        # pinned URL must survive the trim.
        emitted = {
            "lead": "리드.",
            "items": [{"title": f"T{i}", "url": f"u{i}", "body": "본문.", "implication": "시사점."} for i in range(5)],
        }
        config = PipelineConfig(enable_grounding_check=False, top_n=3)
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=json.dumps(emitted)))
        gen = DigestGenerator(config, factory)
        ranked = [
            RankedItem(
                item=CollectedItem(
                    item_id=f"i{i}",
                    source_type=SourceType.RSS,
                    title=f"T{i}",
                    url=f"u{i}",
                    pinned=i == 4,
                ),
                score=0.8,
            )
            for i in range(5)
        ]
        result = await gen.generate(ranked, today=date(2030, 1, 1))
        urls = [it.url for it in result.content.items]
        assert len(urls) == 3
        assert "u4" in urls  # pinned survived
        assert urls[0] == "u0"  # headline preserved at front

    @pytest.mark.asyncio
    async def test_a_pinned_story_the_editor_left_out_is_logged(self):
        from datetime import date

        emitted = {
            "lead": "리드.",
            "items": [{"title": f"T{i}", "url": f"u{i}", "body": "본문.", "implication": "시사점."} for i in range(2)],
        }
        config = PipelineConfig(enable_grounding_check=False, top_n=2)
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=json.dumps(emitted)))
        ranked = [
            RankedItem(
                item=CollectedItem(
                    item_id=f"i{i}",
                    source_type=SourceType.RSS,
                    title=f"T{i}",
                    url=f"u{i}",
                    pinned=i == 2,
                ),
                score=0.8,
            )
            for i in range(3)
        ]
        with patch("application.digest_generator.logger") as log:
            await DigestGenerator(config, factory).generate(ranked, today=date(2030, 1, 1))
        assert any(c.args[1:2] == ("Pinned URL(s)",) for c in log.error.call_args_list)

    def test_trim_keeping_pinned_no_pins_is_plain_slice(self):
        ranked = [
            RankedItem(
                item=CollectedItem(item_id=f"i{i}", source_type=SourceType.RSS, title="T", url=f"u{i}"), score=0.5
            )
            for i in range(5)
        ]
        items = [DigestItem(title="T", url=f"u{i}", body="b") for i in range(5)]
        kept = DigestGenerator._trim_keeping_pinned(items, 3, ranked)
        assert [it.url for it in kept] == ["u0", "u1", "u2"]

    def test_headline_survives_when_pins_fill_all_slots(self):
        # Non-pinned headline (u0) + 5 pinned (u1..u5), target=5. The headline MUST be kept —
        # the lead prose and daily visual are about items[0]; dropping it desyncs them. One pin
        # is squeezed out instead (pins already exceed the remaining slots).
        ranked = [
            RankedItem(
                item=CollectedItem(
                    item_id=f"i{i}",
                    source_type=SourceType.RSS,
                    title="T",
                    url=f"u{i}",
                    pinned=i != 0,
                ),
                score=0.5,
            )
            for i in range(6)
        ]
        items = [DigestItem(title="T", url=f"u{i}", body="b") for i in range(6)]
        kept = DigestGenerator._trim_keeping_pinned(items, 5, ranked)
        urls = [it.url for it in kept]
        assert len(urls) == 5
        assert urls[0] == "u0"  # headline preserved at the front


class TestFormatRecentLeads:
    def test_bullets_recent_leads(self):
        from application.digest_generator import _format_recent_leads

        out = _format_recent_leads(["어제 리드.", "그제 리드."])
        assert out == "- 어제 리드.\n- 그제 리드."

    def test_empty_when_none(self):
        from application.digest_generator import _format_recent_leads

        assert "No recent digests" in _format_recent_leads([])
        assert "No recent digests" in _format_recent_leads(["", "  "])

    def test_only_the_thesis_sentence_of_each_lead_is_shown(self):
        # The lead names its story first and lands its thesis last; the thesis is what must not
        # repeat, and the first sentence never carried one.
        from application.digest_generator import _format_recent_leads

        stored = "오픈AI가 또 모델을 냈다. 두 번째 문장이다. 결국 이득은 플랫폼이 챙긴다."
        out = _format_recent_leads([stored])
        assert out == "- 결국 이득은 플랫폼이 챙긴다."

    def test_long_leads_are_truncated_in_code_not_by_a_prompt_rule(self):
        # Five full leads crowded the prompt with prose the editor is not being asked to compare.
        from application.digest_generator import RECENT_LEAD_PREVIEW_CHARS, _format_recent_leads

        out = _format_recent_leads(["가" * (RECENT_LEAD_PREVIEW_CHARS + 50)])
        assert out.startswith("- " + "가" * RECENT_LEAD_PREVIEW_CHARS)
        assert out.endswith("…")
        assert len(out) < RECENT_LEAD_PREVIEW_CHARS + 50


class TestFormatRecentTitles:
    """The editor is shown what the LAST digest ran, so today isn't a re-run of it. Information
    only — the URL ledger stays the mechanism that suppresses a repeat."""

    def test_bullets_the_titles(self):
        from domain.formatting import format_recent_titles

        assert format_recent_titles(["첫 스토리", "둘째 스토리"]) == "- 첫 스토리\n- 둘째 스토리"

    def test_states_when_there_is_no_recent_digest(self):
        from domain.formatting import format_recent_titles

        assert "No recent digest" in format_recent_titles([])
        assert "No recent digest" in format_recent_titles(None)


def _source_detail(item) -> str:
    tag, metrics = DigestGenerator._source_tag_and_metrics(item)
    return " · ".join(p for p in (tag, metrics) if p)


class TestFormatSourceDetail:
    def test_hacker_news(self):
        # The reader sees whose page it is and how many readers voted it up.
        item = _item(SourceType.HACKER_NEWS, metadata={"points": 1214})
        assert _source_detail(item) == "test.com · Hacker News 1,214점"

    def test_youtube(self):
        item = _item(SourceType.YOUTUBE, metadata={"view_count": 12345})
        result = _source_detail(item)
        assert "YouTube" in result
        # A literal Unicode emoji, not a `:shortcode:` — Threads renders no shortcodes, and the
        # markup strip removes underscores, which published a bare ":arrowforward:".
        assert "조회 12,345" in result
        assert ":" not in result.split("YouTube")[-1]

    def test_x_with_author(self):
        item = _item(SourceType.X, author="karpathy")
        assert "@karpathy" in _source_detail(item)

    def test_rss_with_feed_title(self):
        item = _item(SourceType.RSS, metadata={"feed_title": "GeekNews - 개발/기술/스타트업 뉴스 서비스"})
        result = _source_detail(item)
        assert "GeekNews" in result
        assert "개발" not in result

    def test_web(self):
        item = CollectedItem(
            item_id="test",
            source_type=SourceType.WEB,
            title="Test",
            url="http://arxiv.org/abs/1234",
        )
        assert "arxiv.org" in _source_detail(item)


class TestCountdownIntro:
    """The gag opens the lead verbatim; the strip helper removes it so recent-leads novelty and the
    visual's editorial take never compare boilerplate."""

    def test_prefix_places_the_intro_first(self):
        from domain.formatting import place_countdown_intro

        assert (
            place_countdown_intro("오늘의 각도다.", "AGI 등장 870일 전이다. ")
            == "AGI 등장 870일 전이다. 오늘의 각도다."
        )

    def test_idempotent(self):
        from domain.formatting import place_countdown_intro

        intro = "AGI 등장 870일 전이다. "
        prefixed = place_countdown_intro("각도다.", intro)
        assert place_countdown_intro(prefixed, intro) == prefixed

    def test_no_intro_or_no_lead_changes_nothing(self):
        from domain.formatting import place_countdown_intro

        assert place_countdown_intro("각도다.", "") == "각도다."
        assert place_countdown_intro("", "AGI 등장 870일 전이다. ") == ""


class TestSourceMatchingByNormalizedUrl:
    """The editor echoes each story's URL back, and the source tag was matched by EXACT string: one
    trailing slash, an http→https flip or a dropped utm param and the story shipped with no
    provenance line at all on Threads."""

    def _generator_with(self, ranked_url: str):
        gen = _generator("{}")
        return gen, [
            RankedItem(
                item=CollectedItem(
                    item_id="a",
                    source_type=SourceType.RSS,
                    title="T",
                    url=ranked_url,
                    metadata={"feed_title": "Interconnects"},
                ),
                score=0.9,
            )
        ]

    def test_trailing_slash_and_scheme_variants_still_match(self):
        gen, ranked = self._generator_with("http://www.interconnects.ai/p/x/")
        content = DigestContent(lead="l", items=[DigestItem(title="T", url="https://interconnects.ai/p/x", body="b")])
        gen._fill_source_metadata(content, ranked)
        assert content.items[0].source_tag == "Interconnects"

    def test_the_collected_url_ships_not_the_editors_echo(self):
        gen, ranked = self._generator_with("https://interconnects.ai/p/x")
        echoed = "http://www.interconnects.ai/p/x/?utm_source=llm"
        content = DigestContent(lead="l", items=[DigestItem(title="T", url=echoed, body="b")])
        gen._fill_source_metadata(content, ranked)
        assert content.items[0].url == "https://interconnects.ai/p/x"

    def test_identical_urls_are_unaffected(self):
        gen, ranked = self._generator_with("https://interconnects.ai/p/x")
        content = DigestContent(lead="l", items=[DigestItem(title="T", url="https://interconnects.ai/p/x", body="b")])
        gen._fill_source_metadata(content, ranked)
        assert content.items[0].source_tag == "Interconnects"

    def test_the_match_map_is_returned_for_the_grounding_check(self):
        gen, ranked = self._generator_with("https://interconnects.ai/p/x")
        content = DigestContent(lead="l", items=[DigestItem(title="T", url="https://interconnects.ai/p/x", body="b")])
        assert gen._fill_source_metadata(content, ranked) == [ranked[0].item]


class TestUnmatchedItemsNeverShip:
    """An item matching no ranked candidate is a story the editor invented (or whose URL it mangled
    beyond normalization). It used to be tagged with its own host, shipped to the reader, and written
    into the published-URL ledger — which then suppressed the REAL article for the whole TTL window."""

    @staticmethod
    def _ranked_two():
        return [
            RankedItem(
                item=CollectedItem(
                    item_id=str(n),
                    source_type=SourceType.RSS,
                    title="T",
                    url=f"https://interconnects.ai/p/{n}",
                    metadata={"feed_title": "Interconnects"},
                ),
                score=0.9,
            )
            for n in (1, 2)
        ]

    def test_an_unmatched_non_headline_item_is_dropped(self):
        gen = _generator("{}")
        ranked = self._ranked_two()
        content = DigestContent(
            lead="l",
            items=[
                DigestItem(title="T1", url="https://interconnects.ai/p/1", body="b"),
                DigestItem(title="Invented", url="https://www.newsite.com/a/b", body="b"),
            ],
        )
        sources = gen._fill_source_metadata(content, ranked)
        assert [it.url for it in content.items] == ["https://interconnects.ai/p/1"]
        assert [s.item_id for s in sources] == ["1"]

    def test_an_unmatched_headline_rejects_the_whole_emission(self):
        # The lead and the daily visual are both written about items[0], so there is nothing to
        # salvage — DigestContentError is what makes generate()'s retry re-ask.
        gen = _generator("{}")
        content = DigestContent(
            lead="l",
            items=[
                DigestItem(title="Invented", url="https://www.newsite.com/a/b", body="b"),
                DigestItem(title="T1", url="https://interconnects.ai/p/1", body="b"),
            ],
        )
        with pytest.raises(DigestContentError, match="Headline item"):
            gen._fill_source_metadata(content, self._ranked_two())

    @pytest.mark.asyncio
    async def test_generate_re_asks_and_recovers_from_an_invented_headline(self):
        first = json.dumps(
            {"lead": "리드.", "items": [{"title": "Invented", "url": "https://nowhere.example/x", "body": "b"}]}
        )
        second = json.dumps({"lead": "리드.", "items": [{"title": "T", "url": "u", "body": "b"}]})
        outputs = [first, second]
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=outputs.pop(0)))
        gen = DigestGenerator(
            PipelineConfig(enable_grounding_check=False, digest_max_retries=2, digest_retry_backoff_sec=0), factory
        )
        result = await gen.generate(_ranked(), today=date(2030, 1, 1))
        assert result.content is not None
        assert [it.url for it in result.content.items] == ["u"]
        assert outputs == []  # the first emission was re-asked, not shipped

    @pytest.mark.asyncio
    async def test_grounding_sees_only_the_sources_that_shipped(self):
        # Joining ALL ranked candidates meant a specific claim whose only support was a candidate the
        # editor DROPPED read as grounded — a false negative in the one pass that exists to catch
        # invented specifics — and carried the pool's surplus input tokens.
        shipped = RankedItem(
            item=CollectedItem(item_id="a", source_type=SourceType.RSS, title="Shipped", url="u1", text="kept body"),
            score=0.9,
        )
        dropped = RankedItem(
            item=CollectedItem(item_id="b", source_type=SourceType.RSS, title="Dropped", url="u2", text="unused body"),
            score=0.8,
        )
        payload = json.dumps({"lead": "리드.", "items": [{"title": "T", "url": "u1", "body": "b"}]})
        factory = MagicMock()
        seen: list[str] = []

        def _respond(prompt_value):
            seen.append(str(prompt_value))
            return AIMessage(content=payload if len(seen) == 1 else json.dumps({"violations": [], "corrected": ""}))

        factory.get_model.return_value = RunnableLambda(_respond)
        factory.truncate_to_tokens.side_effect = lambda text, max_tokens: text
        gen = DigestGenerator(PipelineConfig(enable_grounding_check=True, top_n=1), factory)
        await gen.generate([shipped, dropped], today=date(2030, 1, 1))
        assert "kept body" in seen[1]
        assert "unused body" not in seen[1]


class TestDroppedStoryIsAnError:
    """A digest that lost a story to item-level validation still looks completely normal
    downstream, so the log line is the only trace. Dropping an emitted item is an ERROR; ending up
    with fewer stories because the editor MERGED same-event items is not (that stays a warning in
    the caller, which knows the target)."""

    def test_dropped_item_logs_an_error(self):
        raw = json.dumps(
            {
                "lead": "리드 문장.",
                "items": [
                    {"title": "T0", "url": "u0", "body": "b0"},
                    {"title": "T1", "body": "b1"},  # missing url → dropped
                ],
            }
        )
        with patch("application.digest_generator.logger.error") as err:
            content = _generator("")._parse_content(raw)
        assert len(content.items) == 1
        assert err.called

    def test_a_complete_emission_logs_no_error(self):
        raw = json.dumps({"lead": "리드 문장.", "items": [{"title": "T0", "url": "u0", "body": "b0"}]})
        with patch("application.digest_generator.logger.error") as err:
            _generator("")._parse_content(raw)
        assert not err.called


class TestGroundingStageAttribution:
    def test_the_grounding_pass_is_billed_under_its_own_stage(self):
        # A second ~50k-token Sonnet call billed as "digest" is indistinguishable from the generation
        # itself, which defeats the only spend-attribution mechanism the repo has.
        factory = MagicMock()
        factory.get_model.return_value = MagicMock()
        DigestGenerator(PipelineConfig(), factory)
        stages = [call.args[0] for call in factory.get_model.call_args_list]
        assert stages == ["digest", "grounding"]


def test_grounding_corrections_land_on_the_right_fields_and_leave_the_input_alone():
    from application.digest_generator import _apply_grounding_payload
    from domain.models import DigestContent, DigestItem

    original = DigestContent(
        lead="원래 리드.",
        items=[
            DigestItem(title="A", url="u0", body="본문 0.", implication="시사점 0."),
            DigestItem(title="B", url="u1", body="본문 1.", implication="시사점 1."),
        ],
    )
    corrected = "\n".join(
        [
            "LEAD: 고친 리드.",
            "ITEM 0 BODY: 본문 0.",
            "ITEM 1 BODY: 고친 본문 1.",
            "둘째 줄.",
            "ITEM 1 IMPLICATION: 고친 시사점 1.",
            "ITEM 0 IMPLICATION:",
        ]
    )
    out = _apply_grounding_payload(original, corrected)
    assert out.lead == "고친 리드."
    assert out.items[1].body == "고친 본문 1.\n둘째 줄."
    assert out.items[1].implication == "고친 시사점 1."
    assert out.items[0].implication == "시사점 0."  # an empty marker keeps the original
    assert original.items[1].body == "본문 1."  # the input is not mutated


def test_grounding_corrections_with_labels_never_sent_are_not_applied():
    # A model that renumbered ITEM 0..1 as 1..2 would have written item 0's text onto item 1.
    from application.digest_generator import _apply_grounding_payload
    from domain.models import DigestContent, DigestItem

    original = DigestContent(
        lead="리드.",
        items=[
            DigestItem(title="A", url="u0", body="본문 0.", implication="시사점 0."),
            DigestItem(title="B", url="u1", body="본문 1.", implication="시사점 1."),
        ],
    )
    corrected = "LEAD: 리드.\nITEM 1 BODY: 고친 본문 0.\nITEM 2 BODY: 본문 1."
    assert _apply_grounding_payload(original, corrected) is None


def test_grounding_checks_and_corrects_the_editors_titles():
    from application.digest_generator import _apply_grounding_payload, _grounding_payload
    from domain.models import DigestContent, DigestItem

    original = DigestContent(lead="리드.", items=[DigestItem(title="72% 향상", url="u0", body="본문.")])
    assert "ITEM 0 TITLE: 72% 향상" in _grounding_payload(original)
    out = _apply_grounding_payload(original, "LEAD: 리드.\nITEM 0 TITLE: 27% 향상\nITEM 0 BODY: 본문.")
    assert out.items[0].title == "27% 향상"


def test_a_primary_quota_story_is_carried_and_labelled_as_a_floor():
    from application.digest_generator import must_carry

    primary = CollectedItem(item_id="p", source_type=SourceType.RESEARCH, title="T", url="u", primary=True)
    plain = CollectedItem(item_id="q", source_type=SourceType.RSS, title="T", url="v")
    assert must_carry(primary) and not must_carry(plain)
    config = PipelineConfig(primary_quota=2, primary_source_types=[SourceType.RESEARCH, SourceType.X])
    gen = DigestGenerator(config, MagicMock())
    gen._truncate = lambda text, _: text
    text = gen._format_ranked_items([RankedItem(item=primary, score=0.9, reasoning="r")])
    assert "AT LEAST 2 stories from a research or x source" in text and "user-pinned" not in text


def test_recent_remarks_render_as_one_block_or_nothing():
    from application.digest_generator import _remarks_block

    assert _remarks_block([], "H") == ""
    assert _remarks_block(["바닥을 말하기는 이르다.", " "], "H") == "\n\nH\n- 바닥을 말하기는 이르다."


class TestEvidenceRemarks:
    """The closing remark rewritten from background evidence; the editor's remark stays on anything else."""

    @staticmethod
    def _gen(answer: str) -> DigestGenerator:
        from tests.fakes import StructuredLambda

        factory = MagicMock()
        factory.get_model.return_value = StructuredLambda(RunnableLambda(lambda _: AIMessage(content=answer)))
        return DigestGenerator(PipelineConfig(), factory)

    async def test_rewrites_a_remark_that_fits(self):
        gen = self._gen(
            '{"remarks": [{"index": 1, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "새 시사점."}]}'
        )
        content = _content()
        await gen._argue_from_evidence(content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
        assert content.items[0].implication == "새 시사점."

    async def test_the_evidence_step_sees_the_recent_remarks(self):
        from application.prompts.rules import RECENT_VIEWS_HEADING
        from tests.fakes import StructuredLambda

        seen: list[str] = []

        def answer(prompt):
            seen.append("\n".join(m.content for m in prompt.to_messages()))
            return AIMessage(content='{"remarks": []}')

        factory = MagicMock()
        factory.get_model.return_value = StructuredLambda(RunnableLambda(answer))
        gen = DigestGenerator(PipelineConfig(), factory)
        await gen._argue_from_evidence(
            _content(), _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"}, ["바닥을 말하기는 이르다."]
        )
        assert seen and RECENT_VIEWS_HEADING in seen[0] and "바닥을 말하기는 이르다." in seen[0]

    async def test_keeps_a_remark_over_its_budget(self):
        gen = self._gen(
            json.dumps(
                {
                    "remarks": [
                        {
                            "index": 1,
                            "evidence_url": "https://e.com/r",
                            "evidence": "R가 X를 밝혔다.",
                            "view": "가" * 600,
                        }
                    ]
                }
            )
        )
        content = _content()
        await gen._argue_from_evidence(content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
        assert content.items[0].implication == "시사점."

    async def test_keeps_remarks_on_an_unreadable_answer(self):
        content = _content()
        assert (
            await self._gen("not json")._argue_from_evidence(
                content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"}
            )
            == set()
        )
        assert content.items[0].implication == "시사점."

    async def test_a_story_without_evidence_is_not_sent(self):
        gen = self._gen(
            '{"remarks": [{"index": 1, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "새 시사점."}]}'
        )
        content = _content()
        await gen._argue_from_evidence(content, _sources(), {})
        assert content.items[0].implication == "시사점."
        stages = [c.args[0] for c in gen.models.get_model.call_args_list]
        assert ModelStage.EVIDENCE_IMPLICATION not in stages

    def test_evidence_is_not_persisted(self):
        result = DigestResult(digest_text="t", evidence={"u": "Theory X."})
        assert "evidence" not in result.model_dump()


class TestGatherEvidence:
    async def test_searches_each_story_and_drops_misses(self):
        from application.evidence import gather_evidence
        from tests.fakes import FakeSources, StructuredLambda

        factory = MagicMock()
        factory.get_model.return_value = StructuredLambda(
            RunnableLambda(
                lambda _: AIMessage(content='{"queries": [{"index": 1, "web": "ipo underpricing", "papers": ""}]}')
            )
        )
        sources = FakeSources(search="- Ritter\n  URL: https://e.com/r")
        found = await gather_evidence(PipelineConfig(), factory, sources, _sources())
        assert found == {normalize_url("u"): "Web (ipo underpricing):\n- Ritter\n  URL: https://e.com/r"}
        sources.paper_search.assert_not_called()

    async def test_unreadable_queries_mean_no_evidence(self):
        from application.evidence import gather_evidence
        from tests.fakes import FakeSources, StructuredLambda

        factory = MagicMock()
        factory.get_model.return_value = StructuredLambda(RunnableLambda(lambda _: AIMessage(content="nope")))
        assert await gather_evidence(PipelineConfig(), factory, FakeSources(search="x"), _sources()) == {}


def test_editor_budget_leaves_the_evidence_remark_its_room():
    factory = MagicMock()
    factory.get_model.return_value = MagicMock()
    gen = DigestGenerator(PipelineConfig(evidence_remark_chars=150), factory)
    item = RankedItem(
        item=CollectedItem(item_id="a", source_type=SourceType.WEB, title="T", url="https://e.com"), score=1
    )
    full = gen._item_prose_budget(item.item)
    assert f"{full - 150} characters" in gen._format_ranked_items([item], 150)
    assert f"{full} characters" in gen._format_ranked_items([item])


class TestEvidenceRemarkEdges:
    @staticmethod
    def _two():
        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(title="A", url="ua", body="본문.", implication="원래 A."),
                DigestItem(title="B", url="ub", body="본문.", implication="원래 B."),
            ],
        )
        sources = [CollectedItem(item_id=u, source_type=SourceType.RSS, title=u, url=u, text="t") for u in ("ua", "ub")]
        return content, sources

    async def test_numbering_follows_the_story_with_partial_evidence(self):
        answer = '{"remarks": [{"index": 1, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "틀린 자리."}, {"index": 2, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "B 새 문장."}]}'
        content, sources = self._two()
        out = content
        await TestEvidenceRemarks._gen(answer)._argue_from_evidence(
            content, sources, {normalize_url("ub"): "- R\n  URL: https://e.com/r"}
        )
        assert [i.implication for i in out.items] == ["원래 A.", "B 새 문장."]

    async def test_a_bad_entry_keeps_the_good_ones(self):
        answer = (
            '{"remarks": [{"index": 1, "evidence_url": "", "evidence": "", "view": ""},'
            ' {"index": 9, "evidence_url": "https://e.com/r", "evidence": "R.", "view": "y"},'
            ' {"index": 2, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "B 새 문장."}]}'
        )
        content, sources = self._two()
        evidence = {
            normalize_url("ua"): "- R\n  URL: https://e.com/r",
            normalize_url("ub"): "- R\n  URL: https://e.com/r",
        }
        out = content
        await TestEvidenceRemarks._gen(answer)._argue_from_evidence(content, sources, evidence)
        assert [i.implication for i in out.items] == ["원래 A.", "B 새 문장."]

    async def test_grounding_sees_the_story_evidence(self):
        seen: list[str] = []
        factory = MagicMock()
        factory.get_model.return_value = RunnableLambda(lambda p: seen.append(str(p)) or AIMessage(content="{}"))
        gen = DigestGenerator(PipelineConfig(), factory)
        await gen._verify_grounding(
            _content(), _sources(), date(2026, 12, 14), "", {normalize_url("u"): "Ritter 1991."}
        )
        assert any("Ritter 1991." in s for s in seen)


class TestGatherEvidenceMisses:
    async def test_text_without_a_result_url_is_not_evidence(self):
        from application.evidence import gather_evidence
        from tests.fakes import FakeSources, StructuredLambda

        factory = MagicMock()
        factory.get_model.return_value = StructuredLambda(
            RunnableLambda(lambda _: AIMessage(content='{"queries": [{"index": 1, "web": "q", "papers": "p"}]}'))
        )
        sources = FakeSources(search="Search failed (HTTPError).", papers="No related papers found.")
        assert await gather_evidence(PipelineConfig(), factory, sources, _sources()) == {}


async def test_a_slow_evidence_step_ships_the_editor_remarks():
    import asyncio

    from tests.fakes import FakeSources

    editor = json.dumps(
        {"items": [{"title": "T", "url": "u", "body": "본문.", "implication": "원래."}], "lead": "리드."},
        ensure_ascii=False,
    )
    factory = MagicMock()
    factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=editor))
    factory.truncate_to_tokens.side_effect = lambda text, _n: text
    gen = DigestGenerator(PipelineConfig(enable_grounding_check=False), factory)

    async def slow(*_a, **_k):
        await asyncio.sleep(1)
        return {}

    with (
        patch("application.digest_generator.gather_evidence", slow),
        patch("application.digest_generator._EVIDENCE_TIMEOUT_SEC", 0.01),
    ):
        result = await gen.generate(_ranked(), today=date(2026, 11, 21), research=FakeSources())
    assert result.content.items[0].implication == "원래."


async def test_a_timeout_during_the_rewrite_call_changes_no_remark():
    import asyncio

    from langchain_core.runnables import RunnableLambda as Runnable

    async def slow_answer(_):
        await asyncio.sleep(1)
        return AIMessage(content='{"remarks": [{"index": 1, "remark": "새 문장."}]}')

    factory = MagicMock()
    from tests.fakes import StructuredLambda

    factory.get_model.return_value = StructuredLambda(Runnable(lambda _: AIMessage(content="{}"), afunc=slow_answer))
    gen = DigestGenerator(PipelineConfig(), factory)
    content = _content()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await gen._argue_from_evidence(content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
    assert content.items[0].implication == "시사점." and content.items[0].evidence == ""


async def test_a_model_client_failure_in_the_evidence_step_never_fails_the_digest():
    from application.evidence import gather_evidence
    from tests.fakes import FakeSources

    factory = MagicMock()
    factory.get_model.side_effect = RuntimeError("token expired")
    factory.truncate_to_tokens.side_effect = lambda text, _n: text
    assert await gather_evidence(PipelineConfig(), factory, FakeSources(), _sources()) == {}
    gen = DigestGenerator.__new__(DigestGenerator)
    gen.config, gen.models = PipelineConfig(), factory
    assert (
        await gen._argue_from_evidence(_content(), _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
        == set()
    )


class TestEvidenceRemarkGuards:
    async def test_a_remark_with_no_finding_stays_the_editors(self):
        gen = TestEvidenceRemarks._gen(
            '{"remarks": [{"index": 1, "evidence_url": "", "evidence": "", "view": "새 문장."}]}'
        )
        content = _content()
        await gen._argue_from_evidence(content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
        assert content.items[0].implication == "시사점."

    async def test_a_copied_label_is_not_stored(self):
        factory = MagicMock()
        from tests.fakes import StructuredLambda

        factory.get_model.return_value = StructuredLambda(
            RunnableLambda(
                lambda _: AIMessage(
                    content='{"remarks": [{"index": 1, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "내 생각: 새 문장."}]}'
                )
            )
        )
        gen = DigestGenerator(PipelineConfig(implication_label="내 생각: "), factory)
        content = _content()
        await gen._argue_from_evidence(content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
        assert content.items[0].implication == "새 문장."


def test_the_label_is_charged_to_the_editors_prose_budget():
    factory = MagicMock()
    factory.get_model.return_value = MagicMock()
    item = CollectedItem(item_id="a", source_type=SourceType.WEB, title="T", url="https://e.com/a")
    plain = DigestGenerator(PipelineConfig(), factory)._item_prose_budget(item)
    labelled = DigestGenerator(PipelineConfig(implication_label="내 생각: "), factory)._item_prose_budget(item)
    assert plain - labelled == len("내 생각: ")


async def test_a_remark_that_is_only_the_label_keeps_the_editors():
    from tests.fakes import StructuredLambda

    factory = MagicMock()
    factory.get_model.return_value = StructuredLambda(
        RunnableLambda(
            lambda _: AIMessage(
                content='{"remarks": [{"index": 1, "evidence_url": "https://e.com/r", "evidence": "R가 X를 밝혔다.", "view": "내 생각:"}]}'
            )
        )
    )
    gen = DigestGenerator(PipelineConfig(implication_label="내 생각: "), factory)
    content = _content()
    await gen._argue_from_evidence(content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"})
    assert content.items[0].implication == "시사점."


class TestEvidenceAndView:
    _ANSWER = (
        '{"remarks": [{"index": 1, "evidence_url": "%s", "evidence": "리터의 집계로 첫날 평균 19%%가 올랐다.",'
        ' "view": "17%%는 평범한 출발이다."}]}'
    )

    async def test_the_finding_and_its_page_are_kept_apart_from_the_view(self):
        content = _content()
        await TestEvidenceRemarks._gen(self._ANSWER % "https://e.com/r")._argue_from_evidence(
            content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"}
        )
        item = content.items[0]
        assert (item.evidence, item.evidence_url, item.implication) == (
            "리터의 집계로 첫날 평균 19%가 올랐다.",
            "https://e.com/r",
            "17%는 평범한 출발이다.",
        )

    async def test_a_citation_the_search_did_not_return_is_not_applied(self):
        content = _content()
        await TestEvidenceRemarks._gen(self._ANSWER % "https://made-up.example/x")._argue_from_evidence(
            content, _sources(), {normalize_url("u"): "- R\n  URL: https://e.com/r"}
        )
        assert (content.items[0].evidence, content.items[0].implication) == ("", "시사점.")

    def test_grounding_round_trips_the_evidence_line(self):
        from application.digest_generator import _apply_grounding_payload, _grounding_payload

        content = _content()
        content.items[0].evidence = "원래 근거."
        payload = _grounding_payload(content).replace("원래 근거.", "고친 근거.")
        assert _apply_grounding_payload(content, payload).items[0].evidence == "고친 근거."


class TestEvidenceGuardsRound2:
    _EV = {normalize_url("u"): "- R\n  URL: https://e.com/r/\n  Content: see URL: https://evil.example/x"}

    async def _apply(self, url, cited="리터는 19%를 셌다.", view="평범한 출발이다."):
        answer = json.dumps(
            {"remarks": [{"index": 1, "evidence_url": url, "evidence": cited, "view": view}]}, ensure_ascii=False
        )
        content = _content()
        await TestEvidenceRemarks._gen(answer)._argue_from_evidence(content, _sources(), self._EV)
        return content.items[0]

    async def test_a_url_quoted_inside_a_snippet_is_not_a_search_result(self):
        assert (await self._apply("https://evil.example/x")).evidence == ""

    async def test_a_trailing_slash_difference_still_matches_and_stores_the_returned_url(self):
        item = await self._apply("https://e.com/r")
        assert item.evidence_url == "https://e.com/r/"

    async def test_the_finding_counts_against_the_storys_room(self):
        assert (await self._apply("https://e.com/r", cited="가" * 600)).evidence == ""


def test_the_plain_digest_text_carries_the_finding_before_the_view():
    from application.digest_generator import render_digest_text

    content = _content()
    content.items[0].evidence = "리터는 19%를 셌다."
    assert "리터는 19%를 셌다. 시사점." in render_digest_text(content)


def test_grounding_cannot_add_evidence_to_a_story_that_had_none():
    from application.digest_generator import _apply_grounding_payload, _grounding_payload

    content = _content()
    payload = _grounding_payload(content).replace(
        "ITEM 0 IMPLICATION:", "ITEM 0 EVIDENCE: 지어낸 근거.\nITEM 0 IMPLICATION:"
    )
    # A label the draft never sent rejects the whole correction (the grounding check then counts as skipped).
    assert _apply_grounding_payload(content, payload) is None


def test_the_lead_budget_leaves_room_for_the_root_title():
    from domain.renderers import footer_overhead
    from shared.constants import THREADS_MAX_POST_CHARS

    template = "AWS AI/ML 새소식 ({start}~{end})"
    gen = DigestGenerator(PipelineConfig(threads_root_title=template, countdown_date=""), MagicMock())
    assert gen._lead_budget("") == THREADS_MAX_POST_CHARS - footer_overhead(template)


async def test_the_evidence_searches_are_written_from_the_published_story():
    # From the raw source's opening the searches found findings for what the post never says; the post's own title
    # and body won the blind judge (AI 7:1, 14 days, 2026-12-15).
    from tests.fakes import FakeSources

    editor = json.dumps(
        {"items": [{"title": "쓴 제목", "url": "u", "body": "쓴 본문.", "implication": "원래."}], "lead": "리드."},
        ensure_ascii=False,
    )
    factory = MagicMock()
    factory.get_model.return_value = RunnableLambda(lambda _: AIMessage(content=editor))
    factory.truncate_to_tokens.side_effect = lambda text, _n: text
    gen = DigestGenerator(PipelineConfig(enable_grounding_check=False), factory)
    seen = []

    async def record(_config, _models, _sources, items):
        seen.extend(items)
        return {}

    with patch("application.digest_generator.gather_evidence", record):
        await gen.generate(_ranked(), today=date(2026, 11, 21), research=FakeSources())
    assert [(it.title, it.text) for it in seen] == [("쓴 제목", "쓴 본문.")]
