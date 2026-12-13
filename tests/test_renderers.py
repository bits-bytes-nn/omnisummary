import pytest

from domain.formatting import source_tag_and_metrics, strip_markup, threads_item_overhead_chars
from domain.models import CollectedItem, DigestContent, DigestItem
from domain.renderers import _fit_one_post, render_threads_posts, render_threads_research
from shared.constants import THREADS_MAX_POST_CHARS, SourceType


def _content(n_items: int = 2, lead: str = "오늘의 리드.") -> DigestContent:
    return DigestContent(
        lead=lead,
        items=[
            DigestItem(
                title=f"스토리 {i}",
                url=f"http://e.com/{i}",
                source_tag=f"src{i}",
                metrics="👍 +10" if i == 1 else "",
                body=f"본문 {i} 입니다.",
                implication=f"시사점 {i}.",
            )
            for i in range(1, n_items + 1)
        ],
    )


class TestThreadsPosts:
    def test_exactly_one_reply_per_item(self):
        root, replies = render_threads_posts(_content(3))
        assert root == "오늘의 리드.\n\n· 스토리 2\n· 스토리 3"
        assert len(replies) == 3  # one reply per item, never more
        assert "스토리 1" in replies[0] and "http://e.com/1" in replies[0]

    def test_long_lead_truncated_not_carried(self):
        # An overflowing lead is trimmed to one post; it does NOT spill into the reply chain.
        root, replies = render_threads_posts(_content(2, lead="첫 문장이다. " + "가나다라마바사 " * 100))
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert len(replies) == 2  # still one per item, no overflow replies

    def test_long_item_fits_one_post_at_sentence_boundary(self):
        # A body far over the cap must still be ONE reply, trimmed at a sentence end (not
        # mid-word), with the title and URL preserved.
        long_body = "이것은 한 문장이다. " * 80  # ~1000+ chars
        content = DigestContent(
            lead="리드.",
            items=[DigestItem(title="긴 스토리", url="http://e.com/long", body=long_body, implication="시사점이다.")],
        )
        _, replies = render_threads_posts(content)
        assert len(replies) == 1
        post = replies[0]
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert "긴 스토리" in post  # title kept
        assert "http://e.com/long" in post  # url kept and intact
        # body portion ends at a clean sentence boundary (no mid-word cut)
        body_line = [ln for ln in post.split("\n\n") if "문장" in ln][0]
        assert body_line.rstrip().endswith("다.")

    def test_source_line_never_publishes_an_emoji_shortcode(self):
        # Regression (2026-08-18, live post): metrics carried the shortcode `:arrow_forward:`, and the
        # markup strip removes `_`, so Threads published a bare ":arrowforward:". Metric emoji must
        # be real Unicode.
        from domain.formatting import YOUTUBE_VIEWS_LABEL

        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(
                    title="스토리",
                    url="http://e.com/x",
                    source_tag="YouTube",
                    metrics=f"{YOUTUBE_VIEWS_LABEL} 14,235",
                    body="본문이다.",
                )
            ],
        )
        _, replies = render_threads_posts(content)
        assert f"YouTube · {YOUTUBE_VIEWS_LABEL} 14,235" in replies[0]
        assert ":" not in replies[0].split("\n\n")[1]

    def test_reply_carries_the_source_line(self):
        # The Threads reply used to discard `source_tag`/`metrics` — a reader couldn't tell a Reddit
        # thread from an arXiv paper without opening the link.
        _, replies = render_threads_posts(_content(1))
        post = replies[0]
        assert "src1 · 👍 +10" in post
        assert "`" not in post

    def test_source_line_is_kept_even_when_the_body_must_be_trimmed(self):
        # Provenance is fixed, like the title and the URL: knowing the source is worth more than
        # one more clause of body.
        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(
                    title="스토리",
                    url="http://e.com/x",
                    source_tag="r/LocalLLaMA",
                    metrics="👍 +44",
                    body="이것은 긴 본문 문장이다. " * 40,
                    implication="핵심 시사점이다.",
                )
            ],
        )
        _, replies = render_threads_posts(content)
        assert len(replies[0]) <= THREADS_MAX_POST_CHARS
        assert "r/LocalLLaMA · 👍 +44" in replies[0]

    def test_missing_source_metadata_adds_no_blank_line(self):
        content = DigestContent(
            lead="리드.",
            items=[DigestItem(title="스토리", url="http://e.com/x", body="본문이다.", implication="시사점이다.")],
        )
        _, replies = render_threads_posts(content)
        # The implication is its OWN block: run into the body as one paragraph it read as more body,
        # so the closing beat each item lands on was invisible in the post.
        assert replies[0].split("\n\n") == ["스토리", "본문이다.", "시사점이다.", "http://e.com/x"]

    def test_all_posts_within_cap(self):
        root, replies = render_threads_posts(_content(3, lead="나" * 700))
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert all(len(r) <= THREADS_MAX_POST_CHARS for r in replies)

    def test_implication_preserved_over_body_when_trimming(self):
        # When body + implication don't both fit, body sentences are dropped first; the
        # implication (the voice line) must survive.
        long_body = "이것은 긴 본문 문장이다. " * 40  # ~600+ chars
        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(title="스토리", url="http://e.com/x", body=long_body, implication="이것이 핵심 시사점이다.")
            ],
        )
        _, replies = render_threads_posts(content)
        assert len(replies) == 1
        post = replies[0]
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert "이것이 핵심 시사점이다." in post  # implication kept even as body is trimmed away

    def test_only_the_implication_survives_when_no_body_sentence_fits(self):
        # Every body sentence is over-long on its own, so the loop empties: the implication block
        # alone is kept alongside the fixed parts (this branch had no coverage).
        body = "이것은 아주 긴 한 문장이다 " * 40 + "끝난다."
        content = DigestContent(
            lead="리드.",
            items=[DigestItem(title="스토리", url="http://e.com/x", body=body, implication="시사점이다.")],
        )
        _, replies = render_threads_posts(content)
        post = replies[0]
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert post.split("\n\n") == ["스토리", "시사점이다.", "http://e.com/x"]

    def test_body_is_word_trimmed_and_the_implication_dropped_when_neither_fits(self):
        # The implication itself overflows, so it goes and the body is word-trimmed into the room
        # that is left — never down to a bare title + URL.
        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(
                    title="스토리",
                    url="http://e.com/x",
                    body="가나다 " * 300,
                    implication="시사점 " * 200,
                )
            ],
        )
        _, replies = render_threads_posts(content)
        post = replies[0]
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert "시사점" not in post
        assert "가나다" in post and "http://e.com/x" in post

    def test_an_over_long_title_is_trimmed_as_the_last_resort(self):
        # Title + URL alone overflow: the title is word-trimmed and the URL kept intact, so the
        # reader can still reach the story.
        content = DigestContent(
            lead="리드.",
            items=[DigestItem(title="아주 긴 제목 " * 80, url="http://e.com/x", body="", implication="")],
        )
        _, replies = render_threads_posts(content)
        post = replies[0]
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert post.endswith("http://e.com/x")
        assert not post.split("\n\n")[0].endswith("아주 긴 제")  # word boundary, never mid-word

    def test_unterminated_body_word_trimmed_not_dropped(self):
        # A long body with NO sentence boundary must be word-trimmed into the post (keeping
        # title + URL), not dropped entirely down to title+URL.
        body = "가나다 " * 300  # ~1200 chars, no sentence-ending punctuation
        content = DigestContent(
            lead="리드.",
            items=[DigestItem(title="스토리", url="http://e.com/x", body=body)],
        )
        _, replies = render_threads_posts(content)
        assert len(replies) == 1
        post = replies[0]
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert "스토리" in post and "http://e.com/x" in post
        assert "가나다" in post  # body present, not dropped
        assert not post.split("\n\n")[1].endswith("가나")  # trimmed on a word boundary

    def test_unterminated_long_lead_word_trimmed_not_mid_word(self):
        root, _ = render_threads_posts(_content(1, lead="가나다라 " * 200))  # no sentence end
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert not root.endswith("가나")  # cut on a space, never mid-word

    def test_lead_trim_keeps_leading_sentences_so_the_gag_survives(self):
        gag = "AGI 등장 870일 전이다."
        lead = f"{gag} 첫 문장이다. " + "가나다라마바사 이것은 문장이다. " * 40 + "\n\n마지막 논평이다."
        root, _ = render_threads_posts(_content(1, lead=lead))
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert root.startswith(gag)

    def test_lead_trim_warns(self):
        # A trimmed lead means the editor overran its prose budget: visible, not silent.
        from unittest.mock import patch

        with patch("domain.renderers.logger") as log:
            render_threads_posts(_content(1, lead="긴 문장이다. " * 100))
        assert log.warning.called

    def test_short_lead_is_untouched(self):
        from unittest.mock import patch

        with patch("domain.renderers.logger") as log:
            root, _ = render_threads_posts(_content(1, lead="짧은 리드다.\n\nAGI 등장 870일 전이다."))
        assert root == "짧은 리드다.\n\nAGI 등장 870일 전이다."
        log.warning.assert_not_called()


class TestRootStoryIndex:
    def test_the_root_lists_the_other_stories_but_not_the_headline(self):
        root, _ = render_threads_posts(_content(5))
        lines = root.split("\n\n")[1].split("\n")
        assert lines == ["· 스토리 2", "· 스토리 3", "· 스토리 4", "· 스토리 5"]
        assert "스토리 1" not in root

    def test_titles_that_do_not_fit_drop_from_the_end_and_the_lead_is_kept(self):
        lead = "리드 문장이다. " * 53
        root, _ = render_threads_posts(_content(5, lead=lead.strip()))
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert root.startswith(lead.strip())
        assert "· 스토리 2" in root and "· 스토리 5" not in root

    def test_a_single_story_digest_has_no_list(self):
        root, _ = render_threads_posts(_content(1))
        assert root == "오늘의 리드."


class TestStripMarkup:
    def test_link_becomes_label_and_url(self):
        assert strip_markup("[엑스](https://x.com)") == "엑스 (https://x.com)"

    def test_image_link_keeps_only_the_url_when_the_alt_is_empty(self):
        assert strip_markup("![](https://x.com/a.png)") == "(https://x.com/a.png)"

    def test_bare_angle_link(self):
        assert strip_markup("<https://x.com>") == "https://x.com"

    def test_link_with_balanced_parens_in_the_url_is_kept_whole(self):
        out = strip_markup("[Foo](https://en.wikipedia.org/wiki/Foo_(bar)) 참고")
        assert out == "Foo (https://en.wikipedia.org/wiki/Foo_(bar)) 참고"

    def test_drops_bold_italic_code(self):
        assert strip_markup("**굵게** _기울임_ `코드`") == "굵게 기울임 코드"

    def test_strips_leading_bullets_and_headings(self):
        assert strip_markup("- 항목\n## 제목") == "항목\n제목"

    def test_preserves_underscores_in_linked_url(self):
        # Regression: the [*_`] strip must not corrupt URLs (arxiv/github/query params use '_').
        assert strip_markup("[논문](https://arxiv.org/abs/2_3_4)") == "논문 (https://arxiv.org/abs/2_3_4)"

    def test_preserves_underscores_in_bare_url(self):
        out = strip_markup("참고 https://github.com/a_b/c_d **굵게**")
        assert "https://github.com/a_b/c_d" in out
        assert "굵게" in out and "*" not in out


class TestThreadsResearch:
    def test_an_undelimited_report_is_one_post_trimmed_to_fit(self):
        # It is reported as trimmed, so the agent is sent back to split it with "---".
        report = "\n\n".join(["문장 하나다. " * 20 for _ in range(4)])
        render = render_threads_research(report)
        assert len(render.root) <= THREADS_MAX_POST_CHARS
        assert render.replies == [] and render.trimmed == 1

    def test_a_heading_stays_with_its_body_without_delimiters(self):
        # Packing by sentence closed a post at every blank line, so the bare 소제목 went out as the root.
        render = render_threads_research("핵심 요약\n\nOpenAI가 새 모델을 냈다.\nhttps://seen.com/a")
        assert render.root.startswith("핵심 요약") and "OpenAI가 새 모델을 냈다." in render.root
        assert render.replies == []

    def test_back_to_back_delimiters_publish_no_literal_dashes(self):
        render = render_threads_research("a\n---\n---\nb\n---\n\n---\nc")
        assert "---" not in render.root + "".join(render.replies)
        assert len(render.replies) == 2

    def test_a_closing_delimiter_is_not_published(self):
        render = render_threads_research("첫째\n\n본문1.\n---\n둘째\n\n본문2.\nhttps://seen.com/a\n---\n")
        assert render.replies[-1].endswith("https://seen.com/a")
        assert "---" not in render.root + "".join(render.replies)

    def test_a_single_overlong_line_keeps_a_citation_that_ends_in_a_paren(self):
        url = "https://en.wikipedia.org/wiki/Mamba_(deep_learning)"
        render = render_threads_research("이것은 아주 긴 문장이다 " * 40 + url)
        assert render.root.endswith(url) and len(render.root) <= THREADS_MAX_POST_CHARS

    def test_trimming_keeps_a_citation_that_ends_in_a_paren(self):
        url = "https://en.wikipedia.org/wiki/Mamba_(deep_learning)"
        report = "1/2 소제목\n\n" + "이것은 아주 긴 문장이다. " * 40 + url + "\n---\n2/2 끝."
        render = render_threads_research(report, max_posts=8)
        assert render.root.endswith(url) and len(render.root) <= THREADS_MAX_POST_CHARS

    def test_strips_markdown_for_threads(self):
        root, replies, *_ = render_threads_research("리드 **굵게** 본문이다. [링크](https://x.com) 참고하라.")
        joined = root + " " + " ".join(replies)
        assert "*" not in joined
        assert "](" not in joined
        assert "링크 (https://x.com)" in joined

    def test_reports_dropped_and_trimmed_counts(self):
        # The renderer used to drop/trim silently, so the agent reported a truncated report as
        # "Delivered the report". The counts now ride back with the render.
        report = "\n---\n".join(f"{i}/30 소제목\n\n섹션 {i} 문장이다." for i in range(30))
        render = render_threads_research(report, max_posts=8)
        assert 1 + len(render.replies) == 8
        assert render.dropped == 22
        assert render.trimmed == 0

        oversize = "1/2 소제목\n\n" + "이것은 아주 긴 문장이다. " * 60 + "\n---\n2/2 짧다."
        render = render_threads_research(oversize, max_posts=8)
        assert render.trimmed == 1
        assert render.dropped == 0

    def test_complete_render_reports_nothing_lost(self):
        render = render_threads_research("1/2 소제목\n\n본문이다.\n---\n2/2 마무리다.", max_posts=8)
        assert (render.dropped, render.trimmed) == (0, 0)
        assert 1 + len(render.replies) == 2

    def test_max_posts_caps_total_count(self):
        # A long report must not fan out past the cap (root + replies <= max_posts).
        report = "\n---\n".join(f"섹션 {i} 문장이다. " * 8 for i in range(30))
        root, replies, *_ = render_threads_research(report, max_posts=8)
        assert 1 + len(replies) <= 8

    def test_no_cap_when_max_posts_zero(self):
        report = "\n---\n".join(f"섹션 {i} 문장이다. " * 8 for i in range(30))
        _, replies, *_ = render_threads_research(report, max_posts=0)
        assert 1 + len(replies) > 8  # uncapped

    def test_oversize_sentence_word_trimmed(self):
        report = "단어 " * 400  # one giant "sentence" with no terminator, >500 chars
        root, replies, *_ = render_threads_research(report)
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert all(len(r) <= THREADS_MAX_POST_CHARS for r in replies)

    def test_short_report_single_root_no_replies(self):
        root, replies, *_ = render_threads_research("짧은 보고서다.")
        assert root == "짧은 보고서다."
        assert replies == []

    def test_agent_delimiters_define_posts(self):
        # When the agent marks boundaries with '---', each block is ONE post — number + heading +
        # body stay together, not split on the internal blank line.
        report = "1/2 첫 포스트 본문이다.\n\n부연 설명이다.\n---\n2/2 둘째 포스트 본문이다."
        root, replies, *_ = render_threads_research(report, max_posts=8)
        assert root.startswith("1/2")
        assert "부연 설명이다." in root  # stayed in the same post despite the blank line
        assert len(replies) == 1
        assert replies[0].startswith("2/2")

    def test_oversize_delimited_post_is_trimmed_to_one(self):
        # An agent-delimited post over 500 chars is TRIMMED to one post (heading kept), not fanned
        # out — so the 'N/M 소제목' line never orphans and the post count matches the agent's.
        subheading = "마스터카드의 전략"
        big = subheading + "\n\n" + "문장이다. " * 120  # >500 chars, multiple body sentences
        root, replies, *_ = render_threads_research(f"{big}\n---\n끝이다.", max_posts=8)
        assert root.startswith(f"1/2  {subheading}")  # heading stays attached to its body
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert len(replies) == 1  # exactly the agent's 2 posts → 1 root + 1 reply, no fan-out
        assert replies[0].startswith("2/2  끝이다.")
        assert all(len(r) <= THREADS_MAX_POST_CHARS for r in replies)

    def test_long_sentence_preserves_trailing_url(self):
        # Regression: an over-length sentence ending in a citation URL must keep the URL.
        long = "이것은 매우 긴 문장이다 " * 30 + "출처는 https://arxiv.org/abs/2401.00001 이다"
        root, replies, *_ = render_threads_research(long)
        joined = root + " " + " ".join(replies)
        assert "https://arxiv.org/abs/2401.00001" in joined
        assert len(root) <= THREADS_MAX_POST_CHARS

    def test_oversize_delimited_post_with_huge_heading_stays_under_cap(self):
        # Regression: a delimited post whose HEADING line alone exceeds 500 chars must still be
        # trimmed to <=500 (the heading-only-overflow branch), never returned over-cap.
        huge_heading = "가" * 600
        root, replies, *_ = render_threads_research(f"{huge_heading}\n\n짧은 본문이다.\n---\n2/2 다음이다.")
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert all(len(r) <= THREADS_MAX_POST_CHARS for r in replies)

    def test_oversize_delimited_post_keeps_trailing_citation(self):
        # The delimited oversize path (_trim_oversize_post) must preserve a citation URL that sits
        # on the LAST body sentence even as earlier sentences are kept and the post is trimmed.
        url = "https://arxiv.org/abs/2406.12345"
        body = "이것은 본문 문장이다. " * 40 + f"핵심 출처는 {url} 이다."
        root, replies, *_ = render_threads_research(f"1/2 긴 섹션\n\n{body}\n---\n2/2 짧은 마무리다.")
        assert len(root) <= THREADS_MAX_POST_CHARS
        assert url in root  # citation on the trailing sentence survives the trim

    def test_leading_delimiter_does_not_contaminate_first_post(self):
        # A "---" as the report's very first line must be stripped, not baked into the root post.
        root, replies, *_ = render_threads_research("---\n1/2 첫 포스트다.\n\n본문이다.\n---\n2/2 둘째다.")
        assert not root.startswith("---")
        assert root.startswith("1/2")
        assert len(replies) == 1

    def test_empty_report_returns_empty_root_no_replies(self):
        # An empty/whitespace report must yield ("", []) so the caller skips the Threads API
        # (an empty TEXT container 400s). Previously this returned a stray empty root.
        root, replies, *_ = render_threads_research("   \n\n  ")
        assert root == ""
        assert replies == []


class TestThreadsSourceAttribution:
    """On Threads the source tag is the ONLY thing telling a Reddit thread from an arXiv paper, and
    it read wrong for two separate reasons. Both shipped in the 2026-08-18 digest."""

    def test_the_source_rides_in_parentheses_on_the_title_line(self):
        # It was a block of its own, so a publication name was left as a bare noun phrase alone on a
        # line, indistinguishable from a stray fragment.
        post = _fit_one_post("제목이다", "Simon Willison's Weblog", "본문이다.", "시사점이다.", "http://e.com/1")
        assert post.splitlines()[0] == "제목이다 (Simon Willison's Weblog)"
        assert "\n\nSimon Willison's Weblog\n\n" not in post

    def test_a_title_with_no_source_is_not_left_with_empty_parentheses(self):
        assert _fit_one_post("제목이다", "", "본문이다.", "", "").splitlines()[0] == "제목이다"

    def test_the_youtube_tag_names_the_channel_not_the_platform(self):
        # It was the literal "YouTube" for every video, so the reader learned nothing and the editor
        # compensated by appending the speaker to the TITLE instead — the source of the em-dash in
        # "AI를 키우는 건 ... — Ryan Greenblatt". `author` is the channelTitle the collector stores.
        item = CollectedItem(
            source_type=SourceType.YOUTUBE,
            title="t",
            url="https://www.youtube.com/watch?v=x",
            author="AI Engineer",
            metadata={"view_count": 775, "channel_url": "https://youtube.com/@x"},
        )
        tag, metrics = source_tag_and_metrics(item)
        assert tag == "AI Engineer"
        assert metrics == "조회 775"

    def test_a_youtube_item_with_no_author_keeps_the_platform_as_the_floor(self):
        # The RSS-fallback collection path stores no author.
        item = CollectedItem(
            source_type=SourceType.YOUTUBE, title="t", url="https://youtu.be/x", metadata={"channel_url": "u"}
        )
        assert source_tag_and_metrics(item)[0] == "YouTube"


class TestThreadsItemOverhead:
    """The per-item prose budget the editor is told about is derived from THIS number, so it has to
    match what the assembled post really spends on the parts code owns."""

    @pytest.mark.parametrize("source_tag, metrics", [("src1", "👍 +10"), ("", "")])
    def test_matches_the_real_assembly(self, source_tag, metrics):
        # An item whose title+body+implication exactly fill the derived budget must not be trimmed,
        # with a source line and without one (no parentheses on the title then).
        meta = " · ".join(p for p in (source_tag, metrics) if p)
        url = "http://e.com/1"
        budget = THREADS_MAX_POST_CHARS - threads_item_overhead_chars(meta, url)
        title, implication = "제목", "시사점이다."
        body = "가" * (budget - len(title) - len(implication))
        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(
                    title=title, url=url, source_tag=source_tag, metrics=metrics, body=body, implication=implication
                )
            ],
        )
        _, replies = render_threads_posts(content)
        from domain.formatting import threads_len

        # Measured as Threads counts it: the 👍 in the metrics costs its UTF-8 bytes.
        assert threads_len(replies[0]) == THREADS_MAX_POST_CHARS
        assert body in replies[0] and implication in replies[0]

    def test_trimmed_items_are_reported_by_count(self):
        from unittest.mock import patch

        # Counts only, never the text: a trimmed item means the prose budget was overrun.
        content = DigestContent(
            lead="리드.",
            items=[
                DigestItem(title="스토리", url="http://e.com/x", body="긴 본문이다. " * 80, implication="시사점이다."),
                DigestItem(title="짧은 스토리", url="http://e.com/y", body="짧다.", implication="끝."),
            ],
        )
        with patch("domain.renderers.logger") as log:
            render_threads_posts(content)
        args = log.warning.call_args.args
        assert args[1] == 1 and args[2] == 2
        assert not any("긴 본문이다" in str(a) for a in args)

    def test_nothing_reported_when_everything_fits(self):
        from unittest.mock import patch

        with patch("domain.renderers.logger") as log:
            render_threads_posts(_content(3))
        log.warning.assert_not_called()


class TestThreadsResearchNumbering:
    """The renderer owns the "N/M" index and derives it from the post count AFTER the max_posts cap: a
    capped report numbered by the model went out as "1/8 ... 6/8" and told readers posts were missing."""

    def _report(self, count: int) -> str:
        return "\n---\n".join(f"소제목 {i}\n\n본문 {i}이다." for i in range(1, count + 1))

    def test_a_capped_report_is_renumbered_to_what_ships(self):
        root, replies, dropped, _ = render_threads_research(self._report(8), max_posts=3)
        assert dropped == 5
        assert root.startswith("1/3  소제목 1")
        assert [r.split("\n", 1)[0] for r in replies] == ["2/3  소제목 2", "3/3  소제목 3"]

    def test_an_uncapped_report_keeps_its_own_count(self):
        root, replies, dropped, _ = render_threads_research(self._report(3), max_posts=10)
        assert dropped == 0
        assert root.startswith("1/3  소제목 1")
        assert replies[-1].startswith("3/3  소제목 3")

    def test_numbered_posts_stay_within_the_channel_cap(self):
        # The index is added BEFORE the oversize trim, so it can never push a post past 500 chars.
        report = "\n---\n".join(f"소제목 {i}\n\n" + "문장이다. " * 90 for i in range(1, 4))
        root, replies, *_ = render_threads_research(report, max_posts=10)
        assert all(len(post) <= 500 for post in [root, *replies])
        assert root.startswith("1/3  소제목 1")


class TestThreadsItemFit:
    def test_body_sentences_go_from_the_end_and_the_first_one_stays(self):
        from domain.renderers import _fit_one_post

        body = "첫 문장은 핵심이다. " + " ".join(f"덧붙인 문장 {i}번이다." for i in range(60))
        post = _fit_one_post("제목", "src", body, "시사점이다.", "https://e.com/x")
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert "첫 문장은 핵심이다." in post and "덧붙인 문장 59번이다." not in post

    def test_a_hard_cut_body_still_ends_with_the_whole_url(self):
        # With no word boundary the body is cut exactly to the room; a room that forgot the separator
        # overran 500 by two, and the publisher's own cut then chopped the link's last characters.
        from domain.renderers import _fit_one_post

        url = "https://e.com/a-long-path-that-must-survive"
        post = _fit_one_post("제목", "src", "가" * 1000, "시" * 600, url)
        assert len(post) <= THREADS_MAX_POST_CHARS
        assert post.endswith(url)


def test_a_body_that_fits_ships_as_the_editor_wrote_it():
    # Re-joining split sentences respaced quotes and parentheses and dropped the paragraph break.
    body = '그는 "이건 끝났다."라고 말했다. (출시는 다음 달이다.)\n\n둘째 문단이다.'
    post = _fit_one_post("제목", "블로그", body, "시사점이다.", "https://e.com/a")
    assert body in post


class TestNoPostEverExceedsTheCap:
    """A seeded property check over the whole renderer: two mutated length calculations each produced
    hundreds of over-cap posts while every example-based test still passed."""

    @staticmethod
    def _text(rng, n):
        words = ["모델", "에이전트가", "벤치마크", "Anthropic", "추론", "비용이", "줄었다.", "공개했다.", "x" * 30]
        return " ".join(rng.choice(words) for _ in range(n))

    def test_digest_posts(self):
        import random

        from domain.models import DigestContent, DigestItem
        from shared import THREADS_MAX_POST_CHARS

        rng = random.Random(7)
        for _ in range(300):
            items = [
                DigestItem(
                    title=self._text(rng, rng.randint(1, 40)),
                    url="https://example.com/" + "p" * rng.randint(1, 400),
                    body=self._text(rng, rng.randint(1, 120)),
                    implication=self._text(rng, rng.randint(0, 30)),
                    source_tag=self._text(rng, rng.randint(0, 4)),
                )
                for _ in range(rng.randint(1, 5))
            ]
            root, replies = render_threads_posts(DigestContent(lead=self._text(rng, rng.randint(1, 150)), items=items))
            assert all(len(post) <= THREADS_MAX_POST_CHARS for post in [root, *replies])

    def test_research_posts(self):
        import random

        from domain.renderers import render_threads_research
        from shared import THREADS_MAX_POST_CHARS

        rng = random.Random(11)
        for _ in range(300):
            posts = [
                f"{self._text(rng, rng.randint(1, 30))}\n\n{self._text(rng, rng.randint(1, 160))}\n"
                + ("https://example.com/" + "q" * rng.randint(1, 300) if rng.random() < 0.6 else "")
                for _ in range(rng.randint(1, 12))
            ]
            render = render_threads_research("\n---\n".join(posts), max_posts=10)
            assert all(len(post) <= THREADS_MAX_POST_CHARS for post in [render[0], *render[1]])


def test_the_implication_label_opens_each_remark_and_is_counted_in_the_budget():
    from domain.formatting import threads_item_overhead_chars
    from domain.models import DigestContent, DigestItem
    from domain.renderers import render_threads_posts

    content = DigestContent(
        lead="리드.", items=[DigestItem(title="T", url="https://e.com/a", body="본문.", implication="근거로 본 판단.")]
    )
    _, replies = render_threads_posts(content, implication_label="내 생각: ")
    assert "\n\n내 생각: 근거로 본 판단.\n\n" in replies[0]
    assert threads_item_overhead_chars("m", "u", "내 생각: ") == threads_item_overhead_chars("m", "u") + len(
        "내 생각: "
    )


def test_a_remark_that_already_carries_the_label_is_not_labelled_twice():
    from domain.models import DigestContent, DigestItem
    from domain.renderers import render_threads_posts

    content = DigestContent(
        lead="리드.", items=[DigestItem(title="T", url="https://e.com/a", body="본문.", implication="내 생각: 판단.")]
    )
    _, replies = render_threads_posts(content, implication_label="내 생각: ")
    assert replies[0].count("내 생각:") == 1 and "내 생각: 판단." in replies[0]


def test_the_label_opens_the_closing_remark_before_the_cited_finding():
    from domain.models import DigestContent, DigestItem
    from domain.renderers import render_threads_posts

    item = DigestItem(
        title="T", url="https://e.com/a", body="본문.", evidence="리터는 19%를 셌다.", implication="평범한 출발이다."
    )
    _, replies = render_threads_posts(DigestContent(lead="리드.", items=[item]), implication_label="내 생각: ")
    assert "\n\n내 생각: 리터는 19%를 셌다. 평범한 출발이다.\n\n" in replies[0]


def test_a_label_copied_into_either_part_appears_once_before_the_cited_finding():
    from domain.models import DigestContent, DigestItem
    from domain.renderers import render_threads_posts

    for evidence, implication in (
        ("내 생각: 근거.", "판단."),
        ("근거.", "내 생각: 판단."),
        ("내 생각: 근거.", "내 생각: 판단."),
    ):
        item = DigestItem(title="T", url="https://e.com/a", body="본문.", evidence=evidence, implication=implication)
        _, replies = render_threads_posts(DigestContent(lead="리드.", items=[item]), implication_label="내 생각: ")
        assert replies[0].count("내 생각:") == 1
        assert "\n\n내 생각: 근거. 판단.\n\n" in replies[0]


def test_a_cited_finding_without_a_view_still_carries_the_label():
    from domain.models import DigestContent, DigestItem
    from domain.renderers import render_threads_posts

    item = DigestItem(title="T", url="https://e.com/a", body="본문.", evidence="근거.", implication="")
    _, replies = render_threads_posts(DigestContent(lead="리드.", items=[item]), implication_label="내 생각: ")
    assert "\n\n내 생각: 근거.\n\n" in replies[0]


def test_the_root_title_opens_the_root_with_the_covered_dates():
    from datetime import date

    from domain.renderers import root_title

    title = root_title("AWS AI/ML 새소식 ({start}~{end})", date(2026, 12, 18), 7)
    assert title == "AWS AI/ML 새소식 (12/12~12/18)"
    root, _ = render_threads_posts(_content(3, lead="리드. " * 200), title=title)
    assert root.startswith("AWS AI/ML 새소식 (12/12~12/18)\n\n리드.")
    assert len(root) <= THREADS_MAX_POST_CHARS


def test_no_title_template_leaves_the_root_unchanged():
    from datetime import date

    from domain.renderers import root_title

    assert root_title("", date(2026, 12, 18), 1) == ""
    assert render_threads_posts(_content(3), title="")[0] == render_threads_posts(_content(3))[0]


def test_the_aws_template_title_carries_its_marker_and_dates():
    from datetime import date
    from pathlib import Path

    from domain.renderers import root_title
    from shared import Config

    template = Path(__file__).resolve().parent.parent / "config" / "aws-template.yaml"
    config = Config.from_yaml(str(template))
    title = root_title(config.pipeline.threads_root_title, date(2026, 12, 18), 7)
    assert title == "☁️ AWS AI/ML 새소식 (12/12~12/18)"


def test_threads_counts_an_emoji_as_its_utf8_bytes_and_hangul_as_one():
    from domain.formatting import threads_len

    assert threads_len("☁️") == 6
    assert threads_len("▶️ 조회") == 9
    assert threads_len("AWS AI/ML 새소식") == len("AWS AI/ML 새소식")


def test_an_emoji_title_root_stays_inside_the_cap_threads_counts():
    """☁️ is 2 characters to len() but 6 to Threads: a root packed to the cap by len() would be refused."""
    from datetime import date

    from domain.formatting import threads_len
    from domain.models import DigestContent, DigestItem
    from domain.renderers import render_threads_posts

    items = [DigestItem(title=f"기사 제목 {i} " + "가" * 40, body="본문.", url=f"https://e.com/{i}") for i in range(12)]
    content = DigestContent(lead="리드 문장이다. " * 20, items=items)
    from domain.renderers import root_title

    title = root_title("☁️ AWS AI/ML 새소식 ({start}~{end})", date(2026, 12, 18), 7)
    root, _ = render_threads_posts(content, title=title)
    assert root.startswith("☁️ AWS AI/ML 새소식 (12/12~12/18)")
    assert threads_len(root) <= 500


def test_every_hard_trim_counts_as_threads_does():
    """A word-less overflow fell back to len(): an emoji-heavy string cut to 500 len() was over 500 to Threads."""
    from domain.formatting import threads_len, threads_prefix, truncate_at_word
    from domain.renderers import _trim_long_sentence

    emoji_run = "☁️" * 300
    assert threads_len(threads_prefix(emoji_run, 500)) <= 500
    assert threads_len(truncate_at_word(emoji_run, 500)) <= 500
    assert threads_len(truncate_at_word("☁️ 단어 " * 120, 500)) <= 500
    worded = _trim_long_sentence("☁️ 클라우드 " * 80 + "(https://e.com/a)", 200)
    assert threads_len(worded) <= 200 and worded.endswith("https://e.com/a")


async def test_the_threads_backstop_caps_by_threads_length():
    from unittest.mock import AsyncMock, patch

    from adapters import threads
    from domain.formatting import threads_len

    create = AsyncMock(return_value="c1")
    with (
        patch.object(threads, "_create_container", create),
        patch.object(threads, "_await_container", AsyncMock()),
        patch.object(threads, "_publish_container", AsyncMock(return_value="p1")),
    ):
        await threads._publish_post(None, "u", "t", text="☁️" * 300)
    assert threads_len(create.call_args.kwargs["text"]) <= 500
