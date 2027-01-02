import pytest

from domain.formatting import format_collected_item, format_origin_label, resolve_origin_key
from domain.models import CollectedItem
from shared.constants import SourceType


def _item(text: str = "body text") -> CollectedItem:
    return CollectedItem(
        item_id="id1",
        source_type=SourceType.RSS,
        title="A Title",
        url="http://example.com",
        text=text,
        author="Alice",
    )


# The caller supplies the truncator (bound to the Bedrock CountTokens-based one in prod);
# tests use a word-cap stand-in so they stay offline.
def _truncate(text: str, max_tokens: int) -> str:
    words = text.split()
    return " ".join(words[:max_tokens]) if len(words) > max_tokens else text


class TestFormatCollectedItem:
    def test_renders_header_fields_and_text(self):
        out = format_collected_item(
            _item(),
            index=2,
            max_tokens=1000,
            fields=[("Title", "A Title"), ("Source", "rss")],
            truncate=_truncate,
        )
        assert out.startswith("=== Item 2 ===\n")
        assert "Title: A Title\n" in out
        assert "Source: rss\n" in out
        assert out.endswith("Text:\nbody text\n")

    def test_truncates_body_with_supplied_callable(self):
        out = format_collected_item(_item("word " * 500), index=1, max_tokens=10, fields=[], truncate=_truncate)
        body = out.split("Text:\n", 1)[1]
        assert len(body.split()) <= 10


def _sourced(source: SourceType, *, url: str = "http://example.com/a", **fields) -> CollectedItem:
    return CollectedItem(
        item_id="id",
        source_type=source,
        title="t",
        url=url,
        author=fields.pop("author", None),
        metadata=fields,
    )


class TestResolveOriginKey:
    def test_web_origin_is_the_host(self):
        # Web items carry no channel/feed metadata; without a host key they slipped past the
        # per-origin diversity cap entirely.
        assert resolve_origin_key(_sourced(SourceType.WEB, url="https://techcrunch.com/a/b")) == "techcrunch.com"

    def test_web_origin_drops_www_prefix(self):
        # Same normalization the RSS feed-name helper uses, so www/non-www are ONE origin.
        assert resolve_origin_key(_sourced(SourceType.WEB, url="https://www.wired.com/x")) == "wired.com"

    def test_web_subdomains_stay_distinct(self):
        # Deliberately NOT a registrable-domain (public-suffix) heuristic.
        assert resolve_origin_key(_sourced(SourceType.WEB, url="https://ai.googleblog.com/p")) == "ai.googleblog.com"
        assert resolve_origin_key(_sourced(SourceType.WEB, url="https://blog.google/p")) == "blog.google"

    def test_web_origin_none_without_host(self):
        assert resolve_origin_key(_sourced(SourceType.WEB, url="notaurl")) is None

    def test_other_sources_unchanged(self):
        assert resolve_origin_key(_sourced(SourceType.YOUTUBE, channel_url="c")) == "c"
        assert resolve_origin_key(_sourced(SourceType.HACKER_NEWS, url="https://a.com/p")) == "a.com"
        assert resolve_origin_key(_sourced(SourceType.X, author="karpathy")) == "karpathy"

    def test_rss_origin_is_the_publisher_host_not_the_feed(self):
        news = _sourced(
            SourceType.RSS, url="https://news.einfomax.co.kr/a", feed_url="https://news.einfomax.co.kr/rss/S1N2.xml"
        )
        bonds = _sourced(
            SourceType.RSS, url="https://news.einfomax.co.kr/b", feed_url="https://news.einfomax.co.kr/rss/S1N9.xml"
        )
        assert resolve_origin_key(news) == resolve_origin_key(bonds) == "news.einfomax.co.kr"

    def test_an_rss_item_without_a_host_falls_back_to_its_feed(self):
        assert resolve_origin_key(_sourced(SourceType.RSS, url="notaurl", feed_url="f")) == "f"

    def test_missing_source_metadata_falls_back_to_the_host(self):
        # An origin-less item escaped max_per_origin entirely, was skipped by pin-origin seeding, and
        # reached the ranking prompt with no Origin line. Live-fired: DOMAIN_TO_SOURCE relabels a
        # web-search hit or a pinned x.com URL as SourceType.X, whose origin is item.author — which
        # those items never carry.
        assert resolve_origin_key(_sourced(SourceType.X, url="https://x.com/a/status/1")) == "x.com"
        assert resolve_origin_key(_sourced(SourceType.RSS, url="https://blog.example/p")) == "blog.example"

    def test_no_origin_only_when_there_is_no_host_either(self):
        assert resolve_origin_key(_sourced(SourceType.RSS, url="notaurl")) is None


class TestFormatOriginLabel:
    """The ranking prompt judges "Source Authority" from this line. Web-search items had none, so
    the outlet was withheld from the one criterion that needs it."""

    def test_web_label_is_the_host(self):
        assert format_origin_label(_sourced(SourceType.WEB, url="https://techcrunch.com/a/b")) == "techcrunch.com"

    def test_web_label_drops_www_and_keeps_subdomains(self):
        # Mirrors resolve_origin_key exactly: netloc minus 'www.', no public-suffix folding.
        assert format_origin_label(_sourced(SourceType.WEB, url="https://www.wired.com/x")) == "wired.com"
        assert format_origin_label(_sourced(SourceType.WEB, url="https://ai.googleblog.com/p")) == "ai.googleblog.com"

    def test_web_label_empty_without_a_host(self):
        assert format_origin_label(_sourced(SourceType.WEB, url="notaurl")) == ""

    def test_other_sources_unchanged(self):
        voted = _sourced(SourceType.HACKER_NEWS, url="https://a.com/p", points=250)
        assert format_origin_label(voted) == "a.com · Hacker News 250점"
        assert format_origin_label(_sourced(SourceType.YOUTUBE, channel_url="c")) == "c"
        assert format_origin_label(_sourced(SourceType.X, author="karpathy")) == "@karpathy"
        assert format_origin_label(_sourced(SourceType.RSS, feed_title="The Verge")) == "The Verge"

    def test_a_missing_label_falls_back_to_the_host(self):
        # Otherwise the prompt judges "Source Authority" with the outlet withheld.
        assert format_origin_label(_sourced(SourceType.X, url="https://x.com/a/status/1")) == "x.com"


class TestSourceDescriptorRegistry:
    """One table keyed by SourceType replaces three if/elif chains over the same five types
    (resolve_origin_key, format_origin_label, the digest generator's tag/metrics), each of which ended
    in its own silent fall-through default — so only one of them was ever fixed at a time."""

    def test_every_source_type_has_a_descriptor(self):
        from domain.formatting import SOURCE_DESCRIPTORS

        assert set(SOURCE_DESCRIPTORS) == set(SourceType)

    def test_the_tag_falls_back_to_the_host(self):
        from domain.formatting import source_tag_and_metrics

        tag, metrics = source_tag_and_metrics(_sourced(SourceType.X, url="https://x.com/a/status/1"))
        assert tag == "x.com"
        assert metrics == ""

    def test_only_youtube_and_hacker_news_carry_metrics(self):
        from domain.formatting import source_tag_and_metrics

        _, views = source_tag_and_metrics(_sourced(SourceType.YOUTUBE, view_count=12345))
        assert "12,345" in views
        assert source_tag_and_metrics(_sourced(SourceType.HACKER_NEWS, points=250))[1] == "Hacker News 250점"
        assert source_tag_and_metrics(_sourced(SourceType.WEB, url="https://a.com/p"))[1] == ""


class TestPublicPackageBoundaries:
    """`shared` once exported UNDERSCORE names as its cross-package contract, and the post cap had
    several copies. The layer boundaries themselves are import contracts ([tool.importlinter])."""

    def test_shared_exports_no_underscore_names(self):
        import shared

        assert not [name for name in shared.__all__ if name.startswith("_")]

    def test_the_threads_post_cap_has_one_definition(self):
        from adapters import threads as threads_handler
        from application import digest_generator
        from domain import renderers
        from shared.constants import THREADS_MAX_POST_CHARS

        assert renderers.THREADS_MAX_POST_CHARS is THREADS_MAX_POST_CHARS
        assert threads_handler.THREADS_MAX_POST_CHARS is THREADS_MAX_POST_CHARS
        assert digest_generator.THREADS_MAX_POST_CHARS is THREADS_MAX_POST_CHARS


class TestExtractUrls:
    """URL_RE's `\\S+` does not stop at ')', so the raw pattern could read a Markdown link's URL with
    the closing paren glued on. extract_urls unwraps the markup first, through the converter that
    already knows it."""

    def test_a_markdown_link_with_a_label_yields_the_bare_url(self):
        from domain.formatting import extract_urls

        assert extract_urls("근거: [Real Example](https://real.example/a)") == ["https://real.example/a"]

    def test_a_url_with_balanced_parens_keeps_them(self):
        from domain.formatting import extract_urls

        assert extract_urls("[Foo](https://en.wikipedia.org/wiki/Foo_(bar))") == [
            "https://en.wikipedia.org/wiki/Foo_(bar)"
        ]

    def test_an_angle_wrapped_url_yields_the_bare_url(self):
        from domain.formatting import extract_urls

        assert extract_urls("출처 <https://ex.example/p>") == ["https://ex.example/p"]

    def test_prose_punctuation_is_trimmed_and_order_preserved(self):
        from domain.formatting import extract_urls

        text = "본문 (https://a.example/1). 그리고 https://b.example/2, 끝."
        assert extract_urls(text) == ["https://a.example/1", "https://b.example/2"]

    def test_a_markdown_link_and_the_bare_url_normalize_to_the_same_identity(self):
        from domain.formatting import extract_urls, normalize_citation_url

        surfaced = normalize_citation_url("http://www.real.example/a/")
        (cited,) = extract_urls("[Real Example](https://real.example/a)")
        assert normalize_citation_url(cited) == surfaced


class TestFormatAlarm:
    """The subject is what an operator sees first, and it used to carry a hardcoded project with no
    stage — so a dev alert and a prod alert were byte-identical."""

    @staticmethod
    def _alarm(**kwargs):
        from domain.formatting import format_alarm

        base = {"event": "Source Health", "status": "ALERT", "fields": {"Failed sources": "reddit"}}
        base.update(kwargs)
        return format_alarm(**base)

    def test_subject_defaults_to_the_family_format(self):
        subject, _ = self._alarm()
        assert subject == "[omnisummary] Source Health — ALERT"

    def test_stage_is_named_in_the_subject(self):
        subject, _ = self._alarm(project="omnisummary", stage="prod")
        assert subject == "[omnisummary/prod] Source Health — ALERT"

    def test_a_subject_over_the_sns_limit_is_cut_not_rejected(self):
        from domain.formatting import SNS_SUBJECT_MAX_CHARS, format_alarm

        event = "Source Health (" + ", ".join(f"source_{n}" for n in range(20)) + ")"
        subject, _ = format_alarm(event=event, status="ALERT", fields={}, stage="dev/invest")
        assert len(subject) == SNS_SUBJECT_MAX_CHARS < 100 and subject.endswith("…")

    def test_correlation_id_is_the_last_field(self):
        _, message = self._alarm(correlation_id="abc123def456")
        lines = [line for line in message.splitlines() if line.strip()]
        assert lines[-2].startswith("Correlation id:")  # the timestamp footer is last
        assert "abc123def456" in message

    def test_no_correlation_row_when_there_is_no_id(self):
        _, message = self._alarm()
        assert "Correlation id" not in message

    def test_multi_line_fields_still_render_as_blocks_after_the_id(self):
        _, message = self._alarm(fields={"Report": "line1\nline2"}, correlation_id="cid")
        assert "Report:" in message and "line1" in message
        assert "Correlation id: cid" in message


class TestCleanRssFeedName:
    @pytest.mark.parametrize(
        ("feed_title", "expected"),
        [
            # The tag counts against the post budget; the stored pools carried these.
            ("AI News & Artificial Intelligence | TechCrunch", "TechCrunch"),
            ("The Next Platform: In-depth coverage of high end computing", "The Next Platform"),
            ("매일경제 : 증권", "매일경제"),
            ("연합인포맥스 - 해외주식", "연합인포맥스"),
            ("Latitude Media — Energy", "Latitude Media"),
            ("Simon Willison's Weblog", "Simon Willison's Weblog"),
            ("", "example.com"),
        ],
    )
    def test_keeps_the_site_name(self, feed_title, expected):
        from domain.formatting import clean_rss_feed_name

        assert clean_rss_feed_name(feed_title, "https://www.example.com/feed") == expected


class TestHostMatches:
    def test_a_domain_matches_itself_and_its_subdomains_not_a_lookalike(self):
        from domain.formatting import host_matches

        assert host_matches("https://www.Example.com/a", ["example.com"])
        assert host_matches("https://news.example.com/a", ["www.example.com"])
        assert not host_matches("https://notexample.com/a", ["example.com"])
        assert not host_matches("https://[broken/a", ["example.com"])
