from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import NamedTuple
from urllib.parse import unquote, urlparse, urlsplit

from domain.models import CollectedItem
from shared.constants import THREADS_POST_SEPARATOR, SourceType
from shared.logger import logger

# Text, not an emoji: Threads counts an emoji as its UTF-8 bytes against the 500-char cap ("▶️" is 6)
# while the renderer budgets with len(), so a full-length YouTube reply could overrun and drop.
YOUTUBE_VIEWS_LABEL = "조회"
RSS_NAME_DELIMITERS = (" - ", " — ", ": ")


_EMOJI_CATEGORIES = {"So", "Sk", "Cf"}
_VARIATION_SELECTORS = range(0xFE00, 0xFE10)


def threads_len(text: str) -> int:
    """Length as Threads counts it against its 500-character cap: an emoji (and its variation selector, joiner or
    skin-tone modifier) counts as its UTF-8 bytes ("☁️" is 6, "▶️" is 6), every other character as one. Every cap
    the renderers enforce goes through this, so a title or footer with an emoji cannot overrun a full post."""
    total = 0
    for char in text:
        emoji_part = unicodedata.category(char) in _EMOJI_CATEGORIES or ord(char) in _VARIATION_SELECTORS
        total += len(char.encode("utf-8")) if emoji_part else 1
    return total


def threads_prefix(text: str, max_len: int) -> str:
    """The longest prefix of text whose threads_len is at most max_len (a hard cut as Threads counts)."""
    total = 0
    for index, char in enumerate(text):
        total += threads_len(char)
        if total > max_len:
            return text[:index]
    return text


# The longest subject Amazon SNS accepts: it must be shorter than 100 characters.
SNS_SUBJECT_MAX_CHARS = 99


def format_alarm(
    *,
    event: str,
    status: str,
    fields: dict[str, str],
    project: str = "omnisummary",
    stage: str = "",
    correlation_id: str = "",
    timestamp: datetime | None = None,
) -> tuple[str, str]:
    """Build a ``(subject, message)`` pair in the unified alarm format:

        Subject: [<project>/<stage>] <event> — <STATUS>

        <event> <STATUS>

        Key:   Value

        — 2026-06-10 04:12:00 UTC

    ``status`` is a short uppercase state (``FAILED``/``ALERT``). ``fields`` is an
    ordered mapping; single-line values render as an aligned ``Key: Value`` block,
    multi-line values render under their own ``Key:`` header. Omit a row by leaving
    it out of the dict.

    ``project``/``stage`` come from the caller's environment: with the default project and no stage,
    a dev-stage and a prod-stage alert were byte-identical, so a second deployment alerted under the
    wrong name. ``correlation_id`` is appended as the last field — it is set on every handler
    invocation and appeared in no alert, so an operator could not get from the mail to the matching
    JSON log lines.
    """
    ts = (timestamp or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M:%S")
    subject = f"[{project}/{stage}] {event} — {status}" if stage else f"[{project}] {event} — {status}"
    if len(subject) > SNS_SUBJECT_MAX_CHARS:
        # SNS rejects a longer subject, and the alert would be lost with it.
        subject = f"{subject[: SNS_SUBJECT_MAX_CHARS - 1]}…"
    if correlation_id:
        fields = {**fields, "Correlation id": correlation_id}

    inline = {k: v for k, v in fields.items() if "\n" not in v}
    block = {k: v for k, v in fields.items() if "\n" in v}

    lines = [f"{event} {status}", ""]
    if inline:
        width = max(len(k) for k in inline)
        lines += [f"{k + ':':<{width + 1}} {v}" for k, v in inline.items()]
    for k, v in block.items():
        lines += ["", f"{k}:", v.strip("\n")]
    lines.append("")
    lines.append(f"— {ts} UTC")

    return subject, "\n".join(lines)


def countdown_intro(date_str: str, template: str, today: date, after_template: str = "") -> str:
    """The edition's countdown intro, computed in code (never the LLM) from a fixed D-day
    so it's accurate and ticks daily. Prefixed onto the lead when the digest is generated.
    Before the D-day: counts DOWN via `template` ({days} = days remaining). On/after the D-day:
    counts UP via `after_template` ({days} = days since), a self-aware nod that the prediction blew
    past. Returns "" when disabled/malformed, or after the D-day if no after_template is set."""
    if not date_str or not template:
        return ""
    try:
        target = date.fromisoformat(date_str)
    except ValueError:
        return ""
    days = (target - today).days
    # The templates are operator-editable config strings. A typo'd placeholder ({day}) or stray
    # brace would otherwise raise KeyError/ValueError mid-generation — AFTER the expensive collect/
    # rank/LLM work — and kill the whole run. Degrade to no intro instead.
    try:
        if days > 0:
            return template.format(days=days)
        if after_template:
            return after_template.format(days=-days)
    except (KeyError, IndexError, ValueError) as e:
        logger.warning("Malformed countdown template (%s); skipping intro", e)
    return ""


def place_countdown_intro(lead: str, intro: str) -> str:
    """Open the lead with the countdown gag, verbatim and idempotently."""
    if not intro or not lead:
        return lead
    return lead if lead.startswith(intro) else intro + lead


RETWEET_PREFIX = re.compile(r"^\s*RT\s+[^:]{1,60}:\s*")


def unescape_html(text: str) -> str:
    """Feeds escape titles once or twice (&amp;amp;, &amp;quot;); unescape until it settles."""
    for _ in range(3):
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped
    return text


def normalize_title(title: str) -> str:
    """Normalize a title for the aggregator's title dedup: strip HTML and a retweet's "RT name:"
    prefix (an X retweet of a post otherwise survived as a second item), lowercase, drop
    punctuation, collapse whitespace."""
    title = unescape_html(title)
    title = unicodedata.normalize("NFKC", title)
    title = re.sub(r"<[^>]+>", "", title)
    title = RETWEET_PREFIX.sub("", title)
    title = re.sub(r"[^\w\s]", "", title.lower())
    return re.sub(r"\s+", " ", title).strip()


def published_utc(item: CollectedItem) -> str:
    """With the clock time, in UTC: the date alone put an article of 06:00 on January 1 in Seoul in the old year.
    Nothing for Hacker News, whose time is when somebody posted the link, not when the page was published."""
    if not item.published_at or item.source_type is SourceType.HACKER_NEWS:
        return ""
    return item.published_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def format_collected_item(
    item: CollectedItem,
    *,
    index: int,
    max_tokens: int,
    fields: list[tuple[str, str]],
    truncate: Callable[[str, int], str],
) -> str:
    """Render a CollectedItem as a labelled `=== Item N ===` block for LLM input.

    `fields` are the leading "Label: value" lines in the caller's chosen order
    (Title, Source, Author, Score, ...); the body text (truncated to `max_tokens` via the
    caller's `truncate` callable — bound to the Bedrock CountTokens-based truncator) is appended
    last under "Text". Shared so the ranker and the digest generator stay in lockstep.
    """
    snippet = truncate(item.text, max_tokens)
    lines = [f"=== Item {index} ==="]
    lines.extend(f"{label}: {value}" for label, value in fields)
    lines.append(f"Text:\n{snippet}")
    return "\n".join(lines) + "\n"


def clean_rss_feed_name(feed_title: str, feed_url: str) -> str:
    """Derive a short, human-readable source name from an RSS feed's title/URL.

    Strips the common "Site Name - Section" / "Site Name: tagline" suffixes and the "Section | Site"
    prefix, falling
    back to the feed's hostname (without www./feeds. prefixes) when no title exists.
    """
    # "Section | Site" puts the site last ("AI News & Artificial Intelligence | TechCrunch").
    name = feed_title.strip().split(" | ")[-1]
    for delimiter in RSS_NAME_DELIMITERS:
        name = name.split(delimiter)[0]
    name = name.strip()
    if name:
        return name
    if feed_url:
        return urlparse(feed_url).netloc.removeprefix("www.").removeprefix("feeds.")
    return ""


def host_matches(url: str, domains: list[str]) -> bool:
    """Whether the URL's host is one of `domains` or a subdomain of one (`www.` ignored on both sides)."""
    try:
        host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return False
    return any(host == d or host.endswith("." + d) for d in (x.lower().removeprefix("www.") for x in domains))


def item_netloc(item: CollectedItem) -> str:
    """The item's host, normalized the way clean_rss_feed_name does it (`netloc` minus a `www.`
    prefix). Deliberately NOT a registrable-domain / public-suffix heuristic: no new dependency, and
    subdomains stay distinct origins.

    This is the LAST-RESORT identity for an item whose source-specific metadata is missing, and it is
    live-fired: DOMAIN_TO_SOURCE relabels a web-search hit or a pinned x.com URL as SourceType.X,
    whose origin is `item.author` — which those items never carry. They therefore had origin key
    None, escaped max_per_origin entirely, were skipped by pin-origin seeding, and reached the
    ranking prompt with no Origin line at all: exactly the gap the WEB branch was added to close."""
    return urlparse(item.url).netloc.removeprefix("www.")


class SourceDescriptor(NamedTuple):
    """Everything the pipeline needs to know about ONE SourceType: the per-origin diversity key, the
    plain-text origin label the ranking prompt reads, and the display tag + metrics the renderers
    show.

    ONE table instead of three if/elif chains over the same five SourceTypes (resolve_origin_key,
    format_origin_label, the digest generator's _source_tag_and_metrics), each of which ended in its
    own silent fall-through default."""

    origin_key: Callable[[CollectedItem], str]
    label: Callable[[CollectedItem], str]
    tag: Callable[[CollectedItem], str]
    metrics: Callable[[CollectedItem], str]


def _no_metrics(item: CollectedItem) -> str:
    """Most sources carry no engagement figures the renderers can show."""
    return ""


def _hacker_news_metrics(item: CollectedItem) -> str:
    points = item.metadata.get("points")
    return f"Hacker News {points:,}점" if points else ""


def _youtube_metrics(item: CollectedItem) -> str:
    views = item.metadata.get("view_count")
    return f"{YOUTUBE_VIEWS_LABEL} {views:,}" if views else ""


def _rss_name(item: CollectedItem) -> str:
    return clean_rss_feed_name(item.metadata.get("feed_title", ""), item.metadata.get("feed_url", ""))


def _first_product(item: CollectedItem) -> str:
    products = item.metadata.get("products") or []
    return str(products[0]) if products else ""


SOURCE_DESCRIPTORS: dict[SourceType, SourceDescriptor] = {
    SourceType.ANNOUNCEMENT: SourceDescriptor(
        # One vendor posts every announcement, so its host would make the whole source one origin: the
        # product is the origin, and an untagged announcement is its own.
        origin_key=lambda item: _first_product(item) or item.url,
        label=lambda item: " · ".join(filter(None, (item.metadata.get("publisher", ""), _first_product(item)))),
        tag=lambda item: item.metadata.get("publisher", ""),
        metrics=_no_metrics,
    ),
    SourceType.HACKER_NEWS: SourceDescriptor(
        # The linked page's publisher, as for WEB; the votes say how Hacker News readers took it.
        origin_key=item_netloc,
        label=lambda item: " · ".join(filter(None, (item_netloc(item), _hacker_news_metrics(item)))),
        tag=item_netloc,
        metrics=_hacker_news_metrics,
    ),
    SourceType.REDDIT: SourceDescriptor(
        origin_key=item_netloc, label=item_netloc, tag=item_netloc, metrics=_no_metrics
    ),
    SourceType.RESEARCH: SourceDescriptor(
        # One broker's note: the broker, so max_per_origin holds per house. A merged consensus item is no
        # one broker's view: its own origin per stock, so it does not crowd that day's other notes from
        # whichever broker happened to be listed first.
        origin_key=lambda item: (
            f"consensus:{item.metadata['stock']}"
            if item.metadata.get("notes")
            else item.metadata.get("broker") or item.author or ""
        ),
        label=lambda item: f"{item.author} 리서치" if item.author else "",
        # The report's date rides in the source line: the investing rules name and DATE every analyst view.
        tag=lambda item: (
            f"{item.author or '증권사'} 리서치" + (f" · {item.metadata['day'][5:]}" if item.metadata.get("day") else "")
        ),
        metrics=_no_metrics,
    ),
    SourceType.RSS: SourceDescriptor(
        # The publisher's host, as for WEB: one publisher's several feeds are one origin.
        origin_key=lambda item: item_netloc(item) or item.metadata.get("feed_url", ""),
        label=lambda item: item.metadata.get("feed_title", "") or item.metadata.get("feed_url", ""),
        tag=_rss_name,
        metrics=_no_metrics,
    ),
    SourceType.WEB: SourceDescriptor(
        origin_key=item_netloc,
        label=item_netloc,
        tag=item_netloc,
        metrics=_no_metrics,
    ),
    SourceType.X: SourceDescriptor(
        origin_key=lambda item: item.author or "",
        label=lambda item: f"@{item.author}" if item.author else "",
        tag=lambda item: f"@{item.author}" if item.author else "",
        metrics=_no_metrics,
    ),
    SourceType.YOUTUBE: SourceDescriptor(
        origin_key=lambda item: item.metadata.get("channel_url", ""),
        label=lambda item: item.metadata.get("channel_url", ""),
        # The CHANNEL, like every other source's tag names the specific origin (an
        # account, a publication, a host). This was the literal "YouTube" — the platform — so the
        # reader learned nothing, and the editor compensated by appending the speaker to the item
        # TITLE instead. `author` is the channelTitle the collector already stores; the RSS-fallback
        # path has no author, so the platform name remains the floor.
        tag=lambda item: item.author or "YouTube",
        metrics=_youtube_metrics,
    ),
}

# A SourceType with no descriptor would silently take every fall-through default at once: no origin
# key (so no max_per_origin, no pin seeding), no Origin line in the ranking prompt, and no source tag
# in the digest. Same shape as PipelineConfig's source_slots validator — fail at import, not at 19:00.
assert set(SOURCE_DESCRIPTORS) == set(SourceType), (
    f"SOURCE_DESCRIPTORS is missing an entry for {sorted(s.value for s in SourceType if s not in SOURCE_DESCRIPTORS)}"
)


def resolve_origin_key(item: CollectedItem) -> str | None:
    """Per-origin diversity key (a single channel/feed/account/site), falling back to the
    item's host when the source's own metadata is absent.

    The fallback is what makes the key TOTAL: an origin-less item slipped past `max_per_origin`
    entirely, letting one outlet — or one author-less scrape relabelled as SourceType.X — take
    several of the digest's slots."""
    return SOURCE_DESCRIPTORS[item.source_type].origin_key(item) or item_netloc(item) or None


def format_origin_label(item: CollectedItem) -> str:
    """Plain-text origin label fed to the ranking prompt, falling back to the host.

    An item with no origin line asked the prompt to judge "Source Authority" with the outlet
    withheld — a press release on a content farm and a wire-service report looked identical."""
    return SOURCE_DESCRIPTORS[item.source_type].label(item) or item_netloc(item)


def source_tag_and_metrics(item: CollectedItem) -> tuple[str, str]:
    """(source_tag, metrics) for an item: a plain source label and a ' · '-joined metric
    string. Code owns this — the LLM never writes source markup. The tag falls back to the host for
    the same reason the origin key does: an item whose source metadata is missing still has to tell
    the reader where it came from."""
    descriptor = SOURCE_DESCRIPTORS[item.source_type]
    return descriptor.tag(item) or item_netloc(item), descriptor.metrics(item)


# Sentence-ending boundaries: Korean '다.' plus the usual terminators. Splitting AFTER a boundary
# (never on a fixed stride) is what lets a post be trimmed at a clean sentence.
_SENTENCE_END = ("다.", "다!", "다?", ". ", "。", "! ", "? ", "…")
# A bare URL run: http(s) in any case, or a www. host. Public so the renderers can protect/extract
# citation URLs with the same pattern strip_markup uses. "HTTPS://" and "www." links passed the
# research citation check unseen, and a reader's client links both.
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Punctuation a URL can pick up from the prose around it (a closing paren, a sentence period, the
# '>' of an autolink). Trimmed from the right by both the URL extractor and the citation normalizer.
_URL_TRAILING_PUNCT = "').,;:!?\"]>*`\u3002\u3001\u201d\u2019\u300d\u300f\uff09\u300b\u3009\uff0c\u2026\u200b"


def _trim_url(url: str) -> str:
    """Strip prose punctuation off the end of a URL, keeping a ')' that closes a '(' inside it
    (Wikipedia 'Foo_(bar)', DOIs): a plain rstrip ate that paren and the citation no longer matched."""
    url = url.strip()
    while url and url[-1] in _URL_TRAILING_PUNCT:
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


# The Korean particles and endings prose glues to a cited URL ("...com/a에서", ".../a와의", ".../a라는"). A
# closed set, combined freely ("에서" + "의"), so a Korean path segment ("/blog/가짜발표") or the rest of a
# longer slug ("/w/인공지능" for a seen "/w/인공") is never taken for one.
_URL_PARTICLES = frozenset(
    "에서 에게 에 엔 선 의 을 를 은 는 이 가 으로 로 부터 와 과 랑 이랑 도 만 까지 처럼 보다 께 한테 "
    "이다 다 입니다 이라는 라는 이란 란 이나 나 이며 며 이고 고 인 이에요 예요 에요 요 참고 "
    "이었 였 었 라고 이라고 지만 이지만 로서 으로서 인데 이죠 죠".split()
)
_HANGUL_SYLLABLES = "".join(chr(c) for c in range(0xAC00, 0xD7A4))
# A glued particle run is a few syllables; longer Hangul is prose or a slug, never tried (and the
# decomposition would otherwise be cubic in its length).
_MAX_PARTICLE_RUN = 6


def _is_particles(suffix: str) -> bool:
    """Whether `suffix` is one or more particles from _URL_PARTICLES, end to end."""
    ends = {0}
    for i in range(1, len(suffix) + 1):
        if any(suffix[j:i] in _URL_PARTICLES for j in ends if j < i):
            ends.add(i)
    return len(suffix) in ends


def citation_key(url: str, seen: set[str]) -> str | None:
    """The seen key this cited URL stands for, or None. Korean prose glues its particle to the URL
    ("...com/a에서", "[label](url)에 따르면"), and the URL pattern cannot stop at Hangul, which a decoded
    Korean path legitimately contains, so the URL without that particle is tried too, re-trimmed of the
    punctuation it exposes. Only when a path is left: "openai.com/가짜" stripped to the bare host would
    pass on any homepage hit."""
    key = normalize_citation_url(url)
    if key in seen:
        return key
    trimmed = _trim_url(url)
    hangul = len(trimmed) - len(trimmed.rstrip(_HANGUL_SYLLABLES))
    for cut in range(1, min(hangul, _MAX_PARTICLE_RUN) + 1):
        if not _is_particles(trimmed[-cut:]):
            continue
        bare = normalize_citation_url(_trim_url(trimmed[:-cut]))
        if "/" in bare.rstrip("/") and bare in seen:
            return bare
    return None


def extract_urls(text: str) -> list[str]:
    """Every http(s) URL in `text`, in order of appearance, with Markdown links unwrapped first and
    trailing prose punctuation trimmed.

    URL_RE's `\\S+` does not stop at ')', so a Markdown link `[Label](https://ex.com/a)` would match
    with its label glued on and never equal the bare URL a tool returned. strip_markup is the
    converter that already knows this markup, so extraction goes through it rather than growing a
    second URL pattern that has to be kept in sync with it."""
    return [_trim_url(url) for url in URL_RE.findall(strip_markup(text))]


_RESULT_URL_LINE = re.compile(r"^\s*URL: (\S+)", re.MULTILINE)


def result_urls(text: str) -> list[str]:
    """The URLs a formatted search answer returned: each result's own "URL:" line only, never a URL quoted inside
    a snippet's content."""
    return _RESULT_URL_LINE.findall(text)


def normalize_citation_url(url: str) -> str:
    """Loose identity for comparing a URL a report CITES against one a tool actually returned.

    Scheme and a `www.` prefix are dropped, trailing sentence punctuation and a trailing slash are
    trimmed, and the fragment is discarded. Deliberately LENIENT: the comparison exists to refuse a
    FABRICATED citation, so it must never reject a real one the model rewrote from http to https or
    quoted inside parentheses. The query string is kept — it is what distinguishes one video or
    search result from another."""
    trimmed = _trim_url(url)
    try:
        parsed = urlparse(trimmed if "//" in trimmed else f"//{trimmed}")
    except ValueError:
        # An unbalanced "[" reads as a broken IPv6 host: no real citation, so it matches nothing.
        return f"!{trimmed}"
    if "@" in parsed.netloc or "%" in parsed.netloc:
        # A host hidden behind userinfo or an escape ("openai.com%23@evil.example") is another site
        # than the one it spells: such a URL matches nothing, so it can never pass as a seen one.
        return f"!{trimmed}"
    host = parsed.netloc.lower().removeprefix("www.")
    # Only the path and query are unescaped, so a decoded and an encoded Korean path compare equal.
    path = unquote(parsed.path).rstrip("/")
    query = f"?{unquote(parsed.query)}" if parsed.query else ""
    return f"{host}{path}{query}"


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without losing characters, breaking only AFTER a
    sentence-ending boundary (Korean '다.' / '?' / '!' or '. '). Whitespace-only tails
    are dropped. Used so a post is trimmed at a clean sentence, never mid-word.

    Channel-agnostic on purpose: the pipeline's prose budget and the Threads renderer both need it,
    and the pipeline used to reach into the renderer's private helper to get it."""
    out: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        matched = next((e for e in _SENTENCE_END if text.startswith(e, i)), None)
        if matched:
            end = i + len(matched)
            out.append(text[start:end].strip())
            start = end
            i = end
        else:
            i += 1
    if text[start:].strip():
        out.append(text[start:].strip())
    return [s for s in out if s]


def truncate_at_word(text: str, max_len: int) -> str:
    """Trim text to <=max_len (as threads_len counts) on a whitespace boundary (never mid-word); if there's no
    space in range, fall back to a hard cut. Used only when prose has no sentence boundary."""
    text = text.strip()
    if threads_len(text) <= max_len:
        return text
    window = threads_prefix(text, max_len)
    cut = window.rfind(" ")
    return (window[:cut] if cut > 0 else window).rstrip()


def strip_markup(text: str) -> str:
    """Convert Markdown to plain text (for Threads, which renders no markup, and for measuring how
    long a string really is): turn [label](url) and ![alt](url) into 'label (url)', unwrap <url>
    autolinks, drop *bold*/_italic_/`code` markers, and remove leading bullet/heading glyphs. URLs
    are protected from the marker strip — they legitimately contain '_'/'*' (arxiv, github, query
    params), so stripping those characters globally would silently break the links. Whitespace
    structure is preserved."""
    # The URL may carry balanced parentheses (Wikipedia 'Foo_(bar)', DOIs); stopping at the first ')'
    # would truncate the citation and leave a stray ')' in the prose.
    url = r"(?i:https?://)(?:[^()\s]|\([^()\s]*\))+"
    text = re.sub(rf"!?\[([^\]]*)\]\(({url})\)", lambda m: f"{m.group(1)} ({m.group(2)})".lstrip(), text)
    text = re.sub(r"<((?i:https?://)[^>\s]+)>", r"\1", text)

    # Stash URLs so the [*_`] strip below can't corrupt them, then restore verbatim.
    urls: list[str] = []

    def _stash(match: re.Match) -> str:
        urls.append(match.group(0))
        return f"\x00{len(urls) - 1}\x00"

    text = URL_RE.sub(_stash, text)
    # Strip leading bullet/heading glyphs FIRST (so a "* 항목" or "- 항목" bullet is removed as a
    # unit), THEN drop inline *bold*/_italic_/`code` markers.
    out_lines = [re.sub(r"^\s*(?:[-*•]\s+|#{1,6}\s+)", "", line) for line in text.split("\n")]
    text = re.sub(r"[*_`]", "", "\n".join(out_lines))
    return re.sub(r"\x00(\d+)\x00", lambda m: urls[int(m.group(1))], text)


def threads_meta_line(source_tag: str, metrics: str) -> str:
    """One item's provenance line exactly as a Threads post shows it.

    Shared by the renderer that writes the line and the pipeline that budgets for its length, so the
    budget can never be derived from a string the post does not actually carry."""
    return " · ".join(p.strip() for p in (source_tag, metrics) if p.strip())


def threads_item_overhead_chars(meta: str, url: str, implication_label: str = "") -> int:
    """Characters ONE item's Threads post spends on the parts CODE owns: the source line, the URL,
    and the blank-line separators between title / source / body / implication / URL. Everything left
    over is what the editor may write (title + body + implication), so the prose budget it is told
    about is derived from this — not from a hand-estimated "~120 chars in practice".

    The source line rides in parentheses ON the title line, so it costs its own length plus the
    " (" and ")" around it but adds NO separator — the post is `title (meta)` | body | implication |
    url. The implication is its own block, hence one separator more than there are separate
    code-owned blocks (title | body | implication is 2 separators even with no meta and no URL). An
    item with no implication is charged that separator anyway — a slightly smaller budget, never a
    too-large one.

    Lives beside the other post-length primitives (not in the renderer) so the pipeline can derive
    the editor's budget without importing an output channel."""
    blocks = [p for p in (url.strip(),) if p]
    inline_meta = threads_len(meta.strip()) + len(" ()") if meta.strip() else 0
    return (
        inline_meta
        + sum(threads_len(p) for p in blocks)
        + len(THREADS_POST_SEPARATOR) * (len(blocks) + 2)
        + threads_len(implication_label)
    )


def format_recent_titles(recent_titles: list[str] | None) -> str:
    """The story titles recent digests carried, so today isn't a re-run of them. The URL ledger stays
    the mechanism that actually suppresses a repeat; this is information, not a filter."""
    titles = [t.strip() for t in (recent_titles or []) if t and t.strip()]
    if not titles:
        return "(No recent digest on record.)"
    return "\n".join(f"- {t}" for t in titles)
