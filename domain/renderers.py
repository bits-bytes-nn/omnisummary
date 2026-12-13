from __future__ import annotations

import re
from datetime import date, timedelta
from typing import NamedTuple

from domain.formatting import (
    URL_RE,
    _trim_url,
    split_sentences,
    strip_markup,
    threads_len,
    threads_meta_line,
    threads_prefix,
    truncate_at_word,
)
from domain.models import DigestContent
from shared import THREADS_MAX_POST_CHARS, THREADS_POST_SEPARATOR, logger

# Marks each of the other stories' titles in the root post.
STORY_INDEX_BULLET = "· "

__all__ = [
    "render_threads_posts",
    "root_title",
    "render_threads_research",
    "research_post_budget",
]


def _fit_one_post(
    title: str, meta: str, body: str, implication: str, url: str, max_len: int = THREADS_MAX_POST_CHARS
) -> str:
    """Build ONE Threads post for an item that fits within max_len. Title, the source line and the
    URL are always kept; the implication (the voice line) is preserved over body — body sentences
    are dropped from the end first, and the implication only goes if the fixed parts still overflow.
    Nothing is cut mid-sentence and the link is never split. Each item maps to exactly one reply.

    `meta` is the "r/LocalLLaMA · 조회 775" provenance line the pipeline already computes. Without
    it a reader could not tell a Reddit thread from an arXiv paper without opening the link, so it
    is treated as fixed: knowing the source is worth more than one more clause of body.

    It rides in PARENTHESES on the title line rather than as a block of its own: on its own line a
    publication name ("Simon Willison's Weblog") read like a stray fragment. Parentheses are a
    self-evident attribution marker in Korean, they work for all five source shapes without a label
    word, and merging the two blocks saves a separator."""
    titled = f"{title.strip()} ({meta.strip()})" if title.strip() and meta.strip() else (title.strip() or meta.strip())
    fixed = [titled] if titled else []
    tail = [url.strip()] if url.strip() else []
    impl = implication.strip()

    def assemble(prose: str, *, keep_impl: bool = True) -> str:
        # The implication is its OWN block, not the body's last sentence: it is the voice line the
        # item closes on, and run into the body as one paragraph it read as more body — the beat
        # that makes each item land was invisible in the post.
        blocks = list(fixed)
        if prose:
            blocks.append(prose)
        if keep_impl and impl:
            blocks.append(impl)
        return THREADS_POST_SEPARATOR.join(blocks + tail)

    # The body as the editor wrote it whenever it fits: re-joining its sentences respaces quotes and
    # parentheses and drops its paragraph breaks.
    if threads_len(whole := assemble(body.strip())) <= max_len:
        return whole
    body_sents = split_sentences(body)
    # Drop body sentences from the end while keeping the implication block.
    while body_sents:
        candidate = assemble(" ".join(body_sents))
        if threads_len(candidate) <= max_len:
            return candidate
        body_sents.pop()
    # No body sentence fits alongside the implication. Keep the implication alone if it fits.
    if impl and threads_len(assemble("")) <= max_len:
        return assemble("")

    # Even the implication won't fit. Word-trim the body into the remaining room (never drop
    # it to bare title+URL), or word-trim the title if title+URL alone overflow.
    bare = assemble("", keep_impl=False)
    room = max_len - threads_len(bare) - threads_len(THREADS_POST_SEPARATOR)
    if room > 0 and body.strip():
        return assemble(truncate_at_word(body, room), keep_impl=False)
    if threads_len(bare) <= max_len:
        return bare
    room = max_len - (threads_len(url.strip()) + threads_len(THREADS_POST_SEPARATOR) if url.strip() else 0)
    return THREADS_POST_SEPARATOR.join([p for p in (truncate_at_word(title, max(0, room)), url.strip()) if p])


def _fit_lead(lead: str, cap: int = THREADS_MAX_POST_CHARS) -> str:
    """Fit the root text (the digest lead) into one Threads post, keeping whole sentences from the
    front, so the countdown gag that opens it survives. Logged at WARNING because a trimmed lead
    means the editor's prose budget was overrun."""
    if threads_len(lead) <= cap:
        return lead
    logger.warning("Threads lead is %d chars (cap %d); trimming prose", threads_len(lead), cap)
    return _pack_sentences(lead, cap)


def _pack_sentences(text: str, max_len: int) -> str:
    """Keep whole leading sentences up to max_len; word-trim when even the first one overflows."""
    kept = split_sentences(text)
    while kept and threads_len(" ".join(kept)) > max_len:
        kept.pop()
    return " ".join(kept) if kept else truncate_at_word(text, max_len)


def _with_story_index(lead: str, titles: list[str], cap: int = THREADS_MAX_POST_CHARS) -> str:
    """The root text with the day's other story titles listed under the lead. The story replies are
    read by 2-5% of the root's viewers, so without this a feed reader never learned what else the
    digest carried. Titles that do not fit the cap are dropped from the end; the lead itself is never
    trimmed for the list."""
    lines = [f"{STORY_INDEX_BULLET}{title.strip()}" for title in titles if title.strip()]
    for kept in range(len(lines), 0, -1):
        root = THREADS_POST_SEPARATOR.join((lead, "\n".join(lines[:kept])))
        if threads_len(root) <= cap:
            if kept < len(lines):
                logger.info("Threads root lists %d of %d other stories (cap %d)", kept, len(lines), cap)
            return root
    return lead


def footer_overhead(footer: str) -> int:
    """Characters a code-owned footer takes from the post it closes."""
    return threads_len(THREADS_POST_SEPARATOR) + threads_len(footer.strip()) if footer.strip() else 0


def root_title(template: str, digest_date: date, days_covered: int) -> str:
    """The root's first line from the edition's `threads_root_title`: {start} and {end} are the first and last
    dates the run covers, as M/D ("12/12~12/18" for a weekly run on 12/18)."""
    if not template.strip():
        return ""
    start = digest_date - timedelta(days=max(days_covered, 1) - 1)
    return (
        template.strip()
        .replace("{start}", f"{start.month}/{start.day}")
        .replace("{end}", f"{digest_date.month}/{digest_date.day}")
    )


def render_threads_posts(
    content: DigestContent,
    footer: str = "",
    implication_label: str = "",
    title: str = "",
    source_line: bool = True,
) -> tuple[str, list[str]]:
    """Render DigestContent for Threads: a root text (the lead, then the other stories' titles, then the
    edition's footer, e.g. the investing edition's disclaimer) and a reply chain with EXACTLY ONE reply per
    item (title + source line + body + implication + URL). Each reply is trimmed to fit Threads' 500-char
    cap at a clean sentence boundary — never mid-word — keeping the title, the source line and the URL.
    No markup (Threads renders none). The footer is never trimmed: the lead and the list make room."""
    # The title opens the root and the footer closes it; neither is trimmed, so the lead and the list make room.
    cap = THREADS_MAX_POST_CHARS - footer_overhead(footer) - footer_overhead(title)
    lead = _with_story_index(_fit_lead(content.lead.strip(), cap), [item.title for item in content.items[1:]], cap)
    if title.strip():
        lead = THREADS_POST_SEPARATOR.join((title.strip(), lead))
    if footer.strip():
        lead = THREADS_POST_SEPARATOR.join((lead, footer.strip()))
    replies: list[str] = []
    trimmed = 0
    for item in content.items:
        # An edition whose stories all share one source (AWS What's New) drops the line: it tells the reader nothing.
        meta = _item_meta(item) if source_line else ""
        # The label opens the whole closing remark, the cited finding included: it marks where the post leaves
        # the story's own text (owner's call 2026-11-29). A part that already carries the code-owned label (a
        # model can copy it) is not labelled twice.
        parts = (_without_label(part, implication_label) for part in (item.evidence, item.implication))
        closing = " ".join(part for part in parts if part)
        implication = f"{implication_label}{closing}" if closing else ""
        post = _fit_one_post(item.title, meta, item.body, implication, item.url if item.show_link else "")
        replies.append(post)
        # _fit_one_post ships the prose as written whenever it fits, so a missing piece was trimmed.
        if item.body.strip() not in post or implication.strip() not in post:
            trimmed += 1
    if trimmed:
        # Counts only, never the text: a trimmed item means the editor's prose budget was overrun,
        # and 5 of 95 sampled items silently lost their closing sentence (the concrete figures).
        logger.warning(
            "Threads: %d of %d item posts lost prose to the %d-char cap", trimmed, len(replies), THREADS_MAX_POST_CHARS
        )
    return lead, replies


def _without_label(text: str, label: str) -> str:
    text, label = text.strip(), label.strip()
    return text[len(label) :].strip() if label and text.startswith(label) else text


def _item_meta(item) -> str:
    """The provenance line, composed by the shared helper the pipeline also budgets against."""
    return threads_meta_line(item.source_tag, item.metrics)


def _trim_long_sentence(sentence: str, max_len: int) -> str:
    """Word-trim an over-length sentence to fit max_len, but PRESERVE a trailing citation URL
    (research sentences often end in '... (https://...)'). Reserve room for the last URL, trim
    the prose before it, then re-append the URL — so a hard-trim never drops the citation."""
    urls = URL_RE.findall(sentence)
    if not urls:
        return truncate_at_word(sentence, max_len)
    tail = _trim_url(urls[-1])
    if threads_len(tail) >= max_len:  # the URL alone overflows — nothing useful to keep but the URL
        return threads_prefix(tail, max_len)
    prose = sentence[: sentence.rfind(tail)].rstrip(" (")
    trimmed = truncate_at_word(prose, max_len - threads_len(tail) - 1)
    return f"{trimmed} {tail}".strip()


# The agent separates Threads posts with a line containing only this delimiter, so post
# boundaries are the AGENT's choice (number + heading + body stay in ONE post) rather than
# the renderer guessing from blank lines. A delimiter at the very start or end of the report counts too,
# so it never rides into a post as literal text.
_THREADS_POST_DELIMITER = re.compile(r"(?m)^[ \t]*---[ \t]*\r?$")
# Separator between the index and the post's own 소제목.
_THREADS_INDEX_SEPARATOR = "  "


def research_post_budget(max_posts: int) -> int:
    """Characters the agent may write per research post: the renderer prepends the "N/M" index after
    the agent has counted, so ten compliant 498-character posts were all trimmed."""
    return THREADS_MAX_POST_CHARS - threads_len(f"{max_posts}/{max_posts}{_THREADS_INDEX_SEPARATOR}")


def _renumber_threads_posts(posts: list[str]) -> list[str]:
    """Prefix each post with 'N/M' derived from the FINAL list length (after the max_posts cap), so the
    index describes the thread the reader gets. The prompt does not ask the model to number posts."""
    total = len(posts)
    renumbered: list[str] = []
    for index, post in enumerate(posts, start=1):
        head, separator, rest = post.partition("\n")
        subheading = head.strip()
        prefix = f"{index}/{total}"
        head = f"{prefix}{_THREADS_INDEX_SEPARATOR}{subheading}" if subheading else prefix
        renumbered.append(head + separator + rest)
    return renumbered


def _trim_oversize_post(post: str) -> str:
    """Safety net: a single agent-delimited post over 500 chars is TRIMMED down to ONE post, not
    fanned out into several. Fanning out (the old behavior) flushed on the blank line under the
    heading, orphaning the 'N/M 소제목' line into its own post and scattering the body across
    unnumbered posts — the choppy mess this guards against. Instead: keep the first line (the
    'N/M 소제목' heading) and its blank line, then drop trailing body sentences from the end until
    the whole post fits, preserving a trailing citation URL on the last kept sentence."""
    if threads_len(post) <= THREADS_MAX_POST_CHARS:
        return post
    logger.info("Threads research post exceeds %d chars, trimming to fit", THREADS_MAX_POST_CHARS)
    head, _, body = post.partition("\n")
    heading = head.strip()
    body = body.strip()
    room = THREADS_MAX_POST_CHARS - threads_len(heading) - 2  # reserve "heading\n\n"
    if not body or room <= 0:
        # No heading/body split (one long line), or the heading alone already fills the post so
        # there's no body room to preserve — trim the whole post as one run (keeps a trailing URL).
        return _trim_long_sentence(post, THREADS_MAX_POST_CHARS)
    # A research post ends in a citation URL; reserve room for it so trimming the prose from the
    # end never drops the source. Keep leading sentences that fit, then re-append the citation.
    body_urls = URL_RE.findall(body)
    citation = _trim_url(body_urls[-1]) if body_urls else ""
    prose_room = room - (threads_len(citation) + 1) if citation else room
    sentences = split_sentences(body) or [body]
    kept: list[str] = []
    for sentence in sentences:
        # Don't double-count the citation: a sentence that is just the trailing URL is folded in
        # via `citation` below, not packed here.
        if citation and _trim_url(sentence) == citation:
            continue
        candidate = " ".join(kept + [sentence])
        if threads_len(candidate) > prose_room and kept:
            break
        kept.append(sentence)
    trimmed = " ".join(kept).strip()
    if not trimmed or threads_len(trimmed) > max(0, prose_room):
        # Even the first body sentence overflows the room — word-trim it to fit the prose room.
        trimmed = truncate_at_word(sentences[0], max(0, prose_room))
    if citation and citation not in trimmed:
        trimmed = f"{trimmed} {citation}".strip()
    result = f"{heading}\n\n{trimmed}".strip()
    # Final guard: the post is GUARANTEED <=500 chars regardless of heading/body pathology, so the
    # downstream API truncation in post_to_threads never has to blind-cut (and dry-run matches prod).
    return (
        result if threads_len(result) <= THREADS_MAX_POST_CHARS else _trim_long_sentence(post, THREADS_MAX_POST_CHARS)
    )


class ThreadsResearchRender(NamedTuple):
    """The rendered report plus what the rendering COST: `dropped` posts that exceeded the cap and
    were discarded, `trimmed` posts whose tail sentences were cut to fit 500 chars. Both used to be
    log-only, so the agent reported "Delivered the report" for a report the reader never saw in
    full. Unpacks as a 4-tuple, so every call site states which parts it wants."""

    root: str
    replies: list[str]
    dropped: int = 0
    trimmed: int = 0


def render_threads_research(report: str, *, max_posts: int = 0, footer: str = "") -> ThreadsResearchRender:
    """Render a Threads research report into a root post + flat reply chain, each <=500 chars.
    Markup is stripped (Threads renders none). The agent marks its own post boundaries with
    a line containing only '---', so a post's heading + body stay together; a report with no
    delimiter is one post. A post over 500 chars is trimmed, never re-split.

    `max_posts` (>0) hard-caps the total post count (root + replies) so a too-long report can't
    fan out into dozens of public posts; excess posts are dropped. Returns the render plus the
    dropped/trimmed counts, so the caller can report an incomplete report as incomplete."""
    plain = strip_markup(report).strip()
    # Each agent-delimited block is exactly ONE post: the heading and body stay together. A report with
    # no delimiter is one post: packing it by sentence closed a post at every blank line, so a lone
    # 소제목 went out as the public root.
    raw_posts = [p.strip() for p in _THREADS_POST_DELIMITER.split(plain) if p.strip()]

    if not raw_posts:
        # Empty/whitespace report → no post (caller skips delivery). Returning ("", []) here would
        # make post_to_threads create an empty TEXT container, which Meta's API rejects with a 400.
        return ThreadsResearchRender("", [])
    dropped = 0
    if max_posts > 0 and len(raw_posts) > max_posts:
        dropped = len(raw_posts) - max_posts
        logger.warning("Threads research: dropping %d post(s) over the cap of %d", dropped, max_posts)
        raw_posts = raw_posts[:max_posts]
    # The edition's footer closes the last post, inside its 500-char guarantee (trimmed means refused).
    if footer.strip():
        raw_posts[-1] = THREADS_POST_SEPARATOR.join((raw_posts[-1], footer.strip()))
    # Number AFTER the cap, so the published indices describe the thread the reader actually gets.
    if len(raw_posts) > 1:
        raw_posts = _renumber_threads_posts(raw_posts)
    # Trim LAST, so the index the renderer just added is inside the 500-char guarantee.
    posts = [_trim_oversize_post(p) for p in raw_posts]
    trimmed = sum(1 for before, after in zip(raw_posts, posts, strict=True) if before != after)
    return ThreadsResearchRender(posts[0], posts[1:], dropped, trimmed)
