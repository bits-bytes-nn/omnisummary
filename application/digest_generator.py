from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime

from langchain_core.output_parsers import StrOutputParser

from application.evidence import gather_evidence
from application.ports import LanguageModels, ResearchSources
from application.prompts import (
    DIGEST_LANGUAGE_RULES,
    RECENT_REMARKS_HEADING,
    RECENT_VIEWS_HEADING,
    DigestPrompt,
    EvidenceImplicationPrompt,
    GroundingCheckPrompt,
)
from domain.aggregator import normalize_url
from domain.formatting import (
    countdown_intro,
    format_collected_item,
    format_recent_titles,
    normalize_citation_url,
    place_countdown_intro,
    result_urls,
    source_tag_and_metrics,
    split_sentences,
    threads_item_overhead_chars,
    threads_len,
    threads_meta_line,
)
from domain.models import (
    CollectedItem,
    DigestContent,
    DigestItem,
    DigestResult,
    EvidenceRemarks,
    RankedItem,
)
from domain.renderers import footer_overhead
from shared import THREADS_MAX_POST_CHARS, SourceType, logger, parse_json_from_llm_output, retry_async
from shared.config import PipelineConfig
from shared.models import ModelStage

_EVIDENCE_TIMEOUT_SEC = 120


def _published(item: CollectedItem) -> str:
    """With the clock time, in UTC: the date alone put an article of 06:00 on January 1 in Seoul in the old year.
    Nothing for Hacker News, whose time is when somebody posted the link, not when the page was published."""
    if not item.published_at or item.source_type is SourceType.HACKER_NEWS:
        return ""
    return item.published_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _provenance(item: CollectedItem) -> str:
    """Who published and wrote the source: without it the grounding pass read a credit the post's own
    source line carries (a reporter, the account behind a post) as unsupported and stripped it."""
    tag, _ = source_tag_and_metrics(item)
    author = (item.author or "").strip()
    parts = [tag, author if author and author.lstrip("@").lower() not in tag.lower() else ""]
    line = " · ".join(p for p in parts if p)
    published = _published(item)
    return (f"\nSource: {line}" if line else "") + (f"\nPublished: {published}" if published else "")


def _evidence_block(text: str) -> str:
    return (
        f"\nBACKGROUND EVIDENCE (search results, not the story; it can support only the EVIDENCE and IMPLICATION):\n{text}"
        if text
        else ""
    )


class DigestContentError(ValueError):
    """The editor's output could not be turned into a digest carrying at least one story.
    Retryable: a re-ask usually succeeds, since the cause is a one-off malformed emission."""


def digest_prompt_vars(
    config: PipelineConfig,
    *,
    today: date,
    items_text: str,
    trends_context: str,
    target_count: int,
    recent_leads: str,
    recent_titles: str,
    lead_budget: int,
    recent_remarks: str = "",
) -> dict[str, object]:
    """DigestPrompt's inputs: the day's parts as given, the edition's own from its config. One builder for the
    editor and the prompt pins (tests/test_edition_prompt_renders.py), so a pin covers what production sends."""
    return {
        "digest_date": today.isoformat(),
        "items_text": items_text,
        "trends_context": trends_context or "(No trend data available yet.)",
        "language_rules": DIGEST_LANGUAGE_RULES,
        "audience": config.digest_audience_description,
        "body_guidance": config.digest_body_guidance,
        # The edition's rules ride with the voice: the investing digest must make no buy/sell call.
        "voice_guidance": config.voice_with_rules,
        "target_count": target_count,
        "criteria": config.ranking_criteria,
        "selection_guidance": f"\n{g}" if (g := config.selection_guidance.strip()) else "",
        "recent_leads": recent_leads,
        "recent_titles": recent_titles,
        "recent_remarks": recent_remarks,
        "prose_budget_rule": _PROSE_BUDGET_RULE,
        "implication_guidance": config.digest_implication_guidance,
        "lead_guidance": config.digest_lead_guidance.replace("{lead_budget}", str(lead_budget)),
    }


class DigestGenerator:
    def __init__(self, config: PipelineConfig, models: LanguageModels) -> None:
        self.config = config
        self.models = models
        self.llm = models.get_model(ModelStage.DIGEST)
        # Its OWN handle: the grounding pass is a SECOND ~50k-token Sonnet call, and billed under
        # "digest" it was indistinguishable from the generation itself — defeating the only
        # spend-attribution mechanism the repo has (the bill is per MODEL, and several stages share
        # this one). Built eagerly beside the digest model so the stage label cannot drift.
        self.grounding_llm = models.get_model(ModelStage.GROUNDING)

    @property
    def _primary_floor(self) -> str:
        kinds = " or ".join(t.value for t in self.config.primary_source_types)
        return (
            f"the digest carries AT LEAST {self.config.primary_quota} stories from a {kinds} source and this is one "
            f"of them — keep it; other {kinds} candidates may ship too when they are stronger"
        )

    def _truncate(self, text: str, max_tokens: int) -> str:
        return self.models.truncate_to_tokens(text, max_tokens)

    async def generate(
        self,
        ranked_items: list[RankedItem],
        *,
        today: date,
        trends_context: str = "",
        recent_leads: list[str] | None = None,
        recent_titles: list[str] | None = None,
        recent_remarks: list[str] | None = None,
        research: ResearchSources | None = None,
    ) -> DigestResult:
        # The ranker hands over top_n + buffer candidates; the editor picks the strongest
        # target_count distinct stories, keeping one of any same-event pair.
        target_count = min(self.config.top_n, len(ranked_items))
        # Items the editor must carry (--pin-url pins and the edition's primary quota) can outnumber
        # top_n. Both the headline (items[0]) and each of them must survive the trim, so the target
        # rises to fit them rather than dropping one or the headline (desyncing lead/visual).
        pin_count = sum(1 for r in ranked_items if must_carry(r.item))
        min_needed = min(len(ranked_items), pin_count + 1)  # +1 reserves the headline slot
        if min_needed > target_count:
            logger.info("Raising digest target %d → %d to fit %d pinned item(s)", target_count, min_needed, pin_count)
            target_count = min_needed
        logger.info(
            "Generating digest from %d candidates → target %d items (model: %s)",
            len(ranked_items),
            target_count,
            self.models.model_id(ModelStage.DIGEST),
        )

        # The countdown gag is code-owned and lands on the lead after generation, so its length is
        # spent before the editor writes a word — compute it here to bound the lead's own budget.
        intro = countdown_intro(
            self.config.countdown_date,
            self.config.countdown_template,
            today,
            self.config.countdown_after,
        )

        # The evidence step rewrites each remark at more length, so the editor leaves it room in every post.
        reserve = self.config.evidence_remark_chars if research is not None else 0
        items_text = self._format_ranked_items(ranked_items, reserve)
        chain = DigestPrompt.get_prompt() | self.llm | StrOutputParser()
        prompt_vars = digest_prompt_vars(
            self.config,
            today=today,
            items_text=items_text,
            trends_context=trends_context,
            target_count=target_count,
            recent_leads=_format_recent_leads(recent_leads),
            recent_titles=format_recent_titles(recent_titles),
            lead_budget=self._lead_budget(intro),
            recent_remarks=_remarks_block(
                recent_remarks,
                RECENT_REMARKS_HEADING,
            ),
        )

        async def _ask_editor() -> tuple[DigestContent, list[CollectedItem]]:
            content = self._parse_content(await chain.ainvoke(prompt_vars))
            # Inside the retry on purpose: an unmatched HEADLINE raises DigestContentError, and a
            # re-ask is exactly the remedy (the lead and the visual are both written about items[0]).
            # Matched BEFORE the trim, so a mangled URL cannot take a slot from a valid story.
            sources = self._fill_source_metadata(content, ranked_items)
            # Hard upper-bound: the prompt asks for EXACTLY target_count, but a model can over-emit.
            # Trim deterministically (fewer is allowed when the editor genuinely found fewer distinct
            # stories), keeping the headline and any user-pinned story.
            if len(content.items) > target_count:
                logger.info("Digest emitted %d items; trimming to target %d", len(content.items), target_count)
                source_of = {id(it): src for it, src in zip(content.items, sources, strict=True)}
                content.items = self._trim_keeping_pinned(content.items, target_count, ranked_items)
                sources = [source_of[id(it)] for it in content.items]
            shipped = {normalize_url(src.url) for src in sources}
            unshipped = [r.item for r in ranked_items if normalize_url(r.item.url) not in shipped]
            for missing, what in (
                ([it.url for it in unshipped if it.pinned], "Pinned URL(s)"),
                ([it.url for it in unshipped if it.primary], "Primary-quota stories"),
            ):
                if missing:
                    # ERROR: an explicit requirement, and a digest without the story looks complete.
                    logger.error("%s missing from the digest: %s", what, ", ".join(missing))
            return content, sources

        # Re-ask on a malformed emission (or a transient Bedrock error) instead of degrading.
        # Exhausting the attempts raises, so a story-less digest is never persisted or posted.
        content, shipped_sources = await retry_async(
            _ask_editor,
            max_retries=self.config.digest_max_retries,
            backoff_sec=self.config.digest_retry_backoff_sec,
            description="Digest content generation",
        )

        evidence: dict[str, str] = {}
        editor_content = content.model_copy(deep=True)
        if research is not None:
            try:
                # Bounded: the step is on the critical path of a Lambda with no retry, and a run that times out
                # posts nothing that day.
                async with asyncio.timeout(_EVIDENCE_TIMEOUT_SEC):
                    # The searches are written from the story as published (its title and body), not the raw source:
                    # from the source's opening they found off-topic findings for what the post never says.
                    written = [
                        src.model_copy(update={"title": it.title, "text": it.body})
                        for it, src in zip(content.items, shipped_sources, strict=True)
                    ]
                    evidence = await gather_evidence(self.config, self.models, research, written)
                    await self._argue_from_evidence(content, shipped_sources, evidence, recent_remarks)
            except TimeoutError:
                # The remarks change only after the step's last await, so a timeout leaves them all the editor's.
                logger.warning(
                    "Evidence step timed out after %ds; the remarks stay the editor's", _EVIDENCE_TIMEOUT_SEC
                )

        grounding_skipped = False
        if self.config.enable_grounding_check:
            content, grounding_skipped = await self._verify_grounding(
                content, shipped_sources, today, trends_context, evidence
            )

        # Attach the countdown to the lead at generation time, using the digest's own date (the run's single
        # clock, in aws.timezone) so it matches the trend stamps and lands on every channel via the stored content.
        content.lead = place_countdown_intro(content.lead, intro)

        digest_text = render_digest_text(content)
        logger.info("Digest generated successfully (%d items, %d characters)", len(content.items), len(digest_text))

        return DigestResult(
            digest_text=digest_text,
            ranked_items=ranked_items,
            content=content,
            generated_at=datetime.now(UTC),
            grounding_skipped=grounding_skipped,
            evidence=evidence,
            editor_content=editor_content,
        )

    def _prose_budget(self, meta: str, url: str) -> int:
        """Characters the editor may spend on ONE item's title + body + implication.

        Derived from the real fixed parts of THAT item's Threads post rather than estimated: the URL
        and the source line are code-owned and their lengths are known, so the budget is 500 minus
        this item's own overhead. It used to be the worst case across the whole candidate pool, which
        charged every short-URL item for the longest URL in it. The TITLE is inside the number because
        the editor authors it — the old budget covered body + implication only, so every Korean title
        was spent off-budget and 5 of 95 sampled items lost their closing sentence."""
        return max(0, THREADS_MAX_POST_CHARS - threads_item_overhead_chars(meta, url, self.config.implication_label))

    def _item_prose_budget(self, item: CollectedItem) -> int:
        """The budget for one ranked candidate, off the provenance line its post will really carry."""
        meta = self._threads_meta_line(item) if self.config.threads_source_line else ""
        return self._prose_budget(meta, item.url if item.show_link else "")

    def _lead_budget(self, intro: str) -> int:
        """Characters the editor may spend on the lead. The lead IS the Threads root post, and the
        code-owned countdown gag opens it afterwards, so the gag's own length is not the editor's to
        spend, nor the footer's or the root title's. The title template is an upper bound on the rendered title
        ("{start}" is longer than any M/D date). An over-long lead is trimmed by whole sentences at publish time."""
        return max(
            0,
            THREADS_MAX_POST_CHARS
            - threads_len(intro)
            - footer_overhead(self.config.threads_footer)
            - footer_overhead(self.config.threads_root_title),
        )

    @classmethod
    def _threads_meta_line(cls, item: CollectedItem) -> str:
        """The item's provenance line exactly as the Threads renderer shows it, so the budget is
        computed off the string that really occupies the post."""
        return threads_meta_line(*cls._source_tag_and_metrics(item))

    def _parse_content(self, raw: str) -> DigestContent:
        """Turn the editor's raw output into a DigestContent, or raise DigestContentError.

        It never degrades to a story-less digest: raising lets the caller re-ask, and a persistent
        failure surfaces as a failed run instead of a post with the raw JSON as its lead.
        """
        try:
            data = parse_json_from_llm_output(raw)
            if not isinstance(data, dict):
                raise ValueError(f"Expected a JSON object, got {type(data).__name__}")
            # Validate items INDIVIDUALLY so one malformed story (e.g. a missing url/body from an
            # LLM slip) drops only that item — not the whole digest. Whole-object model_validate
            # would raise on the first bad item and collapse every good story to the 0-item
            # fallback (the same silent-empty failure class as the control-char parse bug).
            raw_items = data.get("items", []) or []
            items: list[DigestItem] = []
            for i, raw_item in enumerate(raw_items):
                try:
                    items.append(DigestItem.model_validate(raw_item))
                except Exception:
                    logger.warning("Skipping malformed digest item %d: %r", i, raw_item, exc_info=True)
                    # The lead and the daily visual are BOTH written about items[0] (the headline).
                    # If that first story is the one that fails validation, keeping the rest would
                    # leave the lead/visual describing a story no longer in the digest. Fall back to
                    # minimal content rather than ship a headline/lead/visual mismatch.
                    if i == 0:
                        raise ValueError("Headline item (items[0]) failed validation") from None
            if len(items) < len(raw_items):
                # ERROR, not just the per-item warning above: the digest that follows looks entirely
                # normal, so a dropped story is otherwise invisible — the reader simply gets fewer
                # stories than the editor wrote. A shortfall from MERGING is legitimate and stays a
                # warning in the caller; losing an emitted item to validation is not.
                logger.error(
                    "Digest lost %d of %d emitted stories to validation; the digest ships short",
                    len(raw_items) - len(items),
                    len(raw_items),
                )
            lead = data.get("lead")
            if not isinstance(lead, str) or not lead.strip():
                raise ValueError("Digest content is missing a usable 'lead'")
            # The prompt makes items[0] the headline (lead + image are about it).
            content = DigestContent(lead=lead, items=items)
        except Exception as e:
            # Log the offending output: without it the 08-17 root cause was only recoverable by
            # dumping the stored memory snapshot days later.
            logger.warning("Unparseable digest content (%s); raw output: %r", e, raw.strip()[:600])
            raise DigestContentError(f"Could not parse digest content: {e}") from e
        if not content.items:
            raise DigestContentError("Digest content parsed but carries no stories")
        return content

    @staticmethod
    def _trim_keeping_pinned(items: list, target_count: int, ranked_items: list[RankedItem]) -> list:
        """Trim to target_count but never drop the headline (items[0]) nor an item it must carry.
        items[0] is the headline the lead prose and the daily visual are both written about, so it
        MUST survive the trim — otherwise the lead/visual describe a story no longer in the digest.
        The headline is kept first; the remaining slots preserve every pinned item, walking the
        editor's emitted order and skipping a non-pinned item only when the slots left are all
        needed by pinned items still ahead."""
        if len(items) <= target_count:
            return items[:target_count]
        pinned_urls = {normalize_url(r.item.url) for r in ranked_items if must_carry(r.item)}
        # Always retain the headline; fill the rest from items[1:] preserving pins.
        kept: list = items[:1]
        rest = items[1:]
        for i, it in enumerate(rest):
            if len(kept) >= target_count:
                break
            remaining_pinned = sum(
                1
                for later in rest[i:]
                if normalize_url(later.url) in pinned_urls and later not in kept and later is not it
            )
            slots_left = target_count - len(kept)
            # Skip this non-pinned item only if keeping it would crowd out a pinned item still ahead.
            if normalize_url(it.url) not in pinned_urls and slots_left <= remaining_pinned:
                continue
            kept.append(it)
        return kept

    def _fill_source_metadata(self, content: DigestContent, ranked_items: list[RankedItem]) -> list[CollectedItem]:
        """Code owns the source tag/metrics (not the LLM): match each item to its ranked source and
        stamp the plain source label and ' · '-joined metric text (`source_tag_and_metrics`) the
        renderers put in the title line's parentheses. Returns the source item behind
        each SURVIVING story, so the grounding check can be scoped to what actually shipped.

        Matched on the aggregator's normalize_url, not an exact string: the editor echoes the URL
        back, and one trailing slash / http→https / dropped utm param was enough to lose the match —
        the story then shipped with no source line at all. Identical URLs
        take the same path they always did.

        An item that matches NO candidate is a story the editor invented, or whose URL it mangled
        beyond normalization. It used to be tagged with its own host, shipped to the reader, and
        recorded in the published-URL ledger — which then suppressed the REAL article for the whole
        TTL window. It is dropped instead, and an unmatched HEADLINE rejects the emission outright:
        the lead and the daily visual are both written about items[0], so there is nothing to salvage
        and the caller's re-ask is the remedy."""
        by_url = {normalize_url(r.item.url): r.item for r in ranked_items}
        kept: list[DigestItem] = []
        sources: list[CollectedItem] = []
        unmatched: list[str] = []
        shipped: set[str] = set()
        for i, item in enumerate(content.items):
            key = normalize_url(item.url)
            src = by_url.get(key)
            if src is None:
                if i == 0:
                    raise DigestContentError(f"Headline item '{item.url}' matches no ranked candidate")
                unmatched.append(item.url)
                continue
            if key in shipped:
                # Two items resolving to one candidate would post the same story twice.
                unmatched.append(item.url)
                continue
            shipped.add(key)
            # The collected URL, not the editor's echo of it (which came back with http, a decoded path
            # or a tracking parameter); the prose budget was computed from this one too.
            item.url = src.url
            item.source_tag, item.metrics = self._source_tag_and_metrics(src)
            item.show_link = src.show_link
            kept.append(item)
            sources.append(src)
        if unmatched:
            # ERROR: the digest that follows looks entirely normal, so a story invented out of
            # nothing (or with a mangled URL) is otherwise invisible until a reader clicks it.
            logger.error(
                "Dropping %d digest item(s) that match no ranked candidate or repeat one: %s",
                len(unmatched),
                unmatched,
            )
            content.items = kept
        return sources

    async def _argue_from_evidence(
        self,
        content: DigestContent,
        sources: list[CollectedItem],
        evidence: dict[str, str],
        recent_remarks: list[str] | None = None,
    ) -> set[int]:
        """Each story's closing remark rewritten from its background evidence. A remark over the story's prose
        budget, or an answer that cannot be read, keeps the editor's remark."""
        limits: dict[int, int] = {}
        found_for: dict[int, str] = {}
        blocks: list[str] = []
        for i, (item, src) in enumerate(zip(content.items, sources, strict=True)):
            found = evidence.get(normalize_url(src.url), "")
            room = self._item_prose_budget(src) - threads_len(item.title) - threads_len(item.body)
            if not found or room <= 0:
                continue
            limits[i + 1] = room
            found_for[i + 1] = found
            blocks.append(
                f"=== Story {i + 1} ===\nTITLE: {item.title}\nBODY: {item.body}\nREMARK: {item.implication}\n"
                f"CHARACTER LIMIT: {limits[i + 1]}{_evidence_block(found)}"
            )
        if not blocks:
            return set()
        try:
            # json_schema constrained output: free-form JSON broke on 1 of 24 eval runs (an unescaped quote).
            chain = EvidenceImplicationPrompt.get_prompt() | self.models.get_model(
                ModelStage.EVIDENCE_IMPLICATION
            ).with_structured_output(EvidenceRemarks, method="json_schema")
            answer = await chain.ainvoke(
                {
                    "domain": self.config.domain,
                    "voice_guidance": self.config.voice_with_rules,
                    "language_rules": DIGEST_LANGUAGE_RULES,
                    "stories": "\n\n".join(blocks),
                    # The label's own text is not quoted: given it, the model wrote it into 15 of 60 remarks.
                    "label_clause": (
                        " The post itself marks the view as yours, so write no label, prefix or first-person"
                        " tag in it: state the view itself."
                        if self.config.implication_label.strip()
                        else ""
                    ),
                    "recent_remarks": _remarks_block(
                        recent_remarks,
                        RECENT_VIEWS_HEADING,
                    ),
                }
            )
            if not isinstance(answer, EvidenceRemarks):
                raise TypeError(f"Expected EvidenceRemarks, got {type(answer).__name__}")
            entries = answer.remarks
        except Exception:
            logger.warning("Evidence implications failed; keeping the editor's remarks", exc_info=True)
            return set()
        changed: set[int] = set()
        over_budget = unsourced = 0
        label = self.config.implication_label.strip()
        for entry in entries:
            index = entry.index
            url, cited, view = entry.evidence_url.strip(), entry.evidence.strip(), entry.view.strip()
            if index not in limits or not (url and cited and view):
                continue  # no finding fits: the editor's remark stands (the prompt asks for empty fields)
            if label and view.startswith(label):
                view = view[len(label) :].strip()
            # The cited page must be one the search returned for THIS story: a URL the model recalled or
            # invented cannot carry a finding into the post. Containment, not a reading of the Korean.
            returned = {normalize_citation_url(u): u for u in result_urls(found_for[index])}
            if (source := returned.get(normalize_citation_url(url))) is None:
                unsourced += 1
                continue
            if not view or threads_len(f"{cited} {view}") > limits[index]:
                over_budget += 1
                continue
            item = content.items[index - 1]
            item.evidence, item.evidence_url, item.implication = cited, source, view
            changed.add(index - 1)
        # WARNING at none: the editor still left each post the remark's room for evidence that never came.
        (logger.info if changed else logger.warning)(
            "Evidence rewrote %d of %d remark(s) from a finding, %d over budget, %d citing no search result",
            len(changed),
            len(limits),
            over_budget,
            unsourced,
        )
        return changed

    async def _verify_grounding(
        self,
        content: DigestContent,
        sources_items: list[CollectedItem],
        today: date,
        trends_context: str = "",
        evidence: dict[str, str] | None = None,
    ) -> tuple[DigestContent, bool]:
        """Check the digest's specific claims against the source items and surgically revise
        unsupported ones; the flag is True when the check did not land and the content ships unchecked. The
        trend notes the editor was given are passed as a valid source — otherwise grounding would strip the
        lead's link to the arc it belongs to. Runs over a plain-text serialization of the content; on success the corrected text is re-parsed back into the structured fields.
        Best-effort: any failure keeps the original content.

        `sources_items` is what actually SHIPPED (_fill_source_metadata's match map), not every
        ranked candidate. Joining the whole candidate list meant a number or product name whose only
        support was a candidate the editor dropped read as grounded — a false negative in the single
        pass that exists to catch invented specifics — and carried the pool's surplus input tokens
        (item_text_max_tokens each) on the critical path."""
        try:
            sources = "\n\n".join(
                f"[{i + 1}] {item.title}{_provenance(item)}\n{self._truncate(item.text, self.config.item_text_max_tokens)}"
                + _evidence_block((evidence or {}).get(normalize_url(item.url), ""))
                for i, item in enumerate(sources_items)
            )
            if trends_context:
                sources += f"\n\n[TRENDS] Trend-tracking notes:\n{trends_context}"
            chain = GroundingCheckPrompt.get_prompt() | self.grounding_llm | StrOutputParser()
            raw = await chain.ainvoke(
                {
                    "digest_text": _grounding_payload(content),
                    "sources": sources,
                    "domain": self.config.domain,
                    "digest_date": today.isoformat(),
                }
            )
            data = parse_json_from_llm_output(raw)
            violations = data.get("violations", [])
            corrected = data.get("corrected_digest", "")
            if not violations:
                logger.info("Grounding check: no unsupported claims found")
                return content, False
            if not corrected:
                logger.warning("Grounding check named %d unsupported claim(s) and sent no correction", len(violations))
                return content, True
            for v in violations:
                logger.info("Grounding check revised claim: %s (%s)", v.get("claim", "")[:80], v.get("issue", "")[:80])
            logger.info("Grounding check revised %d unsupported claim(s)", len(violations))
            revised = _apply_grounding_payload(content, corrected)
            return (content, True) if revised is None else (revised, False)
        except Exception:
            logger.warning("Grounding check failed; keeping original content", exc_info=True)
            return content, True

    def _format_ranked_items(self, ranked_items: list[RankedItem], reserve: int = 0) -> str:
        parts: list[str] = []
        budgets: list[int] = []
        for i, ranked in enumerate(ranked_items):
            item = ranked.item
            tag, metrics = self._source_tag_and_metrics(item)
            fields = [
                ("Score", f"{ranked.score:.2f}"),
                ("Reasoning", ranked.reasoning),
                ("Title", item.title),
                ("URL", item.url),
                ("Source", item.source_type.value),
                ("Source Detail", " · ".join(p for p in (tag, metrics) if p) or item.source_type.value),
                ("Author", item.author or "Unknown"),
            ]
            if published := _published(item):
                fields.append(("Published", published))
            # An item the editor must carry is flagged; code also protects it from the trim. A primary-quota
            # story reads as a floor: the quota is the least the digest carries of those sources, not a cap.
            if item.pinned:
                fields.insert(0, ("MUST INCLUDE", "user-pinned — keep this item in the digest, do not drop it"))
            elif item.primary:
                fields.insert(0, ("MUST INCLUDE", self._primary_floor))
            # This item's OWN prose budget, code-owned like MUST INCLUDE: the fixed parts of a Threads
            # post differ per item, so one worst-case number for the whole pool charged every
            # short-URL item for the longest URL in it.
            full = self._item_prose_budget(item)
            budget = full - reserve if full > reserve else full
            if budget > 0:
                budgets.append(budget)
                fields.append(("PROSE BUDGET", f"{budget} characters for `title` + `body` + `implication` together"))
            parts.append(
                format_collected_item(
                    item,
                    index=i + 1,
                    max_tokens=self.config.item_text_max_tokens,
                    fields=fields,
                    truncate=self._truncate,
                )
            )
        if budgets:
            logger.info(
                "Item prose budgets: %d-%d chars across %d candidates", min(budgets), max(budgets), len(budgets)
            )
        return "\n".join(parts)

    # The per-SourceType tag/metrics table lives in domain/formatting.py beside the origin key and
    # origin label it must agree with: one table, so no SourceType falls through to a silent default.
    _source_tag_and_metrics = staticmethod(source_tag_and_metrics)


# The clause telling the editor how much prose actually survives to the post. It points at the
# PROSE BUDGET stated with each candidate rather than carrying one number for the whole digest: the
# fixed parts differ per item (a 180-character URL costs what a 20-character one does not), so a
# single worst-case number charged every short-URL item for the longest URL in the pool.
_PROSE_BUDGET_RULE = (
    " `title`, `body` and `implication` TOGETHER must stay under this item's own PROSE BUDGET, stated "
    "with the item — the renderer drops trailing sentences that do not fit, so an over-long body loses "
    "exactly the closing detail you wrote last."
)


# Backstop cap for one recent-lead opening (an unterminated lead has no sentence boundary to cut at).
RECENT_LEAD_PREVIEW_CHARS = 200


def _format_recent_leads(recent_leads: list[str] | None) -> str:
    """Render the last few days' leads as a bulleted block for the anti-repetition prompt
    input. Generic — names no phrase to ban, just 'here are recent openings, differ from them'.

    Only each lead's LAST sentence is shown: the lead names its story first and lands its thesis
    last, and the thesis is what must not repeat (the story is covered by the recent titles). Showing
    the first sentence meant the "do not reuse the thesis" rule never saw one — the "who captures the
    upside" thesis closed 11 of 32 leads. Derived at format time, so stored leads keep working."""
    leads = [ln.strip() for ln in (recent_leads or []) if ln and ln.strip()]
    if not leads:
        return "(No recent digests — no prior angles to avoid.)"
    return "\n".join(f"- {_last_sentence(ln)}" for ln in leads)


def _remarks_block(remarks: list[str] | None, heading: str) -> str:
    """This edition's recent closing remarks as one prompt block, or nothing when there are none."""
    lines = [_last_sentence(r) for r in (remarks or []) if r and r.strip()]
    return f"\n\n{heading}\n" + "\n".join(f"- {ln}" for ln in lines) if lines else ""


def _last_sentence(text: str) -> str:
    """The text's last sentence, hard-capped as a backstop for prose with no sentence boundary."""
    sentences = split_sentences(text)
    last = (sentences[-1] if sentences else text).strip()
    if len(last) <= RECENT_LEAD_PREVIEW_CHARS:
        return last
    return last[:RECENT_LEAD_PREVIEW_CHARS].rstrip() + "…"


def render_digest_text(content: DigestContent) -> str:
    """Plain-prose rendering of the structured content — the system-of-record `digest_text`
    fed to the trend classifier, the AgentCore memory snapshot, and the research agent.
    No markup; channel renderers add their own."""
    parts = [content.lead.strip(), ""]
    for item in content.items:
        meta = " · ".join(p for p in (item.source_tag, item.metrics) if p)
        header = f"{item.title}"
        if meta:
            header += f" ({meta})"
        parts.append(header)
        if item.url and item.show_link:
            parts.append(item.url)
        if item.body:
            parts.append(item.body.strip())
        remark = " ".join(p for p in (item.evidence.strip(), item.implication.strip()) if p)
        if remark:
            parts.append(remark)
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def _grounding_payload(content: DigestContent) -> str:
    """Serialize the prose the editor wrote (lead + each item's title/body/implication) as labelled
    lines for the grounding check. URLs and source tags are code-owned and excluded."""
    lines = [f"LEAD: {content.lead}"]
    for i, item in enumerate(content.items):
        lines.append(f"ITEM {i} TITLE: {item.title}")
        lines.append(f"ITEM {i} BODY: {item.body}")
        if item.evidence:
            lines.append(f"ITEM {i} EVIDENCE: {item.evidence}")
        if item.implication:
            lines.append(f"ITEM {i} IMPLICATION: {item.implication}")
    return "\n".join(lines)


def must_carry(item: CollectedItem) -> bool:
    """An item the digest must carry: an operator's --pin-url or the edition's primary quota."""
    return item.pinned or item.primary


def _apply_grounding_payload(content: DigestContent, corrected: str) -> DigestContent | None:
    """Parse the corrected labelled lines back onto the content. A field whose marker is missing
    OR empty keeps its original value (an empty marker would otherwise ship a blank field); None for a
    malformed payload or one carrying a label that was never sent (a renumbered ITEM 1..5 would write
    item 0's text onto item 1): the check did not land."""
    updated = content.model_copy(deep=True)
    current_key: tuple[str, int | None] | None = None
    buffers: dict[tuple[str, int | None], list[str]] = {}
    for line in corrected.splitlines():
        key, _, rest = _match_grounding_marker(line)
        if key is not None:
            current_key = key
            buffers[key] = [rest]
        elif current_key is not None:
            buffers[current_key].append(line)
    text = {key: "\n".join(lines).strip() for key, lines in buffers.items()}
    sent = {key for line in _grounding_payload(content).splitlines() if (key := _match_grounding_marker(line)[0])}
    if not text or not text.keys() <= sent:
        logger.error("Grounding correction labels do not match the draft's; keeping the original content")
        return None

    updated.lead = text.get(("LEAD", None)) or updated.lead
    for i, item in enumerate(updated.items):
        item.title = text.get(("TITLE", i)) or item.title
        item.body = text.get(("BODY", i)) or item.body
        item.evidence = text.get(("EVIDENCE", i)) or item.evidence
        item.implication = text.get(("IMPLICATION", i)) or item.implication
    return updated


def _match_grounding_marker(line: str) -> tuple[tuple[str, int | None] | None, str, str]:
    if line.startswith("LEAD:"):
        return ("LEAD", None), "LEAD", line[len("LEAD:") :].strip()
    if line.startswith("ITEM "):
        head, sep, rest = line.partition(":")
        if sep:
            tokens = head.split()
            if (
                len(tokens) == 3
                and tokens[0] == "ITEM"
                and tokens[1].isdigit()
                and tokens[2] in ("TITLE", "BODY", "EVIDENCE", "IMPLICATION")
            ):
                return (tokens[2], int(tokens[1])), tokens[2], rest.strip()
    return None, "", ""
