from __future__ import annotations

import asyncio
import json
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.output_parsers import StrOutputParser
from pydantic import ValidationError

from application.digest_publisher import DigestPublisher
from application.history import RECENT_COMICS_KEY, RollingLog, ThreadsPostLedger
from application.ports import ImageRenderer, LanguageModels, StateStore, ThreadsPublisher
from application.prompts import (
    VISUAL_GUARDRAILS,
    VISUAL_MODERATION_SOFTENING,
    VISUAL_NARRATOR_NOTE,
    VISUAL_NARRATOR_OFFER,
    VISUAL_STYLE_GUIDANCE,
    VisualEditorPrompt,
)
from application.visual_generator import VisualGenerator
from domain.aggregator import normalize_url
from domain.models import DigestContent, DigestItem, RankedItem, RecentComic, ThreadsDelivery, VisualBrief, VisualPlan
from shared import logger, parse_json_from_llm_output
from shared.config import Config, PipelineConfig
from shared.models import ModelStage

VISUAL_BRIEFS_PREFIX = "visual_briefs/"


def visual_editor_vars(pipeline: PipelineConfig, *, headline: str, recent_comics: str) -> dict[str, str]:
    """VisualEditorPrompt's inputs; one builder for the editor and the prompt pins."""
    return {
        "headline": headline,
        "recent_comics": recent_comics,
        "audience": pipeline.visual_audience_description,
        "on_image_language": pipeline.visual_on_image_language,
        "claim_guidance": pipeline.visual_claim_guidance,
        "narrator_offer": VISUAL_NARRATOR_OFFER if pipeline.visual_character_enabled else "",
        "narrator_note": VISUAL_NARRATOR_NOTE if pipeline.visual_character_enabled else "",
        # The edition's rules reach the cartoon too: a broker note's "Buy, target 580,000원" must not become the
        # comic's own call, and the sourcing rules keep its facts straight (docs/decisions.md). Empty for the
        # AI/ML edition, whose prompt is unchanged.
        "domain_rules": (
            f"\n\nRules for this edition, which the cartoon follows too:\n{rules}"
            if (rules := pipeline.domain_rules.strip())
            else ""
        ),
    }


def art_director_instruction(pipeline: PipelineConfig, synopsis: str, features_character: bool) -> str:
    """The editor's synopsis plus what the art director must keep: the guardrails and, when the narrator
    appears, the edition's description of it (its exact look rides along as the reference image)."""
    instruction = f"{synopsis}\n\nGUARDRAILS: {VISUAL_GUARDRAILS}"
    if features_character and pipeline.visual_character_brief:
        instruction += f"\n\n{pipeline.visual_character_brief}"
    return instruction


class DailyVisualMaker:
    """Renders the day's visual for the digest headline (the daily comic), then
    hands it to the digest publisher as an attachment.

    Best-effort in BOTH directions: a visual failure (no OpenAI key, an editor skip, a render error)
    is logged and the digest still publishes TEXT-ONLY, and a delivery failure never escapes into
    the pipeline. Publication itself belongs to `DigestPublisher`, which takes the image as an
    OPTIONAL argument — so no failure on this side can cost the day's digest.

    `store` is None when the state store could not be built: the day then publishes without the
    Threads ledger and the comic history rather than not at all."""

    def __init__(
        self,
        config: Config,
        models: LanguageModels,
        store: StateStore | None,
        threads: ThreadsPublisher,
        renderer: ImageRenderer,
    ) -> None:
        self.config = config
        self.models = models
        self.threads = threads
        self.llm = models.get_model(ModelStage.VISUAL_EDITOR)
        self.publisher = DigestPublisher(config, store, threads)
        # Why the last run's visual did not reach the post ("" when it did or none was tried): the operator's
        # text-only alert carries it, because the fix differs (a spend limit, a missing key, a deadline).
        self.visual_failure = ""
        # The comic editor chose not to draw today: a text-only post is then the intended result, not a failure.
        self.visual_declined = False
        self._plan_unusable = False
        # What the last few comics drew, shown to the editor so today's does not repeat their sets,
        # props and gags (docs/decisions.md).
        self.comic_log = RollingLog(store, RECENT_COMICS_KEY, config.pipeline.recent_leads_window) if store else None
        self.store = store
        self.generator = VisualGenerator(
            models,
            renderer,
            image_sizes=config.pipeline.image_sizes,
            source_max_tokens=config.pipeline.visual_synopsis_source_max_tokens,
            on_image_language=config.pipeline.visual_on_image_language,
            moderation_softening_instruction=VISUAL_MODERATION_SOFTENING,
            style_guidance=VISUAL_STYLE_GUIDANCE,
            style_aesthetic=config.pipeline.visual_style_aesthetic,
            reference_note=config.pipeline.visual_character_reference_note,
            image_timeout_sec=config.pipeline.visual_image_timeout_sec,
        )
        self.character_reference = self._load_character_reference(config)

    async def run(
        self,
        ranked_items: list[RankedItem],
        content: DigestContent | None = None,
        *,
        today: date | None = None,
        force_republish: bool = False,
        deadline: float | None = None,
    ) -> bool:
        """Make the day's visual and publish the digest. `deadline` is an OPTIONAL monotonic
        timestamp (time.monotonic() + seconds left) that bounds the render + publish path when the
        caller runs under a hard timeout — the visual Lambda passes its remaining time. None (local
        runs, main.py) means unbounded, exactly as before."""
        post_date = today or datetime.now(ZoneInfo(self.config.aws.timezone)).date()
        # Asked BEFORE the render: a day with nothing left to publish must not pay for an LLM editor
        # pass plus a gpt-image render it can never deliver.
        if not self.publisher.has_a_destination(content, post_date, force_republish):
            return False

        # The whole visual stage, not just the render, is bounded: an editor or brief call hanging on
        # Bedrock (read_timeout 300 x 3 attempts) could otherwise run the Lambda out of time and lose
        # the text digest too. Past the deadline the day posts text-only.
        image_deadline = self._image_deadline(deadline)
        try:
            image_bytes, brief = await asyncio.wait_for(
                self._make_visual(ranked_items, content, post_date, deadline=deadline),
                timeout=None if image_deadline is None else max(0.0, image_deadline - time.monotonic()),
            )
        except TimeoutError:
            logger.error("Daily visual ran past its deadline; publishing the digest text-only")
            image_bytes, brief = None, None
            self.visual_failure = "the visual ran past its deadline"

        published = await self.publisher.publish(
            content,
            image_bytes=image_bytes,
            image_alt=brief.alt_text if image_bytes and brief else "",
            today=post_date,
            force_republish=force_republish,
            deadline=deadline,
        )
        outcome = self.publisher.threads_outcome
        if image_bytes and outcome is not None and outcome.published and not outcome.with_image:
            self.visual_failure = "the image rendered but its upload (S3 or Threads) dropped it: see the visual logs"
        if brief and outcome is not None and outcome.with_image:
            self._record_comic(post_date, brief)
        return published

    def _record_comic(self, post_date: date, brief: VisualBrief) -> None:
        if self.store is not None:
            try:
                # The brief the image model got, beside the day: without it a drawing defect could be
                # traced only to the brief's title.
                self.store.write_json(f"{VISUAL_BRIEFS_PREFIX}{post_date.isoformat()}.json", brief.model_dump())
            except Exception:
                logger.warning("Failed to keep the day's visual brief (non-fatal)", exc_info=True)
        if self.comic_log is None:
            return
        try:
            self.comic_log.append(
                RecentComic(
                    date=post_date.isoformat(), orientation=brief.orientation, comic=brief.alt_text or brief.title
                ).model_dump(),
                dedup_key="date",
            )
        except Exception:
            logger.warning("Failed to record the day's comic in the recent-comics log (non-fatal)", exc_info=True)

    def _recent_comics(self, post_date: date) -> list[RecentComic]:
        """The logged comics of the days before `post_date`, oldest first. Best-effort: the history
        only steers the editor, so a store that cannot be read must not cost the day's comic."""
        try:
            entries = self.comic_log.entries() if self.comic_log else []
        except Exception:
            logger.warning("Recent-comics log unreadable; writing the comic without it", exc_info=True)
            return []
        return [e for e in recent_comics(entries) if e.date < post_date.isoformat()]

    @property
    def threads_outcome(self) -> ThreadsDelivery | None:
        """The publisher's last Threads verdict, for the caller's metrics/alerts."""
        return self.publisher.threads_outcome

    @property
    def threads_ledger(self) -> ThreadsPostLedger | None:
        return self.publisher.threads_ledger

    @property
    def threads_unprotected(self) -> bool:
        """Posts are live but the date is not recorded as posted, so a replay would post again."""
        return self.publisher.unprotected

    async def _make_visual(
        self,
        ranked_items: list[RankedItem],
        content: DigestContent | None,
        post_date: date,
        *,
        deadline: float | None = None,
    ) -> tuple[bytes | None, VisualBrief | None]:
        """Render the day's image, or (None, None). EVERY failure is contained here — a missing
        OpenAI key, an unusable editor plan, a render error — because the image is an ATTACHMENT to
        the digest, and this is the only Threads publish path. run() used to return early on all
        three, so a visual-only failure silently cost the whole day's digest."""
        self.visual_failure = ""
        self.visual_declined = False
        self._plan_unusable = False
        if not self.config.pipeline.enable_comic:
            logger.info("Comics are off for this edition; publishing the digest text-only")
            return None, None
        if not self.generator.renderer.ready():
            self.visual_failure = "no image renderer (OPENAI_API_KEY missing or unreadable)"
            return None, None

        try:
            plan, instruction, source = await self._compose(ranked_items, content, post_date)
        except Exception as e:
            # Best-effort: a visual failure must never block the digest, so catch broadly here.
            logger.warning("Daily visual editor failed; publishing the digest text-only", exc_info=True)
            self.visual_failure = f"the comic editor failed: {_brief_error(e)}"
            return None, None
        if not instruction:
            if plan.skip and not self._plan_unusable:
                logger.info("Daily visual: editor could not illustrate the headline; publishing the digest text-only")
                self.visual_failure = "the comic editor chose not to illustrate the headline (intentional)"
                self.visual_declined = True
            else:
                # An unreadable or empty plan is a failure, not a choice: it still alerts (a model that started
                # answering in a broken shape would otherwise drop the comic silently every day).
                self.visual_failure = "the comic editor returned no usable plan"
            return None, None

        image_bytes: bytes | None = None
        brief: VisualBrief | None = None
        try:
            image_bytes, brief = await self.generator.generate(
                instruction, source, references=self._references(plan), deadline=self._image_deadline(deadline)
            )
        except Exception as e:
            # The image is an optional attachment; its failure must NOT sink the Threads text
            # digest, which stands on its own. Fall through with no image so the publisher still
            # posts the lead + per-story replies (text-only).
            logger.warning("Daily visual generation failed; posting Threads text-only", exc_info=True)
            self.visual_failure = f"the image render failed: {_brief_error(e)}"

        return image_bytes, brief

    async def _compose(
        self,
        ranked_items: list[RankedItem],
        content: DigestContent | None,
        post_date: date,
        recent_comics: list[RecentComic] | None = None,
    ) -> tuple[VisualPlan, str, str]:
        """(editor plan, art-director instruction, source material): everything the render is made
        from, shared with scripts/sample_visual_brief.py so the sampler grades what production sends.
        `recent_comics` defaults to the log's; the sampler passes its own to replay a past day. The
        instruction is "" when the editor skips."""
        source = self._headline(content, ranked_items)
        if recent_comics is None:
            recent_comics = self._recent_comics(post_date)
        plan = await self._write_synopsis(source, recent_comics)
        if plan.skip or not plan.instruction.strip():
            # A plan with no synopsis is skipped like an unparseable one: rendering a generic
            # "comic about <title>" paid for an image nobody wrote.
            return plan, "", source
        return plan, self._build_instruction(plan), source

    def _build_instruction(self, plan: VisualPlan) -> str:
        return art_director_instruction(self.config.pipeline, plan.instruction, self._features_character(plan))

    def _image_deadline(self, deadline: float | None) -> float | None:
        """When the image work must be done: the caller's deadline minus what the Threads publish
        still needs afterwards, so a slow render can never eat the day's post."""
        return None if deadline is None else deadline - self.threads.publish_budget_sec

    def _features_character(self, plan: VisualPlan) -> bool:
        return self.config.pipeline.visual_character_enabled and plan.use_character

    def _references(self, plan: VisualPlan) -> list[bytes]:
        """The input images the render carries: the narrator's reference sheet when he appears."""
        return [self.character_reference] if self._features_character(plan) and self.character_reference else []

    @staticmethod
    def _load_character_reference(config: Config) -> bytes | None:
        """The narrator's reference sheet, or None: a missing file costs consistency, never the visual."""
        if not (config.pipeline.visual_character_enabled and config.pipeline.visual_character_reference):
            return None
        path = Path(config.pipeline.visual_character_reference)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        try:
            return path.read_bytes()
        except OSError:
            logger.warning("Character reference '%s' unreadable; rendering without it", path)
            return None

    @staticmethod
    def _curated_headline(content: DigestContent | None) -> DigestItem | None:
        """The curated story the lead is about (content.items[0]), or None."""
        return content.items[0] if content and content.items else None

    def _headline(self, content: DigestContent | None, ranked_items: list[RankedItem]) -> str:
        """The source text (title, then body) of the story the visual must depict: the curated headline, read from
        its ranked item (the full article) when one matches.

        Matched on the aggregator's normalize_url: the editor echoes the URL back, and a trailing
        slash or a utm parameter is enough to miss an exact match. With no match the CURATED story's
        own prose is the source; falling back to ranked #1 drew a different story than the lead."""
        curated = self._curated_headline(content)
        if curated is None:
            # No structured content at all (visual-only run): the top-ranked story is the headline.
            item = ranked_items[0].item
            return f"{item.title}\n\n{item.text}"
        url = normalize_url(curated.url)
        for r in ranked_items:
            # A snapshot over the store's size limit keeps ranked items without their text; the
            # curated prose then beats a bare title.
            if normalize_url(r.item.url) == url and (r.item.text or "").strip():
                return f"{r.item.title}\n\n{r.item.text}"
        # Not the implication: it is a recommendation, and given it the editor's panel 4 turned into a moral.
        return f"{curated.title}\n\n{curated.body.strip()}"

    async def _write_synopsis(self, headline_source: str, recent_comics: list[RecentComic]) -> VisualPlan:
        """The editor's plan for the comic about the headline (it does not choose the story). It does not
        see the digest's lead: given the lead, it drew the lead's argument one sentence per panel, each
        panel adding a fact, a company and a new set (docs/decisions.md)."""
        chain = VisualEditorPrompt.get_prompt() | self.llm | StrOutputParser()
        raw = await chain.ainvoke(
            visual_editor_vars(
                self.config.pipeline,
                headline=self.models.truncate_to_tokens(
                    headline_source.strip(), self.config.pipeline.visual_editor_source_max_tokens
                ),
                recent_comics=_format_recent_comics(recent_comics),
            )
        )
        try:
            return VisualPlan.model_validate(parse_json_from_llm_output(raw))
        except (json.JSONDecodeError, ValidationError):
            # Treat an unparseable plan as a skip. Returning {} let run() fall through with a
            # generic fallback instruction and pay for a full gpt-image render off a plan nobody
            # could read; skipping costs nothing extra (no second LLM call either).
            logger.warning("Daily visual editor returned an unusable plan; skipping", exc_info=True)
            self._plan_unusable = True
            return VisualPlan(skip=True)


def recent_comics(entries: list) -> list[RecentComic]:
    """The readable entries of a recent-comics log; one malformed entry costs only itself."""
    comics = []
    for entry in entries:
        try:
            comics.append(RecentComic.model_validate(entry))
        except ValidationError:
            logger.warning("Skipping an unreadable recent-comics entry: %r", entry)
    return comics


def _format_recent_comics(entries: list[RecentComic]) -> str:
    lines = [f"- {e.date} ({e.orientation}): {e.comic}" for e in entries if e.comic]
    return "\n".join(lines) or "(none yet)"


def _brief_error(e: Exception) -> str:
    """The exception's type, its API status and code when it carries them (an OpenAI 429 says
    organization_spend_limit_exceeded there, past a long message), then the start of its message."""
    status, code = getattr(e, "status_code", None), getattr(e, "code", None)
    known = f" [{status} {code}]" if status or code else ""
    return f"{type(e).__name__}{known}: {str(e)[:200]}"
