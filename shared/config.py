import os
import re
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .constants import (
    COLLECTOR_NAMES,
    RSSHUB_PORT,
    VISUAL_ORIENTATIONS,
    SourceType,
)
from .logger import is_running_in_aws, logger
from .models import BUILTIN_MODELS, DEFAULT_MODEL, STAGE_DEFAULTS, LanguageModelInfo, ModelStage


class _StrictModel(BaseModel):
    """Base for every config model: reject unknown keys so a typo'd config.yaml key (e.g.
    `enable_thread_post`, `min_scor`) fails loudly at Config.load() instead of being silently
    dropped and falling back to a code default — which for the delivery toggles would silently
    mis-route or suppress the digest."""

    model_config = ConfigDict(extra="forbid")


class BaseCollectorConfig(_StrictModel):
    enabled: bool = True
    # Must reach back to the PREVIOUS run (floor 48 - run's local hour, checked by
    # Config._lookback_reaches_the_previous_run); 30 is the 19:00 KST floor plus an hour. Declared ONCE:
    # a subclass re-declaration replaces the FieldInfo and drops ge=1. Wider windows go in the YAML.
    lookback_hours: int = Field(default=30, ge=1)
    request_timeout: int = Field(default=30, ge=1)
    max_retries: int = Field(default=3, ge=1)
    retry_backoff_sec: int = Field(default=5, ge=0)
    # Age budget for a source's S3 park file (written by the local sync scripts). Beyond it the
    # items are still used — stale beats empty — but the source is reported STALE so a stopped
    # local cron is visible. A healthy park is ~30 min old at the digest; a looser budget let a stray
    # daytime sync hide the next evening's failed one.
    park_max_age_hours: int = Field(default=12, ge=1)
    # Whether the park file is this source's PRIMARY path in AWS. When it is, an ABSENT file is a
    # DEGRADED source rather than a quiet fall-through: YouTube transcripts cannot be fetched from a
    # datacenter IP, so live collection still yields items (metadata only) and a wrong S3_PREFIX, a
    # deleted object or a sync that never ran reported OK while every transcript was dropped. Only
    # checked when running in AWS — locally, collecting live IS the path that writes the file.
    park_required: bool = False
    # Share of a source's inputs (feeds / accounts / channels / queries) that may fail before the
    # source is reported DEGRADED. Reporting only: every collected item still reaches the
    # aggregator. One number for every collector — a source that answers from 2 of 40 inputs looks
    # exactly like a healthy one in the item count alone.
    error_rate_threshold: float = Field(default=50.0, ge=0.0, le=100.0)
    # Share of a source's inputs that may come back EMPTY before the source is reported DEGRADED.
    # All-200-with-no-entries (expired RSSHub cookies, a paywalled 200, a playlist that resolves to
    # nothing) is the same disappearance shape as a failure, but it trips no failure rate — and as
    # long as ONE input still produced an item the source reported OK. Source-dependent: many RSS
    # blogs legitimately publish nothing on a given day, whereas 40 X accounts all going quiet is a
    # broken session. None (the default) disables the check; set it per source in config.yaml for the
    # sources whose silence is never legitimate.
    empty_rate_threshold: float | None = Field(default=None, ge=0.0, le=100.0)


class YouTubeCollectorConfig(BaseCollectorConfig):
    channels: list[str] = Field(default_factory=list)
    max_videos_per_channel: int = Field(default=3, ge=1)
    resolve_timeout: int = Field(default=15, ge=1)
    transcript_timeout: int = Field(default=15, ge=1)
    transcript_language: str = Field(default="en")
    # How many channels may be collected at once. Each one parks worker threads (page scrape,
    # transcript fetches), so this stays at/below the default asyncio executor width, same bound as
    # rss.max_concurrency / rsshub.max_concurrency.
    max_concurrency: int = Field(default=5, ge=1)

    @property
    def channel_budget_sec(self) -> int:
        """Wall-clock budget for ONE channel's collection: id resolution + the two Data API calls
        (each retried, with backoff) + one transcript fetch per kept video. Derived from the
        existing per-step knobs so there is no second number that can silently drift out of sync
        and start failing healthy channels."""
        api = (self.request_timeout + self.retry_backoff_sec) * self.max_retries * 2
        return self.resolve_timeout + api + self.transcript_timeout * self.max_videos_per_channel


class RedditCollectorConfig(BaseCollectorConfig):
    # Empty like every other source list: a live source list must come from config.yaml, never
    # from a code default that would silently collect from subreddits nobody configured.
    subreddits: list[str] = Field(default_factory=list)
    sort: Literal["hot", "top", "new"] = "hot"
    limit: int = Field(default=20, ge=1)


class RSSCollectorConfig(BaseCollectorConfig):
    feeds: list[str] = Field(default_factory=list)
    # How many feeds may be fetched at once. Worst-case wall time is
    # ceil(feeds / max_concurrency) * (request_timeout + retry_backoff_sec) * max_retries.
    max_concurrency: int = Field(default=5, ge=1)


ResearchCategory = Literal["company", "industry", "invest", "economy", "market", "debenture"]
_DEFAULT_RESEARCH_CATEGORIES: list[ResearchCategory] = ["company", "industry", "invest", "economy"]


class NaverResearchCollectorConfig(BaseCollectorConfig):
    """Korean broker research listed by Naver 증권 (stock.naver.com/research)."""

    enabled: bool = False
    # company, industry, invest (strategy), economy, market (daily wraps), debenture (fixed income).
    categories: list[ResearchCategory] = Field(default_factory=lambda: list(_DEFAULT_RESEARCH_CATEGORIES))
    # Pages of 50 per category, newest first; a peak earnings day had 121 company notes in one day. A
    # category still paging at the cap is logged.
    max_pages: int = Field(default=10, ge=1)
    page_delay_sec: float = Field(default=1.0, ge=0.0)


class AWSWhatsNewCollectorConfig(BaseCollectorConfig):
    """AWS's own release notes, read from the JSON its What's New page loads (public, no key)."""

    enabled: bool = False
    # Tag ids without the directory prefix ("marketing-marchitecture#artificial-intelligence",
    # "general-products#amazon-bedrock"): an announcement carrying any of them is kept. Empty keeps none,
    # so an unconfigured edition cannot ingest every AWS launch.
    include_tags: list[str] = Field(default_factory=list)
    # Newest first, 100 a page (the API's maximum); a re:Invent week runs past 400 announcements.
    max_pages: int = Field(default=10, ge=1)
    page_delay_sec: float = Field(default=1.0, ge=0.0)


class TrendSearch(_StrictModel):
    name: str
    queries: list[str]
    domains: list[str] = Field(default_factory=list)


class WebSearchCollectorConfig(BaseCollectorConfig):
    trend_searches: list[TrendSearch] = Field(default_factory=list)
    max_results_per_query: int = Field(default=10, ge=1)
    max_refine_queries: int = Field(default=3, ge=1)
    # The refine step's rules; the field it asks about is the edition's pipeline.domain.
    refine_rules: str = (
        "- Prefer: technical blog posts, paper analyses, benchmarks, tool releases, practitioner discussions\n"
        '- No generic terms ("AI news", "machine learning update")'
    )
    # Hosts never returned by any search, broad or refined (Tavily `exclude_domains`): content farms
    # that rewrite wire stories under SEO titles and kept winning picks over the original report.
    exclude_domains: list[str] = Field(default_factory=list)
    # How many search queries may be in flight against Tavily at once. Unbounded fan-out threw every
    # configured query at the API simultaneously, so a large trend list self-throttled and lost whole
    # queries. Same bound as rss.max_concurrency / rsshub.max_concurrency.
    max_concurrency: int = Field(default=5, ge=1)
    # Rank a kept result on its page text, not Tavily's ~1,000-character snippet (the ranker scores thin text low).
    # Only results that passed the page check are read; Tavily extract bills 1 credit per 5 pages. On for the
    # AI edition only (docs/decisions.md 2026-12-13).
    full_text: bool = False
    # Searches derived from the day's OTHER sources: once RSS, X and YouTube are collected, the refine model turns
    # their titles into this many queries for the open primary report or analysis of what is being discussed (the
    # four fixed queries found secondhand items). 0 disables; same A/B.
    story_queries: int = Field(default=0, ge=0)
    story_query_rules: str = (
        "- Find the original report, filing, paper or an in-depth analysis of the most significant stories\n"
        "- Name the story's own company, product, person or event\n"
        '- No generic terms ("AI news", "market update")'
    )


class RSSHubCollectorConfig(BaseCollectorConfig):
    base_url: str = f"http://localhost:{RSSHUB_PORT}"
    # X usernames (X only: routes for other platforms were never verified).
    accounts: list[str] = Field(default_factory=list)
    # How many account feeds the local sync fetches at once. Worst-case wall time is
    # ceil(accounts / max_concurrency) * (request_timeout + retry_backoff_sec) * max_retries.
    max_concurrency: int = Field(default=5, ge=1)


class CollectorsConfig(_StrictModel):
    youtube: YouTubeCollectorConfig = Field(default_factory=YouTubeCollectorConfig)
    reddit: RedditCollectorConfig = Field(default_factory=RedditCollectorConfig)
    rss: RSSCollectorConfig = Field(default_factory=RSSCollectorConfig)
    web_search: WebSearchCollectorConfig = Field(default_factory=WebSearchCollectorConfig)
    rsshub: RSSHubCollectorConfig = Field(default_factory=RSSHubCollectorConfig)
    naver_research: NaverResearchCollectorConfig = Field(default_factory=NaverResearchCollectorConfig)
    aws_whats_new: AWSWhatsNewCollectorConfig = Field(default_factory=AWSWhatsNewCollectorConfig)
    # Sources whose EMPTY result is an INCIDENT worth an alert, by collector name (e.g.
    # ["rss", "web_search"]). A dark source produces no items, no exception and no stale park file,
    # so nothing else notices it; but reddit/x are legitimately quiet on many days, which is why
    # this is an explicit opt-in list rather than "alert whenever any source is empty" — that would
    # page daily and be muted within a week. Empty (the default) never alerts on EMPTY.
    alert_on_empty: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _alert_on_empty_names_known_collectors(self) -> "CollectorsConfig":
        """A name here that is not a collector alerts on NOTHING: the list is matched against the
        health report's source names, so `websearch` (or a renamed source) leaves the very source it
        was meant to watch silently dark. Fail at config load instead."""
        unknown = sorted(set(self.alert_on_empty) - set(COLLECTOR_NAMES))
        if unknown:
            raise ValueError(
                f"collectors.alert_on_empty names unknown collector(s) {unknown}; "
                f"valid names are {sorted(COLLECTOR_NAMES)}"
            )
        return self


_WEEKDAYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


def _is_cron_weekday(expression: str) -> bool:
    """`*` or one day, by name or by EventBridge number (Sunday is 1, so "6" and "FRI" are the same day): the two
    shapes with a fixed gap between runs, which the collection window, the URL ledger and the empty-digest alarm
    are sized from."""
    token = expression.strip().upper()
    return token == "*" or token in _WEEKDAYS or (token.isdigit() and 1 <= int(token) <= 7)


def _utc_offset_hours(timezone: str) -> int:
    """Whole-hour UTC offset of `timezone` right now, for turning the UTC cron hour into a local one.

    Read from the CURRENT moment rather than a fixed anchor date so a DST-observing deployment is
    judged against the offset it is actually running under."""
    offset = datetime.now(ZoneInfo(timezone)).utcoffset()
    return round(offset.total_seconds() / 3600) if offset else 0


# gpt-image sizes are "<width>x<height>"; anything else is rejected at config load rather than
# surfacing as an OpenAI 400 in the visual Lambda, hours later and only on the day it renders.
_IMAGE_SIZE_RE = re.compile(r"\d+x\d+")


class AvailabilityConfig(_StrictModel):
    """Where each candidate is offered and in which language, looked up before the editor writes: AWS's
    regional availability catalog and documentation (the public AWS Knowledge MCP server) and the region's
    Bedrock model list. An edition about AWS launches sets it; absent, nothing is looked up."""

    # The region the post reports on, as a code and as AWS names it.
    region: str
    region_name: str
    # The language whose support the post reports ("Korean").
    language: str


class PipelineConfig(_StrictModel):
    top_n: int = Field(default=5, ge=1)
    min_score: float = Field(default=0.6, ge=0.0, le=1.0)
    # Extra ranked candidates handed to the digest editor beyond top_n: it picks the strongest top_n
    # distinct stories from the pool, so the buffer is both its choice and its room to merge
    # same-event items. 0 hands over exactly top_n. At 3, same-event copies from different publishers
    # (one launch posted by the lab, a newsletter and two X accounts) left exactly top_n distinct
    # stories in the pool on 2 of 3 runs, so the editor had nothing to choose from.
    digest_candidate_buffer: int = Field(default=7, ge=0)
    # Days a published URL stays in the cross-day dedup ledger; an article seen within this
    # window is skipped so the digest doesn't re-summarize the same story days apart. At least 2:
    # a date-only web result falls inside two consecutive windows, and the ledger is what stops it
    # from shipping twice.
    published_url_ttl_days: int = Field(default=6, ge=2)
    # How many recent digest leads (and daily comics) to feed back into the prompts as "don't reuse these".
    recent_leads_window: int = Field(default=5, ge=0)
    # The other editions posting to the same Threads account ("" is the AI/ML edition). Their last day or
    # two of story titles, leads and implications join this edition's own, so one account does not run
    # the same story and thesis twice in a day.
    sibling_editions: list[str] = Field(default_factory=list)
    # A digest whose JSON the editor emits malformed is RE-ASKED before it is given up on: regeneration
    # is one Bedrock call, the alternative a day with no stories at all.
    digest_max_retries: int = Field(default=3, ge=1)
    digest_retry_backoff_sec: float = Field(default=5.0, ge=0)
    # Post-generation faithfulness pass: verify the digest's specific claims against the
    # source items and surgically revise unsupported ones (prompt rules alone couldn't
    # move the faithfulness score). Best-effort; disable to skip the extra LLM call.
    enable_grounding_check: bool = True
    # Each story's closing remark rewritten after the write from what a search finds on the established
    # theory, research, past cases and data it touches (application/evidence.py). The editor's prose budget
    # leaves evidence_remark_chars of each post for it. Measured 2026-11-21 (docs/decisions.md).
    evidence_remarks: bool = False
    evidence_remark_chars: int = Field(default=80, ge=0)
    # Facts on where each candidate is offered, added to its text before the editor writes (AvailabilityConfig).
    availability: AvailabilityConfig | None = None
    # Audience/domain the ranking and digest prompts target. Configurable so the pipeline can
    # be reused across domains without forking the prompts.
    # The field this edition covers, as the prompts name it ("AI/ML", "investing (...)").
    domain: str = "AI/ML"
    # Rules this edition adds to the digest editor's voice and to the research prompt (the investing
    # edition: no buy/sell calls, no targets of its own). Empty for the AI/ML edition, whose prompts
    # are then unchanged.
    domain_rules: str = ""
    # Closes every Threads root and research thread this edition posts (the investing disclaimer).
    # Code-owned, never trimmed: the lead budget and the research post budget make room for it.
    threads_footer: str = ""
    # The root's first line, e.g. "AWS AI/ML 새소식 ({start}~{end})": {start} and {end} are the first and last dates the run
    # covers (the digest date back over aws.days_between_runs), written as M/D. Empty (the default) adds nothing.
    threads_root_title: str = ""
    # Whether each story reply shows its provenance "(source · metrics)" after the title. Off for an edition whose
    # stories all come from one source (the weekly AWS edition: every item is AWS What's New), where it repeats.
    threads_source_line: bool = True
    # Code-owned label the Threads post puts before each story's closing remark ("내 생각: "), so the
    # narrator's view reads as the narrator's. Empty: none. Counted in every item's prose budget.
    implication_label: str = ""
    ranking_audience_description: str = "a daily digest aimed at practicing ML engineers"
    digest_audience_description: str = "Korean readers who follow AI news, engineers and curious non-specialists alike"
    # What a story's body covers, continuing "explain this story the way you would to a smart friend outside
    # the field". An edition knob: the investing wording (two or three figures said in words) won 18:4 both
    # orders and the same wording lost 9:13 for AI (docs/decisions.md 2026-12-13).
    digest_body_guidance: str = (
        ", using the room its PROSE BUDGET leaves: the context they need (who this is, what problem it is about), "
        "what happened, and why it matters."
    )
    # Continues the comic editor's "everything behaves as it would in real life". An edition knob: the investing
    # wording (a forecast or a claim drawn as someone saying it) won 15:7 on images against a 7:15 re-render
    # control, and the same sentence did not clear the AI control (10:12 vs 8:14; docs/decisions.md 2026-12-13).
    visual_claim_guidance: str = ""
    # What each story's closing remark and the lead say. Edition knobs like digest_body_guidance: the weekly AWS
    # edition states only the availability facts there and a plain headline sentence, with no view (owner's call
    # 2026-12-13). The defaults are the AI and investing editions' friendly wording (blind 2026-12-13: AI 16:6,
    # investing 12:10; docs/decisions.md). `{lead_budget}` is filled in by the generator.
    digest_implication_guidance: str = (
        "ONE short Korean sentence that takes a stance on THIS story and adds what the source itself does not say, "
        "not a general truth about the industry, said in friendly, plain words a reader can use (what it means for "
        "them), never a jab. It is the remark you would add next when telling that friend, in the "
        "body's plain voice, not a tagline or maxim; caveats, 'unverified' and 'self-reported' included, belong in "
        "the body. Never invent facts."
    )
    digest_lead_guidance: str = (
        "3-4 plain, concrete sentences, a standalone opening under {lead_budget} characters about items[0], the "
        "headline the image depicts: name that story in ONE assertive sentence a stranger could follow (the actual "
        "company / model / event — no label, no emoji), then land, in plain, friendly words, ONE thesis that "
        "items[0]'s implication does not already make: the wider arc it belongs to, when the trend context below "
        "supports one. The reader sees items[0] directly beneath, so ADD to it rather than re-telling it — no "
        "replay of its sequence and no repeat of its numbers."
    )
    # The narrator's voice for the digest lead and closing remarks, and the research agent's persona. An edition
    # sets its own; empty writes without a persona. The templates carry the original account's (a friendly
    # narrator who explains before judging and still takes a stance: docs/decisions.md 2026-12-13).
    digest_voice_guidance: str = ""
    # An optional countdown sentence that opens the lead, computed in code (never the LLM) from countdown_date so
    # it ticks daily: countdown_template ({days} remaining) before the date, countdown_after ({days} since) on and
    # after it. Off unless an edition sets a date and its wording (the templates show the original account's).
    countdown_date: str = ""
    countdown_template: str = ""
    countdown_after: str = ""
    item_text_max_tokens: int = Field(default=10000, ge=1)
    # Each item's text as the RANKER sees it, cut by characters (no CountTokens calls); unset is
    # item_text_max_tokens. Scoring needs the gist, the editor and the grounding check the full text: the
    # investing pool (426 items, many with full article pages or transcripts) sent the ranker 1.23M input
    # tokens a run, eleven times the AI/ML edition's.
    ranking_text_max_chars: int | None = Field(default=None, ge=1)
    ranking_batch_size: int = Field(default=40, ge=1)
    # Ranking Health emails only below this share of candidates scored; above it the loss is logged (the 30-day
    # cases sat at 87-88% from model parse failures, with nothing for the operator to do).
    ranking_alert_min_coverage: float = Field(default=0.8, ge=0.0, le=1.0)
    # How many ranking batches may be in flight against Bedrock at once. Unbounded fan-out threw
    # every batch at Converse simultaneously, so a large day self-throttled (ThrottlingException)
    # and dropped whole batches of candidates.
    ranking_max_concurrency: int = Field(default=4, ge=1)
    # A batch that fails is RETRIED before it is given up on: a single throttle used to silently
    # delete ~40 candidates from the day's pool with only a warning.
    ranking_max_retries: int = Field(default=3, ge=1)
    ranking_retry_backoff_sec: float = Field(default=5.0, ge=0)
    # Per-source seats in the candidate pool (top_n + digest_candidate_buffer), so every source's best
    # item above min_score reaches the editor; what ships is the editor's pick of the strongest.
    source_slots: dict[str, int] = Field(
        default_factory=lambda: {
            "web": 1,
            "x": 1,
            "rss": 1,
            "reddit": 1,
            "youtube": 1,
        }
    )
    max_per_origin: int = Field(default=1, ge=1)
    # An edition's extra sentence on how the editor picks its stories as a set (empty: the prompt is
    # unchanged). Only the investing edition sets one; it lost on AI days (docs/decisions.md).
    selection_guidance: str = ""
    # The editor must carry this many stories from these source types, the best-scored ones in the pool:
    # an analyst's or investor's own note or post over the press report of it. Research notes among them
    # get their full text (the note's PDF): the quota alone tied, with the text it won (docs/decisions.md).
    primary_quota: int = Field(default=0, ge=0)
    primary_source_types: list[SourceType] = Field(default_factory=list)
    # Score-calibration buckets the ranking prompt applies, injected as template text so
    # ops can retune the distribution without editing the prompt.
    # The ranker's lenses, one per line; the investing edition swaps in its own.
    ranking_criteria: str = (
        "1. Technical Substance — real depth in content body, not headline. Thin content scores low.\n"
        "2. Practitioner Value — would this change how an engineer works?\n"
        "3. Novelty — first reports, original analysis, new releases over rehashes. A story already in a recent "
        "digest (listed below) is a rehash unless the item reports a real new development on it.\n"
        "4. Industry Impact — competitive landscape shifts, funding, policy.\n"
        "5. Research Significance — notable papers with novel contributions.\n"
        "6. Source Authority — recognized researchers/institutions get a small bonus."
    )
    ranking_scoring_rubric: str = (
        "0.9+: field-defining. 0.8-0.89: very important. 0.7-0.79: notable. "
        "0.6-0.69: worth noting (digest bar). <0.6: low value."
    )
    trend_retention_days: int = Field(default=30, ge=1)
    trend_max_evidence: int = Field(default=5, ge=1)
    trend_max_active_trends: int = Field(default=10, ge=1)
    # Whether the editor's trend context carries each trend's latest note or only its title. The AI/ML
    # edition shows titles only: given the notes, its leads re-told yesterday's figures as the "wider arc".
    # Investing keeps the notes, whose market figures its editor uses (docs/decisions.md).
    trend_context_notes: bool = True
    trend_momentum_half_life_days: float = Field(default=7.0, gt=0)
    # The digest's delivery channel. Off until the Threads access token / user id are provisioned in SSM.
    enable_threads_post: bool = False
    # The ONE topic tag a Threads post may carry (Meta: 1-50 chars, no "." or "&"); it puts the root
    # post into that topic's feed and tag search. Replies carry none. Empty disables it.
    threads_topic_tag: str = Field(default="", pattern=r"^[^.&]{0,50}$")
    # Whether the visual Lambda draws a comic for the root post. Off: the edition posts text only, by design
    # (no render, no image cost, no TEXT-ONLY alert).
    enable_comic: bool = True
    # orientation -> gpt-image size. The art director picks the frame the editor's form needs (a grid
    # is portrait, a stacked strip tall). The KEYS are not free-form: they are the
    # VisualBrief orientation vocabulary, checked below.
    image_sizes: dict[str, str] = Field(
        default_factory=lambda: {
            "tall": "848x2544",
            "portrait": "1024x1536",
            "square": "1024x1024",
            "landscape": "1536x1024",
        }
    )
    # Bounds on the gpt-image HTTP call. The OpenAI SDK defaults (600s timeout x 2 retries) can
    # exceed the visual Lambda's 15-min budget; one 300s attempt leaves room for the single
    # moderation-softened re-render and still finishes inside the Lambda.
    visual_image_timeout_sec: int = Field(default=300, ge=10)
    # gpt-image quality tier, PINNED rather than left to OpenAI. Empty sends nothing, leaving its
    # "auto", which picks between tiers whose prices differ several-fold, so the bill is unpredictable
    # and the render log could only report `quality=auto->unreported`. It also decides how legible
    # the panels' Korean lines come out, which is not a choice to delegate. Typed, so a typo fails at
    # config load instead of surfacing as an OpenAI 400 inside the visual Lambda hours later.
    visual_image_quality: Literal["", "low", "medium", "high", "xhigh", "max", "auto"] = "xhigh"
    visual_image_max_retries: int = Field(default=0, ge=0)
    visual_synopsis_source_max_tokens: int = Field(default=2000, ge=1)
    # Budget for the HEADLINE story's body handed to the visual EDITOR, which writes the comic: given
    # only the title, the decisions that shape the image were made from a title.
    visual_editor_source_max_tokens: int = Field(default=2000, ge=1)
    # Audience/domain the visual prompts target. Configurable so the visual pipeline can
    # be reused across domains without forking the prompts.
    visual_audience_description: str = "a daily AI news digest read by engineers and curious non-specialists alike"
    # The language of every line rendered INSIDE the image.
    visual_on_image_language: str = "short, natural Korean"
    # The art style of every image; its physical half is what rendered comics got wrong.
    visual_style_aesthetic: str = (
        "a clean, modern, polished Korean webtoon style with confident linework, soft cel shading and a "
        "harmonious palette. Physically plausible staging in every panel: one eye level and floor "
        "plane, every person and object resting on a surface or held in a hand that actually grips it, "
        "sizes consistent with distance, no floating signs or props, no impossible stacking, nothing "
        "passing through anything else, natural anatomy with five-fingered hands, and a drawn face with "
        "eyes and an expression on every person, background figures included"
    )
    # An optional recurring mascot, the narrator drawn: it appears only when the editor sets use_character.
    # Off by default; an edition that turns it on supplies its reference sheet and its written description.
    visual_character_enabled: bool = False
    # The character reference sheet (front, three-quarter, side and expressions), passed to the image model with
    # every render that features the narrator so it looks the same every day. A path relative to the project
    # root; the Dockerfile copies assets/.
    visual_character_reference: str = ""
    # The narrator's description, appended to the art director's brief when it appears. Identity rides on a FEW
    # signature cues, not an exhaustive prop list: an over-specified sheet made every render converge on one
    # overfit image.
    visual_character_brief: str = ""
    # Prepended to the image prompt when the reference sheet rides along as an input image.
    visual_character_reference_note: str = (
        "The attached image is the character reference sheet for the recurring narrator. Wherever the narrator "
        "appears, draw them exactly as the sheet shows, in this comic's style. Do not reproduce the sheet itself."
    )

    @property
    def voice_with_rules(self) -> str:
        """The narrator's voice with the edition's rules after it (the investing digest must make no buy/sell
        call): one join for the editor and the evidence step."""
        return "\n".join(filter(None, (self.digest_voice_guidance, self.domain_rules.strip())))

    @model_validator(mode="after")
    def _a_primary_quota_names_its_sources(self) -> "PipelineConfig":
        if self.primary_quota and not self.primary_source_types:
            raise ValueError("pipeline.primary_quota needs pipeline.primary_source_types")
        if self.primary_quota >= self.top_n:
            raise ValueError("pipeline.primary_quota must leave the headline's choice open (below top_n)")
        return self

    @model_validator(mode="after")
    def _a_character_has_a_sheet_and_a_countdown_its_wording(self) -> "PipelineConfig":
        if self.visual_character_enabled and not (
            self.visual_character_reference and self.visual_character_brief and self.visual_character_reference_note
        ):
            raise ValueError(
                "pipeline.visual_character_enabled needs visual_character_reference, visual_character_brief and "
                "visual_character_reference_note "
                "(copy them from config/<edition>-template.yaml)"
            )
        if self.countdown_date and not self.countdown_template:
            raise ValueError("pipeline.countdown_date needs pipeline.countdown_template")
        if self.countdown_date:
            try:
                date.fromisoformat(self.countdown_date)
            except ValueError as e:
                raise ValueError(f"pipeline.countdown_date '{self.countdown_date}' is not a YYYY-MM-DD date") from e
        return self

    @model_validator(mode="after")
    def _source_slots_name_real_source_types(self) -> "PipelineConfig":
        """source_slots keys are matched against `item.source_type.value` in the ranker's guaranteed-
        slot pass, so a typo'd or renamed key matches no item and that source's seat silently vanishes.
        Fail at config load."""
        unknown = sorted(set(self.source_slots) - {source.value for source in SourceType})
        if unknown:
            raise ValueError(
                f"pipeline.source_slots names unknown source type(s) {unknown}; "
                f"valid keys are {sorted(source.value for source in SourceType)}"
            )
        return self

    @model_validator(mode="after")
    def _image_sizes_match_the_orientation_vocabulary(self) -> "PipelineConfig":
        """image_sizes is advertised as overridable, but its KEYS are the VisualBrief orientation
        vocabulary: the brief's orientation (a VisualOrientation) is looked up in this dict. A renamed or dropped key used to make every brief either fail
        validation or coerce to the default orientation, with no signal at all."""
        expected = set(VISUAL_ORIENTATIONS)
        actual = set(self.image_sizes)
        if actual != expected:
            raise ValueError(
                "pipeline.image_sizes keys must be exactly the visual orientation vocabulary "
                f"{sorted(expected)} (got {sorted(actual)}); the keys are what "
                "VisualBrief.orientation is validated against, so only the SIZES "
                "are tunable here"
            )
        bad_sizes = sorted(size for size in self.image_sizes.values() if not _IMAGE_SIZE_RE.fullmatch(size))
        if bad_sizes:
            raise ValueError(f"pipeline.image_sizes values must look like '1024x1536' (got {bad_sizes})")
        return self


class AgentConfig(_StrictModel):
    # Publishers of analyst and strategy research; non-empty enables the search_reports tool.
    report_search_domains: list[str] = Field(default_factory=list)
    # Enables the market data tools: market_quote (prices for stocks, indices, FX and crypto) and
    # analyst_ratings (consensus and dated rating and target changes).
    market_quotes: bool = False
    community_search_domains: list[str] = Field(
        default_factory=lambda: ["twitter.com", "x.com", "reddit.com", "news.ycombinator.com", "substack.com"]
    )
    search_result_limit: int = Field(default=5, ge=1)
    search_content_preview_chars: int = Field(default=300, ge=1)
    search_request_timeout: int = Field(default=30, ge=1)
    search_max_retries: int = Field(default=3, ge=1)
    search_retry_backoff_sec: int = Field(default=2, ge=0)
    search_paper_max_authors: int = Field(default=3, ge=1)
    search_paper_abstract_max_chars: int = Field(default=200, ge=1)
    # The persona's extra notes for a long report, one bullet each, after the generic ones (a voice's own
    # seasoning, e.g. how much wit). Empty: the generic adaptation only.
    research_voice_notes: list[str] = Field(default_factory=list)
    # Report length the agent follows as guidance (interpolated into its prompt; not a bound).
    research_target_words: int = Field(default=1500, ge=200)
    # HARD per-invocation bounds handed to the Strands agent loop (strands.types.agent.Limits),
    # checked at every turn boundary. Unlike the guidance knobs above these are enforced by the SDK:
    # the agent re-sends the whole conversation each cycle, so without them a
    # loop that never converges is unbounded in both cost and wall time. Generous enough that a
    # normal run (~breadth x iterations tool rounds) never trips one.
    research_max_turns: int = Field(default=40, ge=1)
    research_max_total_tokens: int = Field(default=2_000_000, ge=10_000)
    research_max_output_tokens: int = Field(default=100_000, ge=1_000)
    # Wall-clock bound on a whole run, its Threads publish included. The caps above bound cost, not time
    # (100k output tokens is 20-30 minutes of Opus), and AgentCore Runtime ends a synchronous request at
    # 15 minutes: past that the caller reported a failure while the run went on and could still post.
    # 13 minutes leaves the client its margin; a thread may only start with THREADS_PUBLISH_BUDGET_SEC left.
    research_max_seconds: int = Field(default=780, ge=60)
    # Hard cap on the number of Threads posts (root + replies) a research report may become.
    # Code-enforced so a report can't fan out into dozens of public posts. 10 keeps the thread at
    # about half a full report (~8700 chars); at 6 it could only keep facts by cutting explanation.
    research_max_threads_posts: int = Field(default=10, ge=1)
    # Hard cap on a single page's extracted text (read_url tool).
    research_content_cap_chars: int = Field(default=50000, ge=1000)
    # OG-image attachment (deep-research delivery only).
    og_image_timeout_sec: int = Field(default=10, ge=1)
    og_image_max_bytes: int = Field(default=8_000_000, ge=10_000)
    # Cap how many images one research run may stage, bounding per-invocation memory.
    research_max_staged_images: int = Field(default=4, ge=1)


class ModelsConfig(_StrictModel):
    """Which model each stage runs on. A stage not named in `stages` runs on its code default
    (`shared.models.STAGE_DEFAULTS`) or else on `default`. `registry` adds a model the built-ins lack, or
    overrides a built-in's flags or price; its flags must be verified against Converse like the built-ins'."""

    default: str = DEFAULT_MODEL
    stages: dict[ModelStage, str] = Field(default_factory=dict)
    registry: dict[str, LanguageModelInfo] = Field(default_factory=dict)
    # The comic's image model (OpenAI Images API). Sunburst over flare: the same token price, and it draws
    # brand logos correctly (docs/design.md).
    image: str = Field(default="gpt-image-2.5-sunburst", min_length=1)

    @model_validator(mode="after")
    def _every_model_is_registered(self) -> "ModelsConfig":
        """An unregistered id would fail only when its stage first runs, possibly mid-publish; the
        factory needs its flags (tool choice, effort, output cap) before it can build the model at all."""
        known = BUILTIN_MODELS.keys() | self.registry.keys()
        unknown = sorted({self.default, *self.stages.values()} - known)
        if unknown:
            raise ValueError(f"models: {unknown} are not registered; add them under models.registry")
        # A counter that cannot count falls back to characters for the whole run, silently reshaping every budget.
        counter = self.for_stage(ModelStage.TOKEN_COUNT)
        if not self.info(counter).supports_count_tokens:
            raise ValueError(f"models.stages.token-count: '{counter}' does not support Bedrock CountTokens")
        return self

    def for_stage(self, stage: ModelStage) -> str:
        return self.stages.get(stage) or STAGE_DEFAULTS.get(stage) or self.default

    def info(self, model_id: str) -> LanguageModelInfo:
        info = self.registry.get(model_id) or BUILTIN_MODELS.get(model_id)
        if info is None:
            raise KeyError(f"Model '{model_id}' is not registered; add it under models.registry")
        return info

    def in_use(self) -> dict[str, list[ModelStage]]:
        """Each model some stage runs on, with those stages."""
        used: dict[str, list[ModelStage]] = {}
        for stage in ModelStage:
            used.setdefault(self.for_stage(stage), []).append(stage)
        return used


class AWSConfig(_StrictModel):
    # The templates' region: every resource (state, memory, Lambdas) lives in one region, and the old
    # us-east-1 default sent a config without the key to look for the memory and the state there.
    region: str = "ap-northeast-2"
    bedrock_region: str = "us-west-2"
    profile: str = ""
    project_name: str = "omnisummary"
    stage: str = "dev"
    timezone: str = "Asia/Seoul"
    state_bucket_name: str = ""
    s3_prefix: str = ""
    # EventBridge cron is UTC. 10:00 UTC = 19:00 KST (daily 7pm).
    digest_cron_hour: str = "10"
    digest_cron_minute: str = "0"
    # EventBridge cron day-of-week, in UTC like the hour: "*" runs every day; "FRI" (or "6") once a week.
    # The collection window, the URL ledger and the empty-digest alarm follow the gap.
    digest_cron_weekday: str = "*"

    @model_validator(mode="after")
    def _weekday_is_days_or_every_day(self) -> "AWSConfig":
        if not _is_cron_weekday(self.digest_cron_weekday):
            raise ValueError(
                f"aws.digest_cron_weekday '{self.digest_cron_weekday}' must be '*' or one day such as 'FRI' or '6'"
            )
        return self

    @model_validator(mode="after")
    def _the_default_state_bucket_name_fits_s3(self) -> "AWSConfig":
        # <project>-<stage>-state-<12-digit account>-<region> must stay within S3's 63 characters.
        if (
            not self.state_bucket_name
            and len(f"{self.project_name}-{self.stage}-state-123456789012-{self.region}") > 63
        ):
            raise ValueError(
                "aws.project_name and aws.stage are too long for the default bucket name; set aws.state_bucket_name"
            )
        return self

    @property
    def days_between_runs(self) -> int:
        """Days between two scheduled digest runs: 1 for a daily edition, 7 for a weekly one."""
        return 1 if self.digest_cron_weekday.strip() == "*" else 7

    # Threads long-lived tokens expire after 60 days and can be refreshed once a day old. Weekly, so a
    # failed refresh is retried well inside the window: at 50 days one failure left the token to die
    # before the next attempt, and the rate counts from the rule's creation, not the token's issue.
    threads_token_refresh_days: int = Field(default=7, ge=1, le=59)
    # Monthly spend budget on everything tagged Project=<project_name> (0: none). The foundation stack
    # emails the alert address at 80% actual and 100% forecast, and on a daily cost anomaly worth a
    # day of this budget.
    monthly_budget_usd: float = Field(default=0.0, ge=0.0)
    # The IAM user the local X/YouTube sync runs as (its keys are the S3_SYNC_* in .env); the stack grants it
    # PutObject on the state prefix. Managed by hand, its policy pointed at the old bucket after the move.
    s3_sync_user: str = ""


EDITION_ENV = "OMNISUMMARY_EDITION"
# An edition name: it names the config file, the S3 prefix and the Lambdas.
EDITION_NAME = r"[a-z][a-z0-9]*"
# One process's model choice without editing a config file: "openai.gpt-6.2-sol" (models.default) or
# "default=<id> ranking=<id> image=<id>", space- or comma-separated, stage names from shared.models.ModelStage.
MODELS_ENV = "OMNISUMMARY_MODELS"


def with_model_overrides(config: "Config", raw: str) -> "Config":
    """`config` with OMNISUMMARY_MODELS applied; validated like the file (an unknown stage or an unregistered
    id fails here, not when its stage first runs)."""
    if not raw.strip():
        return config
    models = config.models.model_dump(mode="json")
    for pair in raw.replace(",", " ").split():
        key, sep, value = pair.partition("=")
        key, value = (key.strip(), value.strip()) if sep else ("default", key.strip())
        if key in ("default", "image"):
            models[key] = value
        else:
            models["stages"][key] = value
    logger.info("Models set by %s: %s", MODELS_ENV, raw.strip())
    return config.model_copy(update={"models": ModelsConfig.model_validate(models)})


def local_editions(config_dir: Path | None = None) -> list[str]:
    """The editions beside the AI/ML one that have a local config/<edition>.yaml (templates excluded), sorted:
    the one discovery deploy.py, release.sh, cost_report, put_inference_profiles, eval_harness and the image
    check share, so a new edition is picked up everywhere at once."""
    directory = config_dir or Path(__file__).resolve().parent.parent / "config"
    return sorted(
        path.stem for path in directory.glob("*.yaml") if path.stem != "config" and not path.stem.endswith("-template")
    )


class Config(_StrictModel):
    # Which edition this config is ("" is the AI/ML digest). One codebase runs several editions, each
    # from its own config/<edition>.yaml with its own state prefix and memory sessions.
    edition: str = Field(default="", pattern=rf"^({EDITION_NAME})?$")
    collectors: CollectorsConfig = Field(default_factory=CollectorsConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    aws: AWSConfig = Field(default_factory=AWSConfig)

    @model_validator(mode="after")
    def _lookback_reaches_the_previous_run(self) -> "Config":
        """Every source's lookback_hours must reach back to the PREVIOUS run, or a slice of every
        single day appears in no digest ever.

        The cutoff is anchored at midnight at the END of the digest date (`resolve_digest_window`),
        but the run happens hours BEFORE that midnight. With `lookback_hours: 24` on every source
        (COLLECTOR_NAMES) against a 19:00 KST cron, everything published 19:00-24:00 KST was still
        unpublished when that day's run collected and already before the next run's cutoff. The
        required minimum is therefore `24 * <days between runs> + 24 - <run hour, local>` (48 - the hour
        for a daily edition): the span from the previous run's clock time to this run's reference time.

        Widening is safe rather than duplicative because cross-day repeats are excluded by identity,
        not by the window (`PublishedUrlLedger` plus recent AgentCore snapshots), and it restores the
        park files' 'stale beats empty' contract: with a 24h window a STALE park file's dated items
        were all older than the cutoff, so the source reported STALE carrying zero items.

        Skipped when the cron hour is not a single integer: a multi-run expression has no one gap."""
        days = self.aws.days_between_runs
        if not self.aws.digest_cron_hour.isdigit():
            return self
        run_hour_local = (int(self.aws.digest_cron_hour) + _utc_offset_hours(self.aws.timezone)) % 24
        minimum = 24 * days + 24 - run_hour_local
        short = {
            name: hours
            for name in sorted(COLLECTOR_NAMES)
            if (source := getattr(self.collectors, name)).enabled and (hours := source.lookback_hours) < minimum
        }
        if short:
            raise ValueError(
                f"collectors {short} look back less than the {minimum}h between the "
                f"{run_hour_local:02d}:00 {self.aws.timezone} run and the previous one; items published "
                "after a run and before the next cutoff would appear in no digest at all"
            )
        return self

    @model_validator(mode="after")
    def _research_voice_notes_season_a_persona(self) -> "Config":
        if self.agent.research_voice_notes and not self.pipeline.digest_voice_guidance:
            raise ValueError("agent.research_voice_notes season a persona: set pipeline.digest_voice_guidance too")
        return self

    @model_validator(mode="after")
    def _url_ledger_outlives_the_gap_between_runs(self) -> "Config":
        """The published-URL ledger must still hold the previous run's stories when the next run collects: the
        window reaches back past that run (see above), so a story it shipped would otherwise ship again."""
        days = self.aws.days_between_runs
        if self.pipeline.published_url_ttl_days - 1 < days:
            raise ValueError(
                f"pipeline.published_url_ttl_days ({self.pipeline.published_url_ttl_days}) must exceed the "
                f"{days} day(s) between runs, or the previous run's stories ship again"
            )
        return self

    @classmethod
    def from_yaml(cls, file_path: str) -> "Config":
        with open(file_path, encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        return cls(**config_data if config_data else {})

    @classmethod
    def load(cls, edition: str | None = None) -> "Config":
        """The deployed config: `config/config.yaml` (`config/<edition>.yaml` for an edition, by default
        the one OMNISUMMARY_EDITION names), falling back to the tracked template.

        Returning bare code defaults for a missing file was silent and wrong. config.yaml is
        gitignored, the Dockerfile COPYs config/, so a clean-checkout image — which is exactly what
        CI builds and validates — resolved to empty rss/reddit/youtube lists and region us-east-1 and
        started up perfectly happily. The first sign was a digest with no stories.

        The template is tracked and always present, so it is a real config rather than nothing: the
        source lists are placeholders, but every knob is the shipped one and the WARNING names what
        happened. With neither file there is nothing to deploy, and load() says so. Inside AWS the fallback
        is refused: an image built from a checkout without config.yaml would otherwise collect from the
        placeholders, rank and publish a thin digest with only a log line to show for it."""
        load_dotenv()
        config_dir = Path(__file__).parent.parent / "config"
        edition = (os.environ.get(EDITION_ENV, "") if edition is None else edition).strip()
        # Checked before it names a file: the research Runtime takes the edition from the request.
        if edition and not re.fullmatch(EDITION_NAME, edition):
            raise ValueError(f"Edition name {edition!r} is not lowercase letters and digits")
        stem = edition or "config"
        config_path = config_dir / f"{stem}.yaml"
        overrides = os.environ.get(MODELS_ENV, "")
        if config_path.exists():
            config = cls.from_yaml(str(config_path))
            if config.edition != edition:
                raise ValueError(f"'{config_path}' declares edition '{config.edition}', but '{edition}' was asked for")
            return with_model_overrides(config, overrides)
        if is_running_in_aws():
            raise FileNotFoundError(
                f"'{config_path}' is missing from the deployed image; rebuild it from a checkout that has it."
            )
        template_path = config_dir / f"{stem}-template.yaml"
        if not template_path.exists():
            raise FileNotFoundError(
                f"No config found: neither '{config_path}' nor '{template_path}' exists. "
                f"Copy config/{stem}-template.yaml to config/{stem}.yaml and fill it in."
            )
        logger.warning(
            "'%s' is missing; falling back to the tracked template '%s'. Its source lists are the "
            "template's, not the operator's (the investing template carries real feeds and collects).",
            config_path,
            template_path,
        )
        return with_model_overrides(cls.from_yaml(str(template_path)), overrides)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Process-wide cached Config for the SSM secret helpers in adapters/aws.py, whose many callers
    hold no config. Everything else is handed its Config by the composition root. Tests clear the
    cache via an autouse fixture in tests/conftest.py."""
    return Config.load()
