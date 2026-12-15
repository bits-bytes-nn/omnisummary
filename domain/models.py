from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from enum import Enum
from typing import Any, NamedTuple

from pydantic import BaseModel, Field, StrictInt, model_validator

from shared.constants import SourceType, VisualOrientation


def generate_item_id(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:16]


class CollectedItem(BaseModel):
    item_id: str = ""
    source_type: SourceType
    title: str
    url: str
    text: str = ""
    author: str | None = None
    published_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # An operator's --pin-url: bypasses cross-day dedup, takes a pool seat and must ship.
    pinned: bool = False
    # One of the edition's primary-quota stories the editor must carry.
    primary: bool = False
    # False for a source whose page the post must not link (the source line still names it).
    show_link: bool = True

    @model_validator(mode="before")
    @classmethod
    def lift_stored_flags(cls, data: Any) -> Any:
        """Pools and snapshots stored before the flags were fields carry them as metadata keys."""
        if isinstance(data, dict) and isinstance(meta := data.get("metadata"), dict):
            if legacy := meta.keys() & {"pinned", "primary", "hide_link"}:
                meta = {k: v for k, v in meta.items() if k not in legacy}
                lifted = dict(data, metadata=meta)
                lifted.setdefault("pinned", bool(data["metadata"].get("pinned")))
                lifted.setdefault("primary", bool(data["metadata"].get("primary")))
                lifted.setdefault("show_link", not data["metadata"].get("hide_link"))
                return lifted
        return data

    @model_validator(mode="after")
    def ensure_item_id(self) -> CollectedItem:
        if not self.item_id and self.url:
            self.item_id = generate_item_id(self.url)
        return self

    def __hash__(self) -> int:
        return hash(self.url)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CollectedItem):
            return False
        return self.url == other.url


class RankedItem(BaseModel):
    item: CollectedItem
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class DigestItem(BaseModel):
    """One story in the digest, as plain prose. The Threads renderer lays it out; the LLM never
    writes markup itself."""

    title: str  # Korean display title
    url: str
    source_tag: str = ""  # e.g. "r/LocalLLaMA", "@karpathy", "arxiv.org" — set by code
    metrics: str = ""  # e.g. "조회 12,000" — set by code
    body: str  # 2-4 sentences: what it is and why it matters
    implication: str = ""  # one sharp closing line (Gruber voice): the narrator's own view
    # What outside work the view argues from (one sentence naming who found what), and the search result it came
    # from: kept apart from the view so the post can label only the view as the narrator's, and stored so a
    # citation can be checked later. Empty when the editor's remark stands on the story alone.
    evidence: str = ""
    evidence_url: str = ""
    # False for a source whose page the post must not link (the source line still names it); set by code.
    show_link: bool = True


class DigestContent(BaseModel):
    """Structured digest the digest LLM returns. `lead` is the columnist take connecting
    the headline to its trend arc; the headline is items[0], the story the lead is about and the
    one the daily visual depicts."""

    lead: str
    items: list[DigestItem] = Field(default_factory=list)


class RankingHealth(BaseModel):
    """How complete the ranking pass was: how many batches failed every retry, and how many of the
    day's candidates ended up scored.

    A partly-ranked pool is not a failed run — the digest still publishes off what did rank — but it
    must not read as a clean success either: a throttled batch silently deletes ~40 candidates from
    the day, which is invisible in the digest itself."""

    batches_total: int = 0
    batches_failed: int = 0
    items_total: int = 0
    items_scored: int = 0
    items_lost: int = 0
    # Batches that parsed to nothing and were split, with a half that still failed.
    batches_partly_lost: int = 0

    @property
    def coverage(self) -> float:
        """Share of the day's candidates that ended up scored; 1.0 when there was nothing to rank."""
        return self.items_scored / self.items_total if self.items_total else 1.0

    @property
    def degraded(self) -> bool:
        """True when candidates were LOST: a batch that failed every retry, or a split batch whose half did."""
        return self.batches_failed > 0 or self.batches_partly_lost > 0

    def summary(self) -> str:
        return (
            f"{self.batches_failed}/{self.batches_total} ranking batches failed permanently"
            + (f", {self.batches_partly_lost} lost half of a split batch" if self.batches_partly_lost else "")
            + "; "
            f"{self.items_lost} of {self.items_total} candidates never reached the digest "
            f"({self.items_scored} scored, coverage {self.coverage:.0%})"
        )


class DigestResult(BaseModel):
    digest_text: str
    # Defaults to [] so the memory snapshot can persist the digest result WITHOUT re-embedding
    # the ranked list (it's stored once at the snapshot's top level); load rebuilds it there.
    ranked_items: list[RankedItem] = Field(default_factory=list)
    content: DigestContent | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Set by the pipeline after ranking, so the delivery/alerting layer can report a digest built on
    # an incomplete candidate pool. None means "not recorded" (older snapshots, direct construction).
    ranking_health: RankingHealth | None = None
    # The grounding check failed or its answer could not be applied: the content shipped unchecked.
    grounding_skipped: bool = False
    # Background evidence per shipped story's URL, for the eval judge; never persisted with the snapshot.
    evidence: dict[str, str] = Field(default_factory=dict, exclude=True)
    # The editor's draft before the evidence step, so an eval can replay that step alone; never persisted.
    editor_content: DigestContent | None = Field(default=None, exclude=True)
    # How the availability step went (pipeline.availability), for the Source Health alert; never persisted.
    availability_health: SourceHealth | None = Field(default=None, exclude=True)


class VisualBrief(BaseModel):
    # Optional: the title only feeds a log line, so requiring it could only cost the day's visual.
    title: str = ""
    # The Images API limit for the GPT image models (4000 is dall-e-3's): a multi-panel brief overran it.
    prompt: str = Field(min_length=1, max_length=32000)
    # Required, no default: a default let a brief that left the field out silently become portrait,
    # and the visual pipeline then recorded that fallback as if it had been chosen.
    orientation: VisualOrientation
    # Posted as the image's alt text: the strip's Korean dialogue otherwise exists only as pixels.
    alt_text: str = Field(
        default="",
        description="The comic for a screen reader, in Korean: one sentence per panel, with its line of dialogue.",
    )


def _without_nulls(data: object) -> object:
    """A model's JSON null means it left the field out, so the field keeps its default."""
    return {k: v for k, v in data.items() if v is not None} if isinstance(data, dict) else data


class VisualPlan(BaseModel):
    """The visual editor's plan for the day's comic. Pydantic reads a STRING "false" as False: read by
    truthiness, an editor that wrote it silently killed the day's visual."""

    _drop_nulls = model_validator(mode="before")(_without_nulls)

    skip: bool = False
    use_character: bool = False
    instruction: str = ""


class RecentComic(BaseModel):
    """One entry of the recent-comics log the editor is shown so today's comic does not repeat it."""

    date: str
    orientation: str = ""
    comic: str = ""


class FactIssue(BaseModel):
    """A thread claim the research fact check found its cited source does not support."""

    _drop_nulls = model_validator(mode="before")(_without_nulls)

    post: int | str = "?"
    claim: str = Field(min_length=1)
    source_says: str = ""


class RankingEntry(BaseModel):
    item: StrictInt = Field(description="The `=== Item N ===` number the item was shown with.")
    score: float
    reasoning: str = ""


class Rankings(BaseModel):
    """One ranking batch's scores, as Bedrock constrained output."""

    rankings: list[RankingEntry] = Field(default_factory=list)


class StoryGroups(BaseModel):
    """The same-story grouping verdict, as Bedrock constrained output."""

    same_story: list[list[StrictInt]] = Field(
        default_factory=list,
        description="One list of candidate numbers per story that two or more candidates report.",
    )


class EvidenceRemark(BaseModel):
    """One story's closing remark rebuilt from background evidence; all three empty when no finding fits."""

    index: int
    evidence_url: str = ""
    evidence: str = ""
    view: str = ""


class EvidenceRemarks(BaseModel):
    """The evidence step's answer, as Bedrock constrained output."""

    remarks: list[EvidenceRemark] = Field(default_factory=list)


class AvailabilityMatch(BaseModel):
    """What one candidate announces, named as AWS's own lists name it. `title` echoes the candidate's, so an
    answer attached to the wrong candidate is dropped."""

    index: int
    title: str = ""
    catalog_names: list[str] = Field(default_factory=list)
    parent_catalog_names: list[str] = Field(default_factory=list)
    announces_bedrock_model: bool = False
    bedrock_model_ids: list[str] = Field(default_factory=list)
    docs_query: str = ""
    docs_product: str = ""
    docs_feature: str = ""
    # The announcement's own region claim, read by the matcher from its text: the catalog name of the parent whose
    # every Region the announcement says it ships in ("available in all Regions where Amazon SES is offered"), or
    # empty when it names specific Regions or none.
    all_regions_of: str = Field(
        default="",
        description=(
            "Catalog name of the parent service when the announcement says the feature is available in ALL Regions "
            "where that parent is offered; empty when it lists specific Regions or says nothing about Regions."
        ),
    )
    # The other blanket claim: "available in all commercial AWS Regions" (or "all AWS Regions") with no list.
    all_commercial_regions: bool = Field(
        default=False,
        description=(
            "True when the announcement says the feature is available in all commercial AWS Regions (or all AWS "
            "Regions) without listing them; false when it lists specific Regions or says nothing about Regions."
        ),
    )


class AvailabilityMatches(BaseModel):
    """The availability matcher's answer, as Bedrock constrained output."""

    matches: list[AvailabilityMatch] = Field(default_factory=list)


class ImageAsset(BaseModel):
    """A representative image downloaded from a source page (its og:image / twitter:image),
    carried through to Threads delivery. `source_url` is the article the image belongs
    to (shown for attribution); `image_url` is where the image bytes came from."""

    data: bytes
    source_url: str
    image_url: str
    content_type: str = "image/png"
    alt: str = ""


class ThreadsDelivery(NamedTuple):
    """How much of the intended post set actually landed. `posted`/`expected` count the ROOT plus
    one per reply, so a 5-story digest is 6 expected posts.

    Deliberately NOT a bool: "the root went up" and "the digest went up" are different outcomes,
    and a partial reply chain (4 of 6 posts) used to be reported as plain success.
    CALLERS: a NamedTuple is ALWAYS truthy, so never branch on the value itself — use `published`.
    """

    posted: int
    expected: int
    # Whether the root that went up actually carried the day's image. Defaults to False so every
    # existing construction (a failure verdict, a research report) is unchanged; the visual Lambda
    # alerts on it, because "posted 6/6" says nothing about a text-only fallback that
    # silently dropped the visual.
    with_image: bool = False
    # Nothing is KNOWN to have posted, but the root may be live: its publish step failed in a way
    # that can come back for a post that went up (an error status, a timeout). Callers keep the
    # date's marker so a replay cannot post a second root.
    uncertain: bool = False
    # The live root, and replies Threads published as standalone posts instead: the
    # operator's alert names them, because only they can delete one or reply the story by hand.
    root_id: str = ""
    detached: tuple[str, ...] = ()
    # Meta's error for a post set that failed ("code 190, subcode 463, OAuthException"): an expired or revoked
    # token reads the same as any failure otherwise, and its replay fails the same way every time.
    error: str = ""
    # The replies that landed under the root: with root_id, every post the day put on the account (the operator
    # deletes them all before a re-post; deleting the root alone leaves them on the profile).
    reply_ids: tuple[str, ...] = ()

    @property
    def published(self) -> bool:
        """True when what landed is usable: the root, plus at least one reply when replies were
        intended. An all-replies-failed root is a lone image with no stories, never a digest."""
        return self.posted > 1 if self.expected > 1 else self.posted > 0

    @property
    def partial(self) -> bool:
        """Published, but some intended posts are missing — the reader sees a truncated chain."""
        return self.published and self.posted < self.expected

    def summary(self) -> str:
        return f"{self.posted}/{self.expected} posts"


class TrendEvidence(BaseModel):
    date: str  # YYYY-MM-DD, stamped by code from the digest date (never the LLM)
    summary: str


class Trend(BaseModel):
    id: str  # stable slug; identity survives title rephrasing
    title: str
    first_seen: str = ""
    last_seen: str = ""
    evidence: list[TrendEvidence] = Field(default_factory=list)

    def momentum(self, today: date, half_life_days: float) -> float:
        # Recency-decayed evidence count: each piece of evidence contributes
        # 0.5 ** (age_days / half_life). Recent, frequently-cited trends rank highest.
        total = 0.0
        for ev in self.evidence:
            try:
                age = (today - date.fromisoformat(ev.date)).days
            except ValueError:
                continue
            if age < 0:
                age = 0
            total += 0.5 ** (age / half_life_days)
        return total


class TrendMemory(BaseModel):
    trends: list[Trend] = Field(default_factory=list)

    def by_id(self, trend_id: str) -> Trend | None:
        return next((t for t in self.trends if t.id == trend_id), None)


class SourceStatus(str, Enum):
    OK = "ok"
    EMPTY = "empty"
    FAILED = "failed"
    # The source served items from its S3 park file, but that file is too old (a stalled local
    # sync) or could not be read at all. The run still produced items, so it is not a FAILURE —
    # but it must not read as a healthy OK either, which is how a dead cron stayed invisible.
    STALE = "stale"
    # The source produced items, on time, from only a FRACTION of its inputs (most of its feeds
    # failed). Also not a failure and not OK: a source can shrink from 40 accounts to 3 and still
    # look perfectly healthy, which is how X quietly stopped contributing.
    DEGRADED = "degraded"


class SourceHealth(BaseModel):
    name: str
    item_count: int = 0
    status: SourceStatus = SourceStatus.OK
    detail: str | None = None


class HealthReport(BaseModel):
    sources: list[SourceHealth] = Field(default_factory=list)

    @property
    def failed_sources(self) -> list[str]:
        return [s.name for s in self.sources if s.status == SourceStatus.FAILED]

    @property
    def stale_sources(self) -> list[str]:
        return [s.name for s in self.sources if s.status == SourceStatus.STALE]

    @property
    def degraded_sources(self) -> list[str]:
        return [s.name for s in self.sources if s.status == SourceStatus.DEGRADED]

    @property
    def empty_sources(self) -> list[str]:
        """Sources that ran cleanly and returned NOTHING. Not a failure on its own (reddit/x are
        legitimately quiet some days), so callers decide which of these matter — see
        CollectorsConfig.alert_on_empty."""
        return [s.name for s in self.sources if s.status == SourceStatus.EMPTY]

    def watched_empty(self, watched: list[str] | None) -> list[str]:
        """The empty sources among `watched` (CollectorsConfig.alert_on_empty): the dark ones that matter."""
        names = set(watched or [])
        return [name for name in self.empty_sources if name in names]

    def summary(self) -> str:
        return "\n".join(
            f"[{s.status.value.upper()}] {s.name}: {s.item_count} items" + (f" — {s.detail}" if s.detail else "")
            for s in self.sources
        )
