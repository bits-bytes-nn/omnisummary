"""The composition root: the one place that builds adapters and wires them into the application.

The entrypoints (the Lambda handlers, main.py, research_cli.py, recall_cli.py, the scripts) get the
application's collaborators from here, so the core never constructs an AWS, Threads or OpenAI client
itself, and a test hands it fakes instead. An entrypoint's own one-off glue stays in it: the digest
handler's Lambda invoke of the visual, the token refresh handler's Graph and SSM calls, the research
CLI's Strands agent, main.py's --pin-url fetch."""

from __future__ import annotations

import functools
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

from adapters.aws import session as aws_session
from adapters.aws_knowledge import AwsKnowledgeAvailability
from adapters.bedrock import BedrockLanguageModelFactory
from adapters.collectors import (
    AWSWhatsNewCollector,
    HackerNewsCollector,
    NaverResearchCollector,
    RSSCollector,
    RSSHubCollector,
    WebSearchCollector,
    YouTubeCollector,
)
from adapters.collectors.naver_research import note_text as research_note_text
from adapters.memory import create_memory_store
from adapters.openai_images import OpenAIImageRenderer
from adapters.research_backends import WebResearchSources, access_controlled
from adapters.state_store import create_state_store
from adapters.threads import ThreadsGateway
from application.daily_visual import DailyVisualMaker
from application.digest_pipeline import PipelineRun, run_pipeline
from application.ports import (
    AvailabilityFacts,
    ContentSource,
    LanguageModels,
    MemoryStore,
    NoteText,
    PaidPageCheck,
    ResearchSources,
    StateStore,
)
from application.research import ResearchPorts
from domain.models import CollectedItem
from shared import Config, logger


def language_models(config: Config) -> BedrockLanguageModelFactory:
    """Bedrock in config.aws.bedrock_region, on the configured profile where it resolves (a developer
    laptop) and on ambient credentials everywhere else (the Lambdas)."""
    session = aws_session(config.aws, config.aws.bedrock_region)
    return BedrockLanguageModelFactory(
        aws=config.aws, models=config.models, boto_session=session, region_name=config.aws.bedrock_region
    )


def paid_check() -> PaidPageCheck:
    return functools.partial(access_controlled, refusals=False)


def note_text(config: Config) -> NoteText:
    # A character is at most about one token, so the editor's per-item token budget bounds what is worth reading.
    return functools.partial(
        research_note_text,
        timeout=config.collectors.naver_research.request_timeout,
        max_chars=config.pipeline.item_text_max_tokens,
    )


def state_store(config: Config) -> StateStore:
    """S3 when a state bucket is configured (STATE_BUCKET, else config.aws.state_bucket_name), else the
    local digest_state directory."""
    return create_state_store(config)


def memory_store(config: Config, base_dir: Path | None = None, *, edition: str | None = None) -> MemoryStore:
    """The stack's AgentCore Memory (MEMORY_ID, or found by name for a local run), else the local
    store under `base_dir`; `edition` reads another edition's snapshots. Raises MemoryReadError when the
    lookup itself fails."""
    return create_memory_store(config, base_dir, edition=edition)


def sibling_memory_stores(config: Config) -> list[MemoryStore]:
    """The memory stores of the other editions on this Threads account (pipeline.sibling_editions)."""
    return [memory_store(config, edition=edition) for edition in config.pipeline.sibling_editions]


def collector_registry(
    config: Config, models: LanguageModels
) -> dict[str, tuple[Callable[..., ContentSource], Any, dict]]:
    """collector name -> (class, its config, extra constructor kwargs).

    The keys are COLLECTOR_NAMES, which is also what `collectors.alert_on_empty` is validated
    against — a source this registry names but that vocabulary doesn't could never be watched for
    going dark."""
    return {
        "aws_whats_new": (AWSWhatsNewCollector, config.collectors.aws_whats_new, {}),
        "naver_research": (NaverResearchCollector, config.collectors.naver_research, {}),
        "hacker_news": (HackerNewsCollector, config.collectors.hacker_news, {}),
        "rsshub": (RSSHubCollector, config.collectors.rsshub, {}),
        "rss": (RSSCollector, config.collectors.rss, {}),
        "web_search": (
            WebSearchCollector,
            config.collectors.web_search,
            {"models": models, "domain": config.pipeline.domain},
        ),
        "youtube": (YouTubeCollector, config.collectors.youtube, {}),
    }


def collectors(
    config: Config,
    models: LanguageModels,
    sources: list[str] | None = None,
    *,
    reference_time: datetime | None = None,
) -> list[tuple[str, ContentSource]]:
    """The (name, collector) pairs to run: the enabled ones, or the named ones that are enabled, in
    the order named. Each gets the run's reference time (None: now)."""
    registry = collector_registry(config, models)
    names = [name for name, (_, cfg, _kw) in registry.items() if cfg.enabled] if sources is None else sources
    built: list[tuple[str, ContentSource]] = []
    for name in names:
        if name not in registry:
            logger.warning("Unknown source: '%s'", name)
            continue
        collector_cls, collector_cfg, kwargs = registry[name]
        if not collector_cfg.enabled:
            logger.info("Skipping disabled source: '%s'", name)
            continue
        built.append((name, collector_cls(collector_cfg, **kwargs, reference_time=reference_time)))
    return built


async def pinned_items(urls: list[str], config: Config) -> list[CollectedItem]:
    """The operator's --pin-url pages as collected items (YouTube through the transcript path)."""
    from adapters.collectors.web_search import fetch_pinned_items

    return await fetch_pinned_items(urls, config.collectors.youtube)


async def threads_insights(days: int) -> list[dict]:
    """The account's posts of the last `days` days with their reader counts (read-only)."""
    from adapters.threads import recent_post_insights

    return await recent_post_insights(days)


def threads(config: Config) -> ThreadsGateway:
    return ThreadsGateway(config)


def image_renderer(config: Config) -> OpenAIImageRenderer:
    return OpenAIImageRenderer(
        image_model=config.models.image,
        image_quality=config.pipeline.visual_image_quality,
        timeout_sec=config.pipeline.visual_image_timeout_sec,
        max_retries=config.pipeline.visual_image_max_retries,
    )


def optional_state_store(config: Config) -> StateStore | None:
    """The state store, or None when it cannot be built: the digest still publishes without it."""
    try:
        return create_state_store(config)
    except Exception:
        logger.error("State store unavailable (init failed); publishing without the Threads ledger", exc_info=True)
        return None


def daily_visual_maker(config: Config, models: BedrockLanguageModelFactory | None = None) -> DailyVisualMaker:
    return DailyVisualMaker(
        config,
        models or language_models(config),
        optional_state_store(config),
        threads(config),
        image_renderer(config),
    )


def research_sources(config: Config) -> ResearchSources:
    """The digest's evidence searches (pipeline.evidence_remarks), logged apart from deep research."""
    return WebResearchSources(config, usage_stage="evidence-search")


def availability_facts(config: Config) -> AvailabilityFacts | None:
    """Where the candidates are offered, for an edition that reports it (pipeline.availability); None otherwise."""
    availability = config.pipeline.availability
    return AwsKnowledgeAvailability(availability, config.aws) if availability is not None else None


def research_ports(config: Config) -> ResearchPorts:
    """A research run's reading, its Threads account, the fact check's model and the read-only stores
    its recall tools use. The models are built here, each store once, on first use."""
    return ResearchPorts(
        sources=WebResearchSources(config),
        threads=threads(config),
        models=language_models(config),
        state_store=functools.cache(lambda: state_store(config)),
        memory_store=functools.cache(lambda: memory_store(config)),
    )


async def digest_run(
    config: Config,
    models: BedrockLanguageModelFactory,
    items: list[CollectedItem],
    digest_date: date,
    *,
    state_store: StateStore,
    dry_run: bool = False,
) -> PipelineRun | None:
    """run_pipeline with the adapters it reads beside the collected items (the edition's memory, the other
    editions' memory, the paid check, the note reader, the evidence searches and the edition's availability
    lookup), for the digest Lambda and main.py alike: the two carried the same call."""
    return await run_pipeline(
        config,
        models,
        items,
        digest_date,
        state_store=state_store,
        memory_store=lambda: memory_store(config),
        sibling_memory=lambda: sibling_memory_stores(config),
        paid_check=paid_check(),
        note_text=note_text(config),
        research=research_sources(config),
        availability=availability_facts(config),
        dry_run=dry_run,
    )
