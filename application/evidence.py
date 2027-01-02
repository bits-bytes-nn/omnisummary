"""Background evidence for the closing remarks: per shipped story, what a search finds on the established theory,
research, precedents and data it touches. The remark is argued from it, and the grounding pass checks against
it, so a cited theory or figure is one a search actually returned."""

from __future__ import annotations

import asyncio
from collections import Counter

from application.ports import LanguageModels, ResearchSources
from application.prompts import EvidenceQueryPrompt
from domain.aggregator import normalize_url
from domain.models import CollectedItem, EvidenceQueries, EvidenceQuery
from shared import logger
from shared.config import PipelineConfig
from shared.models import ModelStage

# How much of each story the query writer reads to decide what to search: its opening is enough.
_STORY_TOKENS = 500


async def gather_evidence(
    config: PipelineConfig, models: LanguageModels, sources: ResearchSources, items: list[CollectedItem]
) -> dict[str, str]:
    """Background evidence per story, keyed by normalized URL. A failed search leaves that story without
    evidence; it never fails the digest."""
    try:
        stories = "\n\n".join(
            f"[{i + 1}] {it.title}\n{models.truncate_to_tokens(it.text, _STORY_TOKENS)}" for i, it in enumerate(items)
        )
        llm = models.get_model(ModelStage.EVIDENCE_QUERIES).with_structured_output(
            EvidenceQueries, method="json_schema"
        )
        reply = await (EvidenceQueryPrompt.get_prompt() | llm).ainvoke({"domain": config.domain, "stories": stories})
        answer = EvidenceQueries.model_validate(reply)
    except Exception:
        logger.warning("Evidence queries failed; the remarks stay the editor's", exc_info=True)
        return {}
    queries = {query.index: query for query in answer.queries}
    if not queries.keys() & set(range(1, len(items) + 1)):
        logger.warning("No evidence query named a story it belongs to; the remarks stay the editor's")

    async def one(i: int, item: CollectedItem) -> tuple[str, str]:
        q = queries.get(i + 1, EvidenceQuery(index=i + 1))
        searches = [
            (label, query, search)
            for label, query, search in (
                ("Web", q.web.strip(), sources.web_search),
                ("Papers", q.papers.strip(), sources.paper_search),
            )
            if query
        ]
        found = await asyncio.gather(*(search(query) for _, query, search in searches), return_exceptions=True)
        # The port's results carry one "URL:" line each; a miss or a failure is text without one.
        blocks = [
            f"{label} ({query}):\n{text}"
            for (label, query, _), text in zip(searches, found, strict=True)
            if isinstance(text, str) and "URL:" in text
        ]
        return normalize_url(item.url), "\n\n".join(blocks)

    failed_before = Counter(sources.failures)
    pairs = await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))
    evidence = {url: text for url, text in pairs if text}
    logger.info("Background evidence for %d of %d stories", len(evidence), len(items))
    # A failed search reads like one that found nothing, so the remarks quietly stay the editor's: OpenAlex
    # answered every keyless call 429 for days with no trace beyond a per-call line.
    if failed := Counter(sources.failures) - failed_before:
        logger.warning("Evidence searches failed: %s", ", ".join(f"{name} x{n}" for name, n in sorted(failed.items())))
    return evidence
