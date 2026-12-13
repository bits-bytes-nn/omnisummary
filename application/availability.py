"""Where each candidate is offered and in which language, from AWS's own sources, added to the candidate's text
before the editor writes (pipeline.availability). One model call names each announcement as AWS's lists name
it; code keeps only names that are in those lists, looks their status up and runs the language searches, so the
editor writes the region and language sentence from facts and grounding checks it against the same block."""

from __future__ import annotations

import asyncio
from datetime import date

from application.ports import AvailabilityFacts, BedrockModel, Catalog, DocChunk, LanguageModels
from application.prompts import AvailabilityMatchPrompt
from domain.models import AvailabilityMatch, AvailabilityMatches, RankedItem, SourceHealth, SourceStatus
from shared import logger
from shared.config import AvailabilityConfig
from shared.models import ModelStage

# Bounded: the step sits before the editor on the digest Lambda's critical path (a 900 s Lambda that has
# already collected and ranked); past this the editor writes without facts and the run is DEGRADED.
_TIMEOUT_SEC = 240
HEALTH_NAME = "availability"
_UNREAD = "could not be read this run"
_AVAILABLE = "isAvailableIn"


def _is_commercial(region: str) -> bool:
    """Whether a Region is in the commercial partition (AWS's partition prefixes, not the region's wording)."""
    return not region.startswith(("us-gov-", "cn-", "us-iso"))


# Documentation pages kept per language query, and how much of each the editor reads.
_DOCS_RESULTS = 2
_DOCS_CHUNK_CHARS = 1500
# How much of each candidate the matcher reads to tell what was announced.
_CANDIDATE_CHARS = 800
# Language searches in flight at once against the documentation server.
_DOCS_CONCURRENCY = 4


async def add_availability_facts(
    config: AvailabilityConfig,
    models: LanguageModels,
    facts: AvailabilityFacts,
    ranked_items: list[RankedItem],
    today: date,
) -> SourceHealth:
    """Append each candidate's availability facts to its text, and say how the lookups went: DEGRADED when any
    of them could not be read (the facts then say so). A failure of the whole step leaves the candidates without
    facts; it never fails the digest."""
    if not ranked_items:
        return SourceHealth(name=HEALTH_NAME)
    try:
        async with asyncio.timeout(_TIMEOUT_SEC):
            problems = await _add(config, models, facts, ranked_items, today)
    except Exception as e:
        logger.warning("Availability facts failed; the editor writes from the announcements alone", exc_info=True)
        return SourceHealth(name=HEALTH_NAME, status=SourceStatus.DEGRADED, detail=f"no facts this run: {e}")
    if problems:
        return SourceHealth(
            name=HEALTH_NAME, item_count=len(ranked_items), status=SourceStatus.DEGRADED, detail="; ".join(problems)
        )
    return SourceHealth(name=HEALTH_NAME, item_count=len(ranked_items))


async def _add(
    config: AvailabilityConfig,
    models: LanguageModels,
    facts: AvailabilityFacts,
    ranked_items: list[RankedItem],
    today: date,
) -> list[str]:
    problems: list[str] = []
    catalog_result, models_result = await asyncio.gather(
        facts.catalog(), facts.bedrock_models(), return_exceptions=True
    )
    catalog: Catalog | None = None
    bedrock: dict[str, BedrockModel] | None = None
    if isinstance(catalog_result, BaseException):
        logger.warning("Regional catalog lookup failed: %s", catalog_result)
        problems.append(f"regional catalog {_UNREAD}")
    else:
        catalog = catalog_result
        if not catalog.complete:
            problems.append("regional catalog only partly read")
    if isinstance(models_result, BaseException):
        logger.warning("Bedrock model list lookup failed: %s", models_result)
        problems.append(f"Bedrock model list {_UNREAD}")
    else:
        bedrock = models_result
    if catalog is None and bedrock is None:
        raise RuntimeError("neither the regional catalog nor the Bedrock model list could be read")

    matches = await _match(config, models, ranked_items, catalog, bedrock or {})
    queries = {i: m for i, m in matches.items() if m.docs_query.strip()}
    gate = asyncio.Semaphore(_DOCS_CONCURRENCY)

    async def search(query: str) -> list[DocChunk]:
        async with gate:
            return await facts.search_documentation(query, _DOCS_RESULTS)

    found = await asyncio.gather(*(search(m.docs_query.strip()) for m in queries.values()), return_exceptions=True)
    docs: dict[int, list[DocChunk] | None] = {}
    for i, result in zip(queries, found, strict=True):
        if isinstance(result, BaseException):
            logger.warning("Documentation search failed for candidate %d: %s", i, result)
            problems.append(f"documentation search for candidate {i} {_UNREAD}")
            docs[i] = None
        else:
            docs[i] = result

    for i, ranked in enumerate(ranked_items, start=1):
        lines = _fact_lines(config, facts, matches.get(i), catalog, bedrock, docs.get(i, []))
        header = (
            f"AVAILABILITY FACTS for {config.region_name} ({config.region}) and {config.language}, "
            f"looked up {today.isoformat()} ({facts.status_legend}):"
        )
        ranked.item.text = "\n\n".join(filter(None, (ranked.item.text.strip(), header + "\n" + "\n".join(lines))))
    logger.info(
        "Availability facts for %d candidate(s): %d matched, %d with a language search, problems: %s",
        len(ranked_items),
        len(matches),
        len(queries),
        "; ".join(problems) or "none",
    )
    return problems


def _fact_lines(
    config: AvailabilityConfig,
    facts: AvailabilityFacts,
    match: AvailabilityMatch | None,
    catalog: Catalog | None,
    bedrock: dict[str, BedrockModel] | None,
    chunks: list[DocChunk] | None,
) -> list[str]:
    match = match or AvailabilityMatch(index=0)
    lines: list[str] = []
    if catalog is None:
        lines.append(f"- {facts.catalog_source}: {_UNREAD}")
    else:
        own = [n for n in dict.fromkeys(match.catalog_names) if n in catalog.products]
        parents = [n for n in dict.fromkeys(match.parent_catalog_names) if n in catalog.products and n not in own]
        lines += [f'- {facts.catalog_source}: "{name}" {catalog.products[name]}' for name in own]
        claimed = match.all_regions_of.strip()
        if not own and match.all_commercial_regions and _is_commercial(config.region):
            lines.append(
                f"- {facts.catalog_source}: the announced feature is offered in {config.region} (announcement: all "
                "commercial AWS Regions)"
            )
        elif not own and claimed in catalog.products and catalog.products[claimed].startswith(_AVAILABLE):
            # The announcement itself says it ships wherever the parent does, and the parent is in the region.
            lines.append(
                f"- {facts.catalog_source}: the announced feature is offered in {config.region} (announcement: all "
                f'"{claimed}" Regions; "{claimed}" {catalog.products[claimed]})'
            )
        elif not own:
            missing = "has no entry of its own" if catalog.complete else "has no entry in the part of the catalog read"
            lines.append(
                f"- {facts.catalog_source}: the announced service or feature {missing}, so its own status there is unknown"
            )
        lines += [
            f'- {facts.catalog_source}: parent service "{name}" {catalog.products[name]} '
            "(the parent's status, not the announced feature's)"
            for name in parents
        ]
    if match.announces_bedrock_model:
        if bedrock is None:
            lines.append(f"- {facts.models_source}: {_UNREAD}")
        else:
            ids = [m for m in dict.fromkeys(match.bedrock_model_ids) if m in bedrock]
            lines += [_model_line(facts, config, model_id, bedrock[model_id]) for model_id in ids]
            if not ids:
                lines.append(f"- {facts.models_source}: the announced model is not listed")
    if match.docs_query.strip():
        lines.append(f'- AWS documentation search for {config.language} support ("{match.docs_query.strip()}"):')
        if chunks is None:
            lines.append(f"  {_UNREAD}")
        else:
            # Only pages about the announced thing: its name must be in the page title (exact text, no guessing) —
            # the feature's or model's when the matcher names one (a GPT-5.5 page is about Amazon Bedrock too,
            # and not about GPT-6.3), else the product's.
            subject = match.docs_feature.strip() or match.docs_product.strip()
            kept = [c for c in chunks if subject and subject in c.title]
            if len(kept) < len(chunks):
                logger.info("Dropped %d documentation chunk(s) not about '%s'", len(chunks) - len(kept), subject)
            lines += [f'  page "{c.title}" ({c.url}): {c.text[:_DOCS_CHUNK_CHARS].strip()}' for c in kept]
            if not kept:
                lines.append(f"  no documentation page about {subject or 'the announced product'} was found")
    return lines


def _model_line(facts: AvailabilityFacts, config: AvailabilityConfig, model_id: str, model: BedrockModel) -> str:
    """How the region reaches the model, as Bedrock states it: invoking it there on demand keeps the request in the
    region; a model served only through a cross-Region profile is processed where that profile routes it, which
    is not "offered in the region" to a reader who cares where the data goes."""
    head = f"- {facts.models_source}: {model_id} ({model.name})"
    routes = "; ".join(f"{p.id} ({p.routing})" if p.routing else p.id for p in model.profiles)
    if model.in_region:
        also = f"; also through the cross-Region inference profiles {routes}" if routes else ""
        return f"{head} is invocable in {config.region} on demand (in-Region){also}"
    if routes:
        return (
            f"{head} is NOT invocable in {config.region} on demand; it is reachable from {config.region} only "
            f"through the cross-Region inference profiles {routes}, so requests are processed in the Regions those "
            "profiles route to, not necessarily in this one"
        )
    return f"{head} is listed in {config.region}, but neither on demand nor through a system inference profile"


async def _match(
    config: AvailabilityConfig,
    models: LanguageModels,
    ranked_items: list[RankedItem],
    catalog: Catalog | None,
    bedrock: dict[str, BedrockModel],
) -> dict[int, AvailabilityMatch]:
    candidates = "\n\n".join(
        f"[{i}] TITLE: {r.item.title}\n{r.item.text[:_CANDIDATE_CHARS]}" for i, r in enumerate(ranked_items, start=1)
    )
    chain = AvailabilityMatchPrompt.get_prompt() | models.get_model(ModelStage.AVAILABILITY).with_structured_output(
        AvailabilityMatches, method="json_schema"
    )
    answer = await chain.ainvoke(
        {
            "region": config.region,
            "region_name": config.region_name,
            "language": config.language,
            "candidates": candidates,
            "catalog": "\n".join(sorted(catalog.products)) if catalog else "(not available this run)",
            "models": "\n".join(f"{mid} — {m.name}" for mid, m in sorted(bedrock.items()))
            or "(not available this run)",
        }
    )
    if not isinstance(answer, AvailabilityMatches):
        raise TypeError(f"Expected AvailabilityMatches, got {type(answer).__name__}")
    matches: dict[int, AvailabilityMatch] = {}
    for match in answer.matches:
        if not 1 <= match.index <= len(ranked_items):
            continue
        if match.index in matches:
            logger.warning("Availability matcher answered candidate %d twice; keeping the first", match.index)
            continue
        # The answer must name the candidate it is for: one attached to the wrong number is dropped.
        if match.title.strip() != ranked_items[match.index - 1].item.title.strip():
            logger.warning("Availability answer %d echoed another title (%r); dropped", match.index, match.title)
            continue
        matches[match.index] = match
    return matches
