import argparse
import asyncio
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from adapters.aws import credentials_problem
from application.digest_pipeline import (
    PublishIncomplete,
    already_published,
    persist_digest,
    publish_inline,
    resolve_digest_window,
    run_collectors_with_health,
)
from domain.aggregator import normalize_url
from domain.models import SourceStatus
from entrypoints import bootstrap
from shared import Config, logger
from shared.constants import COLLECTOR_NAMES


def _positive_int(value: str) -> int:
    """argparse type for a >=1 count: `--top-n 0`/negative fails loudly instead of being silently
    ignored (truthiness check) or corrupting select_count = top_n + buffer downstream."""
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {ivalue}")
    return ivalue


async def main() -> int:
    """Exit code: 0 when the run did what it was asked, 1 when nothing was collected, no digest was
    produced or the Threads post did not fully land (locally there is no alert to say so)."""
    parser = argparse.ArgumentParser(description="OmniSummary - Daily AI Digest")
    parser.add_argument("--sources", nargs="+", choices=COLLECTOR_NAMES, help="Specific sources to collect from")
    parser.add_argument("--dry-run", action="store_true", help="Run without publishing or persisting")
    parser.add_argument("--top-n", type=_positive_int, help="Override top_n from config (>= 1)")
    parser.add_argument("--date", type=str, help="Digest date (YYYY-MM-DD). Defaults to today")
    parser.add_argument(
        "--force-republish",
        action="store_true",
        help="Re-post to Threads even if today's digest was already posted (bypass idempotency guard)",
    )
    parser.add_argument(
        "--pin-url",
        nargs="+",
        default=None,
        help="One or more URLs to force into the digest's top stories regardless of ranking score",
    )
    args = parser.parse_args()

    config = Config.load()

    if args.top_n is not None:
        config.pipeline.top_n = args.top_n

    digest_date, reference_time = resolve_digest_window(config, args.date)
    if digest_date > datetime.now(ZoneInfo(config.aws.timezone)).date():
        # A typo'd future date stored that day's snapshot and post marker, and the real run then skipped.
        parser.error(f"--date {digest_date} is in the future")

    logger.info(
        "Starting OmniSummary digest pipeline (date: '%s', reference_time: '%s')",
        digest_date,
        reference_time.isoformat(),
    )

    state_store = bootstrap.state_store(config)
    if not args.dry_run and not args.force_republish and already_published(config, digest_date, state_store):
        return 0

    if problem := credentials_problem(config.aws):
        # Every model call would fail after the collectors had already spent their search credits.
        logger.error(
            "%s: set aws.profile in the config or credentials in the environment; an SSO profile needs `aws sso login`",
            problem,
        )
        return 1
    # Before the paid steps: a full run whose snapshot has nowhere to go (nothing deployed yet) stops here.
    memory = None if args.dry_run else bootstrap.memory_store(config)

    models = bootstrap.language_models(config)
    collected_items, health = await run_collectors_with_health(
        config, bootstrap.collectors(config, models, args.sources, reference_time=reference_time)
    )
    logger.info("Collected %d total items", len(collected_items))
    logger.info("Source health report:\n%s", health.summary())

    if args.pin_url:
        pinned = await bootstrap.pinned_items(args.pin_url, config)
        logger.info("Fetched %d pinned item(s) from %d URL(s)", len(pinned), len(args.pin_url))
        fetched = {normalize_url(it.url) for it in pinned}
        missing = sorted(u.strip() for u in args.pin_url if u.strip() and normalize_url(u.strip()) not in fetched)
        if missing and not args.dry_run:
            # A pin is the operator asking for that story: a digest without it is not the one asked for.
            logger.error("Pinned URL(s) not fetched, nothing written or posted: %s", missing)
            return 1
        collected_items = pinned + collected_items

    if not collected_items:
        logger.error("No items collected. Exiting.")
        return 1

    run = await bootstrap.digest_run(
        config, models, collected_items, digest_date, state_store=state_store, dry_run=args.dry_run
    )
    if run is None:
        logger.error("No digest was produced")
        return 1
    ranked_items, digest = run.ranked_items, run.digest
    if digest.availability_health is not None and digest.availability_health.status != SourceStatus.OK:
        logger.warning("Availability facts DEGRADED: %s", digest.availability_health.detail)
    if memory is not None:
        # Persisted BEFORE the post: a store that fails after the post went up would leave the day's
        # posted digest stored nowhere, and a re-run would record a different one.
        persist_digest(ranked_items, digest, digest_date, memory)
        try:
            await publish_inline(
                bootstrap.daily_visual_maker(config, models),
                ranked_items,
                digest,
                digest_date,
                force_republish=args.force_republish,
            )
        except PublishIncomplete as e:
            logger.error("%s", e)
            return 1
    logger.info("OmniSummary pipeline completed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
