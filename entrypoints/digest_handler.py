from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import boto3

from adapters.alerts import publish_alert
from adapters.metrics import emit_emf
from application.availability import HEALTH_NAME as AVAILABILITY_HEALTH_NAME
from application.digest_pipeline import (
    already_published,
    persist_digest,
    resolve_digest_window,
    run_collectors_with_health,
)
from application.ports import StateStore
from application.run_health import (
    TOKEN_REFRESH_CHECK,
    Expectation,
    RunHealthState,
    digest_check,
    judge,
    last_digest_run,
    last_token_refresh,
)
from domain.alerting import AlertDecision, AlertState, decide, unhealthy
from domain.models import DigestResult, HealthReport, RankingHealth
from entrypoints import bootstrap
from entrypoints.invocation import invoke_payload
from shared import Config, get_correlation_id, is_running_in_aws, logger, set_correlation_id
from shared.config import local_editions
from shared.constants import ALERT_STATE_KEY, DIGEST_ITEMS_METRIC, RUN_HEALTH_STATE_KEY
from shared.naming import THREADS_INSIGHTS_PREFIX

# The insights read authenticates in a header, but a request line at INFO would still carry the URL: keep httpx quiet.
logging.getLogger("httpx").setLevel(logging.WARNING)

# A week of posts: each day's file carries the counts a post had gathered by then, so its growth can be read.
INSIGHTS_DAYS = 7


def _emit_digest_items_metric(count: int) -> None:
    """Emit the number of STORIES the digest carries as a CloudWatch EMF metric. A CDK alarm fires
    when this is 0 or missing — catching the 'ran clean but produced an empty digest' (or didn't run
    at all) failure that no error/timeout alarm would surface. It must count the curated digest
    items, never the ranker's candidate list, or an empty digest reads as full."""
    emit_emf({DIGEST_ITEMS_METRIC: count})


def _maybe_alert(
    health: HealthReport,
    alert_on_empty: list[str] | None,
    state_store: StateStore | None,
    today: date,
    known: set[str] | None = None,
    remind: bool = True,
) -> None:
    """Email the source health on a change (domain.alerting: a newly unhealthy or recovered source, or a
    FAILED one failing for a new reason) and once more on its second day; after that an unchanged failure is logged,
    with a weekly reminder. A STALE source
    (its park file's local sync stopped), a DEGRADED one (a fraction of its feeds answered) and an EMPTY one that
    config watches (collectors.alert_on_empty) count as unhealthy. Without a state store (a local run) every
    unhealthy report is emailed, as before. The state is saved only once the email went out (or none was due), so
    a transition whose email failed is sent again next run. `known` names every source the edition still has; a
    remembered source outside it is forgotten instead of being reported ongoing forever. A report on one input
    (`remind=False`) never sends the weekly reminder: it may run on a state the full report could not save."""
    previous = _alert_state(state_store)
    decision = decide(previous, health, today, alert_on_empty, known, remind)
    unhealthy_now = unhealthy(health, alert_on_empty)
    if not decision.email and (state_store is not None or not unhealthy_now):
        _save_alert_state(state_store, decision.state)
        if decision.ongoing:
            logger.info("Source health unchanged (ongoing: %s); no email", ", ".join(decision.ongoing))
        return
    if _publish_change("Source Health", decision, list(unhealthy_now), health.summary()):
        _save_alert_state(state_store, decision.state)


def _publish_change(kind: str, decision: AlertDecision, unhealthy_now: list[str], report: str) -> bool:
    """Email a change-only decision (domain.alerting) as `kind`, or its weekly reminder; True when it went out."""
    fields = {}
    if decision.changed:
        fields["New or changed"] = ", ".join(
            f"{name} ({decision.state.sources[name].status.value.upper()})" for name in decision.changed
        )
    if decision.recovered:
        fields["Recovered"] = ", ".join(decision.recovered)
    if decision.persisting:
        fields["Failing a second run in a row, act on it"] = ", ".join(decision.persisting)
    if decision.ongoing:
        fields["Still unhealthy"] = ", ".join(
            f"{name} since {decision.state.sources[name].since.isoformat()}" for name in decision.ongoing
        )
    fields["Report"] = report
    # The names ride in the subject, so a new failure never hides under a known one's subject, and a recovery
    # email that is still ALERT names the ones that keep it so.
    if decision.changed:
        named = decision.changed + decision.persisting
    elif decision.recovered:
        named = decision.recovered + decision.ongoing
    else:
        named = decision.persisting or decision.ongoing or unhealthy_now
    return publish_alert(
        f"{kind}{' reminder' if decision.reminder else ''} ({', '.join(named)})",
        "ALERT" if decision.changed or decision.persisting or decision.reminder or unhealthy_now else "OK",
        fields,
    )


def _known_sources(config: Config, health: HealthReport) -> set[str] | None:
    """Every source the edition still has, so a remembered one removed from config is forgotten. None when no
    collector ran: an empty report says nothing about which sources exist and must not wipe the state."""
    if not health.sources:
        return None
    known = {source.name for source in health.sources}
    if config.pipeline.availability is not None:
        known.add(AVAILABILITY_HEALTH_NAME)
    return known


def _save_alert_state(state_store: StateStore | None, state: AlertState) -> None:
    if state_store is None:
        return
    try:
        state_store.write(ALERT_STATE_KEY, state.model_dump_json())
    except Exception:
        logger.warning("Could not save the source-alert state", exc_info=True)


def _alert_state(state_store: StateStore | None) -> AlertState:
    if state_store is None:
        return AlertState()
    try:
        raw = state_store.read(ALERT_STATE_KEY)
        return AlertState.model_validate_json(raw) if raw else AlertState()
    except Exception:
        # An unreadable state is a fresh start: every unhealthy source is then "new" and is emailed once.
        logger.warning("Could not read the source-alert state; starting fresh", exc_info=True)
        return AlertState()


def _maybe_alert_ranking(digest: DigestResult | None, digest_date: date, min_coverage: float) -> None:
    """Notice when the digest was built on an INCOMPLETE candidate pool (a ranking batch that failed every retry
    deletes ~40 candidates from the day). The digest itself reads normally, which is why it needs saying — but
    only below `pipeline.ranking_alert_min_coverage`: above it the operator had nothing to do (docs/decisions.md,
    2026-12-13), so it is logged."""
    health = digest.ranking_health if digest else None
    if not isinstance(health, RankingHealth) or not health.degraded:
        return
    if health.coverage >= min_coverage:
        logger.warning("Ranking partly lost (%s); above the alert floor, not emailed", health.summary())
        return
    publish_alert("Ranking Health", "ALERT", {"Digest date": digest_date.isoformat(), "Detail": health.summary()})


def _maybe_alert_availability(digest: DigestResult | None, state_store: StateStore | None, today: date) -> None:
    """The availability facts are an input of the edition like a source: a lookup that could not be read is a
    DEGRADED source in the Source Health alert (the posts then say the facts could not be checked), under the
    same change-only rule."""
    health = digest.availability_health if digest else None
    if health is not None:
        _maybe_alert(HealthReport(sources=[health]), None, state_store, today, remind=False)


def _maybe_alert_grounding(digest: DigestResult | None, digest_date: date) -> None:
    """Notice when the day's digest shipped without its claims checked against the sources."""
    if digest is None or not digest.grounding_skipped:
        return
    publish_alert(
        "Grounding",
        "ALERT",
        {
            "Digest date": digest_date.isoformat(),
            "Detail": "the grounding check did not complete; the digest shipped unchecked",
        },
    )


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    request_id = getattr(context, "aws_request_id", "") if context else ""
    set_correlation_id(request_id or None)
    logger.info("Digest pipeline Lambda invoked")

    try:
        asyncio.run(_run(event or {}))
        return {"statusCode": 200, "body": "Digest pipeline completed"}
    except Exception as e:
        # Log (with the correlation id) and then RE-RAISE: returning a 500 body made the
        # invocation look successful to Lambda, so neither the Errors alarm nor the async DLQ
        # ever fired on a broken digest. retry_attempts=0 means re-raising can't re-post.
        logger.error("Digest pipeline failed: %s", e, exc_info=True)
        raise


def _requested_date(event: dict[str, Any], timezone: str) -> str | None:
    """The digest date this invocation is for: the scheduled event's own `time`, or an explicit
    `digest_date`. A DLQ replay hands back the failed invoke's envelope with the original event under
    `requestPayload`; without reading it, a replay after midnight built (and posted) the NEXT day's
    digest on a partial window, and the failed day was never redone. None means today."""
    if not isinstance(event, dict):
        return None
    event = invoke_payload(event, {"time", "digest_date"})
    explicit = str(event.get("digest_date") or "")
    if explicit:
        return explicit
    stamp = str(event.get("time") or "")
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(ZoneInfo(timezone)).date().isoformat()
    except ValueError:
        return None


async def _run(event: dict[str, Any] | None = None) -> None:
    config = Config.load()

    digest_date, reference_time = resolve_digest_window(config, _requested_date(event or {}, config.aws.timezone))
    state_store = bootstrap.state_store(config)
    try:
        await _digest(config, digest_date, reference_time, state_store)
    finally:
        # After the run, failed or not: a digest that raises every day must not silence the other runs' check.
        if not config.edition:
            today = datetime.now(ZoneInfo(config.aws.timezone)).date()
            _watch_runs(config, state_store, today)
            if config.pipeline.enable_threads_post:
                await _record_insights(state_store, today)


async def _digest(config: Config, digest_date: date, reference_time: datetime, state_store: StateStore) -> None:
    if already_published(config, digest_date, state_store):
        # The EmptyDigest alarm reads a missing metric as a failed day.
        _emit_digest_items_metric(_stored_story_count(config, digest_date))
        return

    models = bootstrap.language_models(config)
    collected_items, health = await run_collectors_with_health(
        config, bootstrap.collectors(config, models, reference_time=reference_time)
    )
    logger.info("Collected %d total items", len(collected_items))
    logger.info("Source health report:\n%s", health.summary())
    _maybe_alert(health, config.collectors.alert_on_empty, state_store, digest_date, _known_sources(config, health))

    if not collected_items:
        logger.warning("No items collected. Exiting.")
        _emit_digest_items_metric(0)
        return

    result = await bootstrap.digest_run(config, models, collected_items, digest_date, state_store=state_store)

    digest = result.digest if result else None
    # Count the STORIES the digest carries, not the ranker's candidates: a digest whose stories were all
    # lost still has a full candidate list.
    content_items = digest.content.items if digest and digest.content else []
    _emit_digest_items_metric(len(content_items))
    # Published SEPARATELY from the collector-health alert above (which runs before the pipeline):
    # keeping them apart means a pipeline exception can never swallow the collector notice, and a
    # digest built on a pool that lost a whole ranking batch is reported even though the digest
    # itself looks entirely normal.
    _maybe_alert_ranking(digest, digest_date, config.pipeline.ranking_alert_min_coverage)
    _maybe_alert_grounding(digest, digest_date)
    _maybe_alert_availability(digest, state_store, digest_date)

    if result is not None:
        try:
            persist_digest(result.ranked_items, result.digest, digest_date, bootstrap.memory_store(config))
        except Exception as e:
            # The visual Lambda publishes off this snapshot and is the only Threads delivery path,
            # so a failed persist means the day produces NOTHING. Don't trigger the visual (it
            # would load an older date and re-publish stale content) and fail LOUD: re-raising is
            # what fires the Errors alarm and lands the invoke in the DLQ for replay.
            # retry_attempts=0, so this cannot re-run the pipeline.
            logger.error("Failed to persist digest state; visual/Threads delivery skipped", exc_info=True)
            raise RuntimeError(f"Digest snapshot persist failed for {digest_date}: {e}") from e
        _trigger_visual(digest_date)

    logger.info("Digest pipeline completed for %s", digest_date)


async def _record_insights(state_store: StateStore, today: date) -> None:
    """The account's posts of the last week with their reader counts, saved once a day by the AI/ML digest Lambda
    (`threads_insights/<date>.json`): the curation and the blind judge had no reader signal at all. Read-only on
    Threads and best-effort: nothing here may fail the run."""
    try:
        rows = await bootstrap.threads_insights(INSIGHTS_DAYS)
        if rows:
            state_store.write_json(f"{THREADS_INSIGHTS_PREFIX}{today.isoformat()}.json", rows)
            logger.info("Threads insights: %d post(s) recorded", len(rows))
        else:
            # Research data, so no alert; but a token without the insights permission must not stay dark quietly.
            logger.warning("Threads insights: no post was read; nothing recorded for %s", today)
    except Exception:
        logger.warning("Threads insights could not be recorded", exc_info=True)


def _watch_runs(config: Config, state_store: StateStore, today: date) -> None:
    """The run-health check (application.run_health), run by the AI/ML digest Lambda only, after its run: the
    token refresh's heartbeat is at most aws.threads_token_refresh_days + 2 days old, and every edition in the
    image has a digest snapshot at most its days_between_runs + 1 days old. Emailed as "Run Health" on a change
    only, under the same rule as Source Health, with its own state (RUN_HEALTH_STATE_KEY). A check that cannot
    be read is left out of the report (so its state carries over) and logged; nothing here may fail the run."""
    try:
        previous = _run_health_state(state_store)
        editions = ["", *local_editions()]
        expectations: list[Expectation] = []
        # A deployment that never posts to Threads has no token to refresh, so no heartbeat to expect.
        threads_on = config.pipeline.enable_threads_post
        known = {*([TOKEN_REFRESH_CHECK] if threads_on else []), *(digest_check(edition) for edition in editions)}
        if threads_on:
            try:
                refreshed = last_token_refresh(state_store, config.aws.timezone)
                expectations.append(
                    Expectation(
                        TOKEN_REFRESH_CHECK, refreshed, config.aws.threads_token_refresh_days + 2, "token refresh"
                    )
                )
            except Exception:
                logger.warning("Run health: could not read the token refresh heartbeat", exc_info=True)
        for edition in editions:
            try:
                edition_config = Config.load(edition) if edition else config
                max_age = edition_config.aws.days_between_runs + 1
                memory = bootstrap.memory_store(config, edition=edition)
                expectations.append(
                    Expectation(digest_check(edition), last_digest_run(memory, today, max_age), max_age, "digest run")
                )
            except Exception:
                logger.warning("Run health: could not check the '%s' edition's runs", edition or "ai", exc_info=True)
        report, watching = judge(expectations, previous, today, known)
        logger.info("Run health report:\n%s", _run_health_text(report))
        decision = decide(previous.alerts, report, today, known=known)
        if decision.email and not _publish_change(
            "Run Health", decision, list(unhealthy(report, None)), _run_health_text(report)
        ):
            # Not sent: keep the alert state so the change is sent next run; the watch dates still stand.
            decision = decision.model_copy(update={"state": previous.alerts})
        state_store.write(
            RUN_HEALTH_STATE_KEY, RunHealthState(alerts=decision.state, watching=watching).model_dump_json()
        )
    except Exception:
        logger.error("Run health check failed", exc_info=True)


def _run_health_text(report: HealthReport) -> str:
    return "\n".join(
        f"[{s.status.value.upper()}] {s.name}" + (f": {s.detail}" if s.detail else "") for s in report.sources
    )


def _run_health_state(state_store: StateStore) -> RunHealthState:
    """The saved state; a store that cannot be read raises (the check is skipped, the state kept), and only a
    state that no longer parses starts fresh: overwriting it after a failed read would restart every grace."""
    raw = state_store.read(RUN_HEALTH_STATE_KEY)
    try:
        return RunHealthState.model_validate_json(raw) if raw else RunHealthState()
    except ValueError:
        logger.warning("The run-health state does not parse; starting fresh", exc_info=True)
        return RunHealthState()


def _stored_story_count(config: Config, digest_date: date) -> int:
    """How many stories the date's stored digest carries; 0 when it can't be read."""
    try:
        snapshot = bootstrap.memory_store(config).get_digest(digest_date.isoformat())
        content = snapshot.content if snapshot else None
    except Exception:
        logger.warning("Could not read the stored digest for %s", digest_date, exc_info=True)
        return 0
    return len(content.items) if content else 0


def _trigger_visual(digest_date: date) -> None:
    """Fire the daily-visual Lambda asynchronously so its ~1-2 min of work doesn't count against
    the digest Lambda's 15-min timeout. The digest date is passed EXPLICITLY so the visual publishes
    the snapshot this run produced, instead of re-deriving a clock that may have rolled over (or
    reading whatever snapshot happens to be newest).

    NOT best-effort in AWS: that Lambda is the only Threads delivery path, so a missing function
    name or a failed invoke means the day is never published. Both raise — the snapshot is already
    persisted at this point, so failing here loses nothing and is what fires the Errors alarm and
    puts the invoke in the DLQ for replay. Locally the visual runs inline from main.py instead, so
    an unset VISUAL_FUNCTION_NAME is the normal case and stays a quiet no-op."""
    fn = os.environ.get("VISUAL_FUNCTION_NAME", "")
    if not fn:
        if is_running_in_aws():
            raise RuntimeError(
                f"VISUAL_FUNCTION_NAME is not set; the {digest_date} digest was persisted but never delivered"
            )
        return
    # Pass this run's correlation id along: the visual Lambda otherwise mints a fresh unrelated one,
    # so the two halves of a single digest (pipeline + the only delivery path) could not be traced
    # as one run — which is the whole point of the structured logger's correlation filter.
    payload = json.dumps({"digest_date": digest_date.isoformat(), "correlation_id": get_correlation_id()}).encode()
    try:
        boto3.client("lambda").invoke(FunctionName=fn, InvocationType="Event", Payload=payload)
        logger.info("Triggered visual Lambda '%s' for %s", fn, digest_date)
    except Exception as e:
        logger.error("Failed to trigger visual Lambda '%s': %s", fn, e, exc_info=True)
        raise RuntimeError(f"Could not trigger visual delivery for {digest_date}: {e}") from e
