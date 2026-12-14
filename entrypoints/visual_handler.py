from __future__ import annotations

import asyncio
import json
import os
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from adapters.alerts import publish_alert
from domain.models import ThreadsDelivery
from entrypoints import bootstrap
from entrypoints.invocation import invoke_payload, remaining_deadline
from shared import Config, logger, set_correlation_id
from shared.config import EDITION_ENV


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Daily-visual Lambda, invoked asynchronously by the digest Lambda so visual
    generation (LLM editor + art director + gpt-image, ~2-3 min) stays off the digest's
    critical path. Loads the digest snapshot for the requested date from AgentCore Memory
    and publishes the digest (image + text) to Threads.

    Failures are logged and RE-RAISED so Lambda records an invocation error: that is what makes
    the Errors alarm fire and puts the async invoke in the DLQ. Re-raising is safe because the
    function is configured with retry_attempts=0 and the ThreadsPostLedger marker blocks a
    duplicate post anyway."""
    # Prefer the id the digest run passed in, so both halves of one digest share a correlation id;
    # fall back to this invocation's request id for a manual/DLQ-replayed invoke that carries none.
    set_correlation_id(_requested_correlation_id(event or {}) or getattr(context, "aws_request_id", "") or None)
    logger.info("Visual Lambda invoked")
    try:
        asyncio.run(_run(event or {}, deadline=remaining_deadline(context)))
        return {"statusCode": 200, "body": "Visual completed"}
    except Exception as e:
        logger.error("Visual Lambda failed: %s", e, exc_info=True)
        raise


def _requested_correlation_id(event: dict[str, Any]) -> str:
    """The correlation id the digest run passed in, so its pipeline half and this delivery half of
    the same digest share one traceable id. Empty when the invoke carries none."""
    return str(invoke_payload(event, {"correlation_id"}).get("correlation_id", "") or "")


def _requested_force(event: dict[str, Any]) -> bool:
    """An operator's re-post of a date whose marker was kept because its root MAY have been live
    (only after checking the account): the stored digest goes out again despite the marker."""
    # Top level only: a DLQ envelope of a forced replay that failed again keeps force_republish, and a
    # re-run of that message could post a second root.
    return event.get("force_republish") is True


def _requested_date(event: dict[str, Any], tz: ZoneInfo) -> tuple[date, bool]:
    """(digest date this invocation must publish, whether the invoke NAMED that date).

    The digest Lambda passes the date explicitly so the visual publishes the SAME day's content it
    was fired for, rather than re-deriving a clock that can have rolled over.

    The flag matters because it says whether a MISSING snapshot is a real failure: an explicit date
    comes from a run that just persisted one, while a today-fallback invoke (local/manual) may
    legitimately find nothing yet."""
    payload = invoke_payload(event, {"digest_date"})
    raw = str(payload.get("digest_date", "") or "")
    if raw:
        try:
            return date.fromisoformat(raw), True
        except ValueError:
            logger.warning("Ignoring malformed digest_date '%s'; falling back to today", raw)
    return datetime.now(tz).date(), False


def _maybe_alert_threads_outcome(
    outcome: ThreadsDelivery | None,
    digest_date: date,
    *,
    marker_kept: bool = False,
    visual_failure: str = "",
    profile: str = "",
    comic_expected: bool = True,
) -> None:
    """SNS notice when the Threads post did not fully land: a partial reply chain (the reader sees
    a digest whose stories stop mid-way), a total delivery failure, or a day that published without
    the visual. Silent on a complete delivery; publish_alert itself is a no-op without
    ALERT_SNS_TOPIC_ARN, so local runs and un-wired stages stay quiet."""
    if outcome is None:
        return
    if outcome.posted < outcome.expected:
        fields = {
            "Digest date": digest_date.isoformat(),
            "Delivered": outcome.summary(),
            "Detail": _shortfall_detail(outcome, digest_date, marker_kept=marker_kept, profile=profile),
        }
        if outcome.error:
            # code 190 is an invalid or expired token: re-authorize first (docs/operations.md), or the replay
            # below fails the same way.
            fields["Threads error"] = outcome.error
        if outcome.root_id:
            fields["Root post"] = outcome.root_id
        if outcome.detached:
            fields["Standalone posts"] = (
                f"{', '.join(outcome.detached)} — Threads published these replies as their own posts, not under "
                "the root: deleting the root leaves them, so delete them in the app too before the re-post"
            )
        publish_alert("Threads Delivery", "ALERT" if outcome.published else "FAILED", fields)
        return
    if outcome.published and not outcome.with_image and comic_expected:
        # `expected` counts posts only, so a text-only day was complete success by that measure and
        # said nothing at all: the image is silently dropped on a render failure, a missing OpenAI
        # key or an unreadable secret, and the only trace was one log line inside the maker.
        publish_alert(
            "Threads Delivery",
            "ALERT",
            {
                "Digest date": digest_date.isoformat(),
                "Delivered": outcome.summary(),
                "Detail": "published TEXT-ONLY — the day's visual never reached the root post"
                + (f" ({visual_failure})" if visual_failure else ""),
            },
        )


def _replay_command(digest_date: date, *, force: bool, profile: str = "") -> str:
    """The command that re-posts the date's STORED digest through this function (the same text and
    stories; a new comic). main.py --force-republish instead re-collects and writes a different one.
    It names the operator's profile (aws.profile) so it pastes as is: a `<profile>` placeholder read as a
    shell redirect."""
    payload = {"digest_date": digest_date.isoformat(), **({"force_republish": True} if force else {})}
    function = os.environ.get("AWS_LAMBDA_FUNCTION_NAME", "<visual function>")
    region = os.environ.get("AWS_REGION", "<region>")
    profile_flag = f"--profile {profile} " if profile else ""
    return (
        f"aws lambda invoke {profile_flag}--region {region} --function-name {function} --invocation-type Event "
        f"--cli-binary-format raw-in-base64-out --payload '{json.dumps(payload)}' /dev/null"
    )


def _shortfall_detail(
    outcome: ThreadsDelivery, digest_date: date, *, marker_kept: bool = False, profile: str = ""
) -> str:
    """What the operator should know about a post set that did not fully land, and what to run."""
    if outcome.posted:
        # The operator deletes the live root before re-posting, or the day appears twice on the account.
        missing = (
            "reply chain incomplete — some stories are missing from the thread"
            if outcome.published
            else "the root is live but no story reply landed under it (failed, or went up standalone)"
        )
        return (
            f"{missing}. In the Threads app delete the day's root post and its replies"
            f"{', and the standalone posts listed below' if outcome.detached else ''}, then re-post the stored digest "
            f"with: {_replay_command(digest_date, force=True, profile=profile)}"
        )
    if outcome.uncertain:
        return (
            "the root MAY be live (its publish step failed). Check the account: if NOTHING is live, re-post the "
            f"stored digest with: {_replay_command(digest_date, force=True, profile=profile)}"
        )
    if outcome.expected == 1:
        # The publisher's verdict on a stored digest with no stories: replaying it posts nothing again.
        # main.py picks its edition from the environment: without the prefix it rewrote the AI/ML day.
        edition = os.environ.get(EDITION_ENV, "").strip()
        prefix = f"{EDITION_ENV}={edition} " if edition else ""
        return (
            "the stored digest has NO stories, so nothing was posted and a replay would do the same. Write a new "
            f"one locally with: {prefix}uv run python main.py --date {digest_date.isoformat()} --force-republish (the local "
            "config must name aws.state_bucket_name, or the post is recorded only on that machine)"
        )
    if marker_kept:
        # The date stays marked (an earlier ambiguous attempt, or the release failed): a plain replay skips.
        return (
            "the digest was NOT published, but the date is still marked as posted. Check the account: if NOTHING "
            f"is live, re-post the stored digest with: {_replay_command(digest_date, force=True, profile=profile)}"
        )
    return f"the digest was NOT published to Threads. Re-post the stored digest with: {_replay_command(digest_date, force=False, profile=profile)}"


async def _run(event: dict[str, Any] | None = None, *, deadline: float | None = None) -> None:
    config = Config.load()
    digest_date, dated_invoke = _requested_date(event or {}, ZoneInfo(config.aws.timezone))
    # Load the snapshot BY DATE ('latest' posted yesterday's stories when today's was missing, and
    # generated_at is UTC, so it disagrees with the KST date before 09:00). Unreadable store raises.
    snapshot = bootstrap.memory_store(config).get_digest(digest_date.isoformat())
    if snapshot is None:
        # An invoke that NAMED its date was fired by a pipeline run that had just persisted the
        # snapshot, so a miss means the day's only delivery path has nothing to publish: RAISE, so
        # the Errors alarm fires and the invoke lands in the DLQ (retry_attempts=0, so re-raising
        # can't duplicate a post). A today-fallback invoke stays quiet — nothing has run yet.
        if dated_invoke:
            raise RuntimeError(f"No digest state for {digest_date} in AgentCore Memory; nothing to publish")
        logger.info("No digest state for %s yet; nothing to publish", digest_date)
        return
    ranked_items, content = snapshot.ranked_items, snapshot.content

    maker = bootstrap.daily_visual_maker(config)
    posted = await maker.run(
        ranked_items, content, today=digest_date, force_republish=_requested_force(event or {}), deadline=deadline
    )
    logger.info("Daily visual %s for %s", "posted" if posted else "skipped", digest_date)
    outcome = maker.threads_outcome
    ledger = maker.threads_ledger
    marker_kept = bool(outcome is not None and outcome.posted == 0 and ledger and ledger.already_posted(digest_date))
    _maybe_alert_threads_outcome(
        outcome,
        digest_date,
        marker_kept=marker_kept,
        visual_failure=maker.visual_failure,
        profile=config.aws.profile,
        # A day the comic editor chose not to draw is text-only by design: nothing for the operator to fix.
        comic_expected=config.pipeline.enable_comic and not maker.visual_declined,
    )
    if maker.threads_unprotected:
        publish_alert(
            "Threads Delivery",
            "ALERT",
            {
                "Digest date": digest_date.isoformat(),
                "Delivered": outcome.summary() if outcome else "-",
                "Detail": "the post is live but its date could NOT be confirmed as recorded in the post ledger, so "
                "nothing stops a replay or re-run from posting the day again: run one only after deleting what is live",
            },
        )
    if outcome is not None and outcome.posted == 0:
        # Nothing is known to have gone up: raise so the Errors alarm fires and the invoke lands in the
        # DLQ, instead of the Lambda reporting success. A replay is safe either way: the marker was
        # released only when nothing can be live, and is kept (the replay skips) when the root may be.
        raise RuntimeError(f"Threads delivery for {digest_date} posted nothing ({outcome.summary()})")
