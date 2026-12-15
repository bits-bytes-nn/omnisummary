import time
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from application.ports import MemoryReadError
from domain.models import ThreadsDelivery
from entrypoints import visual_handler
from entrypoints.invocation import remaining_deadline


class TestVisualHandler:
    def test_handler_forwards_the_event_and_returns_200(self):
        # Patch _run (not asyncio.run) so the EVENT the handler forwards is asserted: patching the
        # runner made the test pass no matter what payload — or none — reached the pipeline.
        event = {"digest_date": "2026-08-18"}
        with patch("entrypoints.visual_handler._run", new=AsyncMock()) as run:
            result = visual_handler.handler(event, None)
        assert run.await_args.args[0] == event
        assert run.await_args.kwargs["deadline"] is None  # no Lambda context in this test
        assert result["statusCode"] == 200

    def test_handler_forwards_the_context_deadline(self):
        context = MagicMock()
        context.get_remaining_time_in_millis.return_value = 600_000
        with patch("entrypoints.visual_handler._run", new=AsyncMock()) as run:
            visual_handler.handler({}, context)
        assert run.await_args.kwargs["deadline"] is not None

    def test_handler_reraises_on_exception_so_alarms_and_dlq_fire(self):
        # Returning a 500 body made Lambda record a success — no Errors alarm, no DLQ message.
        with patch("entrypoints.visual_handler._run", new=AsyncMock(side_effect=RuntimeError("boom"))):
            with patch("entrypoints.visual_handler.logger") as log:
                with pytest.raises(RuntimeError, match="boom"):
                    visual_handler.handler({}, None)
        assert log.error.called


class TestCorrelationId:
    """The digest run's correlation id travels with the invoke, so both halves of one digest — the
    pipeline and its only delivery path — appear under one id in the logs."""

    def test_prefers_the_id_the_digest_run_passed(self):
        with patch("entrypoints.visual_handler._run", new=AsyncMock()):
            with patch("entrypoints.visual_handler.set_correlation_id") as set_id:
                visual_handler.handler({"digest_date": "2026-08-18", "correlation_id": "abc123"}, MagicMock())
        assert set_id.call_args.args[0] == "abc123"

    def test_dlq_replay_envelope_is_honoured(self):
        event = {"version": "1.0", "requestPayload": {"correlation_id": "abc123"}}
        assert visual_handler._requested_correlation_id(event) == "abc123"

    def test_falls_back_to_the_request_id_when_the_invoke_carries_none(self):
        context = MagicMock()
        context.aws_request_id = "req-987"
        with patch("entrypoints.visual_handler._run", new=AsyncMock()):
            with patch("entrypoints.visual_handler.set_correlation_id") as set_id:
                visual_handler.handler({"digest_date": "2026-08-18"}, context)
        assert set_id.call_args.args[0] == "req-987"


class TestRequestedDate:
    """The digest Lambda passes the digest date explicitly, so the visual publishes the day it was
    fired for. 'Load the latest snapshot' published yesterday's stories when today's was missing,
    and comparing digest_result.generated_at is not an option: it is UTC, so it disagrees with the
    KST digest date on every pre-09:00 KST run."""

    tz = ZoneInfo("Asia/Seoul")

    def test_explicit_date_from_the_payload(self):
        # The flag says the invoke NAMED its date, which is what makes a missing snapshot a failure.
        assert visual_handler._requested_date({"digest_date": "2026-08-17"}, self.tz) == (date(2026, 8, 17), True)

    def test_dlq_replay_envelope_is_honoured(self):
        # A DLQ message wraps the original payload under requestPayload; a replay must publish the
        # date the FAILED run was for, not today's.
        event = {"version": "1.0", "requestPayload": {"digest_date": "2026-08-13"}}
        assert visual_handler._requested_date(event, self.tz) == (date(2026, 8, 13), True)

    def test_missing_and_malformed_fall_back_to_today(self):
        from datetime import datetime

        # Read around the calls: a run straddling midnight KST saw two different "todays".
        before = datetime.now(self.tz).date()
        results = [visual_handler._requested_date(event, self.tz) for event in ({}, {"digest_date": "not-a-date"})]
        days = {before, datetime.now(self.tz).date()}
        assert all(day in days and named is False for day, named in results)


class TestVisualRun:
    async def test_missing_snapshot_for_a_named_date_raises(self):
        # The digest Lambda names the date it just persisted, so a miss means this — the only
        # Threads delivery path — published nothing. Returning 200 hid that on 2026-08-13/08-17.
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        store.get_digest.return_value = None
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker") as maker:
                    with pytest.raises(RuntimeError, match="No digest state for 2026-08-17"):
                        await visual_handler._run({"digest_date": "2026-08-17"})
        # Loaded BY date, and no stale fallback to whatever snapshot is newest.
        store.get_digest.assert_called_once_with("2026-08-17")
        maker.assert_not_called()

    async def test_missing_snapshot_without_a_named_date_stays_quiet(self):
        # A today-fallback invoke (local/manual) may legitimately run before any digest exists;
        # that must not raise, or every such run would fail loudly for nothing.
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        store.get_digest.return_value = None
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker") as maker:
                    await visual_handler._run({})
        maker.assert_not_called()

    async def test_read_failure_propagates_instead_of_reading_as_an_empty_day(self):
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        store.get_digest.side_effect = MemoryReadError("throttled")
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with pytest.raises(MemoryReadError):
                    await visual_handler._run({"digest_date": "2026-08-17"})

    async def test_runs_maker_for_the_requested_date(self):
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        ranked = [MagicMock()]
        mgr = MagicMock()
        mgr.ranked_items = ranked
        content = MagicMock()
        mgr.content = content
        maker_instance = MagicMock()
        maker_instance.run = AsyncMock(return_value=True)
        maker_instance.threads_outcome = ThreadsDelivery(6, 6)
        maker_instance.threads_unprotected = False
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with patch.object(store.get_digest, "return_value", mgr):
                    with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker", return_value=maker_instance):
                        await visual_handler._run({"digest_date": "2026-08-18"})
        store.get_digest.assert_called_once_with("2026-08-18")
        args, kwargs = maker_instance.run.call_args
        assert args == (ranked, content)
        assert kwargs["today"] == date(2026, 8, 18)
        # No caller deadline → None, so the publish path behaves exactly as it did before.
        assert kwargs["deadline"] is None
        assert kwargs["force_republish"] is False

    async def test_the_run_passes_the_makers_visual_failure_to_the_alert(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        maker_instance = MagicMock()
        maker_instance.run = AsyncMock(return_value=True)
        maker_instance.threads_outcome = ThreadsDelivery(6, 6, False)
        maker_instance.threads_unprotected = False
        maker_instance.visual_failure = "the image render failed: spend limit"
        maker_instance.visual_declined = False
        sns = MagicMock()
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker", return_value=maker_instance):
                    with patch("adapters.alerts.boto3.client", return_value=sns):
                        await visual_handler._run({"digest_date": "2026-08-18"})
        assert "(the image render failed: spend limit)" in sns.publish.call_args.kwargs["Message"]

    async def test_a_day_the_comic_editor_declined_sends_no_text_only_alert(self, monkeypatch):
        # Text-only by the editor's choice is the intended result: an alert there has nothing to act on.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        maker_instance = MagicMock()
        maker_instance.run = AsyncMock(return_value=True)
        maker_instance.threads_outcome = ThreadsDelivery(6, 6, False)
        maker_instance.threads_unprotected = False
        maker_instance.visual_failure = "the comic editor chose not to illustrate the headline (intentional)"
        maker_instance.visual_declined = True
        sns = MagicMock()
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=MagicMock()):
                with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker", return_value=maker_instance):
                    with patch("adapters.alerts.boto3.client", return_value=sns):
                        await visual_handler._run({"digest_date": "2026-08-18"})
        sns.publish.assert_not_called()

    async def test_a_delivery_that_posted_nothing_raises_for_the_alarm_and_dlq(self):
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        maker_instance = MagicMock()
        maker_instance.run = AsyncMock(return_value=False)
        maker_instance.threads_outcome = ThreadsDelivery(0, 6)
        maker_instance.threads_unprotected = False
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with patch.object(store.get_digest, "return_value", MagicMock()):
                    with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker", return_value=maker_instance):
                        with patch("entrypoints.visual_handler._maybe_alert_threads_outcome"):
                            with pytest.raises(RuntimeError, match="posted nothing"):
                                await visual_handler._run({"digest_date": "2026-08-18"})


class TestUnprotectedDay:
    async def test_a_live_day_the_ledger_does_not_carry_alerts_against_a_replay(self):
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        store = MagicMock()
        maker_instance = MagicMock()
        maker_instance.run = AsyncMock(return_value=True)
        maker_instance.threads_outcome = ThreadsDelivery(6, 6, with_image=True)
        maker_instance.threads_unprotected = True
        with patch("entrypoints.visual_handler.Config.load", return_value=config):
            with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
                with patch.object(store.get_digest, "return_value", MagicMock()):
                    with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker", return_value=maker_instance):
                        with patch("entrypoints.visual_handler.publish_alert") as alert:
                            await visual_handler._run({"digest_date": "2026-10-31"})
        (event, status, fields), _ = alert.call_args
        assert (event, status) == ("Threads Delivery", "ALERT")
        assert "nothing stops a replay" in fields["Detail"] and "only after deleting what is live" in fields["Detail"]


class TestRemainingDeadline:
    """The Lambda's remaining time is converted to a plain monotonic float HERE; the context object
    itself is never threaded into the pipeline."""

    def test_none_without_a_context(self):
        assert remaining_deadline(None) is None

    def test_derived_from_the_remaining_millis(self):
        context = MagicMock()
        context.get_remaining_time_in_millis.return_value = 600_000
        deadline = remaining_deadline(context)
        assert deadline is not None
        assert 500 < deadline - time.monotonic() <= 600


class TestThreadsOutcomeAlert:
    """A digest that posted its root and only some replies used to be indistinguishable from a
    complete one. The publish path is this Lambda, so the notice belongs here."""

    def test_alerts_on_a_partial_reply_chain(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(4, 6), date(2026, 8, 18))
        sns.publish.assert_called_once()
        message = sns.publish.call_args.kwargs["Message"]
        assert "4/6 posts" in message
        assert "2026-08-18" in message

    def test_alerts_on_total_failure(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6), date(2026, 8, 18))
        assert "FAILED" in sns.publish.call_args.kwargs["Subject"]

    def test_a_total_failure_names_metas_error(self, monkeypatch):
        # An expired token (code 190) otherwise read like any failure, and its replay failed the same way.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        outcome = ThreadsDelivery(0, 6, error="HTTP 400, code 190, subcode 463, OAuthException")
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(outcome, date(2026, 8, 18))
        assert "HTTP 400, code 190, subcode 463, OAuthException" in sns.publish.call_args.kwargs["Message"]

    @pytest.mark.parametrize("posted", [1, 4])
    def test_a_live_root_is_deleted_before_the_stored_digest_is_re_posted(self, monkeypatch, posted):
        # Re-posting beside the live root left the day twice on the account.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(posted, 6, root_id="r1"), date(2026, 8, 18))
        message = sns.publish.call_args.kwargs["Message"]
        assert message.index("delete the day's root post and its replies") < message.index('"force_republish": true')

    def test_an_ambiguous_failure_says_the_root_may_be_live(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6, uncertain=True), date(2026, 8, 18))
        assert "MAY be live" in sns.publish.call_args.kwargs["Message"]

    def test_a_day_that_posted_nothing_names_the_command_that_re_posts_its_stored_digest(self, monkeypatch):
        # main.py --force-republish re-collected and wrote a DIFFERENT digest; the stored one is replayed
        # through this function, and the alert carries the exact command with the real date.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "omnisummary-dev-visual")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6, uncertain=True), date(2026, 8, 18))
        message = sns.publish.call_args.kwargs["Message"]
        assert "--function-name omnisummary-dev-visual" in message
        assert '"digest_date": "2026-08-18", "force_republish": true' in message
        assert "<date>" not in message

    def test_a_failed_day_whose_marker_is_still_held_gets_the_forced_command(self, monkeypatch):
        # A plain replay of a marked date skips silently: the alert must not hand out that command.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        monkeypatch.setenv("AWS_REGION", "ap-northeast-2")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6), date(2026, 8, 18), marker_kept=True)
        message = sns.publish.call_args.kwargs["Message"]
        assert '"force_republish": true' in message and "--region ap-northeast-2" in message

    def test_a_story_less_snapshot_is_not_sent_to_a_futile_replay(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 1), date(2026, 8, 18))
        message = sns.publish.call_args.kwargs["Message"]
        assert "main.py --date 2026-08-18 --force-republish" in message and "aws lambda invoke" not in message
        assert "OMNISUMMARY_EDITION=" not in message

    def test_a_story_less_snapshot_names_its_edition_in_the_rewrite_command(self, monkeypatch):
        # Without the prefix, main.py loaded the AI/ML config and rewrote (and could re-post) the AI/ML day.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        monkeypatch.setenv("OMNISUMMARY_EDITION", "invest")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 1), date(2026, 8, 18))
        message = sns.publish.call_args.kwargs["Message"]
        assert "OMNISUMMARY_EDITION=invest uv run python main.py --date 2026-08-18 --force-republish" in message

    def test_a_detached_reply_is_named_with_the_root(self, monkeypatch):
        # 2026-10-27: a reply went up as its own post and the alert could only say "incomplete".
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        outcome = ThreadsDelivery(5, 6, True, root_id="root-1", detached=("stray-4",))
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(outcome, date(2026, 10, 27))
        message = sns.publish.call_args.kwargs["Message"]
        assert "root-1" in message and "stray-4" in message and "delete" in message

    def test_a_replay_can_force_a_date_whose_marker_was_kept(self):
        assert visual_handler._requested_force({"digest_date": "2026-08-18", "force_republish": True}) is True
        assert visual_handler._requested_force({"requestPayload": {"force_republish": True}}) is False  # DLQ
        assert visual_handler._requested_force({"digest_date": "2026-08-18"}) is False
        assert visual_handler._requested_force({"force_republish": "yes"}) is False

    def test_silent_on_a_complete_post(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(6, 6, True), date(2026, 8, 18))
        sns.publish.assert_not_called()

    def test_alerts_on_a_text_only_day(self, monkeypatch):
        # `expected` counts POSTS, so a day whose visual never made it was complete success by that
        # measure and said nothing: the image is dropped on a render failure, a missing OpenAI key or
        # an unreadable secret, and the only trace was one log line inside the maker.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(6, 6, False), date(2026, 8, 18))
        sns.publish.assert_called_once()
        assert "TEXT-ONLY" in sns.publish.call_args.kwargs["Message"]

    def test_an_edition_without_comics_posts_text_only_silently(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(
                ThreadsDelivery(6, 6, False), date(2026, 8, 18), comic_expected=False
            )
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6), date(2026, 8, 18), comic_expected=False)
        # Only the delivery failure alerts: no comic was owed.
        sns.publish.assert_called_once()
        assert "TEXT-ONLY" not in sns.publish.call_args.kwargs["Message"]

    def test_the_text_only_alert_names_the_cause(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(
                ThreadsDelivery(6, 6, False),
                date(2026, 8, 18),
                visual_failure="the image render failed: RateLimitError: organization_spend_limit_exceeded",
            )
        assert "organization_spend_limit_exceeded" in sns.publish.call_args.kwargs["Message"]

    def test_a_failed_day_alerts_once_not_twice(self, monkeypatch):
        # A total failure has no image either; it must not produce a second, redundant notice.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6), date(2026, 8, 18))
        sns.publish.assert_called_once()

    def test_no_op_without_the_topic_env(self, monkeypatch):
        monkeypatch.delenv("ALERT_SNS_TOPIC_ARN", raising=False)
        with patch("adapters.alerts.boto3.client") as client:
            visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6), date(2026, 8, 18))
        client.assert_not_called()

    def test_no_op_without_an_outcome(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
        with patch("adapters.alerts.boto3.client") as client:
            visual_handler._maybe_alert_threads_outcome(None, date(2026, 8, 18))
        client.assert_not_called()


def test_the_replay_command_names_the_operators_profile_so_it_pastes():
    # A "<profile>" placeholder read as a shell redirect, so the pasted command failed.
    command = visual_handler._replay_command(date(2026, 11, 7), force=True, profile="research")
    assert "--profile research " in command and "<profile>" not in command
    assert "--profile" not in visual_handler._replay_command(date(2026, 11, 7), force=True)


def test_the_alert_carries_the_configured_profile(monkeypatch):
    monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:ap-northeast-2:1:alerts")
    with patch("adapters.alerts.boto3.client") as client:
        visual_handler._maybe_alert_threads_outcome(ThreadsDelivery(0, 6), date(2026, 8, 18), profile="research")
    assert "--profile research " in client.return_value.publish.call_args.kwargs["Message"]


@pytest.mark.asyncio
async def test_a_day_whose_marker_the_ledger_still_holds_is_alerted_with_the_forced_command():
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    store = MagicMock()
    maker = MagicMock()
    maker.run = AsyncMock(return_value=False)
    maker.threads_outcome = ThreadsDelivery(0, 6)
    maker.threads_unprotected = False
    maker.threads_ledger.already_posted.return_value = True
    with patch("entrypoints.visual_handler.Config.load", return_value=config):
        with patch("entrypoints.visual_handler.bootstrap.memory_store", return_value=store):
            with patch("entrypoints.visual_handler.bootstrap.daily_visual_maker", return_value=maker):
                with patch("entrypoints.visual_handler.publish_alert") as alert:
                    with pytest.raises(RuntimeError, match="posted nothing"):
                        await visual_handler._run({"digest_date": "2026-08-18"})
    assert '"force_republish": true' in alert.call_args.args[2]["Detail"]
