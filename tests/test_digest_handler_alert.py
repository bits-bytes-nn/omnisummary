import json
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from domain.alerting import AlertState
from domain.models import HealthReport, SourceHealth, SourceStatus
from entrypoints import digest_handler
from shared.constants import ALERT_STATE_KEY
from tests.fakes import MemoryStateStore

DAY = date(2026, 12, 14)


def _report_with_failure() -> HealthReport:
    return HealthReport(
        sources=[
            SourceHealth(name="rss", item_count=5, status=SourceStatus.OK),
            SourceHealth(name="reddit", item_count=0, status=SourceStatus.FAILED, detail="403"),
        ]
    )


class TestMaybeAlert:
    def test_no_topic_arn_skips(self, monkeypatch):
        monkeypatch.delenv("ALERT_SNS_TOPIC_ARN", raising=False)
        with patch("entrypoints.digest_handler.boto3.client") as mock_client:
            digest_handler._maybe_alert(_report_with_failure(), None, None, DAY)
        mock_client.assert_not_called()

    def test_no_failures_skips(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        healthy = HealthReport(sources=[SourceHealth(name="rss", item_count=5, status=SourceStatus.OK)])
        with patch("entrypoints.digest_handler.boto3.client") as mock_client:
            digest_handler._maybe_alert(healthy, None, None, DAY)
        mock_client.assert_not_called()

    def test_publishes_on_failure(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(_report_with_failure(), None, None, DAY)
        sns.publish.assert_called_once()
        kwargs = sns.publish.call_args.kwargs
        assert kwargs["TopicArn"] == "arn:aws:sns:::topic"
        # Unified project alarm format, with the affected sources in the subject: a new failure arrived under
        # the same subject as the daily Reddit 404 and went unread for six days.
        assert kwargs["Subject"] == "[omnisummary] Source Health (reddit) — ALERT"
        assert "reddit" in kwargs["Message"]
        assert "[FAILED] reddit" in kwargs["Message"]

    def test_subject_names_the_real_project_and_stage(self, monkeypatch):
        # With the hardcoded default a dev-stage and a prod-stage alert were byte-identical, so a
        # second deployment alerted under the wrong name.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        monkeypatch.setenv("PROJECT_NAME", "omnisummary")
        monkeypatch.setenv("STAGE", "prod")
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(_report_with_failure(), None, None, DAY)
        assert sns.publish.call_args.kwargs["Subject"] == "[omnisummary/prod] Source Health (reddit) — ALERT"

    def test_message_carries_the_correlation_id(self, monkeypatch):
        # The id is set on every invocation but appeared in no alert, so an operator could not get
        # from the mail to the matching JSON log lines.
        from shared.logger import set_correlation_id

        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        set_correlation_id("abc123def456")
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(_report_with_failure(), None, None, DAY)
        assert "abc123def456" in sns.publish.call_args.kwargs["Message"]
        assert "Correlation id" in sns.publish.call_args.kwargs["Message"]

    def test_publishes_on_stale_source(self, monkeypatch):
        # A STALE source (items served off a park file whose local sync stopped) must alert too —
        # it isn't a FAILURE, so the failed-only gate stayed silent for days.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        report = HealthReport(
            sources=[
                SourceHealth(name="rss", item_count=5, status=SourceStatus.OK),
                SourceHealth(name="youtube", item_count=3, status=SourceStatus.STALE, detail="72.0h old"),
            ]
        )
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(report, None, None, DAY)
        sns.publish.assert_called_once()
        message = sns.publish.call_args.kwargs["Message"]
        assert "New or changed: youtube (STALE)" in message

    def test_publish_error_is_swallowed(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        sns = MagicMock()
        sns.publish.side_effect = Exception("network down")
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(_report_with_failure(), None, None, DAY)
        sns.publish.assert_called_once()  # attempted, and its failure did not escape


class TestEmptySourceAlert:
    """A source that ran clean and returned NOTHING is dark: no exception, no stale park file, no
    failure ratio. Only the sources config NAMES may alert, so reddit/x quiet days can't page daily."""

    @staticmethod
    def _report_with_empty() -> HealthReport:
        return HealthReport(
            sources=[
                SourceHealth(name="rss", item_count=5, status=SourceStatus.OK),
                SourceHealth(name="reddit", item_count=0, status=SourceStatus.EMPTY),
                SourceHealth(name="web_search", item_count=0, status=SourceStatus.EMPTY),
            ]
        )

    def test_an_unwatched_empty_source_does_not_alert(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        with patch("entrypoints.digest_handler.boto3.client") as mock_client:
            digest_handler._maybe_alert(self._report_with_empty(), [], None, DAY)
        mock_client.assert_not_called()

    def test_a_watched_empty_source_alerts(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(self._report_with_empty(), ["web_search"], None, DAY)
        sns.publish.assert_called_once()
        message = sns.publish.call_args.kwargs["Message"]
        assert "New or changed: web_search (EMPTY)" in message
        # reddit is empty too, but it is not on the watch list — it must not appear as an incident.
        assert "reddit" not in message.split("Report:")[0]


class TestRankingHealthAlert:
    """A ranking batch that fails every retry deletes ~40 candidates from the day; the digest that
    follows looks entirely normal. Published separately from the collector alert (which runs BEFORE
    the pipeline), so a pipeline exception can never swallow the collector notice."""

    @staticmethod
    def _digest(**kwargs):
        from domain.models import DigestResult

        return DigestResult(digest_text="body", **kwargs)

    def test_publishes_when_candidates_were_lost(self, monkeypatch):
        from datetime import date

        from domain.models import RankingHealth

        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        sns = MagicMock()
        health = RankingHealth(batches_total=3, batches_failed=1, items_total=90, items_scored=60, items_lost=30)
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert_ranking(self._digest(ranking_health=health), date(2026, 8, 18), 0.8)
        sns.publish.assert_called_once()
        assert "Ranking Health" in sns.publish.call_args.kwargs["Subject"]
        assert "30 of 90 candidates" in sns.publish.call_args.kwargs["Message"]

    def test_silent_on_a_complete_ranking_pass(self, monkeypatch):
        from datetime import date

        from domain.models import RankingHealth

        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        with patch("entrypoints.digest_handler.boto3.client") as client:
            clean = RankingHealth(batches_total=2, items_total=60)
            digest_handler._maybe_alert_ranking(self._digest(ranking_health=clean), date(2026, 8, 18), 0.8)
            digest_handler._maybe_alert_ranking(None, date(2026, 8, 18), 0.8)
        client.assert_not_called()


class TestAvailabilityHealth:
    """A degraded availability step is a DEGRADED source in the Source Health alert; a clean one is silent."""

    def test_a_degraded_step_alerts_as_a_degraded_source(self, monkeypatch):
        from domain.models import DigestResult

        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        digest = DigestResult(digest_text="t")
        digest.availability_health = SourceHealth(
            name="availability", status=SourceStatus.DEGRADED, detail="regional catalog could not be read this run"
        )
        with patch("adapters.alerts.boto3.client") as mock_client:
            digest_handler._maybe_alert_availability(digest, None, DAY)
        message = mock_client.return_value.publish.call_args.kwargs["Message"]
        assert "availability" in message and "could not be read this run" in message

    def test_a_clean_step_or_no_step_is_silent(self, monkeypatch):
        from domain.models import DigestResult

        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        clean = DigestResult(digest_text="t")
        clean.availability_health = SourceHealth(name="availability", item_count=4)
        with patch("adapters.alerts.boto3.client") as mock_client:
            digest_handler._maybe_alert_availability(clean, None, DAY)
            digest_handler._maybe_alert_availability(DigestResult(digest_text="t"), None, DAY)
            digest_handler._maybe_alert_availability(None, None, DAY)
        mock_client.return_value.publish.assert_not_called()


class TestChangeOnlySourceHealth:
    """A change emails, and a failure once more on its second run; the Reddit 404 that repeated every day from 11-17
    (about 52 identical emails) is then logged, with a weekly reminder. A new failure or a recovery still emails."""

    @staticmethod
    def _send(report, store, day, watched=None):
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(report, watched, store, day)
        return sns.publish.call_args_list

    def test_an_unchanged_failure_emails_twice_then_weekly(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        assert len(self._send(_report_with_failure(), store, DAY)) == 1
        assert self._send(_report_with_failure(), store, DAY) == []  # a re-run the same day is not a second run
        [second] = self._send(_report_with_failure(), store, DAY + timedelta(days=1))
        assert "Failing a second run in a row, act on it: reddit" in second.kwargs["Message"]
        for offset in range(2, 8):
            assert self._send(_report_with_failure(), store, DAY + timedelta(days=offset)) == []
        reminder = self._send(_report_with_failure(), store, DAY + timedelta(days=8))
        assert len(reminder) == 1
        assert "Source Health reminder (reddit)" in reminder[0].kwargs["Subject"]
        assert "Still unhealthy: reddit since 2026-12-14" in reminder[0].kwargs["Message"]

    def test_a_failure_remembered_from_before_the_second_mail_is_not_mailed_again(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        self._send(_report_with_failure(), store, DAY - timedelta(days=3))
        state = json.loads(store.read(ALERT_STATE_KEY))
        del state["sources"]["reddit"]["persisted"]
        store.write(ALERT_STATE_KEY, json.dumps(state))
        assert self._send(_report_with_failure(), store, DAY) == []

    def test_a_new_failure_beside_a_known_one_emails_and_names_only_the_new_one(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        self._send(_report_with_failure(), store, DAY - timedelta(days=1))
        self._send(_report_with_failure(), store, DAY)
        report = _report_with_failure()
        report.sources.append(
            SourceHealth(name="web_search", status=SourceStatus.FAILED, detail="pay-as-you-go limit reached")
        )
        [call] = self._send(report, store, DAY + timedelta(days=1))
        assert call.kwargs["Subject"] == "[omnisummary] Source Health (web_search) — ALERT"
        assert "Still unhealthy: reddit" in call.kwargs["Message"]

    def test_a_failed_source_failing_for_a_new_reason_emails(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        self._send(_report_with_failure(), store, DAY)
        report = _report_with_failure()
        report.sources[1].detail = "429"
        assert len(self._send(report, store, DAY + timedelta(days=1))) == 1

    def test_a_degraded_count_that_moves_is_not_a_change(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        degraded = HealthReport(sources=[SourceHealth(name="rsshub", status=SourceStatus.DEGRADED, detail="12 of 42")])
        self._send(degraded, store, DAY - timedelta(days=1))
        self._send(degraded, store, DAY)
        degraded.sources[0].detail = "15 of 42"
        assert self._send(degraded, store, DAY + timedelta(days=1)) == []

    def test_a_recovery_emails_once(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        self._send(_report_with_failure(), store, DAY)
        healthy = HealthReport(
            sources=[SourceHealth(name="rss", item_count=5), SourceHealth(name="reddit", item_count=3)]
        )
        [call] = self._send(healthy, store, DAY + timedelta(days=1))
        assert call.kwargs["Subject"] == "[omnisummary] Source Health (reddit) — OK"
        assert self._send(healthy, store, DAY + timedelta(days=2)) == []

    def test_a_recovery_beside_an_ongoing_failure_names_both_and_stays_alert(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        both = _report_with_failure()
        both.sources.append(SourceHealth(name="web_search", status=SourceStatus.FAILED, detail="limit reached"))
        self._send(both, store, DAY)
        web_back = _report_with_failure()
        web_back.sources.append(SourceHealth(name="web_search", item_count=6))
        [call] = self._send(web_back, store, DAY + timedelta(days=1))
        assert call.kwargs["Subject"] == "[omnisummary] Source Health (web_search, reddit) — ALERT"

    def test_a_report_on_one_input_leaves_the_others_alone(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        self._send(_report_with_failure(), store, DAY - timedelta(days=1))
        self._send(_report_with_failure(), store, DAY)
        availability = HealthReport(sources=[SourceHealth(name="availability", item_count=4)])
        assert self._send(availability, store, DAY) == []
        assert self._send(_report_with_failure(), store, DAY + timedelta(days=1)) == []

    def test_a_transition_whose_email_failed_is_sent_again_next_run(self, monkeypatch):
        # Saving the state before the publish turned one SNS error into a silently lost transition.
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        sns = MagicMock()
        sns.publish.side_effect = Exception("throttled")
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(_report_with_failure(), None, store, DAY)
        assert store.read(ALERT_STATE_KEY) is None
        assert len(self._send(_report_with_failure(), store, DAY + timedelta(days=1))) == 1

    def test_a_source_removed_from_config_is_forgotten_not_reminded(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        self._send(_report_with_failure(), store, DAY)
        without_reddit = HealthReport(sources=[SourceHealth(name="rss", item_count=5)])
        sns = MagicMock()
        with patch("entrypoints.digest_handler.boto3.client", return_value=sns):
            digest_handler._maybe_alert(without_reddit, None, store, DAY + timedelta(days=8), {"rss"})
        sns.publish.assert_not_called()
        assert "reddit" not in AlertState.model_validate_json(store.read(ALERT_STATE_KEY) or "{}").sources


class TestRankingFloor:
    def test_a_loss_above_the_floor_is_logged_not_emailed(self, monkeypatch):
        from domain.models import DigestResult, RankingHealth

        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        health = RankingHealth(batches_total=4, batches_failed=0, items_total=150, items_scored=131, items_lost=19)
        with patch("entrypoints.digest_handler.boto3.client") as client:
            digest_handler._maybe_alert_ranking(
                DigestResult(digest_text="b", ranking_health=health), date(2026, 12, 1), 0.8
            )
        client.assert_not_called()


class TestAwsEditionRuns:
    """The AWS edition's two reports per run (collectors, then availability) over consecutive runs."""

    @staticmethod
    def _config():
        from pathlib import Path

        from shared import Config

        config = Config.from_yaml(str(Path(__file__).resolve().parents[1] / "config" / "aws-template.yaml"))
        assert config.pipeline.availability is not None
        return config

    @staticmethod
    def _run_once(config, store, day, collectors: HealthReport):
        from domain.models import DigestResult

        digest = DigestResult(digest_text="t")
        digest.availability_health = SourceHealth(
            name="availability", status=SourceStatus.DEGRADED, detail="regional catalog could not be read this run"
        )
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            known = digest_handler._known_sources(config, collectors)
            digest_handler._maybe_alert(collectors, None, store, day, known)
            digest_handler._maybe_alert_availability(digest, store, day)
        return sns.publish.call_args_list

    def test_a_degraded_availability_emails_on_two_runs_then_as_a_reminder(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        config, store = self._config(), MemoryStateStore()
        collectors = HealthReport(sources=[SourceHealth(name="aws_whats_new", item_count=9)])
        first = self._run_once(config, store, DAY, collectors)
        second = self._run_once(config, store, DAY + timedelta(days=7), collectors)
        third = self._run_once(config, store, DAY + timedelta(days=14), collectors)
        for [call] in (first, second):
            assert call.kwargs["Subject"] == "[omnisummary] Source Health (availability) — ALERT"
        assert [c.kwargs["Subject"] for c in third] == ["[omnisummary] Source Health reminder (availability) — ALERT"]

    def test_no_collector_ran_keeps_the_remembered_failures(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        config, store = self._config(), MemoryStateStore()
        self._run_once(config, store, DAY, _report_with_failure())
        assert digest_handler._known_sources(config, HealthReport()) is None
        self._run_once(config, store, DAY + timedelta(days=1), HealthReport())
        assert "reddit" in AlertState.model_validate_json(store.read(ALERT_STATE_KEY) or "{}").sources

    def test_the_one_input_report_never_sends_the_weekly_reminder(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        degraded = HealthReport(
            sources=[SourceHealth(name="availability", status=SourceStatus.DEGRADED, detail="catalog unread")]
        )
        sns = MagicMock()
        with patch("adapters.alerts.boto3.client", return_value=sns):
            digest_handler._maybe_alert(degraded, None, store, DAY, remind=False)
            digest_handler._maybe_alert(degraded, None, store, DAY + timedelta(days=1), remind=False)
            digest_handler._maybe_alert(degraded, None, store, DAY + timedelta(days=9), remind=False)
        assert len(sns.publish.call_args_list) == 2
