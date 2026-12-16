import json
from datetime import date, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from application.ports import MemoryStore, StateReadError
from application.run_health import (
    TOKEN_REFRESH_CHECK,
    Expectation,
    RunHealthState,
    digest_check,
    judge,
    last_digest_run,
    last_token_refresh,
)
from domain.models import SourceStatus
from entrypoints import digest_handler
from shared.constants import RUN_HEALTH_STATE_KEY
from shared.naming import THREADS_REFRESH_HEARTBEAT
from tests.fakes import MemoryStateStore

TODAY = date(2026, 12, 15)


class DictMemory(MemoryStore):
    def __init__(self, dates: list[date] | None = None) -> None:
        self.raw: dict[str, dict[str, Any]] = {d.isoformat(): {"digest_result": {}} for d in dates or []}

    def put_raw(self, digest_date: str, state: dict[str, Any]) -> None:
        self.raw[digest_date] = state

    def get_raw(self, digest_date: str) -> dict[str, Any] | None:
        return self.raw.get(digest_date)


def _status(report, name: str) -> SourceStatus:
    return next(s.status for s in report.sources if s.name == name)


class TestJudge:
    def test_records_within_their_allowed_age_are_healthy(self):
        expectations = [
            Expectation(TOKEN_REFRESH_CHECK, TODAY - timedelta(days=9), 9, "token refresh"),
            Expectation(digest_check("aws"), TODAY - timedelta(days=8), 8, "digest run"),
        ]
        report, _ = judge(expectations, RunHealthState(), TODAY, {e.name for e in expectations})
        assert all(s.status == SourceStatus.OK for s in report.sources)

    def test_a_stale_heartbeat_is_reported(self):
        expected = Expectation(TOKEN_REFRESH_CHECK, TODAY - timedelta(days=10), 9, "token refresh")
        report, _ = judge([expected], RunHealthState(), TODAY, {TOKEN_REFRESH_CHECK})
        [entry] = report.sources
        assert entry.status == SourceStatus.STALE
        assert "2026-12-05" in (entry.detail or "") and "10 days ago" in (entry.detail or "")

    def test_a_missing_record_gets_the_grace_of_a_run_on_the_day_watching_began(self):
        name = digest_check("aws")
        expected = Expectation(name, None, 8, "digest run")
        report, watching = judge([expected], RunHealthState(), TODAY, {name})
        assert _status(report, name) == SourceStatus.OK and watching == {name: TODAY}
        later = TODAY + timedelta(days=9)
        report, watching = judge([expected], RunHealthState(watching=watching), later, {name})
        assert _status(report, name) == SourceStatus.STALE and watching == {name: TODAY}

    def test_a_check_that_could_not_run_keeps_its_watch_date_and_a_removed_one_is_forgotten(self):
        state = RunHealthState(watching={"kept": TODAY - timedelta(days=3), "removed": TODAY})
        _, watching = judge([], state, TODAY, {"kept"})
        assert watching == {"kept": TODAY - timedelta(days=3)}


class TestReaders:
    def test_heartbeat_is_read_as_a_local_date(self):
        store = MemoryStateStore()
        store.write(THREADS_REFRESH_HEARTBEAT, json.dumps({"refreshed_at": "2026-12-14T16:30:00+00:00"}))
        assert last_token_refresh(store, "Asia/Seoul") == date(2026, 12, 15)

    @pytest.mark.parametrize("content", [None, "{}", '{"refreshed_at": "garbage"}', "not json"])
    def test_no_usable_heartbeat_is_none(self, content):
        store = MemoryStateStore()
        if content is not None:
            store.write(THREADS_REFRESH_HEARTBEAT, content)
        assert last_token_refresh(store, "Asia/Seoul") is None

    def test_newest_snapshot_within_the_window(self):
        memory = DictMemory([TODAY - timedelta(days=2), TODAY - timedelta(days=6)])
        assert last_digest_run(memory, TODAY, 8) == TODAY - timedelta(days=2)
        assert last_digest_run(DictMemory([TODAY - timedelta(days=9)]), TODAY, 8) is None


def _config() -> MagicMock:
    config = MagicMock()
    config.edition = ""
    config.aws.timezone = "Asia/Seoul"
    config.aws.threads_token_refresh_days = 7
    config.aws.days_between_runs = 1
    config.pipeline.enable_threads_post = True
    return config


def _weekly() -> MagicMock:
    config = MagicMock()
    config.aws.days_between_runs = 7
    return config


class TestWatchRuns:
    @pytest.fixture
    def env(self, monkeypatch):
        monkeypatch.setenv("ALERT_SNS_TOPIC_ARN", "arn:aws:sns:::topic")
        store = MemoryStateStore()
        memories = {"": DictMemory([TODAY]), "aws": DictMemory([TODAY - timedelta(days=3)])}
        sns = MagicMock()
        bootstrap = MagicMock()
        bootstrap.memory_store.side_effect = lambda config, edition: memories[edition]
        monkeypatch.setattr(digest_handler, "bootstrap", bootstrap)
        monkeypatch.setattr(digest_handler, "local_editions", lambda: ["aws"])
        monkeypatch.setattr(digest_handler.Config, "load", lambda edition=None: _weekly())
        with patch("adapters.alerts.boto3.client", return_value=sns):
            yield store, memories, sns

    @staticmethod
    def _beat(store: MemoryStateStore, day: date) -> None:
        store.write(THREADS_REFRESH_HEARTBEAT, json.dumps({"refreshed_at": f"{day.isoformat()}T12:00:00+09:00"}))

    def test_healthy_runs_send_nothing_and_save_the_watch(self, env):
        store, _, sns = env
        self._beat(store, TODAY - timedelta(days=2))
        digest_handler._watch_runs(_config(), store, TODAY)
        sns.publish.assert_not_called()
        state = RunHealthState.model_validate_json(store.read(RUN_HEALTH_STATE_KEY) or "{}")
        assert set(state.watching) == {TOKEN_REFRESH_CHECK, digest_check(""), digest_check("aws")}
        assert not state.alerts.sources

    def test_a_stale_heartbeat_is_emailed_once_then_its_recovery(self, env):
        store, _, sns = env
        self._beat(store, TODAY - timedelta(days=10))
        digest_handler._watch_runs(_config(), store, TODAY)
        assert sns.publish.call_count == 1
        kwargs = sns.publish.call_args.kwargs
        assert kwargs["Subject"] == f"[omnisummary] Run Health ({TOKEN_REFRESH_CHECK}) — ALERT"
        assert "last token refresh on 2026-12-05" in kwargs["Message"]
        digest_handler._watch_runs(_config(), store, TODAY + timedelta(days=1))
        assert sns.publish.call_count == 1  # unchanged: logged, not emailed
        self._beat(store, TODAY + timedelta(days=2))
        digest_handler._watch_runs(_config(), store, TODAY + timedelta(days=2))
        assert sns.publish.call_count == 2
        assert sns.publish.call_args.kwargs["Subject"].endswith("— OK")

    def test_a_weekly_edition_without_a_snapshot_is_reported_after_its_grace(self, env):
        store, memories, sns = env
        memories["aws"].raw.clear()
        self._beat(store, TODAY)
        digest_handler._watch_runs(_config(), store, TODAY)
        sns.publish.assert_not_called()  # the first look starts the watch
        self._beat(store, TODAY + timedelta(days=9))
        memories[""].raw[(TODAY + timedelta(days=9)).isoformat()] = {"digest_result": {}}
        digest_handler._watch_runs(_config(), store, TODAY + timedelta(days=9))
        sns.publish.assert_called_once()
        assert digest_check("aws") in sns.publish.call_args.kwargs["Subject"]

    def test_a_weekly_edition_that_skipped_its_run_is_reported(self, env):
        store, memories, sns = env
        memories["aws"].raw = {(TODAY - timedelta(days=9)).isoformat(): {"digest_result": {}}}
        state = RunHealthState(watching={digest_check("aws"): TODAY - timedelta(days=30)})
        store.write(RUN_HEALTH_STATE_KEY, state.model_dump_json())
        self._beat(store, TODAY)
        digest_handler._watch_runs(_config(), store, TODAY)
        assert sns.publish.call_args.kwargs["Subject"] == f"[omnisummary] Run Health ({digest_check('aws')}) — ALERT"

    def test_a_failed_email_is_sent_again_next_run(self, env):
        store, _, sns = env
        self._beat(store, TODAY - timedelta(days=10))
        sns.publish.side_effect = RuntimeError("throttled")
        digest_handler._watch_runs(_config(), store, TODAY)
        sns.publish.side_effect = None
        digest_handler._watch_runs(_config(), store, TODAY + timedelta(days=1))
        assert sns.publish.call_count == 2 and "ALERT" in sns.publish.call_args.kwargs["Subject"]

    def test_an_unreadable_check_is_left_out_and_keeps_its_alert(self, env):
        store, memories, sns = env
        self._beat(store, TODAY - timedelta(days=10))
        digest_handler._watch_runs(_config(), store, TODAY)
        assert sns.publish.call_count == 1
        store.write(THREADS_REFRESH_HEARTBEAT, "")
        with patch.object(digest_handler, "last_token_refresh", side_effect=RuntimeError("denied")):
            digest_handler._watch_runs(_config(), store, TODAY + timedelta(days=1))
        assert sns.publish.call_count == 1  # no false recovery
        state = RunHealthState.model_validate_json(store.read(RUN_HEALTH_STATE_KEY) or "{}")
        assert TOKEN_REFRESH_CHECK in state.alerts.sources

    def test_a_deployment_that_never_posts_expects_no_token_refresh(self, env):
        store, _, sns = env
        config = _config()
        config.pipeline.enable_threads_post = False
        digest_handler._watch_runs(config, store, TODAY + timedelta(days=30))
        sns.publish.assert_not_called()
        state = RunHealthState.model_validate_json(store.read(RUN_HEALTH_STATE_KEY) or "{}")
        assert TOKEN_REFRESH_CHECK not in state.watching

    def test_an_unreadable_state_skips_the_check_and_keeps_the_state(self, env, monkeypatch):
        store, _, sns = env
        store.write(RUN_HEALTH_STATE_KEY, RunHealthState(watching={"x": TODAY}).model_dump_json())
        saved = store.read(RUN_HEALTH_STATE_KEY)
        monkeypatch.setattr(store, "read", MagicMock(side_effect=StateReadError("denied")))
        digest_handler._watch_runs(_config(), store, TODAY)
        sns.publish.assert_not_called()
        assert store.blobs[RUN_HEALTH_STATE_KEY] == saved

    def test_nothing_here_fails_the_run(self, env):
        store, _, _ = env
        with patch.object(digest_handler, "judge", side_effect=RuntimeError("boom")):
            digest_handler._watch_runs(_config(), store, TODAY)


class TestRunWatches:
    async def test_only_the_ai_edition_watches_and_it_does_after_a_failed_run(self, monkeypatch):
        monkeypatch.setattr(digest_handler, "bootstrap", MagicMock())
        watch = MagicMock()
        monkeypatch.setattr(digest_handler, "_watch_runs", watch)
        monkeypatch.setattr(digest_handler, "resolve_digest_window", lambda config, date: (TODAY, MagicMock()))

        async def _boom(*args):
            raise RuntimeError("boom")

        monkeypatch.setattr(digest_handler, "_digest", _boom)
        for edition, calls in (("", 1), ("invest", 1)):
            config = _config()
            config.edition = edition
            monkeypatch.setattr(digest_handler.Config, "load", lambda config=config: config)
            with pytest.raises(RuntimeError, match="boom"):
                await digest_handler._run({})
            assert watch.call_count == calls
