from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import main
from application.digest_pipeline import PipelineRun
from domain.models import CollectedItem
from shared.constants import SourceType


@pytest.fixture(autouse=True)
def _adapters(monkeypatch):
    monkeypatch.setattr(main, "bootstrap", MagicMock())
    monkeypatch.setattr(main, "credentials_problem", lambda aws: "")


@pytest.mark.parametrize(
    ("argv", "collects"),
    [([], False), (["--dry-run"], True), (["--force-republish"], True)],
)
async def test_a_date_already_on_threads_runs_only_when_asked(argv, collects):
    # A second run for a posted date used to persist its own snapshot, leads and ledger over the record.
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    with patch("sys.argv", ["main.py", *argv]):
        config = MagicMock()
        config.aws.timezone = "Asia/Seoul"
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                with patch.object(main, "already_published", return_value=True):
                    collect = AsyncMock(return_value=([], MagicMock()))
                    with patch.object(main, "run_collectors_with_health", new=collect):
                        code = await main.main()
    assert collect.await_count == (1 if collects else 0)
    assert code == (1 if collects else 0)  # collecting nothing is a failure; a skipped posted day is not


async def test_missing_aws_credentials_stop_the_run_before_anything_is_collected(monkeypatch, caplog):
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    monkeypatch.setattr(main, "credentials_problem", lambda aws: "no AWS credentials found")
    collect = AsyncMock()
    monkeypatch.setattr(main, "run_collectors_with_health", collect)
    with patch("sys.argv", ["main.py", "--dry-run"]), patch.object(main.Config, "load", return_value=config):
        assert await main.main() == 1
    collect.assert_not_awaited()
    assert "no AWS credentials found: set aws.profile" in caplog.text


async def test_a_future_date_is_refused():
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    with patch("sys.argv", ["main.py", "--date", "2999-01-01"]):
        with patch.object(main.Config, "load", return_value=config):
            with pytest.raises(SystemExit):
                await main.main()


def test_an_unknown_source_is_refused():
    with patch("sys.argv", ["main.py", "--sources", "x"]):
        with pytest.raises(SystemExit):
            import asyncio

            asyncio.run(main.main())


async def test_no_digest_exits_nonzero():
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    with patch("sys.argv", ["main.py", "--dry-run"]):
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                collect = AsyncMock(return_value=([MagicMock()], MagicMock()))
                with patch.object(main, "run_collectors_with_health", new=collect):
                    with patch.object(main.bootstrap, "digest_run", new=AsyncMock(return_value=None)):
                        assert await main.main() == 1


async def test_a_local_run_stores_the_digest_before_posting_it_inline():
    # A store that failed after the post went up would leave the day's posted digest stored nowhere.
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    order: list[str] = []
    digest = MagicMock()
    with patch("sys.argv", ["main.py", "--force-republish"]):
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                collect = AsyncMock(return_value=([MagicMock()], MagicMock()))
                with patch.object(main, "run_collectors_with_health", new=collect):
                    with patch.object(
                        main.bootstrap, "digest_run", new=AsyncMock(return_value=PipelineRun([], [MagicMock()], digest))
                    ):
                        with patch.object(main, "persist_digest", side_effect=lambda *a: order.append("persist")):
                            publish = AsyncMock(side_effect=lambda *a, **k: order.append("publish"))
                            with patch.object(main, "publish_inline", new=publish):
                                assert await main.main() == 0
    assert order == ["persist", "publish"]
    assert publish.await_args.kwargs["force_republish"] is True
    main.bootstrap.memory_store.assert_any_call(config)  # this edition's config, never a shared path


async def test_an_incomplete_local_post_exits_nonzero():
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    failed = AsyncMock(side_effect=main.PublishIncomplete("5/6 posts"))
    with patch("sys.argv", ["main.py"]):
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                with patch.object(main, "already_published", return_value=False):
                    collect = AsyncMock(return_value=([MagicMock()], MagicMock()))
                    with patch.object(main, "run_collectors_with_health", new=collect):
                        with patch.object(
                            main.bootstrap,
                            "digest_run",
                            new=AsyncMock(return_value=PipelineRun([], [MagicMock()], MagicMock())),
                        ):
                            with patch.object(main, "persist_digest"), patch.object(main, "publish_inline", new=failed):
                                assert await main.main() == 1


async def test_a_dry_run_stores_and_posts_nothing():
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    with patch("sys.argv", ["main.py", "--dry-run"]):
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                collect = AsyncMock(return_value=([MagicMock()], MagicMock()))
                with patch.object(main, "run_collectors_with_health", new=collect):
                    with patch.object(
                        main.bootstrap,
                        "digest_run",
                        new=AsyncMock(return_value=PipelineRun([], [MagicMock()], MagicMock())),
                    ):
                        with patch.object(main, "persist_digest") as persist:
                            with patch.object(main, "publish_inline", new=AsyncMock()) as publish:
                                assert await main.main() == 0
                        assert main.bootstrap.digest_run.await_args.kwargs["dry_run"] is True
    persist.assert_not_called()
    publish.assert_not_awaited()


async def test_a_pin_that_could_not_be_fetched_writes_and_posts_nothing():
    # The operator asked for that story; a digest without it overwrote the day's record and posted.
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    with patch("sys.argv", ["main.py", "--pin-url", "https://paid.example/a", "--force-republish"]):
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                with patch.object(main, "already_published", return_value=False):
                    collect = AsyncMock(return_value=([MagicMock()], MagicMock()))
                    with patch.object(main, "run_collectors_with_health", new=collect):
                        with patch.object(main.bootstrap, "pinned_items", new=AsyncMock(return_value=[])):
                            with patch.object(main.bootstrap, "digest_run", new=AsyncMock()) as pipeline:
                                assert await main.main() == 1
    pipeline.assert_not_awaited()


async def test_a_pin_fetched_under_its_canonical_url_is_not_reported_missing(monkeypatch):
    config = MagicMock()
    config.aws.timezone = "Asia/Seoul"
    window = (date(2026, 10, 26), datetime(2026, 10, 26, 15, tzinfo=UTC))
    fetched = CollectedItem(item_id="p", source_type=SourceType.WEB, title="p", url="https://example.com/a/")
    argv = ["main.py", "--pin-url", "https://Example.com/a?utm_source=x", "--force-republish"]
    with patch("sys.argv", argv):
        with patch.object(main.Config, "load", return_value=config):
            with patch.object(main, "resolve_digest_window", return_value=window):
                with patch.object(main, "already_published", return_value=False):
                    collect = AsyncMock(return_value=([], MagicMock()))
                    with patch.object(main, "run_collectors_with_health", new=collect):
                        with patch.object(main.bootstrap, "pinned_items", new=AsyncMock(return_value=[fetched])):
                            with patch.object(main.bootstrap, "digest_run", new=AsyncMock(side_effect=SystemExit(7))):
                                with pytest.raises(SystemExit):
                                    await main.main()
