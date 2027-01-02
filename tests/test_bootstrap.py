from unittest.mock import MagicMock, patch

from adapters.openai_images import OpenAIImageRenderer
from adapters.threads import ThreadsGateway
from entrypoints import bootstrap
from shared.config import Config


class TestDailyVisualWiring:
    def test_the_maker_gets_the_real_adapters_configured_from_config(self):
        config = Config()
        config.pipeline.visual_image_quality = "high"
        with patch.object(bootstrap, "create_state_store", return_value=MagicMock()):
            maker = bootstrap.daily_visual_maker(config, MagicMock())
        assert isinstance(maker.threads, ThreadsGateway)
        renderer = maker.generator.renderer
        assert isinstance(renderer, OpenAIImageRenderer)
        assert (renderer.image_model, renderer.image_quality) == (config.models.image, "high")
        assert renderer.timeout_sec == config.pipeline.visual_image_timeout_sec

    def test_a_state_store_that_cannot_be_built_still_yields_a_maker(self):
        # The day still publishes, without the Threads ledger and the comic history.
        with patch.object(bootstrap, "create_state_store", side_effect=RuntimeError("no bucket")):
            maker = bootstrap.daily_visual_maker(Config(), MagicMock())
        assert maker.threads_ledger is None and maker.comic_log is None


class TestLanguageModels:
    def test_bedrock_runs_in_the_bedrock_region_on_the_profile_only_where_it_resolves(self):
        config = Config()
        with patch("adapters.aws.available_boto_profile", return_value=None) as profile:
            with patch("adapters.aws.boto3.Session") as session:
                with patch.object(bootstrap, "BedrockLanguageModelFactory") as factory:
                    bootstrap.language_models(config)
        profile.assert_called_once_with(config.aws.profile)
        session.assert_called_once_with(profile_name=None, region_name=config.aws.bedrock_region)
        assert factory.call_args.kwargs["region_name"] == config.aws.bedrock_region


class TestCollectors:
    """The --sources override, the unknown-source warning, the disabled-source skip, and the language
    models reaching web_search alone."""

    @staticmethod
    def _config() -> Config:
        config = Config()
        for cfg in (
            config.collectors.rss,
            config.collectors.hacker_news,
            config.collectors.youtube,
            config.collectors.web_search,
        ):
            cfg.enabled = True
        config.collectors.rsshub.enabled = False
        return config

    def test_enabled_sources_are_collected_when_no_override_is_given(self):
        labels = [name for name, _ in bootstrap.collectors(self._config(), MagicMock())]
        assert labels == ["hacker_news", "rss", "web_search", "youtube"]  # rsshub is disabled

    def test_sources_override_selects_exactly_what_was_asked_for(self):
        labels = [name for name, _ in bootstrap.collectors(self._config(), MagicMock(), ["rss", "hacker_news"])]
        assert labels == ["rss", "hacker_news"]  # the caller's order, not the map's

    def test_an_unknown_source_is_warned_about_and_skipped(self):
        with patch.object(bootstrap, "logger") as log:
            labels = [name for name, _ in bootstrap.collectors(self._config(), MagicMock(), ["rss", "nope"])]
        assert labels == ["rss"]
        assert any("Unknown source" in str(c.args) for c in log.warning.call_args_list)

    def test_an_explicitly_requested_but_disabled_source_is_skipped(self):
        # --sources rsshub on a deployment where rsshub is disabled must NOT start it.
        labels = [name for name, _ in bootstrap.collectors(self._config(), MagicMock(), ["rsshub", "rss"])]
        assert labels == ["rss"]

    def test_only_web_search_receives_the_language_models(self):
        from adapters.collectors.web_search import WebSearchCollector

        models = MagicMock()
        built = dict(bootstrap.collectors(self._config(), models, ["web_search", "rss"]))
        assert isinstance(built["web_search"], WebSearchCollector)
        # The models are only ever used to build the query-refine model; without them, web_search
        # silently loses query refinement.
        assert built["web_search"]._llm is models.get_model.return_value
        models.get_model.assert_called_once()
        assert models.get_model.call_args.args[0] == "query-refine"

    def test_every_collector_gets_the_runs_window_and_web_search_the_editions_domain(self):
        from datetime import UTC, datetime

        config = self._config()
        config.pipeline.domain = "investing"
        moment = datetime(2026, 11, 12, tzinfo=UTC)
        built = dict(bootstrap.collectors(config, MagicMock(), reference_time=moment))
        assert {c.reference_time for c in built.values()} == {moment}
        assert built["web_search"].domain == "investing"


class TestResearchPorts:
    def test_a_research_run_gets_every_port_and_builds_the_stores_only_when_asked(self):
        from adapters.research_backends import WebResearchSources

        config = Config()
        with (
            patch.object(bootstrap, "language_models") as models,
            patch.object(bootstrap, "state_store") as store,
            patch.object(bootstrap, "memory_store") as memory,
        ):
            ports = bootstrap.research_ports(config)
            assert isinstance(ports.sources, WebResearchSources)
            assert isinstance(ports.threads, ThreadsGateway)
            assert ports.models is models.return_value
            store.assert_not_called()  # the stores are built on first use
            memory.assert_not_called()
            assert ports.memory_store() is ports.memory_store()
            assert ports.state_store() is ports.state_store()
        memory.assert_called_once_with(config)
        store.assert_called_once_with(config)
        assert ports.sources.agent is config.agent


class TestPaidCheckWiring:
    def test_feed_posts_are_checked_for_a_paid_declaration_only(self):
        # A 403 from a datacenter IP (Wikipedia, GitHub on Lambda) is not a paywall on a feed post.
        assert bootstrap.paid_check().keywords == {"refusals": False}


class TestSiblingMemoryWiring:
    def test_each_sibling_edition_gets_its_own_store(self):
        config = MagicMock()
        config.pipeline.sibling_editions = ["", "invest"]
        with patch.object(bootstrap, "create_memory_store", side_effect=lambda config, base, *, edition: edition):
            assert bootstrap.sibling_memory_stores(config) == ["", "invest"]


def test_a_configured_profile_missing_here_falls_back_to_ambient_credentials():
    # `profile_name=config.aws.profile or None` raised ProfileNotFound in scripts on a host without the profile.
    from unittest.mock import patch

    from adapters import aws
    from shared.config import AWSConfig

    with patch("adapters.aws.available_boto_profile", return_value=None), patch("adapters.aws.boto3.Session") as s:
        aws.session(AWSConfig(profile="research", region="ap-northeast-2"), "us-west-2")
    s.assert_called_once_with(profile_name=None, region_name="us-west-2")


def test_an_operator_script_refuses_ambient_credentials_when_the_profile_is_missing():
    """A shell carrying another account's credentials would otherwise receive the secrets or park files."""
    import pytest

    from adapters import aws
    from shared.config import AWSConfig

    with patch("adapters.aws.available_boto_profile", return_value=None), patch("adapters.aws.boto3.Session") as s:
        with pytest.raises(SystemExit, match="research"):
            aws.operator_session(AWSConfig(profile="research", region="ap-northeast-2"))
        s.assert_not_called()
        aws.operator_session(AWSConfig(profile="", region="ap-northeast-2"))
    s.assert_called_once()
